//! Silero VAD v5 ONNX wrapper and utterance segmenter (16 kHz mono).

use anyhow::{Context, Result, anyhow, bail};
use ndarray::{Array0, Array2, Array3};
use ort::session::Session;
use ort::value::TensorRef;
use std::collections::VecDeque;
use std::path::Path;

pub const VAD_SAMPLE_RATE: usize = 16_000;
pub const VAD_CHUNK_SAMPLES: usize = 512; // 32 ms at 16 kHz
const VAD_CONTEXT_SAMPLES: usize = 64; // Silero v5 context window at 16 kHz

pub struct SileroVad {
    session: Session,
    state: Array3<f32>,
    context: [f32; VAD_CONTEXT_SAMPLES],
}

impl SileroVad {
    pub fn load(model_path: &Path) -> Result<Self> {
        if !model_path.exists() {
            bail!("Silero VAD model not found at {}", model_path.display());
        }
        let env = crate::speech::shared_ort_env()?;
        let session = Session::builder(&env)
            .map_err(|e| anyhow!("ort session builder failed: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| anyhow!("ort intra_threads failed: {e}"))?
            .commit_from_file(model_path)
            .with_context(|| format!("failed to load Silero VAD {}", model_path.display()))?;
        Ok(Self {
            session,
            state: Array3::<f32>::zeros((2, 1, 128)),
            context: [0.0; VAD_CONTEXT_SAMPLES],
        })
    }

    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }

    /// Score a 512-sample (32 ms) 16 kHz mono frame. Returns speech probability in `[0, 1]`.
    pub fn score(&mut self, chunk_512: &[f32]) -> Result<f32> {
        if chunk_512.len() != VAD_CHUNK_SAMPLES {
            bail!(
                "Silero VAD expects {VAD_CHUNK_SAMPLES} samples, got {}",
                chunk_512.len()
            );
        }
        let mut input_vec = Vec::with_capacity(VAD_CONTEXT_SAMPLES + VAD_CHUNK_SAMPLES);
        input_vec.extend_from_slice(&self.context);
        input_vec.extend_from_slice(chunk_512);
        self.context
            .copy_from_slice(&chunk_512[VAD_CHUNK_SAMPLES - VAD_CONTEXT_SAMPLES..]);

        let input = Array2::from_shape_vec((1, input_vec.len()), input_vec)
            .context("failed to shape Silero input")?;
        let sr = Array0::from_elem((), VAD_SAMPLE_RATE as i64);

        let input_ref = TensorRef::from_array_view(input.view())
            .map_err(|e| anyhow!("Silero input tensor failed: {e}"))?;
        let state_ref = TensorRef::from_array_view(self.state.view())
            .map_err(|e| anyhow!("Silero state tensor failed: {e}"))?;
        let sr_ref = TensorRef::from_array_view(sr.view())
            .map_err(|e| anyhow!("Silero sr tensor failed: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "input" => input_ref,
                "state" => state_ref,
                "sr" => sr_ref,
            ])
            .map_err(|e| anyhow!("Silero VAD inference failed: {e}"))?;

        let (_, prob_data) = outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("failed to extract Silero output: {e}"))?;
        let prob = prob_data.first().copied().unwrap_or(0.0);

        let (_, state_data) = outputs["stateN"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("failed to extract Silero stateN: {e}"))?;
        if state_data.len() == self.state.len() {
            self.state
                .as_slice_mut()
                .expect("contiguous state")
                .copy_from_slice(state_data);
        }

        Ok(prob)
    }
}

#[derive(Debug, Clone)]
pub enum VadEvent {
    SpeechStarted,
    /// Speech has lasted `confirm_chunks`, long enough to be a real interruption.
    SpeechConfirmed,
    SpeechStopped(Vec<f32>),
}

#[derive(Debug, Clone)]
pub struct VadConfig {
    pub start_threshold: f32,
    pub end_threshold: f32,
    pub min_speech_chunks: usize,
    pub confirm_chunks: usize,
    pub min_silence_chunks: usize,
    pub pre_roll_chunks: usize,
    pub max_utterance_chunks: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            start_threshold: 0.60,
            end_threshold: 0.40,
            min_speech_chunks: 4,    // ~128 ms: duck playback on the first syllable
            confirm_chunks: 31,      // ~1 s of speech: cut the reply even before the transcript
            min_silence_chunks: 18,  // ~576 ms balanced endpointing (avoids mid-sentence splits)
            pre_roll_chunks: 8,      // ~256 ms
            max_utterance_chunks: 938, // ~30 s
        }
    }
}

pub struct VadSegmenter {
    vad: SileroVad,
    cfg: VadConfig,
    pending_pcm: Vec<f32>,
    pre_roll: VecDeque<[f32; VAD_CHUNK_SAMPLES]>,
    in_speech: bool,
    speech_emitted: bool,
    speech_chunks: usize,
    silence_chunks: usize,
    utterance: Vec<f32>,
}

impl VadSegmenter {
    pub fn new(vad: SileroVad, cfg: VadConfig) -> Self {
        Self {
            vad,
            cfg,
            pending_pcm: Vec::with_capacity(VAD_CHUNK_SAMPLES * 2),
            pre_roll: VecDeque::with_capacity(16),
            in_speech: false,
            speech_emitted: false,
            speech_chunks: 0,
            silence_chunks: 0,
            utterance: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.vad.reset();
        self.pending_pcm.clear();
        self.pre_roll.clear();
        self.in_speech = false;
        self.speech_emitted = false;
        self.speech_chunks = 0;
        self.silence_chunks = 0;
        self.utterance.clear();
    }

    /// Audio of the utterance in progress (empty between utterances).
    pub fn current_utterance(&self) -> &[f32] {
        &self.utterance
    }

    /// Feed arbitrary-length 16 kHz mono f32 samples and collect any VAD transitions.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<VadEvent>> {
        self.pending_pcm.extend_from_slice(samples);
        let mut events = Vec::new();

        while self.pending_pcm.len() >= VAD_CHUNK_SAMPLES {
            let mut chunk = [0.0_f32; VAD_CHUNK_SAMPLES];
            chunk.copy_from_slice(&self.pending_pcm[..VAD_CHUNK_SAMPLES]);
            self.pending_pcm.drain(..VAD_CHUNK_SAMPLES);

            let prob = self.vad.score(&chunk)?;

            if !self.in_speech {
                if prob >= self.cfg.start_threshold {
                    self.in_speech = true;
                    self.speech_emitted = false;
                    self.speech_chunks = 1;
                    self.silence_chunks = 0;
                    self.utterance.clear();
                    for pre in &self.pre_roll {
                        self.utterance.extend_from_slice(pre);
                    }
                    self.utterance.extend_from_slice(&chunk);
                } else {
                    if self.pre_roll.len() >= self.cfg.pre_roll_chunks {
                        self.pre_roll.pop_front();
                    }
                    self.pre_roll.push_back(chunk);
                }
            } else {
                self.utterance.extend_from_slice(&chunk);
                if prob >= self.cfg.end_threshold {
                    self.speech_chunks += 1;
                    self.silence_chunks = 0;
                    if !self.speech_emitted && self.speech_chunks >= self.cfg.min_speech_chunks {
                        self.speech_emitted = true;
                        events.push(VadEvent::SpeechStarted);
                    }
                    if self.speech_emitted && self.speech_chunks == self.cfg.confirm_chunks {
                        events.push(VadEvent::SpeechConfirmed);
                    }
                } else {
                    self.silence_chunks += 1;
                }

                let max_samples = self.cfg.max_utterance_chunks * VAD_CHUNK_SAMPLES;
                let timed_out = self.utterance.len() >= max_samples;
                if self.silence_chunks >= self.cfg.min_silence_chunks || timed_out {
                    let was_real = self.speech_emitted;
                    let mut captured = std::mem::take(&mut self.utterance);
                    // Trim excess trailing silence while keeping ~4 chunks (128 ms) of tail padding
                    // so Parakeet STT runs on tighter audio with lower latency.
                    if self.silence_chunks > 4 {
                        let trim_samples = (self.silence_chunks - 4) * VAD_CHUNK_SAMPLES;
                        if captured.len() > trim_samples + VAD_SAMPLE_RATE / 5 {
                            captured.truncate(captured.len() - trim_samples);
                        }
                    }
                    self.in_speech = false;
                    self.speech_emitted = false;
                    self.speech_chunks = 0;
                    self.silence_chunks = 0;
                    self.pre_roll.clear();
                    if was_real && captured.len() >= VAD_SAMPLE_RATE / 5 {
                        events.push(VadEvent::SpeechStopped(captured));
                    }
                }
            }
        }

        Ok(events)
    }
}
