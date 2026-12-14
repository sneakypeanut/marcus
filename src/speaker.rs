//! Local speaker verification (voiceprint enrollment & live mic gate) using
//! WeSpeaker CAM++ ONNX + 80-dim log-Mel filterbanks (pure Rust DSP + `ort`).

use crate::audio::resolve_hardware_devices_with_saved;
use crate::config::Config;
use anyhow::{Context, Result, anyhow, bail};
use chrono::{DateTime, Utc};
use ndarray::Array3;
use ort::session::Session;
use ort::value::TensorRef;
use rustfft::{FftPlanner, num_complex::Complex};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::path::Path;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

pub const DEFAULT_MODEL_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx";

const SAMPLE_RATE: usize = 16_000;
const FRAME_LEN: usize = 400; // 25 ms at 16 kHz
const FRAME_HOP: usize = 160; // 10 ms at 16 kHz
const FFT_SIZE: usize = 512;
const NUM_MELS: usize = 80;
const LOW_FREQ_HZ: f32 = 20.0;
const HIGH_FREQ_HZ: f32 = 7600.0;
const PRE_EMPHASIS: f32 = 0.97;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Voiceprint {
    pub owner: String,
    pub model: String,
    pub sample_count: usize,
    pub embedding: Vec<f32>,
    pub created_at: DateTime<Utc>,
}

impl Voiceprint {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read voiceprint at {}", path.display()))?;
        let vp: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse voiceprint JSON at {}", path.display()))?;
        if vp.embedding.is_empty() {
            bail!("voiceprint at {} has an empty embedding", path.display());
        }
        Ok(vp)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)
            .with_context(|| format!("failed to write {}", tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, path)
            .with_context(|| format!("failed to move {} to {}", tmp.display(), path.display()))?;
        Ok(())
    }
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for v in vec.iter_mut() {
            *v /= norm;
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 { 0.0 } else { dot / denom }
}

pub fn centroid_embedding(embeddings: &[Vec<f32>]) -> Result<Vec<f32>> {
    if embeddings.is_empty() {
        bail!("cannot compute centroid of zero embeddings");
    }
    let dim = embeddings[0].len();
    if dim == 0 || embeddings.iter().any(|e| e.len() != dim) {
        bail!("inconsistent speaker embedding dimensions");
    }
    let mut out = vec![0.0_f32; dim];
    for emb in embeddings {
        for (o, &v) in out.iter_mut().zip(emb.iter()) {
            *o += v;
        }
    }
    l2_normalize(&mut out);
    Ok(out)
}

pub fn pcm16le_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut samples = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]);
        samples.push(s as f32 / 32768.0);
    }
    samples
}

pub fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mean_sq = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
    mean_sq.sqrt()
}

/// Extract Kaldi/WeSpeaker-compatible 80-dim log-Mel filterbank features with
/// per-utterance Cepstral Mean Normalization (CMN). Output shape: `[1, T, 80]`.
pub fn extract_fbank_80(samples: &[f32]) -> Result<Array3<f32>> {
    if samples.len() < FRAME_LEN {
        bail!(
            "audio too short for speaker embedding ({} samples < {FRAME_LEN})",
            samples.len()
        );
    }

    let num_frames = 1 + (samples.len() - FRAME_LEN) / FRAME_HOP;
    let window = hamming_window(FRAME_LEN);
    let mel_bank = mel_filterbank(FFT_SIZE, SAMPLE_RATE, NUM_MELS, LOW_FREQ_HZ, HIGH_FREQ_HZ);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);
    let mut buf = vec![Complex::new(0.0_f32, 0.0_f32); FFT_SIZE];
    let half_bins = FFT_SIZE / 2 + 1;
    let mut power = vec![0.0_f32; half_bins];
    let mut feats = Array3::<f32>::zeros((1, num_frames, NUM_MELS));

    for frame_idx in 0..num_frames {
        let start = frame_idx * FRAME_HOP;
        let frame = &samples[start..start + FRAME_LEN];
        let mean = frame.iter().sum::<f32>() / FRAME_LEN as f32;

        for b in buf.iter_mut() {
            *b = Complex::new(0.0, 0.0);
        }
        let mut prev = frame[0] - mean;
        for i in 0..FRAME_LEN {
            let cur = frame[i] - mean;
            let pre = if i == 0 {
                cur - PRE_EMPHASIS * cur
            } else {
                cur - PRE_EMPHASIS * prev
            };
            prev = cur;
            buf[i] = Complex::new(pre * window[i], 0.0);
        }

        fft.process(&mut buf);

        for (k, p) in power.iter_mut().enumerate() {
            let c = buf[k];
            *p = c.re * c.re + c.im * c.im;
        }

        for (m, weights) in mel_bank.iter().enumerate() {
            let mut energy = 0.0_f32;
            for &(bin, w) in weights {
                energy += power[bin] * w;
            }
            feats[[0, frame_idx, m]] = energy.max(1e-10).ln();
        }
    }

    // Per-utterance Cepstral Mean Normalization (CMN) required by WeSpeaker CAM++.
    for m in 0..NUM_MELS {
        let mut sum = 0.0_f32;
        for t in 0..num_frames {
            sum += feats[[0, t, m]];
        }
        let mean = sum / num_frames as f32;
        for t in 0..num_frames {
            feats[[0, t, m]] -= mean;
        }
    }

    Ok(feats)
}

fn hamming_window(len: usize) -> Vec<f32> {
    if len <= 1 {
        return vec![1.0; len];
    }
    let denom = (len - 1) as f32;
    (0..len)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f32 / denom).cos())
        .collect()
}

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * ((mel / 1127.0).exp() - 1.0)
}

fn mel_filterbank(
    fft_size: usize,
    sample_rate: usize,
    num_mels: usize,
    low_hz: f32,
    high_hz: f32,
) -> Vec<Vec<(usize, f32)>> {
    let low_mel = hz_to_mel(low_hz);
    let high_mel = hz_to_mel(high_hz);
    let mut points = Vec::with_capacity(num_mels + 2);
    for i in 0..(num_mels + 2) {
        let mel = low_mel + (high_mel - low_mel) * (i as f32 / (num_mels + 1) as f32);
        let hz = mel_to_hz(mel);
        let bin = ((fft_size as f32 * hz) / sample_rate as f32).floor() as usize;
        points.push(bin.min(fft_size / 2));
    }

    let mut bank = Vec::with_capacity(num_mels);
    for m in 0..num_mels {
        let left = points[m];
        let center = points[m + 1];
        let right = points[m + 2];
        let mut weights = Vec::new();
        if center > left {
            for k in left..center {
                let w = (k - left) as f32 / (center - left) as f32;
                if w > 0.0 {
                    weights.push((k, w));
                }
            }
        }
        if right > center {
            for k in center..=right {
                let w = (right - k) as f32 / (right - center) as f32;
                if w > 0.0 {
                    weights.push((k, w));
                }
            }
        } else if center == left && center == right {
            weights.push((center, 1.0));
        }
        bank.push(weights);
    }
    bank
}

pub struct SpeakerEmbedder {
    session: Mutex<Session>,
}

impl SpeakerEmbedder {
    pub fn load(model_path: &Path) -> Result<Self> {
        if !model_path.exists() {
            bail!(
                "speaker model not found at {} (run `marcus enroll` to download it)",
                model_path.display()
            );
        }
        // ort allows one environment per process; share it with VAD and STT.
        let env = crate::speech::shared_ort_env()?;
        let session = Session::builder(&env)
            .map_err(|e| anyhow!("ort session builder failed: {e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow!("ort intra threads failed: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("failed to load ONNX model {}: {e}", model_path.display()))?;
        Ok(Self {
            session: Mutex::new(session),
        })
    }

    pub fn embed(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let feats = extract_fbank_80(samples)?;
        let input = TensorRef::from_array_view(feats.view())
            .map_err(|e| anyhow!("failed to build ONNX input tensor: {e}"))?;
        let mut session = self.session.lock().unwrap();
        let outputs = session
            .run(ort::inputs![input])
            .map_err(|e| anyhow!("ONNX speaker inference failed: {e}"))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("failed to extract speaker embedding tensor: {e}"))?;
        let mut emb = data.to_vec();
        l2_normalize(&mut emb);
        Ok(emb)
    }
}

/// Checks whole utterances against the enrolled voiceprint, so speech from
/// other people in the room never reaches the agent. Checking complete
/// utterances, instead of gating the live audio, never clips the owner's words.
pub struct OwnerCheck {
    embedder: SpeakerEmbedder,
    voiceprint: Vec<f32>,
    pub threshold: f32,
}

impl OwnerCheck {
    pub fn from_config(cfg: &Config) -> Result<Option<Self>> {
        if !cfg.speaker.enabled {
            return Ok(None);
        }
        let vp_path = cfg.voiceprint_path();
        if !vp_path.exists() {
            tracing::warn!(
                path = %vp_path.display(),
                "speaker verification enabled but no voiceprint found; run `marcus enroll`"
            );
            return Ok(None);
        }
        Ok(Some(Self {
            embedder: SpeakerEmbedder::load(&cfg.speaker_model_path())?,
            voiceprint: Voiceprint::load(&vp_path)?.embedding,
            threshold: cfg.speaker.threshold,
        }))
    }

    /// Cosine similarity between the utterance and the owner's voiceprint.
    pub fn score(&self, samples: &[f32]) -> Result<f32> {
        Ok(cosine_similarity(&self.embedder.embed(samples)?, &self.voiceprint))
    }
}

pub async fn ensure_model_downloaded(model_path: &Path) -> Result<()> {
    if model_path.exists() {
        return Ok(());
    }
    if let Some(parent) = model_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    println!(
        "Downloading WeSpeaker CAM++ speaker model to {}...",
        model_path.display()
    );
    let bytes = reqwest::get(DEFAULT_MODEL_URL)
        .await
        .context("failed to download speaker model")?
        .error_for_status()
        .context("speaker model download returned error status")?
        .bytes()
        .await
        .context("failed reading speaker model bytes")?;
    let tmp = model_path.with_extension("onnx.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, model_path)?;
    Ok(())
}

pub async fn enroll_interactive(cfg: &Config, clips: usize, seconds_per_clip: u64) -> Result<()> {
    let model_path = cfg.speaker_model_path();
    ensure_model_downloaded(&model_path).await?;
    let embedder = SpeakerEmbedder::load(&model_path)?;
    let devices = resolve_hardware_devices_with_saved(cfg, false)?;

    println!(
        "Enrolling voiceprint using mic '{}' ({clips} clips × {seconds_per_clip}s).",
        devices.source
    );
    println!("Speak naturally in your normal voice for each clip.\n");

    let prompts = [
        "Hey ZeroClaw, check my system status and tell me what's running right now.",
        "Can you start a background build and let me know as soon as the tests finish?",
        "Transfer this call to my iPhone so we can keep talking while I go on a walk.",
        "Summarize my latest notes and remind me what I need to focus on next.",
        "Open the live viewer and show me the output from the last command.",
    ];

    let mut embeddings = Vec::with_capacity(clips);
    for i in 0..clips {
        let prompt = prompts[i % prompts.len()];
        println!("Clip {}/{clips} — read aloud ({seconds_per_clip}s):", i + 1);
        println!("  \"{prompt}\"");
        println!("Recording in 1s...");
        tokio::time::sleep(Duration::from_secs(1)).await;
        println!("● RECORDING...");

        let pcm = record_clip(&devices.source, seconds_per_clip).await?;
        let samples = pcm16le_to_f32(&pcm);
        let rms = rms_energy(&samples);
        if rms < 0.005 {
            bail!(
                "Clip {} was nearly silent (RMS={rms:.4}). Check your microphone and try again.",
                i + 1
            );
        }
        let emb = embedder.embed(&samples)?;
        println!(
            "✓ Captured clip {} ({:.1}s, RMS={rms:.3}, {}-dim embedding)\n",
            i + 1,
            samples.len() as f32 / SAMPLE_RATE as f32,
            emb.len()
        );
        embeddings.push(emb);
    }

    if embeddings.len() >= 2 {
        let mut sims = Vec::new();
        for i in 0..embeddings.len() {
            for j in (i + 1)..embeddings.len() {
                sims.push(cosine_similarity(&embeddings[i], &embeddings[j]));
            }
        }
        let avg_sim = sims.iter().sum::<f32>() / sims.len() as f32;
        println!("Pairwise self-similarity across clips: {avg_sim:.3} (recommended threshold: {:.2})", cfg.speaker.threshold);
    }

    let centroid = centroid_embedding(&embeddings)?;
    let owner = std::env::var("USER").unwrap_or_else(|_| "owner".to_string());
    let vp = Voiceprint {
        owner,
        model: "wespeaker_en_voxceleb_CAM++".to_string(),
        sample_count: embeddings.len(),
        embedding: centroid,
        created_at: Utc::now(),
    };
    let vp_path = cfg.voiceprint_path();
    vp.save(&vp_path)?;
    println!("Saved voiceprint to {}", vp_path.display());
    println!("Enable live speaker gating in ~/.config/zeroclaw-voice/config.toml:");
    println!("  [speaker]");
    println!("  enabled = true");
    Ok(())
}

async fn record_clip(source: &str, seconds: u64) -> Result<Vec<u8>> {
    let target_bytes = (seconds as usize) * SAMPLE_RATE * 2;
    let mut child = Command::new("parec")
        .args([
            "--client-name=zeroclaw-voice-enroll",
            &format!("--device={source}"),
            "--format=s16le",
            "--rate=16000",
            "--channels=1",
            "--latency-msec=20",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .context("failed to start parec for voice enrollment")?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("parec stdout unavailable"))?;
    let mut out = Vec::with_capacity(target_bytes);
    let mut buf = [0_u8; 4096];
    while out.len() < target_bytes {
        let n = stdout.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        let need = (target_bytes - out.len()).min(n);
        out.extend_from_slice(&buf[..need]);
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn fbank_80_produces_expected_shape_and_zero_mean() {
        // 1 second of 440 Hz sine wave at 16 kHz
        let samples: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin() * 0.25)
            .collect();
        let feats = extract_fbank_80(&samples).unwrap();
        assert_eq!(feats.shape()[0], 1);
        assert_eq!(feats.shape()[2], 80);
        assert!(feats.shape()[1] >= 90);
        // Verify CMN: each mel bin mean is ~0
        for m in 0..80 {
            let mean: f32 =
                (0..feats.shape()[1]).map(|t| feats[[0, t, m]]).sum::<f32>() / feats.shape()[1] as f32;
            assert!(mean.abs() < 1e-4, "mel bin {m} mean was {mean}");
        }
    }

    #[test]
    fn cosine_similarity_and_centroid_math() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &a) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&a, &b).abs() < 1e-6);
        let c = centroid_embedding(&[a, b]).unwrap();
        assert!((cosine_similarity(&c, &[1.0, 1.0, 0.0]) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn voiceprint_save_and_load_round_trip() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("voiceprint.json");
        let vp = Voiceprint {
            owner: "tester".to_string(),
            model: "wespeaker_en_voxceleb_CAM++".to_string(),
            sample_count: 3,
            embedding: vec![0.6, 0.8],
            created_at: Utc::now(),
        };
        vp.save(&path).unwrap();
        let loaded = Voiceprint::load(&path).unwrap();
        assert_eq!(loaded.owner, "tester");
        assert_eq!(loaded.embedding, vec![0.6, 0.8]);
    }

    #[test]
    fn real_onnx_model_embeds_512_dim_if_present() {
        let model = Config::default().speaker_model_path();
        if !model.exists() {
            return;
        }
        let embedder = SpeakerEmbedder::load(&model).unwrap();
        let samples: Vec<f32> = (0..24_000)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.2 * (2.0 * PI * 180.0 * t).sin() + 0.1 * (2.0 * PI * 540.0 * t).sin()
            })
            .collect();
        let emb = embedder.embed(&samples).unwrap();
        assert_eq!(emb.len(), 512);
        let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
    }
}
