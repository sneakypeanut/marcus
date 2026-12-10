//! NVIDIA Parakeet TDT 0.6B v3 ONNX STT engine (pure Rust + `ort`, zero PyTorch).
//!
//! Pipeline: `nemo128.onnx` -> `encoder-model.int8.onnx` -> `decoder_joint-model.int8.onnx`.

use anyhow::{Context, Result, anyhow, bail};
use ndarray::{Array1, Array2, Array3};
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;
use std::sync::Mutex;

const BLANK_ID: usize = 8192;
const VOCAB_WITH_BLANK: usize = 8193;
const NUM_DURATIONS: usize = 5;
const MAX_SYMBOLS_PER_STEP: usize = 10;

pub struct ParakeetStt {
    preprocessor: Mutex<Session>,
    encoder: Mutex<Session>,
    decoder_joint: Mutex<Session>,
    vocab: Vec<String>,
    blank_id: usize,
}

impl ParakeetStt {
    pub fn load(model_dir: &Path, threads: usize) -> Result<Self> {
        let prep_path = model_dir.join("nemo128.onnx");
        let enc_path = if model_dir.join("encoder-model.int8.onnx").exists() {
            model_dir.join("encoder-model.int8.onnx")
        } else {
            model_dir.join("encoder-model.onnx")
        };
        let dec_path = if model_dir.join("decoder_joint-model.int8.onnx").exists() {
            model_dir.join("decoder_joint-model.int8.onnx")
        } else {
            model_dir.join("decoder_joint-model.onnx")
        };
        let vocab_path = model_dir.join("vocab.txt");

        for p in [&prep_path, &enc_path, &dec_path, &vocab_path] {
            if !p.exists() {
                bail!("Parakeet TDT file missing: {}", p.display());
            }
        }

        let (vocab, blank_id) = load_vocab(&vocab_path)?;
        let env = crate::speech::shared_ort_env()?;

        let preprocessor = Session::builder(&env)
            .map_err(|e| anyhow!("ort builder failed: {e}"))?
            .with_intra_threads(threads.min(4))
            .map_err(|e| anyhow!("ort threads failed: {e}"))?
            .commit_from_file(&prep_path)
            .with_context(|| format!("failed to load {}", prep_path.display()))?;

        let encoder = Session::builder(&env)
            .map_err(|e| anyhow!("ort builder failed: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("ort threads failed: {e}"))?
            .commit_from_file(&enc_path)
            .with_context(|| format!("failed to load {}", enc_path.display()))?;

        let decoder_joint = Session::builder(&env)
            .map_err(|e| anyhow!("ort builder failed: {e}"))?
            .with_intra_threads(threads.min(4))
            .map_err(|e| anyhow!("ort threads failed: {e}"))?
            .commit_from_file(&dec_path)
            .with_context(|| format!("failed to load {}", dec_path.display()))?;

        Ok(Self {
            preprocessor: Mutex::new(preprocessor),
            encoder: Mutex::new(encoder),
            decoder_joint: Mutex::new(decoder_joint),
            vocab,
            blank_id,
        })
    }

    /// Transcribe 16 kHz mono f32 audio into text.
    pub fn transcribe(&self, samples_16k: &[f32]) -> Result<String> {
        if samples_16k.len() < 1600 {
            return Ok(String::new());
        }

        // 1. Preprocessor: waveforms [1, N] -> features [1, 128, T]
        let n = samples_16k.len();
        let wav = Array2::from_shape_vec((1, n), samples_16k.to_vec())
            .context("failed to shape waveform")?;
        let wav_len = Array1::from_vec(vec![n as i64]);

        let (features_vec, feat_t, feat_len) = {
            let mut prep = self.preprocessor.lock().unwrap();
            let wav_ref = TensorRef::from_array_view(wav.view())
                .map_err(|e| anyhow!("prep wav tensor failed: {e}"))?;
            let len_ref = TensorRef::from_array_view(wav_len.view())
                .map_err(|e| anyhow!("prep len tensor failed: {e}"))?;
            let outs = prep
                .run(ort::inputs![
                    "waveforms" => wav_ref,
                    "waveforms_lens" => len_ref,
                ])
                .map_err(|e| anyhow!("Parakeet preprocessor failed: {e}"))?;
            let (shape, data) = outs["features"]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("failed to extract features: {e}"))?;
            let (_, flens) = outs["features_lens"]
                .try_extract_tensor::<i64>()
                .map_err(|e| anyhow!("failed to extract features_lens: {e}"))?;
            let t = shape[2] as usize;
            (data.to_vec(), t, flens[0])
        };

        // 2. Encoder: audio_signal [1, 128, T] -> outputs [1, 1024, T_enc]
        let feats_arr = Array3::from_shape_vec((1, 128, feat_t), features_vec)
            .context("failed to shape features")?;
        let flen_arr = Array1::from_vec(vec![feat_len]);

        let (enc_data, enc_dim, enc_t_total, enc_len) = {
            let mut enc = self.encoder.lock().unwrap();
            let sig_ref = TensorRef::from_array_view(feats_arr.view())
                .map_err(|e| anyhow!("enc signal tensor failed: {e}"))?;
            let len_ref = TensorRef::from_array_view(flen_arr.view())
                .map_err(|e| anyhow!("enc len tensor failed: {e}"))?;
            let outs = enc
                .run(ort::inputs![
                    "audio_signal" => sig_ref,
                    "length" => len_ref,
                ])
                .map_err(|e| anyhow!("Parakeet encoder failed: {e}"))?;
            let (shape, data) = outs["outputs"]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("failed to extract encoder outputs: {e}"))?;
            let (_, elens) = outs["encoded_lengths"]
                .try_extract_tensor::<i64>()
                .map_err(|e| anyhow!("failed to extract encoded_lengths: {e}"))?;
            (
                data.to_vec(),
                shape[1] as usize,
                shape[2] as usize,
                (elens[0].max(0) as usize).min(shape[2] as usize),
            )
        };

        if enc_len == 0 {
            return Ok(String::new());
        }

        // 3. Greedy TDT decode loop
        let mut dec = self.decoder_joint.lock().unwrap();
        let mut state1 = Array3::<f32>::zeros((2, 1, 640));
        let mut state2 = Array3::<f32>::zeros((2, 1, 640));
        let mut last_token: i32 = self.blank_id as i32;
        let target_len = Array1::from_vec(vec![1_i32]);
        let mut enc_frame = Array3::<f32>::zeros((1, enc_dim, 1));
        let mut tokens: Vec<usize> = Vec::new();

        let mut t = 0_usize;
        let mut emitted = 0_usize;
        while t < enc_len {
            // Copy encoder frame [:, :, t] from row-major [1, enc_dim, enc_t_total]
            for d in 0..enc_dim {
                enc_frame[[0, d, 0]] = enc_data[d * enc_t_total + t];
            }
            let targets = Array2::from_elem((1, 1), last_token);

            let enc_ref = TensorRef::from_array_view(enc_frame.view())
                .map_err(|e| anyhow!("dec enc_frame tensor failed: {e}"))?;
            let tgt_ref = TensorRef::from_array_view(targets.view())
                .map_err(|e| anyhow!("dec targets tensor failed: {e}"))?;
            let tlen_ref = TensorRef::from_array_view(target_len.view())
                .map_err(|e| anyhow!("dec target_length tensor failed: {e}"))?;
            let s1_ref = TensorRef::from_array_view(state1.view())
                .map_err(|e| anyhow!("dec state1 tensor failed: {e}"))?;
            let s2_ref = TensorRef::from_array_view(state2.view())
                .map_err(|e| anyhow!("dec state2 tensor failed: {e}"))?;

            let outs = dec
                .run(ort::inputs![
                    "encoder_outputs" => enc_ref,
                    "targets" => tgt_ref,
                    "target_length" => tlen_ref,
                    "input_states_1" => s1_ref,
                    "input_states_2" => s2_ref,
                ])
                .map_err(|e| anyhow!("Parakeet decoder_joint failed: {e}"))?;

            let (_, logits) = outs["outputs"]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("failed to extract decoder logits: {e}"))?;

            let vocab_end = (self.blank_id + 1).min(logits.len());
            let token = argmax(&logits[..vocab_end]);
            let dur = if logits.len() >= vocab_end + NUM_DURATIONS {
                argmax(&logits[vocab_end..vocab_end + NUM_DURATIONS])
            } else {
                1
            };

            if token != self.blank_id {
                tokens.push(token);
                last_token = token as i32;

                let (_, out_s1) = outs["output_states_1"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("failed to extract output_states_1: {e}"))?;
                let (_, out_s2) = outs["output_states_2"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("failed to extract output_states_2: {e}"))?;
                state1
                    .as_slice_mut()
                    .expect("contiguous state1")
                    .copy_from_slice(out_s1);
                state2
                    .as_slice_mut()
                    .expect("contiguous state2")
                    .copy_from_slice(out_s2);

                if dur > 0 {
                    t += dur;
                    emitted = 0;
                } else {
                    emitted += 1;
                    if emitted >= MAX_SYMBOLS_PER_STEP {
                        t += 1;
                        emitted = 0;
                    }
                }
            } else {
                t += dur.max(1);
                emitted = 0;
            }
        }

        Ok(decode_sentencepiece(&tokens, &self.vocab))
    }
}

fn argmax(slice: &[f32]) -> usize {
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

fn load_vocab(path: &Path) -> Result<(Vec<String>, usize)> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read vocab {}", path.display()))?;
    let mut pairs: Vec<(usize, String)> = Vec::with_capacity(VOCAB_WITH_BLANK);
    let mut blank_id = BLANK_ID;
    for line in raw.lines() {
        let Some((tok, id_str)) = line.rsplit_once(' ') else {
            continue;
        };
        let Ok(id) = id_str.trim().parse::<usize>() else {
            continue;
        };
        if tok == "<blk>" {
            blank_id = id;
        }
        pairs.push((id, tok.to_string()));
    }
    let max_id = pairs.iter().map(|(i, _)| *i).max().unwrap_or(BLANK_ID);
    let mut vocab = vec![String::new(); max_id + 1];
    for (id, tok) in pairs {
        vocab[id] = tok;
    }
    Ok((vocab, blank_id))
}

fn decode_sentencepiece(tokens: &[usize], vocab: &[String]) -> String {
    let mut out = String::new();
    for &id in tokens {
        let Some(tok) = vocab.get(id) else {
            continue;
        };
        if tok.is_empty()
            || tok == "<blk>"
            || tok == "<unk>"
            || tok == "<pad>"
            || (tok.starts_with("<|") && tok.ends_with("|>"))
        {
            continue;
        }
        out.push_str(&tok.replace('\u{2581}', " "));
    }
    out.trim().to_string()
}
