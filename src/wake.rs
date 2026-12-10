//! Pure-Rust local custom wake-word spotter using banded Dynamic Time Warping
//! (DTW) over 80-dim log-Mel filterbanks. Zero external ML deps, <1% CPU,
//! supports any custom phrase ("hey claw", "hey omarchy", "hey computer"),
//! and auto-pauses whenever a desktop call or phone call (`call.lock`) is active.

use crate::audio::{is_call_locked, resolve_hardware_devices_with_saved};
use crate::config::Config;
use crate::protocol::{CallState, IpcCommand};
use crate::speaker::{cosine_similarity, extract_fbank_80, pcm16le_to_f32, rms_energy};
use crate::state::SharedState;
use anyhow::{Context, Result, anyhow, bail};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::mpsc;
use tracing::{info, warn};

const WAKE_SAMPLE_RATE: usize = 16_000;
const FRAME_STRIDE: usize = 2; // downsample 10ms -> 20ms frames for fast DTW

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WakeModel {
    pub phrase: String,
    pub templates: Vec<Vec<Vec<f32>>>,
    pub created_at: DateTime<Utc>,
}

impl WakeModel {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read wake word model {}", path.display()))?;
        let model: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse wake word model {}", path.display()))?;
        if model.templates.is_empty() {
            bail!("wake word model {} has no templates", path.display());
        }
        Ok(model)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string(self)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

/// Trim leading/trailing silence and extract downsampled 80-dim log-Mel frames.
pub fn extract_wake_template(samples: &[f32]) -> Result<Vec<Vec<f32>>> {
    let trimmed = trim_silence(samples, 0.012);
    if trimmed.len() < 1600 {
        bail!("wake sample too short after trimming silence");
    }
    let feats = extract_fbank_80(trimmed)?;
    let t = feats.shape()[1];
    let mut frames = Vec::with_capacity(t / FRAME_STRIDE + 1);
    for idx in (0..t).step_by(FRAME_STRIDE) {
        let mut row = Vec::with_capacity(80);
        for m in 0..80 {
            row.push(feats[[0, idx, m]]);
        }
        frames.push(row);
    }
    Ok(frames)
}

fn trim_silence(samples: &[f32], threshold: f32) -> &[f32] {
    let win = 320; // 20 ms
    if samples.len() <= win {
        return samples;
    }
    let mut start = 0;
    while start + win < samples.len() && rms_energy(&samples[start..start + win]) < threshold {
        start += win / 2;
    }
    let mut end = samples.len();
    while end > start + win && rms_energy(&samples[end - win..end]) < threshold {
        end -= win / 2;
    }
    let pad = 800; // 50 ms margin
    let s = start.saturating_sub(pad);
    let e = (end + pad).min(samples.len());
    &samples[s..e]
}

/// Banded Dynamic Time Warping cosine similarity in `[0.0, 1.0]`.
pub fn dtw_cosine_similarity(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return 0.0;
    }
    // Reject wildly mismatched durations (>2.2x)
    if n > m * 22 / 10 || m > n * 22 / 10 {
        return 0.0;
    }

    let band = (n.max(m) / 3).max(8);
    let inf = f32::INFINITY;
    let mut prev = vec![inf; m + 1];
    let mut curr = vec![inf; m + 1];
    prev[0] = 0.0;

    for i in 1..=n {
        curr.fill(inf);
        let center = (i * m) / n;
        let j_start = center.saturating_sub(band).max(1);
        let j_end = (center + band).min(m);
        for j in j_start..=j_end {
            let sim = cosine_similarity(&a[i - 1], &b[j - 1]).clamp(-1.0, 1.0);
            let cost = 1.0 - sim;
            let best_prev = prev[j].min(curr[j - 1]).min(prev[j - 1]);
            curr[j] = cost + best_prev;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let total_cost = prev[m];
    if !total_cost.is_finite() {
        return 0.0;
    }
    let avg_cost = total_cost / ((n + m) as f32 / 2.0);
    (1.0 - avg_cost).clamp(0.0, 1.0)
}

pub fn score_against_model(candidate: &[Vec<f32>], model: &WakeModel) -> (f32, f32) {
    let mut best = 0.0_f32;
    let mut sum = 0.0_f32;
    for tmpl in &model.templates {
        let s = dtw_cosine_similarity(candidate, tmpl);
        if s > best {
            best = s;
        }
        sum += s;
    }
    let avg = sum / model.templates.len().max(1) as f32;
    (best, avg)
}

/// Interactively record `clips` short samples of a custom wake phrase (e.g.
/// "hey claw", "hey omarchy", "hey computer") and save `~/.config/zeroclaw-voice/wakeword.json`.
pub async fn enroll_wake_word(
    cfg: &Config,
    phrase: &str,
    clips: usize,
    seconds_per_clip: u64,
) -> Result<()> {
    let devices = resolve_hardware_devices_with_saved(cfg, false)?;
    println!(
        "Enrolling wake word \"{phrase}\" using mic '{}' ({clips} clips × {seconds_per_clip}s).",
        devices.source
    );
    println!("Say ONLY \"{phrase}\" clearly during each clip.\n");

    let mut templates = Vec::with_capacity(clips);
    for i in 0..clips {
        println!("Clip {}/{clips} — get ready to say \"{phrase}\"...", i + 1);
        tokio::time::sleep(Duration::from_millis(900)).await;
        println!("● RECORDING ({seconds_per_clip}s)...");
        let pcm = record_wake_clip(&devices.source, seconds_per_clip).await?;
        let samples = pcm16le_to_f32(&pcm);
        let tmpl = extract_wake_template(&samples)?;
        println!("✓ Captured clip {} ({} frames)\n", i + 1, tmpl.len());
        templates.push(tmpl);
    }

    let model = WakeModel {
        phrase: phrase.to_string(),
        templates,
        created_at: Utc::now(),
    };
    let model_path = cfg.wake_model_path();
    model.save(&model_path)?;
    println!("Saved wake word model to {}", model_path.display());
    println!("Enable in ~/.config/zeroclaw-voice/config.toml:");
    println!("  [wake_word]");
    println!("  enabled = true");
    Ok(())
}

async fn record_wake_clip(source: &str, seconds: u64) -> Result<Vec<u8>> {
    let target_bytes = (seconds as usize) * WAKE_SAMPLE_RATE * 2;
    let mut child = Command::new("parec")
        .args([
            "--client-name=zeroclaw-voice-wake-enroll",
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
        .context("failed to start parec for wake word enrollment")?;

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

/// Background wake-word listener spawned by `daemon.rs`. Automatically yields
/// the microphone whenever a desktop call or SIP phone call (`call.lock`) is active.
pub async fn run_wake_listener(
    cfg: Config,
    state: SharedState,
    cmd_tx: mpsc::Sender<IpcCommand>,
) {
    if !cfg.wake_word.enabled {
        return;
    }
    let model_path = cfg.wake_model_path();
    if !model_path.exists() {
        warn!(
            path = %model_path.display(),
            "wake_word enabled but model missing; run `marcus wake-enroll --phrase \"hey marcus\"`"
        );
        return;
    }
    let model = match WakeModel::load(&model_path) {
        Ok(m) => m,
        Err(err) => {
            warn!("failed to load wake word model: {err:#}");
            return;
        }
    };

    let cooldown = Duration::from_millis(cfg.wake_word.cooldown_ms);
    let mut last_trigger: Option<Instant> = None;
    info!(phrase = %model.phrase, "pure-Rust wake word listener active");

    loop {
        let busy = state.snapshot().call_state != CallState::Idle
            || is_call_locked(&cfg.call_lock_path()).unwrap_or(false);
        if busy {
            tokio::time::sleep(Duration::from_millis(500)).await;
            continue;
        }

        let source = match resolve_hardware_devices_with_saved(&cfg, false) {
            Ok(dev) => dev.source,
            Err(err) => {
                warn!("wake listener could not resolve mic: {err:#}");
                tokio::time::sleep(Duration::from_secs(2)).await;
                continue;
            }
        };

        let mut child = match Command::new("parec")
            .args([
                "--client-name=zeroclaw-voice-wake",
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
        {
            Ok(c) => c,
            Err(err) => {
                warn!("wake listener failed to spawn parec: {err:#}");
                tokio::time::sleep(Duration::from_secs(2)).await;
                continue;
            }
        };

        let Some(mut stdout) = child.stdout.take() else {
            let _ = child.kill().await;
            continue;
        };

        let max_samples = WAKE_SAMPLE_RATE * 2; // 2s rolling buffer
        let mut ring: VecDeque<f32> = VecDeque::with_capacity(max_samples + 1024);
        let mut in_speech = false;
        let mut silence_chunks = 0usize;
        let mut buf = vec![0_u8; 1024]; // 32ms chunks

        loop {
            if state.snapshot().call_state != CallState::Idle
                || is_call_locked(&cfg.call_lock_path()).unwrap_or(false)
            {
                break;
            }
            match tokio::time::timeout(Duration::from_millis(400), stdout.read(&mut buf)).await {
                Ok(Ok(n)) if n > 0 => {
                    let samples = pcm16le_to_f32(&buf[..n]);
                    let energy = rms_energy(&samples);
                    if energy >= 0.008 {
                        in_speech = true;
                        silence_chunks = 0;
                    } else if in_speech {
                        silence_chunks += 1;
                    }
                    for s in samples {
                        if ring.len() >= max_samples {
                            ring.pop_front();
                        }
                        ring.push_back(s);
                    }
                    // Evaluate once speech pauses (~250ms of quiet after utterance)
                    if in_speech && silence_chunks >= 8 {
                        in_speech = false;
                        silence_chunks = 0;
                        let window: Vec<f32> = ring.iter().copied().collect();
                        if let Ok(cand) = extract_wake_template(&window) {
                            let (best, avg) = score_against_model(&cand, &model);
                            if best >= cfg.wake_word.threshold
                                && avg >= cfg.wake_word.averaged_threshold
                            {
                                let ready = last_trigger.is_none_or(|t| t.elapsed() >= cooldown);
                                if ready {
                                    last_trigger = Some(Instant::now());
                                    info!(
                                        phrase = %model.phrase,
                                        best = format_args!("{best:.3}"),
                                        avg = format_args!("{avg:.3}"),
                                        "wake word detected — starting desktop live call"
                                    );
                                    crate::avatar_telemetry::emit_state("wake", None, Some(&model.phrase));
                                    let _ = cmd_tx.send(IpcCommand::CallStart).await;
                                    break;
                                }
                            } else if best >= 0.45 {
                                info!(
                                    phrase = %model.phrase,
                                    best = format_args!("{best:.3}"),
                                    avg = format_args!("{avg:.3}"),
                                    threshold = cfg.wake_word.threshold,
                                    averaged_threshold = cfg.wake_word.averaged_threshold,
                                    "wake candidate below threshold"
                                );
                            }
                        }
                        ring.clear();
                    }
                }
                Ok(_) => break,
                Err(_) => continue,
            }
        }

        let _ = child.kill().await;
        let _ = child.wait().await;
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use tempfile::tempdir;

    fn synth_phrase(f_start: f32, f_end: f32, secs: f32) -> Vec<f32> {
        let len = (16_000.0 * secs) as usize;
        let mut phase = 0.0_f32;
        (0..len)
            .map(|i| {
                let frac = i as f32 / len as f32;
                let freq = f_start + (f_end - f_start) * frac;
                phase += 2.0 * PI * freq / 16_000.0;
                // Two-syllable amplitude envelope
                let env = (PI * 2.0 * frac).sin().abs().max(0.15);
                env * (0.25 * phase.sin() + 0.12 * (2.0 * phase).sin())
            })
            .collect()
    }

    #[test]
    fn dtw_matches_same_phrase_and_saves_model() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("wakeword.json");

        let t1 = extract_wake_template(&synth_phrase(220.0, 620.0, 0.8)).unwrap();
        let t2 = extract_wake_template(&synth_phrase(230.0, 640.0, 0.85)).unwrap();
        let other = extract_wake_template(&synth_phrase(1600.0, 400.0, 0.8)).unwrap();

        let model = WakeModel {
            phrase: "hey claw".to_string(),
            templates: vec![t1.clone(), t2],
            created_at: Utc::now(),
        };
        model.save(&path).unwrap();
        let loaded = WakeModel::load(&path).unwrap();

        let (self_best, self_avg) = score_against_model(&t1, &loaded);
        let (other_best, _) = score_against_model(&other, &loaded);
        assert!(self_best > 0.90, "expected high self score, got {self_best}");
        assert!(self_avg > 0.70, "expected high avg score, got {self_avg}");
        assert!(
            self_best > other_best + 0.25,
            "expected clear separation ({self_best} vs {other_best})"
        );
    }
}
