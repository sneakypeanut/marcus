//! Fire-and-forget Unix datagram telemetry emitter for `optimus-avatar`.
//!
//! - Uses a single unbound non-blocking `UnixDatagram` targeting
//!   `$XDG_RUNTIME_DIR/optimus-avatar.sock`.
//! - Uses 4-band Goertzel formant analysis (`180 / 550 / 1400 / 3400 Hz`) with
//!   asymmetric attack/release envelope smoothing for crisp, liquid-smooth
//!   avatar & overlay reactivity.
//! - TTS PCM chunks are pushed raw into a bounded FIFO and sliced/analyzed on
//!   a lightweight `Condvar` pacer thread at exact 20 ms real-time playback
//!   intervals (keeping DSP off the realtime WebSocket task).
//! - A monotonic `generation` counter plus `wait_timeout(20ms)` guarantees
//!   instant barge-in cancellation (`flush_tts()` drops any in-flight frame and
//!   emits an explicit zero-RMS stop packet immediately).

use std::collections::VecDeque;
use std::os::unix::net::UnixDatagram;
use std::path::PathBuf;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

const AUDIO_MIN_INTERVAL: Duration = Duration::from_millis(16);
const TTS_FRAME_MS: u64 = 20;
const MAX_QUEUED_FRAMES: usize = 3000; // cap at 60 s of queued audio
const FORMANT_FREQS: [f32; 4] = [180.0, 550.0, 1400.0, 3400.0];
const NOISE_FLOOR_RMS: f32 = 0.0035;

#[derive(Clone, Copy)]
struct SpectralSmoother {
    rms: f32,
    bands: [f32; 4],
    attack: f32,
    release: f32,
}

impl SpectralSmoother {
    const fn new(attack: f32, release: f32) -> Self {
        Self {
            rms: 0.0,
            bands: [0.0; 4],
            attack,
            release,
        }
    }

    fn step(&mut self, target_rms: f32, target_bands: [f32; 4]) -> (f32, [f32; 4]) {
        let kr = if target_rms > self.rms {
            self.attack
        } else {
            self.release
        };
        self.rms += (target_rms - self.rms) * kr;
        if self.rms < 0.002 {
            self.rms = 0.0;
        }
        for i in 0..4 {
            let kb = if target_bands[i] > self.bands[i] {
                self.attack
            } else {
                self.release
            };
            self.bands[i] += (target_bands[i] - self.bands[i]) * kb;
            if self.bands[i] < 0.002 {
                self.bands[i] = 0.0;
            }
        }
        (self.rms, self.bands)
    }

    fn reset(&mut self) {
        self.rms = 0.0;
        self.bands = [0.0; 4];
    }
}

struct MicFilterState {
    smoother: SpectralSmoother,
    last_mic_send: Instant,
    was_nonzero: bool,
}

struct QueuedFrame {
    generation: u64,
    pcm: Vec<u8>,
    sample_rate: u32,
    channels: u16,
}

struct PacerQueue {
    generation: u64,
    frames: VecDeque<QueuedFrame>,
    last_tts_sent: Option<Instant>,
}

struct Telemetry {
    sock: Option<UnixDatagram>,
    target: PathBuf,
    mic_dsp: Mutex<MicFilterState>,
    pacer: (Mutex<PacerQueue>, Condvar),
}

static TELEMETRY: OnceLock<Telemetry> = OnceLock::new();

fn instance() -> &'static Telemetry {
    TELEMETRY.get_or_init(|| {
        let target = PathBuf::from(
            std::env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| "/tmp".into()),
        )
        .join("optimus-avatar.sock");
        let sock = UnixDatagram::unbound().ok().and_then(|s| {
            s.set_nonblocking(true).ok()?;
            Some(s)
        });
        let past = Instant::now() - Duration::from_secs(1);
        let _ = std::thread::Builder::new()
            .name("avatar-tts-pacer".into())
            .spawn(pacer_loop);
        Telemetry {
            sock,
            target,
            mic_dsp: Mutex::new(MicFilterState {
                smoother: SpectralSmoother::new(0.54, 0.18),
                last_mic_send: past,
                was_nonzero: false,
            }),
            pacer: (
                Mutex::new(PacerQueue {
                    generation: 1,
                    frames: VecDeque::new(),
                    last_tts_sent: None,
                }),
                Condvar::new(),
            ),
        }
    })
}

fn pacer_loop() {
    while TELEMETRY.get().is_none() {
        std::thread::sleep(Duration::from_millis(5));
    }
    let t = TELEMETRY.get().unwrap();
    let (lock, cv) = &t.pacer;
    let step = Duration::from_millis(TTS_FRAME_MS);
    let mut smoother = SpectralSmoother::new(0.62, 0.20);
    let mut was_playing = false;

    loop {
        let next = {
            let mut q = lock.lock().unwrap();
            while q.frames.is_empty() {
                if was_playing {
                    was_playing = false;
                    smoother.reset();
                    drop(q);
                    send_tts_zero();
                    q = lock.lock().unwrap();
                    if !q.frames.is_empty() {
                        break;
                    }
                }
                q = cv.wait(q).unwrap();
            }
            let cur_gen = q.generation;
            q.frames.pop_front().map(|f| (f, cur_gen))
        };

        let Some((frame, cur_gen)) = next else { continue };
        if frame.generation != cur_gen {
            continue;
        }
        let (raw_rms, raw_bands) =
            analyze_pcm16_4band(&frame.pcm, frame.sample_rate, frame.channels);
        let (rms, bands) = smoother.step(raw_rms, raw_bands);
        let pkt = format!(
            r#"{{"type":"audio","src":"tts","rms":{rms:.4},"bands":[{:.4},{:.4},{:.4},{:.4}]}}"#,
            bands[0], bands[1], bands[2], bands[3]
        );
        // Check generation and send atomically under the queue lock (socket is non-blocking)
        // so a concurrent flush_tts() zero-packet can never be reordered before a stale frame.
        let mut q = lock.lock().unwrap();
        if q.generation != frame.generation {
            was_playing = false;
            smoother.reset();
            continue;
        }
        was_playing = true;
        q.last_tts_sent = Some(Instant::now());
        try_send(&pkt);

        // Sleep up to 20 ms, waking immediately if flush_tts() bumps generation.
        let deadline = Instant::now() + step;
        while q.generation == frame.generation {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            let (guard, res) = cv.wait_timeout(q, rem).unwrap();
            q = guard;
            if res.timed_out() {
                break;
            }
        }
    }
}

fn send_tts_zero() {
    try_send(r#"{"type":"audio","src":"tts","rms":0.0,"bands":[0.0,0.0,0.0,0.0]}"#);
}

fn try_send(payload: &str) {
    let t = instance();
    if let Some(sock) = &t.sock {
        let _ = sock.send_to(payload.as_bytes(), &t.target);
    }
}

/// Emit an immediate avatar state transition (`idle`, `wake`, `listening`,
/// `thinking`, `tool`, `speaking`, `approval`, `muted`, `error`).
pub fn emit_state(state: &str, active_tasks: Option<usize>, detail: Option<&str>) {
    let mut obj = serde_json::json!({
        "type": "state",
        "state": state,
    });
    if let Some(n) = active_tasks {
        obj["active_tasks"] = serde_json::json!(n);
    }
    if let Some(d) = detail {
        obj["detail"] = serde_json::json!(d);
    }
    try_send(&obj.to_string());
}

/// Emit a live streaming or final caption update directly to `optimus-avatar`
/// so the click-through overlay HUD updates word-by-word with zero polling delay.
pub fn emit_caption(role: &str, text: &str, is_final: bool) {
    let clipped: String = text.chars().take(240).collect();
    let obj = serde_json::json!({
        "type": "caption",
        "role": role,
        "text": clipped,
        "final": is_final,
    });
    try_send(&obj.to_string());
}

fn avatar_socket_path() -> PathBuf {
    PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| "/tmp".into()))
        .join("optimus-avatar.sock")
}

fn avatar_mode_file() -> PathBuf {
    PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| "/tmp".into()))
        .join("marcus-avatar-mode")
}

/// Send a single control datagram directly without starting the TTS pacer thread.
fn send_one_shot(payload: &str) -> std::io::Result<()> {
    let sock = UnixDatagram::unbound()?;
    sock.set_nonblocking(true)?;
    sock.send_to(payload.as_bytes(), avatar_socket_path())?;
    Ok(())
}

/// Read the avatar's currently persisted display mode (`"background"` or `"floating"`).
pub fn current_display_mode() -> String {
    match std::fs::read_to_string(avatar_mode_file()) {
        Ok(s) if s.trim().eq_ignore_ascii_case("floating") => "floating".to_string(),
        _ => "background".to_string(),
    }
}

/// Switch or toggle avatar display mode (`"background"`, `"floating"`, or `"toggle"`).
/// Returns the resulting mode string.
pub fn send_display_mode(mode: &str) -> anyhow::Result<String> {
    let cur = current_display_mode();
    let next = match mode.trim().to_ascii_lowercase().as_str() {
        "toggle" | "switch" => {
            if cur == "floating" {
                "background"
            } else {
                "floating"
            }
        }
        "floating" | "float" | "overlay" => "floating",
        "background" | "bg" | "wallpaper" => "background",
        _ => anyhow::bail!(
            "unknown avatar mode '{mode}' (expected background, floating, or toggle)"
        ),
    };
    std::fs::write(avatar_mode_file(), format!("{next}\n"))
        .map_err(|err| anyhow::anyhow!("failed to record avatar mode: {err}"))?;
    let obj = serde_json::json!({ "type": "display_mode", "mode": next });
    if let Err(err) = send_one_shot(&obj.to_string()) {
        let _ = std::fs::write(avatar_mode_file(), format!("{cur}\n"));
        anyhow::bail!("avatar did not accept the mode change: {err}");
    }
    Ok(next.to_string())
}

/// Move floating Marcus to an anchor (`bottom-left`, `bottom-right`, `top-left`,
/// `top-right`, `center`, `tile`) or explicit screen coordinates `(x, y)`.
pub fn send_move(anchor: Option<&str>, x: Option<f32>, y: Option<f32>) -> anyhow::Result<()> {
    let mut obj = serde_json::json!({ "type": "move" });
    if let Some(a) = anchor {
        obj["anchor"] = serde_json::json!(a);
    }
    if let (Some(xv), Some(yv)) = (x, y) {
        obj["x"] = serde_json::json!(xv);
        obj["y"] = serde_json::json!(yv);
    }
    let _ = std::fs::write(avatar_mode_file(), "floating\n");
    let _ = send_one_shot(&obj.to_string());
    Ok(())
}

/// Highlight and point at a screen location `(x, y)` (0..1 normalized or pixels) with an optional label.
pub fn send_point(x: f32, y: f32, label: Option<&str>, duration_ms: Option<u64>) -> anyhow::Result<()> {
    let mut obj = serde_json::json!({
        "type": "point",
        "x": x,
        "y": y,
    });
    if let Some(l) = label {
        if !l.trim().is_empty() {
            obj["label"] = serde_json::json!(l.trim());
        }
    }
    if let Some(ms) = duration_ms {
        obj["duration_ms"] = serde_json::json!(ms);
    }
    let _ = send_one_shot(&obj.to_string());
    Ok(())
}

/// Clear any active screen pointer callout.
pub fn send_point_clear() -> anyhow::Result<()> {
    let obj = serde_json::json!({ "type": "point_clear" });
    let _ = send_one_shot(&obj.to_string());
    Ok(())
}

fn avatar_captions_file() -> PathBuf {
    PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| "/tmp".into()))
        .join("marcus-avatar-captions")
}

/// Read whether the floating live caption pill is currently shown (defaults to `true`).
pub fn current_captions_enabled() -> bool {
    match std::fs::read_to_string(avatar_captions_file()) {
        Ok(s) => !matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "off" | "false" | "0" | "hide" | "hidden"
        ),
        Err(_) => true,
    }
}

/// Show, hide, or toggle the floating live caption window (`"on"`, `"off"`, or `"toggle"`).
pub fn send_captions(mode: &str) -> anyhow::Result<bool> {
    let cur = current_captions_enabled();
    let next = match mode.trim().to_ascii_lowercase().as_str() {
        "toggle" => !cur,
        "on" | "true" | "1" | "show" => true,
        "off" | "false" | "0" | "hide" | "hidden" => false,
        other => anyhow::bail!("unknown captions mode '{other}' (expected on, off, or toggle)"),
    };
    let label = if next { "on" } else { "off" };
    let _ = std::fs::write(avatar_captions_file(), format!("{label}\n"));
    let obj = serde_json::json!({ "type": "captions", "mode": label });
    let _ = send_one_shot(&obj.to_string());
    Ok(next)
}

/// Immediately cancel any queued/in-flight TTS animation frames (barge-in / cancel).
pub fn flush_tts() {
    let t = instance();
    let (lock, cv) = &t.pacer;
    if let Ok(mut q) = lock.lock() {
        q.generation = q.generation.wrapping_add(1);
        q.frames.clear();
        q.last_tts_sent = None;
        send_tts_zero();
        cv.notify_one();
    }
}

/// True while TTS playback frames are queued/playing or within `tail_ms` after
/// the last played TTS frame (used for Bluetooth speaker half-duplex echo gating).
pub fn is_tts_playing_or_tail(tail_ms: u64) -> bool {
    let t = instance();
    let Ok(q) = t.pacer.0.lock() else { return false };
    if !q.frames.is_empty() {
        return true;
    }
    q.last_tts_sent
        .is_some_and(|last| last.elapsed() < Duration::from_millis(tail_ms))
}

/// Enqueue a raw TTS PCM16LE chunk sliced into 20 ms frames for off-thread
/// DSP analysis and real-time paced delivery.
pub fn queue_tts_pcm16(pcm: &[u8], sample_rate: u32, channels: u16) {
    if pcm.len() < 4 {
        return;
    }
    let ch = channels.max(1) as usize;
    let frame_bytes =
        (((sample_rate.max(8000) as usize * TTS_FRAME_MS as usize) / 1000) * ch * 2).max(64);
    let t = instance();
    let (lock, cv) = &t.pacer;
    if let Ok(mut q) = lock.lock() {
        let generation = q.generation;
        for slice in pcm.chunks(frame_bytes) {
            if slice.len() < 4 {
                continue;
            }
            // Drop newest on overflow (>60 s) to preserve alignment with currently playing audio.
            if q.frames.len() >= MAX_QUEUED_FRAMES {
                break;
            }
            q.frames.push_back(QueuedFrame {
                generation,
                pcm: slice.to_vec(),
                sample_rate,
                channels,
            });
        }
        cv.notify_one();
    }
}

/// Analyze a real-time mic PCM16LE chunk and emit it at most at 60 Hz.
/// Suppresses redundant zero-energy packets while silent so idle mic costs 0 IPC wakeups.
pub fn emit_audio_pcm16(is_tts: bool, pcm: &[u8], sample_rate: u32) {
    if is_tts {
        queue_tts_pcm16(pcm, sample_rate, 1);
        return;
    }
    if pcm.len() < 4 {
        return;
    }
    let t = instance();
    let Ok(mut dsp) = t.mic_dsp.lock() else { return };
    let now = Instant::now();
    if now.duration_since(dsp.last_mic_send) < AUDIO_MIN_INTERVAL {
        return;
    }
    dsp.last_mic_send = now;
    let (raw_rms, raw_bands) = analyze_pcm16_4band(pcm, sample_rate, 1);
    let (rms, bands) = dsp.smoother.step(raw_rms, raw_bands);
    let nonzero = rms > 0.002;
    if !nonzero && !dsp.was_nonzero {
        return;
    }
    dsp.was_nonzero = nonzero;
    drop(dsp);

    let pkt = format!(
        r#"{{"type":"audio","src":"mic","rms":{rms:.4},"bands":[{:.4},{:.4},{:.4},{:.4}]}}"#,
        bands[0], bands[1], bands[2], bands[3]
    );
    try_send(&pkt);
}

fn goertzel_magnitude(samples: &[f32], target_hz: f32, sample_rate: f32) -> f32 {
    let n = samples.len();
    if n < 16 || target_hz >= sample_rate * 0.48 {
        return 0.0;
    }
    let k = ((n as f32 * target_hz) / sample_rate).round().max(1.0);
    let omega = (2.0 * std::f32::consts::PI * k) / n as f32;
    let coeff = 2.0 * omega.cos();
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    for &x in samples {
        let s0 = x + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
    (2.0 * power.sqrt()) / n as f32
}

/// Extract normalized speech RMS + 4 formant-band Goertzel magnitudes (`0..1`)
/// at `180 / 550 / 1400 / 3400 Hz` from signed 16-bit little-endian PCM.
pub fn analyze_pcm16_4band(pcm: &[u8], sample_rate: u32, channels: u16) -> (f32, [f32; 4]) {
    let sr = sample_rate.max(8000) as f32;
    let ch = channels.max(1) as usize;
    let frame_bytes = ch * 2;
    let n = pcm.len() / frame_bytes;
    if n < 16 {
        return (0.0, [0.0; 4]);
    }

    let inv_ch = 1.0 / ch as f32;
    let mut mono = Vec::with_capacity(n);
    let mut sum_sq = 0.0_f32;
    for frame in pcm.chunks_exact(frame_bytes) {
        let mut x = 0.0_f32;
        for c in 0..ch {
            let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]) as f32 / 32768.0;
            x += s;
        }
        x *= inv_ch;
        sum_sq += x * x;
        mono.push(x);
    }

    let rms = (sum_sq / n as f32).sqrt();
    if rms < NOISE_FLOOR_RMS {
        return (0.0, [0.0; 4]);
    }

    let level = ((rms - NOISE_FLOOR_RMS) * 6.5).max(0.0).powf(0.68).min(1.0);
    let mut bands = [0.0_f32; 4];
    for (idx, &hz) in FORMANT_FREQS.iter().enumerate() {
        let mag = goertzel_magnitude(&mono, hz, sr);
        // Boost upper formants so sibilance & consonants register visibly.
        let weight = if hz > 2000.0 {
            11.0
        } else if hz > 1000.0 {
            8.5
        } else {
            6.5
        };
        bands[idx] = (mag * weight).powf(0.72).min(1.0);
    }

    (level, bands)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_pcm16(freq: f32, sr: u32, n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let s = (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin() * 0.4;
            let v = (s * 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn four_band_goertzel_separates_low_and_high_formants() {
        let (rms_lo, b_lo) = analyze_pcm16_4band(&sine_pcm16(180.0, 16_000, 1600), 16_000, 1);
        let (rms_hi, b_hi) = analyze_pcm16_4band(&sine_pcm16(3400.0, 16_000, 1600), 16_000, 1);
        assert!(rms_lo > 0.2 && rms_hi > 0.2);
        assert!(b_lo[0] > b_lo[3], "low tone should dominate band 0: {b_lo:?}");
        assert!(b_hi[3] > b_hi[0], "high tone should dominate band 3: {b_hi:?}");
    }

    #[test]
    fn stereo_downmixes_cleanly() {
        let mono = sine_pcm16(550.0, 16_000, 800);
        let mut stereo = Vec::with_capacity(mono.len() * 2);
        for c in mono.chunks_exact(2) {
            stereo.extend_from_slice(c);
            stereo.extend_from_slice(c);
        }
        let (r1, b1) = analyze_pcm16_4band(&mono, 16_000, 1);
        let (r2, b2) = analyze_pcm16_4band(&stereo, 16_000, 2);
        assert!((r1 - r2).abs() < 1e-3);
        assert!((b1[1] - b2[1]).abs() < 1e-3);
    }

    #[test]
    fn smoother_attacks_faster_than_it_releases() {
        let mut sm = SpectralSmoother::new(0.60, 0.18);
        let (up, _) = sm.step(1.0, [1.0; 4]);
        assert!(up > 0.55);
        let (down, _) = sm.step(0.0, [0.0; 4]);
        assert!(down > 0.40 && down < up);
    }

    #[test]
    fn emit_and_flush_are_safe_when_socket_absent() {
        emit_state("idle", Some(0), None);
        emit_caption("assistant", "Hello there", false);
        queue_tts_pcm16(&sine_pcm16(440.0, 16_000, 3200), 16_000, 1);
        flush_tts();
    }
}
