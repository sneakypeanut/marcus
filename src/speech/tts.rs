//! Safe Rust FFI wrapper for `qwentts.cpp` (`libqwen.so`, ABI v2) with streaming
//! 24 kHz -> 16 kHz resampling, instant barge-in cancellation, and audio encoding.

use anyhow::{Context, Result, anyhow, bail};
use libloading::Library;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

pub const OUTPUT_SAMPLE_RATE: u32 = 16_000;
const QWEN_NATIVE_SR: f64 = 24_000.0;
const QT_ABI_VERSION: c_int = 2;
const QT_STATUS_OK: c_int = 0;
const QT_STATUS_CANCELLED: c_int = -5;

type QtCancelCb = extern "C" fn(*mut c_void) -> bool;
type QtAudioChunkCb = extern "C" fn(*const f32, c_int, *mut c_void) -> bool;

#[repr(C)]
struct QtAudio {
    samples: *mut f32,
    n_samples: c_int,
    sample_rate: c_int,
    channels: c_int,
}

impl Default for QtAudio {
    fn default() -> Self {
        Self {
            samples: std::ptr::null_mut(),
            n_samples: 0,
            sample_rate: 0,
            channels: 0,
        }
    }
}

#[repr(C)]
struct QtInitParams {
    abi_version: c_int,
    talker_path: *const c_char,
    codec_path: *const c_char,
    use_fa: bool,
    clamp_fp16: bool,
}

#[repr(C)]
struct QtTTSParams {
    abi_version: c_int,
    text: *const c_char,
    lang: *const c_char,
    instruct: *const c_char,
    speaker: *const c_char,
    ref_audio_24k: *const f32,
    ref_n_samples: c_int,
    ref_text: *const c_char,
    seed: i64,
    max_new_tokens: c_int,
    do_sample: bool,
    temperature: f32,
    top_k: c_int,
    top_p: f32,
    repetition_penalty: f32,
    subtalker_do_sample: bool,
    subtalker_temperature: f32,
    subtalker_top_k: c_int,
    subtalker_top_p: f32,
    dump_dir: *const c_char,
    cancel: Option<QtCancelCb>,
    cancel_user_data: *mut c_void,
    on_chunk: Option<QtAudioChunkCb>,
    on_chunk_user_data: *mut c_void,
    codec_chunk_sec: f32,
    codec_left_context_sec: f32,
    ref_spk_emb: *const f32,
    ref_spk_dim: c_int,
    ref_codes: *const i32,
    ref_t: c_int,
}

type FnLastError = unsafe extern "C" fn() -> *const c_char;
type FnInitDefaultParams = unsafe extern "C" fn(*mut QtInitParams);
type FnTtsDefaultParams = unsafe extern "C" fn(*mut QtTTSParams);
type FnInit = unsafe extern "C" fn(*const QtInitParams) -> *mut c_void;
type FnFree = unsafe extern "C" fn(*mut c_void);
type FnSynthesize =
    unsafe extern "C" fn(*mut c_void, *const QtTTSParams, *mut QtAudio) -> c_int;
type FnAudioFree = unsafe extern "C" fn(*mut QtAudio);
type FnNSpeakers = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnSpeakerName = unsafe extern "C" fn(*mut c_void, c_int) -> *const c_char;

struct QwenInner {
    _lib: Library,
    ctx: *mut c_void,
    fn_last_error: FnLastError,
    fn_tts_default_params: FnTtsDefaultParams,
    fn_synthesize: FnSynthesize,
    fn_audio_free: FnAudioFree,
    fn_free: FnFree,
}

// QwenInner is protected by a Mutex inside QwenTts; all CUDA/GGML calls are serialized.
unsafe impl Send for QwenInner {}

impl Drop for QwenInner {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self.fn_free)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

pub struct QwenTts {
    inner: Mutex<QwenInner>,
    speakers: Vec<String>,
    default_speaker: String,
    model_name: String,
}

impl QwenTts {
    pub fn load(
        lib_path: &Path,
        talker_gguf: &Path,
        codec_gguf: &Path,
        default_speaker: &str,
    ) -> Result<Self> {
        for p in [lib_path, talker_gguf, codec_gguf] {
            if !p.exists() {
                bail!("Qwen3-TTS asset missing: {}", p.display());
            }
        }

        unsafe {
            let lib = Library::new(lib_path)
                .with_context(|| format!("failed to dlopen {}", lib_path.display()))?;

            let fn_last_error: FnLastError = *lib
                .get::<FnLastError>(b"qt_last_error\0")
                .context("missing symbol qt_last_error")?;
            let fn_init_default: FnInitDefaultParams = *lib
                .get::<FnInitDefaultParams>(b"qt_init_default_params\0")
                .context("missing symbol qt_init_default_params")?;
            let fn_tts_default_params: FnTtsDefaultParams = *lib
                .get::<FnTtsDefaultParams>(b"qt_tts_default_params\0")
                .context("missing symbol qt_tts_default_params")?;
            let fn_init: FnInit = *lib
                .get::<FnInit>(b"qt_init\0")
                .context("missing symbol qt_init")?;
            let fn_free: FnFree = *lib
                .get::<FnFree>(b"qt_free\0")
                .context("missing symbol qt_free")?;
            let fn_synthesize: FnSynthesize = *lib
                .get::<FnSynthesize>(b"qt_synthesize\0")
                .context("missing symbol qt_synthesize")?;
            let fn_audio_free: FnAudioFree = *lib
                .get::<FnAudioFree>(b"qt_audio_free\0")
                .context("missing symbol qt_audio_free")?;

            let talker_c = CString::new(talker_gguf.to_string_lossy().as_bytes())?;
            let codec_c = CString::new(codec_gguf.to_string_lossy().as_bytes())?;

            let mut init: QtInitParams = std::mem::zeroed();
            fn_init_default(&mut init);
            init.abi_version = QT_ABI_VERSION;
            init.talker_path = talker_c.as_ptr();
            init.codec_path = codec_c.as_ptr();
            init.use_fa = true;
            init.clamp_fp16 = false;

            let ctx = fn_init(&init);
            if ctx.is_null() {
                let err_ptr = fn_last_error();
                let msg = if err_ptr.is_null() {
                    "unknown error".to_string()
                } else {
                    CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
                };
                bail!("qt_init failed: {msg}");
            }

            let mut speakers = Vec::new();
            if let (Ok(fn_n), Ok(fn_name)) = (
                lib.get::<FnNSpeakers>(b"qt_n_speakers\0"),
                lib.get::<FnSpeakerName>(b"qt_speaker_name\0"),
            ) {
                let count = fn_n(ctx);
                for i in 0..count {
                    let name_ptr = fn_name(ctx, i);
                    if !name_ptr.is_null() {
                        speakers.push(CStr::from_ptr(name_ptr).to_string_lossy().into_owned());
                    }
                }
            }
            if speakers.is_empty() {
                speakers.push(default_speaker.to_string());
            }

            let inner = QwenInner {
                _lib: lib,
                ctx,
                fn_last_error,
                fn_tts_default_params,
                fn_synthesize,
                fn_audio_free,
                fn_free,
            };

            let tts = Self {
                inner: Mutex::new(inner),
                speakers,
                default_speaker: default_speaker.to_string(),
                model_name: "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice".to_string(),
            };

            // Warm up CUDA graphs once at startup so first real turn has low TTFA.
            let cancel = AtomicBool::new(false);
            let _ = tts.synthesize_streaming("Ready.", None, None, &cancel, |_| true);
            Ok(tts)
        }
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn speakers(&self) -> &[String] {
        &self.speakers
    }

    pub fn resolve_voice(&self, requested: &str) -> Option<String> {
        let req_lower = requested.to_lowercase();
        self.speakers
            .iter()
            .find(|s| s.to_lowercase() == req_lower)
            .cloned()
    }

    /// Synthesize text and invoke `on_pcm16_16k` for each streamed chunk of
    /// 16 kHz mono signed 16-bit LE PCM bytes. Returns `Ok(true)` if completed
    /// or `Ok(false)` if cancelled.
    pub fn synthesize_streaming<F>(
        &self,
        text: &str,
        voice: Option<&str>,
        instruct: Option<&str>,
        cancel: &AtomicBool,
        mut on_pcm16_16k: F,
    ) -> Result<bool>
    where
        F: FnMut(&[u8]) -> bool,
    {
        let text_trimmed = text.trim();
        if text_trimmed.is_empty() {
            return Ok(true);
        }

        let speaker_str = voice
            .and_then(|v| self.resolve_voice(v))
            .unwrap_or_else(|| self.default_speaker.clone());

        let text_c = CString::new(text_trimmed)?;
        let speaker_c = CString::new(speaker_str)?;
        let lang_c = CString::new("auto")?;
        let instruct_c = instruct
            .filter(|s| !s.trim().is_empty())
            .map(CString::new)
            .transpose()?;

        struct ChunkState<'a, F: FnMut(&[u8]) -> bool> {
            cancel: &'a AtomicBool,
            callback: &'a mut F,
            resampler: LinearResampler,
        }

        extern "C" fn cancel_trampoline(user_data: *mut c_void) -> bool {
            let flag = unsafe { &*(user_data as *const AtomicBool) };
            flag.load(Ordering::Relaxed)
        }

        extern "C" fn chunk_trampoline<F: FnMut(&[u8]) -> bool>(
            samples: *const f32,
            n_samples: c_int,
            user_data: *mut c_void,
        ) -> bool {
            if samples.is_null() || n_samples <= 0 {
                return true;
            }
            let st = unsafe { &mut *(user_data as *mut ChunkState<'_, F>) };
            if st.cancel.load(Ordering::Relaxed) {
                return false;
            }
            let slice = unsafe { std::slice::from_raw_parts(samples, n_samples as usize) };
            let pcm16 = st.resampler.push_24k_to_16k_pcm16le(slice);
            if pcm16.is_empty() {
                return true;
            }
            (st.callback)(&pcm16)
        }

        let mut chunk_state = ChunkState {
            cancel,
            callback: &mut on_pcm16_16k,
            resampler: LinearResampler::new(QWEN_NATIVE_SR, OUTPUT_SAMPLE_RATE as f64),
        };

        let guard = self.inner.lock().unwrap();
        unsafe {
            let mut params: QtTTSParams = std::mem::zeroed();
            (guard.fn_tts_default_params)(&mut params);
            params.abi_version = QT_ABI_VERSION;
            params.text = text_c.as_ptr();
            params.lang = lang_c.as_ptr();
            params.speaker = speaker_c.as_ptr();
            if let Some(ref ic) = instruct_c {
                params.instruct = ic.as_ptr();
            }
            params.codec_chunk_sec = 0.64; // 8 frames @ 12.5 Hz (~640 ms chunks)
            params.cancel = Some(cancel_trampoline);
            params.cancel_user_data = (cancel as *const AtomicBool) as *mut c_void;
            params.on_chunk = Some(chunk_trampoline::<F>);
            params.on_chunk_user_data = (&mut chunk_state as *mut ChunkState<'_, F>) as *mut c_void;

            let mut audio = QtAudio::default();
            let status = (guard.fn_synthesize)(guard.ctx, &params, &mut audio);
            (guard.fn_audio_free)(&mut audio);

            if status == QT_STATUS_CANCELLED || cancel.load(Ordering::Relaxed) {
                return Ok(false);
            }
            if status != QT_STATUS_OK {
                let err_ptr = (guard.fn_last_error)();
                let msg = if err_ptr.is_null() {
                    format!("status {status}")
                } else {
                    CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
                };
                return Err(anyhow!("qt_synthesize failed: {msg}"));
            }
        }
        Ok(true)
    }

    /// Synthesize a complete utterance into 16 kHz mono signed 16-bit LE PCM bytes.
    pub fn synthesize_full(
        &self,
        text: &str,
        voice: Option<&str>,
        instruct: Option<&str>,
    ) -> Result<Vec<u8>> {
        let cancel = AtomicBool::new(false);
        let mut out = Vec::new();
        self.synthesize_streaming(text, voice, instruct, &cancel, |chunk| {
            out.extend_from_slice(chunk);
            true
        })?;
        Ok(out)
    }
}

/// Stateful linear resampler for streaming 24 kHz -> 16 kHz without chunk-boundary clicks.
struct LinearResampler {
    ratio: f64, // src_sr / dst_sr (1.5 for 24k -> 16k)
    pos: f64,
    prev_sample: f32,
    has_prev: bool,
}

impl LinearResampler {
    fn new(src_sr: f64, dst_sr: f64) -> Self {
        Self {
            ratio: src_sr / dst_sr,
            pos: 0.0,
            prev_sample: 0.0,
            has_prev: false,
        }
    }

    fn push_24k_to_16k_pcm16le(&mut self, input: &[f32]) -> Vec<u8> {
        if input.is_empty() {
            return Vec::new();
        }
        let n = input.len();
        let est_out = ((n as f64 / self.ratio).ceil() as usize + 2) * 2;
        let mut out = Vec::with_capacity(est_out);

        while self.pos < n as f64 {
            let idx = self.pos.floor() as isize;
            let frac = (self.pos - idx as f64) as f32;
            let s0 = if idx < 0 {
                if self.has_prev { self.prev_sample } else { input[0] }
            } else {
                input[idx as usize]
            };
            let s1_idx = (idx + 1).max(0) as usize;
            let s1 = if s1_idx < n { input[s1_idx] } else { s0 };
            let sample = (s0 + (s1 - s0) * frac).clamp(-1.0, 1.0);
            let q = (sample * 32767.0).round() as i16;
            out.extend_from_slice(&q.to_le_bytes());
            self.pos += self.ratio;
        }

        self.pos -= n as f64;
        self.prev_sample = input[n - 1];
        self.has_prev = true;
        out
    }
}

/// Encode 16 kHz mono signed 16-bit LE PCM into the requested OpenAI TTS format.
pub fn encode_audio(pcm16_16k: &[u8], fmt: &str, speed: f32) -> Result<(Vec<u8>, &'static str)> {
    let unity_speed = (speed - 1.0).abs() < 1e-4;
    if unity_speed && fmt == "pcm" {
        return Ok((pcm16_16k.to_vec(), "application/octet-stream"));
    }
    if unity_speed && fmt == "wav" {
        return Ok((wrap_wav_pcm16(pcm16_16k, OUTPUT_SAMPLE_RATE), "audio/wav"));
    }

    let (container, codec, mime) = match fmt {
        "pcm" => ("s16le", "pcm_s16le", "application/octet-stream"),
        "wav" => ("wav", "pcm_s16le", "audio/wav"),
        "mp3" => ("mp3", "libmp3lame", "audio/mpeg"),
        "opus" => ("ogg", "libopus", "audio/ogg"),
        "aac" => ("adts", "aac", "audio/aac"),
        "flac" => ("flac", "flac", "audio/flac"),
        other => bail!("unsupported response_format: {other}"),
    };

    let mut args: Vec<String> = vec![
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-f".into(),
        "s16le".into(),
        "-ar".into(),
        OUTPUT_SAMPLE_RATE.to_string(),
        "-ac".into(),
        "1".into(),
        "-i".into(),
        "pipe:0".into(),
    ];

    if !unity_speed {
        let mut s = speed.clamp(0.25, 4.0);
        let mut factors = Vec::new();
        while s < 0.5 {
            factors.push("atempo=0.5".to_string());
            s /= 0.5;
        }
        while s > 2.0 {
            factors.push("atempo=2".to_string());
            s /= 2.0;
        }
        factors.push(format!("atempo={s:.4}"));
        args.push("-af".into());
        args.push(factors.join(","));
    }

    args.extend([
        "-c:a".into(),
        codec.into(),
        "-f".into(),
        container.into(),
        "pipe:1".into(),
    ]);

    let mut child = Command::new("ffmpeg")
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg for TTS audio encoding")?;

    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        stdin.write_all(pcm16_16k)?;
    }

    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffmpeg exited with {}: {}", output.status, stderr.trim());
    }
    Ok((output.stdout, mime))
}

fn wrap_wav_pcm16(pcm: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = pcm.len() as u32;
    let byte_rate = sample_rate * 2;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes()); // block align
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}
