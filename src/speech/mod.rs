//! Native Rust speech-to-speech engine (`zeroclaw-speech`):
//! - Silero VAD v5 (`ort` ONNX)
//! - NVIDIA Parakeet TDT 0.6B v3 (`ort` int8 ONNX, zero PyTorch, zero GPU VRAM)
//! - Qwen3-TTS 1.7B (`libqwen.so` GGML/CUDA via FFI)
//! - OpenAI Realtime WebSocket (`:8765`) + OpenAI HTTP TTS (`:8766`)

pub mod server;
pub mod stt;
pub mod tts;
pub mod vad;

use anyhow::{Context, Result, anyhow};
use ort::environment::Environment;
use server::{SpeechAppState, http_tts_router, realtime_ws_router};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use stt::ParakeetStt;
use tokio::sync::Semaphore;
use tracing::info;
use tts::QwenTts;

static ORT_ENV: OnceLock<Arc<Environment>> = OnceLock::new();

pub(crate) fn shared_ort_env() -> Result<Arc<Environment>> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(Arc::clone(env));
    }
    let env = Arc::new(
        ort::init()
            .build()
            .map_err(|e| anyhow!("ort init failed: {e}"))?,
    );
    let _ = ORT_ENV.set(Arc::clone(&env));
    Ok(Arc::clone(ORT_ENV.get().unwrap()))
}

#[derive(Debug, Clone)]
pub struct SpeechServerConfig {
    pub ws_bind: SocketAddr,
    pub tts_bind: SocketAddr,
    pub llm_base_url: String,
    pub llm_model: String,
    pub voice: String,
    pub models_dir: PathBuf,
    pub qwen_lib_path: PathBuf,
    pub stt_threads: usize,
}

impl Default for SpeechServerConfig {
    fn default() -> Self {
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
        Self {
            ws_bind: "0.0.0.0:8765".parse().unwrap(),
            tts_bind: "127.0.0.1:8766".parse().unwrap(),
            llm_base_url: "http://127.0.0.1:9119/v1".to_string(),
            llm_model: "zeroclaw-voice".to_string(),
            voice: "Aiden".to_string(),
            models_dir: home.join(".local/share/zeroclaw-speech/models"),
            qwen_lib_path: home.join(".local/lib/zeroclaw-speech/libqwen.so"),
            stt_threads: 8,
        }
    }
}

pub async fn run_server(cfg: SpeechServerConfig) -> Result<()> {
    let vad_model = cfg.models_dir.join("vad/silero_vad.onnx");
    let stt_dir = cfg.models_dir.join("parakeet-tdt-0.6b-v3");
    let talker_gguf = cfg
        .models_dir
        .join("qwen3-tts/qwen-talker-1.7b-customvoice-Q8_0.gguf");
    let codec_gguf = cfg
        .models_dir
        .join("qwen3-tts/qwen-tokenizer-12hz-BF16.gguf");

    info!(stt_dir = %stt_dir.display(), "loading Parakeet TDT ONNX STT");
    let stt = Arc::new(ParakeetStt::load(&stt_dir, cfg.stt_threads)?);

    info!(talker = %talker_gguf.display(), "loading Qwen3-TTS GGML/CUDA");
    let tts = Arc::new(QwenTts::load(
        &cfg.qwen_lib_path,
        &talker_gguf,
        &codec_gguf,
        &cfg.voice,
    )?);
    info!(speakers = ?tts.speakers(), "Qwen3-TTS ready");

    let state = Arc::new(SpeechAppState {
        stt,
        tts,
        vad_model_path: vad_model,
        llm_base_url: cfg.llm_base_url,
        llm_model: cfg.llm_model,
        default_voice: cfg.voice,
        http_client: reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()?,
        http_tts_sem: Arc::new(Semaphore::new(4)),
    });

    let ws_listener = tokio::net::TcpListener::bind(cfg.ws_bind)
        .await
        .with_context(|| format!("failed to bind realtime WS on {}", cfg.ws_bind))?;
    let tts_listener = tokio::net::TcpListener::bind(cfg.tts_bind)
        .await
        .with_context(|| format!("failed to bind HTTP TTS on {}", cfg.tts_bind))?;

    info!(
        ws = %cfg.ws_bind,
        tts = %cfg.tts_bind,
        "zeroclaw-speech listening"
    );

    let ws_app = realtime_ws_router(Arc::clone(&state));
    let tts_app = http_tts_router(state);

    tokio::try_join!(
        async { axum::serve(ws_listener, ws_app).await.context("WS server failed") },
        async { axum::serve(tts_listener, tts_app).await.context("HTTP TTS server failed") },
    )?;

    Ok(())
}
