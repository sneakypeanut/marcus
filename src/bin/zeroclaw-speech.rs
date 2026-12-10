use anyhow::Result;
use clap::Parser;
use std::net::SocketAddr;
use std::path::PathBuf;
use marcus::speech::{SpeechServerConfig, run_server};

#[derive(Debug, Parser)]
#[command(
    name = "zeroclaw-speech",
    about = "Native Rust speech-to-speech server (Silero VAD + Parakeet TDT ONNX + Qwen3-TTS GGML/CUDA)"
)]
struct Args {
    /// Realtime WebSocket bind address
    #[arg(long, default_value = "0.0.0.0:8765")]
    ws_bind: SocketAddr,

    /// Loopback HTTP OpenAI TTS bind address
    #[arg(long, default_value = "127.0.0.1:8766")]
    tts_bind: SocketAddr,

    /// OpenAI-compatible chat completions base URL (ZeroClaw voice shim)
    #[arg(long, default_value = "http://127.0.0.1:9119/v1")]
    llm_base_url: String,

    /// Model name sent to the LLM shim
    #[arg(long, default_value = "zeroclaw-voice")]
    llm_model: String,

    /// Default Qwen3-TTS speaker voice
    #[arg(long, default_value = "Aiden")]
    voice: String,

    /// Directory containing vad/, parakeet-tdt-0.6b-v3/, and qwen3-tts/
    #[arg(long)]
    models_dir: Option<PathBuf>,

    /// Path to libqwen.so (qwentts.cpp GGML/CUDA shared library)
    #[arg(long)]
    qwen_lib: Option<PathBuf>,

    /// CPU threads for Parakeet TDT ONNX inference
    #[arg(long, default_value_t = 8)]
    stt_threads: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let defaults = SpeechServerConfig::default();
    let cfg = SpeechServerConfig {
        ws_bind: args.ws_bind,
        tts_bind: args.tts_bind,
        llm_base_url: args.llm_base_url,
        llm_model: args.llm_model,
        voice: args.voice,
        models_dir: args.models_dir.unwrap_or(defaults.models_dir),
        qwen_lib_path: args.qwen_lib.unwrap_or(defaults.qwen_lib_path),
        stt_threads: args.stt_threads,
    };

    run_server(cfg).await
}
