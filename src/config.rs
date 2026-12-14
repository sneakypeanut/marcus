use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub gateway: GatewayConfig,
    pub shim: ShimConfig,
    pub realtime: RealtimeConfig,
    pub audio: AudioConfig,
    pub speaker: SpeakerConfig,
    pub wake_word: WakeWordConfig,
    pub sip: SipConfig,
    pub coding_agents: CodingAgentsConfig,
    pub viewer: ViewerConfig,
    pub ipc: IpcConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GatewayConfig {
    pub ws_url: String,
    pub token_file: String,
    pub voice_agent: String,
    pub voice_session_id: String,
    pub worker_agent: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ShimConfig {
    pub bind: String,
    pub model_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RealtimeConfig {
    pub ws_url: String,
    pub tts_url: String,
    pub tts_model: String,
    pub tts_voice: String,
    pub sample_rate: u32,
    pub channels: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub echo_cancel: bool,
    /// Half-duplex echo guard tail in milliseconds after TTS playback stops
    /// (prevents Bluetooth speaker latency from leaking back into USB mics; 0 disables).
    pub echo_guard_ms: u64,
    /// End a desktop call after this many seconds with no speech or reply, so
    /// room audio stops reaching the agent (0 keeps calls open).
    pub idle_timeout_secs: u64,
    pub call_lock_file: String,
    pub saved_defaults_file: String,
    pub exclude_prefixes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeakerConfig {
    /// Enable live speaker-verification gate (drops non-owner voices before reaching realtime WS)
    pub enabled: bool,
    /// Cosine similarity threshold (0.0..=1.0). Higher = stricter (0.55..0.68 typical).
    pub threshold: f32,
    /// Path to enrolled voiceprint JSON (created by `marcus enroll`)
    pub voiceprint_path: String,
    /// Path to WeSpeaker CAM++ ONNX model (auto-downloaded by `marcus enroll` if absent)
    pub model_path: String,
    /// Rolling audio window in milliseconds used to score each utterance
    pub window_ms: u32,
    /// Keep gate open for this many ms after a verified match so pauses don't clip words
    pub hold_open_ms: u64,
    /// Minimum RMS energy (0.0..=1.0) to treat audio as speech rather than silence
    pub min_rms: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WakeWordConfig {
    /// Enable always-on local wake word listener when no call is active
    pub enabled: bool,
    /// Path to the enrolled wakeword model (`marcus wake-enroll`)
    pub model_path: String,
    /// Detection confidence threshold (0.0..=1.0; 0.50 typical)
    pub threshold: f32,
    /// Averaged score threshold (0.0..=1.0; 0.25 typical)
    pub averaged_threshold: f32,
    /// Cooldown in milliseconds after a trigger before listening again
    pub cooldown_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SipConfig {
    /// Directory containing the pjsua binary and lib/ folder
    pub pjsua_dir: String,
    /// Config file passed to inbound pjsua
    pub inbound_config: String,
    /// Config file passed to outbound pjsua calls
    pub outbound_config: String,
    /// Env file containing IPHONE_SIP_URI=<uri> (used if allowed_caller_uri is empty)
    pub env_file: String,
    /// Explicit allowed caller SIP URI (overrides env_file if non-empty)
    pub allowed_caller_uri: String,
    /// Optional greeting WAV played into zc_local when an inbound call connects
    pub greeting_wav: String,
    /// Virtual PipeWire sink names for SIP audio routing
    pub remote_sink: String,
    pub local_sink: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CodingAgentsConfig {
    /// Priority-ordered coding agent CLIs to try (falls back to next if unavailable or out of quota)
    pub priority: Vec<String>,
    /// Default working directory when no --cwd is specified
    pub default_cwd: String,
    /// Terminal launcher command used to display the coding agent on screen
    pub terminal_cmd: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewerConfig {
    pub bind: String,
    pub transcript_path: String,
    pub open_on_call: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IpcConfig {
    pub socket_path: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            gateway: GatewayConfig::default(),
            shim: ShimConfig::default(),
            realtime: RealtimeConfig::default(),
            audio: AudioConfig::default(),
            speaker: SpeakerConfig::default(),
            wake_word: WakeWordConfig::default(),
            sip: SipConfig::default(),
            coding_agents: CodingAgentsConfig::default(),
            viewer: ViewerConfig::default(),
            ipc: IpcConfig::default(),
        }
    }
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            ws_url: "ws://127.0.0.1:42617/ws/chat".to_string(),
            token_file: "~/.zeroclaw/voice/token".to_string(),
            voice_agent: "voice".to_string(),
            voice_session_id: "voice-live".to_string(),
            worker_agent: "omarchy".to_string(),
        }
    }
}

impl Default for ShimConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:9119".to_string(),
            model_name: "conduit".to_string(),
        }
    }
}

impl Default for RealtimeConfig {
    fn default() -> Self {
        Self {
            ws_url: "ws://127.0.0.1:8765/v1/realtime".to_string(),
            tts_url: "http://127.0.0.1:8766/v1/audio/speech".to_string(),
            tts_model: "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice".to_string(),
            tts_voice: "Aiden".to_string(),
            sample_rate: 16000,
            channels: 1,
        }
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            echo_cancel: true,
            echo_guard_ms: 0,
            idle_timeout_secs: 45,
            call_lock_file: "~/.zeroclaw/voice/call.lock".to_string(),
            saved_defaults_file: "~/.zeroclaw/voice/saved_defaults".to_string(),
            exclude_prefixes: vec!["zc_".to_string()],
        }
    }
}

impl Default for SpeakerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: 0.58,
            voiceprint_path: "~/.config/zeroclaw-voice/voiceprint.json".to_string(),
            model_path: "~/.local/share/zeroclaw-voice/models/wespeaker_en_voxceleb_CAM++.onnx"
                .to_string(),
            window_ms: 1500,
            // Long holds let other voices in the room through after the owner speaks.
            hold_open_ms: 1200,
            min_rms: 0.008,
        }
    }
}

impl Default for WakeWordConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model_path: "~/.config/zeroclaw-voice/wakeword.json".to_string(),
            threshold: 0.72,
            averaged_threshold: 0.65,
            cooldown_ms: 3000,
        }
    }
}

impl Default for SipConfig {
    fn default() -> Self {
        Self {
            pjsua_dir: "~/.zeroclaw/pjsua".to_string(),
            inbound_config: "~/.zeroclaw/voice/pjsua-in-default.cfg".to_string(),
            outbound_config: "~/.zeroclaw/pjsua/pjsua-voice.cfg".to_string(),
            env_file: "~/.zeroclaw/migration.env".to_string(),
            allowed_caller_uri: String::new(),
            greeting_wav: "~/.zeroclaw/voice/greeting.wav".to_string(),
            remote_sink: "zc_remote".to_string(),
            local_sink: "zc_local".to_string(),
        }
    }
}

impl Default for CodingAgentsConfig {
    fn default() -> Self {
        Self {
            priority: vec![
                "agy".to_string(),
                "grok".to_string(),
                "amp".to_string(),
                "copilot".to_string(),
                "opencode".to_string(),
            ],
            default_cwd: "~".to_string(),
            terminal_cmd: "omarchy-launch-terminal".to_string(),
        }
    }
}

impl Default for ViewerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:9120".to_string(),
            transcript_path: "~/.local/state/zeroclaw-voice/transcript.md".to_string(),
            open_on_call: true,
        }
    }
}

impl Default for IpcConfig {
    fn default() -> Self {
        Self {
            socket_path: "$XDG_RUNTIME_DIR/zeroclaw-voice.sock".to_string(),
        }
    }
}

impl Config {
    pub fn default_path() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("zeroclaw-voice")
            .join("config.toml")
    }

    pub fn load(path: Option<&Path>) -> Result<Self> {
        let p = path
            .map(PathBuf::from)
            .unwrap_or_else(Self::default_path);
        if !p.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(&p)
            .with_context(|| format!("failed to read config at {}", p.display()))?;
        let cfg: Config = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML config at {}", p.display()))?;
        Ok(cfg)
    }

    pub fn read_gateway_token(&self) -> Result<String> {
        let path = expand_path(&self.gateway.token_file);
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read gateway token from {}", path.display()))?;
        Ok(raw.trim().to_string())
    }

    pub fn socket_path(&self) -> PathBuf {
        expand_path(&self.ipc.socket_path)
    }

    pub fn transcript_path(&self) -> PathBuf {
        expand_path(&self.viewer.transcript_path)
    }

    pub fn call_lock_path(&self) -> PathBuf {
        expand_path(&self.audio.call_lock_file)
    }

    pub fn saved_defaults_path(&self) -> PathBuf {
        expand_path(&self.audio.saved_defaults_file)
    }

    pub fn voiceprint_path(&self) -> PathBuf {
        expand_path(&self.speaker.voiceprint_path)
    }

    pub fn speaker_model_path(&self) -> PathBuf {
        expand_path(&self.speaker.model_path)
    }

    pub fn wake_model_path(&self) -> PathBuf {
        expand_path(&self.wake_word.model_path)
    }
}

pub fn expand_path(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    }
    if let Some(rest) = raw.strip_prefix("$XDG_RUNTIME_DIR/") {
        if let Ok(rt) = std::env::var("XDG_RUNTIME_DIR") {
            return PathBuf::from(rt).join(rest);
        }
        return PathBuf::from("/tmp").join(rest);
    }
    PathBuf::from(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_loads_cleanly() {
        let cfg = Config::default();
        assert_eq!(cfg.shim.bind, "127.0.0.1:9119");
        assert_eq!(cfg.viewer.bind, "127.0.0.1:9120");
        assert!(cfg.audio.echo_cancel);
    }

    #[test]
    fn expands_tilde_and_runtime_dir() {
        let p = expand_path("~/foo/bar");
        assert!(p.ends_with("foo/bar"));
        assert!(!p.to_string_lossy().starts_with('~'));
    }
}
