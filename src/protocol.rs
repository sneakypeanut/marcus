use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallState {
    Idle,
    Connecting,
    Live,
    Muted,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallSource {
    Desktop,
    Phone,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptRole {
    User,
    Assistant,
    Tool,
    System,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptEntry {
    pub id: String,
    pub timestamp: DateTime<Utc>,
    pub source: CallSource,
    pub role: TranscriptRole,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackgroundTask {
    pub id: String,
    pub session_id: String,
    pub prompt: String,
    pub status: TaskStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub tool_events: Vec<String>,
    pub summary: Option<String>,
    pub output: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A2uiSurface {
    pub surface_id: String,
    pub catalog_id: String,
    pub components: Vec<serde_json::Value>,
    pub data_model: serde_json::Value,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A2uiActionPayload {
    pub surface_id: String,
    pub action_name: String,
    #[serde(default)]
    pub context: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppStateSnapshot {
    pub call_state: CallState,
    pub call_source: Option<CallSource>,
    pub voice_session_id: String,
    pub last_error: Option<String>,
    pub active_tasks: usize,
    pub tasks: Vec<BackgroundTask>,
    pub transcript: Vec<TranscriptEntry>,
    #[serde(default)]
    pub surfaces: Vec<A2uiSurface>,
    #[serde(default)]
    pub avatar_mode: String,
    #[serde(default = "default_true")]
    pub captions_enabled: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonEvent {
    CallStateChanged {
        state: CallState,
        source: Option<CallSource>,
        error: Option<String>,
    },
    TranscriptAppended {
        entry: TranscriptEntry,
    },
    TaskUpdated {
        task: BackgroundTask,
    },
    SessionReset {
        voice_session_id: String,
    },
    ProactiveAnnouncement {
        task_id: String,
        text: String,
    },
    A2uiUpdated {
        surface: A2uiSurface,
    },
    A2uiDeleted {
        surface_id: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum IpcCommand {
    Status,
    CallStart,
    CallStop,
    CallToggle,
    CallMuteToggle,
    HandoffToPhone,
    DispatchTask { prompt: String },
    DelegateCode { prompt: String, cwd: Option<String> },
    LaunchApp { command: String },
    /// Switch the on-screen avatar between wallpaper and floating overlay.
    AvatarMode { mode: String },
    A2uiAction(A2uiActionPayload),
    CancelTask { id: String },
    /// Send more instructions to a running background task.
    SteerTask { id: String, prompt: String },
    ResetSession,
    CancelSpeech,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcResponse {
    pub ok: bool,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<AppStateSnapshot>,
}
