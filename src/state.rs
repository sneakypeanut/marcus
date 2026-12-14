use crate::protocol::{
    A2uiSurface, AppStateSnapshot, BackgroundTask, CallSource, CallState, DaemonEvent, TaskStatus,
    TranscriptEntry, TranscriptRole,
};
use chrono::Utc;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use tokio::sync::broadcast;
use uuid::Uuid;

#[derive(Clone)]
pub struct SharedState {
    inner: Arc<RwLock<StateInner>>,
    events: broadcast::Sender<DaemonEvent>,
    transcript_path: PathBuf,
}

struct StateInner {
    call_state: CallState,
    call_source: Option<CallSource>,
    voice_session_id: String,
    last_error: Option<String>,
    tasks: HashMap<String, BackgroundTask>,
    task_order: Vec<String>,
    transcript: Vec<TranscriptEntry>,
    surfaces: HashMap<String, A2uiSurface>,
    surface_order: Vec<String>,
    /// Things the voice agent should learn on its next turn, such as finished
    /// background tasks, because they happened outside its session.
    voice_notes: Vec<String>,
}

impl SharedState {
    pub fn new(voice_session_id: String, transcript_path: PathBuf) -> Self {
        let (events, _) = broadcast::channel(256);
        Self {
            inner: Arc::new(RwLock::new(StateInner {
                call_state: CallState::Idle,
                call_source: None,
                voice_session_id,
                last_error: None,
                tasks: HashMap::new(),
                task_order: Vec::new(),
                transcript: Vec::new(),
                surfaces: HashMap::new(),
                surface_order: Vec::new(),
                voice_notes: Vec::new(),
            })),
            events,
            transcript_path,
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<DaemonEvent> {
        self.events.subscribe()
    }

    pub fn emit(&self, event: DaemonEvent) {
        let _ = self.events.send(event);
    }

    pub fn snapshot(&self) -> AppStateSnapshot {
        let g = self.inner.read().unwrap();
        let tasks: Vec<BackgroundTask> = g
            .task_order
            .iter()
            .filter_map(|id| g.tasks.get(id).cloned())
            .collect();
        let active_tasks = tasks
            .iter()
            .filter(|t| matches!(t.status, TaskStatus::Queued | TaskStatus::Running))
            .count();
        let surfaces: Vec<A2uiSurface> = g
            .surface_order
            .iter()
            .filter_map(|id| g.surfaces.get(id).cloned())
            .collect();
        AppStateSnapshot {
            call_state: g.call_state,
            call_source: g.call_source,
            voice_session_id: g.voice_session_id.clone(),
            last_error: g.last_error.clone(),
            active_tasks,
            tasks,
            transcript: g.transcript.clone(),
            surfaces,
            avatar_mode: crate::avatar_telemetry::current_display_mode(),
            captions_enabled: crate::avatar_telemetry::current_captions_enabled(),
        }
    }

    pub fn push_voice_note(&self, note: String) {
        let mut g = self.inner.write().unwrap();
        g.voice_notes.push(note);
        // Only recent context is useful; keep the next prompt short.
        if g.voice_notes.len() > 5 {
            let drain = g.voice_notes.len() - 5;
            g.voice_notes.drain(0..drain);
        }
    }

    pub fn take_voice_notes(&self) -> Vec<String> {
        std::mem::take(&mut self.inner.write().unwrap().voice_notes)
    }

    pub fn voice_session_id(&self) -> String {
        self.inner.read().unwrap().voice_session_id.clone()
    }

    pub fn reset_session(&self, base_prefix: &str) -> String {
        let new_id = format!("{}-{}", base_prefix, &Uuid::new_v4().to_string()[..8]);
        {
            let mut g = self.inner.write().unwrap();
            g.voice_session_id = new_id.clone();
        }
        self.emit(DaemonEvent::SessionReset {
            voice_session_id: new_id.clone(),
        });
        new_id
    }

    pub fn set_call_state(
        &self,
        state: CallState,
        source: Option<CallSource>,
        error: Option<String>,
    ) {
        {
            let mut g = self.inner.write().unwrap();
            g.call_state = state;
            g.call_source = source;
            g.last_error = error.clone();
        }
        self.emit(DaemonEvent::CallStateChanged {
            state,
            source,
            error,
        });
    }

    pub fn append_transcript(
        &self,
        source: CallSource,
        role: TranscriptRole,
        content: String,
        task_id: Option<String>,
    ) -> TranscriptEntry {
        let entry = TranscriptEntry {
            id: Uuid::new_v4().to_string(),
            timestamp: Utc::now(),
            source,
            role,
            content,
            task_id,
        };
        {
            let mut g = self.inner.write().unwrap();
            g.transcript.push(entry.clone());
            if g.transcript.len() > 500 {
                let drain = g.transcript.len() - 500;
                g.transcript.drain(0..drain);
            }
        }
        let _ = append_markdown_line(&self.transcript_path, &entry);
        self.emit(DaemonEvent::TranscriptAppended {
            entry: entry.clone(),
        });
        entry
    }

    pub fn upsert_task(&self, task: BackgroundTask) {
        {
            let mut g = self.inner.write().unwrap();
            if !g.tasks.contains_key(&task.id) {
                g.task_order.push(task.id.clone());
            }
            g.tasks.insert(task.id.clone(), task.clone());
            // Keep memory bounded while never evicting active tasks.
            if g.task_order.len() > 100 {
                let mut idx = 0;
                while g.task_order.len() > 100 && idx < g.task_order.len() {
                    let candidate = &g.task_order[idx];
                    let evictable = g.tasks.get(candidate).is_some_and(|t| {
                        !matches!(t.status, TaskStatus::Queued | TaskStatus::Running)
                    });
                    if evictable {
                        let removed = g.task_order.remove(idx);
                        g.tasks.remove(&removed);
                    } else {
                        idx += 1;
                    }
                }
            }
        }
        self.emit(DaemonEvent::TaskUpdated { task });
    }

    pub fn get_task(&self, id: &str) -> Option<BackgroundTask> {
        self.inner.read().unwrap().tasks.get(id).cloned()
    }

    pub fn list_tasks(&self) -> Vec<BackgroundTask> {
        let g = self.inner.read().unwrap();
        g.task_order
            .iter()
            .filter_map(|id| g.tasks.get(id).cloned())
            .collect()
    }

    pub fn get_a2ui_surface(&self, surface_id: &str) -> Option<A2uiSurface> {
        self.inner.read().unwrap().surfaces.get(surface_id).cloned()
    }

    pub fn upsert_a2ui_surface(&self, surface: A2uiSurface) {
        {
            let mut g = self.inner.write().unwrap();
            if !g.surfaces.contains_key(&surface.surface_id) {
                g.surface_order.push(surface.surface_id.clone());
            }
            g.surfaces.insert(surface.surface_id.clone(), surface.clone());
            while g.surface_order.len() > 20 {
                let oldest = g.surface_order.remove(0);
                g.surfaces.remove(&oldest);
            }
        }
        self.emit(DaemonEvent::A2uiUpdated { surface });
    }

    pub fn delete_a2ui_surface(&self, surface_id: &str) {
        let removed = {
            let mut g = self.inner.write().unwrap();
            g.surface_order.retain(|id| id != surface_id);
            g.surfaces.remove(surface_id).is_some()
        };
        if removed {
            self.emit(DaemonEvent::A2uiDeleted {
                surface_id: surface_id.to_string(),
            });
        }
    }
}

fn append_markdown_line(path: &Path, entry: &TranscriptEntry) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    let src = match entry.source {
        CallSource::Desktop => "DESK",
        CallSource::Phone => "PHONE",
    };
    let role = match entry.role {
        TranscriptRole::User => "USER",
        TranscriptRole::Assistant => "ASSISTANT",
        TranscriptRole::Tool => "TOOL",
        TranscriptRole::System => "SYSTEM",
    };
    let task_tag = entry
        .task_id
        .as_deref()
        .map(|id| format!(" task={id}"))
        .unwrap_or_default();
    writeln!(
        f,
        "- [{}] [{}][{}{}] {}",
        entry.timestamp.to_rfc3339(),
        src,
        role,
        task_tag,
        entry.content.replace('\n', " ")
    )
}
