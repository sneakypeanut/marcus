//! Background agent threads. Each task is one gateway session `task-<id>` on
//! `cfg.gateway.worker_agent`, and it does not block the live call.

use crate::config::Config;
use crate::gateway::{desktop_popup_approver, GatewayClient, GatewayEvent};
use crate::protocol::{BackgroundTask, CallSource, DaemonEvent, TaskStatus, TranscriptRole};
use crate::state::SharedState;
use chrono::Utc;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

#[derive(Clone)]
pub struct WorkerPool {
    inner: Arc<PoolInner>,
}

struct PoolInner {
    agent: String,
    state: SharedState,
    gateway: GatewayClient,
    cancels: Mutex<HashMap<String, oneshot::Sender<()>>>,
    steers: Mutex<HashMap<String, mpsc::UnboundedSender<String>>>,
}

impl WorkerPool {
    pub fn new(cfg: Config, state: SharedState, gateway: GatewayClient) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                agent: cfg.gateway.worker_agent,
                state,
                gateway,
                cancels: Mutex::new(HashMap::new()),
                steers: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub fn dispatch(&self, prompt: impl Into<String>) -> BackgroundTask {
        self.dispatch_checked(prompt).0
    }

    /// Atomically deduplicate against active tasks and register the cancel sender
    /// before publishing the task, eliminating concurrent duplicate spawns and
    /// cancel-before-register races. Returns `(task, deduplicated)`.
    pub fn dispatch_checked(&self, prompt: impl Into<String>) -> (BackgroundTask, bool) {
        let prompt = prompt.into();
        let norm_new = normalize_prompt_key(&prompt);
        let (task, rx, steer_rx) = {
            let mut guard = self.inner.cancels.lock().unwrap();
            if !norm_new.is_empty() {
                for existing in self.inner.state.list_tasks() {
                    if guard.contains_key(&existing.id)
                        && matches!(existing.status, TaskStatus::Queued | TaskStatus::Running)
                        && prompts_look_duplicate(&norm_new, &normalize_prompt_key(&existing.prompt))
                    {
                        return (existing, true);
                    }
                }
            }
            let id = Uuid::new_v4().to_string();
            let now = Utc::now();
            let task = BackgroundTask {
                id: id.clone(),
                session_id: format!("task-{id}"),
                prompt: prompt.clone(),
                status: TaskStatus::Queued,
                created_at: now,
                updated_at: now,
                tool_events: Vec::new(),
                summary: None,
                output: String::new(),
                error: None,
            };
            let (tx, rx) = oneshot::channel();
            let (steer_tx, steer_rx) = mpsc::unbounded_channel();
            self.inner.steers.lock().unwrap().insert(id.clone(), steer_tx);
            guard.insert(id, tx);
            self.inner.state.upsert_task(task.clone());
            (task, rx, steer_rx)
        };

        let pool = self.inner.clone();
        let id = task.id.clone();
        tokio::spawn(async move {
            run_task(pool, id, prompt, rx, steer_rx).await;
        });
        (task, false)
    }

    pub fn cancel(&self, id: &str) -> bool {
        // Same lock as `dispatch_checked` and `mark_running` so cancel cannot race.
        // Only cancel tasks owned by WorkerPool (i.e. present in `cancels`),
        // so unmanaged tasks like `delegate_code` terminals aren't falsely marked cancelled.
        let mut guard = self.inner.cancels.lock().unwrap();
        let Some(tx) = guard.remove(id) else {
            return false;
        };
        let Some(mut task) = self.inner.state.get_task(id) else {
            return false;
        };
        if !matches!(task.status, TaskStatus::Queued | TaskStatus::Running) {
            return false;
        }
        let _ = tx.send(());
        task.status = TaskStatus::Cancelled;
        task.updated_at = Utc::now();
        task.error = Some("cancelled".to_string());
        self.inner.state.upsert_task(task);
        true
    }

    /// Give a running task more instructions. Returns false when the task is
    /// not running, so the caller can dispatch a new one instead.
    pub fn steer(&self, id: &str, instructions: &str) -> bool {
        let instructions = instructions.trim();
        if instructions.is_empty() {
            return false;
        }
        let _guard = self.inner.cancels.lock().unwrap();
        let running = self
            .inner
            .state
            .get_task(id)
            .is_some_and(|t| matches!(t.status, TaskStatus::Queued | TaskStatus::Running));
        let sent = running
            && self
                .inner
                .steers
                .lock()
                .unwrap()
                .get(id)
                .is_some_and(|tx| tx.send(instructions.to_string()).is_ok());
        if sent {
            self.inner.state.append_transcript(
                CallSource::Desktop,
                TranscriptRole::User,
                format!("Update: {instructions}"),
                Some(id.to_string()),
            );
        }
        sent
    }

    pub fn cancel_all(&self) -> usize {
        let ids: Vec<String> = {
            let guard = self.inner.cancels.lock().unwrap();
            guard.keys().cloned().collect()
        };
        let mut count = 0;
        for id in ids {
            if self.cancel(&id) {
                count += 1;
            }
        }
        count
    }

    pub fn list(&self) -> Vec<BackgroundTask> {
        self.inner.state.list_tasks()
    }

    pub fn get(&self, id: &str) -> Option<BackgroundTask> {
        self.inner.state.get_task(id)
    }
}

async fn run_task(
    pool: Arc<PoolInner>,
    id: String,
    prompt: String,
    mut cancel: oneshot::Receiver<()>,
    mut steer_rx: mpsc::UnboundedReceiver<String>,
) {
    run_turns(&pool, &id, prompt, &mut cancel, &mut steer_rx).await;
    pool.cancels.lock().unwrap().remove(&id);
    pool.steers.lock().unwrap().remove(&id);
}

async fn run_turns(
    pool: &Arc<PoolInner>,
    id: &str,
    prompt: String,
    cancel: &mut oneshot::Receiver<()>,
    steer_rx: &mut mpsc::UnboundedReceiver<String>,
) {
    if prompt.trim().is_empty() {
        finish(
            pool,
            id,
            TaskStatus::Failed,
            String::new(),
            None,
            Some("empty prompt".to_string()),
            true,
        );
        return;
    }
    if !mark_running(pool, id) {
        return;
    }
    pool.state.append_transcript(
        CallSource::Desktop,
        TranscriptRole::User,
        prompt.clone(),
        Some(id.to_string()),
    );

    let session_id = format!("task-{id}");
    let mut message = with_recent_conversation(&pool.state, &prompt);
    let approver = desktop_popup_approver();
    let saw_tool = Arc::new(AtomicBool::new(false));
    loop {
        let final_segment = Arc::new(Mutex::new(String::new()));
        // Steering texts the agent may not have acted on: sent after its last
        // tool call, so the gateway may have dropped them as the turn ended.
        let unapplied = Arc::new(Mutex::new(Vec::<String>::new()));
        let (pool_ev, task_id) = (pool.clone(), id.to_string());
        let (final_segment_ev, saw_tool_ev, unapplied_ev) =
            (final_segment.clone(), saw_tool.clone(), unapplied.clone());
        let mut turn = Box::pin(pool.gateway.send_turn_steerable(
            &pool.agent,
            &session_id,
            &message,
            Some(&approver),
            Some(&mut *steer_rx),
            move |ev| {
                match &ev {
                    GatewayEvent::Chunk(text) => {
                        final_segment_ev.lock().unwrap().push_str(text);
                    }
                    GatewayEvent::Tool { detail, .. } => {
                        // Reset so intermediate pre-tool narration isn't spoken as the final summary.
                        saw_tool_ev.store(true, Ordering::Relaxed);
                        final_segment_ev.lock().unwrap().clear();
                        // A tool call (no output yet) means the agent took another step.
                        if detail.is_empty() {
                            unapplied_ev.lock().unwrap().clear();
                        }
                    }
                    GatewayEvent::Steered(text) => unapplied_ev.lock().unwrap().push(text.clone()),
                    _ => {}
                }
                apply_event(&pool_ev, &task_id, ev);
            },
        ));

        let outcome = tokio::select! {
            _ = &mut *cancel => Outcome::Cancelled,
            result = &mut turn => Outcome::Finished(result),
        };
        drop(turn);

        match outcome {
            Outcome::Cancelled => {
                // `cancel()` already wrote the status. Do not announce.
                return;
            }
            Outcome::Finished(Err(err)) => {
                finish(
                    pool,
                    id,
                    TaskStatus::Failed,
                    String::new(),
                    None,
                    Some(err.to_string()),
                    true,
                );
                return;
            }
            Outcome::Finished(Ok(())) => {
                let current = pool.state.get_task(id);
                let failed = current
                    .as_ref()
                    .and_then(|t| t.error.clone())
                    .filter(|e| e != "cancelled");
                let mut follow_up = std::mem::take(&mut *unapplied.lock().unwrap());
                while let Ok(text) = steer_rx.try_recv() {
                    follow_up.push(text);
                }
                if failed.is_none() && !follow_up.is_empty() {
                    message = format!(
                        "New instructions from the user, sent while you were finishing. Apply them now: {}",
                        follow_up.join(" ")
                    );
                    continue;
                }
                let output = current.map(|t| t.output).unwrap_or_default();
                let final_text = final_segment.lock().unwrap().trim().to_string();
                // If any tool ran, never fall back to pre-tool narration even when final_text is empty.
                let spoken_source = if saw_tool.load(Ordering::Relaxed) {
                    Some(final_text)
                } else {
                    (!final_text.is_empty()).then_some(final_text)
                };
                if failed.is_some() {
                    finish(pool, id, TaskStatus::Failed, output, spoken_source, failed, true);
                } else {
                    finish(pool, id, TaskStatus::Completed, output, spoken_source, None, true);
                }
                return;
            }
        }
    }
}

enum Outcome {
    Cancelled,
    Finished(anyhow::Result<()>),
}

fn mark_running(pool: &PoolInner, id: &str) -> bool {
    let _guard = pool.cancels.lock().unwrap();
    let Some(mut task) = pool.state.get_task(id) else {
        return false;
    };
    if task.status != TaskStatus::Queued {
        return false;
    }
    task.status = TaskStatus::Running;
    task.updated_at = Utc::now();
    pool.state.upsert_task(task);
    true
}

fn apply_event(pool: &PoolInner, id: &str, ev: GatewayEvent) {
    let _guard = pool.cancels.lock().unwrap();
    let state = &pool.state;
    let Some(mut task) = state.get_task(id) else {
        return;
    };
    if matches!(
        task.status,
        TaskStatus::Cancelled | TaskStatus::Completed | TaskStatus::Failed
    ) {
        return;
    }
    match ev {
        GatewayEvent::Chunk(text) => task.output.push_str(&text),
        GatewayEvent::Tool { name, detail } => {
            let line = if detail.is_empty() {
                name.clone()
            } else {
                format!("{name}: {detail}")
            };
            task.tool_events.push(line.clone());
            state.append_transcript(
                CallSource::Desktop,
                TranscriptRole::Tool,
                line,
                Some(id.to_string()),
            );
        }
        GatewayEvent::Error(err) => task.error = Some(err),
        GatewayEvent::ApprovalRequired(text) => {
            task.output = text;
        }
        GatewayEvent::Steered(text) => task.tool_events.push(format!("update: {text}")),
        GatewayEvent::Done => {}
    }
    task.updated_at = Utc::now();
    state.upsert_task(task);
}

fn finish(
    pool: &PoolInner,
    id: &str,
    status: TaskStatus,
    output: String,
    spoken_source: Option<String>,
    error: Option<String>,
    announce: bool,
) {
    let spoken = {
        let _guard = pool.cancels.lock().unwrap();
        let Some(mut task) = pool.state.get_task(id) else {
            return;
        };
        if task.status == TaskStatus::Cancelled {
            return;
        }
        task.status = status;
        task.output = output;
        task.error = error.clone();
        task.updated_at = Utc::now();
        let spoken_raw = spoken_source.as_deref().unwrap_or(&task.output);
        let spoken = match status {
            TaskStatus::Failed => format!(
                "Background task failed: {}",
                error.unwrap_or_else(|| "unknown error".to_string())
            ),
            TaskStatus::Completed if spoken_raw.trim().is_empty() => {
                "Background task finished.".to_string()
            }
            TaskStatus::Completed => clip(&sanitize_for_speech(spoken_raw), 220),
            _ => return,
        };
        task.summary = Some(spoken.clone());
        pool.state.upsert_task(task);
        spoken
    };
    if status == TaskStatus::Completed {
        pool.state.append_transcript(
            CallSource::Desktop,
            TranscriptRole::Assistant,
            spoken.clone(),
            Some(id.to_string()),
        );
    }
    // The voice agent runs in its own session and never sees the task, so tell
    // it on its next turn; otherwise "what did it find?" gets "I don't know".
    let detail = pool
        .state
        .get_task(id)
        .map(|t| clip(&crate::sanitize_for_speech(&t.output), 800))
        .filter(|d| !d.is_empty())
        .unwrap_or_else(|| spoken.clone());
    let prompt = pool
        .state
        .get_task(id)
        .map(|t| clip(&t.prompt, 120))
        .unwrap_or_default();
    pool.state.push_voice_note(match status {
        TaskStatus::Failed => format!("Background task \"{prompt}\" failed: {spoken}"),
        _ => format!("Background task \"{prompt}\" finished: {detail}"),
    });
    if announce {
        pool.state.emit(DaemonEvent::ProactiveAnnouncement {
            task_id: id.to_string(),
            text: spoken,
        });
    }
}

/// Background tasks start in a fresh session, so give them the last few spoken
/// turns; "do that for the other one" otherwise means nothing to the worker.
fn with_recent_conversation(state: &SharedState, prompt: &str) -> String {
    let recent: Vec<String> = state
        .snapshot()
        .transcript
        .iter()
        .rev()
        .filter(|e| e.task_id.is_none())
        .filter(|e| matches!(e.role, TranscriptRole::User | TranscriptRole::Assistant))
        .take(6)
        .map(|e| {
            let who = if e.role == TranscriptRole::User { "User" } else { "Marcus" };
            format!("{who}: {}", clip(&e.content, 300))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let context = if recent.is_empty() {
        String::new()
    } else {
        format!("Recent voice conversation, for context:\n{}\n\n", recent.join("\n"))
    };
    format!(
        "{context}Task: {prompt}\n\nFinish with one or two plain sentences that can be read aloud, with no markdown, emoji, or IDs."
    )
}

fn normalize_prompt_key(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn prompts_look_duplicate(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let set_a: std::collections::HashSet<&str> = a.split_whitespace().filter(|w| w.len() > 2).collect();
    let set_b: std::collections::HashSet<&str> = b.split_whitespace().filter(|w| w.len() > 2).collect();
    if set_a.is_empty() || set_b.is_empty() {
        return false;
    }
    let inter = set_a.intersection(&set_b).count();
    let union = set_a.union(&set_b).count();
    inter * 100 / union >= 85
}

fn sanitize_for_speech(raw: &str) -> String {
    let out = crate::sanitize_for_speech(raw);
    if out.is_empty() {
        "Background task finished. See the viewer window for details.".to_string()
    } else {
        out
    }
}

fn clip(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max {
        return trimmed.to_string();
    }
    let cut: String = trimmed.chars().take(max).collect();
    format!("{cut}…")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TaskStatus;
    use std::time::Duration;
    use tokio::net::TcpListener;
    use tokio_tungstenite::{accept_async, tungstenite::Message};
    use futures_util::{SinkExt, StreamExt};

    fn pool_for(url: &str) -> (WorkerPool, SharedState) {
        let cfg = Config::default();
        let state = SharedState::new(
            "voice-live".to_string(),
            std::env::temp_dir().join(format!("zc-voice-test-{}", Uuid::new_v4())),
        );
        let gateway = GatewayClient::new(url, "tok");
        (WorkerPool::new(cfg, state.clone(), gateway), state)
    }

    async fn wait_settled(pool: &WorkerPool, id: &str) -> BackgroundTask {
        for _ in 0..100 {
            if let Some(task) = pool.get(id) {
                if !matches!(task.status, TaskStatus::Queued | TaskStatus::Running) {
                    return task;
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("task {id} did not settle");
    }

    async fn scripted(frames_after_message: Vec<&'static str>, hold: Duration) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(sock).await.unwrap();
            ws.send(Message::Text(
                r#"{"type":"session_start","session_id":"x"}"#.into(),
            ))
            .await
            .unwrap();
            let _ = ws.next().await;
            ws.send(Message::Text(r#"{"type":"connected"}"#.into()))
                .await
                .unwrap();
            let _ = ws.next().await;
            tokio::time::sleep(hold).await;
            for frame in frames_after_message {
                if ws
                    .send(Message::Text(frame.into()))
                    .await
                    .is_err()
                {
                    return;
                }
            }
        });
        format!("ws://{addr}/ws/chat")
    }

    #[tokio::test]
    async fn dispatch_completes_and_announces() {
        let url = scripted(
            vec![
                r#"{"type":"tool_call","name":"shell","content":"pwd"}"#,
                r#"{"type":"chunk","content":"desk is clear"}"#,
                r#"{"type":"done"}"#,
            ],
            Duration::from_millis(10),
        )
        .await;
        let (pool, state) = pool_for(&url);
        let mut events = state.subscribe();
        let queued = pool.dispatch("check the desk");
        assert_eq!(queued.session_id, format!("task-{}", queued.id));
        assert_eq!(queued.status, TaskStatus::Queued);
        let done = wait_settled(&pool, &queued.id).await;
        assert_eq!(done.status, TaskStatus::Completed);
        assert_eq!(done.output, "desk is clear");
        assert_eq!(done.tool_events, vec!["shell: pwd".to_string()]);
        assert!(pool.list().iter().any(|t| t.id == queued.id));
        let mut saw = false;
        while let Ok(ev) = events.try_recv() {
            if let DaemonEvent::ProactiveAnnouncement { task_id, text } = ev {
                if task_id == queued.id {
                    assert_eq!(text, "desk is clear");
                    saw = true;
                }
            }
        }
        assert!(saw, "missing proactive announcement");
    }

    #[tokio::test]
    async fn cancel_stops_a_running_task_without_announcing() {
        let url = scripted(vec![r#"{"type":"chunk","content":"late"}"#, r#"{"type":"done"}"#], Duration::from_secs(30)).await;
        let (pool, state) = pool_for(&url);
        let mut events = state.subscribe();
        let task = pool.dispatch("long job");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(pool.cancel(&task.id));
        assert!(!pool.cancel(&task.id));
        let settled = wait_settled(&pool, &task.id).await;
        assert_eq!(settled.status, TaskStatus::Cancelled);
        while let Ok(ev) = events.try_recv() {
            if let DaemonEvent::ProactiveAnnouncement { task_id, .. } = ev {
                assert_ne!(task_id, task.id);
            }
        }
    }

    #[tokio::test]
    async fn gateway_failure_announces() {
        let (pool, state) = pool_for("ws://127.0.0.1:1/ws/chat");
        let mut events = state.subscribe();
        let task = pool.dispatch("no gateway");
        let settled = wait_settled(&pool, &task.id).await;
        assert_eq!(settled.status, TaskStatus::Failed);
        let mut saw = false;
        while let Ok(ev) = events.try_recv() {
            if let DaemonEvent::ProactiveAnnouncement { task_id, text } = ev {
                if task_id == task.id {
                    assert!(text.starts_with("Background task failed:"));
                    saw = true;
                }
            }
        }
        assert!(saw);
    }

    #[tokio::test]
    async fn duplicate_dispatch_reuses_active_task_and_cancel_all_stops_it() {
        let url = scripted(
            vec![r#"{"type":"chunk","content":"done"}"#, r#"{"type":"done"}"#],
            Duration::from_secs(30),
        )
        .await;
        let (pool, _state) = pool_for(&url);
        let first = pool.dispatch("Open YouTube in Ladybird on DP-5");
        let second = pool.dispatch("Open YouTube in Ladybird on DP-5!");
        assert_eq!(first.id, second.id);
        let distinct = pool.dispatch("Show me the calendar for tomorrow");
        let distinct2 = pool.dispatch("Show me the calendar for today");
        assert_ne!(distinct.id, distinct2.id);
        let cancelled = pool.cancel_all();
        assert_eq!(cancelled, 3);
        let settled = wait_settled(&pool, &first.id).await;
        assert_eq!(settled.status, TaskStatus::Cancelled);
    }

    #[tokio::test]
    async fn pre_tool_narration_is_not_spoken_when_post_tool_is_empty() {
        let url = scripted(
            vec![
                r#"{"type":"chunk","content":"Let me check the files first."}"#,
                r#"{"type":"tool_call","name":"shell","content":"ls"}"#,
                r#"{"type":"done"}"#,
            ],
            Duration::from_millis(10),
        )
        .await;
        let (pool, state) = pool_for(&url);
        let mut events = state.subscribe();
        let task = pool.dispatch("list files");
        let done = wait_settled(&pool, &task.id).await;
        assert_eq!(done.status, TaskStatus::Completed);
        while let Ok(ev) = events.try_recv() {
            if let DaemonEvent::ProactiveAnnouncement { task_id, text } = ev {
                if task_id == task.id {
                    assert_eq!(text, "Background task finished.");
                }
            }
        }
    }

    #[tokio::test]
    async fn steer_reaches_the_running_turn_and_fails_once_finished() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (seen_tx, seen_rx) = oneshot::channel::<String>();
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(sock).await.unwrap();
            ws.send(Message::Text(r#"{"type":"session_start"}"#.into())).await.unwrap();
            let _ = ws.next().await; // connect
            ws.send(Message::Text(r#"{"type":"connected"}"#.into())).await.unwrap();
            let _ = ws.next().await; // the task message
            ws.send(Message::Text(r#"{"type":"tool_call","name":"shell"}"#.into()))
                .await
                .unwrap();
            let Some(Ok(Message::Text(steer))) = ws.next().await else { panic!("no steer frame") };
            let _ = seen_tx.send(steer.to_string());
            ws.send(Message::Text(r#"{"type":"tool_call","name":"shell"}"#.into()))
                .await
                .unwrap();
            ws.send(Message::Text(r#"{"type":"chunk","content":"steered"}"#.into())).await.unwrap();
            ws.send(Message::Text(r#"{"type":"done"}"#.into())).await.unwrap();
        });
        let (pool, _state) = pool_for(&format!("ws://{addr}/ws/chat"));
        let task = pool.dispatch("count files");
        for _ in 0..100 {
            if pool.get(&task.id).is_some_and(|t| !t.tool_events.is_empty()) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(pool.steer(&task.id, "only count rust files"));
        let frame: serde_json::Value =
            serde_json::from_str(&tokio::time::timeout(Duration::from_secs(2), seen_rx).await.unwrap().unwrap())
                .unwrap();
        assert_eq!(frame["type"], "message");
        assert_eq!(frame["content"], "only count rust files");
        let done = wait_settled(&pool, &task.id).await;
        assert_eq!(done.status, TaskStatus::Completed);
        assert_eq!(done.output, "steered");
        assert!(!pool.steer(&task.id, "too late"));
    }

    #[test]
    fn sanitize_strips_tables_and_emojis() {
        let raw = "Done! 🦀\n| Timer | Schedule |\n|---|---|\n| foo | daily |\nAll good.";
        assert_eq!(sanitize_for_speech(raw), "Done! All good.");
    }
}
