//! OpenAI-compatible shim on the voice daemon. Replaces `~/.zeroclaw/voice/shim.py`:
//! any POST is a chat completion, streamed or not. `/api/tasks` lets the voice
//! agent start and cancel background threads without blocking the call.

use crate::a2ui::{A2uiApprovalBroker, apply_envelope};
use crate::coder::{hyprctl_launch_app, spawn_coding_window};
use crate::config::Config;
use crate::gateway::{ApprovalDecider, ApprovalDecision, GatewayClient, GatewayEvent};
use crate::protocol::{BackgroundTask, CallSource, IpcCommand, TaskStatus, TranscriptRole};
use crate::state::SharedState;
use crate::workers::WorkerPool;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{StatusCode, header};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone)]
struct App {
    cfg: Config,
    state: SharedState,
    gateway: GatewayClient,
    workers: WorkerPool,
    cmd_tx: Option<mpsc::Sender<IpcCommand>>,
    approvals: A2uiApprovalBroker,
}

pub fn router(
    cfg: Config,
    state: SharedState,
    gateway: GatewayClient,
    workers: WorkerPool,
) -> Router {
    router_with_commands(
        cfg,
        state,
        gateway,
        workers,
        None,
        A2uiApprovalBroker::default(),
    )
}

pub fn router_with_commands(
    cfg: Config,
    state: SharedState,
    gateway: GatewayClient,
    workers: WorkerPool,
    cmd_tx: Option<mpsc::Sender<IpcCommand>>,
    approvals: A2uiApprovalBroker,
) -> Router {
    let app = App {
        cfg,
        state,
        gateway,
        workers,
        cmd_tx,
        approvals,
    };
    Router::new()
        .route("/health", get(health))
        .route("/api/tasks", get(list_tasks).post(create_task))
        .route("/api/tasks/{id}", get(get_task).delete(delete_task))
        .route("/{*tail}", post(chat))
        .with_state(app)
}

async fn health(State(app): State<App>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "agent": app.cfg.gateway.voice_agent,
    }))
}

async fn list_tasks(State(app): State<App>) -> Json<Vec<BackgroundTask>> {
    Json(app.workers.list())
}

#[derive(Deserialize)]
struct CreateTask {
    prompt: String,
}

async fn create_task(State(app): State<App>, Json(body): Json<CreateTask>) -> Json<BackgroundTask> {
    Json(app.workers.dispatch(body.prompt))
}

async fn get_task(
    State(app): State<App>,
    Path(id): Path<String>,
) -> Result<Json<BackgroundTask>, StatusCode> {
    app.workers.get(&id).map(Json).ok_or(StatusCode::NOT_FOUND)
}

async fn delete_task(State(app): State<App>, Path(id): Path<String>) -> Json<Value> {
    let ok = app.workers.cancel(&id);
    Json(json!({ "ok": ok, "id": id }))
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Option<Vec<Value>>,
    #[serde(default)]
    stream: bool,
}

async fn chat(State(app): State<App>, Json(body): Json<ChatRequest>) -> Response {
    let user = last_user_text(body.messages.as_deref().unwrap_or(&[]));
    let source = app
        .state
        .snapshot()
        .call_source
        .unwrap_or(CallSource::Phone);
    let log_in_shim = source != CallSource::Desktop;
    if user.is_empty() {
        return completion_response(&app, body.stream, "");
    }
    if log_in_shim {
        app.state
            .append_transcript(source, TranscriptRole::User, user.clone(), None);
    }
    let active_summary = {
        let running: Vec<String> = app
            .state
            .list_tasks()
            .into_iter()
            .filter(|t| matches!(t.status, TaskStatus::Queued | TaskStatus::Running))
            .take(5)
            .map(|t| {
                let short_prompt: String = t.prompt.chars().take(60).collect();
                format!("{} ({short_prompt})", t.id)
            })
            .collect();
        if running.is_empty() {
            String::new()
        } else {
            format!(" Active background tasks: {}. Do NOT re-dispatch a task that is already active.", running.join("; "))
        }
    };
    let prompt = match source {
        CallSource::Desktop => format!(
            "[DESKTOP LIVE CALL — Always reply immediately in 1-2 short spoken sentences with plain speech only (no emojis or markdown) and NEVER block the live call with slow work. \
            Call tools SILENTLY FIRST without announcing them beforehand, wait for the tool result, then confirm concisely ONCE. \
            For ANY shell command, file edit, web research, system check, or multi-step task, immediately call `zeroclaw_voice` with `action: \"dispatch\"` and `prompt` (it runs asynchronously in the background and speaks an update when finished) — then reply at once confirming you started it. \
            If the user asks to stop, cancel, or kill background work, immediately call `zeroclaw_voice` with `action: \"cancel_task\"` (and optional `task_id`, or omit for all). \
            Use `zeroclaw_voice` with `action: \"delegate_code\"` only to open a visible coding terminal, `launch_app` (`omarchy-launch-terminal`, `citrix-sandbox`, `omarchy-launch-browser`, or `ladybird`), `show_a2ui`, `handoff_phone`, `hangup`, or `status`. \
            If the user asks to float, go to the background, switch wallpaper versus floating, or toggle how you appear on screen, immediately call `zeroclaw_voice` with `action: \"avatar_mode\"` and `mode` of `floating`, `background`, or `toggle`. Say the mode only after that tool result. \
            If `zeroclaw_voice` is unavailable, you may append fallback tags: [[DISPATCH: <task>]], [[LAUNCH: omarchy-launch-terminal]], [[CODE: <task>]], [[HANDOFF_PHONE]], [[HANGUP]], or [[AVATAR: floating|background|toggle]].{active_summary}] {user}"
        ),
        CallSource::Phone => format!(
            "[PHONE CALL — If the user asks to switch the desktop avatar between background and floating, call zeroclaw_voice action avatar_mode with mode floating, background, or toggle before you answer.] {user}"
        ),
    };
    let agent = app.cfg.gateway.voice_agent.clone();
    let session = app.state.voice_session_id();

    if body.stream {
        let created = now_secs();
        let model = app.cfg.shim.model_name.clone();
        let (tx, rx) = mpsc::channel::<Result<String, Infallible>>(64);
        let app_clone = app.clone();
        tokio::spawn(async move {
            let _ = tx
                .send(Ok(sse_chunk(
                    &model,
                    created,
                    json!({"role": "assistant"}),
                    None,
                )))
                .await;
            let mut full = String::new();
            let mut failure: Option<String> = None;
            let mut directive_filter = DirectiveStreamFilter::default();
            let tx_chunk = tx.clone();
            let model_chunk = model.clone();
            let approver = if source == CallSource::Desktop {
                Some(a2ui_popup_approver(
                    app_clone.state.clone(),
                    app_clone.approvals.clone(),
                ))
            } else {
                None
            };
            let turn =
                app_clone
                    .gateway
                    .send_turn_with_approval(&agent, &session, &prompt, approver.as_ref(), |ev| {
                        match ev {
                            GatewayEvent::Chunk(text) => {
                                let (spoken, directives) = directive_filter.push(&text);
                                for d in directives {
                                    execute_directive(&app_clone, source, d);
                                }
                                if !spoken.is_empty() {
                                    full.push_str(&spoken);
                                    let frame = sse_chunk(
                                        &model_chunk,
                                        created,
                                        json!({"content": spoken}),
                                        None,
                                    );
                                    let _ = tx_chunk.try_send(Ok(frame));
                                }
                            }
                            GatewayEvent::ApprovalRequired(text) | GatewayEvent::Error(text) => {
                                failure = Some(text);
                            }
                            GatewayEvent::Tool { name, detail } => {
                                crate::avatar_telemetry::emit_state("tool", None, Some(&name));
                                let line = if detail.is_empty() {
                                    name
                                } else {
                                    format!("{name}: {detail}")
                                };
                                app_clone.state.append_transcript(
                                    source,
                                    TranscriptRole::Tool,
                                    line,
                                    None,
                                );
                            }
                            GatewayEvent::Done => {
                                let restore = match app_clone.state.snapshot().call_state {
                                    crate::protocol::CallState::Live => "listening",
                                    crate::protocol::CallState::Muted => "muted",
                                    _ => "idle",
                                };
                                crate::avatar_telemetry::emit_state(restore, None, None);
                                let (tail, directives) = directive_filter.finish();
                                for d in directives {
                                    execute_directive(&app_clone, source, d);
                                }
                                if !tail.is_empty() {
                                    full.push_str(&tail);
                                    let frame = sse_chunk(
                                        &model_chunk,
                                        created,
                                        json!({"content": tail}),
                                        None,
                                    );
                                    let _ = tx_chunk.try_send(Ok(frame));
                                }
                            }
                        }
                    })
                    .await;
            if let Err(err) = turn {
                let restore = match app_clone.state.snapshot().call_state {
                    crate::protocol::CallState::Live => "listening",
                    crate::protocol::CallState::Muted => "muted",
                    _ => "idle",
                };
                crate::avatar_telemetry::emit_state(restore, None, None);
                let msg = format!("Sorry, I could not reach my agent just now. {err}");
                full.push_str(&msg);
                let _ = tx
                    .send(Ok(sse_chunk(
                        &model,
                        created,
                        json!({"content": msg}),
                        None,
                    )))
                    .await;
            } else if let Some(text) = failure {
                let restore = match app_clone.state.snapshot().call_state {
                    crate::protocol::CallState::Live => "listening",
                    crate::protocol::CallState::Muted => "muted",
                    _ => "idle",
                };
                crate::avatar_telemetry::emit_state(restore, None, None);
                let msg = if text.starts_with("That needs approval") {
                    text
                } else {
                    "Sorry, I hit an error reaching my agent.".to_string()
                };
                full.push_str(&msg);
                let _ = tx
                    .send(Ok(sse_chunk(
                        &model,
                        created,
                        json!({"content": msg}),
                        None,
                    )))
                    .await;
            }
            let _ = tx
                .send(Ok(sse_chunk(&model, created, json!({}), Some("stop"))))
                .await;
            let _ = tx.send(Ok("data: [DONE]\n\n".to_string())).await;
            if log_in_shim && !full.is_empty() {
                app_clone
                    .state
                    .append_transcript(source, TranscriptRole::Assistant, full, None);
            }
        });
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from_stream(ReceiverStream::new(rx)))
            .unwrap();
    }

    let mut parts = Vec::new();
    let mut failure: Option<String> = None;
    let approver = if source == CallSource::Desktop {
        Some(a2ui_popup_approver(
            app.state.clone(),
            app.approvals.clone(),
        ))
    } else {
        None
    };
    let turn = app
        .gateway
        .send_turn_with_approval(
            &agent,
            &session,
            &prompt,
            approver.as_ref(),
            |ev| match ev {
                GatewayEvent::Chunk(text) => parts.push(text),
                GatewayEvent::ApprovalRequired(text) | GatewayEvent::Error(text) => {
                    failure = Some(text);
                }
                GatewayEvent::Tool { .. } | GatewayEvent::Done => {}
            },
        )
        .await;
    let answer = if let Err(err) = turn {
        format!("Sorry, I could not reach my agent just now. {err}")
    } else if let Some(text) = failure {
        if text.starts_with("That needs approval") {
            text
        } else {
            "Sorry, I hit an error reaching my agent.".to_string()
        }
    } else {
        parts.concat()
    };
    if log_in_shim && !answer.is_empty() {
        app.state
            .append_transcript(source, TranscriptRole::Assistant, answer.clone(), None);
    }
    completion_response(&app, false, &answer)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn completion_response(app: &App, stream: bool, answer: &str) -> Response {
    let created = now_secs();
    let model = app.cfg.shim.model_name.clone();
    if !stream {
        let body = json!({
            "id": "chatcmpl-zeroclaw-voice",
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        });
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
    }
    let (tx, rx) = mpsc::channel::<Result<String, Infallible>>(4);
    let _ = tx.try_send(Ok(sse_chunk(
        &model,
        created,
        json!({"role": "assistant"}),
        None,
    )));
    let _ = tx.try_send(Ok(sse_chunk(
        &model,
        created,
        json!({"content": answer}),
        None,
    )));
    let _ = tx.try_send(Ok(sse_chunk(&model, created, json!({}), Some("stop"))));
    let _ = tx.try_send(Ok("data: [DONE]\n\n".to_string()));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap()
}

fn sse_chunk(model: &str, created: u64, delta: Value, finish: Option<&str>) -> String {
    let payload = json!({
        "id": "chatcmpl-zeroclaw-voice",
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish,
        }]
    });
    format!("data: {payload}\n\n")
}

#[derive(Debug, Clone, PartialEq)]
enum InlineDirective {
    Launch(String),
    Dispatch(String),
    Code(String),
    A2ui(Value),
    HandoffPhone,
    Hangup,
    AvatarMode(String),
}

struct ApprovalSurfaceGuard {
    state: SharedState,
    approvals: A2uiApprovalBroker,
    surface_id: String,
}

impl Drop for ApprovalSurfaceGuard {
    fn drop(&mut self) {
        self.approvals.cancel(&self.state, &self.surface_id);
        let restore = match self.state.snapshot().call_state {
            crate::protocol::CallState::Live => "listening",
            crate::protocol::CallState::Muted => "muted",
            _ => "idle",
        };
        crate::avatar_telemetry::emit_state(restore, None, None);
    }
}

/// Single native Omarchy A2UI approval popup (no racing duplicate notify-send).
/// Cleans up the surface automatically if the turn is cancelled or times out.
fn a2ui_popup_approver(state: SharedState, approvals: A2uiApprovalBroker) -> ApprovalDecider {
    Box::new(move |prompt| {
        let state = state.clone();
        let approvals = approvals.clone();
        Box::pin(async move {
            let (surface_id, a2ui_rx) = approvals.register(&state, &prompt);
            crate::avatar_telemetry::emit_state("approval", None, Some(&prompt.tool));
            let _cleanup = ApprovalSurfaceGuard {
                state,
                approvals,
                surface_id,
            };
            match tokio::time::timeout(Duration::from_secs(60), a2ui_rx).await {
                Ok(Ok(dec)) => dec,
                _ => ApprovalDecision::Deny,
            }
        })
    })
}

#[derive(Default)]
struct DirectiveStreamFilter {
    pending: String,
}

impl DirectiveStreamFilter {
    fn push(&mut self, chunk: &str) -> (String, Vec<InlineDirective>) {
        self.pending.push_str(chunk);
        self.drain(false)
    }

    fn finish(&mut self) -> (String, Vec<InlineDirective>) {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> (String, Vec<InlineDirective>) {
        let mut spoken = String::new();
        let mut directives = Vec::new();

        loop {
            if let Some(open) = self.pending.find("[[") {
                spoken.push_str(&self.pending[..open]);
                let rest = &self.pending[open + 2..];
                if let Some(close) = rest.find("]]") {
                    let inner = rest[..close].trim();
                    if let Some(dir) = parse_directive(inner) {
                        directives.push(dir);
                    }
                    self.pending = rest[close + 2..].to_string();
                } else if eof {
                    spoken.push_str(&self.pending[open..]);
                    self.pending.clear();
                    break;
                } else {
                    self.pending = self.pending[open..].to_string();
                    break;
                }
            } else {
                if !eof && self.pending.ends_with('[') {
                    let keep = self.pending.len() - 1;
                    spoken.push_str(&self.pending[..keep]);
                    self.pending = "[".to_string();
                } else {
                    spoken.push_str(&self.pending);
                    self.pending.clear();
                }
                break;
            }
        }

        (spoken, directives)
    }
}

fn parse_directive(inner: &str) -> Option<InlineDirective> {
    if let Some(arg) = inner.strip_prefix("LAUNCH:") {
        let cmd = arg.trim();
        if matches!(
            cmd,
            "omarchy-launch-terminal"
                | "citrix-sandbox"
                | "omarchy-launch-browser"
                | "ladybird"
        ) {
            return Some(InlineDirective::Launch(cmd.to_string()));
        }
    } else if let Some(arg) = inner.strip_prefix("DISPATCH:") {
        let prompt = arg.trim();
        if !prompt.is_empty() {
            return Some(InlineDirective::Dispatch(prompt.to_string()));
        }
    } else if let Some(arg) = inner.strip_prefix("CODE:") {
        let prompt = arg.trim();
        if !prompt.is_empty() {
            return Some(InlineDirective::Code(prompt.to_string()));
        }
    } else if let Some(arg) = inner.strip_prefix("A2UI:") {
        if let Ok(val) = serde_json::from_str::<Value>(arg.trim()) {
            return Some(InlineDirective::A2ui(val));
        }
    } else if inner.eq_ignore_ascii_case("HANDOFF_PHONE") {
        return Some(InlineDirective::HandoffPhone);
    } else if inner.eq_ignore_ascii_case("HANGUP") {
        return Some(InlineDirective::Hangup);
    } else if let Some(arg) = inner.strip_prefix("AVATAR:") {
        let mode = arg.trim();
        if matches!(
            mode.to_ascii_lowercase().as_str(),
            "background" | "bg" | "wallpaper" | "floating" | "float" | "overlay" | "toggle" | "switch"
        ) {
            return Some(InlineDirective::AvatarMode(mode.to_string()));
        }
    }
    None
}

fn execute_directive(app: &App, source: CallSource, dir: InlineDirective) {
    match dir {
        InlineDirective::Launch(cmd) => {
            app.state.append_transcript(
                source,
                TranscriptRole::Tool,
                format!("launch: {cmd}"),
                None,
            );
            tokio::task::spawn_blocking(move || {
                if let Err(err) = hyprctl_launch_app(&cmd) {
                    tracing::warn!(%cmd, "inline launch failed: {err:#}");
                }
            });
        }
        InlineDirective::Dispatch(prompt) => {
            let task = app.workers.dispatch(prompt);
            tracing::info!(task_id = %task.id, "dispatched background thread from inline directive");
        }
        InlineDirective::Code(prompt) => {
            let cfg = app.cfg.clone();
            let state = app.state.clone();
            let task_id = format!("code-{}", &uuid::Uuid::new_v4().to_string()[..8]);
            tokio::task::spawn_blocking(move || {
                match spawn_coding_window(&cfg, &task_id, &prompt, None) {
                    Ok(available) => {
                        let now = chrono::Utc::now();
                        let primary = available.first().cloned().unwrap_or_default();
                        let chain = available.join(" → ");
                        state.upsert_task(BackgroundTask {
                            id: task_id.clone(),
                            session_id: task_id.clone(),
                            prompt: prompt.clone(),
                            status: TaskStatus::Running,
                            created_at: now,
                            updated_at: now,
                            tool_events: vec![format!("opened terminal ({chain})")],
                            summary: Some(format!(
                                "Delegated to {primary} in a new terminal window"
                            )),
                            output: String::new(),
                            error: None,
                        });
                        state.append_transcript(
                            source,
                            TranscriptRole::Tool,
                            format!("coding-agent ({chain}): {prompt}"),
                            Some(task_id),
                        );
                    }
                    Err(err) => {
                        tracing::warn!("inline coding delegation failed: {err:#}");
                    }
                }
            });
        }
        InlineDirective::A2ui(envelope) => {
            if let Err(err) = apply_envelope(&app.state, &envelope) {
                tracing::warn!("failed to apply inline A2UI envelope: {err:#}");
            }
        }
        InlineDirective::HandoffPhone => {
            if let Some(tx) = app.cmd_tx.clone() {
                tokio::spawn(async move {
                    let _ = tx.send(IpcCommand::HandoffToPhone).await;
                });
            }
        }
        InlineDirective::Hangup => {
            if let Some(tx) = app.cmd_tx.clone() {
                tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
                    let _ = tx.send(IpcCommand::CallStop).await;
                });
            }
        }
        InlineDirective::AvatarMode(mode) => {
            match crate::avatar_telemetry::send_display_mode(&mode) {
                Ok(next) => {
                    app.state.append_transcript(
                        source,
                        TranscriptRole::Tool,
                        format!("avatar mode: {next}"),
                        None,
                    );
                }
                Err(err) => tracing::warn!("inline avatar mode failed: {err:#}"),
            }
        }
    }
}

fn last_user_text(messages: &[Value]) -> String {
    for message in messages.iter().rev() {
        if message.get("role").and_then(|v| v.as_str()) != Some("user") {
            continue;
        }
        let Some(content) = message.get("content") else {
            continue;
        };
        if let Some(text) = content.as_str() {
            return text.trim().to_string();
        }
        if let Some(parts) = content.as_array() {
            let mut out = Vec::new();
            for part in parts {
                if let Some(text) = part.as_str() {
                    out.push(text.to_string());
                } else if let Some(obj) = part.as_object() {
                    let kind = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if kind == "text" || kind == "input_text" {
                        if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
                            out.push(text.to_string());
                        }
                    }
                }
            }
            return out.join(" ").trim().to_string();
        }
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use tokio::net::TcpListener;
    use tokio_tungstenite::{accept_async, tungstenite::Message};

    async fn scripted() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    let Ok(mut ws) = accept_async(sock).await else {
                        return;
                    };
                    let Ok(_) = ws
                        .send(Message::Text(
                            r#"{"type":"session_start","session_id":"voice-live"}"#.into(),
                        ))
                        .await
                    else {
                        return;
                    };
                    let _ = ws.next().await;
                    let _ = ws
                        .send(Message::Text(r#"{"type":"connected"}"#.into()))
                        .await;
                    let Some(Ok(Message::Text(text))) = ws.next().await else {
                        return;
                    };
                    if !text.contains("[PHONE CALL]") && !text.contains("[DESKTOP LIVE CALL") {
                        // Worker turns stay open until cancel drops the socket.
                        while let Some(Ok(_)) = ws.next().await {}
                        return;
                    }
                    let _ = ws
                        .send(Message::Text(r#"{"type":"chunk","content":"pong"}"#.into()))
                        .await;
                    let _ = ws.send(Message::Text(r#"{"type":"done"}"#.into())).await;
                });
            }
        });
        format!("ws://{addr}/ws/chat")
    }

    async fn serve() -> String {
        let gw = scripted().await;
        let cfg = Config::default();
        let state = SharedState::new(
            "voice-live".to_string(),
            std::env::temp_dir().join(format!("zc-shim-{}", uuid::Uuid::new_v4())),
        );
        let gateway = GatewayClient::new(gw, "tok");
        let workers = WorkerPool::new(cfg.clone(), state.clone(), gateway.clone());
        let app = router(cfg, state, gateway, workers);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[test]
    fn last_user_text_reads_string_and_parts() {
        let messages = vec![
            json!({"role": "assistant", "content": "earlier"}),
            json!({"role": "user", "content": "  hello "}),
        ];
        assert_eq!(last_user_text(&messages), "hello");
        let parts = vec![json!({
            "role": "user",
            "content": [{"type": "text", "text": "from parts"}]
        })];
        assert_eq!(last_user_text(&parts), "from parts");
    }

    #[test]
    fn launch_directives_only_accept_approved_targets() {
        assert_eq!(
            parse_directive("LAUNCH: omarchy-launch-terminal"),
            Some(InlineDirective::Launch(
                "omarchy-launch-terminal".to_string()
            ))
        );
        assert_eq!(
            parse_directive("LAUNCH: citrix-sandbox"),
            Some(InlineDirective::Launch("citrix-sandbox".to_string()))
        );
        assert!(parse_directive("LAUNCH: sh -c 'touch /tmp/pwned'").is_none());
        assert!(parse_directive("LAUNCH: citrix-sandbox; id").is_none());
        assert!(parse_directive("LAUNCH: /usr/bin/notify-send").is_none());
        assert_eq!(
            parse_directive("AVATAR: floating"),
            Some(InlineDirective::AvatarMode("floating".to_string()))
        );
        assert_eq!(
            parse_directive("AVATAR: background"),
            Some(InlineDirective::AvatarMode("background".to_string()))
        );
        assert_eq!(
            parse_directive("AVATAR: toggle"),
            Some(InlineDirective::AvatarMode("toggle".to_string()))
        );
        assert!(parse_directive("AVATAR: somewhere").is_none());
    }

    #[tokio::test]
    async fn health_chat_and_tasks() {
        let base = serve().await;
        let client = reqwest::Client::new();
        let health: Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health["status"], "ok");
        assert_eq!(health["agent"], "voice");

        let done: Value = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "ping"}],
                "stream": false
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(done["choices"][0]["message"]["content"], "pong");

        let streamed = client
            .post(format!(
                "{base}/api/plugins/conduit_push/local-live/v1/chat/completions"
            ))
            .json(&json!({
                "messages": [{"role": "user", "content": "ping"}],
                "stream": true
            }))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(streamed.contains("data: "));
        assert!(streamed.contains("pong"));
        assert!(streamed.contains("data: [DONE]"));

        let created: BackgroundTask = client
            .post(format!("{base}/api/tasks"))
            .json(&json!({"prompt": "note this"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let listed: Vec<BackgroundTask> = client
            .get(format!("{base}/api/tasks"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(listed.iter().any(|t| t.id == created.id));
        let removed: Value = client
            .delete(format!("{base}/api/tasks/{}", created.id))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(removed["ok"], true);
        let after: Vec<BackgroundTask> = client
            .get(format!("{base}/api/tasks"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let task = after.iter().find(|t| t.id == created.id).unwrap();
        assert_eq!(task.status, crate::protocol::TaskStatus::Cancelled);
    }
}
