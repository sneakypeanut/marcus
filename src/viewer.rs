// Owned by OpenCode (t1s): Single-window loopback HTTP + SSE live viewer UI
//
// The viewer is deliberately dependency-free on the browser side: one HTML
// document, inline CSS and JavaScript, no CDN or external assets. It reads
// state from SharedState, forwards commands over the daemon's mpsc channel,
// and streams DaemonEvent values as Server-Sent Events.

use crate::protocol::{A2uiActionPayload, AppStateSnapshot, IpcCommand, TaskStatus};
use crate::state::SharedState;
use crate::workers::WorkerPool;
use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::{
        HeaderMap, Request, StatusCode, Uri,
        header::{HOST, ORIGIN},
        uri::Authority,
    },
    middleware::{self, Next},
    response::{
        Html, IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use std::{convert::Infallible, time::Duration};
use tokio::sync::{broadcast, mpsc};
use tokio_stream::Stream;

#[derive(Clone)]
struct ViewerState {
    shared: SharedState,
    cmd_tx: mpsc::Sender<IpcCommand>,
    workers: Option<WorkerPool>,
}

/// Build the viewer router. Host and Origin checks protect loopback endpoints
/// from DNS rebinding and cross-origin requests.
pub fn router(state: SharedState, cmd_tx: mpsc::Sender<IpcCommand>) -> Router {
    router_with_workers(state, cmd_tx, None)
}

pub fn router_with_workers(
    state: SharedState,
    cmd_tx: mpsc::Sender<IpcCommand>,
    workers: Option<WorkerPool>,
) -> Router {
    let app = ViewerState {
        shared: state,
        cmd_tx,
        workers,
    };

    Router::new()
        .route("/", get(index))
        .route("/api/state", get(api_state))
        .route("/api/status", get(api_status))
        .route("/api/events", get(api_events))
        .route("/api/command", post(api_command))
        .route("/api/a2ui", post(api_a2ui))
        .route("/api/a2ui/action", post(api_a2ui_action))
        .layer(middleware::from_fn(validate_request))
        .with_state(app)
}

async fn api_a2ui(
    State(app): State<ViewerState>,
    Json(envelope): Json<serde_json::Value>,
) -> impl IntoResponse {
    match crate::a2ui::apply_envelope(&app.shared, &envelope) {
        Ok(surface_id) => (
            StatusCode::OK,
            Json(serde_json::json!({ "ok": true, "surface_id": surface_id })),
        ),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "ok": false, "message": format!("{err:#}") })),
        ),
    }
}

async fn api_a2ui_action(
    State(app): State<ViewerState>,
    Json(payload): Json<A2uiActionPayload>,
) -> impl IntoResponse {
    match app.cmd_tx.send(IpcCommand::A2uiAction(payload)).await {
        Ok(()) => (
            StatusCode::OK,
            Json(serde_json::json!({ "ok": true, "message": "action queued" })),
        ),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "ok": false, "message": "voice daemon unavailable" })),
        ),
    }
}

async fn validate_request(request: Request<Body>, next: Next) -> Response {
    let headers = request.headers();
    if !has_loopback_host(headers) || !has_same_origin_if_present(headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    next.run(request).await
}

fn has_loopback_host(headers: &HeaderMap) -> bool {
    headers
        .get(HOST)
        .and_then(|value| value.to_str().ok())
        .is_some_and(is_loopback_authority)
}

fn has_same_origin_if_present(headers: &HeaderMap) -> bool {
    let Some(origin) = headers.get(ORIGIN) else {
        return true;
    };
    let Ok(origin) = origin.to_str() else {
        return false;
    };
    let Ok(uri) = origin.parse::<Uri>() else {
        return false;
    };
    if !uri
        .scheme_str()
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("http"))
        || !uri.path().is_empty() && uri.path() != "/"
        || origin.contains('?')
        || origin.contains('#')
    {
        return false;
    }
    let Some(origin_authority) = uri.authority() else {
        return false;
    };
    let Some(host) = headers.get(HOST).and_then(|value| value.to_str().ok()) else {
        return false;
    };
    is_loopback_authority(origin_authority.as_str())
        && origin_authority.as_str().eq_ignore_ascii_case(host)
}

fn is_loopback_authority(raw: &str) -> bool {
    let Ok(authority) = raw.parse::<Authority>() else {
        return false;
    };
    if authority.as_str().contains('@') {
        return false;
    }
    matches!(
        authority
            .host()
            .trim_start_matches('[')
            .trim_end_matches(']'),
        "localhost" | "127.0.0.1" | "::1"
    )
}

async fn index() -> Html<&'static str> {
    Html(VIEWER_HTML)
}

async fn api_state(State(app): State<ViewerState>) -> Json<AppStateSnapshot> {
    Json(app.shared.snapshot())
}

/// Compact status endpoint for the `zeroclaw_voice` plugin tool (avoids dumping
/// the entire transcript history and verbose tool logs into the LLM context).
/// Always includes all active (`Queued` / `Running`) tasks first (newest first),
/// followed by the most recent finished tasks up to 10 total.
async fn api_status(State(app): State<ViewerState>) -> Json<serde_json::Value> {
    let snap = app.shared.snapshot();
    let (mut active, mut finished): (Vec<_>, Vec<_>) = snap
        .tasks
        .into_iter()
        .partition(|t| matches!(t.status, TaskStatus::Queued | TaskStatus::Running));
    active.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    finished.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    let remaining = 10usize.saturating_sub(active.len());
    active.extend(finished.into_iter().take(remaining));
    let tasks: Vec<serde_json::Value> = active
        .into_iter()
        .map(|t| {
            serde_json::json!({
                "id": t.id,
                "status": t.status,
                "prompt": t.prompt.chars().take(160).collect::<String>(),
                "summary": t.summary.map(|s| s.chars().take(200).collect::<String>()),
                "running_for_secs": matches!(t.status, TaskStatus::Queued | TaskStatus::Running)
                    .then(|| (chrono::Utc::now() - t.created_at).num_seconds()),
                "doing_now": t.tool_events.last().map(|e| e.chars().take(120).collect::<String>()),
                "error": t.error,
            })
        })
        .collect();
    Json(serde_json::json!({
        "call_state": snap.call_state,
        "call_source": snap.call_source,
        "voice_session_id": snap.voice_session_id,
        "last_error": snap.last_error,
        "active_tasks": snap.active_tasks,
        "tasks": tasks,
    }))
}

async fn api_events(
    State(app): State<ViewerState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let mut rx = app.shared.subscribe();

    let stream = async_stream::stream! {
        loop {
            match rx.recv().await {
                Ok(event) => {
                    let data = serde_json::to_string(&event)
                        .unwrap_or_else(|_| "{\"type\":\"serialize_error\"}".to_string());
                    yield Ok(Event::default().data(data));
                }
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    // Tell the browser to re-read the snapshot instead of
                    // pretending it saw every intermediate event.
                    yield Ok(Event::default().data(format!(
                        "{{\"type\":\"lagged\",\"skipped\":{skipped}}}"
                    )));
                }
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    };

    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keep-alive"),
    )
}

async fn api_command(
    State(app): State<ViewerState>,
    Json(cmd): Json<IpcCommand>,
) -> impl IntoResponse {
    if let IpcCommand::AvatarMode { mode } = &cmd {
        return match crate::avatar_telemetry::send_display_mode(mode) {
            Ok(next) => (
                StatusCode::OK,
                Json(serde_json::json!({
                    "ok": true,
                    "mode": next,
                    "message": format!("avatar mode is {next}"),
                })),
            ),
            Err(err) => (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "ok": false,
                    "message": format!("{err:#}"),
                })),
            ),
        };
    }
    if let Some(workers) = &app.workers {
        match cmd {
            IpcCommand::DispatchTask { prompt } => {
                let (task, deduplicated) = workers.dispatch_checked(prompt);
                let message = if deduplicated {
                    format!("already running as task {}", task.id)
                } else {
                    format!("dispatched task {}", task.id)
                };
                return (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "ok": true,
                        "task_id": task.id,
                        "deduplicated": deduplicated,
                        "message": message,
                    })),
                );
            }
            IpcCommand::SteerTask { id, prompt } => {
                let ok = workers.steer(&id, &prompt);
                return (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "ok": ok,
                        "message": if ok {
                            format!("sent new instructions to task {id}")
                        } else {
                            format!("task {id} is not running; dispatch a new task instead")
                        },
                    })),
                );
            }
            IpcCommand::CancelTask { id } => {
                if id.eq_ignore_ascii_case("all") || id == "*" {
                    let count = workers.cancel_all();
                    return (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": count > 0,
                            "cancelled": count,
                            "message": if count > 0 {
                                format!("cancelled {count} active task(s)")
                            } else {
                                "no active tasks to cancel".to_string()
                            },
                        })),
                    );
                } else {
                    let ok = workers.cancel(&id);
                    return (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": ok,
                            "cancelled": usize::from(ok),
                            "message": if ok {
                                format!("cancelled task {id}")
                            } else {
                                format!("task {id} not running")
                            },
                        })),
                    );
                }
            }
            other => {
                return match app.cmd_tx.send(other).await {
                    Ok(()) => (
                        StatusCode::OK,
                        Json(serde_json::json!({ "ok": true, "message": "command queued" })),
                    ),
                    Err(_) => (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(serde_json::json!({
                            "ok": false,
                            "message": "voice daemon is not accepting commands"
                        })),
                    ),
                };
            }
        }
    }
    match app.cmd_tx.send(cmd).await {
        Ok(()) => (
            StatusCode::OK,
            Json(serde_json::json!({ "ok": true, "message": "command queued" })),
        ),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "ok": false,
                "message": "voice daemon is not accepting commands"
            })),
        ),
    }
}

const VIEWER_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ZeroClaw Voice</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b0e13;
    --panel: #121722;
    --panel-2: #171e2b;
    --line: #263044;
    --text: #e6edf7;
    --dim: #8b98ad;
    --accent: #7aa2f7;
    --ok: #9ece6a;
    --warn: #e0af68;
    --bad: #f7768e;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; min-height: 100%; }
  body {
    background: var(--bg);
    color: var(--text);
    font: 14px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    gap: 16px; padding: 18px 22px; border-bottom: 1px solid var(--line);
    position: sticky; top: 0; background: rgba(11, 14, 19, .94);
    backdrop-filter: blur(8px); z-index: 2;
  }
  h1 { margin: 0; font-size: 17px; letter-spacing: .01em; }
  h2 { margin: 0 0 12px; font-size: 13px; text-transform: uppercase; letter-spacing: .09em; color: var(--dim); }
  #session { margin: 4px 0 0; color: var(--dim); font-size: 12px; }
  .badge {
    border: 1px solid var(--line); border-radius: 999px; padding: 6px 13px;
    font-size: 12px; font-weight: 650; text-transform: uppercase; letter-spacing: .08em;
    color: var(--dim); background: var(--panel);
  }
  .badge.live { color: var(--ok); border-color: rgba(158, 206, 106, .45); }
  .badge.connecting { color: var(--warn); border-color: rgba(224, 175, 104, .45); }
  .badge.muted { color: var(--warn); border-color: rgba(224, 175, 104, .45); }
  .badge.error { color: var(--bad); border-color: rgba(247, 118, 142, .5); }
  main { max-width: 1240px; margin: 0 auto; padding: 20px 22px 44px; }
  .controls { display: flex; flex-wrap: wrap; gap: 9px; margin-bottom: 14px; }
  button {
    appearance: none; border: 1px solid var(--line); border-radius: 9px;
    background: var(--panel-2); color: var(--text); padding: 8px 14px;
    font: inherit; font-weight: 600; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button:active { transform: translateY(1px); }
  button.primary { background: #1d2a44; border-color: #38507c; }
  button.danger { color: var(--bad); }
  button:disabled { opacity: .45; cursor: default; }
  input {
    flex: 1; min-width: 160px; border: 1px solid var(--line); border-radius: 9px;
    background: var(--bg); color: var(--text); padding: 8px 10px; font: inherit;
  }
  input:focus { outline: none; border-color: var(--accent); }
  .error {
    margin: 0 0 14px; padding: 9px 12px; border: 1px solid rgba(247, 118, 142, .4);
    border-radius: 9px; background: rgba(247, 118, 142, .08); color: var(--bad);
  }
  .columns { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 16px; }
  @media (max-width: 900px) { .columns { grid-template-columns: 1fr; } }
  .panel {
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 14px; padding: 15px; min-width: 0;
  }
  .feed { display: flex; flex-direction: column; gap: 8px; max-height: 62vh; overflow-y: auto; padding-right: 4px; }
  .entry { border-left: 2px solid var(--line); padding: 2px 0 2px 10px; }
  .entry .meta { display: flex; gap: 7px; align-items: baseline; margin-bottom: 2px; }
  .entry .src { font-size: 10px; font-weight: 750; letter-spacing: .08em; }
  .entry .src.desktop { color: var(--accent); }
  .entry .src.phone { color: var(--ok); }
  .entry .role { font-size: 11px; color: var(--dim); text-transform: uppercase; letter-spacing: .07em; }
  .entry .time { margin-left: auto; font-size: 11px; color: var(--dim); }
  .entry .body { white-space: pre-wrap; overflow-wrap: anywhere; }
  .entry[data-role="tool"] .body { color: var(--dim); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  .task {
    background: var(--panel-2); border: 1px solid var(--line);
    border-radius: 11px; padding: 11px; margin-bottom: 9px;
  }
  .task-head { display: flex; gap: 8px; align-items: center; margin-bottom: 6px; }
  .task-prompt { font-weight: 650; overflow-wrap: anywhere; flex: 1; }
  .tag { font-size: 10px; font-weight: 750; text-transform: uppercase; letter-spacing: .07em; padding: 2px 7px; border-radius: 999px; border: 1px solid var(--line); color: var(--dim); }
  .tag.running, .tag.queued { color: var(--warn); }
  .tag.completed { color: var(--ok); }
  .tag.failed, .tag.cancelled { color: var(--bad); }
  .tool-log { margin: 7px 0 0; padding: 0; list-style: none; max-height: 110px; overflow-y: auto; }
  .tool-log li { font: 11px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--dim); white-space: pre-wrap; overflow-wrap: anywhere; }
  .task-output { margin-top: 7px; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; color: var(--text); }
  .empty { color: var(--dim); font-size: 12px; padding: 4px 0 10px; }
  #dispatch { display: flex; gap: 7px; margin-bottom: 12px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>ZeroClaw Voice</h1>
    <p id="session">session: connecting...</p>
  </div>
  <div id="badge" class="badge idle">idle</div>
</header>
<main>
  <section class="controls">
    <button id="start" class="primary">Start call</button>
    <button id="stop">Hang up</button>
    <button id="mute">Mute</button>
    <button id="reset">New session</button>
  </section>
  <p id="error" class="error" hidden></p>
  <section class="columns">
    <div class="panel">
      <h2>Live transcript</h2>
      <div id="transcript" class="feed"></div>
    </div>
    <div class="panel">
      <h2>Background threads <span id="active-count"></span></h2>
      <form id="dispatch">
        <input id="prompt" placeholder="Dispatch a background task..." autocomplete="off">
        <button type="submit" class="primary">Dispatch</button>
      </form>
      <div id="task-list"></div>
    </div>
  </section>
</main>
<script>
(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var badge = $("badge");
  var session = $("session");
  var errorBox = $("error");
  var feed = $("transcript");
  var taskList = $("task-list");
  var activeCount = $("active-count");
  var promptInput = $("prompt");

  var tasks = new Map();
  var seenTranscript = new Set();
  var callState = "idle";

  function text(tag, className, value) {
    var el = document.createElement(tag);
    if (className) el.className = className;
    if (value !== undefined) el.textContent = String(value);
    return el;
  }

  function normalizeState(value) {
    var s = String(value || "idle").toLowerCase();
    return ["idle", "connecting", "live", "muted", "error"].indexOf(s) >= 0 ? s : "idle";
  }

  function setCallState(value) {
    callState = normalizeState(value);
    badge.textContent = callState;
    badge.className = "badge " + callState;
    $("mute").textContent = callState === "muted" ? "Unmute" : "Mute";
  }

  function setError(message) {
    if (message) {
      errorBox.textContent = String(message);
      errorBox.hidden = false;
    } else {
      errorBox.textContent = "";
      errorBox.hidden = true;
    }
  }

  function sourceLabel(source) {
    return source === "phone" ? "[PHONE]" : "[DESK]";
  }

  function roleLabel(role) {
    var r = String(role || "system");
    return r.charAt(0).toUpperCase() + r.slice(1);
  }

  function timeLabel(timestamp) {
    var d = new Date(timestamp);
    return isNaN(d.getTime()) ? "" : d.toLocaleTimeString();
  }

  function renderEntry(entry) {
    if (!entry || seenTranscript.has(entry.id)) return;
    seenTranscript.add(entry.id);

    var row = document.createElement("div");
    row.className = "entry";
    row.dataset.role = String(entry.role || "system");

    var meta = document.createElement("div");
    meta.className = "meta";
    meta.appendChild(text("span", "src " + (entry.source === "phone" ? "phone" : "desktop"), sourceLabel(entry.source)));
    meta.appendChild(text("span", "role", roleLabel(entry.role)));
    meta.appendChild(text("span", "time", timeLabel(entry.timestamp)));
    row.appendChild(meta);
    row.appendChild(text("div", "body", entry.content));
    feed.appendChild(row);

    var nearBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 120;
    if (nearBottom) feed.scrollTop = feed.scrollHeight;
  }

  function renderTask(task) {
    if (!task || !task.id) return;
    tasks.set(task.id, task);

    var card = document.createElement("div");
    card.className = "task";

    var head = document.createElement("div");
    head.className = "task-head";
    head.appendChild(text("div", "task-prompt", task.prompt || "(no prompt)"));
    head.appendChild(text("span", "tag " + String(task.status || "queued"), String(task.status || "queued")));
    if (task.status === "queued" || task.status === "running") {
      var cancel = text("button", "danger", "Cancel");
      cancel.type = "button";
      cancel.addEventListener("click", function () {
        sendCommand("cancel_task", { id: task.id });
      });
      head.appendChild(cancel);
    }
    card.appendChild(head);

    var events = Array.isArray(task.tool_events) ? task.tool_events : [];
    if (events.length) {
      var log = document.createElement("ul");
      log.className = "tool-log";
      events.forEach(function (line) {
        log.appendChild(text("li", null, line));
      });
      card.appendChild(log);
    }

    var output = task.summary || task.output || "";
    if (output) card.appendChild(text("div", "task-output", output));
    if (task.error) card.appendChild(text("div", "task-output", "Error: " + task.error));

    var empty = taskList.querySelector(".empty");
    if (empty) empty.remove();
    var existing = taskList.querySelector('[data-task-id="' + task.id + '"]');
    if (existing) existing.replaceWith(card);
    else taskList.appendChild(card);
    card.dataset.taskId = task.id;
    updateActiveCount();
  }

  function renderTasks(list) {
    tasks.clear();
    taskList.replaceChildren();
    (list || []).forEach(renderTask);
    if (!list || list.length === 0) {
      taskList.appendChild(text("div", "empty", "No background tasks yet."));
    }
    updateActiveCount();
  }

  function updateActiveCount() {
    var active = 0;
    tasks.forEach(function (task) {
      if (task.status === "queued" || task.status === "running") active += 1;
    });
    activeCount.textContent = active ? "(" + active + ")" : "";
  }

  function applySnapshot(snapshot) {
    if (!snapshot) return;
    setCallState(snapshot.call_state);
    setError(snapshot.last_error);
    session.textContent = "session: " + (snapshot.voice_session_id || "unknown");
    feed.replaceChildren();
    seenTranscript.clear();
    (snapshot.transcript || []).forEach(renderEntry);
    renderTasks(snapshot.tasks || []);
  }

  function handleEvent(event) {
    if (!event || !event.type) return;
    switch (event.type) {
      case "call_state_changed":
        setCallState(event.state);
        setError(event.error);
        break;
      case "transcript_appended":
        renderEntry(event.entry);
        break;
      case "task_updated":
        renderTask(event.task);
        break;
      case "session_reset":
        session.textContent = "session: " + (event.voice_session_id || "unknown");
        feed.replaceChildren();
        seenTranscript.clear();
        break;
      case "proactive_announcement":
        renderEntry({
          id: "announcement-" + Date.now() + "-" + Math.random(),
          timestamp: new Date().toISOString(),
          source: "desktop",
          role: "system",
          content: event.text
        });
        break;
      case "lagged":
        refreshSnapshot();
        break;
      default:
        break;
    }
  }

  function sendCommand(cmd, extra) {
    var payload = Object.assign({ cmd: cmd }, extra || {});
    return fetch("/api/command", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload)
    }).then(function (response) {
      if (!response.ok) throw new Error("command failed (" + response.status + ")");
      return response.json();
    }).catch(function (err) {
      setError(err.message);
    });
  }

  function refreshSnapshot() {
    fetch("/api/state")
      .then(function (response) { return response.json(); })
      .then(applySnapshot)
      .catch(function (err) { setError("viewer: " + err.message); });
  }

  $("start").addEventListener("click", function () { sendCommand("call_start"); });
  $("stop").addEventListener("click", function () { sendCommand("call_stop"); });
  $("mute").addEventListener("click", function () { sendCommand("call_mute_toggle"); });
  $("reset").addEventListener("click", function () {
    if (window.confirm("Reset the voice conversation session?")) sendCommand("reset_session");
  });
  $("dispatch").addEventListener("submit", function (event) {
    event.preventDefault();
    var prompt = promptInput.value.trim();
    if (!prompt) return;
    sendCommand("dispatch_task", { prompt: prompt }).then(function () {
      promptInput.value = "";
    });
  });

  var events = new EventSource("/api/events");
  events.onmessage = function (message) {
    try { handleEvent(JSON.parse(message.data)); }
    catch (err) { setError("viewer: bad event payload"); }
  };
  events.onerror = function () {
    // EventSource reconnects on its own; the snapshot fills any gap.
    setError("");
  };

  refreshSnapshot();
})();
</script>
</body>
</html>
"##;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{CallSource, TranscriptRole};
    use std::time::Duration;
    use tokio::net::TcpListener;
    use tokio::task::JoinHandle;

    async fn spawn_viewer(
        state: SharedState,
        cmd_tx: mpsc::Sender<IpcCommand>,
    ) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router(state, cmd_tx);
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), handle)
    }

    fn test_state() -> (tempfile::TempDir, SharedState, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let transcript_path = dir.path().join("transcript.md");
        let state = SharedState::new("viewer-test".to_string(), transcript_path.clone());
        (dir, state, transcript_path)
    }

    #[tokio::test]
    async fn serves_index_state_and_forwards_commands() {
        let (_dir, state, _path) = test_state();
        state.append_transcript(
            CallSource::Desktop,
            TranscriptRole::User,
            "hello from the desk".to_string(),
            None,
        );
        let (tx, mut rx) = mpsc::channel(8);
        let (base, server) = spawn_viewer(state, tx).await;
        let client = reqwest::Client::new();

        let response = client
            .get(format!("{base}/api/state"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let snapshot: serde_json::Value = response.json().await.unwrap();
        assert_eq!(snapshot["call_state"], "idle");
        assert_eq!(snapshot["voice_session_id"], "viewer-test");
        assert_eq!(snapshot["transcript"][0]["content"], "hello from the desk");
        assert_eq!(snapshot["transcript"][0]["source"], "desktop");

        let index = client.get(format!("{base}/")).send().await.unwrap();
        assert_eq!(index.status(), StatusCode::OK);
        let body = index.text().await.unwrap();
        assert!(body.contains("id=\"transcript\""));
        assert!(body.contains("id=\"task-list\""));
        assert!(body.contains("Start call"));

        let command = client
            .post(format!("{base}/api/command"))
            .header(ORIGIN.as_str(), base.as_str())
            .json(&serde_json::json!({ "cmd": "call_start" }))
            .send()
            .await
            .unwrap();
        assert_eq!(command.status(), StatusCode::OK);
        let forwarded = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(forwarded, IpcCommand::CallStart));

        server.abort();
    }

    #[tokio::test]
    async fn rejects_non_loopback_host() {
        let (_dir, state, _path) = test_state();
        let (tx, _rx) = mpsc::channel(8);
        let (base, server) = spawn_viewer(state, tx).await;

        let response = reqwest::Client::new()
            .get(format!("{base}/api/state"))
            .header(HOST.as_str(), "attacker.example")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);

        server.abort();
    }

    #[tokio::test]
    async fn rejects_cross_origin_commands_before_forwarding() {
        let (_dir, state, _path) = test_state();
        let (tx, mut rx) = mpsc::channel(8);
        let (base, server) = spawn_viewer(state, tx).await;

        let response = reqwest::Client::new()
            .post(format!("{base}/api/command"))
            .header(ORIGIN.as_str(), "http://attacker.example")
            .json(&serde_json::json!({ "cmd": "call_start" }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        assert!(
            tokio::time::timeout(Duration::from_millis(50), rx.recv())
                .await
                .is_err()
        );

        server.abort();
    }

    #[tokio::test]
    async fn events_route_opens_an_sse_stream() {
        let (_dir, state, _path) = test_state();
        let (tx, _rx) = mpsc::channel(8);
        let (base, server) = spawn_viewer(state, tx).await;
        let client = reqwest::Client::new();

        let response = client
            .get(format!("{base}/api/events"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let content_type = response
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(content_type.starts_with("text/event-stream"));

        server.abort();
    }

    #[test]
    fn markdown_transcript_preserves_append_order() {
        let (_dir, state, path) = test_state();
        state.append_transcript(
            CallSource::Desktop,
            TranscriptRole::User,
            "first line\nsecond line".to_string(),
            None,
        );
        state.append_transcript(
            CallSource::Phone,
            TranscriptRole::Assistant,
            "reply from the phone".to_string(),
            Some("task-1".to_string()),
        );

        let markdown = std::fs::read_to_string(path).unwrap();
        let lines: Vec<&str> = markdown.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("[DESK][USER]"));
        assert!(lines[0].contains("first line second line"));
        assert!(lines[1].contains("[PHONE][ASSISTANT task=task-1]"));
        assert!(lines[1].contains("reply from the phone"));

        let snapshot = state.snapshot();
        assert_eq!(snapshot.transcript[0].content, "first line\nsecond line");
        assert_eq!(snapshot.transcript[1].content, "reply from the phone");
    }

    #[tokio::test]
    async fn api_status_prioritizes_active_and_newest_tasks_without_transcript() {
        let (_dir, state, _path) = test_state();
        state.append_transcript(
            CallSource::Desktop,
            TranscriptRole::User,
            "should not appear in /api/status".to_string(),
            None,
        );
        let base_time = chrono::Utc::now() - chrono::Duration::minutes(20);
        for i in 0..12 {
            let t = base_time + chrono::Duration::seconds(i);
            state.upsert_task(crate::protocol::BackgroundTask {
                id: format!("old-{i}"),
                session_id: format!("task-old-{i}"),
                prompt: format!("finished task {i}"),
                status: TaskStatus::Completed,
                created_at: t,
                updated_at: t,
                tool_events: Vec::new(),
                summary: None,
                output: String::new(),
                error: None,
            });
        }
        let newest_time = chrono::Utc::now();
        state.upsert_task(crate::protocol::BackgroundTask {
            id: "active-newest".to_string(),
            session_id: "task-active-newest".to_string(),
            prompt: "currently running job".to_string(),
            status: TaskStatus::Running,
            created_at: newest_time,
            updated_at: newest_time,
            tool_events: Vec::new(),
            summary: None,
            output: String::new(),
            error: None,
        });

        let (tx, _rx) = mpsc::channel(8);
        let (base, server) = spawn_viewer(state, tx).await;
        let response = reqwest::Client::new()
            .get(format!("{base}/api/status"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let status: serde_json::Value = response.json().await.unwrap();
        assert!(status.get("transcript").is_none());
        let tasks = status["tasks"].as_array().unwrap();
        assert_eq!(tasks.len(), 10);
        assert_eq!(tasks[0]["id"], "active-newest");
        assert_eq!(tasks[1]["id"], "old-11");

        server.abort();
    }
}
