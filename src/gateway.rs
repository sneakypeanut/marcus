//! ZeroClaw `/ws/chat` client. One connection per turn, same frame order as
//! `~/.zeroclaw/voice/shim.py`: `session_start`, `connect`, `connected`, `message`.

use anyhow::{anyhow, Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use std::future::Future;
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;
use tokio_tungstenite::{connect_async, tungstenite::Message};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const READ_TIMEOUT: Duration = Duration::from_secs(120);
const APPROVAL_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalPrompt {
    pub request_id: String,
    pub tool: String,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    Approve,
    Always,
    Deny,
}

impl ApprovalDecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Approve => "approve",
            Self::Always => "always",
            Self::Deny => "deny",
        }
    }
}

pub type ApprovalDecider = Box<
    dyn Fn(ApprovalPrompt) -> Pin<Box<dyn Future<Output = ApprovalDecision> + Send>> + Send + Sync,
>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GatewayEvent {
    Chunk(String),
    Tool { name: String, detail: String },
    Done,
    Error(String),
    ApprovalRequired(String),
    /// A steering message was sent into the running turn.
    Steered(String),
}

#[derive(Clone)]
pub struct GatewayClient {
    ws_url: String,
    token: String,
}

impl GatewayClient {
    pub fn new(ws_url: impl Into<String>, token: impl Into<String>) -> Self {
        Self {
            ws_url: ws_url.into(),
            token: token.into(),
        }
    }

    pub fn chat_url(&self, agent: &str, session_id: &str) -> String {
        let sep = if self.ws_url.contains('?') { '&' } else { '?' };
        format!(
            "{}{sep}agent={}&session_id={}&token={}",
            self.ws_url.trim_end_matches('/').trim_end_matches('?'),
            encode_query(agent),
            encode_query(session_id),
            encode_query(&self.token),
        )
    }

    /// Run one gateway turn. `on_event` is called in order and never re-entered.
    pub async fn send_turn<F>(
        &self,
        agent: &str,
        session_id: &str,
        message: &str,
        on_event: F,
    ) -> Result<()>
    where
        F: FnMut(GatewayEvent),
    {
        self.send_turn_with_approval(agent, session_id, message, None, on_event)
            .await
    }

    /// Run one gateway turn, optionally resolving approval requests interactively
    /// (e.g. via an Omarchy desktop popup) over the same open WebSocket.
    pub async fn send_turn_with_approval<F>(
        &self,
        agent: &str,
        session_id: &str,
        message: &str,
        approver: Option<&ApprovalDecider>,
        on_event: F,
    ) -> Result<()>
    where
        F: FnMut(GatewayEvent),
    {
        self.send_turn_steerable(agent, session_id, message, approver, None, on_event)
            .await
    }

    /// Like `send_turn_with_approval`, and also forwards each text from `steer`
    /// into the running turn; the gateway hands it to the agent between tool
    /// rounds. Each forwarded text is reported as `GatewayEvent::Steered`.
    pub async fn send_turn_steerable<F>(
        &self,
        agent: &str,
        session_id: &str,
        message: &str,
        approver: Option<&ApprovalDecider>,
        mut steer: Option<&mut tokio::sync::mpsc::UnboundedReceiver<String>>,
        mut on_event: F,
    ) -> Result<()>
    where
        F: FnMut(GatewayEvent),
    {
        let url = self.chat_url(agent, session_id);
        let (mut ws, _) = tokio::time::timeout(CONNECT_TIMEOUT, connect_async(&url))
            .await
            .map_err(|_| anyhow!("gateway connect timed out for session {session_id}"))?
            .with_context(|| format!("gateway connect failed for session {session_id}"))?;

        let start = next_json(&mut ws).await.context("session_start")?;
        let _ = start.get("session_id").and_then(|v| v.as_str());

        ws.send(Message::Text(r#"{"type":"connect"}"#.into()))
            .await
            .context("send connect")?;
        let _connected = next_json(&mut ws).await.context("connected")?;

        let body = serde_json::json!({"type": "message", "content": message});
        ws.send(Message::Text(body.to_string().into()))
            .await
            .context("send message")?;

        loop {
            let next = match steer.as_deref_mut() {
                Some(rx) => tokio::select! {
                    frame = next_json(&mut ws) => frame,
                    Some(text) = rx.recv() => {
                        let body = serde_json::json!({"type": "message", "content": text});
                        ws.send(Message::Text(body.to_string().into()))
                            .await
                            .context("send steering message")?;
                        on_event(GatewayEvent::Steered(text));
                        continue;
                    }
                },
                None => next_json(&mut ws).await,
            };
            let frame = match next {
                Ok(v) => v,
                Err(err) => {
                    on_event(GatewayEvent::Error(err.to_string()));
                    return Err(err);
                }
            };
            let kind = frame.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if kind == "chunk" {
                if let Some(text) = frame.get("content").and_then(|v| v.as_str()) {
                    if !text.is_empty() {
                        on_event(GatewayEvent::Chunk(text.to_string()));
                    }
                }
            } else if kind == "done" {
                on_event(GatewayEvent::Done);
                return Ok(());
            } else if kind == "error"
                && frame
                    .get("code")
                    .and_then(|v| v.as_str())
                    .is_some_and(|c| c.starts_with("STEERING") || c == "EMPTY_CONTENT")
            {
                // A rejected steering message; the turn itself keeps running.
                tracing::warn!(?frame, "gateway rejected a steering message");
            } else if kind == "error" {
                let detail = frame
                    .get("message")
                    .or_else(|| frame.get("content"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("agent error")
                    .to_string();
                on_event(GatewayEvent::Error(detail));
                return Ok(());
            } else if kind.contains("approval") {
                let req_id = frame
                    .get("request_id")
                    .or_else(|| frame.get("approval_id"))
                    .or_else(|| frame.get("id"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                if let (Some(decider), Some(request_id)) = (approver, req_id) {
                    let tool = frame
                        .get("tool")
                        .or_else(|| frame.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("action")
                        .to_string();
                    let detail = ["command", "summary", "reason", "description", "arguments", "content", "input"]
                        .iter()
                        .find_map(|key| frame.get(*key).and_then(value_text))
                        .unwrap_or_else(|| "Agent requested permission to proceed.".to_string());
                    on_event(GatewayEvent::Tool {
                        name: format!("approval:{tool}"),
                        detail: detail.clone(),
                    });
                    let decision = decider(ApprovalPrompt {
                        request_id: request_id.clone(),
                        tool,
                        detail,
                    })
                    .await;
                    let reply = serde_json::json!({
                        "type": "approval_response",
                        "request_id": request_id,
                        "decision": decision.as_str(),
                    });
                    ws.send(Message::Text(reply.to_string().into()))
                        .await
                        .context("send approval_response")?;
                } else {
                    on_event(GatewayEvent::ApprovalRequired(
                        "That needs approval on the desktop before I can run it.".to_string(),
                    ));
                    return Ok(());
                }
            } else if is_tool(kind) {
                on_event(tool_event(&frame));
            }
        }
    }
}

/// Show a native Omarchy desktop notification popup with Approve / Always Allow / Decline
/// buttons and block until the user clicks one (or times out to Deny).
pub fn desktop_popup_approver() -> ApprovalDecider {
    Box::new(|prompt| {
        Box::pin(async move {
            let title = format!("ZeroClaw Approval: {}", prompt.tool);
            let body = if prompt.detail.len() > 280 {
                format!("{}...", &prompt.detail[..280])
            } else {
                prompt.detail
            };
            let child = tokio::process::Command::new("notify-send")
                .args([
                    "--app-name=ZeroClaw Voice",
                    "--urgency=critical",
                    "--action=approve=Approve",
                    "--action=always=Always Allow",
                    "--action=deny=Decline",
                    "--wait",
                    &title,
                    &body,
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn();

            let Ok(child) = child else {
                tracing::warn!("failed to spawn notify-send for desktop approval; denying");
                return ApprovalDecision::Deny;
            };

            match tokio::time::timeout(APPROVAL_TIMEOUT, child.wait_with_output()).await {
                Ok(Ok(output)) if output.status.success() => {
                    match String::from_utf8_lossy(&output.stdout).trim() {
                        "approve" => ApprovalDecision::Approve,
                        "always" => ApprovalDecision::Always,
                        _ => ApprovalDecision::Deny,
                    }
                }
                _ => ApprovalDecision::Deny,
            }
        })
    })
}

fn is_tool(kind: &str) -> bool {
    kind == "tool"
        || kind == "tool_call"
        || kind == "tool_result"
        || kind == "tool_use"
        || kind.starts_with("tool_")
}

fn tool_event(frame: &Value) -> GatewayEvent {
    let name = frame
        .get("name")
        .or_else(|| frame.get("tool"))
        .and_then(|v| v.as_str())
        .unwrap_or("tool")
        .to_string();
    let detail = ["content", "detail", "text", "output", "input"]
        .iter()
        .find_map(|key| frame.get(*key).and_then(value_text))
        .unwrap_or_default();
    GatewayEvent::Tool { name, detail }
}

fn value_text(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Null => None,
        other => {
            let s = other.to_string();
            if s.is_empty() || s == "null" {
                None
            } else {
                Some(s)
            }
        }
    }
}

async fn next_json<S>(ws: &mut S) -> Result<Value>
where
    S: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>>
        + SinkExt<Message>
        + Unpin,
{
    loop {
        let msg = tokio::time::timeout(READ_TIMEOUT, ws.next())
            .await
            .map_err(|_| anyhow!("gateway read timed out"))?
            .ok_or_else(|| anyhow!("gateway closed the socket"))??;
        match msg {
            Message::Text(text) => {
                match serde_json::from_str::<Value>(&text) {
                    Ok(v) => return Ok(v),
                    Err(_) => continue,
                }
            }
            Message::Ping(payload) => {
                ws.send(Message::Pong(payload)).await.ok();
            }
            Message::Close(_) => return Err(anyhow!("gateway closed the socket")),
            _ => {}
        }
    }
}

fn encode_query(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_async;

    #[test]
    fn chat_url_encodes_token_and_session() {
        let client = GatewayClient::new("ws://127.0.0.1:9/ws/chat", "a b");
        let url = client.chat_url("omarchy", "task-1");
        assert!(url.starts_with("ws://127.0.0.1:9/ws/chat?"));
        assert!(url.contains("agent=omarchy"));
        assert!(url.contains("session_id=task-1"));
        assert!(url.contains("token=a%20b"));
    }

    async fn serve(script: Vec<&'static str>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(sock).await.unwrap();
            for (i, frame) in script.into_iter().enumerate() {
                if i == 1 || i == 2 {
                    let _ = ws.next().await;
                }
                ws.send(Message::Text(frame.into())).await.unwrap();
            }
            let _ = ws.next().await;
        });
        format!("ws://{addr}/ws/chat")
    }

    #[tokio::test]
    async fn send_turn_emits_chunk_tool_and_done_in_order() {
        let url = serve(vec![
            r#"{"type":"session_start","session_id":"task-9"}"#,
            r#"{"type":"connected"}"#,
            r#"{"type":"tool_call","name":"shell","content":"pwd"}"#,
            r#"{"type":"chunk","content":"pong"}"#,
            r#"{"type":"done"}"#,
        ])
        .await;
        let client = GatewayClient::new(url, "tok");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        client
            .send_turn("omarchy", "task-9", "hello", move |ev| {
                sink.lock().unwrap().push(format!("{ev:?}"));
            })
            .await
            .unwrap();
        let got = seen.lock().unwrap().clone();
        assert_eq!(
            got,
            vec![
                r#"Tool { name: "shell", detail: "pwd" }"#.to_string(),
                r#"Chunk("pong")"#.to_string(),
                "Done".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn approval_stops_the_turn() {
        let url = serve(vec![
            r#"{"type":"session_start","session_id":"s"}"#,
            r#"{"type":"connected"}"#,
            r#"{"type":"approval_required"}"#,
            r#"{"type":"chunk","content":"should-not-arrive"}"#,
        ])
        .await;
        let client = GatewayClient::new(url, "tok");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        client
            .send_turn("voice", "s", "x", move |ev| sink.lock().unwrap().push(ev))
            .await
            .unwrap();
        let got = seen.lock().unwrap().clone();
        assert_eq!(got.len(), 1);
        assert!(matches!(got[0], GatewayEvent::ApprovalRequired(_)));
    }

    #[tokio::test]
    async fn interactive_approval_sends_decision_and_continues_turn() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_decision = Arc::new(Mutex::new(None::<Value>));
        let server_seen = seen_decision.clone();
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(sock).await.unwrap();
            ws.send(Message::Text(r#"{"type":"session_start","session_id":"s"}"#.into()))
                .await
                .unwrap();
            let _ = ws.next().await; // connect
            ws.send(Message::Text(r#"{"type":"connected"}"#.into()))
                .await
                .unwrap();
            let _ = ws.next().await; // message
            ws.send(Message::Text(
                r#"{"type":"approval_request","request_id":"req-42","tool":"shell","command":"pkexec pacman -Syu"}"#
                    .into(),
            ))
            .await
            .unwrap();
            if let Some(Ok(Message::Text(raw))) = ws.next().await {
                *server_seen.lock().unwrap() = serde_json::from_str(&raw).ok();
            }
            ws.send(Message::Text(r#"{"type":"chunk","content":"Approved and done."}"#.into()))
                .await
                .unwrap();
            ws.send(Message::Text(r#"{"type":"done"}"#.into()))
                .await
                .unwrap();
        });

        let client = GatewayClient::new(format!("ws://{addr}/ws/chat"), "tok");
        let approver: ApprovalDecider = Box::new(|p| {
            Box::pin(async move {
                assert_eq!(p.request_id, "req-42");
                assert_eq!(p.tool, "shell");
                ApprovalDecision::Approve
            })
        });
        let chunks = Arc::new(Mutex::new(Vec::new()));
        let sink = chunks.clone();
        client
            .send_turn_with_approval("voice", "s", "update system", Some(&approver), move |ev| {
                if let GatewayEvent::Chunk(c) = ev {
                    sink.lock().unwrap().push(c);
                }
            })
            .await
            .unwrap();

        let reply = seen_decision.lock().unwrap().clone().unwrap();
        assert_eq!(reply["type"], "approval_response");
        assert_eq!(reply["request_id"], "req-42");
        assert_eq!(reply["decision"], "approve");
        assert_eq!(chunks.lock().unwrap().join(""), "Approved and done.");
    }
}
