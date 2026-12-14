use serde::Deserialize;
use serde_json::{json, Value};
use wasi::http::outgoing_handler;
use wasi::http::types::{
    Fields, Method, OutgoingBody, OutgoingRequest, RequestOptions, Scheme,
};
use wasi::io::streams::StreamError;

wit_bindgen::generate!({
    world: "voice-tool",
    path: "wit",
});

use exports::zeroclaw::plugin::plugin_info::Guest as PluginInfoGuest;
use exports::zeroclaw::plugin::tool::{Guest as ToolGuest, ToolResult};

const VOICE_AUTHORITY: &str = "127.0.0.1:9120";
const MAX_RESPONSE_BYTES: usize = 64 * 1024;
const ALLOWED_LAUNCH_TARGETS: &[&str] = &[
    "omarchy-launch-terminal",
    "citrix-sandbox",
    "omarchy-launch-browser",
    "ladybird",
];

struct VoicePlugin;

impl PluginInfoGuest for VoicePlugin {
    fn plugin_name() -> String {
        "zeroclaw-voice".to_string()
    }

    fn plugin_version() -> String {
        env!("CARGO_PKG_VERSION").to_string()
    }
}

#[derive(Debug, Deserialize)]
struct ButtonSpec {
    label: String,
    #[serde(default)]
    action: Option<String>,
}

#[derive(Debug, Deserialize)]
struct VoiceArgs {
    action: String,
    #[serde(default)]
    app: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    buttons: Option<Vec<ButtonSpec>>,
    #[serde(default)]
    surface_id: Option<String>,
    #[serde(default)]
    envelope: Option<Value>,
    #[serde(default)]
    mode: Option<String>,
}

impl ToolGuest for VoicePlugin {
    fn name() -> String {
        "zeroclaw_voice".to_string()
    }

    fn description() -> String {
        "Control the local zeroclaw-voice desktop & SIP live voice daemon. \
         Use this tool whenever the user asks you to call them on the phone, transfer a call, hang up, \
         check voice call status, open a desktop app, open a coding agent terminal, or show an Omarchy popup card. \
         Actions: \
         'call_phone' (dial the user's phone now via SIP; if a desktop call is active, warm-transfers it), \
         'handoff_phone' (alias for call_phone), \
         'status' (call state and background tasks: id, status, prompt, what each is doing now), \
         'dispatch' (start a background worker; returns at once while you keep talking. Use it for anything that needs more than two quick tool steps: multi-step shell work, searching, browsing, reading files, sending messages through other programs. Several workers can run at once; start one per independent job), \
         'steer_task' (send more instructions to a running worker by task_id, such as a correction, an extra step, or 'stop after X'; use it instead of dispatching a duplicate. If it reports the task is not running, dispatch a new one), \
         'cancel_task' (stop a worker by task_id when it is no longer needed or the user changed their mind, or omit task_id / pass 'all' to stop every worker when the user says stop/cancel/kill), \
         'launch_app' (launch allowlisted desktop apps: omarchy-launch-terminal, citrix-sandbox, omarchy-launch-browser, or ladybird), \
         'delegate_code' (open a terminal running a priority coding agent for a coding task), \
         'show_a2ui' (render a native Omarchy Quickshell A2UI v1.0 popup card), \
         'mute_toggle' (toggle microphone mute), \
         'hangup' (end the active desktop voice call), \
         'avatar_mode' (switch the on-screen avatar between background wallpaper and floating overlay; mode is required: background, floating, or toggle). Call avatar_mode immediately when the user asks to float, go to the background, switch mode, or toggle how you appear. Never claim the mode changed unless this action succeeds."
            .to_string()
    }

    fn parameters_schema() -> String {
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "call_phone",
                        "handoff_phone",
                        "status",
                        "dispatch",
                        "steer_task",
                        "cancel_task",
                        "launch_app",
                        "delegate_code",
                        "show_a2ui",
                        "mute_toggle",
                        "hangup",
                        "avatar_mode"
                    ],
                    "description": "The voice daemon action to execute."
                },
                "app": {
                    "type": "string",
                    "enum": [
                        "omarchy-launch-terminal",
                        "citrix-sandbox",
                        "omarchy-launch-browser",
                        "ladybird"
                    ],
                    "description": "Allowlisted desktop app to launch (required when action is 'launch_app')."
                },
                "prompt": {
                    "type": "string",
                    "description": "Task prompt (required for 'dispatch' and 'delegate_code'), or the new instructions for 'steer_task'."
                },
                "task_id": {
                    "type": "string",
                    "description": "Task ID for 'steer_task' (required) or 'cancel_task' ('all' or omitted cancels every active task)."
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional working directory for 'delegate_code'."
                },
                "title": {
                    "type": "string",
                    "description": "Card title for 'show_a2ui'."
                },
                "body": {
                    "type": "string",
                    "description": "Card body text for 'show_a2ui'."
                },
                "buttons": {
                    "type": "array",
                    "description": "Optional clickable buttons for 'show_a2ui' (prefer this over raw 'envelope').",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": { "type": "string", "description": "Button label text." },
                            "action": { "type": "string", "description": "Action identifier sent back when clicked." }
                        },
                        "required": ["label"]
                    }
                },
                "surface_id": {
                    "type": "string",
                    "description": "Optional A2UI surface ID for 'show_a2ui' (default: 'voice-card')."
                },
                "envelope": {
                    "type": "object",
                    "description": "Optional raw A2UI v1.0 updateComponents envelope JSON object (only if you need custom layout; prefer title/body/buttons)."
                },
                "mode": {
                    "type": "string",
                    "enum": ["background", "floating", "toggle"],
                    "description": "Avatar display mode for action 'avatar_mode'. background is the wallpaper, floating is the click-through overlay, toggle flips the current mode."
                }
            },
            "required": ["action"],
            "additionalProperties": false
        })
        .to_string()
    }

    fn execute(args_json: String) -> Result<ToolResult, String> {
        let args: VoiceArgs = serde_json::from_str(&args_json)
            .map_err(|e| format!("invalid zeroclaw_voice arguments: {e}"))?;

        let outcome = match args.action.as_str() {
            "status" => http_request(Method::Get, "/api/status", None),
            "cancel_task" => {
                let id = args
                    .task_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("all");
                let payload = json!({ "cmd": "cancel_task", "id": id });
                http_request(Method::Post, "/api/command", Some(&payload))
            }
            "dispatch" => {
                let prompt = args
                    .prompt
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "dispatch requires 'prompt'".to_string())?;
                let payload = json!({ "cmd": "dispatch_task", "prompt": prompt });
                http_request(Method::Post, "/api/command", Some(&payload))
            }
            "steer_task" => {
                let id = args
                    .task_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "steer_task requires 'task_id'".to_string())?;
                let prompt = args
                    .prompt
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "steer_task requires 'prompt'".to_string())?;
                let payload = json!({ "cmd": "steer_task", "id": id, "prompt": prompt });
                http_request(Method::Post, "/api/command", Some(&payload))
            }
            "launch_app" => {
                let app = args
                    .app
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "launch_app requires 'app'".to_string())?;
                if !ALLOWED_LAUNCH_TARGETS.contains(&app) {
                    return Ok(ToolResult {
                        success: false,
                        output: String::new(),
                        error: Some(format!(
                            "app '{app}' is not allowlisted (allowed: {})",
                            ALLOWED_LAUNCH_TARGETS.join(", ")
                        )),
                    });
                }
                let payload = json!({ "cmd": "launch_app", "command": app });
                http_request(Method::Post, "/api/command", Some(&payload))
            }
            "delegate_code" => {
                let prompt = args
                    .prompt
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "delegate_code requires 'prompt'".to_string())?;
                let payload = json!({
                    "cmd": "delegate_code",
                    "prompt": prompt,
                    "cwd": args.cwd,
                });
                http_request(Method::Post, "/api/command", Some(&payload))
            }
            "call_phone" | "handoff_phone" => {
                let payload = json!({ "cmd": "handoff_to_phone" });
                http_request(Method::Post, "/api/command", Some(&payload))
            }
            "hangup" => {
                let payload = json!({ "cmd": "call_stop" });
                http_request(Method::Post, "/api/command", Some(&payload))
            }
            "mute_toggle" => {
                let payload = json!({ "cmd": "call_mute_toggle" });
                http_request(Method::Post, "/api/command", Some(&payload))
            }
            "avatar_mode" => {
                let mode = args
                    .mode
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "avatar_mode requires 'mode' (background, floating, or toggle)".to_string()
                    })?;
                let canonical = match mode.to_ascii_lowercase().as_str() {
                    "background" | "bg" | "wallpaper" => "background",
                    "floating" | "float" | "overlay" => "floating",
                    "toggle" | "switch" => "toggle",
                    other => {
                        return Ok(ToolResult {
                            success: false,
                            output: String::new(),
                            error: Some(format!(
                                "unknown avatar mode '{other}' (expected background, floating, or toggle)"
                            )),
                        });
                    }
                };
                let payload = json!({ "cmd": "avatar_mode", "mode": canonical });
                http_request(Method::Post, "/api/command", Some(&payload))
            }
            "show_a2ui" => {
                let envelope = if let Some(env) = args.envelope {
                    env
                } else {
                    let surface_id = args
                        .surface_id
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("voice-card");
                    let title = args.title.as_deref().unwrap_or("ZeroClaw Voice");
                    let body = args.body.as_deref().unwrap_or("");
                    let mut children = vec![json!("title"), json!("body")];
                    let mut components = vec![
                        json!({ "id": "title", "component": "Text", "text": title, "variant": "h3" }),
                        json!({ "id": "body", "component": "Text", "text": body, "variant": "body" }),
                    ];
                    if let Some(buttons) = args.buttons {
                        for (idx, btn) in buttons.into_iter().enumerate() {
                            let id = format!("btn_{idx}");
                            let act = btn
                                .action
                                .filter(|s| !s.trim().is_empty())
                                .unwrap_or_else(|| btn.label.to_ascii_lowercase().replace(' ', "_"));
                            children.push(json!(id));
                            components.push(json!({
                                "id": id,
                                "component": "Button",
                                "label": btn.label,
                                "action": { "name": act }
                            }));
                        }
                    }
                    components.insert(
                        0,
                        json!({ "id": "root", "component": "Column", "children": children }),
                    );
                    json!({
                        "version": "v1.0",
                        "updateComponents": {
                            "surfaceId": surface_id,
                            "components": components
                        }
                    })
                };
                http_request(Method::Post, "/api/a2ui", Some(&envelope))
            }
            other => {
                return Ok(ToolResult {
                    success: false,
                    output: String::new(),
                    error: Some(format!("unknown zeroclaw_voice action '{other}'")),
                });
            }
        };

        match outcome {
            // The daemon answers 200 with "ok": false when the command had no
            // effect (such as steering a finished task); report that as a failure.
            Ok((status, body))
                if (200..300).contains(&status)
                    && serde_json::from_str::<Value>(&body)
                        .ok()
                        .and_then(|v| v.get("ok").and_then(Value::as_bool))
                        == Some(false) =>
            {
                Ok(ToolResult {
                    success: false,
                    output: body.clone(),
                    error: Some(body),
                })
            }
            Ok((status, body)) if (200..300).contains(&status) => Ok(ToolResult {
                success: true,
                output: body,
                error: None,
            }),
            Ok((status, body)) => Ok(ToolResult {
                success: false,
                output: body,
                error: Some(format!("zeroclaw-voice returned HTTP {status}")),
            }),
            Err(err) => Ok(ToolResult {
                success: false,
                output: String::new(),
                error: Some(err),
            }),
        }
    }
}

fn http_request(
    method: Method,
    path: &str,
    json_body: Option<&Value>,
) -> Result<(u16, String), String> {
    let headers = Fields::new();
    headers
        .append(&"accept".to_string(), b"application/json")
        .map_err(|e| format!("header error: {e:?}"))?;
    let body_bytes = if let Some(payload) = json_body {
        headers
            .append(&"content-type".to_string(), b"application/json")
            .map_err(|e| format!("header error: {e:?}"))?;
        Some(serde_json::to_vec(payload).map_err(|e| format!("json encode error: {e}"))?)
    } else {
        None
    };

    let request = OutgoingRequest::new(headers);
    request
        .set_method(&method)
        .map_err(|()| "failed to set HTTP method".to_string())?;
    request
        .set_scheme(Some(&Scheme::Http))
        .map_err(|()| "failed to set HTTP scheme".to_string())?;
    request
        .set_authority(Some(VOICE_AUTHORITY))
        .map_err(|()| "failed to set HTTP authority".to_string())?;
    request
        .set_path_with_query(Some(path))
        .map_err(|()| "failed to set HTTP path".to_string())?;

    if let Some(bytes) = body_bytes {
        let outgoing_body = request
            .body()
            .map_err(|()| "failed to acquire outgoing body".to_string())?;
        {
            let stream = outgoing_body
                .write()
                .map_err(|()| "failed to open outgoing body stream".to_string())?;
            stream
                .blocking_write_and_flush(&bytes)
                .map_err(|e| format!("failed to write request body: {e:?}"))?;
        }
        OutgoingBody::finish(outgoing_body, None)
            .map_err(|e| format!("failed to finish request body: {e:?}"))?;
    }

    let options = RequestOptions::new();
    let _ = options.set_connect_timeout(Some(2_000_000_000));
    let _ = options.set_first_byte_timeout(Some(5_000_000_000));
    let _ = options.set_between_bytes_timeout(Some(5_000_000_000));

    let future_resp = outgoing_handler::handle(request, Some(options))
        .map_err(|e| format!("wasi:http request failed: {e:?}"))?;

    let pollable = future_resp.subscribe();
    pollable.block();

    let incoming_resp = future_resp
        .get()
        .ok_or_else(|| "HTTP response future not ready after poll".to_string())?
        .map_err(|()| "HTTP response already consumed".to_string())?
        .map_err(|e| format!("HTTP transport error: {e:?}"))?;

    let status = incoming_resp.status();
    let incoming_body = incoming_resp
        .consume()
        .map_err(|()| "failed to consume HTTP response body".to_string())?;
    let stream = incoming_body
        .stream()
        .map_err(|()| "failed to open HTTP response stream".to_string())?;

    let mut out = Vec::new();
    loop {
        match stream.blocking_read(4096) {
            Ok(chunk) => {
                if chunk.is_empty() {
                    break;
                }
                let remaining = MAX_RESPONSE_BYTES.saturating_sub(out.len());
                if remaining == 0 {
                    break;
                }
                let take = chunk.len().min(remaining);
                out.extend_from_slice(&chunk[..take]);
            }
            Err(StreamError::Closed) => break,
            Err(StreamError::LastOperationFailed(err)) => {
                return Err(format!("HTTP body read error: {}", err.to_debug_string()));
            }
        }
    }

    Ok((status, String::from_utf8_lossy(&out).into_owned()))
}

export!(VoicePlugin);
