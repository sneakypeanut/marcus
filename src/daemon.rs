use crate::a2ui::A2uiApprovalBroker;
use crate::call::DesktopCallController;
use crate::config::Config;
use crate::gateway::GatewayClient;
use crate::protocol::{CallSource, CallState, DaemonEvent, IpcCommand, IpcResponse, TranscriptRole};
use crate::shim;
use crate::state::SharedState;
use crate::viewer;
use crate::workers::WorkerPool;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, UnixListener, UnixStream};
use tokio::sync::mpsc;
use tracing::{error, info, warn};

#[derive(Clone)]
struct DaemonContext {
    cfg: Config,
    state: SharedState,
    workers: WorkerPool,
    call: Arc<DesktopCallController>,
    approvals: A2uiApprovalBroker,
}

pub async fn run_daemon(cfg: Config) -> Result<()> {
    let token = cfg.read_gateway_token().unwrap_or_else(|err| {
        warn!("starting daemon without gateway token ({err:#})");
        String::new()
    });

    let state = SharedState::new(
        cfg.gateway.voice_session_id.clone(),
        cfg.transcript_path(),
    );
    let gateway = GatewayClient::new(cfg.gateway.ws_url.clone(), token);
    let workers = WorkerPool::new(cfg.clone(), state.clone(), gateway.clone());
    let call = Arc::new(DesktopCallController::new(cfg.clone(), state.clone()));
    let approvals = A2uiApprovalBroker::default();

    let ctx = DaemonContext {
        cfg: cfg.clone(),
        state: state.clone(),
        workers: workers.clone(),
        call: call.clone(),
        approvals: approvals.clone(),
    };

    // Proactive spoken updates when background workers complete during an active live call.
    let mut events_rx = state.subscribe();
    let proactive_call = call.clone();
    tokio::spawn(async move {
        loop {
            match events_rx.recv().await {
                Ok(DaemonEvent::ProactiveAnnouncement { task_id, text }) => {
                    let call_ref = proactive_call.clone();
                    tokio::spawn(async move {
                        if let Err(err) = call_ref.speak_proactive(&text).await {
                            tracing::debug!(
                                task_id = %task_id,
                                "skipped proactive spoken update: {err:#}"
                            );
                        }
                    });
                }
                Ok(_) => {}
                Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                    warn!("proactive announcement listener lagged by {n} events");
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    // Viewer + wake-word -> daemon command channel
    let (viewer_cmd_tx, mut viewer_cmd_rx) = mpsc::channel::<IpcCommand>(64);
    let wake_cmd_tx = viewer_cmd_tx.clone();
    let wake_cfg = cfg.clone();
    let wake_state = state.clone();
    tokio::spawn(async move {
        crate::wake::run_wake_listener(wake_cfg, wake_state, wake_cmd_tx).await;
    });

    let viewer_ctx = ctx.clone();
    tokio::spawn(async move {
        while let Some(cmd) = viewer_cmd_rx.recv().await {
            let resp = handle_command(&viewer_ctx, cmd).await;
            if !resp.ok {
                warn!("viewer command failed: {}", resp.message);
            }
        }
    });

    // Bind shim (:9119)
    let shim_router = shim::router_with_commands(
        cfg.clone(),
        state.clone(),
        gateway,
        workers.clone(),
        Some(viewer_cmd_tx.clone()),
        approvals,
    );
    let shim_listener = TcpListener::bind(&cfg.shim.bind)
        .await
        .with_context(|| format!("failed to bind shim on {}", cfg.shim.bind))?;
    info!("LLM shim listening on http://{}", cfg.shim.bind);

    // Bind viewer (:9120)
    let viewer_router = viewer::router_with_workers(state.clone(), viewer_cmd_tx, Some(workers));
    let viewer_listener = TcpListener::bind(&cfg.viewer.bind)
        .await
        .with_context(|| format!("failed to bind viewer on {}", cfg.viewer.bind))?;
    info!("Live viewer listening on http://{}", cfg.viewer.bind);

    // Bind Unix IPC socket
    let sock_path = cfg.socket_path();
    let ipc_listener = bind_ipc_socket(&sock_path)?;
    info!("IPC socket listening on {}", sock_path.display());

    let ipc_ctx = ctx.clone();
    let ipc_task = tokio::spawn(async move {
        serve_ipc(ipc_listener, ipc_ctx).await;
    });

    let shim_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(shim_listener, shim_router).await {
            error!("shim server exited: {err:#}");
        }
    });

    let viewer_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(viewer_listener, viewer_router).await {
            error!("viewer server exited: {err:#}");
        }
    });

    tokio::signal::ctrl_c()
        .await
        .context("failed to listen for ctrl-c")?;
    info!("shutting down marcus daemon");

    let _ = call.stop().await;
    ipc_task.abort();
    shim_task.abort();
    viewer_task.abort();
    let _ = std::fs::remove_file(&sock_path);
    Ok(())
}

fn bind_ipc_socket(path: &Path) -> Result<UnixListener> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create socket dir {}", parent.display()))?;
    }
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    UnixListener::bind(path)
        .with_context(|| format!("failed to bind Unix socket {}", path.display()))
}

async fn serve_ipc(listener: UnixListener, ctx: DaemonContext) {
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                let ctx = ctx.clone();
                tokio::spawn(async move {
                    if let Err(err) = handle_ipc_client(stream, &ctx).await {
                        warn!("IPC client error: {err:#}");
                    }
                });
            }
            Err(err) => {
                error!("IPC accept error: {err:#}");
                break;
            }
        }
    }
}

async fn handle_ipc_client(stream: UnixStream, ctx: &DaemonContext) -> Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut line = String::new();
    let n = reader.read_line(&mut line).await?;
    if n == 0 {
        return Ok(());
    }

    let resp = match serde_json::from_str::<IpcCommand>(line.trim()) {
        Ok(cmd) => handle_command(ctx, cmd).await,
        Err(err) => IpcResponse {
            ok: false,
            message: format!("invalid IPC command JSON: {err}"),
            snapshot: None,
        },
    };

    let mut out = serde_json::to_string(&resp)?;
    out.push('\n');
    write_half.write_all(out.as_bytes()).await?;
    write_half.shutdown().await?;
    Ok(())
}

async fn handle_command(ctx: &DaemonContext, cmd: IpcCommand) -> IpcResponse {
    match cmd {
        IpcCommand::Status => IpcResponse {
            ok: true,
            message: "ok".to_string(),
            snapshot: Some(ctx.state.snapshot()),
        },
        IpcCommand::CallStart => match ctx.call.start().await {
            Ok(()) => {
                maybe_open_viewer(&ctx.cfg);
                IpcResponse {
                    ok: true,
                    message: "desktop call started".to_string(),
                    snapshot: Some(ctx.state.snapshot()),
                }
            }
            Err(err) => IpcResponse {
                ok: false,
                message: format!("{err:#}"),
                snapshot: Some(ctx.state.snapshot()),
            },
        },
        IpcCommand::CallStop => {
            crate::sip::request_sip_hangup();
            match ctx.call.stop().await {
                Ok(()) => IpcResponse {
                    ok: true,
                    message: "call stopped".to_string(),
                    snapshot: Some(ctx.state.snapshot()),
                },
                Err(err) => IpcResponse {
                    ok: false,
                    message: format!("{err:#}"),
                    snapshot: Some(ctx.state.snapshot()),
                },
            }
        }
        IpcCommand::CallToggle => {
            let was_live = matches!(
                ctx.state.snapshot().call_state,
                CallState::Connecting | CallState::Live | CallState::Muted
            );
            match ctx.call.toggle().await {
                Ok(()) => {
                    if !was_live {
                        maybe_open_viewer(&ctx.cfg);
                    }
                    IpcResponse {
                        ok: true,
                        message: if was_live {
                            "desktop call stopped".to_string()
                        } else {
                            "desktop call started".to_string()
                        },
                        snapshot: Some(ctx.state.snapshot()),
                    }
                }
                Err(err) => IpcResponse {
                    ok: false,
                    message: format!("{err:#}"),
                    snapshot: Some(ctx.state.snapshot()),
                },
            }
        }
        IpcCommand::CallMuteToggle => match ctx.call.toggle_mute().await {
            Ok(muted) => IpcResponse {
                ok: true,
                message: if muted { "muted" } else { "unmuted" }.to_string(),
                snapshot: Some(ctx.state.snapshot()),
            },
            Err(err) => IpcResponse {
                ok: false,
                message: format!("{err:#}"),
                snapshot: Some(ctx.state.snapshot()),
            },
        },
        IpcCommand::HandoffToPhone => {
            let was_desktop_live = matches!(
                ctx.state.snapshot().call_state,
                CallState::Live | CallState::Connecting | CallState::Muted
            );
            ctx.state.append_transcript(
                CallSource::Desktop,
                TranscriptRole::System,
                if was_desktop_live {
                    "Warm-transferring live session to iPhone (desktop stays live until you answer)..."
                        .to_string()
                } else {
                    "Dialing iPhone via SIP...".to_string()
                },
                None,
            );
            let (answer_tx, answer_rx) = tokio::sync::oneshot::channel();
            let (disconnect_tx, disconnect_rx) = tokio::sync::oneshot::channel();
            match crate::sip::spawn_outbound_call(ctx.cfg.clone(), answer_tx, disconnect_tx) {
                Ok(()) => {
                    let call_ref = ctx.call.clone();
                    let state_ref = ctx.state.clone();
                    tokio::spawn(async move {
                        let answered = match tokio::time::timeout(
                            std::time::Duration::from_secs(50),
                            answer_rx,
                        )
                        .await
                        {
                            Ok(Ok(true)) => true,
                            _ => false,
                        };

                        if answered {
                            if was_desktop_live {
                                // iPhone answered — drop desktop leg cleanly so there is zero echo.
                                let _ = call_ref.stop().await;
                            }
                            state_ref.append_transcript(
                                CallSource::Phone,
                                TranscriptRole::System,
                                "iPhone answered — switched audio to phone.".to_string(),
                                None,
                            );

                            // Wait for the phone call to end; if it transferred from desktop,
                            // automatically resume the desktop leg so hangup doesn't kill the session.
                            let _ = disconnect_rx.await;
                            state_ref.append_transcript(
                                CallSource::Phone,
                                TranscriptRole::System,
                                "Phone call ended.".to_string(),
                                None,
                            );
                            if was_desktop_live {
                                tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                                if let Err(err) = call_ref.start().await {
                                    warn!(error = %err, "failed to auto-resume desktop call after phone hangup");
                                } else {
                                    let _ = call_ref
                                        .speak_proactive(
                                            "Phone call ended — you're back on desktop.",
                                        )
                                        .await;
                                }
                            }
                        } else if was_desktop_live {
                            // No answer — keep desktop call live and ask if they want another ring!
                            let _ = call_ref
                                .speak_proactive(
                                    "Looks like you didn't pick up — want me to ring your iPhone again?",
                                )
                                .await;
                        }
                    });
                    IpcResponse {
                        ok: true,
                        message: "ringing iPhone natively via Rust SIP (desktop stays live until answered)".to_string(),
                        snapshot: Some(ctx.state.snapshot()),
                    }
                }
                Err(err) => IpcResponse {
                    ok: false,
                    message: format!("failed to dial outbound SIP call: {err:#}"),
                    snapshot: Some(ctx.state.snapshot()),
                },
            }
        }
        IpcCommand::DispatchTask { prompt } => {
            let task = ctx.workers.dispatch(prompt);
            IpcResponse {
                ok: true,
                message: format!("dispatched task {}", task.id),
                snapshot: Some(ctx.state.snapshot()),
            }
        }
        IpcCommand::DelegateCode { prompt, cwd } => {
            let task_id = format!("code-{}", &uuid::Uuid::new_v4().to_string()[..8]);
            match crate::coder::spawn_coding_window(&ctx.cfg, &task_id, &prompt, cwd.as_deref()) {
                Ok(available) => {
                    let now = chrono::Utc::now();
                    let primary = available.first().cloned().unwrap_or_default();
                    let chain = available.join(" → ");
                    ctx.state.upsert_task(crate::protocol::BackgroundTask {
                        id: task_id.clone(),
                        session_id: task_id.clone(),
                        prompt: prompt.clone(),
                        status: crate::protocol::TaskStatus::Running,
                        created_at: now,
                        updated_at: now,
                        tool_events: vec![format!("opened terminal ({chain})")],
                        summary: Some(format!("Delegated to {primary} in a new terminal window")),
                        output: String::new(),
                        error: None,
                    });
                    ctx.state.append_transcript(
                        CallSource::Desktop,
                        TranscriptRole::Tool,
                        format!("coding-agent ({chain}): {prompt}"),
                        Some(task_id.clone()),
                    );
                    IpcResponse {
                        ok: true,
                        message: format!(
                            "opened terminal window for {primary} (fallback chain: {chain}, task {task_id})"
                        ),
                        snapshot: Some(ctx.state.snapshot()),
                    }
                }
                Err(err) => IpcResponse {
                    ok: false,
                    message: format!("{err:#}"),
                    snapshot: Some(ctx.state.snapshot()),
                },
            }
        }
        IpcCommand::AvatarMode { mode } => match crate::avatar_telemetry::send_display_mode(&mode) {
            Ok(next) => IpcResponse {
                ok: true,
                message: format!("avatar mode is {next}"),
                snapshot: Some(ctx.state.snapshot()),
            },
            Err(err) => IpcResponse {
                ok: false,
                message: format!("{err:#}"),
                snapshot: Some(ctx.state.snapshot()),
            },
        },
        IpcCommand::LaunchApp { command } => {
            match crate::coder::hyprctl_launch_app(&command) {
                Ok(()) => IpcResponse {
                    ok: true,
                    message: format!("launched '{command}' via Hyprland"),
                    snapshot: Some(ctx.state.snapshot()),
                },
                Err(err) => IpcResponse {
                    ok: false,
                    message: format!("{err:#}"),
                    snapshot: Some(ctx.state.snapshot()),
                },
            }
        }
        IpcCommand::A2uiAction(payload) => {
            if ctx.approvals.resolve_action(&ctx.state, &payload) {
                return IpcResponse {
                    ok: true,
                    message: format!("resolved approval {}", payload.surface_id),
                    snapshot: Some(ctx.state.snapshot()),
                };
            }
            if payload.action_name.eq_ignore_ascii_case("dismiss")
                || payload.action_name.eq_ignore_ascii_case("close")
            {
                ctx.state.delete_a2ui_surface(&payload.surface_id);
                return IpcResponse {
                    ok: true,
                    message: format!("dismissed A2UI surface {}", payload.surface_id),
                    snapshot: Some(ctx.state.snapshot()),
                };
            }
            let summary = format!(
                "[A2UI action '{}' on surface '{}'] {}",
                payload.action_name, payload.surface_id, payload.context
            );
            ctx.state.append_transcript(
                CallSource::Desktop,
                TranscriptRole::User,
                summary.clone(),
                None,
            );
            ctx.state.delete_a2ui_surface(&payload.surface_id);
            ctx.workers.dispatch(summary);
            IpcResponse {
                ok: true,
                message: format!("handled A2UI action {}", payload.action_name),
                snapshot: Some(ctx.state.snapshot()),
            }
        }
        IpcCommand::SteerTask { id, prompt } => {
            let ok = ctx.workers.steer(&id, &prompt);
            IpcResponse {
                ok,
                message: if ok {
                    format!("sent new instructions to task {id}")
                } else {
                    format!("task {id} is not running; dispatch a new task instead")
                },
                snapshot: Some(ctx.state.snapshot()),
            }
        }
        IpcCommand::CancelTask { id } => {
            if id.eq_ignore_ascii_case("all") || id == "*" {
                let count = ctx.workers.cancel_all();
                IpcResponse {
                    ok: count > 0,
                    message: if count > 0 {
                        format!("cancelled {count} active task(s)")
                    } else {
                        "no active tasks to cancel".to_string()
                    },
                    snapshot: Some(ctx.state.snapshot()),
                }
            } else {
                let ok = ctx.workers.cancel(&id);
                IpcResponse {
                    ok,
                    message: if ok {
                        format!("cancelled task {id}")
                    } else {
                        format!("task {id} not running")
                    },
                    snapshot: Some(ctx.state.snapshot()),
                }
            }
        }
        IpcCommand::ResetSession => {
            let new_id = ctx.state.reset_session(&ctx.cfg.gateway.voice_session_id);
            IpcResponse {
                ok: true,
                message: format!("session reset to {new_id}"),
                snapshot: Some(ctx.state.snapshot()),
            }
        }
        IpcCommand::CancelSpeech => {
            ctx.call.cancel_speech().await;
            IpcResponse {
                ok: true,
                message: "speech cancelled".to_string(),
                snapshot: Some(ctx.state.snapshot()),
            }
        }
    }
}

fn maybe_open_viewer(cfg: &Config) {
    if !cfg.viewer.open_on_call {
        return;
    }
    let url = format!("http://{}/", cfg.viewer.bind);
    // Non-blocking best-effort launch; ignore if headless or no browser.
    let _ = std::process::Command::new("xdg-open")
        .arg(&url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

pub async fn send_ipc(cfg: &Config, cmd: IpcCommand) -> Result<IpcResponse> {
    let sock = cfg.socket_path();
    let mut stream = UnixStream::connect(&sock)
        .await
        .with_context(|| format!("failed to connect to daemon socket {}", sock.display()))?;
    let mut payload = serde_json::to_string(&cmd)?;
    payload.push('\n');
    stream.write_all(payload.as_bytes()).await?;
    stream.shutdown().await?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).await?;
    let resp: IpcResponse = serde_json::from_str(line.trim())
        .with_context(|| format!("invalid daemon response: {line:?}"))?;
    Ok(resp)
}

pub async fn send_ipc_and_print(cfg: &Config, cmd: IpcCommand) -> Result<()> {
    let resp = send_ipc(cfg, cmd).await?;
    println!("{}", serde_json::to_string_pretty(&resp)?);
    if !resp.ok {
        anyhow::bail!("{}", resp.message);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[tokio::test]
    async fn ipc_status_and_reset_session_round_trip() {
        let dir = tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.ipc.socket_path = dir.path().join("voice.sock").to_string_lossy().to_string();
        cfg.viewer.transcript_path = dir.path().join("t.md").to_string_lossy().to_string();
        cfg.viewer.open_on_call = false;

        let state = SharedState::new(
            cfg.gateway.voice_session_id.clone(),
            cfg.transcript_path(),
        );
        let gateway = GatewayClient::new(cfg.gateway.ws_url.clone(), "tok");
        let workers = WorkerPool::new(cfg.clone(), state.clone(), gateway);
        let call = Arc::new(DesktopCallController::new(cfg.clone(), state.clone()));

        let listener = bind_ipc_socket(&cfg.socket_path()).unwrap();
        let ctx = DaemonContext {
            cfg: cfg.clone(),
            state,
            workers,
            call,
            approvals: A2uiApprovalBroker::default(),
        };
        let server = tokio::spawn(async move { serve_ipc(listener, ctx).await });

        let status = send_ipc(&cfg, IpcCommand::Status).await.unwrap();
        assert!(status.ok);
        let initial_session = status.snapshot.unwrap().voice_session_id;
        assert_eq!(initial_session, "voice-live");

        let reset = send_ipc(&cfg, IpcCommand::ResetSession).await.unwrap();
        assert!(reset.ok);
        let next_session = reset.snapshot.unwrap().voice_session_id;
        assert_ne!(next_session, initial_session);
        assert!(next_session.starts_with("voice-live-"));

        server.abort();
    }
}
