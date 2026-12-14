//! Unified single-service supervisor (`marcus.service` -> `marcus supervise`).
//!
//! Launches and supervises the entire Marcus stack in one systemd user unit:
//! - `zeroclaw` (ZeroClaw gateway + Discord + main agent)
//! - `zeroclaw-speech` (Silero VAD + Parakeet STT + Qwen3-TTS)
//! - `marcus daemon` (live calls, LLM shim, workers, viewer, IPC)
//! - `marcus sip` (native SIP inbound controller + PipeWire bridge)
//! - `marcus-vision` (local Qwen3-VL-8B-Instruct via `llama-server` Vulkan on `127.0.0.1:8085`)
//! - `optimus-avatar` (3D Marcus wallpaper & click-through overlay HUD)

use anyhow::Result;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;
use tokio::sync::watch;
use tracing::{info, warn};

struct ChildSpec {
    name: &'static str,
    bin: PathBuf,
    args: Vec<String>,
    envs: Vec<(String, String)>,
    start_delay_ms: u64,
}

fn home_dir() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from("/home/sneakypeanut"))
}

fn build_stack_specs() -> Vec<ChildSpec> {
    let home = home_dir();
    let local_bin = home.join(".local/bin");
    let local_lib = home.join(".local/lib");
    let local_share = home.join(".local/share");

    let mut specs = vec![
        ChildSpec {
            name: "zeroclaw",
            bin: home.join(".cargo/bin/zeroclaw"),
            args: vec!["daemon".into()],
            envs: vec![("HOME".into(), home.display().to_string())],
            start_delay_ms: 0,
        },
        ChildSpec {
            name: "zeroclaw-speech",
            bin: local_bin.join("zeroclaw-speech"),
            args: vec![],
            envs: vec![
                ("RUST_LOG".into(), "marcus=info".into()),
                (
                    "LD_LIBRARY_PATH".into(),
                    format!("{}:/opt/cuda/lib64", local_lib.join("zeroclaw-speech").display()),
                ),
            ],
            start_delay_ms: 0,
        },
        ChildSpec {
            name: "marcus-daemon",
            bin: local_bin.join("marcus"),
            args: vec!["daemon".into()],
            envs: vec![("RUST_LOG".into(), "marcus=info".into())],
            start_delay_ms: 800,
        },
        ChildSpec {
            name: "marcus-sip",
            bin: local_bin.join("marcus"),
            args: vec!["sip".into()],
            envs: vec![("RUST_LOG".into(), "marcus=info".into())],
            start_delay_ms: 1200,
        },
        ChildSpec {
            name: "marcus-vision",
            bin: local_lib.join("llama-cpp/llama-server"),
            args: vec![
                "--model".into(),
                local_share
                    .join("marcus-vision/models/Qwen3VL-8B-Instruct-Q4_K_M.gguf")
                    .display()
                    .to_string(),
                "--mmproj".into(),
                local_share
                    .join("marcus-vision/models/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf")
                    .display()
                    .to_string(),
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                "8085".into(),
                "--ctx-size".into(),
                "6144".into(),
                "--image-min-tokens".into(),
                "1024".into(),
                "--image-max-tokens".into(),
                "2560".into(),
                "--n-gpu-layers".into(),
                "99".into(),
                "--parallel".into(),
                "1".into(),
                "--no-webui".into(),
            ],
            envs: vec![(
                "LD_LIBRARY_PATH".into(),
                local_lib.join("llama-cpp").display().to_string(),
            )],
            start_delay_ms: 400,
        },
    ];

    if desktop_env().iter().any(|(k, _)| k == "WAYLAND_DISPLAY") {
        specs.push(ChildSpec {
            name: "marcus-avatar",
            bin: local_bin.join("optimus-avatar"),
            args: vec![],
            envs: vec![],
            start_delay_ms: 1000,
        });
    }

    specs
}

/// Desktop session variables, taken from the environment or, when the service
/// started before Hyprland exported them, found in `$XDG_RUNTIME_DIR`.
fn desktop_env() -> Vec<(String, String)> {
    let mut vars = Vec::new();
    let runtime = std::env::var("XDG_RUNTIME_DIR").ok().or_else(|| {
        let uid = std::fs::read_to_string("/proc/self/loginuid").ok()?;
        Some(format!("/run/user/{}", uid.trim()))
    });
    let Some(runtime) = runtime else {
        return vars;
    };
    let runtime_dir = PathBuf::from(&runtime);
    vars.push(("XDG_RUNTIME_DIR".to_string(), runtime.clone()));

    let wayland = std::env::var("WAYLAND_DISPLAY").ok().or_else(|| {
        let mut sockets: Vec<String> = std::fs::read_dir(&runtime_dir)
            .ok()?
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|n| n.starts_with("wayland-") && !n.ends_with(".lock"))
            .collect();
        sockets.sort();
        sockets.into_iter().next()
    });
    if let Some(wayland) = wayland {
        vars.push(("WAYLAND_DISPLAY".to_string(), wayland));
    }

    let hyprland = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").ok().or_else(|| {
        std::fs::read_dir(runtime_dir.join("hypr"))
            .ok()?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().join(".socket.sock").exists())
            .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
            .and_then(|e| e.file_name().into_string().ok())
    });
    if let Some(hyprland) = hyprland {
        vars.push(("HYPRLAND_INSTANCE_SIGNATURE".to_string(), hyprland));
    }

    let dbus = std::env::var("DBUS_SESSION_BUS_ADDRESS").ok().or_else(|| {
        let bus = runtime_dir.join("bus");
        bus.exists().then(|| format!("unix:path={}", bus.display()))
    });
    if let Some(dbus) = dbus {
        vars.push(("DBUS_SESSION_BUS_ADDRESS".to_string(), dbus));
    }
    vars
}

pub async fn run_supervisor() -> Result<()> {
    let specs = build_stack_specs();
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut handles = Vec::new();

    info!("starting unified Marcus stack supervisor");
    for spec in specs {
        if !spec.bin.exists() {
            warn!(
                service = spec.name,
                bin = %spec.bin.display(),
                "binary missing; skipping service"
            );
            continue;
        }
        let rx = stop_rx.clone();
        handles.push(tokio::spawn(supervise_child(spec, rx)));
    }

    wait_for_shutdown().await;
    info!("shutdown signal received; stopping all Marcus services");
    let _ = stop_tx.send(true);

    for h in handles {
        let _ = h.await;
    }
    Ok(())
}

async fn supervise_child(spec: ChildSpec, mut stop: watch::Receiver<bool>) {
    if spec.start_delay_ms > 0 {
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(spec.start_delay_ms)) => {}
            _ = stop.changed() => return,
        }
    }

    while !*stop.borrow() {
        info!(service = spec.name, bin = %spec.bin.display(), "starting managed service");
        let mut cmd = Command::new(&spec.bin);
        cmd.args(&spec.args)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        // Read per spawn: Hyprland gets a new signature on every login, and the
        // agent's shell tools need these to reach the desktop.
        for (k, v) in desktop_env() {
            cmd.env(k, v);
        }
        for (k, v) in &spec.envs {
            cmd.env(k, v);
        }

        match cmd.spawn() {
            Ok(mut child) => {
                tokio::select! {
                    status = child.wait() => {
                        match status {
                            Ok(s) => warn!(service = spec.name, %s, "managed service exited; restarting in 2s"),
                            Err(e) => warn!(service = spec.name, error = %e, "managed service wait error; restarting in 2s"),
                        }
                    }
                    _ = stop.changed() => {
                        let _ = child.start_kill();
                        let _ = tokio::time::timeout(Duration::from_secs(3), child.wait()).await;
                        return;
                    }
                }
            }
            Err(err) => {
                warn!(service = spec.name, error = %err, "failed to spawn managed service; retrying in 3s");
            }
        }

        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(2)) => {}
            _ = stop.changed() => return,
        }
    }
}

async fn wait_for_shutdown() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        let mut sigint = signal(SignalKind::interrupt()).ok();
        tokio::select! {
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
            _ = async {
                if let Some(ref mut s) = sigint {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
