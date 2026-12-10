use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use marcus::config::Config;
use marcus::daemon;
use marcus::protocol::IpcCommand;

#[derive(Parser)]
#[command(
    name = "marcus",
    version,
    about = "Marcus: local Rust voice, vision, SIP phone, and ZeroClaw assistant"
)]
struct Cli {
    /// Path to config.toml (defaults to ~/.config/zeroclaw-voice/config.toml)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Capture the focused Hyprland window (or --full / --monitor) and query local Marcus Vision
    SeeScreen {
        #[arg(long)]
        full: bool,
        #[arg(long)]
        monitor: Option<String>,
        question: Vec<String>,
    },
    /// Capture a webcam frame and query local Marcus Vision
    SeeCam {
        question: Vec<String>,
    },
    /// Run the unified single-service Marcus stack supervisor (ZeroClaw, speech, voice, SIP, vision, avatar)
    Supervise,
    /// Run the unified voice daemon (LLM shim, worker pool, desktop call controller, live viewer, IPC)
    Daemon,
    /// Run the native Rust SIP inbound controller and PipeWire realtime audio bridge (replaces inbound.py + bridge.py)
    Sip,
    /// Control a live desktop call
    Call {
        #[command(subcommand)]
        action: CallAction,
    },
    /// Show daemon status as JSON
    Status,
    /// Reset the persistent voice conversation session
    Reset,
    /// Cancel any active TTS playback
    CancelSpeech,
    /// Dispatch a background agent task directly from CLI
    Dispatch {
        prompt: String,
    },
    /// Delegate a coding/fix/bug-report task to your priority coding agent in a visible terminal window
    Code {
        prompt: String,
        /// Optional working directory for the coding agent
        #[arg(long)]
        cwd: Option<String>,
    },
    /// Internal runner executed inside the spawned coding agent terminal window
    #[command(hide = true)]
    CodeRunner {
        #[arg(long)]
        task_id: String,
        #[arg(long)]
        prompt_file: PathBuf,
        #[arg(long)]
        cwd: PathBuf,
    },
    /// Launch a desktop GUI app detached via Hyprland so it stays open
    Launch {
        command: String,
    },
    /// Send an A2UI surface button/form action back to the daemon
    A2uiAction {
        surface_id: String,
        action_name: String,
        #[arg(long, default_value = "{}")]
        context: String,
    },
    /// Cancel a running background agent task by ID
    CancelTask {
        id: String,
    },
    /// Enroll your voiceprint so live calls only listen to your voice
    Enroll {
        /// Number of voice clips to record
        #[arg(long, default_value_t = 3)]
        clips: usize,
        /// Duration of each clip in seconds
        #[arg(long, default_value_t = 5)]
        seconds: u64,
    },
    /// Enroll a custom pure-Rust wake word (e.g. "hey marcus")
    WakeEnroll {
        /// Custom wake phrase name
        #[arg(long, default_value = "hey marcus")]
        phrase: String,
        /// Number of voice samples to record
        #[arg(long, default_value_t = 4)]
        clips: usize,
        /// Duration of each sample in seconds
        #[arg(long, default_value_t = 2)]
        seconds: u64,
    },
    /// Control the 3D Marcus avatar (background vs floating, move, or point on screen)
    Avatar {
        #[command(subcommand)]
        action: AvatarAction,
    },
}

#[derive(Subcommand)]
enum AvatarAction {
    /// Get or set display mode (`background`, `floating`, or `toggle`)
    Mode {
        mode: Option<String>,
    },
    /// Move floating Marcus to an anchor (`bottom-left`, `bottom-right`, `top-left`, `top-right`, `center`, `tile`) or coordinates
    Move {
        #[arg(long)]
        anchor: Option<String>,
        #[arg(long)]
        x: Option<f32>,
        #[arg(long)]
        y: Option<f32>,
    },
    /// Point at exact screen coordinates (`0..1` normalized or pixel coordinates) with an optional callout label
    Point {
        #[arg(long)]
        x: f32,
        #[arg(long)]
        y: f32,
        #[arg(long)]
        label: Option<String>,
        #[arg(long, default_value_t = 9)]
        seconds: u64,
    },
    /// Visually locate a UI element on screen with Qwen3-VL and point Marcus at it
    PointAt {
        #[arg(long)]
        label: Option<String>,
        #[arg(long)]
        monitor: Option<String>,
        #[arg(long, default_value_t = 9)]
        seconds: u64,
        #[arg(trailing_var_arg = true, required = true)]
        target: Vec<String>,
    },
    /// Clear any active screen pointer callout
    ClearPoint,
    /// Show, hide, or toggle the floating live caption window (`on`, `off`, or `toggle`)
    Captions {
        mode: Option<String>,
    },
}

#[derive(Subcommand)]
enum CallAction {
    Start,
    Stop,
    Toggle,
    Mute,
    /// Cleanly end desktop call, keep session, and dial your iPhone
    HandoffPhone,
}

#[tokio::main]
async fn main() -> Result<()> {
    // Support busybox-style multicall symlinks (`see-screen`, `see-cam`) -> single native Rust binary.
    let raw_args: Vec<String> = std::env::args().collect();
    if let Some(bin_name) = raw_args
        .first()
        .and_then(|s| std::path::Path::new(s).file_name())
        .and_then(|s| s.to_str())
    {
        if bin_name == "see-screen" {
            let (full, monitor, q) = marcus::vision::parse_see_screen_args(&raw_args[1..]);
            let out = marcus::vision::see_screen(full, monitor.as_deref(), &q).await?;
            println!("{out}");
            return Ok(());
        }
        if bin_name == "see-cam" {
            let q = raw_args[1..].join(" ");
            let out = marcus::vision::see_cam(&q).await?;
            println!("{out}");
            return Ok(());
        }
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "marcus=info".into()),
        )
        .init();

    let cli = Cli::parse();
    let cfg = Config::load(cli.config.as_deref())?;

    match cli.command {
        Commands::SeeScreen {
            full,
            monitor,
            question,
        } => {
            let out =
                marcus::vision::see_screen(full, monitor.as_deref(), &question.join(" "))
                    .await?;
            println!("{out}");
            Ok(())
        }
        Commands::SeeCam { question } => {
            let out = marcus::vision::see_cam(&question.join(" ")).await?;
            println!("{out}");
            Ok(())
        }
        Commands::Supervise => marcus::supervisor::run_supervisor().await,
        Commands::Daemon => daemon::run_daemon(cfg).await,
        Commands::Sip => marcus::sip::run_sip(cfg).await,
        Commands::Status => daemon::send_ipc_and_print(&cfg, IpcCommand::Status).await,
        Commands::Reset => daemon::send_ipc_and_print(&cfg, IpcCommand::ResetSession).await,
        Commands::CancelSpeech => daemon::send_ipc_and_print(&cfg, IpcCommand::CancelSpeech).await,
        Commands::Dispatch { prompt } => {
            daemon::send_ipc_and_print(&cfg, IpcCommand::DispatchTask { prompt }).await
        }
        Commands::Code { prompt, cwd } => {
            daemon::send_ipc_and_print(&cfg, IpcCommand::DelegateCode { prompt, cwd }).await
        }
        Commands::Launch { command } => {
            daemon::send_ipc_and_print(&cfg, IpcCommand::LaunchApp { command }).await
        }
        Commands::A2uiAction {
            surface_id,
            action_name,
            context,
        } => {
            let ctx_val = serde_json::from_str(&context).unwrap_or(serde_json::json!({}));
            daemon::send_ipc_and_print(
                &cfg,
                IpcCommand::A2uiAction(marcus::protocol::A2uiActionPayload {
                    surface_id,
                    action_name,
                    context: ctx_val,
                }),
            )
            .await
        }
        Commands::CodeRunner {
            task_id,
            prompt_file,
            cwd,
        } => marcus::coder::run_code_runner(&cfg, &task_id, &prompt_file, &cwd),
        Commands::CancelTask { id } => {
            daemon::send_ipc_and_print(&cfg, IpcCommand::CancelTask { id }).await
        }
        Commands::Enroll { clips, seconds } => {
            marcus::speaker::enroll_interactive(&cfg, clips, seconds).await
        }
        Commands::WakeEnroll {
            phrase,
            clips,
            seconds,
        } => marcus::wake::enroll_wake_word(&cfg, &phrase, clips, seconds).await,
        Commands::Avatar { action } => match action {
            AvatarAction::Mode { mode } => {
                if let Some(m) = mode {
                    let next = marcus::avatar_telemetry::send_display_mode(&m)?;
                    println!("{next}");
                } else {
                    println!("{}", marcus::avatar_telemetry::current_display_mode());
                }
                Ok(())
            }
            AvatarAction::Move { anchor, x, y } => {
                let eff_anchor = if anchor.is_none() && (x.is_none() || y.is_none()) {
                    Some("bottom-left")
                } else {
                    anchor.as_deref()
                };
                marcus::avatar_telemetry::send_move(eff_anchor, x, y)?;
                println!("ok");
                Ok(())
            }
            AvatarAction::Point {
                x,
                y,
                label,
                seconds,
            } => {
                marcus::avatar_telemetry::send_point(
                    x,
                    y,
                    label.as_deref(),
                    Some(seconds.saturating_mul(1000)),
                )?;
                println!("ok");
                Ok(())
            }
            AvatarAction::PointAt {
                label,
                monitor,
                seconds,
                target,
            } => {
                let query = target.join(" ");
                let (nx, ny, auto_label) =
                    marcus::vision::locate_on_screen(&query, monitor.as_deref()).await?;
                let shown = label.unwrap_or(auto_label);
                marcus::avatar_telemetry::send_point(
                    nx,
                    ny,
                    Some(&shown),
                    Some(seconds.saturating_mul(1000)),
                )?;
                println!(
                    "{}",
                    serde_json::json!({ "ok": true, "x": nx, "y": ny, "label": shown })
                );
                Ok(())
            }
            AvatarAction::ClearPoint => {
                marcus::avatar_telemetry::send_point_clear()?;
                println!("ok");
                Ok(())
            }
            AvatarAction::Captions { mode } => {
                let enabled = if let Some(m) = mode {
                    marcus::avatar_telemetry::send_captions(&m)?
                } else {
                    marcus::avatar_telemetry::current_captions_enabled()
                };
                println!("{}", if enabled { "on" } else { "off" });
                Ok(())
            }
        },
        Commands::Call { action } => {
            let cmd = match action {
                CallAction::Start => IpcCommand::CallStart,
                CallAction::Stop => IpcCommand::CallStop,
                CallAction::Toggle => IpcCommand::CallToggle,
                CallAction::Mute => IpcCommand::CallMuteToggle,
                CallAction::HandoffPhone => IpcCommand::HandoffToPhone,
            };
            daemon::send_ipc_and_print(&cfg, cmd).await
        }
    }
}
