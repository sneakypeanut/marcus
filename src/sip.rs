//! Native Rust SIP inbound line + PipeWire <-> OpenAI-Realtime audio bridge.
//! Replaces `~/.zeroclaw/voice/ensure_audio.sh`, `bridge.py`, and `inbound.py`
//! inside the unified `marcus` binary while keeping `pjsua` and the
//! Qwen speech-to-speech container.

use crate::audio::CallLockGuard;
use crate::config::{Config, expand_path};
use anyhow::{Context, Result, anyhow};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::{SinkExt, StreamExt};
use portable_pty::{CommandBuilder, PtySize, native_pty_system};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command as TokioCommand};
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::Message;
use tracing::{error, info, warn};

/// Run the full SIP stack: ensure virtual PipeWire sinks exist, then run both
/// the persistent realtime audio bridge and the always-on inbound `pjsua`
/// controller concurrently.
pub async fn run_sip(cfg: Config) -> Result<()> {
    ensure_virtual_sinks(&cfg.sip.remote_sink, &cfg.sip.local_sink)?;
    let (stop_tx, stop_rx) = watch::channel(false);

    let bridge_cfg = cfg.clone();
    let bridge_stop = stop_rx.clone();
    let bridge_task = tokio::spawn(async move {
        run_sip_bridge_loop(bridge_cfg, bridge_stop).await;
    });

    let inbound_cfg = cfg.clone();
    let inbound_stop = stop_rx.clone();
    let inbound_task = tokio::task::spawn_blocking(move || {
        run_inbound_loop(inbound_cfg, inbound_stop);
    });

    info!(
        remote_sink = %cfg.sip.remote_sink,
        local_sink = %cfg.sip.local_sink,
        "marcus SIP service started"
    );

    tokio::signal::ctrl_c()
        .await
        .context("failed waiting for ctrl-c")?;
    info!("shutting down marcus SIP service");
    let _ = stop_tx.send(true);
    bridge_task.abort();
    let _ = inbound_task.await;
    Ok(())
}

/// Ensure PipeWire null sinks (`zc_remote`, `zc_local`) exist without changing
/// the user's default hardware devices.
pub fn ensure_virtual_sinks(remote_sink: &str, local_sink: &str) -> Result<()> {
    let existing = pactl_short_sinks().unwrap_or_default();
    for (name, desc) in [(remote_sink, "ZC_Remote"), (local_sink, "ZC_Local")] {
        if !existing.iter().any(|s| s == name) {
            let status = Command::new("pactl")
                .args([
                    "load-module",
                    "module-null-sink",
                    &format!("sink_name={name}"),
                    &format!("sink_properties=device.description={desc}"),
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .with_context(|| format!("failed to load null sink {name}"))?;
            if status.success() {
                info!(sink = %name, "created virtual PipeWire sink");
            }
        }
    }
    Ok(())
}

fn pactl_short_sinks() -> Result<Vec<String>> {
    let out = Command::new("pactl")
        .args(["list", "short", "sinks"])
        .output()
        .context("failed to list PipeWire sinks")?;
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_whitespace().nth(1).map(str::to_owned))
        .collect())
}

fn pactl_quiet(args: &[&str]) {
    let _ = Command::new("pactl")
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

// ── Realtime Audio Bridge (replaces bridge.py) ──────────────────────────

async fn run_sip_bridge_loop(cfg: Config, mut stop: watch::Receiver<bool>) {
    loop {
        if *stop.borrow() {
            break;
        }
        match run_sip_bridge_once(&cfg, stop.clone()).await {
            Ok(()) => break,
            Err(err) => {
                warn!("SIP realtime bridge disconnected ({err:#}); reconnecting in 2s");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(2)) => {}
                    _ = stop.changed() => {
                        if *stop.borrow() {
                            break;
                        }
                    }
                }
            }
        }
    }
}

struct PcmChunk {
    epoch: u64,
    pcm: Vec<u8>,
}

async fn run_sip_bridge_once(cfg: &Config, mut stop: watch::Receiver<bool>) -> Result<()> {
    let (socket, _) = tokio_tungstenite::connect_async(&cfg.realtime.ws_url)
        .await
        .with_context(|| format!("failed connecting SIP bridge to {}", cfg.realtime.ws_url))?;
    info!("SIP realtime bridge connected to {}", cfg.realtime.ws_url);

    let (mut ws_sink, mut ws_stream) = socket.split();
    let remote_monitor = format!("{}.monitor", cfg.sip.remote_sink);
    let local_sink = cfg.sip.local_sink.clone();
    let rate = cfg.realtime.sample_rate;
    let channels = cfg.realtime.channels;

    let mut mic = TokioCommand::new("parec")
        .args([
            "--client-name=zeroclaw-sip-mic",
            &format!("--device={remote_monitor}"),
            "--format=s16le",
            &format!("--rate={rate}"),
            &format!("--channels={channels}"),
            "--latency-msec=20",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .context("failed to spawn SIP parec")?;
    let mut mic_stdout = mic
        .stdout
        .take()
        .ok_or_else(|| anyhow!("SIP parec had no stdout"))?;

    let (audio_tx, audio_rx) = mpsc::unbounded_channel::<PcmChunk>();
    let epoch = Arc::new(AtomicU64::new(0));
    let (flush_tx, flush_rx) = watch::channel(0_u64);
    let (writer_stop_tx, writer_stop_rx) = watch::channel(false);

    let writer_epoch = Arc::clone(&epoch);
    let writer_sink = local_sink.clone();
    let mut writer = tokio::spawn(async move {
        sip_audio_writer(
            audio_rx,
            flush_rx,
            writer_stop_rx,
            writer_epoch,
            writer_sink,
            rate,
            channels,
        )
        .await
    });

    // Scoped watchdog: only re-pins zeroclaw-sip-mic and zeroclaw-sip-call,
    // never touching desktop call streams.
    let wd_monitor = remote_monitor.clone();
    let wd_sink = local_sink.clone();
    let mut wd_stop = stop.clone();
    let wd_task = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(2)) => {
                    let m = wd_monitor.clone();
                    let s = wd_sink.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        repin_app("source-outputs", "move-source-output", "zeroclaw-sip-mic", &m);
                        repin_app("sink-inputs", "move-sink-input", "zeroclaw-sip-call", &s);
                    }).await;
                }
                _ = wd_stop.changed() => break,
            }
        }
    });

    let mut response_active = false;
    let mut mute_until_next = false;
    let mut buf = vec![0_u8; 1024];

    let result: Result<()> = async {
        loop {
            tokio::select! {
                biased;
                _ = stop.changed() => {
                    if *stop.borrow() {
                        break;
                    }
                }
                res = &mut writer => {
                    res.context("SIP audio writer panicked")??;
                    return Err(anyhow!("SIP audio writer stopped unexpectedly"));
                }
                msg = ws_stream.next() => {
                    let Some(msg) = msg else {
                        return Err(anyhow!("realtime WS closed"));
                    };
                    match msg? {
                        Message::Text(text) => {
                            let Ok(ev) = serde_json::from_str::<Value>(text.as_ref()) else {
                                continue;
                            };
                            match ev.get("type").and_then(Value::as_str).unwrap_or("") {
                                "response.created" => {
                                    response_active = true;
                                    mute_until_next = false;
                                }
                                "response.done" | "response.cancelled" => {
                                    response_active = false;
                                }
                                "input_audio_buffer.speech_started" => {
                                    let next = epoch.fetch_add(1, Ordering::SeqCst) + 1;
                                    flush_tx.send_replace(next);
                                    if response_active {
                                        mute_until_next = true;
                                        response_active = false;
                                        let _ = ws_sink
                                            .send(Message::Text(json!({"type": "response.cancel"}).to_string().into()))
                                            .await;
                                    }
                                }
                                "response.output_audio.delta" | "response.audio.delta" => {
                                    if mute_until_next {
                                        continue;
                                    }
                                    if let Some(delta) = ev.get("delta").and_then(Value::as_str)
                                        && let Ok(pcm) = STANDARD.decode(delta)
                                    {
                                        let _ = audio_tx.send(PcmChunk {
                                            epoch: epoch.load(Ordering::SeqCst),
                                            pcm,
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                        Message::Ping(p) => {
                            let _ = ws_sink.send(Message::Pong(p)).await;
                        }
                        Message::Close(_) => return Err(anyhow!("realtime WS closed")),
                        _ => {}
                    }
                }
                n = mic_stdout.read(&mut buf) => {
                    let n = n.context("SIP parec read failed")?;
                    if n == 0 {
                        return Err(anyhow!("SIP parec EOF"));
                    }
                    ws_sink
                        .send(Message::Text(
                            json!({
                                "type": "input_audio_buffer.append",
                                "audio": STANDARD.encode(&buf[..n]),
                            })
                            .to_string()
                            .into(),
                        ))
                        .await
                        .context("SIP WS mic send failed")?;
                }
            }
        }
        Ok(())
    }
    .await;

    let _ = writer_stop_tx.send(true);
    wd_task.abort();
    let _ = mic.kill().await;
    let _ = mic.wait().await;
    if !writer.is_finished() {
        writer.abort();
    }
    let _ = writer.await;
    result
}

async fn sip_audio_writer(
    mut rx: mpsc::UnboundedReceiver<PcmChunk>,
    mut flush: watch::Receiver<u64>,
    mut stop: watch::Receiver<bool>,
    epoch: Arc<AtomicU64>,
    sink: String,
    rate: u32,
    channels: u16,
) -> Result<()> {
    let mut player = spawn_sip_pacat(&sink, rate, channels).await?;
    let mut stdin = player.stdin.take();
    let mut seen_epoch = *flush.borrow();

    loop {
        tokio::select! {
            biased;
            _ = stop.changed() => {
                if *stop.borrow() {
                    break;
                }
            }
            _ = flush.changed() => {
                let next = *flush.borrow_and_update();
                if next != seen_epoch {
                    seen_epoch = next;
                    drop(stdin.take());
                    let _ = player.kill().await;
                    let _ = player.wait().await;
                    player = spawn_sip_pacat(&sink, rate, channels).await?;
                    stdin = player.stdin.take();
                }
            }
            chunk = rx.recv() => {
                let Some(chunk) = chunk else { break };
                if chunk.epoch != epoch.load(Ordering::SeqCst) {
                    continue;
                }
                if let Some(pipe) = stdin.as_mut() {
                    if pipe.write_all(&chunk.pcm).await.is_err() {
                        drop(stdin.take());
                        let _ = player.kill().await;
                        let _ = player.wait().await;
                        player = spawn_sip_pacat(&sink, rate, channels).await?;
                        stdin = player.stdin.take();
                    }
                }
            }
        }
    }

    drop(stdin);
    let _ = player.kill().await;
    let _ = player.wait().await;
    Ok(())
}

async fn spawn_sip_pacat(sink: &str, rate: u32, channels: u16) -> Result<Child> {
    TokioCommand::new("pacat")
        .args([
            "--client-name=zeroclaw-sip-call",
            &format!("--device={sink}"),
            "--format=s16le",
            &format!("--rate={rate}"),
            &format!("--channels={channels}"),
            "--latency-msec=20",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .context("failed to spawn SIP pacat")
}

fn repin_app(kind: &str, cmd: &str, app_name: &str, target: &str) {
    let Ok(out) = Command::new("pactl").args(["list", kind]).output() else {
        return;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let needle = format!("application.name = \"{app_name}\"");
    for block in text.split("\n\n") {
        if !block.contains(&needle) {
            continue;
        }
        if let Some(id) = extract_pactl_id(block) {
            pactl_quiet(&[cmd, &id, target]);
        }
    }
}

fn extract_pactl_id(block: &str) -> Option<String> {
    let idx = block.find('#')?;
    let rest = &block[idx + 1..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() { None } else { Some(digits) }
}

// ── Inbound pjsua Controller (replaces inbound.py) ──────────────────────

pub fn normalize_sip_uri(raw: &str) -> String {
    let u = raw.trim().to_ascii_lowercase();
    let u = u
        .strip_prefix("sips:")
        .or_else(|| u.strip_prefix("sip:"))
        .unwrap_or(&u);
    let u = u.split(';').next().unwrap_or("");
    let Some((user, host_port)) = u.rsplit_once('@') else {
        return String::new();
    };
    let host = host_port.split(':').next().unwrap_or("");
    format!("{user}@{host}")
}

pub fn extract_from_uri(line: &str) -> Option<String> {
    let lower = line.to_ascii_lowercase();
    let pos = lower.find("from:")?;
    let rest = &line[pos + 5..];
    let open = rest.find('<')?;
    let after = &rest[open + 1..];
    let close = after.find('>')?;
    Some(after[..close].to_string())
}

fn load_allowed_caller(cfg: &Config) -> String {
    if !cfg.sip.allowed_caller_uri.trim().is_empty() {
        return normalize_sip_uri(&cfg.sip.allowed_caller_uri);
    }
    let env_path = expand_path(&cfg.sip.env_file);
    let Ok(raw) = std::fs::read_to_string(&env_path) else {
        return String::new();
    };
    for line in raw.lines() {
        if let Some(val) = line.strip_prefix("IPHONE_SIP_URI=") {
            return normalize_sip_uri(val);
        }
    }
    String::new()
}

fn load_outbound_target_uri(cfg: &Config) -> Result<String> {
    let raw = if !cfg.sip.allowed_caller_uri.trim().is_empty() {
        cfg.sip.allowed_caller_uri.trim().to_string()
    } else {
        let env_path = expand_path(&cfg.sip.env_file);
        let text = std::fs::read_to_string(&env_path)
            .with_context(|| format!("failed to read SIP URI from {}", env_path.display()))?;
        text.lines()
            .find_map(|l| l.strip_prefix("IPHONE_SIP_URI=").map(|v| v.trim().to_string()))
            .unwrap_or_default()
    };
    if raw.is_empty() {
        anyhow::bail!("no IPHONE_SIP_URI configured for outbound SIP call");
    }
    if raw.starts_with("sip:") || raw.starts_with("sips:") {
        Ok(raw)
    } else {
        Ok(format!("sip:{raw}"))
    }
}

fn sip_ctl_socket_path() -> std::path::PathBuf {
    std::path::PathBuf::from(
        std::env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| "/tmp".into()),
    )
    .join("zeroclaw-sip-ctl.sock")
}

static OUTBOUND_WRITER: std::sync::OnceLock<
    std::sync::Mutex<Option<Box<dyn Write + Send>>>,
> = std::sync::OnceLock::new();

fn outbound_writer_slot() -> &'static std::sync::Mutex<Option<Box<dyn Write + Send>>> {
    OUTBOUND_WRITER.get_or_init(|| std::sync::Mutex::new(None))
}

/// Send a clean SIP BYE (`ha`) to any active outbound or inbound `pjsua` call.
pub fn request_sip_hangup() {
    // 1. Active outbound call in this daemon process
    if let Ok(mut guard) = outbound_writer_slot().lock() {
        if let Some(ref mut w) = *guard {
            let _ = writeln!(w, "ha");
            let _ = writeln!(w, "q");
            let _ = w.flush();
            info!("sent SIP hangup to active outbound pjsua");
        }
    }
    // 2. Active inbound call in `zeroclaw-sip.service`
    let path = sip_ctl_socket_path();
    if let Ok(sock) = std::os::unix::net::UnixDatagram::unbound() {
        let _ = sock.set_nonblocking(true);
        let _ = sock.send_to(b"hangup", &path);
    }
}

/// Dial an outbound SIP call natively in Rust using `pjsua` over a PTY
/// (replaces `~/.zeroclaw/scripts/voice_call.sh`).
///
/// Sends `true` on `on_answer` the instant `CONFIRMED` is observed, or `false`
/// if the call disconnects/exits before answering. Moves only `pjsua`'s own
/// PipeWire streams to `zc_remote` / `zc_local.monitor` without mutating desktop
/// default audio devices.
pub fn spawn_outbound_call(
    cfg: Config,
    on_answer: tokio::sync::oneshot::Sender<bool>,
    on_disconnect: tokio::sync::oneshot::Sender<()>,
) -> Result<()> {
    ensure_virtual_sinks(&cfg.sip.remote_sink, &cfg.sip.local_sink)?;
    let target_uri = load_outbound_target_uri(&cfg)?;
    let pjsua_dir = expand_path(&cfg.sip.pjsua_dir);
    let pjsua_bin = pjsua_dir.join("pjsua");
    let pjsua_cfg = expand_path(&cfg.sip.outbound_config);
    let greeting = expand_path(&cfg.sip.greeting_wav);
    let lock_path = cfg.call_lock_path();

    std::thread::spawn(move || {
        let mut answer_tx = Some(on_answer);
        let mut disconnect_tx = Some(on_disconnect);
        let pty_system = native_pty_system();
        let Ok(pair) = pty_system.openpty(PtySize {
            rows: 24,
            cols: 120,
            pixel_width: 0,
            pixel_height: 0,
        }) else {
            error!("failed to open PTY for outbound pjsua");
            if let Some(tx) = answer_tx.take() {
                let _ = tx.send(false);
            }
            return;
        };

        let mut cmd = CommandBuilder::new(&pjsua_bin);
        cmd.arg(format!("--config-file={}", pjsua_cfg.display()));
        cmd.arg("--duration=600");
        cmd.arg("--log-level=4");
        cmd.arg(&target_uri);
        cmd.env("LD_LIBRARY_PATH", pjsua_dir.join("lib"));

        let Ok(mut child) = pair.slave.spawn_command(cmd) else {
            error!(bin = %pjsua_bin.display(), "failed to spawn outbound pjsua");
            if let Some(tx) = answer_tx.take() {
                let _ = tx.send(false);
            }
            return;
        };
        drop(pair.slave);

        let Ok(reader) = pair.master.try_clone_reader() else {
            let _ = child.kill();
            if let Some(tx) = answer_tx.take() {
                let _ = tx.send(false);
            }
            return;
        };
        let Ok(writer) = pair.master.take_writer() else {
            let _ = child.kill();
            if let Some(tx) = answer_tx.take() {
                let _ = tx.send(false);
            }
            return;
        };
        if let Ok(mut slot) = outbound_writer_slot().lock() {
            *slot = Some(writer);
        }

        info!(uri = %target_uri, "dialing outbound SIP call via pjsua");
        let mut confirmed = false;
        let mut lock_guard: Option<CallLockGuard> = None;

        for line in BufReader::new(reader).lines().map_while(Result::ok) {
            let clean = line.replace('\r', "");
            if clean.contains("CONFIRMED") && !confirmed {
                confirmed = true;
                info!("outbound SIP call CONFIRMED");
                if let Some(tx) = answer_tx.take() {
                    let _ = tx.send(true);
                }
                std::thread::sleep(Duration::from_millis(450));
                // Acquire call.lock once desktop leg has dropped.
                if let Ok(Some(guard)) = CallLockGuard::try_acquire(&lock_path) {
                    lock_guard = Some(guard);
                }
                move_pjsua_streams_with_retry(&cfg.sip.remote_sink, &cfg.sip.local_sink);
                if greeting.exists() {
                    let _ = Command::new("paplay")
                        .arg(format!("--device={}", cfg.sip.local_sink))
                        .arg(&greeting)
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn();
                }
            }
            if clean.contains("DISCONNECTED") {
                info!("outbound SIP call DISCONNECTED");
                if let Ok(mut slot) = outbound_writer_slot().lock() {
                    if let Some(ref mut w) = *slot {
                        let _ = writeln!(w, "q");
                    }
                }
                break;
            }
        }
        if let Ok(mut slot) = outbound_writer_slot().lock() {
            *slot = None;
        }

        if let Some(tx) = answer_tx.take() {
            let _ = tx.send(false);
        }
        lock_guard.take();
        let _ = child.kill();
        let _ = child.wait();
        if let Some(tx) = disconnect_tx.take() {
            let _ = tx.send(());
        }
    });

    Ok(())
}

#[derive(Debug, Default)]
struct InboundCallState {
    allowed: String,
    last_from: Option<String>,
    pending: bool,
    decision: Option<&'static str>,
    active: bool,
    confirmed: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum InboundAction {
    Allow,
    Reject,
    Activate,
    Disconnect,
}

impl InboundCallState {
    fn new(allowed: String) -> Self {
        Self {
            allowed,
            ..Self::default()
        }
    }

    fn feed_line(&mut self, line: &str) -> Vec<InboundAction> {
        let mut actions = Vec::new();
        let lower = line.to_ascii_lowercase();
        if lower.contains("invite sip:") || lower.contains("invite sips:") {
            self.last_from = None;
            self.pending = true;
            self.decision = None;
            self.confirmed = false;
        }

        if let Some(from) = extract_from_uri(line) {
            self.last_from = Some(from);
        }

        if self.pending
            && self.decision.is_none()
            && let Some(from) = self.last_from.as_deref()
        {
            if !self.allowed.is_empty() && normalize_sip_uri(from) == self.allowed {
                self.decision = Some("allow");
                actions.push(InboundAction::Allow);
                if self.confirmed && !self.active {
                    self.active = true;
                    self.pending = false;
                    actions.push(InboundAction::Activate);
                }
            } else {
                self.pending = false;
                self.decision = Some("reject");
                actions.push(InboundAction::Reject);
            }
        }

        if line.contains("CONFIRMED") && self.decision == Some("allow") && !self.active {
            self.confirmed = true;
            self.active = true;
            self.pending = false;
            actions.push(InboundAction::Activate);
        }

        if line.contains("DISCONNECTED")
            && (self.active || self.pending || self.decision.is_some())
        {
            self.active = false;
            self.pending = false;
            self.confirmed = false;
            self.decision = None;
            self.last_from = None;
            actions.push(InboundAction::Disconnect);
        }

        actions
    }
}

fn is_pjsua_stream(block: &str) -> bool {
    block.contains("[pjsua]")
        || block.contains("application.process.binary = \"pjsua\"")
        || block.contains("application.name = \"pjsua\"")
}

fn move_pjsua_streams(remote_sink: &str, local_sink: &str) -> (usize, usize) {
    let monitor = format!("{local_sink}.monitor");
    let mut moved_sinks = 0usize;
    let mut moved_sources = 0usize;
    for (idx, (kind, cmd, target)) in [
        ("sink-inputs", "move-sink-input", remote_sink),
        ("source-outputs", "move-source-output", monitor.as_str()),
    ]
    .into_iter()
    .enumerate()
    {
        let Ok(out) = Command::new("pactl").args(["list", kind]).output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        for block in text.split("\n\n") {
            if !is_pjsua_stream(block) {
                continue;
            }
            if let Some(id) = extract_pactl_id(block) {
                pactl_quiet(&[cmd, &id, target]);
                info!(kind, id, target, "moved pjsua audio stream");
                if idx == 0 {
                    moved_sinks += 1;
                } else {
                    moved_sources += 1;
                }
            }
        }
    }
    (moved_sinks, moved_sources)
}

fn move_pjsua_streams_with_retry(remote_sink: &str, local_sink: &str) {
    for attempt in 1..=10 {
        let (sinks, sources) = move_pjsua_streams(remote_sink, local_sink);
        if sinks > 0 && sources > 0 {
            return;
        }
        if attempt < 10 {
            std::thread::sleep(Duration::from_millis(250));
        } else {
            warn!(
                sinks,
                sources,
                remote_sink,
                local_sink,
                "failed to route both pjsua PipeWire streams after retries"
            );
        }
    }
}

fn run_inbound_loop(cfg: Config, stop: watch::Receiver<bool>) {
    let allowed = load_allowed_caller(&cfg);
    let pjsua_dir = expand_path(&cfg.sip.pjsua_dir);
    let pjsua_bin = pjsua_dir.join("pjsua");
    let pjsua_cfg = expand_path(&cfg.sip.inbound_config);
    let lock_path = cfg.call_lock_path();
    let greeting = expand_path(&cfg.sip.greeting_wav);

    info!(allowed = %allowed, "starting inbound SIP controller");

    let active_writer: Arc<std::sync::Mutex<Option<Box<dyn Write + Send>>>> =
        Arc::new(std::sync::Mutex::new(None));
    let ctl_writer = Arc::clone(&active_writer);
    std::thread::spawn(move || {
        let path = sip_ctl_socket_path();
        let _ = std::fs::remove_file(&path);
        let Ok(sock) = std::os::unix::net::UnixDatagram::bind(&path) else {
            warn!(path = %path.display(), "failed to bind SIP control socket");
            return;
        };
        let mut buf = [0_u8; 64];
        while let Ok(n) = sock.recv(&mut buf) {
            if &buf[..n] == b"hangup" {
                if let Ok(mut guard) = ctl_writer.lock() {
                    if let Some(ref mut w) = *guard {
                        let _ = writeln!(w, "ha");
                        let _ = w.flush();
                        info!("sent SIP hangup (ha) to inbound pjsua via control socket");
                    }
                }
            }
        }
    });

    while !*stop.borrow() {
        let pty_system = native_pty_system();
        let Ok(pair) = pty_system.openpty(PtySize {
            rows: 24,
            cols: 120,
            pixel_width: 0,
            pixel_height: 0,
        }) else {
            error!("failed to open PTY for pjsua; retrying in 2s");
            std::thread::sleep(Duration::from_secs(2));
            continue;
        };

        let mut cmd = CommandBuilder::new(&pjsua_bin);
        cmd.arg(format!("--config-file={}", pjsua_cfg.display()));
        cmd.env("LD_LIBRARY_PATH", pjsua_dir.join("lib"));

        let Ok(mut child) = pair.slave.spawn_command(cmd) else {
            error!(bin = %pjsua_bin.display(), "failed to spawn pjsua; retrying in 2s");
            std::thread::sleep(Duration::from_secs(2));
            continue;
        };
        drop(pair.slave);

        let Ok(reader) = pair.master.try_clone_reader() else {
            let _ = child.kill();
            continue;
        };
        let Ok(writer) = pair.master.take_writer() else {
            let _ = child.kill();
            continue;
        };
        if let Ok(mut guard) = active_writer.lock() {
            *guard = Some(writer);
        }

        let mut fsm = InboundCallState::new(allowed.clone());
        let mut lock_guard: Option<CallLockGuard> = None;

        for line in BufReader::new(reader).lines().map_while(Result::ok) {
            if *stop.borrow() {
                break;
            }
            let clean = line.replace('\r', "");
            if clean.trim().is_empty() {
                continue;
            }
            for action in fsm.feed_line(&clean) {
                match action {
                    InboundAction::Allow => {
                        match CallLockGuard::try_acquire(&lock_path) {
                            Ok(Some(guard)) => {
                                info!("answering allowed inbound caller");
                                lock_guard = Some(guard);
                            }
                            _ => {
                                warn!("call.lock busy; rejecting inbound call");
                                if let Ok(mut guard) = active_writer.lock() {
                                    if let Some(ref mut w) = *guard {
                                        let _ = writeln!(w, "h");
                                    }
                                }
                                fsm.decision = Some("reject");
                                fsm.pending = false;
                            }
                        }
                    }
                    InboundAction::Reject => {
                        warn!("rejecting unauthorized inbound caller");
                        if let Ok(mut guard) = active_writer.lock() {
                            if let Some(ref mut w) = *guard {
                                let _ = writeln!(w, "h");
                            }
                        }
                        lock_guard.take();
                    }
                    InboundAction::Activate => {
                        std::thread::sleep(Duration::from_millis(500));
                        move_pjsua_streams_with_retry(&cfg.sip.remote_sink, &cfg.sip.local_sink);
                        if greeting.exists() {
                            let _ = Command::new("paplay")
                                .arg(format!("--device={}", cfg.sip.local_sink))
                                .arg(&greeting)
                                .stdout(Stdio::null())
                                .stderr(Stdio::null())
                                .spawn();
                        }
                    }
                    InboundAction::Disconnect => {
                        info!("inbound SIP call ended");
                        lock_guard.take();
                    }
                }
            }
        }

        if let Ok(mut guard) = active_writer.lock() {
            *guard = None;
        }
        lock_guard.take();
        let _ = child.kill();
        let _ = child.wait();
        if !*stop.borrow() {
            warn!("pjsua exited; restarting in 2s");
            std::thread::sleep(Duration::from_secs(2));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_pipewire_and_alsa_pjsua_streams() {
        assert!(is_pjsua_stream(
            "Sink Input #39036\n\tapplication.name = \"PipeWire ALSA [pjsua]\""
        ));
        assert!(is_pjsua_stream(
            "Sink Input #12\n\tapplication.name = \"ALSA plug-in [pjsua]\""
        ));
        assert!(!is_pjsua_stream(
            "Sink Input #35636\n\tapplication.name = \"zeroclaw-sip-call\""
        ));
    }

    #[test]
    fn normalizes_sip_uris() {
        assert_eq!(
            normalize_sip_uri("sips:Alice@Example.COM:5061;transport=tls"),
            "alice@example.com"
        );
        assert_eq!(
            normalize_sip_uri("sip:bob@1.2.3.4:5060"),
            "bob@1.2.3.4"
        );
    }

    #[test]
    fn inbound_fsm_allows_known_caller_and_rejects_unknown() {
        let mut fsm = InboundCallState::new("alice@example.com".to_string());
        assert!(fsm.feed_line("INVITE sip:me@host SIP/2.0").is_empty());
        assert_eq!(
            fsm.feed_line("From: \"Alice\" <sip:Alice@example.com:5060>;tag=1"),
            vec![InboundAction::Allow]
        );
        assert_eq!(
            fsm.feed_line("Call 0 state changed to CONFIRMED"),
            vec![InboundAction::Activate]
        );
        assert_eq!(
            fsm.feed_line("Call 0 is DISCONNECTED"),
            vec![InboundAction::Disconnect]
        );

        assert!(fsm.feed_line("INVITE sip:me@host SIP/2.0").is_empty());
        assert_eq!(
            fsm.feed_line("From: <sip:stranger@evil.com>"),
            vec![InboundAction::Reject]
        );
    }
}
