use crate::audio::{
    AecGuard, CallLockGuard, TtsSpeaker, resolve_hardware_devices_with_saved,
};
use crate::config::Config;
use crate::protocol::{CallSource, CallState, TranscriptRole};
use crate::speaker::SpeakerGate;
use crate::state::SharedState;
use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, mpsc, watch};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;

pub struct DesktopCallController {
    cfg: Config,
    state: SharedState,
    tts: Arc<TtsSpeaker>,
    active: Mutex<Option<ActiveCall>>,
}

struct ActiveCall {
    stop: watch::Sender<bool>,
    mute: watch::Sender<bool>,
    cancel: mpsc::UnboundedSender<()>,
    quiet: watch::Receiver<bool>,
    sink: String,
    task: JoinHandle<Result<()>>,
}

struct CallRuntime {
    cfg: Config,
    state: SharedState,
    tts: Arc<TtsSpeaker>,
    socket: tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    input_source: String,
    output_sink: String,
    stop: watch::Receiver<bool>,
    mute: watch::Receiver<bool>,
    quiet: watch::Sender<bool>,
    cancel: mpsc::UnboundedReceiver<()>,
    _lock: CallLockGuard,
    _aec: AecGuard,
}

impl DesktopCallController {
    pub fn new(cfg: Config, state: SharedState) -> Self {
        Self {
            tts: Arc::new(TtsSpeaker::new(cfg.clone())),
            cfg,
            state,
            active: Mutex::new(None),
        }
    }

    pub async fn start(&self) -> Result<()> {
        let mut current = self.active.lock().await;
        if let Some(active) = current.as_ref()
            && !active.task.is_finished()
        {
            bail!("a desktop voice call is already active");
        }
        if let Some(previous) = current.take() {
            let _ = previous.task.await;
        }

        self.state
            .set_call_state(CallState::Connecting, Some(CallSource::Desktop), None);

        let lock = match CallLockGuard::try_acquire(&self.cfg.call_lock_path())? {
            Some(lock) => lock,
            None => {
                let message = "another voice call currently owns the shared call lock".to_owned();
                self.state.set_call_state(
                    CallState::Error,
                    Some(CallSource::Desktop),
                    Some(message.clone()),
                );
                bail!(message);
            }
        };

        // Run PipeWire AEC setup and realtime WebSocket handshake concurrently so
        // pressing Super transitions to a live call with minimal startup lag.
        let cfg_for_aec = self.cfg.clone();
        let aec_fut = tokio::task::spawn_blocking(move || -> Result<AecGuard> {
            let hardware = resolve_hardware_devices_with_saved(&cfg_for_aec, false)?;
            AecGuard::load(&cfg_for_aec, &hardware)
        });
        let ws_fut = tokio_tungstenite::connect_async(&self.cfg.realtime.ws_url);

        let (aec_res, ws_res) = tokio::join!(aec_fut, ws_fut);
        let aec = match aec_res {
            Ok(Ok(aec)) => aec,
            Ok(Err(error)) => {
                self.state.set_call_state(
                    CallState::Error,
                    Some(CallSource::Desktop),
                    Some(error.to_string()),
                );
                return Err(error);
            }
            Err(error) => {
                let msg = format!("AEC setup task panicked: {error}");
                self.state.set_call_state(
                    CallState::Error,
                    Some(CallSource::Desktop),
                    Some(msg.clone()),
                );
                bail!(msg);
            }
        };
        let connection = match ws_res {
            Ok((socket, _)) => socket,
            Err(error) => {
                self.state.set_call_state(
                    CallState::Error,
                    Some(CallSource::Desktop),
                    Some(format!(
                        "failed to connect to realtime voice service: {error}"
                    )),
                );
                return Err(error).context("failed to connect to realtime voice service");
            }
        };

        let output_sink = aec.sink().to_owned();
        let input_source = aec.source().to_owned();
        let (stop_tx, stop_rx) = watch::channel(false);
        let (mute_tx, mute_rx) = watch::channel(false);
        let (quiet_tx, quiet_rx) = watch::channel(true);
        let (cancel_tx, cancel_rx) = mpsc::unbounded_channel();
        let cfg = self.cfg.clone();
        let state = self.state.clone();
        let tts = Arc::clone(&self.tts);
        let failure_tts = Arc::clone(&tts);
        let task_sink = output_sink.clone();
        let failure_state = state.clone();
        let task = tokio::spawn(async move {
            let result = run_call(CallRuntime {
                cfg,
                state,
                tts,
                socket: connection,
                input_source,
                output_sink: task_sink,
                stop: stop_rx,
                mute: mute_rx,
                quiet: quiet_tx,
                cancel: cancel_rx,
                _lock: lock,
                _aec: aec,
            })
            .await;
            if let Err(error) = &result {
                failure_tts.cancel_speech().await;
                failure_state.set_call_state(
                    CallState::Error,
                    Some(CallSource::Desktop),
                    Some(error.to_string()),
                );
            }
            result
        });

        *current = Some(ActiveCall {
            stop: stop_tx,
            mute: mute_tx,
            cancel: cancel_tx,
            quiet: quiet_rx,
            sink: output_sink,
            task,
        });
        Ok(())
    }

    pub async fn stop(&self) -> Result<()> {
        let active = self.active.lock().await.take();
        let Some(active) = active else {
            self.state.set_call_state(CallState::Idle, None, None);
            return Ok(());
        };

        let _ = active.stop.send(true);
        self.tts.cancel_speech().await;
        active.task.await.context("desktop call task panicked")??;
        self.state.set_call_state(CallState::Idle, None, None);
        Ok(())
    }

    pub async fn toggle(&self) -> Result<()> {
        let running = self
            .active
            .lock()
            .await
            .as_ref()
            .is_some_and(|active| !active.task.is_finished());
        if running {
            self.stop().await
        } else {
            self.start().await
        }
    }

    pub async fn toggle_mute(&self) -> Result<bool> {
        let active = self.active.lock().await;
        let Some(active) = active.as_ref() else {
            bail!("cannot mute: no desktop voice call is active");
        };
        let muted = !*active.mute.borrow();
        active
            .mute
            .send(muted)
            .map_err(|_| anyhow!("desktop call task is no longer running"))?;
        self.state.set_call_state(
            if muted {
                CallState::Muted
            } else {
                CallState::Live
            },
            Some(CallSource::Desktop),
            None,
        );
        Ok(muted)
    }

    pub async fn speak_proactive(&self, text: &str) -> Result<()> {
        let (mut quiet, mut stop, sink) = {
            let active = self.active.lock().await;
            let Some(active) = active.as_ref() else {
                bail!("cannot speak proactively: no desktop voice call is active");
            };
            if active.task.is_finished() {
                bail!("cannot speak proactively: desktop voice call has ended");
            }
            (
                active.quiet.clone(),
                active.stop.subscribe(),
                active.sink.clone(),
            )
        };

        loop {
            if *stop.borrow() {
                bail!("desktop call stopped before the announcement could be spoken");
            }
            if *quiet.borrow() {
                break;
            }
            tokio::select! {
                result = quiet.changed() => {
                    if result.is_err() {
                        bail!("desktop call ended while waiting for a quiet moment");
                    }
                }
                result = stop.changed() => {
                    if result.is_err() || *stop.borrow() {
                        bail!("desktop call stopped before the announcement could be spoken");
                    }
                }
            }
        }

        self.tts.speak(text, &sink).await?;
        Ok(())
    }

    pub async fn cancel_speech(&self) {
        self.tts.cancel_speech().await;
        if let Some(active) = self.active.lock().await.as_ref() {
            let _ = active.cancel.send(());
        }
    }
}

/// Playback volume while the user talks over Marcus, before the speech
/// service decides whether it is a real interruption.
const DUCKED_GAIN: f32 = 0.3;

#[derive(Default)]
struct AudioEpoch(AtomicU64);

impl AudioEpoch {
    fn current(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }

    fn advance(&self) -> u64 {
        self.0.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn accepts(&self, tagged_epoch: u64) -> bool {
        self.current() == tagged_epoch
    }
}

struct PcmChunk {
    epoch: u64,
    pcm: Vec<u8>,
}

async fn run_call(runtime: CallRuntime) -> Result<()> {
    let CallRuntime {
        cfg,
        state,
        tts,
        socket,
        input_source,
        output_sink,
        mut stop,
        mut mute,
        quiet,
        mut cancel,
        _lock,
        _aec,
    } = runtime;
    let (mut ws_sink, mut ws_stream) = socket.split();
    let mut microphone = spawn_microphone(
        &input_source,
        cfg.realtime.sample_rate,
        cfg.realtime.channels,
    )
    .await?;
    let Some(mut mic_stdout) = microphone.stdout.take() else {
        bail!("parec did not provide a stdout pipe");
    };

    let (audio_tx, audio_rx) = mpsc::unbounded_channel::<PcmChunk>();
    let (flush_tx, flush_rx) = watch::channel(0_u64);
    let epoch = Arc::new(AudioEpoch::default());
    let (writer_stop_tx, writer_stop_rx) = watch::channel(false);
    let playback_gain = Arc::new(AtomicU32::new(1.0_f32.to_bits()));
    let goodbye_sink = output_sink.clone();
    let mut writer = tokio::spawn(write_audio(
        audio_rx,
        flush_rx,
        writer_stop_rx,
        Arc::clone(&epoch),
        Arc::clone(&playback_gain),
        output_sink,
        cfg.realtime.sample_rate,
        cfg.realtime.channels,
    ));

    let mut speaker_gate = match SpeakerGate::from_config(&cfg) {
        Ok(Some(gate)) => {
            tracing::info!(
                threshold = cfg.speaker.threshold,
                "live speaker verification gate enabled"
            );
            Some(gate)
        }
        Ok(None) => None,
        Err(error) => {
            tracing::warn!(%error, "failed to initialize speaker verification gate; continuing without gate");
            None
        }
    };

    state.set_call_state(CallState::Live, Some(CallSource::Desktop), None);
    crate::avatar_telemetry::emit_state("listening", None, None);
    let mut muted = *mute.borrow();
    let mut user_speaking = false;
    let mut response_active = false;
    let mut mute_until_next_response = false;
    let mut live_assistant_caption = String::new();
    let mut mic_buffer = vec![0_u8; 1024];
    let mut voxtype_recording = false;
    let mut last_voxtype_check = std::time::Instant::now() - std::time::Duration::from_secs(1);
    let mut last_activity = std::time::Instant::now();
    let mut idle_check = tokio::time::interval(std::time::Duration::from_secs(1));

    let call_result: Result<()> = async {
        loop {
            tokio::select! {
                biased;
                result = stop.changed() => {
                    if result.is_err() || *stop.borrow() {
                        break;
                    }
                }
                _ = idle_check.tick() => {
                    let idle = std::time::Duration::from_secs(cfg.audio.idle_timeout_secs);
                    // Background tasks announce their results on the live call, so keep it open.
                    if cfg.audio.idle_timeout_secs > 0
                        && !muted
                        && !response_active
                        && !user_speaking
                        && last_activity.elapsed() >= idle
                        && !crate::avatar_telemetry::is_tts_playing_or_tail(500)
                        && state.snapshot().active_tasks == 0
                    {
                        tracing::info!("desktop call idle; ending it");
                        let _ = tts
                            .speak("Going quiet. Say hey Marcus when you need me.", &goodbye_sink)
                            .await;
                        break;
                    }
                }
                result = mute.changed() => {
                    if result.is_err() {
                        break;
                    }
                    muted = *mute.borrow();
                    state.set_call_state(
                        if muted { CallState::Muted } else { CallState::Live },
                        Some(CallSource::Desktop),
                        None,
                    );
                    crate::avatar_telemetry::emit_state(
                        if muted { "muted" } else { "listening" },
                        None,
                        None,
                    );
                }
                command = cancel.recv() => {
                    if command.is_none() {
                        break;
                    }
                    flush_output(&epoch, &flush_tx);
                    tts.cancel_speech().await;
                    if response_active {
                        ws_sink
                            .send(Message::Text(json!({"type": "response.cancel"}).to_string().into()))
                            .await
                            .context("failed to cancel realtime response")?;
                        response_active = false;
                        mute_until_next_response = true;
                    }
                    quiet.send_replace(!user_speaking);
                }
                result = &mut writer => {
                    result.context("audio output task panicked")??;
                    bail!("audio output task stopped unexpectedly");
                }
                message = ws_stream.next() => {
                    let Some(message) = message else {
                        bail!("realtime voice service closed the WebSocket");
                    };
                    let message = message.context("realtime WebSocket failed")?;
                    match message {
                        Message::Text(text) => {
                            let event: Value = match serde_json::from_str(text.as_ref()) {
                                Ok(event) => event,
                                Err(error) => {
                                    tracing::warn!(%error, "ignoring invalid realtime event");
                                    continue;
                                }
                            };
                            match event.get("type").and_then(Value::as_str).unwrap_or_default() {
                                "input_audio_buffer.speech_started" => {
                                    // Duck the reply. The speech service sends `barge_in` once
                                    // the speech is a real interruption, so a cough or "yeah"
                                    // no longer cuts Marcus off. Not counted as activity: room
                                    // chatter must not keep the call open.
                                    user_speaking = true;
                                    playback_gain.store(DUCKED_GAIN.to_bits(), Ordering::Relaxed);
                                    crate::avatar_telemetry::emit_state("listening", None, None);
                                    // Proactive announcements cannot be ducked; stop them.
                                    tts.cancel_speech().await;
                                    quiet.send_replace(false);
                                }
                                "input_audio_buffer.speech_stopped" => {
                                    user_speaking = false;
                                    playback_gain.store(1.0_f32.to_bits(), Ordering::Relaxed);
                                    quiet.send_replace(!response_active);
                                }
                                "conversation.item.input_audio_transcription.delta" => {
                                    if let Some(text) = event.get("delta").and_then(Value::as_str)
                                        && !text.trim().is_empty()
                                    {
                                        let trimmed = text.trim();
                                        crate::avatar_telemetry::emit_caption("user", trimmed, false);
                                        // Hang up right after STT instead of waiting for the agent.
                                        if is_hangup_phrase(trimmed) {
                                            state.append_transcript(
                                                CallSource::Desktop,
                                                TranscriptRole::User,
                                                trimmed.to_owned(),
                                                None,
                                            );
                                            tracing::info!("voice hangup phrase detected; ending desktop call");
                                            break;
                                        }
                                    }
                                }
                                "response.created" => {
                                    last_activity = std::time::Instant::now();
                                    response_active = true;
                                    mute_until_next_response = false;
                                    live_assistant_caption.clear();
                                    quiet.send_replace(false);
                                    crate::avatar_telemetry::emit_state("thinking", None, None);
                                }
                                "response.done" => {
                                    last_activity = std::time::Instant::now();
                                    response_active = false;
                                    quiet.send_replace(!user_speaking);
                                    // Restore base mode to listening/muted while paced TTS overlay finishes cleanly.
                                    crate::avatar_telemetry::emit_state(
                                        if muted { "muted" } else { "listening" },
                                        None,
                                        None,
                                    );
                                }
                                // The speech service decided the user is really talking
                                // over Marcus. Playback can outlast the server's turn,
                                // since synthesis runs faster than real time.
                                "input_audio_buffer.barge_in" => {
                                    flush_output(&epoch, &flush_tx);
                                    tts.cancel_speech().await;
                                    mute_until_next_response = true;
                                    live_assistant_caption.clear();
                                    crate::avatar_telemetry::emit_caption("assistant", "", true);
                                }
                                "response.cancelled" => {
                                    flush_output(&epoch, &flush_tx);
                                    tts.cancel_speech().await;
                                    response_active = false;
                                    mute_until_next_response = true;
                                    live_assistant_caption.clear();
                                    quiet.send_replace(!user_speaking);
                                    crate::avatar_telemetry::flush_tts();
                                    crate::avatar_telemetry::emit_caption("assistant", "", true);
                                    crate::avatar_telemetry::emit_state(
                                        if muted { "muted" } else { "listening" },
                                        None,
                                        None,
                                    );
                                }
                                "conversation.item.input_audio_transcription.completed" => {
                                    if let Some(text) = event.get("transcript").and_then(Value::as_str)
                                        && !text.trim().is_empty()
                                    {
                                        let trimmed = text.trim();
                                        last_activity = std::time::Instant::now();
                                        crate::avatar_telemetry::emit_caption("user", trimmed, true);
                                        state.append_transcript(
                                            CallSource::Desktop,
                                            TranscriptRole::User,
                                            trimmed.to_owned(),
                                            None,
                                        );
                                        if is_hangup_phrase(trimmed) {
                                            tracing::info!("voice hangup phrase detected; ending desktop call");
                                            break;
                                        }
                                    }
                                }
                                "response.output_audio_transcript.delta"
                                | "response.audio_transcript.delta" => {
                                    if mute_until_next_response {
                                        continue;
                                    }
                                    if let Some(delta) = event.get("delta").and_then(Value::as_str)
                                        && !delta.is_empty()
                                    {
                                        live_assistant_caption.push_str(delta);
                                        crate::avatar_telemetry::emit_caption(
                                            "assistant",
                                            live_assistant_caption.trim(),
                                            false,
                                        );
                                    }
                                }
                                "response.output_audio_transcript.done"
                                | "response.audio_transcript.done" => {
                                    if let Some(text) = event
                                        .get("transcript")
                                        .or_else(|| event.get("text"))
                                        .and_then(Value::as_str)
                                        && !text.trim().is_empty()
                                    {
                                        live_assistant_caption.clear();
                                        crate::avatar_telemetry::emit_caption(
                                            "assistant",
                                            text.trim(),
                                            true,
                                        );
                                        state.append_transcript(
                                            CallSource::Desktop,
                                            TranscriptRole::Assistant,
                                            text.to_owned(),
                                            None,
                                        );
                                    }
                                }
                                "response.output_audio.delta" | "response.audio.delta" => {
                                    if mute_until_next_response {
                                        continue;
                                    }
                                    let Some(delta) = event.get("delta").and_then(Value::as_str) else {
                                        continue;
                                    };
                                    let pcm = match STANDARD.decode(delta) {
                                        Ok(pcm) => pcm,
                                        Err(error) => {
                                            tracing::warn!(%error, "ignoring invalid realtime audio delta");
                                            continue;
                                        }
                                    };
                                    crate::avatar_telemetry::queue_tts_pcm16(
                                        &pcm,
                                        cfg.realtime.sample_rate,
                                        cfg.realtime.channels,
                                    );
                                    let chunk = PcmChunk {
                                        epoch: epoch.current(),
                                        pcm,
                                    };
                                    if audio_tx.send(chunk).is_err() {
                                        tracing::warn!("audio playback channel closed");
                                    }
                                }
                                "error" => {
                                    let message = event
                                        .get("message")
                                        .and_then(Value::as_str)
                                        .unwrap_or("realtime voice service error");
                                    tracing::warn!(%message, "realtime voice service reported an error");
                                    crate::avatar_telemetry::emit_state(
                                        if muted { "muted" } else { "listening" },
                                        None,
                                        None,
                                    );
                                }
                                _ => {}
                            }
                        }
                        Message::Ping(payload) => {
                            ws_sink
                                .send(Message::Pong(payload))
                                .await
                                .context("failed replying to realtime ping")?;
                        }
                        Message::Close(frame) => {
                            bail!("realtime voice service closed the WebSocket: {frame:?}");
                        }
                        Message::Binary(_) | Message::Pong(_) | Message::Frame(_) => {}
                    }
                }
                count = mic_stdout.read(&mut mic_buffer) => {
                    let count = count.context("failed reading microphone audio")?;
                    if count == 0 {
                        bail!("microphone audio stream ended");
                    }
                    if last_voxtype_check.elapsed() >= std::time::Duration::from_millis(80) {
                        last_voxtype_check = std::time::Instant::now();
                        voxtype_recording = is_voxtype_recording();
                    }
                    let echo_guarded = cfg.audio.echo_guard_ms > 0
                        && crate::avatar_telemetry::is_tts_playing_or_tail(cfg.audio.echo_guard_ms);
                    if !muted && !voxtype_recording && !echo_guarded {
                        // Always emit mic telemetry (noise-gated inside avatar_telemetry) so
                        // the avatar & overlay aura react on the first syllable before VAD fires.
                        crate::avatar_telemetry::emit_audio_pcm16(
                            false,
                            &mic_buffer[..count],
                            cfg.realtime.sample_rate,
                        );
                        if let Some(gate) = speaker_gate.as_mut() {
                            for chunk in gate.process_chunk(&mic_buffer[..count]) {
                                ws_sink
                                    .send(Message::Text(json!({
                                        "type": "input_audio_buffer.append",
                                        "audio": STANDARD.encode(&chunk),
                                    }).to_string().into()))
                                    .await
                                    .context("failed sending verified microphone audio to realtime service")?;
                            }
                        } else {
                            ws_sink
                                .send(Message::Text(json!({
                                    "type": "input_audio_buffer.append",
                                    "audio": STANDARD.encode(&mic_buffer[..count]),
                                }).to_string().into()))
                                .await
                                .context("failed sending microphone audio to realtime service")?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
    .await;

    let _ = writer_stop_tx.send(true);
    let _ = microphone.kill().await;
    let _ = microphone.wait().await;
    if !writer.is_finished() {
        writer.abort();
    }
    let _ = writer.await;

    match &call_result {
        Ok(()) => {
            crate::avatar_telemetry::flush_tts();
            state.set_call_state(CallState::Idle, None, None);
            crate::avatar_telemetry::emit_state("idle", None, None);
        }
        Err(error) => {
            state.set_call_state(
                CallState::Error,
                Some(CallSource::Desktop),
                Some(error.to_string()),
            );
            crate::avatar_telemetry::emit_state("error", None, None);
        }
    }
    call_result
}

fn is_voxtype_recording() -> bool {
    for path in [
        std::path::PathBuf::from("/tmp/voxtype/state"),
        std::env::var("XDG_RUNTIME_DIR")
            .map(|d| std::path::PathBuf::from(d).join("voxtype/state"))
            .unwrap_or_default(),
    ] {
        if !path.as_os_str().is_empty()
            && let Ok(raw) = std::fs::read_to_string(&path)
            && raw.trim() == "recording"
        {
            return true;
        }
    }
    false
}

/// "Hang up", "hank up please", "end the call", "bye Marcus", and similar.
/// Filler words around the command are ignored; anything else means the user
/// is saying more than goodbye.
fn is_hangup_phrase(text: &str) -> bool {
    let norm: String = text
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c.is_whitespace() { c } else { ' ' })
        .collect();
    let words: Vec<&str> = norm
        .split_whitespace()
        .filter(|w| {
            !matches!(
                *w,
                "yes" | "yeah" | "ok" | "okay" | "please" | "now" | "marcus" | "you" | "can"
                    | "just" | "go" | "ahead" | "and" | "then" | "alright" | "thanks" | "thank"
            )
        })
        .collect();
    if words.is_empty() || words.len() > 4 {
        return false;
    }
    let joined = words.join(" ");
    matches!(
        joined.as_str(),
        "hang up"
            | "hank up"
            | "hang it up"
            | "hung up"
            | "hangup"
            | "end call"
            | "end the call"
            | "stop call"
            | "stop the call"
            | "goodbye"
            | "bye"
            | "bye bye"
            | "goodbye hang up"
            | "bye hang up"
            | "that s all"
            | "that is all"
    )
}

fn flush_output(epoch: &AudioEpoch, flush: &watch::Sender<u64>) {
    let next = epoch.advance();
    flush.send_replace(next);
    crate::avatar_telemetry::flush_tts();
}

async fn spawn_microphone(source: &str, sample_rate: u32, channels: u16) -> Result<Child> {
    Command::new("parec")
        .args([
            "--client-name=zeroclaw-voice-mic",
            &format!("--device={source}"),
            "--format=s16le",
            &format!("--rate={sample_rate}"),
            &format!("--channels={channels}"),
            "--latency-msec=20",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .context("failed to start microphone capture (parec)")
}

async fn spawn_player(sink: &str, sample_rate: u32, channels: u16) -> Result<Child> {
    Command::new("pacat")
        .args([
            "--client-name=zeroclaw-voice-call",
            &format!("--device={sink}"),
            "--format=s16le",
            &format!("--rate={sample_rate}"),
            &format!("--channels={channels}"),
            "--latency-msec=20",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .context("failed to start realtime audio playback (pacat)")
}

async fn stop_player(player: &mut Child) {
    if player.try_wait().ok().flatten().is_none() {
        let _ = player.kill().await;
    }
    let _ = player.wait().await;
}

async fn write_audio(
    mut audio: mpsc::UnboundedReceiver<PcmChunk>,
    mut flush: watch::Receiver<u64>,
    mut stop: watch::Receiver<bool>,
    epoch: Arc<AudioEpoch>,
    gain: Arc<AtomicU32>,
    sink: String,
    sample_rate: u32,
    channels: u16,
) -> Result<()> {
    let mut player = spawn_player(&sink, sample_rate, channels).await?;
    let mut stdin = Some(
        player
            .stdin
            .take()
            .ok_or_else(|| anyhow!("pacat did not provide a stdin pipe"))?,
    );
    let mut seen_epoch = *flush.borrow();

    let result: Result<()> = async {
        loop {
            tokio::select! {
                biased;
                changed = stop.changed() => {
                    if changed.is_err() || *stop.borrow() {
                        break;
                    }
                }
                changed = flush.changed() => {
                    if changed.is_err() {
                        break;
                    }
                    let next_epoch = *flush.borrow_and_update();
                    if next_epoch != seen_epoch {
                        seen_epoch = next_epoch;
                        restart_player(
                            &sink,
                            sample_rate,
                            channels,
                            &mut player,
                            &mut stdin,
                        )
                        .await?;
                    }
                }
                chunk = audio.recv() => {
                    let Some(chunk) = chunk else {
                        break;
                    };
                    if epoch.accepts(chunk.epoch) {
                        let mut pcm = chunk.pcm;
                        apply_gain(&mut pcm, f32::from_bits(gain.load(Ordering::Relaxed)));
                        enum WriteResult {
                            Complete(Result<()>),
                            Flushed,
                            Stopped,
                        }
                        let write_result = tokio::select! {
                            biased;
                            changed = flush.changed() => {
                                if changed.is_err() {
                                    WriteResult::Stopped
                                } else {
                                    WriteResult::Flushed
                                }
                            }
                            changed = stop.changed() => {
                                if changed.is_err() || *stop.borrow() {
                                    WriteResult::Stopped
                                } else {
                                    WriteResult::Complete(Ok(()))
                                }
                            }
                            result = stdin
                                .as_mut()
                                .ok_or_else(|| anyhow!("pacat stdin is unavailable"))?
                                .write_all(&pcm) => {
                                    WriteResult::Complete(
                                        result.context("failed writing realtime PCM to pacat")
                                    )
                            }
                        };
                        match write_result {
                            WriteResult::Complete(result) => result?,
                            WriteResult::Flushed => {
                                let next_epoch = *flush.borrow_and_update();
                                if next_epoch != seen_epoch {
                                    seen_epoch = next_epoch;
                                    restart_player(
                                        &sink,
                                        sample_rate,
                                        channels,
                                        &mut player,
                                        &mut stdin,
                                    )
                                    .await?;
                                }
                            }
                            WriteResult::Stopped => break,
                        }
                    }
                }
            }
        }
        Ok(())
    }
    .await;

    drop(stdin);
    stop_player(&mut player).await;
    result
}

fn apply_gain(pcm: &mut [u8], gain: f32) {
    if gain >= 1.0 {
        return;
    }
    for sample in pcm.chunks_exact_mut(2) {
        let value = i16::from_le_bytes([sample[0], sample[1]]);
        let scaled = (f32::from(value) * gain) as i16;
        sample.copy_from_slice(&scaled.to_le_bytes());
    }
}

async fn restart_player(
    sink: &str,
    sample_rate: u32,
    channels: u16,
    player: &mut Child,
    stdin: &mut Option<tokio::process::ChildStdin>,
) -> Result<()> {
    drop(stdin.take());
    stop_player(player).await;
    *player = spawn_player(sink, sample_rate, channels).await?;
    *stdin = Some(
        player
            .stdin
            .take()
            .ok_or_else(|| anyhow!("pacat did not provide a stdin pipe"))?,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hangup_matches_misheard_and_padded_commands_only() {
        // "Hank up" and "Yes, hang up" were missed or sent to the agent in real calls.
        for phrase in ["Hank up.", "Yes, hang up.", "Okay Marcus, hang up please.", "End the call.", "Bye Marcus.", "Thanks, bye."] {
            assert!(is_hangup_phrase(phrase), "{phrase}");
        }
        for phrase in ["Don't hang up.", "Hang on.", "Say goodbye to my mom.", "Can you call my iPhone?"] {
            assert!(!is_hangup_phrase(phrase), "{phrase}");
        }
    }

    #[test]
    fn barge_in_invalidates_queued_audio() {
        let epoch = AudioEpoch::default();
        let queued_epoch = epoch.current();
        assert!(epoch.accepts(queued_epoch));

        let new_epoch = epoch.advance();
        assert!(!epoch.accepts(queued_epoch));
        assert!(epoch.accepts(new_epoch));
    }
}
