//! HTTP OpenAI TTS server (`:8766`) and OpenAI Realtime WebSocket server (`:8765`).

use crate::speaker::{OwnerCheck, pcm16le_to_f32};
use crate::speech::stt::ParakeetStt;
use crate::speech::tts::{OUTPUT_SAMPLE_RATE, QwenTts, encode_audio};
use crate::speech::vad::{SileroVad, VadConfig, VadEvent, VadSegmenter};
use anyhow::{Context, Result};
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, Semaphore, mpsc};
use tracing::{info, warn};

pub struct SpeechAppState {
    pub stt: Arc<ParakeetStt>,
    pub tts: Arc<QwenTts>,
    pub vad_model_path: PathBuf,
    pub llm_base_url: String,
    pub llm_model: String,
    pub default_voice: String,
    pub http_client: reqwest::Client,
    pub http_tts_sem: Arc<Semaphore>,
}

#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub input: String,
    #[serde(default = "default_voice")]
    pub voice: String,
    #[serde(default = "default_format")]
    pub response_format: String,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default)]
    pub instructions: Option<String>,
}

fn default_model() -> String {
    "qwen3".into()
}
fn default_voice() -> String {
    "Aiden".into()
}
fn default_format() -> String {
    "mp3".into()
}
fn default_speed() -> f32 {
    1.0
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    backend: &'static str,
    model: String,
    sample_rate: u32,
    shares_realtime_weights: bool,
    realtime_model_instances: usize,
    http_additional_model_instances: usize,
}

pub fn http_tts_router(state: Arc<SpeechAppState>) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/audio/speech", post(handle_http_speech))
        .with_state(state)
}

pub fn realtime_ws_router(state: Arc<SpeechAppState>) -> Router {
    Router::new()
        .route("/v1/realtime", get(handle_realtime_upgrade))
        .route("/health", get(handle_health))
        .with_state(state)
}

async fn handle_health(State(state): State<Arc<SpeechAppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        backend: "zeroclaw-speech-rust",
        model: state.tts.model_name().to_string(),
        sample_rate: OUTPUT_SAMPLE_RATE,
        shares_realtime_weights: true,
        realtime_model_instances: 1,
        http_additional_model_instances: 0,
    })
}

async fn handle_http_speech(
    State(state): State<Arc<SpeechAppState>>,
    Json(req): Json<SpeechRequest>,
) -> Response {
    let input = req.input.trim().to_string();
    if input.is_empty() || input.len() > 4096 {
        return (StatusCode::UNPROCESSABLE_ENTITY, "input must be 1..4096 chars").into_response();
    }
    if !(0.25..=4.0).contains(&req.speed) {
        return (StatusCode::UNPROCESSABLE_ENTITY, "speed must be 0.25..4.0").into_response();
    }
    let Some(voice) = state.tts.resolve_voice(&req.voice) else {
        let msg = format!(
            "Unsupported voice '{}'; use {}",
            req.voice,
            state.tts.speakers().join(", ")
        );
        return (StatusCode::BAD_REQUEST, msg).into_response();
    };
    let Ok(_permit) = state.http_tts_sem.clone().try_acquire_owned() else {
        return (StatusCode::TOO_MANY_REQUESTS, "Speech queue full").into_response();
    };

    let tts = Arc::clone(&state.tts);
    let fmt = req.response_format.clone();
    let speed = req.speed;
    let instruct = req.instructions.clone();

    let res = tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, &'static str)> {
        let t0 = Instant::now();
        let pcm = tts.synthesize_full(&input, Some(&voice), instruct.as_deref())?;
        if pcm.is_empty() {
            anyhow::bail!("model produced no audio");
        }
        let encoded = encode_audio(&pcm, &fmt, speed)?;
        info!(
            elapsed_ms = t0.elapsed().as_millis(),
            pcm_bytes = pcm.len(),
            fmt = %fmt,
            "HTTP TTS synthesized"
        );
        Ok(encoded)
    })
    .await;

    match res {
        Ok(Ok((bytes, mime))) => {
            let mut headers = HeaderMap::new();
            headers.insert("content-type", HeaderValue::from_static(mime));
            headers.insert(
                "x-audio-sample-rate",
                HeaderValue::from_str(&OUTPUT_SAMPLE_RATE.to_string()).unwrap(),
            );
            headers.insert("x-shared-realtime-model", HeaderValue::from_static("true"));
            (StatusCode::OK, headers, bytes).into_response()
        }
        Ok(Err(err)) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{err:#}")).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{err}")).into_response(),
    }
}

async fn handle_realtime_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<Arc<SpeechAppState>>,
) -> Response {
    ws.on_upgrade(move |socket| run_realtime_session(socket, state))
}

/// New speech that starts this soon after the previous utterance, before Marcus
/// has said anything, continues that utterance instead of starting a new turn.
const MERGE_WINDOW: Duration = Duration::from_millis(2500);
/// Extra wait before answering an utterance that sounds unfinished.
const INCOMPLETE_GRACE: Duration = Duration::from_millis(900);
/// 1.5 s of 16 kHz audio: shorter utterances score too unreliably to reject.
const MIN_SPEAKER_CHECK_SAMPLES: usize = 24_000;
/// Spoken sentences per reply before the rest is left to the viewer.
const MAX_SPOKEN_SENTENCES: usize = 4;
/// TTS deltas are 16 kHz mono PCM16.
const PCM_BYTES_PER_SEC: f64 = OUTPUT_SAMPLE_RATE as f64 * 2.0;

/// One utterance and the response it may produce.
#[derive(Clone)]
struct Turn {
    cancel: Arc<AtomicBool>,
    cancelled_notify: Arc<Notify>,
    /// Set once the turn decided to answer (LLM request in flight or speaking).
    responding: Arc<AtomicBool>,
    /// Set once the first TTS audio for this turn went to the client.
    audio_started: Arc<AtomicBool>,
    /// Set once the transcript was logged as a user turn.
    committed: Arc<AtomicBool>,
    transcript: Arc<Mutex<String>>,
    /// When the first audio went out; playback on the client starts then.
    first_audio_at: Arc<Mutex<Option<Instant>>>,
    /// Bytes of 16 kHz PCM sent so far.
    audio_bytes: Arc<AtomicUsize>,
    /// Each synthesized sentence with the audio byte offset where it ends.
    sentence_ends: Arc<Mutex<Vec<(usize, String)>>>,
    utterance: Arc<Vec<f32>>,
    /// Samples at the end of `utterance` from the latest speech segment; the
    /// rest was carried over from earlier speech merged into this turn.
    newest_samples: usize,
}

impl Turn {
    fn new(utterance: Vec<f32>, newest_samples: usize) -> Self {
        Self {
            newest_samples,
            cancel: Arc::new(AtomicBool::new(false)),
            cancelled_notify: Arc::new(Notify::new()),
            responding: Arc::new(AtomicBool::new(false)),
            audio_started: Arc::new(AtomicBool::new(false)),
            committed: Arc::new(AtomicBool::new(false)),
            transcript: Arc::new(Mutex::new(String::new())),
            first_audio_at: Arc::new(Mutex::new(None)),
            audio_bytes: Arc::new(AtomicUsize::new(0)),
            sentence_ends: Arc::new(Mutex::new(Vec::new())),
            utterance: Arc::new(utterance),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    fn same(&self, other: &Turn) -> bool {
        Arc::ptr_eq(&self.cancel, &other.cancel)
    }

    async fn cancelled(&self) {
        loop {
            let notified = self.cancelled_notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }

    /// Log the transcript as a user turn once.
    fn commit(&self, out_tx: &mpsc::Sender<String>) {
        if self.committed.swap(true, Ordering::SeqCst) {
            return;
        }
        let transcript = self.transcript.lock().unwrap().clone();
        if transcript.is_empty() {
            return;
        }
        let _ = out_tx.try_send(
            json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": transcript,
            })
            .to_string(),
        );
    }
}

#[derive(Default)]
struct SessionState {
    /// Turn for the most recent utterance, whether or not it answers.
    latest: Option<Turn>,
    /// Turn currently answering.
    active: Option<Turn>,
    /// Latest answering turn, kept after it finished sending audio because the
    /// client keeps playing it for a while (synthesis is faster than real time).
    last_reply: Option<Turn>,
    /// Audio of a superseded utterance, prepended to the next one.
    carry: Vec<f32>,
    last_speech_end: Option<Instant>,
    last_reply_was_question: bool,
    /// What the user actually heard of an interrupted reply.
    interrupted_note: Option<String>,
}

type Session = Arc<Mutex<SessionState>>;

/// Stop a turn. `commit` logs its transcript, which is skipped when the
/// utterance is carried into the next one.
fn cancel_turn(turn: &Turn, commit: bool, s: &mut SessionState, out_tx: &mpsc::Sender<String>) {
    if turn.cancel.swap(true, Ordering::SeqCst) {
        return;
    }
    turn.cancelled_notify.notify_waiters();
    if commit {
        turn.commit(out_tx);
    }
    if s.active.as_ref().is_some_and(|a| a.same(turn)) {
        s.active = None;
    }
    if turn.responding.load(Ordering::SeqCst) {
        let _ = out_tx.try_send(json!({"type": "response.cancelled"}).to_string());
    }
}

/// Whether the client is probably still playing this reply, judged by how much
/// audio was sent and when playback started.
fn still_playing(reply: &Turn) -> bool {
    let Some(started) = *reply.first_audio_at.lock().unwrap() else {
        return false;
    };
    let total = reply.audio_bytes.load(Ordering::SeqCst) as f64 / PCM_BYTES_PER_SEC;
    started.elapsed().as_secs_f64() < total
}

/// The user really is talking over Marcus: tell the client to stop playback,
/// and if a reply was still playing, note what the user actually heard.
fn barge_in(s: &mut SessionState, out_tx: &mpsc::Sender<String>) {
    if let Some(reply) = s.last_reply.take()
        && still_playing(&reply)
    {
        let started = reply.first_audio_at.lock().unwrap().unwrap_or_else(Instant::now);
        let played = started.elapsed().as_secs_f64();
        let heard: Vec<String> = reply
            .sentence_ends
            .lock()
            .unwrap()
            .iter()
            .take_while(|(end, _)| *end as f64 / PCM_BYTES_PER_SEC <= played)
            .map(|(_, text)| text.clone())
            .collect();
        s.interrupted_note = Some(if heard.is_empty() {
            "[The user cut off your previous reply almost immediately and heard almost none of it.]".to_string()
        } else {
            format!(
                "[The user cut off your previous reply. They only heard: \"{}\" Do not assume they heard the rest.]",
                heard.join(" ")
            )
        });
    }
    let _ = out_tx.try_send(json!({"type": "input_audio_buffer.barge_in"}).to_string());
}

async fn run_realtime_session(socket: WebSocket, state: Arc<SpeechAppState>) {
    info!("realtime WebSocket client connected");
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<String>(256);

    // Dedicated writer task so turn generation and VAD never fight over ws_tx.
    let writer = tokio::spawn(async move {
        while let Some(text) = out_rx.recv().await {
            if ws_tx.send(Message::Text(text.into())).await.is_err() {
                break;
            }
        }
    });

    // Send initial session.created greeting
    let _ = out_tx
        .send(
            json!({
                "type": "session.created",
                "session": {
                    "id": uuid::Uuid::new_v4().to_string(),
                    "model": state.llm_model,
                    "voice": state.default_voice,
                }
            })
            .to_string(),
        )
        .await;

    let vad = match SileroVad::load(&state.vad_model_path) {
        Ok(v) => v,
        Err(err) => {
            warn!(error = %err, "failed to load Silero VAD for session");
            let _ = out_tx
                .send(json!({"type": "error", "error": {"message": format!("{err:#}")}}).to_string())
                .await;
            drop(out_tx);
            let _ = writer.await;
            return;
        }
    };
    let mut segmenter = VadSegmenter::new(vad, VadConfig::default());
    let session: Session = Arc::new(Mutex::new(SessionState::default()));
    // Read per call so a fresh `marcus enroll` applies without a restart.
    let owner: Arc<Option<OwnerCheck>> = Arc::new(
        tokio::task::spawn_blocking(|| {
            crate::config::Config::load(None).and_then(|cfg| OwnerCheck::from_config(&cfg))
        })
        .await
        .unwrap_or_else(|err| Err(anyhow::anyhow!("speaker check task panicked: {err}")))
        .unwrap_or_else(|err| {
            warn!(error = %format!("{err:#}"), "speaker check unavailable; accepting every voice");
            None
        }),
    );
    if let Some(check) = owner.as_ref() {
        info!(threshold = check.threshold, "speaker check enabled for this call");
    }

    while let Some(msg) = ws_rx.next().await {
        let msg = match msg {
            Ok(m) => m,
            Err(err) => {
                warn!(error = %err, "realtime WebSocket read error");
                break;
            }
        };

        match msg {
            Message::Text(raw) => {
                let Ok(val) = serde_json::from_str::<Value>(&raw) else {
                    continue;
                };
                let ev_type = val.get("type").and_then(Value::as_str).unwrap_or("");
                match ev_type {
                    "input_audio_buffer.append" => {
                        let Some(b64) = val.get("audio").and_then(Value::as_str) else {
                            continue;
                        };
                        let Ok(bytes) = B64.decode(b64) else {
                            continue;
                        };
                        let samples = pcm16le_to_f32(&bytes);
                        let events = match segmenter.push(&samples) {
                            Ok(evs) => evs,
                            Err(err) => {
                                warn!(error = %err, "VAD error");
                                continue;
                            }
                        };
                        for ev in events {
                            match ev {
                                VadEvent::SpeechStarted => {
                                    // The client ducks playback. The reply is only cut once
                                    // the speech turns out to be a real interruption.
                                    let _ = out_tx
                                        .send(json!({"type": "input_audio_buffer.speech_started"}).to_string())
                                        .await;
                                    let mut s = session.lock().unwrap();
                                    let continues_previous = s.latest.as_ref().is_some_and(|t| {
                                        !t.audio_started.load(Ordering::SeqCst) && !t.is_cancelled()
                                    }) && s
                                        .last_speech_end
                                        .is_some_and(|end| end.elapsed() < MERGE_WINDOW);
                                    if continues_previous && let Some(previous) = s.latest.take() {
                                        s.carry = previous.utterance.as_ref().clone();
                                        cancel_turn(&previous, false, &mut s, &out_tx);
                                    }
                                }
                                VadEvent::SpeechConfirmed => {
                                    // A second of the owner's speech over a reply is a real
                                    // interruption; someone else talking is not.
                                    let audio = segmenter.current_utterance().to_vec();
                                    let owner = Arc::clone(&owner);
                                    let sess = Arc::clone(&session);
                                    let tx = out_tx.clone();
                                    tokio::spawn(async move {
                                        let is_owner = tokio::task::spawn_blocking(move || match owner.as_ref() {
                                            Some(check) => check.score(&audio).map_or(true, |score| score >= check.threshold),
                                            None => true,
                                        })
                                        .await
                                        .unwrap_or(true);
                                        if !is_owner {
                                            return;
                                        }
                                        let mut s = sess.lock().unwrap();
                                        barge_in(&mut s, &tx);
                                        if let Some(active) = s.active.clone()
                                            && active.audio_started.load(Ordering::SeqCst)
                                        {
                                            cancel_turn(&active, true, &mut s, &tx);
                                        }
                                    });
                                }
                                VadEvent::SpeechStopped(utterance) => {
                                    let _ = out_tx
                                        .send(json!({"type": "input_audio_buffer.speech_stopped"}).to_string())
                                        .await;
                                    let turn = {
                                        let mut s = session.lock().unwrap();
                                        let mut audio = std::mem::take(&mut s.carry);
                                        audio.extend_from_slice(&utterance);
                                        s.last_speech_end = Some(Instant::now());
                                        let turn = Turn::new(audio, utterance.len());
                                        s.latest = Some(turn.clone());
                                        turn
                                    };
                                    let st = Arc::clone(&state);
                                    let sess = Arc::clone(&session);
                                    let owner = Arc::clone(&owner);
                                    let tx = out_tx.clone();
                                    tokio::spawn(async move {
                                        if let Err(err) =
                                            run_turn(st, sess, owner, turn.clone(), tx.clone()).await
                                            && !turn.is_cancelled()
                                        {
                                            warn!(error = %err, "realtime turn failed");
                                            let _ = tx
                                                .send(
                                                    json!({
                                                        "type": "error",
                                                        "error": {"message": format!("{err:#}")}
                                                    })
                                                    .to_string(),
                                                )
                                                .await;
                                        }
                                    });
                                }
                            }
                        }
                    }
                    "response.cancel" => {
                        let mut s = session.lock().unwrap();
                        let had_active = s.active.is_some();
                        for turn in [s.active.clone(), s.latest.clone()].into_iter().flatten() {
                            cancel_turn(&turn, true, &mut s, &out_tx);
                        }
                        if !had_active {
                            let _ = out_tx.try_send(json!({"type": "response.cancelled"}).to_string());
                        }
                    }
                    _ => {}
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    {
        let mut s = session.lock().unwrap();
        for turn in [s.active.clone(), s.latest.clone()].into_iter().flatten() {
            turn.cancel.store(true, Ordering::SeqCst);
            turn.cancelled_notify.notify_waiters();
        }
        s.active = None;
        s.latest = None;
    }
    drop(out_tx);
    let _ = writer.await;
    info!("realtime WebSocket client disconnected");
}

async fn run_turn(
    state: Arc<SpeechAppState>,
    session: Session,
    owner: Arc<Option<OwnerCheck>>,
    turn: Turn,
    out_tx: mpsc::Sender<String>,
) -> Result<()> {
    let t_turn = Instant::now();

    // Score the speaker alongside STT. Very short utterances give unreliable
    // embeddings, so they are accepted.
    let owner_score = (owner.is_some() && turn.utterance.len() >= MIN_SPEAKER_CHECK_SAMPLES).then(|| {
        let owner = Arc::clone(&owner);
        let audio = Arc::clone(&turn.utterance);
        tokio::task::spawn_blocking(move || match owner.as_ref() {
            Some(check) => check.score(&audio),
            None => Ok(1.0),
        })
    });

    // 1. STT (Parakeet TDT ONNX)
    let stt = Arc::clone(&state.stt);
    let audio = Arc::clone(&turn.utterance);
    let transcript = tokio::task::spawn_blocking(move || stt.transcribe(&audio))
        .await
        .context("STT task panicked")??;
    let mut transcript = transcript.trim().to_string();
    info!(
        stt_ms = t_turn.elapsed().as_millis(),
        transcript = %transcript,
        "STT completed"
    );
    if turn.is_cancelled() {
        return Ok(());
    }
    if transcript.is_empty() || is_non_lexical_filler(&transcript) {
        if !transcript.is_empty() {
            info!(transcript = %transcript, "ignoring non-lexical filler / noise utterance");
        }
        return Ok(());
    }
    if is_for_another_assistant(&transcript) {
        info!(transcript = %transcript, "ignoring speech addressed to another assistant");
        return Ok(());
    }
    if let (Some(task), Some(check)) = (owner_score, owner.as_ref()) {
        match task.await.context("speaker check task panicked")? {
            Ok(score) if score < check.threshold => {
                info!(score, threshold = check.threshold, transcript = %transcript, "ignoring speech from someone else");
                // Another voice (a video, the TV) merged with the owner's newest
                // words drags the whole score down; check those words alone.
                let newest = turn.newest_samples;
                if newest >= turn.utterance.len() || newest < MIN_SPEAKER_CHECK_SAMPLES {
                    return Ok(());
                }
                let tail: Arc<Vec<f32>> = Arc::new(turn.utterance[turn.utterance.len() - newest..].to_vec());
                let (owner, audio) = (Arc::clone(&owner), Arc::clone(&tail));
                let tail_score = tokio::task::spawn_blocking(move || match owner.as_ref() {
                    Some(check) => check.score(&audio),
                    None => Ok(1.0),
                })
                .await
                .context("speaker check task panicked")?;
                let Ok(tail_score) = tail_score.map_err(|err| warn!(error = %format!("{err:#}"), "speaker check failed"))
                else {
                    return Ok(());
                };
                if tail_score < check.threshold || turn.is_cancelled() {
                    return Ok(());
                }
                let stt = Arc::clone(&state.stt);
                transcript = tokio::task::spawn_blocking(move || stt.transcribe(&tail))
                    .await
                    .context("STT task panicked")??
                    .trim()
                    .to_string();
                info!(score = tail_score, transcript = %transcript, "kept the owner's latest speech from a mixed utterance");
                if transcript.is_empty() || is_non_lexical_filler(&transcript) {
                    return Ok(());
                }
            }
            Ok(score) => info!(score, "speaker verified"),
            Err(err) => warn!(error = %format!("{err:#}"), "speaker check failed; accepting utterance"),
        }
    }
    *turn.transcript.lock().unwrap() = transcript.clone();
    // Live caption only; the transcript is logged once the turn commits.
    let _ = out_tx
        .send(
            json!({
                "type": "conversation.item.input_audio_transcription.delta",
                "delta": transcript,
            })
            .to_string(),
        )
        .await;

    // Give an unfinished sentence a moment; more speech supersedes this turn.
    if looks_incomplete(&transcript) {
        tokio::select! {
            _ = tokio::time::sleep(INCOMPLETE_GRACE) => {}
            _ = turn.cancelled() => return Ok(()),
        }
    }

    let (busy_silent, busy_speaking, last_was_question) = {
        let s = session.lock().unwrap();
        if turn.is_cancelled() {
            return Ok(());
        }
        let active = s.active.as_ref().filter(|a| !a.is_cancelled());
        let speaking = active.is_some_and(|a| a.audio_started.load(Ordering::SeqCst))
            || s.last_reply.as_ref().is_some_and(still_playing);
        (active.is_some() && !speaking, speaking, s.last_reply_was_question)
    };

    if is_presence_check(&transcript) {
        if busy_speaking {
            return Ok(());
        }
        turn.commit(&out_tx);
        let reply = if busy_silent {
            "I'm here, still working on it."
        } else {
            "I'm here."
        };
        return speak_local_reply(&state, &turn, reply, &out_tx).await;
    }
    if is_stop_command(&transcript) {
        // "Stop." / "Wait." just silences Marcus; it is not a question for the agent.
        turn.commit(&out_tx);
        let mut s = session.lock().unwrap();
        barge_in(&mut s, &out_tx);
        if let Some(active) = s.active.clone() {
            cancel_turn(&active, true, &mut s, &out_tx);
        }
        return Ok(());
    }
    if is_backchannel(&transcript) && (busy_silent || busy_speaking || !last_was_question) {
        info!(transcript = %transcript, "ignoring backchannel utterance");
        return Ok(());
    }

    // A real request: it replaces whatever was answering.
    let note = {
        let mut s = session.lock().unwrap();
        if turn.is_cancelled() {
            return Ok(());
        }
        barge_in(&mut s, &out_tx);
        if let Some(previous) = s.active.clone()
            && !previous.same(&turn)
        {
            cancel_turn(&previous, true, &mut s, &out_tx);
        }
        turn.responding.store(true, Ordering::SeqCst);
        s.active = Some(turn.clone());
        s.last_reply = Some(turn.clone());
        s.interrupted_note.take()
    };
    // Log the request now so it precedes the agent's tool output in the transcript.
    turn.commit(&out_tx);

    let _ = out_tx
        .send(json!({"type": "response.created"}).to_string())
        .await;

    let result = stream_reply(&state, &turn, note.as_deref(), &transcript, &out_tx).await;

    let full_reply = {
        let mut s = session.lock().unwrap();
        if s.active.as_ref().is_some_and(|a| a.same(&turn)) {
            s.active = None;
        }
        match result {
            Ok(Some(reply)) if !turn.is_cancelled() => {
                s.last_reply_was_question = reply.trim_end().ends_with('?');
                reply
            }
            Ok(_) => return Ok(()),
            Err(err) => {
                if !turn.is_cancelled() {
                    turn.commit(&out_tx);
                    turn.responding.store(false, Ordering::SeqCst);
                    let _ = out_tx.try_send(json!({"type": "response.cancelled"}).to_string());
                }
                return Err(err);
            }
        }
    };
    turn.commit(&out_tx);

    let _ = out_tx
        .send(
            json!({
                "type": "response.output_audio_transcript.done",
                "transcript": full_reply.trim(),
            })
            .to_string(),
        )
        .await;
    let _ = out_tx
        .send(json!({"type": "response.done"}).to_string())
        .await;

    info!(
        total_ms = t_turn.elapsed().as_millis(),
        reply_chars = full_reply.len(),
        "realtime turn completed"
    );
    Ok(())
}

/// Stream the agent's reply and speak it sentence by sentence. Returns `None`
/// when the turn was cancelled.
async fn stream_reply(
    state: &Arc<SpeechAppState>,
    turn: &Turn,
    note: Option<&str>,
    transcript: &str,
    out_tx: &mpsc::Sender<String>,
) -> Result<Option<String>> {
    let url = format!(
        "{}/chat/completions",
        state.llm_base_url.trim_end_matches('/')
    );
    let mut messages = Vec::new();
    if let Some(note) = note {
        messages.push(json!({"role": "system", "content": note}));
    }
    messages.push(json!({"role": "user", "content": transcript}));
    let body = json!({
        "model": state.llm_model,
        "stream": true,
        "messages": messages,
    });

    // Dropping the request on cancel closes the connection, which stops the
    // agent turn behind the shim.
    let mut resp = tokio::select! {
        resp = state.http_client.post(&url).json(&body).send() => {
            resp.with_context(|| format!("failed POST {url}"))?
        }
        _ = turn.cancelled() => return Ok(None),
    };
    if !resp.status().is_success() {
        anyhow::bail!("LLM shim returned HTTP {}", resp.status());
    }

    let mut sse_buf = String::new();
    let mut sentence_buf = String::new();
    let mut full_reply = String::new();
    let mut first_flushed = false;
    let mut spoken_sentences = 0_usize;
    let mut truncated = false;

    // Decouple LLM SSE token streaming from Qwen3-TTS synthesis so sentence N+1
    // streams from the LLM while sentence N is synthesizing (zero inter-sentence gap).
    let (tts_tx, mut tts_rx) = mpsc::channel::<String>(32);
    let tts_state = Arc::clone(state);
    let tts_turn = turn.clone();
    let tts_out = out_tx.clone();
    let tts_task = tokio::spawn(async move {
        while let Some(chunk_text) = tts_rx.recv().await {
            if tts_turn.is_cancelled() {
                return Ok(false);
            }
            if !speak_sentence(&tts_state, &chunk_text, &tts_turn, &tts_out).await? {
                return Ok(false);
            }
        }
        Ok::<bool, anyhow::Error>(true)
    });

    loop {
        let chunk = tokio::select! {
            chunk = resp.chunk() => chunk.context("LLM SSE read error")?,
            _ = turn.cancelled() => None,
        };
        let Some(chunk) = chunk else {
            break;
        };
        sse_buf.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(nl) = sse_buf.find('\n') {
            let line = sse_buf[..nl].trim().to_string();
            sse_buf.drain(..=nl);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            let delta = ev
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
                .unwrap_or("");
            if delta.is_empty() {
                continue;
            }
            let space_prefix = needs_inter_chunk_space(&full_reply, delta);
            if space_prefix {
                full_reply.push(' ');
                sentence_buf.push(' ');
            }
            full_reply.push_str(delta);
            sentence_buf.push_str(delta);

            // Emit live streaming transcript deltas so HUD/viewer captions update word-by-word.
            let emit_delta = if space_prefix {
                format!(" {delta}")
            } else {
                delta.to_string()
            };
            let _ = out_tx
                .send(
                    json!({
                        "type": "response.output_audio_transcript.delta",
                        "delta": emit_delta,
                    })
                    .to_string(),
                )
                .await;

            // Flush first clause eagerly for low TTFA, then full sentences for natural prosody.
            loop {
                let next_chunk = if !first_flushed {
                    take_first_clause(&mut sentence_buf)
                } else {
                    take_complete_sentence(&mut sentence_buf)
                };
                let Some(segment) = next_chunk else {
                    break;
                };
                let clean = sanitize_tts_text(&segment);
                if clean.is_empty() {
                    continue;
                }
                first_flushed = true;
                // Marcus is about to speak, so this utterance is a committed turn.
                turn.commit(out_tx);
                // A rambling report is cut short; the full text is in the viewer.
                if spoken_sentences >= MAX_SPOKEN_SENTENCES {
                    truncated = true;
                    continue;
                }
                spoken_sentences += 1;
                if tts_tx.send(clean).await.is_err() {
                    break;
                }
            }
        }
    }

    // Flush any remaining tail text into the TTS queue, then close channel and await completion.
    let tail = sanitize_tts_text(&sentence_buf);
    if !tail.is_empty() && !turn.is_cancelled() {
        turn.commit(out_tx);
        if spoken_sentences < MAX_SPOKEN_SENTENCES {
            let _ = tts_tx.send(tail).await;
        } else {
            truncated = true;
        }
    }
    if truncated && !turn.is_cancelled() {
        let _ = tts_tx.send("The rest is in the viewer.".to_string()).await;
    }
    drop(tts_tx);

    let tts_completed = tts_task.await.context("TTS worker panicked")??;
    if !tts_completed || turn.is_cancelled() {
        return Ok(None);
    }
    Ok(Some(full_reply))
}

/// Answer locally without the agent, e.g. "are you there?".
async fn speak_local_reply(
    state: &Arc<SpeechAppState>,
    turn: &Turn,
    reply: &str,
    out_tx: &mpsc::Sender<String>,
) -> Result<()> {
    let _ = out_tx
        .send(json!({"type": "response.created"}).to_string())
        .await;
    if !speak_sentence(state, reply, turn, out_tx).await? {
        return Ok(());
    }
    let _ = out_tx
        .send(json!({"type": "response.output_audio_transcript.done", "transcript": reply}).to_string())
        .await;
    let _ = out_tx
        .send(json!({"type": "response.done"}).to_string())
        .await;
    Ok(())
}

async fn speak_sentence(
    state: &Arc<SpeechAppState>,
    sentence: &str,
    turn: &Turn,
    out_tx: &mpsc::Sender<String>,
) -> Result<bool> {
    let tts = Arc::clone(&state.tts);
    let text = sentence.to_string();
    let voice = state.default_voice.clone();
    let cancel = Arc::clone(&turn.cancel);
    let audio_started = Arc::clone(&turn.audio_started);
    let first_audio_at = Arc::clone(&turn.first_audio_at);
    let audio_bytes = Arc::clone(&turn.audio_bytes);
    let tx = out_tx.clone();

    let completed = tokio::task::spawn_blocking(move || {
        tts.synthesize_streaming(&text, Some(&voice), None, &cancel, |pcm16| {
            if !audio_started.swap(true, Ordering::SeqCst) {
                first_audio_at.lock().unwrap().get_or_insert_with(Instant::now);
            }
            audio_bytes.fetch_add(pcm16.len(), Ordering::SeqCst);
            let payload = json!({
                "type": "response.output_audio.delta",
                "delta": B64.encode(pcm16),
            })
            .to_string();
            tx.blocking_send(payload).is_ok()
        })
    })
    .await
    .context("TTS task panicked")??;
    if completed {
        let end = turn.audio_bytes.load(Ordering::SeqCst);
        turn.sentence_ends.lock().unwrap().push((end, sentence.to_string()));
    }

    Ok(completed)
}

fn normalized_words(text: &str) -> Vec<String> {
    text.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '\'' {
                c.to_lowercase().next().unwrap_or(c)
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Short acknowledgements that only need an answer when Marcus just asked a question.
pub(crate) fn is_backchannel(transcript: &str) -> bool {
    let words = normalized_words(transcript);
    if words.is_empty() || words.len() > 3 {
        return false;
    }
    words.iter().all(|w| {
        matches!(
            w.as_str(),
            "yeah" | "yep" | "yup" | "yes" | "ya" | "ok" | "okay" | "alright" | "right"
                | "sure" | "cool" | "nice" | "great" | "got" | "it" | "i" | "see" | "oh"
                | "uh" | "huh" | "mhm" | "mm" | "hmm" | "so" | "and" | "well"
        )
    }) && !words.iter().all(|w| matches!(w.as_str(), "i" | "it" | "so" | "and" | "well"))
}

/// "Are you there?", "Hello?", "Can you hear me?" and plain greetings.
pub(crate) fn is_presence_check(transcript: &str) -> bool {
    let words = normalized_words(transcript);
    if words.is_empty() || words.len() > 8 {
        return false;
    }
    let mut rest: &[&str] = &words
        .iter()
        .map(String::as_str)
        .filter(|w| !matches!(*w, "hey" | "hello" | "hi" | "marcus" | "still" | "now" | "yo"))
        .collect::<Vec<_>>();
    const CHECKS: &[&[&str]] = &[
        &["are", "you", "there"],
        &["you", "there"],
        &["are", "you", "here"],
        &["can", "you", "hear", "me"],
        &["do", "you", "hear", "me"],
        &["are", "you", "listening"],
        &["is", "anyone", "there"],
    ];
    // The utterance may chain several checks: "Are you there? Can you hear me?"
    while !rest.is_empty() {
        let Some(check) = CHECKS.iter().find(|c| rest.starts_with(c)) else {
            return false;
        };
        rest = &rest[check.len()..];
    }
    true
}

/// "Stop", "wait", "be quiet" and similar, on their own.
pub(crate) fn is_stop_command(transcript: &str) -> bool {
    let words = normalized_words(transcript);
    let rest: Vec<&str> = words
        .iter()
        .map(String::as_str)
        .filter(|w| !matches!(*w, "ok" | "okay" | "marcus" | "please" | "just" | "no" | "hey" | "uh" | "um"))
        .collect();
    matches!(
        rest.join(" ").as_str(),
        "stop" | "stop stop" | "stop talking" | "wait" | "wait wait" | "hold on" | "shut up"
            | "be quiet" | "quiet" | "enough" | "never mind" | "nevermind" | "cancel" | "cancel that"
    )
}

/// "OK Google, turn off the TV" is meant for another device in the room.
pub(crate) fn is_for_another_assistant(transcript: &str) -> bool {
    let words = normalized_words(transcript);
    let first_two = words.iter().take(2).map(String::as_str).collect::<Vec<_>>();
    matches!(
        first_two.as_slice(),
        ["ok" | "okay" | "hey" | "hi", "google" | "siri" | "alexa" | "gemini"]
            | ["alexa" | "siri" | "google", ..]
    )
}

/// An utterance that likely stopped mid-sentence.
pub(crate) fn looks_incomplete(transcript: &str) -> bool {
    let trimmed = transcript.trim_end();
    if trimmed.ends_with(',') || trimmed.ends_with("...") || trimmed.ends_with('-') {
        return true;
    }
    if trimmed.ends_with('?') || trimmed.ends_with('!') {
        return false;
    }
    let Some(last) = normalized_words(trimmed).pop() else {
        return false;
    };
    // Parakeet often closes a fragment with a period, so only conjunctions and
    // articles count as unfinished after one.
    if trimmed.ends_with('.') {
        return matches!(
            last.as_str(),
            "and" | "but" | "so" | "or" | "because" | "the" | "a" | "an" | "to" | "of" | "my" | "your"
        );
    }
    matches!(
        last.as_str(),
        "and" | "but" | "so" | "or" | "because" | "the" | "a" | "an" | "to" | "of" | "for"
            | "with" | "my" | "your" | "can" | "could" | "would" | "i" | "i'm" | "is" | "are"
            | "if" | "then" | "that" | "like" | "um" | "uh" | "in" | "on" | "at" | "about"
            | "what" | "which" | "please"
    )
}

/// Eager first-clause splitter to minimize time-to-first-audio (TTFA).
/// Splits on sentence-ending punctuation (>= 8 bytes) or clause punctuation
/// (`,`, `;`, `:`) once at least 18 bytes have accumulated.
fn take_first_clause(buf: &mut String) -> Option<String> {
    let split = {
        let bytes = buf.as_bytes();
        let mut found = None;
        for i in 0..bytes.len() {
            let b = bytes[i];
            let is_sentence = matches!(b, b'.' | b'!' | b'?' | b'\n') && i >= 8;
            let is_clause = matches!(b, b',' | b';' | b':') && i >= 18;
            if is_sentence || is_clause {
                let is_end = i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace();
                if is_end {
                    let drain_to = if i + 1 < bytes.len() { i + 2 } else { i + 1 };
                    found = Some((i, drain_to.min(bytes.len())));
                    break;
                }
            }
        }
        found
    };
    let (end_idx, drain_to) = split?;
    let clause = buf[..=end_idx].trim().to_string();
    buf.drain(..drain_to);
    if clause.is_empty() {
        None
    } else {
        Some(clause)
    }
}

fn take_complete_sentence(buf: &mut String) -> Option<String> {
    // Split on sentence-ending punctuation followed by whitespace, when >= 12 chars.
    let split = {
        let bytes = buf.as_bytes();
        let mut found = None;
        for i in 0..bytes.len() {
            let b = bytes[i];
            if (b == b'.' || b == b'!' || b == b'?' || b == b'\n') && i >= 12 {
                let is_end = i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace();
                if is_end {
                    let drain_to = if i + 1 < bytes.len() { i + 2 } else { i + 1 };
                    found = Some((i, drain_to.min(bytes.len())));
                    break;
                }
            }
        }
        found
    };
    let (end_idx, drain_to) = split?;
    let sentence = buf[..=end_idx].trim().to_string();
    buf.drain(..drain_to);
    if sentence.is_empty() {
        None
    } else {
        Some(sentence)
    }
}

/// Filter out pure non-lexical noise/filler STT outputs ("uh", "uh huh", "mm hmm",
/// "ha ha ha") so stray mic noise doesn't trigger phantom LLM turns.
pub(crate) fn is_non_lexical_filler(transcript: &str) -> bool {
    let normalized: String = transcript
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    let tokens: Vec<&str> = normalized.split_whitespace().collect();
    if tokens.is_empty() {
        return true;
    }
    if tokens.len() > 4 {
        return false;
    }
    tokens.iter().all(|tok| {
        matches!(
            *tok,
            "uh" | "uhh"
                | "um"
                | "umm"
                | "hmm"
                | "hm"
                | "mm"
                | "mmm"
                | "mhm"
                | "huh"
                | "ah"
                | "eh"
                | "oh"
                | "ha"
                | "haha"
        )
    })
}

/// Detect when two streamed chunks concatenate sentence-ending punctuation
/// directly against the next sentence's first letter without whitespace.
fn needs_inter_chunk_space(prev: &str, next: &str) -> bool {
    let Some(last) = prev.chars().last() else {
        return false;
    };
    let Some(first) = next.chars().next() else {
        return false;
    };
    matches!(last, '.' | '!' | '?') && first.is_uppercase()
}

/// Strip emojis, markdown tables, code fences, links, and formatting before TTS.
pub(crate) fn sanitize_tts_text(raw: &str) -> String {
    crate::sanitize_for_speech(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_non_lexical_fillers_but_keeps_real_words() {
        assert!(is_non_lexical_filler("Uh"));
        assert!(is_non_lexical_filler("Uh huh"));
        assert!(is_non_lexical_filler("Mm-hmm."));
        assert!(is_non_lexical_filler("Mm hmm"));
        assert!(is_non_lexical_filler("hmm hmm"));
        assert!(is_non_lexical_filler("Ha ha"));
        assert!(is_non_lexical_filler("ha ha ha"));
        assert!(is_non_lexical_filler("..."));
        assert!(!is_non_lexical_filler("Stop."));
        assert!(!is_non_lexical_filler("No."));
        assert!(!is_non_lexical_filler("Yeah."));
        assert!(!is_non_lexical_filler("Hang up."));
    }

    #[test]
    fn sanitizes_emojis_tables_and_markdown_for_tts() {
        assert_eq!(sanitize_tts_text("Hey! What's up? 🦀"), "Hey! What's up?");
        assert_eq!(sanitize_tts_text("🦀"), "");
        assert_eq!(
            sanitize_tts_text("Done.\n\n*Turn stopped: reached maximum tool iterations (3).*"),
            "Done."
        );
        assert_eq!(sanitize_tts_text("Check `foo` **now**."), "Check foo now.");
        assert_eq!(
            sanitize_tts_text("Here:\n| Timer | Schedule |\n|---|---|\n| a | daily |\nDone."),
            "Here: Done."
        );
        assert_eq!(
            sanitize_tts_text("See [docs](https://example.com) now."),
            "See docs now."
        );
        // IDs were read aloud; dates and phone numbers must survive.
        assert_eq!(
            sanitize_tts_text("Started it, ID `f7ca6294-1a2b-4c3d` on 2026-12-10, call 6135550142."),
            "Started it, ID on 2026-12-10, call 6135550142."
        );
    }

    #[test]
    fn classifies_backchannels_presence_checks_and_unfinished_speech() {
        // Utterances from real sessions that used to get a full agent reply.
        for ack in ["Yeah.", "Okay.", "Yeah, yeah.", "Got it.", "Oh, okay.", "Right."] {
            assert!(is_backchannel(ack), "{ack}");
        }
        for request in ["No.", "Stop.", "Yes, hang up.", "Yeah, open the browser.", "So.", "Thanks."] {
            assert!(!is_backchannel(request), "{request}");
        }

        for check in ["Hello?", "Are you there?", "Hello, are you there? Can you hear me", "Hey Marcus.", "Are you still there?"] {
            assert!(is_presence_check(check), "{check}");
        }
        for request in ["Hey Marcus, open the browser.", "Are you there yet with the build?", "Can you hear the music?"] {
            assert!(!is_presence_check(request), "{request}");
        }

        for other in ["Okay, Google, turn off the T V.", "Hey Google, play music.", "Alexa, lights off."] {
            assert!(is_for_another_assistant(other), "{other}");
        }
        for mine in ["Okay, open Google Chrome.", "Can you google the weather?", "Hey Marcus, ask Google."] {
            assert!(!is_for_another_assistant(mine), "{mine}");
        }

        for stop in ["Stop.", "Okay, stop talking.", "Wait.", "Never mind.", "Marcus, be quiet.", "Okay, okay. Uh stop stop."] {
            assert!(is_stop_command(stop), "{stop}");
        }
        for request in ["Wait, stop, tell me the time in Tokyo.", "Stop the music.", "Don't stop."] {
            assert!(!is_stop_command(request), "{request}");
        }

        for cut in ["Yeah. Can can I", "So I live here in this city and", "Open the,", "Can you call my"] {
            assert!(looks_incomplete(cut), "{cut}");
        }
        for done in ["Can you call my iPhone?", "Open the browser.", "What time is it", "Tell me what the capital is?", "That is it."] {
            assert!(!looks_incomplete(done), "{done}");
        }
    }

    #[test]
    fn inserts_missing_space_between_concatenated_sentences() {
        assert!(needs_inter_chunk_space("that got you?", "You're right"));
        assert!(!needs_inter_chunk_space("that got you? ", "You're right"));
        assert!(!needs_inter_chunk_space("example.", "com"));
    }

    #[test]
    fn first_clause_flushes_on_comma_or_short_sentence() {
        let mut s = "Switching to workspace two, and opening your terminal.".to_string();
        assert_eq!(
            take_first_clause(&mut s).as_deref(),
            Some("Switching to workspace two,")
        );
        assert_eq!(s, "and opening your terminal.");
        assert_eq!(
            take_complete_sentence(&mut s).as_deref(),
            Some("and opening your terminal.")
        );
        let mut short = "Hi, wait for more".to_string();
        assert_eq!(take_first_clause(&mut short), None);
    }
}
