//! HTTP OpenAI TTS server (`:8766`) and OpenAI Realtime WebSocket server (`:8765`).

use crate::speaker::pcm16le_to_f32;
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
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokio::sync::{Semaphore, mpsc};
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
    let mut active_cancel: Option<Arc<AtomicBool>> = None;
    let mut active_turn: Option<tokio::task::JoinHandle<()>> = None;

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
                                    // Cancel any active TTS/LLM response immediately (barge-in).
                                    if let Some(cancel) = active_cancel.take() {
                                        cancel.store(true, Ordering::Relaxed);
                                    }
                                    let _ = out_tx
                                        .send(json!({"type": "input_audio_buffer.speech_started"}).to_string())
                                        .await;
                                }
                                VadEvent::SpeechStopped(utterance) => {
                                    let _ = out_tx
                                        .send(json!({"type": "input_audio_buffer.speech_stopped"}).to_string())
                                        .await;
                                    if let Some(cancel) = active_cancel.take() {
                                        cancel.store(true, Ordering::Relaxed);
                                    }
                                    if let Some(handle) = active_turn.take() {
                                        handle.abort();
                                    }
                                    let cancel = Arc::new(AtomicBool::new(false));
                                    active_cancel = Some(Arc::clone(&cancel));
                                    let st = Arc::clone(&state);
                                    let tx = out_tx.clone();
                                    active_turn = Some(tokio::spawn(async move {
                                        if let Err(err) =
                                            run_turn(st, utterance, cancel, tx.clone()).await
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
                                    }));
                                }
                            }
                        }
                    }
                    "response.cancel" => {
                        if let Some(cancel) = active_cancel.take() {
                            cancel.store(true, Ordering::Relaxed);
                        }
                        if let Some(handle) = active_turn.take() {
                            handle.abort();
                        }
                        let _ = out_tx
                            .send(json!({"type": "response.cancelled"}).to_string())
                            .await;
                    }
                    _ => {}
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    if let Some(cancel) = active_cancel.take() {
        cancel.store(true, Ordering::Relaxed);
    }
    if let Some(handle) = active_turn.take() {
        handle.abort();
    }
    drop(out_tx);
    let _ = writer.await;
    info!("realtime WebSocket client disconnected");
}

async fn run_turn(
    state: Arc<SpeechAppState>,
    utterance: Vec<f32>,
    cancel: Arc<AtomicBool>,
    out_tx: mpsc::Sender<String>,
) -> Result<()> {
    let t_turn = Instant::now();

    // 1. STT (Parakeet TDT ONNX)
    let stt = Arc::clone(&state.stt);
    let transcript = tokio::task::spawn_blocking(move || stt.transcribe(&utterance))
        .await
        .context("STT task panicked")??;
    let transcript = transcript.trim().to_string();
    info!(
        stt_ms = t_turn.elapsed().as_millis(),
        transcript = %transcript,
        "STT completed"
    );

    if transcript.is_empty() || is_non_lexical_filler(&transcript) || cancel.load(Ordering::Relaxed) {
        if !transcript.is_empty() && is_non_lexical_filler(&transcript) {
            info!(transcript = %transcript, "ignoring non-lexical filler / noise utterance");
        }
        return Ok(());
    }

    let _ = out_tx
        .send(
            json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": transcript,
            })
            .to_string(),
        )
        .await;

    let _ = out_tx
        .send(json!({"type": "response.created"}).to_string())
        .await;

    // 2. Stream LLM SSE from ZeroClaw shim and synthesize sentence-by-sentence
    let url = format!(
        "{}/chat/completions",
        state.llm_base_url.trim_end_matches('/')
    );
    let body = json!({
        "model": state.llm_model,
        "stream": true,
        "messages": [{"role": "user", "content": transcript}],
    });

    let mut resp = state
        .http_client
        .post(&url)
        .json(&body)
        .send()
        .await
        .with_context(|| format!("failed POST {url}"))?;

    if !resp.status().is_success() {
        anyhow::bail!("LLM shim returned HTTP {}", resp.status());
    }

    let mut sse_buf = String::new();
    let mut sentence_buf = String::new();
    let mut full_reply = String::new();
    let mut first_flushed = false;

    // Decouple LLM SSE token streaming from Qwen3-TTS synthesis so sentence N+1
    // streams from the LLM while sentence N is synthesizing (zero inter-sentence gap).
    let (tts_tx, mut tts_rx) = mpsc::channel::<String>(32);
    let tts_state = Arc::clone(&state);
    let tts_cancel = Arc::clone(&cancel);
    let tts_out = out_tx.clone();
    let tts_task = tokio::spawn(async move {
        while let Some(chunk_text) = tts_rx.recv().await {
            if tts_cancel.load(Ordering::Relaxed) {
                return Ok(false);
            }
            if !speak_sentence(&tts_state, &chunk_text, &tts_cancel, &tts_out).await? {
                return Ok(false);
            }
        }
        Ok::<bool, anyhow::Error>(true)
    });

    while let Some(chunk) = resp.chunk().await.context("LLM SSE read error")? {
        if cancel.load(Ordering::Relaxed) {
            drop(tts_tx);
            let _ = tts_task.await;
            let _ = out_tx
                .send(json!({"type": "response.cancelled"}).to_string())
                .await;
            return Ok(());
        }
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
                if tts_tx.send(clean).await.is_err() {
                    break;
                }
            }
        }
    }

    // Flush any remaining tail text into the TTS queue, then close channel and await completion.
    let tail = sanitize_tts_text(&sentence_buf);
    if !tail.is_empty() && !cancel.load(Ordering::Relaxed) {
        let _ = tts_tx.send(tail).await;
    }
    drop(tts_tx);

    let tts_completed = tts_task.await.context("TTS worker panicked")??;
    if !tts_completed || cancel.load(Ordering::Relaxed) {
        let _ = out_tx
            .send(json!({"type": "response.cancelled"}).to_string())
            .await;
        return Ok(());
    }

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

async fn speak_sentence(
    state: &Arc<SpeechAppState>,
    sentence: &str,
    cancel: &Arc<AtomicBool>,
    out_tx: &mpsc::Sender<String>,
) -> Result<bool> {
    let tts = Arc::clone(&state.tts);
    let text = sentence.to_string();
    let voice = state.default_voice.clone();
    let cancel_clone = Arc::clone(cancel);
    let tx = out_tx.clone();

    let completed = tokio::task::spawn_blocking(move || {
        tts.synthesize_streaming(&text, Some(&voice), None, &cancel_clone, |pcm16| {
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

    Ok(completed)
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
        assert_eq!(sanitize_tts_text("Check `foo` **now**."), "Check foo now.");
        assert_eq!(
            sanitize_tts_text("Here:\n| Timer | Schedule |\n|---|---|\n| a | daily |\nDone."),
            "Here: Done."
        );
        assert_eq!(
            sanitize_tts_text("See [docs](https://example.com) now."),
            "See docs now."
        );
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
