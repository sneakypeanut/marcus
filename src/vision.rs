//! Pure-Rust local vision commands (`see-screen` and `see-cam`) backed by the
//! local `marcus-vision` (`llama-server` Qwen3-VL-8B-Instruct) OpenAI endpoint.

use crate::coder::detect_hyprland_signature;
use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

const DEFAULT_VISION_URL: &str = "http://127.0.0.1:8085/v1/chat/completions";
const DEFAULT_CAM_DEV: &str = "/dev/video0";

fn vision_url() -> String {
    std::env::var("MARCUS_VISION_URL").unwrap_or_else(|_| DEFAULT_VISION_URL.to_string())
}

fn cam_device() -> String {
    std::env::var("MARCUS_CAM_DEV").unwrap_or_else(|_| DEFAULT_CAM_DEV.to_string())
}

fn desktop_env() -> Vec<(String, String)> {
    let mut envs = Vec::new();
    let rt = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/run/user/1000".to_string());
    envs.push(("XDG_RUNTIME_DIR".to_string(), rt));
    let wayland = std::env::var("WAYLAND_DISPLAY").unwrap_or_else(|_| "wayland-1".to_string());
    envs.push(("WAYLAND_DISPLAY".to_string(), wayland));
    if let Some(sig) = detect_hyprland_signature() {
        envs.push(("HYPRLAND_INSTANCE_SIGNATURE".to_string(), sig));
    }
    envs
}

fn temp_file(prefix: &str, ext: &str) -> PathBuf {
    std::env::temp_dir().join(format!("{prefix}-{}.{ext}", uuid::Uuid::new_v4()))
}

struct TempCleanup(PathBuf);
impl Drop for TempCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Capture the focused Hyprland window (default), a specific monitor, or the
/// full desktop via `grim`, downscale to `<= 1280px` wide JPEG, and query the
/// local Qwen3-VL-8B vision server.
pub async fn see_screen(full: bool, monitor: Option<&str>, question: &str) -> Result<String> {
    let envs = desktop_env();
    let raw_png = temp_file("marcus-screen", "png");
    let out_jpg = temp_file("marcus-screen", "jpg");
    let _clean_png = TempCleanup(raw_png.clone());
    let _clean_jpg = TempCleanup(out_jpg.clone());

    let mut ctx_note = String::new();
    let mut grim = Command::new("grim");
    for (k, v) in &envs {
        grim.env(k, v);
    }

    if let Some(mon) = monitor {
        grim.args(["-o", mon]);
        ctx_note = format!("Monitor: {mon}.");
    } else if !full {
        let mut hcmd = Command::new("hyprctl");
        hcmd.args(["activewindow", "-j"]);
        for (k, v) in &envs {
            hcmd.env(k, v);
        }
        if let Ok(out) = hcmd.output()
            && out.status.success()
            && let Ok(val) = serde_json::from_slice::<Value>(&out.stdout)
        {
            let at = val.get("at").and_then(Value::as_array);
            let sz = val.get("size").and_then(Value::as_array);
            if let (Some(at), Some(sz)) = (at, sz)
                && at.len() == 2
                && sz.len() == 2
            {
                let x = at[0].as_i64().unwrap_or(0);
                let y = at[1].as_i64().unwrap_or(0);
                let w = sz[0].as_i64().unwrap_or(0);
                let h = sz[1].as_i64().unwrap_or(0);
                if w > 40 && h > 40 {
                    grim.args(["-g", &format!("{x},{y} {w}x{h}")]);
                    let title = val.get("title").and_then(Value::as_str).unwrap_or("");
                    let cls = val.get("class").and_then(Value::as_str).unwrap_or("");
                    ctx_note = format!("Active window: {title} ({cls}), {w}x{h}.");
                }
            }
        }
    }

    let status = grim
        .arg(&raw_png)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .context("failed to run grim")?;
    if !status.success() {
        bail!("grim screenshot capture failed ({status})");
    }

    let ff_status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-i",
            &raw_png.to_string_lossy(),
            "-vf",
            "scale='min(1280,iw)':-2",
            "-q:v",
            "4",
            &out_jpg.to_string_lossy(),
        ])
        .status()
        .context("failed to run ffmpeg for screenshot resize")?;
    if !ff_status.success() {
        bail!("ffmpeg screenshot encode failed ({ff_status})");
    }

    let q = if question.trim().is_empty() {
        "Describe concisely what is currently shown on screen, including key visible text, apps, and state."
    } else {
        question.trim()
    };
    let prompt = if ctx_note.is_empty() {
        q.to_string()
    } else {
        format!("{ctx_note}\n{q}")
    };

    query_vlm(&out_jpg, &prompt).await
}

/// Grab a single webcam frame from `/dev/video0` (skipping initial auto-exposure
/// warmup frames) and query the local Qwen3-VL-8B vision server.
pub async fn see_cam(question: &str) -> Result<String> {
    let dev = cam_device();
    let out_jpg = temp_file("marcus-cam", "jpg");
    let _clean_jpg = TempCleanup(out_jpg.clone());

    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "v4l2",
            "-i",
            &dev,
            "-vf",
            "select=gte(n\\,8),scale='min(1280,iw)':-2",
            "-frames:v",
            "1",
            "-q:v",
            "4",
            &out_jpg.to_string_lossy(),
        ])
        .status()
        .with_context(|| format!("failed to capture webcam frame from {dev}"))?;
    if !status.success() {
        bail!("ffmpeg webcam capture failed ({status})");
    }

    let q = if question.trim().is_empty() {
        "Describe concisely what you see through the webcam."
    } else {
        question.trim()
    };
    query_vlm(&out_jpg, q).await
}

/// Capture the full screen (or specified monitor) and ask local Qwen3-VL-8B to locate
/// a UI element or target on screen, returning normalized `(x, y)` in `0.0..1.0` and a short label.
pub async fn locate_on_screen(
    target: &str,
    monitor: Option<&str>,
) -> Result<(f32, f32, String)> {
    let target = target.trim();
    if target.is_empty() {
        bail!("point-at requires a description of what to locate on screen");
    }
    let envs = desktop_env();
    let raw_png = temp_file("marcus-locate", "png");
    let out_jpg = temp_file("marcus-locate", "jpg");
    let _clean_png = TempCleanup(raw_png.clone());
    let _clean_jpg = TempCleanup(out_jpg.clone());

    let mut grim = Command::new("grim");
    for (k, v) in &envs {
        grim.env(k, v);
    }
    let resolved_mon = monitor
        .map(str::to_string)
        .or_else(detect_avatar_monitor);
    if let Some(ref mon) = resolved_mon {
        grim.args(["-o", mon]);
    }
    let status = grim
        .arg(&raw_png)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .context("failed to run grim")?;
    if !status.success() {
        bail!("grim screenshot capture failed ({status})");
    }

    let ff_status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-i",
            &raw_png.to_string_lossy(),
            "-vf",
            "scale='min(1280,iw)':-2",
            "-q:v",
            "4",
            &out_jpg.to_string_lossy(),
        ])
        .status()
        .context("failed to run ffmpeg for locate screenshot resize")?;
    if !ff_status.success() {
        bail!("ffmpeg screenshot encode failed ({ff_status})");
    }

    let prompt = format!(
        "Locate the exact center on screen of: {target}.\n\
         Respond with ONLY a single-line JSON object and no markdown or explanation:\n\
         {{\"x\": <integer 0 to 1000 from left edge>, \"y\": <integer 0 to 1000 from top edge>, \"label\": \"<short 2-5 word callout>\"}}\n\
         If the element is not visible on screen, respond ONLY with {{\"error\": \"not found\"}}."
    );
    let raw = query_vlm(&out_jpg, &prompt).await?;
    parse_grounding_json(&raw, target)
}

fn detect_avatar_monitor() -> Option<String> {
    let cfg_path = dirs::config_dir()?.join("optimus-avatar/config.toml");
    let raw = std::fs::read_to_string(cfg_path).ok()?;
    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("output") {
            let rest = rest.trim_start();
            if let Some(val) = rest.strip_prefix('=') {
                let name = val.trim().trim_matches('"').trim_matches('\'');
                if !name.is_empty() {
                    return Some(name.to_string());
                }
            }
        }
    }
    None
}

pub fn parse_grounding_json(raw: &str, fallback_label: &str) -> Result<(f32, f32, String)> {
    let start = raw
        .find('{')
        .with_context(|| format!("vision grounding did not return JSON: {raw}"))?;
    let end = raw
        .rfind('}')
        .with_context(|| format!("vision grounding JSON incomplete: {raw}"))?;
    let val: Value = serde_json::from_str(&raw[start..=end])
        .with_context(|| format!("failed to parse vision grounding JSON: {raw}"))?;
    if let Some(err) = val.get("error").and_then(Value::as_str) {
        bail!("element not located on screen: {err}");
    }
    let x_raw = val
        .get("x")
        .and_then(Value::as_f64)
        .with_context(|| format!("missing numeric x in grounding JSON: {raw}"))? as f32;
    let y_raw = val
        .get("y")
        .and_then(Value::as_f64)
        .with_context(|| format!("missing numeric y in grounding JSON: {raw}"))? as f32;
    let nx = if x_raw > 1.0 { x_raw / 1000.0 } else { x_raw }.clamp(0.01, 0.99);
    let ny = if y_raw > 1.0 { y_raw / 1000.0 } else { y_raw }.clamp(0.01, 0.99);
    let label = val
        .get("label")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_label)
        .to_string();
    Ok((nx, ny, label))
}

async fn query_vlm(img_path: &Path, prompt: &str) -> Result<String> {
    let bytes = std::fs::read(img_path)
        .with_context(|| format!("failed to read captured image {}", img_path.display()))?;
    let b64 = B64.encode(bytes);
    let payload = json!({
        "model": "qwen3-vl-8b",
        "max_tokens": 320,
        "temperature": 0.2,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": format!("data:image/jpeg;base64,{b64}") } },
                { "type": "text", "text": prompt }
            ]
        }]
    });

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()?;
    let url = vision_url();
    let resp = client
        .post(&url)
        .json(&payload)
        .send()
        .await
        .with_context(|| format!("failed to reach local vision server at {url}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("vision server returned HTTP {code}: {body}");
    }
    let data: Value = resp.json().await.context("invalid JSON from vision server")?;
    let text = data
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    Ok(text)
}

/// Parse multicall `see-screen` argv (`[--full] [--monitor NAME] [question...]`).
pub fn parse_see_screen_args(args: &[String]) -> (bool, Option<String>, String) {
    let mut full = false;
    let mut monitor = None;
    let mut parts = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--full" => full = true,
            "--monitor" if i + 1 < args.len() => {
                monitor = Some(args[i + 1].clone());
                i += 1;
            }
            other => parts.push(other.to_string()),
        }
        i += 1;
    }
    (full, monitor, parts.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_see_screen_flags_and_prompt() {
        let args: Vec<String> = vec!["--full", "what", "is", "open?"]
            .into_iter()
            .map(String::from)
            .collect();
        let (full, mon, q) = parse_see_screen_args(&args);
        assert!(full);
        assert!(mon.is_none());
        assert_eq!(q, "what is open?");

        let args2: Vec<String> = vec!["--monitor", "DP-1", "read", "title"]
            .into_iter()
            .map(String::from)
            .collect();
        let (full2, mon2, q2) = parse_see_screen_args(&args2);
        assert!(!full2);
        assert_eq!(mon2.as_deref(), Some("DP-1"));
        assert_eq!(q2, "read title");
    }

    #[test]
    fn parses_grounding_json_with_fences_and_normalization() {
        let (x, y, label) = parse_grounding_json(
            "```json\n{\"x\": 750, \"y\": 250, \"label\": \"Click Save\"}\n```",
            "Save",
        )
        .unwrap();
        assert!((x - 0.75).abs() < 1e-4);
        assert!((y - 0.25).abs() < 1e-4);
        assert_eq!(label, "Click Save");

        assert!(parse_grounding_json("{\"error\":\"not found\"}", "Save").is_err());
    }
}
