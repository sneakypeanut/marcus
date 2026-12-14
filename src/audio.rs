use crate::config::Config;
use anyhow::{Context, Result, anyhow, bail};
use fs2::FileExt;
use serde_json::json;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command as TokioCommand};
use tokio::sync::{Mutex, watch};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareDevices {
    pub sink: String,
    pub source: String,
}

pub struct CallLockGuard {
    file: File,
}

impl CallLockGuard {
    pub fn try_acquire(path: &Path) -> Result<Option<Self>> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create lock directory {}", parent.display()))?;
        }
        let file = open_lock_file(path)?;
        match FileExt::try_lock_exclusive(&file) {
            Ok(()) => Ok(Some(Self { file })),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(error).with_context(|| format!("failed to lock {}", path.display())),
        }
    }
}

impl Drop for CallLockGuard {
    fn drop(&mut self) {
        if let Err(error) = FileExt::unlock(&self.file) {
            tracing::warn!(%error, "failed to release voice call lock");
        }
    }
}

pub fn is_call_locked(path: &Path) -> Result<bool> {
    let file = open_lock_file(path)?;
    match FileExt::try_lock_exclusive(&file) {
        Ok(()) => {
            FileExt::unlock(&file)
                .with_context(|| format!("failed to release probe lock {}", path.display()))?;
            Ok(false)
        }
        Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(true),
        Err(error) => Err(error).with_context(|| format!("failed to probe {}", path.display())),
    }
}

fn open_lock_file(path: &Path) -> Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create lock directory {}", parent.display()))?;
    }
    OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("failed to open call lock {}", path.display()))
}

pub fn resolve_hardware_devices(cfg: &Config) -> Result<HardwareDevices> {
    let locked = is_call_locked(&cfg.call_lock_path())?;
    resolve_hardware_devices_with_saved(cfg, locked)
}

pub fn resolve_hardware_devices_with_saved(
    cfg: &Config,
    prefer_saved_defaults: bool,
) -> Result<HardwareDevices> {
    let sinks = pactl_names("sinks")?;
    let sources = pactl_names("sources")?;
    let saved = if prefer_saved_defaults {
        read_saved_defaults(&cfg.saved_defaults_path())
    } else {
        None
    };

    let sink = resolve_device(
        saved.as_ref().map(|devices| devices.0.as_str()),
        "get-default-sink",
        &sinks,
        &cfg.audio.exclude_prefixes,
        false,
    )?;
    let source = resolve_device(
        saved.as_ref().map(|devices| devices.1.as_str()),
        "get-default-source",
        &sources,
        &cfg.audio.exclude_prefixes,
        true,
    )?;

    Ok(HardwareDevices { sink, source })
}

fn read_saved_defaults(path: &Path) -> Option<(String, String)> {
    let contents = std::fs::read_to_string(path).ok()?;
    let mut lines = contents.lines().map(str::trim);
    let sink = lines.next()?.to_owned();
    let source = lines.next()?.to_owned();
    Some((sink, source))
}

fn resolve_device(
    saved: Option<&str>,
    default_command: &str,
    devices: &[String],
    excluded_prefixes: &[String],
    is_source: bool,
) -> Result<String> {
    if let Some(name) =
        saved.filter(|name| is_usable_device(name, devices, excluded_prefixes, is_source))
    {
        return Ok(name.to_owned());
    }

    let default = pactl_output(&[default_command]).with_context(|| {
        format!("failed to resolve default PipeWire device ({default_command})")
    })?;
    if is_usable_device(default.trim(), devices, excluded_prefixes, is_source) {
        return Ok(default.trim().to_owned());
    }

    devices
        .iter()
        .find(|name| is_usable_device(name, devices, excluded_prefixes, is_source))
        .cloned()
        .ok_or_else(|| {
            anyhow!(
                "no usable hardware {} found",
                if is_source { "source" } else { "sink" }
            )
        })
}

fn is_usable_device(
    name: &str,
    devices: &[String],
    excluded_prefixes: &[String],
    is_source: bool,
) -> bool {
    devices.iter().any(|device| device == name)
        && !excluded_prefixes
            .iter()
            .any(|prefix| name.starts_with(prefix))
        && !(is_source && name.ends_with(".monitor"))
        // Our own echo-cancel devices are never hardware, even if one was
        // left as the default.
        && !name.starts_with("zeroclaw_voice_")
}

fn pactl_names(kind: &str) -> Result<Vec<String>> {
    let output = pactl_output(&["list", "short", kind])?;
    Ok(output
        .lines()
        .filter_map(|line| line.split_whitespace().nth(1).map(str::to_owned))
        .collect())
}

fn pactl_output(args: &[&str]) -> Result<String> {
    let output = Command::new("pactl")
        .args(args)
        .output()
        .with_context(|| format!("failed to run pactl {}", args.join(" ")))?;
    if !output.status.success() {
        bail!(
            "pactl {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    String::from_utf8(output.stdout).context("pactl returned non-UTF-8 output")
}

pub struct AecGuard {
    module_id: Option<u32>,
    sink: String,
    source: String,
    /// The hardware sink that was the default before the call, when the call
    /// made the echo-cancel sink the default.
    restore_default_sink: Option<String>,
}

static AEC_SEQ: AtomicU64 = AtomicU64::new(1);

/// Unload any orphaned `zeroclaw_voice_aec_sink_*` PipeWire modules left behind
/// by previous daemon restarts or crashes.
pub fn cleanup_stale_aec_modules() {
    let Ok(out) = Command::new("pactl")
        .args(["list", "short", "modules"])
        .output()
    else {
        return;
    };
    let my_pid = std::process::id();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let Some(id_str) = line.split_whitespace().next() else {
            continue;
        };
        if !line.contains("module-echo-cancel") || !line.contains("zeroclaw_voice_aec_sink_") {
            continue;
        }
        // Extract PID from `zeroclaw_voice_aec_sink_<pid>_<seq>` and skip if that
        // process is still alive (including ourselves).
        let alive = line
            .split("zeroclaw_voice_aec_sink_")
            .nth(1)
            .and_then(|rest| rest.split('_').next())
            .and_then(|pid_s| pid_s.parse::<u32>().ok())
            .is_some_and(|pid| pid == my_pid || std::path::Path::new(&format!("/proc/{pid}")).exists());
        if !alive {
            let _ = Command::new("pactl").args(["unload-module", id_str]).output();
        }
    }
}

impl AecGuard {
    pub fn load(cfg: &Config, hardware: &HardwareDevices) -> Result<Self> {
        cleanup_stale_aec_modules();
        if !cfg.audio.echo_cancel {
            return Ok(Self {
                module_id: None,
                sink: hardware.sink.clone(),
                source: hardware.source.clone(),
                restore_default_sink: None,
            });
        }

        let suffix = format!(
            "{}_{}",
            std::process::id(),
            AEC_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let sink = format!("zeroclaw_voice_aec_sink_{suffix}");
        let source = format!("zeroclaw_voice_aec_source_{suffix}");
        let output = Command::new("pactl")
            .args([
                "load-module",
                "module-echo-cancel",
                &format!("sink_name={sink}"),
                &format!("source_name={source}"),
                &format!("sink_master={}", hardware.sink),
                &format!("source_master={}", hardware.source),
                "aec_method=webrtc",
            ])
            .output()
            .context("failed to load PipeWire WebRTC echo-cancel module")?;
        if !output.status.success() {
            bail!(
                "failed to load PipeWire WebRTC echo-cancel module: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        let module_id = parse_module_id(&String::from_utf8_lossy(&output.stdout))?;

        let mut guard = Self {
            module_id: Some(module_id),
            sink: sink.clone(),
            source: source.clone(),
            restore_default_sink: None,
        };
        let ready = (0..10).any(|_| {
            let sinks = pactl_names("sinks");
            let sources = pactl_names("sources");
            let found = matches!((sinks, sources), (Ok(sinks), Ok(sources))
                if sinks.iter().any(|name| name == &sink)
                    && sources.iter().any(|name| name == &source));
            if !found {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            found
        });
        if !ready {
            bail!("PipeWire did not expose the echo-cancel devices after loading the module");
        }
        // Echo cancellation only removes what plays through its sink. Send the
        // rest of the desktop's audio (a video, music) through it for the call,
        // so that sound is not heard as speech.
        let default = pactl_output(&["get-default-sink"]).unwrap_or_default();
        if default.trim() == hardware.sink {
            if pactl_output(&["set-default-sink", &sink]).is_ok() {
                guard.restore_default_sink = Some(hardware.sink.clone());
            }
            move_sink_inputs(&hardware.sink, &sink);
        }
        Ok(guard)
    }

    pub fn sink(&self) -> &str {
        &self.sink
    }

    pub fn source(&self) -> &str {
        &self.source
    }
}

impl Drop for AecGuard {
    fn drop(&mut self) {
        let Some(module_id) = self.module_id else {
            return;
        };
        if let Some(hardware) = self.restore_default_sink.take() {
            if pactl_output(&["get-default-sink"]).is_ok_and(|d| d.trim() == self.sink) {
                let _ = pactl_output(&["set-default-sink", &hardware]);
            }
            move_sink_inputs(&self.sink, &hardware);
        }
        match Command::new("pactl")
            .args(["unload-module", &module_id.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            Ok(status) if status.success() => {}
            Ok(status) => {
                tracing::warn!(%module_id, %status, "failed to unload echo-cancel module")
            }
            Err(error) => tracing::warn!(%module_id, %error, "failed to unload echo-cancel module"),
        }
    }
}

/// Move every playback stream on sink `from` to sink `to`.
fn move_sink_inputs(from: &str, to: &str) {
    let Ok(sinks) = pactl_output(&["list", "short", "sinks"]) else {
        return;
    };
    let Some(from_index) = sinks.lines().find_map(|line| {
        let mut cols = line.split_whitespace();
        let index = cols.next()?;
        (cols.next()? == from).then(|| index.to_owned())
    }) else {
        return;
    };
    let Ok(inputs) = pactl_output(&["list", "short", "sink-inputs"]) else {
        return;
    };
    for line in inputs.lines() {
        let mut cols = line.split_whitespace();
        if let (Some(id), Some(sink)) = (cols.next(), cols.next())
            && sink == from_index
        {
            let _ = pactl_output(&["move-sink-input", id, to]);
        }
    }
}

fn parse_module_id(output: &str) -> Result<u32> {
    output
        .trim()
        .parse()
        .with_context(|| format!("invalid module ID returned by pactl: {output:?}"))
}

pub struct TtsSpeaker {
    cfg: Config,
    client: reqwest::Client,
    active_child: Mutex<Option<(u64, Child)>>,
    serial: Mutex<()>,
    cancel_epoch: AtomicU64,
    cancel_tx: watch::Sender<u64>,
}

impl TtsSpeaker {
    pub fn new(cfg: Config) -> Self {
        let (cancel_tx, _) = watch::channel(0);
        Self {
            cfg,
            client: reqwest::Client::new(),
            active_child: Mutex::new(None),
            serial: Mutex::new(()),
            cancel_epoch: AtomicU64::new(0),
            cancel_tx,
        }
    }

    pub async fn speak(&self, text: &str, sink: &str) -> Result<()> {
        let epoch = self.cancel_epoch.load(Ordering::SeqCst);
        let _serial = self.serial.lock().await;
        if self.cancel_epoch.load(Ordering::SeqCst) != epoch {
            return Ok(());
        }
        let mut cancel_rx = self.cancel_tx.subscribe();
        if self.cancel_epoch.load(Ordering::SeqCst) != epoch {
            return Ok(());
        }
        let request = self
            .client
            .post(&self.cfg.realtime.tts_url)
            .json(&json!({
                "model": self.cfg.realtime.tts_model,
                "input": text,
                "voice": self.cfg.realtime.tts_voice,
                "response_format": "pcm"
            }))
            .send();

        let mut response = tokio::select! {
            result = request => result.context("TTS request failed")?.error_for_status()
                .context("TTS service returned an error")?,
            _ = wait_for_cancel(&mut cancel_rx, epoch) => return Ok(()),
        };

        if self.cancel_epoch.load(Ordering::SeqCst) != epoch {
            return Ok(());
        }

        let mut child = TokioCommand::new("pacat")
            .args([
                "--client-name=zeroclaw-voice-speak",
                &format!("--device={sink}"),
                "--format=s16le",
                &format!("--rate={}", self.cfg.realtime.sample_rate),
                &format!("--channels={}", self.cfg.realtime.channels),
                "--latency-msec=20",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .context("failed to start TTS audio playback (pacat)")?;
        let Some(mut stdin) = child.stdin.take() else {
            bail!("pacat did not provide a stdin pipe");
        };
        {
            let mut active = self.active_child.lock().await;
            *active = Some((epoch, child));
        }

        let playback_result = async {
            loop {
                let chunk = tokio::select! {
                    result = response.chunk() => result.context("failed reading TTS audio")?,
                    _ = wait_for_cancel(&mut cancel_rx, epoch) => return Ok(()),
                };
                let Some(chunk) = chunk else {
                    break;
                };
                crate::avatar_telemetry::queue_tts_pcm16(
                    &chunk,
                    self.cfg.realtime.sample_rate,
                    self.cfg.realtime.channels,
                );
                tokio::select! {
                    result = stdin.write_all(&chunk) => result.context("failed writing TTS audio to pacat")?,
                    _ = wait_for_cancel(&mut cancel_rx, epoch) => return Ok(()),
                }
            }
            Ok(())
        }
        .await;

        drop(stdin);
        let mut child = {
            let mut active = self.active_child.lock().await;
            match active.take() {
                Some((active_epoch, child)) if active_epoch == epoch => Some(child),
                Some(other) => {
                    *active = Some(other);
                    None
                }
                None => None,
            }
        };

        if let Some(child) = child.as_mut() {
            if playback_result.is_err() || self.cancel_epoch.load(Ordering::SeqCst) != epoch {
                let _ = child.kill().await;
            }
            let status = child.wait().await.context("failed waiting for pacat")?;
            if playback_result.is_ok()
                && self.cancel_epoch.load(Ordering::SeqCst) == epoch
                && !status.success()
            {
                bail!("TTS playback exited unsuccessfully: {status}");
            }
        }
        playback_result
    }

    pub async fn cancel_speech(&self) {
        crate::avatar_telemetry::flush_tts();
        let epoch = self.cancel_epoch.fetch_add(1, Ordering::SeqCst) + 1;
        self.cancel_tx.send_replace(epoch);
        let mut active = self.active_child.lock().await;
        if let Some((_, mut child)) = active.take() {
            if let Err(error) = child.kill().await {
                tracing::debug!(%error, "TTS process was already stopped");
            }
            let _ = child.wait().await;
        }
    }
}

async fn wait_for_cancel(receiver: &mut watch::Receiver<u64>, epoch: u64) {
    loop {
        if *receiver.borrow() != epoch {
            return;
        }
        if receiver.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn call_lock_uses_flock_and_releases_on_drop() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("call.lock");
        assert!(!is_call_locked(&path).unwrap());

        let guard = CallLockGuard::try_acquire(&path).unwrap().unwrap();
        assert!(is_call_locked(&path).unwrap());
        assert!(CallLockGuard::try_acquire(&path).unwrap().is_none());
        drop(guard);
        assert!(!is_call_locked(&path).unwrap());
    }

    #[test]
    fn resolver_skips_excluded_devices_and_monitors() {
        let devices = vec![
            "zc_local".to_owned(),
            "alsa_output.card0".to_owned(),
            "zc_remote.monitor".to_owned(),
            "alsa_input.card1".to_owned(),
            "alsa_output.card0.monitor".to_owned(),
        ];
        let excluded = vec!["zc_".to_owned()];
        assert!(is_usable_device(
            "alsa_output.card0",
            &devices,
            &excluded,
            false
        ));
        assert!(is_usable_device(
            "alsa_input.card1",
            &devices,
            &excluded,
            true
        ));
        assert!(!is_usable_device("zc_local", &devices, &excluded, false));
        assert!(!is_usable_device(
            "alsa_output.card0.monitor",
            &devices,
            &excluded,
            true
        ));
        assert!(!is_usable_device(
            "zc_local.monitor",
            &devices,
            &excluded,
            true
        ));
    }

    #[test]
    fn parses_pactl_echo_module_id() {
        assert_eq!(parse_module_id("42\n").unwrap(), 42);
        assert!(parse_module_id("not-loaded\n").is_err());
    }
}
