//! Priority-ordered coding-agent delegator with automatic fallback and visible
//! terminal window launch (via `hyprctl dispatch exec` + `omarchy-launch-terminal`).

use crate::config::{Config, expand_path};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

/// Build the `(program, args)` to launch a supported interactive coding agent
/// with an initial task prompt.
pub fn build_agent_command(agent: &str, prompt: &str) -> (String, Vec<String>) {
    match agent {
        "agy" => (
            "agy".to_string(),
            vec!["-i".to_string(), prompt.to_string()],
        ),
        "grok" => ("grok".to_string(), vec![prompt.to_string()]),
        "amp" => ("amp".to_string(), vec![prompt.to_string()]),
        "copilot" => (
            "copilot".to_string(),
            vec!["-i".to_string(), prompt.to_string()],
        ),
        "opencode" => (
            "opencode".to_string(),
            vec!["--prompt".to_string(), prompt.to_string()],
        ),
        other => (other.to_string(), vec![prompt.to_string()]),
    }
}

/// Filter a priority list down to agents whose binary is currently found on `PATH`.
pub fn resolve_available_agents(priority: &[String]) -> Vec<String> {
    priority
        .iter()
        .filter(|name| find_in_path(name).is_some())
        .cloned()
        .collect()
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let p = Path::new(bin);
    if p.components().count() > 1 {
        return p.exists().then(|| p.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Resolve the active `HYPRLAND_INSTANCE_SIGNATURE` from env or `$XDG_RUNTIME_DIR/hypr/`.
pub fn detect_hyprland_signature() -> Option<String> {
    if let Ok(sig) = std::env::var("HYPRLAND_INSTANCE_SIGNATURE")
        && !sig.trim().is_empty()
    {
        return Some(sig);
    }
    let rt = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/run/user/1000".to_string());
    let hypr_dir = PathBuf::from(rt).join("hypr");
    let entries = std::fs::read_dir(hypr_dir).ok()?;
    let mut best: Option<(std::time::SystemTime, String)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && path.join(".socket.sock").exists() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            if best.as_ref().is_none_or(|(t, _)| mtime > *t) {
                best = Some((mtime, name));
            }
        }
    }
    best.map(|(_, name)| name)
}

/// Validate that a desktop app name from a voice/LLM launch directive is a
/// single safe executable or `.desktop` identifier (no shell metacharacters).
pub fn validate_app_launch_name(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains(char::is_whitespace)
        || trimmed.contains('/')
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        bail!(
            "refusing unsafe app launch target {trimmed:?}; expected a single desktop app or binary name"
        );
    }
    Ok(trimmed.to_string())
}

/// Launch a validated desktop app detached via `uwsm-app`, matching Omarchy's
/// `Super + Space` app launcher (exact UWSM env, DPI scaling, `app-graphical.slice`,
/// and `.desktop` StartupWMClass window rules).
pub fn hyprctl_launch_app(app_name: &str) -> Result<()> {
    let safe = validate_app_launch_name(app_name)?;
    let target = find_desktop_entry(&safe).unwrap_or(safe);
    spawn_via_uwsm(&[target])
}

/// Spawn a command detached into Omarchy's `app-graphical.slice` via `uwsm-app --`.
pub fn spawn_via_uwsm(args: &[String]) -> Result<()> {
    let mut command = Command::new("uwsm-app");
    command
        .arg("--")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(sig) = detect_hyprland_signature() {
        command.env("HYPRLAND_INSTANCE_SIGNATURE", sig);
    }
    if std::env::var_os("WAYLAND_DISPLAY").is_none() {
        command.env("WAYLAND_DISPLAY", "wayland-1");
    }
    command
        .spawn()
        .with_context(|| format!("failed to spawn uwsm-app -- {}", args.join(" ")))?;
    Ok(())
}

/// Launch a raw command expression detached via `hyprctl dispatch exec`
/// (internal use only; external app launches must use `hyprctl_launch_app`).
pub fn hyprctl_dispatch_exec(cmd: &str) -> Result<()> {
    let trimmed = cmd.trim();
    let launch_expr = if trimmed.starts_with("uwsm-app ") {
        trimmed.to_string()
    } else {
        format!("uwsm-app -- {trimmed}")
    };

    let mut command = Command::new("hyprctl");
    command
        .args(["dispatch", "exec", &launch_expr])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(sig) = detect_hyprland_signature() {
        command.env("HYPRLAND_INSTANCE_SIGNATURE", sig);
    }
    if std::env::var_os("WAYLAND_DISPLAY").is_none() {
        command.env("WAYLAND_DISPLAY", "wayland-1");
    }
    let output = command.output().context("failed to run hyprctl")?;
    if !output.status.success() {
        let err_msg = String::from_utf8_lossy(&output.stderr);
        let out_msg = String::from_utf8_lossy(&output.stdout);
        bail!(
            "hyprctl dispatch exec failed: {} {}",
            err_msg.trim(),
            out_msg.trim()
        );
    }
    Ok(())
}

fn find_desktop_entry(cmd: &str) -> Option<String> {
    if cmd.contains(char::is_whitespace) || cmd.contains('/') {
        return None;
    }
    let filename = if cmd.ends_with(".desktop") {
        cmd.to_string()
    } else {
        format!("{cmd}.desktop")
    };
    let home = dirs::home_dir()?;
    for dir in [
        home.join(".local/share/applications"),
        PathBuf::from("/usr/local/share/applications"),
        PathBuf::from("/usr/share/applications"),
    ] {
        if dir.join(&filename).is_file() {
            return Some(filename);
        }
    }
    None
}

/// Spawn a detached visible terminal window on the user's Hyprland desktop
/// running `marcus code-runner`, which executes the priority coding
/// agents with automatic fallback.
pub fn spawn_coding_window(
    cfg: &Config,
    task_id: &str,
    prompt: &str,
    cwd: Option<&str>,
) -> Result<Vec<String>> {
    let available = resolve_available_agents(&cfg.coding_agents.priority);
    if available.is_empty() {
        bail!(
            "none of the configured coding agents ({}) are installed on PATH",
            cfg.coding_agents.priority.join(", ")
        );
    }

    let workdir = cwd
        .map(expand_path)
        .unwrap_or_else(|| expand_path(&cfg.coding_agents.default_cwd));
    let prompt_file = std::env::temp_dir().join(format!("zeroclaw-code-{task_id}.txt"));
    std::fs::write(&prompt_file, prompt)
        .with_context(|| format!("failed to write prompt file {}", prompt_file.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&prompt_file, std::fs::Permissions::from_mode(0o600));
    }

    let self_bin = std::env::current_exe().context("could not locate the marcus binary")?;

    let args = vec![
        cfg.coding_agents.terminal_cmd.clone(),
        format!("--dir={}", workdir.display()),
        "-e".to_string(),
        self_bin.to_string_lossy().into_owned(),
        "code-runner".to_string(),
        "--task-id".to_string(),
        task_id.to_string(),
        "--prompt-file".to_string(),
        prompt_file.to_string_lossy().into_owned(),
        "--cwd".to_string(),
        workdir.to_string_lossy().into_owned(),
    ];

    // Spawn directly into Omarchy's graphical slice via uwsm-app (no shell quoting issues).
    if spawn_via_uwsm(&args).is_err() {
        Command::new(&args[0])
            .args(&args[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("failed to launch coding agent terminal window")?;
    }

    Ok(available)
}

/// Runs inside the spawned visible terminal window: tries each coding agent in
/// configured priority order until one succeeds (exit 0) or runs interactively.
pub fn run_code_runner(
    cfg: &Config,
    task_id: &str,
    prompt_file: &Path,
    cwd: &Path,
) -> Result<()> {
    let prompt = std::fs::read_to_string(prompt_file)
        .with_context(|| format!("failed to read prompt file {}", prompt_file.display()))?;
    let available = resolve_available_agents(&cfg.coding_agents.priority);
    if available.is_empty() {
        bail!("no configured coding agents available on PATH");
    }

    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║  ZeroClaw Voice → Coding Agent Delegation                    ║");
    println!("║  Task: {:<54}║", &task_id[..task_id.len().min(54)]);
    println!("║  Priority: {:<50}║", available.join(" → "));
    println!("╚══════════════════════════════════════════════════════════════╝\n");
    println!("Prompt: {prompt}\n");

    let mut last_err = String::new();
    for (idx, agent) in available.iter().enumerate() {
        let (prog, args) = build_agent_command(agent, &prompt);
        println!(
            "▶ [{}/{}] Launching '{}' in {}...",
            idx + 1,
            available.len(),
            agent,
            cwd.display()
        );
        let started = Instant::now();
        let status = Command::new(&prog)
            .args(&args)
            .current_dir(cwd)
            .status();

        match status {
            Ok(s) if s.success() => {
                println!("\n✓ '{agent}' finished cleanly.");
                let _ = std::fs::remove_file(prompt_file);
                return Ok(());
            }
            Ok(s) => {
                let elapsed = started.elapsed().as_secs();
                last_err = format!("'{agent}' exited with {s} after {elapsed}s");
                if idx + 1 < available.len() {
                    println!(
                        "\n⚠ {last_err} — falling back to '{}'...\n",
                        available[idx + 1]
                    );
                }
            }
            Err(err) => {
                last_err = format!("failed to launch '{agent}': {err}");
                if idx + 1 < available.len() {
                    println!(
                        "\n⚠ {last_err} — falling back to '{}'...\n",
                        available[idx + 1]
                    );
                }
            }
        }
    }

    let _ = std::fs::remove_file(prompt_file);
    bail!("all coding agents failed (last error: {last_err})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_commands_for_all_supported_agents() {
        assert_eq!(
            build_agent_command("agy", "fix bug"),
            ("agy".to_string(), vec!["-i".to_string(), "fix bug".to_string()])
        );
        assert_eq!(
            build_agent_command("grok", "fix bug"),
            ("grok".to_string(), vec!["fix bug".to_string()])
        );
        assert_eq!(
            build_agent_command("amp", "fix bug"),
            ("amp".to_string(), vec!["fix bug".to_string()])
        );
        assert_eq!(
            build_agent_command("copilot", "fix bug"),
            ("copilot".to_string(), vec!["-i".to_string(), "fix bug".to_string()])
        );
        assert_eq!(
            build_agent_command("opencode", "fix bug"),
            (
                "opencode".to_string(),
                vec!["--prompt".to_string(), "fix bug".to_string()]
            )
        );
    }

    #[test]
    fn filters_missing_binaries_from_priority_list() {
        let list = vec![
            "definitely-not-a-real-binary-xyz".to_string(),
            "sh".to_string(),
        ];
        let found = resolve_available_agents(&list);
        assert_eq!(found, vec!["sh".to_string()]);
    }
}
