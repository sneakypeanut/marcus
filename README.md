# Marcus

**Voice, vision, and telephony daemon for [ZeroClaw](https://zeroclaw.net) on Linux / Hyprland (Omarchy). Speech and vision run on the machine. The conversational model is DeepSeek.**

Marcus is a hands-free desktop assistant: full-duplex voice calls, on-device speech-to-speech (the audio stays on the machine), on-device screen and webcam vision (`Qwen3-VL-8B`), iOS SIP calls with a live handoff to the phone, a 3D Wayland avatar with a click-through overlay, and one `marcus.service` supervisor. Local speech-to-text produces the transcript. ZeroClaw then sends that text, and the text the agent is working with, to the DeepSeek API (`deepseek-flash`). The reply comes back as text and the local TTS speaks it.

| | Speaking (Live Call) | Standby (Idle) |
| :---: | :---: | :---: |
| Wallpaper | ![Marcus speaking on the wallpaper](docs/marcus-speaking.png) | ![Marcus on standby](docs/marcus-idle.png) |
| Floating | ![Marcus floating while speaking](docs/marcus-floating-speaking.png) | ![Marcus floating on standby](docs/marcus-floating-idle.png) |

The Omarchy bar plugin is the microphone on the right of the top bar. Left-click opens the card. Right-click toggles the call.

| Bar | Card |
| :---: | :---: |
| ![Marcus in the Omarchy bar](docs/marcus-bar.png) | ![Marcus bar card](docs/marcus-bar-card.png) |

---

## What Marcus Does

- **Conversational model: DeepSeek.** ZeroClaw's answering agents call `deepseek-flash`. The transcript and the agent's working text are sent to the DeepSeek API. Audio and vision frames stay on the machine.
- **Local speech-to-speech (`zeroclaw-speech`):** Silero VAD v5 (`ort` ONNX) + NVIDIA Parakeet TDT 0.6B v3 (`ort` int8 ONNX) + Qwen3-TTS 1.7B (`libqwen.so` GGML/CUDA) — zero Python/PyTorch, ~3.5 GiB VRAM. Serves OpenAI-Realtime WebSocket (`:8765`) and HTTP TTS (`:8766`) sharing one loaded TTS model.
- **Low-Latency Full-Duplex Barge-In:** Decoupled LLM SSE → TTS `mpsc` queue with eager first-clause flushing and PipeWire WebRTC acoustic echo cancellation (`module-echo-cancel`). Marcus ducks its voice the moment you speak and stops only for a real interruption (a second of speech, or a request that isn't "yeah" or "okay"), then tells the agent what you actually heard. A pause mid-sentence continues the same turn, "are you there?" and "stop" are answered locally, and a desktop call ends after 45 quiet seconds (`[audio] idle_timeout_secs`).
- **On-device screen and webcam vision (`see-screen` / `see-cam`):** Native Rust multicall commands (symlinks to `marcus`) backed by local `Qwen3-VL-8B-Instruct` via `llama-server` (Vulkan/CUDA on `127.0.0.1:8085`). Captures the focused Hyprland window (`grim`), the full desktop (`--full`), or `/dev/video0`. The frame is read on the machine. The written answer can be included in the text sent to DeepSeek.
- **Wake Word + Owner Voiceprint Gate:** Pure-Rust DTW wake-word listener (`"Hey Marcus"`) plus WeSpeaker CAM++ ONNX speaker verification so only your voice triggers live turns.
- **iOS SIP Phone Calls + Warm Handoff:** Native Rust `pjsua` inbound/outbound SIP controller with PipeWire virtual sinks (`zc_remote` / `zc_local`). Call Marcus from your iPhone from anywhere, or say *"transfer this to my phone"* to hand off an active desktop session mid-conversation.
- **Non-Blocking Background Tasks & Live Dashboard (`:9120`):** Long-running commands, research, and coding tasks run asynchronously while you keep talking; Marcus announces concise results during quiet moments and streams live transcripts + A2UI v1.0 approval/status cards to the dashboard and Omarchy bar widget.
- **60 Hz 4-Band Goertzel Avatar Telemetry:** Streams formant-band audio envelopes (`180 / 550 / 1400 / 3400 Hz`) and live word-by-word captions over `$XDG_RUNTIME_DIR/optimus-avatar.sock` to the 3D Wayland avatar and click-through `Layer::Overlay` edge aura.
- **One Single Service (`marcus.service`):** `marcus supervise` manages the entire stack (ZeroClaw gateway, speech engine, voice daemon, SIP bridge, local vision server, and 3D avatar) in one systemd user unit.

---

## Architecture

```mermaid
flowchart LR
    Mic[Mic / PipeWire AEC] --> Voice[marcus daemon]
    iPhone[iOS SIP Client] <--> SIP[marcus sip + pjsua]
    SIP <--> Speech[zeroclaw-speech local STT and TTS]
    Voice <--> Speech
    Voice <--> ZC[ZeroClaw Gateway :42617]
    ZC -->|transcript and working text| DS[DeepSeek API deepseek-flash]
    ZC --> Vision[see-screen / see-cam local Qwen3-VL-8B]
    Voice -- 60Hz Goertzel + Captions --> Avatar[3D Wayland Avatar + Overlay HUD]
    Voice -- SSE + A2UI --> Dash[Dashboard :9120 + Omarchy Bar]
```

The processes in that diagram run under one systemd user service, **`marcus.service`** (`marcus supervise`). DeepSeek is the hop off the machine.

---

## Setup

### 1. Build & Install Binaries

```bash
git clone https://github.com/sneakypeanut/marcus.git
cd marcus
cargo build --release

# Install native binaries + multicall vision symlinks
install -Dm755 target/release/marcus ~/.local/bin/marcus
install -Dm755 target/release/zeroclaw-speech ~/.local/bin/zeroclaw-speech
ln -sf marcus ~/.local/bin/see-screen
ln -sf marcus ~/.local/bin/see-cam

# Copy example config
mkdir -p ~/.config/zeroclaw-voice
cp config.example.toml ~/.config/zeroclaw-voice/config.toml
```

### 2. Local Speech & Vision Models

- **Speech (`zeroclaw-speech`):** Place Silero VAD v5, Parakeet TDT 0.6B v3 ONNX, and Qwen3-TTS 1.7B GGUF weights under `~/.local/share/zeroclaw-speech/models/` and `libqwen.so` under `~/.local/lib/zeroclaw-speech/`.
- **Vision (`see-screen` / `see-cam`):** Place `llama-server` (Vulkan or CUDA) in `~/.local/lib/llama-cpp/` and download `Qwen3VL-8B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf` into `~/.local/share/marcus-vision/models/`.
  - Requires `grim` (Wayland screenshots) and `ffmpeg` (JPEG resize + `/dev/video0` webcam frame grab).

### 3. ZeroClaw Companion WASM Plugin

Exposes the native `zeroclaw_voice` tool inside ZeroClaw (`http://127.0.0.1:42617/plugins`):

```bash
rustup target add wasm32-wasip2
./zeroclaw-plugin/install.sh
```

Enable `[plugins] enabled = true` and `auto_discover = true` in `~/.zeroclaw/config.toml` and allow loopback egress (`egress_allow_private = ["127.0.0.1"]`) on the seeded `zeroclaw-voice` plugin entry.

Give voice its own lean ZeroClaw agent so the conversation history fits. ZeroClaw caps history at 32,000 tokens unless told otherwise, and a full agent's system prompt alone can exceed that, which drops every earlier turn. Marcus uses `voice_agent = "voice"` by default:

```toml
[agents.voice]
model_provider = "deepseek.default"
risk_profile = "default"
runtime_profile = "voice"
skill_bundles = ["omarchy"]

[agents.voice.precheck]
enabled = false

[runtime_profiles.voice]
agentic = true
context_compact_ratio = 0.6
max_history_messages = 40
prompt_injection_mode = "compact"
deferred_builtin_tools = true
max_tool_result_chars = 3000
keep_tool_context_turns = 1

# The shell tool clears the environment unless told otherwise.
[risk_profiles.default]
shell_env_passthrough = ["WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "HYPRLAND_INSTANCE_SIGNATURE", "PATH"]
```

### 4. Voiceprint & Wake Word Enrollment (Optional)

```bash
# Enroll your voice so live calls ignore background voices / TV
marcus enroll

# Enroll a custom pure-Rust wake phrase
marcus wake-enroll --phrase "hey marcus"
```

Enable both under `[speaker]` and `[wake_word]` in `~/.config/zeroclaw-voice/config.toml`.

### 5. Single Unified Systemd Service (`marcus.service`)

```bash
install -Dm644 systemd/marcus.service ~/.config/systemd/user/marcus.service
systemctl --user daemon-reload
systemctl --user enable --now marcus.service

# Check all managed processes and unified logs
systemctl --user status marcus.service
journalctl --user -u marcus.service -f
```

---

## SIP Phone Calls with iOS

Marcus includes a native Rust SIP controller (`marcus sip`) wrapping `pjsua` over a PTY and routing call audio cleanly through PipeWire virtual sinks (`zc_remote` / `zc_local`) without touching your desktop audio defaults.

### 1. Create Two SIP Accounts
Use any standard SIP registrar (e.g. **Linphone SIP**, VoIP.ms, or a self-hosted Asterisk/FreeSWITCH server):
- **Account A (Desktop / Marcus):** Registered by `pjsua` on your Linux machine.
- **Account B (iPhone):** Registered in an iOS SIP app (e.g. **Linphone** on the App Store).

### 2. Configure `pjsua` on Linux
1. Place the `pjsua` binary and shared libs in `~/.zeroclaw/pjsua/`.
2. Create `~/.zeroclaw/voice/pjsua-in-default.cfg` (inbound listener) and `~/.zeroclaw/pjsua/pjsua-voice.cfg` (outbound dialer) with Account A's SIP credentials (`--id`, `--registrar`, `--realm`, `--username`, `--password`, plus `--auto-answer=200` on the inbound config — Marcus's inbound FSM rejects any caller that does not match your allowlisted iPhone URI).
3. Set your iPhone's SIP URI in `~/.zeroclaw/migration.env`:
   ```bash
   IPHONE_SIP_URI=sip:your_iphone_user@sip.linphone.org
   ```
   *(Or set `allowed_caller_uri` directly under `[sip]` in `~/.config/zeroclaw-voice/config.toml`.)*

### 3. Configure iOS (Linphone)
1. Install **Linphone** on iOS and sign in with **Account B**.
2. Enable **Push Notifications / Background Mode** in Linphone settings so inbound calls from Marcus ring your iPhone while locked.
3. Add **Account A** (`sip:marcus_user@sip.linphone.org`) as a contact.

### 4. Using Phone Calls & Warm Handoff
- **Call Marcus from anywhere:** Dial Account A from Linphone on your iPhone. Marcus verifies your caller URI, answers automatically, and connects you to the same live ZeroClaw session and memory.
- **Warm Desktop → iPhone Handoff:** During a desktop call, say *"call my phone"* or *"transfer this to my iPhone"* (or run `marcus call handoff-phone`). Marcus dials your iPhone, keeps the desktop leg active until you answer, then seamlessly hands the session over.
- **Hang up:** Say *"hang up"* or *"goodbye"* — Marcus sends a clean SIP `BYE` (`ha`) over `$XDG_RUNTIME_DIR/zeroclaw-sip-ctl.sock` to end both inbound and outbound phone calls cleanly.

---

## CLI Reference

```bash
marcus supervise                        # Run full Marcus stack supervisor (used by marcus.service)
marcus daemon                           # Run voice daemon standalone
marcus sip                              # Run SIP inbound + realtime audio bridge standalone
marcus call toggle                      # Toggle desktop live call (Hyprland Super hold)
marcus call start|stop|mute             # Explicit desktop call controls
marcus call handoff-phone               # Warm-transfer active session to iPhone via SIP
marcus status                           # Print JSON state snapshot
marcus dispatch "<prompt>"              # Spawn a non-blocking background task
marcus cancel-task <id>                 # Cancel a running background task
marcus reset                            # Start a fresh persistent voice session
marcus cancel-speech                    # Abort active TTS playback
marcus avatar mode background|floating|toggle  # Switch wallpaper vs click-through floating Marcus
marcus avatar move --anchor bottom-left|tile   # Move floating Marcus (or --x/--y)
marcus avatar point-at "<element>" --label "Click here"  # Locate via Qwen3-VL & point on screen
marcus avatar point --x 0.5 --y 0.5 --label "Here"       # Point at normalized or pixel coordinates
marcus avatar clear-point               # Clear active on-screen pointer
see-screen [--full|--monitor DP-1] [q]  # Local Qwen3-VL-8B screen vision
see-cam [question]                      # Local Qwen3-VL-8B webcam vision (/dev/video0)
```

---

## Omarchy / Hyprland Integration

- **Hyprland `Super` long-press toggle:** Bind a `Super` hold in `~/.config/hypr/bindings.lua` to `marcus call toggle`.
- **Omarchy bar widget:** Copy [omarchy-plugin/marcus/](omarchy-plugin/marcus/) to `~/.config/omarchy/plugins/marcus/`.
- **Live single-window viewer:** Open `http://127.0.0.1:9120/` for live call controls, transcripts, background task cards, and A2UI approval cards.
