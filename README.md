# Marcus

**100% local, pure-Rust voice, vision, and telephony daemon for [ZeroClaw](https://zeroclaw.net) on Linux / Hyprland (Omarchy).**

Marcus turns your desktop into an always-ready, omniscient local AI assistant — hands-free full-duplex voice calls, local speech-to-speech (no cloud audio), local screen & webcam vision (`Qwen3-VL-8B`), iOS SIP phone calls with live desktop-to-phone handoff, a 3D animated Wayland avatar + click-through overlay HUD, and a single unified `marcus.service` supervisor.

| Speaking (Live Call) | Standby (Idle) |
| :---: | :---: |
| ![Marcus Speaking](docs/marcus-speaking.png) | ![Marcus Standby](docs/marcus-idle.png) |

---

## What Marcus Does

- **100% Local Rust Speech-to-Speech (`zeroclaw-speech`):** Silero VAD v5 (`ort` ONNX) + NVIDIA Parakeet TDT 0.6B v3 (`ort` int8 ONNX) + Qwen3-TTS 1.7B (`libqwen.so` GGML/CUDA) — zero Python/PyTorch, ~3.5 GiB VRAM. Serves OpenAI-Realtime WebSocket (`:8765`) and HTTP TTS (`:8766`) sharing one loaded TTS model.
- **Low-Latency Full-Duplex Barge-In:** Decoupled LLM SSE → TTS `mpsc` queue with eager first-clause flushing, PipeWire WebRTC acoustic echo cancellation (`module-echo-cancel`), and instant TTS cancellation when you interrupt mid-sentence.
- **Local Screen & Webcam Vision (`see-screen` / `see-cam`):** Native Rust multicall commands (symlinks to `marcus`) backed by local `Qwen3-VL-8B-Instruct` via `llama-server` (Vulkan/CUDA on `127.0.0.1:8085`). Captures your focused Hyprland window (`grim`), full desktop (`--full`), or `/dev/video0` webcam on demand.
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
    SIP <--> Speech[zeroclaw-speech :8765 / :8766]
    Voice <--> Speech
    Voice <--> ZC[ZeroClaw Gateway :42617]
    ZC --> Vision[see-screen / see-cam -> Qwen3-VL-8B :8085]
    Voice -- 60Hz Goertzel + Captions --> Avatar[3D Wayland Avatar + Overlay HUD]
    Voice -- SSE + A2UI --> Dash[Dashboard :9120 + Omarchy Bar]
```

Everything above runs under a single systemd user service: **`marcus.service`** (`marcus supervise`).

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
