#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Building zeroclaw-voice WASM component (wasm32-wasip2)..."
cargo build --manifest-path "$DIR/Cargo.toml" --target wasm32-wasip2 --release

cp "$DIR/target/wasm32-wasip2/release/zeroclaw_voice_plugin.wasm" "$DIR/zeroclaw_voice_plugin.wasm"

echo "Installing or updating into ZeroClaw..."
if zeroclaw plugin info zeroclaw-voice >/dev/null 2>&1; then
  zeroclaw plugin update zeroclaw-voice --from "$DIR"
else
  zeroclaw plugin install "$DIR"
fi
zeroclaw plugin list --verify

echo ""
echo "Ensure ~/.zeroclaw/config.toml has:"
echo "  [plugins]"
echo "  enabled = true"
echo "  auto_discover = true"
echo ""
echo "And on the zeroclaw-voice [[plugins.entries]] row:"
echo '  egress_hosts = ["127.0.0.1"]'
echo '  egress_allow_private = ["127.0.0.1"]'
echo ""
echo "Then restart ZeroClaw: systemctl --user restart zeroclaw.service"
