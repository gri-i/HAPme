#!/usr/bin/env bash
set -euo pipefail

# Native Apple Silicon (aarch64-apple-darwin) build script for HAPme
# Run on any Apple Silicon Mac (or Intel Mac with Xcode CLT installed).

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Checking prerequisites (rustup, pnpm, ffmpeg)..."
rustup target add aarch64-apple-darwin

echo "==> Building desktop React frontend (apps/desktop/dist)..."
(
  cd apps/desktop
  pnpm install
  pnpm build
)

echo "==> Building headless hap-cli (aarch64-apple-darwin)..."
cargo build --release -p hap-cli --target aarch64-apple-darwin

echo "==> Building HAPme.app & .dmg (aarch64-apple-darwin)..."
if command -v cargo-tauri >/dev/null 2>&1; then
  (cd apps/desktop && cargo tauri build --target aarch64-apple-darwin)
else
  echo "cargo-tauri not found; building standalone binary + installing tauri-cli is recommended:"
  echo "  cargo install tauri-cli --version '^2'"
  cargo build --release -p hapme --target aarch64-apple-darwin
fi

echo "==> Done! Outputs:"
echo "  CLI : $ROOT_DIR/target/aarch64-apple-darwin/release/hap-cli"
echo "  APP : $ROOT_DIR/target/aarch64-apple-darwin/release/bundle/macos/HAPme.app"
echo "  DMG : $ROOT_DIR/target/aarch64-apple-darwin/release/bundle/dmg/"
