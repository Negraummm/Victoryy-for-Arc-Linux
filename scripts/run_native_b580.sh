#!/usr/bin/env bash
# Native Arch Linux ELF runner for victory-fork on Intel Arc B580 (Xe2 / Battlemage)
# ZERO Wine, ZERO Proton, ZERO umu-run, ZERO VKD3D-Proton!
#
# Usage:
#   ./scripts/run_native_b580.sh --fast  [extra victory args...]
#   ./scripts/run_native_b580.sh --debug [extra victory args...]
#   ./scripts/run_native_b580.sh --validate [extra victory args...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${VICTORY_NATIVE_BIN:-$REPO_ROOT/target/x86_64-unknown-linux-gnu/release/victory}"
if [[ ! -x "$BIN" && -x "$REPO_ROOT/target/release/victory" ]]; then
  BIN="$REPO_ROOT/target/release/victory"
fi

MODE="fast"
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --fast)     MODE="fast" ;;
    --debug)    MODE="debug" ;;
    --validate) MODE="validate" ;;
    *)          EXTRA_ARGS+=("$arg") ;;
  esac
done

mkdir -p "$REPO_ROOT/logs" "$HOME/.cache/victory-native-b580" "$HOME/.local/share/victory-native-b580"

# Native Linux DXIL->SPIR-V translator library (~/.local/lib/libdxil-spirv-c-shared.so)
export LD_LIBRARY_PATH="$HOME/.local/lib:${LD_LIBRARY_PATH:-}"

# Force Intel Arc B580 (PCI 8086:e20b) via Mesa ANV native Vulkan
export MESA_VK_DEVICE_SELECT="8086:e20b!"
export MESA_SHADER_CACHE_DIR="${MESA_SHADER_CACHE_DIR:-$HOME/.cache/victory-native-b580/mesa}"
mkdir -p "$MESA_SHADER_CACHE_DIR"

# Intel Arc B580 Xe2 safe rasterization-first invariants
export VICTORY_INTEL_B580="${VICTORY_INTEL_B580:-1}"
export VICTORY_NO_RT="${VICTORY_NO_RT:-1}"
export VICTORY_NO_FP64="${VICTORY_NO_FP64:-1}"
export VICTORY_HOST_MAX_WAVE="${VICTORY_HOST_MAX_WAVE:-32}"
export VICTORY_DISPLAY_MODE="${VICTORY_DISPLAY_MODE:-1920x1080}"
export VICTORY_STAGING_MB="${VICTORY_STAGING_MB:-128}"
export VICTORY_LINUX_WATCH="${VICTORY_LINUX_WATCH:-auto}"
export VICTORY_PROFILE_FRAME="${VICTORY_PROFILE_FRAME:-1}"

if [[ ! -x "$BIN" ]]; then
  echo "[run_native_b580] Binary not found at $BIN — building release ELF..."
  (cd "$REPO_ROOT" && cargo build --release --target x86_64-unknown-linux-gnu -p victory)
fi

CMD=("$BIN")
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
elif [[ -n "${VICTORY_GAME_EXE:-}" ]]; then
  CMD+=(run --execute --unimplemented zero "$VICTORY_GAME_EXE")
else
  echo "[run_native_b580] Native ELF ready: $BIN"
  echo "Pass a subcommand/path (e.g. './scripts/run_native_b580.sh --fast run --execute /path/to/game.exe')"
  echo "or set VICTORY_GAME_EXE=/path/to/game.exe."
  exec "$BIN" --help
fi

case "$MODE" in
  validate)
    export VICTORY_VK_VALIDATE=1
    export VICTORY_VK_DEBUG=1
    export VK_INSTANCE_LAYERS="VK_LAYER_KHRONOS_validation"
    export RUST_LOG="${RUST_LOG:-info}"
    echo "[run_native_b580] Running with Vulkan Khronos Validation Layers -> logs/native_validate.log"
    exec "${CMD[@]}" 2>&1 | tee "$REPO_ROOT/logs/native_validate.log"
    ;;
  debug)
    export VICTORY_VK_DEBUG=1
    export RUST_LOG="${RUST_LOG:-info}"
    echo "[run_native_b580] Running in --debug -> logs/native_last_run.log"
    exec "${CMD[@]}" 2>&1 | tee "$REPO_ROOT/logs/native_last_run.log"
    ;;
  fast)
    export RUST_LOG="${RUST_LOG:-info}"
    if [[ "${VICTORY_MANGOHUD:-1}" == "1" ]] && command -v mangohud >/dev/null 2>&1; then
      exec mangohud "${CMD[@]}"
    else
      exec "${CMD[@]}"
    fi
    ;;
esac
