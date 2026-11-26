#!/usr/bin/env bash
# victory-fork launcher for Arch Linux + Intel Arc B580 (Xe2 / Mesa ANV + VKD3D-Proton via umu-run).
#
# Usage:
#   ./scripts/run_b580.sh [--debug | --fast] [--diag] [--exe <path-to-title-exe>] [-- <extra victory run args>]
#
# The title executable is NEVER stored in the repo. Tell the script where it is with
# --exe, the VICTORY_TITLE_EXE environment variable, or a line in
# ~/.config/victory-b580/env such as:
#   VICTORY_TITLE_EXE="/mnt/games/victory-data/game/<title>.exe"
#
# Modes:
#   (none)   plain run.
#   --debug  stdout+stderr saved to logs/last_run.log, VKD3D_DEBUG=warn,
#            VKD3D_SHADER_DEBUG=fixme, VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation.
#   --fast   MangoHud + the fork's performance switches.
#   --diag   use the diagnostics build (target/x86_64-pc-windows-msvc/diag/victory.exe),
#            needed for VICTORY_LOG=debug/trace (release builds cap logging at INFO).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO/logs"
mkdir -p "$LOG_DIR"

MODE="normal"
PROFILE="release"
EXE_ARG=""
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --debug) MODE="debug" ;;
        --fast) MODE="fast" ;;
        --diag) PROFILE="diag" ;;
        --exe) EXE_ARG="${2:?--exe needs a path}"; shift ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done

# Optional local settings (outside the repo).
USER_ENV="${XDG_CONFIG_HOME:-$HOME/.config}/victory-b580/env"
# shellcheck disable=SC1090
[[ -f "$USER_ENV" ]] && source "$USER_ENV"

TITLE_EXE="${EXE_ARG:-${VICTORY_TITLE_EXE:-}}"
if [[ -z "$TITLE_EXE" ]]; then
    echo "error: no title executable. Use --exe <path>, VICTORY_TITLE_EXE, or $USER_ENV" >&2
    exit 1
fi
case "$(realpath -m "$TITLE_EXE")" in
    "$REPO"/*) echo "error: the title must live OUTSIDE the repository ($REPO)" >&2; exit 1 ;;
esac
[[ -f "$TITLE_EXE" ]] || { echo "error: not found: $TITLE_EXE" >&2; exit 1; }

VICTORY_EXE="$REPO/target/x86_64-pc-windows-msvc/$PROFILE/victory.exe"
[[ -f "$VICTORY_EXE" ]] || {
    echo "error: $VICTORY_EXE missing. Build it with:" >&2
    if [[ "$PROFILE" == diag ]]; then
        echo "  cargo xwin build --profile diag --features diagnostics --target x86_64-pc-windows-msvc -p victory" >&2
    else
        echo "  cargo xwin build --release --target x86_64-pc-windows-msvc -p victory" >&2
    fi
    exit 1
}

# Unix path -> Wine Z: path (Wine maps / to Z:).
winpath() { local p; p="$(realpath -m "$1")"; printf 'Z:%s' "${p//\//\\}"; }

# ---- Proton / umu --------------------------------------------------------
command -v umu-run >/dev/null || { echo "error: umu-run not found (pacman -S umu-launcher)" >&2; exit 1; }
export WINEPREFIX="${WINEPREFIX:-$HOME/.local/share/victory-b580-prefix}"
export PROTONPATH="${PROTONPATH:-/usr/share/steam/compatibilitytools.d/proton-ge-custom}"
export GAMEID="${GAMEID:-umu-victory-b580}"
export STORE="${STORE:-none}"
export UMU_RUNTIME_UPDATE="${UMU_RUNTIME_UPDATE:-0}"
mkdir -p "$WINEPREFIX"

# ---- GPU: Intel Arc B580 only, no software adapters / iGPU ----------------
export MESA_VK_DEVICE_SELECT="8086:e20b!"
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export VICTORY_INTEL_B580=1
export MESA_SHADER_CACHE_DIR="${MESA_SHADER_CACHE_DIR:-$HOME/.cache/victory-mesa}"
export MESA_SHADER_CACHE_MAX_SIZE="${MESA_SHADER_CACHE_MAX_SIZE:-10G}"
export VKD3D_SHADER_CACHE_PATH="${VKD3D_SHADER_CACHE_PATH:-$HOME/.cache/victory-vkd3d}"
mkdir -p "$MESA_SHADER_CACHE_DIR" "$VKD3D_SHADER_CACHE_PATH"
# No ray tracing on the host (AGENTS.md): hide DXR from the title's D3D12 path.
export VKD3D_CONFIG="${VKD3D_CONFIG:-nodxr}"
# The layer's own ray-tracing pieces stay off (they are off by default; be explicit).
export VICTORY_BVH_BUILDER=0

# ---- victory paths (outside the repo) ------------------------------------
export VICTORY_GAME_DIR="${VICTORY_GAME_DIR_WIN:-$(winpath "$(dirname "$TITLE_EXE")")}"
export VICTORY_CACHE_DIR="$(winpath "${VICTORY_CACHE_UNIX:-$HOME/.cache/victory-b580}")"
export VICTORY_DATA_DIR="$(winpath "${VICTORY_DATA_UNIX:-$HOME/.local/share/victory-b580-data}")"
mkdir -p "${VICTORY_CACHE_UNIX:-$HOME/.cache/victory-b580}" "${VICTORY_DATA_UNIX:-$HOME/.local/share/victory-b580-data}"
# Copies of title memory in-process instead of ReadProcessMemory syscalls (cheaper under Wine).
export VICTORY_COPY_PLAIN="${VICTORY_COPY_PLAIN:-1}"
export VICTORY_LOG="${VICTORY_LOG:-info}"

LAUNCH=(umu-run "$VICTORY_EXE" run "$(winpath "$TITLE_EXE")" --execute "${EXTRA[@]}")

case "$MODE" in
    debug)
        export VKD3D_DEBUG=warn
        export VKD3D_SHADER_DEBUG=fixme
        export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
        if [[ ! -f /usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json ]]; then
            echo "warning: Vulkan validation layer not installed (sudo pacman -S vulkan-validation-layers)" >&2
        fi
        export PROTON_LOG=1
        export PROTON_LOG_DIR="$LOG_DIR"
        export RUST_BACKTRACE=1
        LOG="$LOG_DIR/last_run.log"
        {
            echo "=== victory-fork B580 run: $(date -Is) ==="
            echo "victory: $VICTORY_EXE ($PROFILE)"
            echo "proton:  $PROTONPATH"
            echo "prefix:  $WINEPREFIX"
            uname -r
            env | grep -E '^(VICTORY_|VKD3D_|MESA_|VK_|PROTON|WINE|UMU|GAMEID)' | sort
            echo "==="
        } > "$LOG"
        echo "logging to $LOG"
        set +e
        "${LAUNCH[@]}" >> "$LOG" 2>&1
        status=$?
        set -e
        echo "=== exit status: $status ===" >> "$LOG"
        echo "exit status: $status (log: $LOG)"
        exit "$status"
        ;;
    fast)
        export VICTORY_RELAY=2
        export VICTORY_LATE_WAIT=3
        export VICTORY_WIDE_BACK=1
        export VICTORY_CARD_BUFFERS_MIN_MB=1
        export VICTORY_CARD_BUFFERS_MB=1024
        export MANGOHUD=1
        export MANGOHUD_CONFIG="${MANGOHUD_CONFIG:-fps,frametime,gpu_stats,gpu_temp,vram,ram,cpu_stats}"
        PRE=(mangohud)
        command -v gamemoderun >/dev/null && PRE=(gamemoderun mangohud)
        exec "${PRE[@]}" "${LAUNCH[@]}"
        ;;
    *)
        exec "${LAUNCH[@]}"
        ;;
esac
