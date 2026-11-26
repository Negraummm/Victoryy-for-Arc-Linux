#!/usr/bin/env bash
# victory-fork launcher for Arch Linux + Intel Arc B580 (Xe2 / Mesa ANV + VKD3D-Proton via umu-run).
#
# Usage:
#   ./scripts/run_b580.sh [--fast | --debug] [--diag] [--vk-validate] [--exe <path-to-title-exe>] [-- <extra victory run args>]
#
# The title executable is NEVER stored in the repo. Provide it via --exe,
# VICTORY_TITLE_EXE, or ~/.config/victory-b580/env:
#   VICTORY_TITLE_EXE="/path/outside/repo/<title>.exe"
#
# Modes:
#   --fast         Playable 30 FPS raster target (NO Ray Tracing, NO validation/debug overhead,
#                  MangoHud + gamemode, persistent shader caches, 12 GB VRAM tuning).
#   --debug        Controlled diagnostic run writing victory.exe logs to logs/victory.log and
#                  runner/VKD3D output to logs/last_run.log (without +seh/+unwind 264 MB spam).
#   --vk-validate  Opt-in Khronos Vulkan validation layer (only valid with --debug; very slow).
#   --diag         Use diagnostics build (target/x86_64-pc-windows-msvc/diag/victory.exe).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO/logs"
mkdir -p "$LOG_DIR"

MODE="fast"
PROFILE="release"
VK_VALIDATE=0
EXE_ARG=""
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --debug) MODE="debug" ;;
        --fast) MODE="fast" ;;
        --diag) PROFILE="diag" ;;
        --vk-validate) VK_VALIDATE=1 ;;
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
# Avoid harmless "Proton: Error: unable to use parent for game drive, path /home" when repo lives in $HOME.
export PROTON_SET_GAME_DRIVE="${PROTON_SET_GAME_DRIVE:-0}"
mkdir -p "$WINEPREFIX"

# ---- Controller: 8BitDo Ultimate 2C (2dc8:310a) on Linux / GE-Proton -----
# 2dc8:310a binds if00 to kernel `xpad` (event/js) and if01/if02 to vendor usbhid.
# Preferring SDL disables raw hidraw probing of vendor interfaces and exposes the
# controller cleanly to winebus -> winexinput/winmm; disabling xalia avoids it
# polling XInput/dinput alongside victory.exe.
export PROTON_PREFER_SDL="${PROTON_PREFER_SDL:-1}"
export PROTON_USE_XALIA="${PROTON_USE_XALIA:-0}"
export SDL_GAMECONTROLLER_USE_BUTTON_LABELS="${SDL_GAMECONTROLLER_USE_BUTTON_LABELS:-0}"

# ---- GPU: Intel Arc B580 (8086:e20b), 12 GB VRAM, 100% Raster (No RT) ----
export MESA_VK_DEVICE_SELECT="8086:e20b!"
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export VICTORY_INTEL_B580=1
export VICTORY_NO_RT="${VICTORY_NO_RT:-1}"
export VICTORY_BVH_BUILDER=0

# Persistent shader caches outside the repository.
export MESA_SHADER_CACHE_DIR="${MESA_SHADER_CACHE_DIR:-$HOME/.cache/victory-mesa}"
export MESA_SHADER_CACHE_MAX_SIZE="${MESA_SHADER_CACHE_MAX_SIZE:-12G}"
export VKD3D_SHADER_CACHE_PATH="${VKD3D_SHADER_CACHE_PATH:-$HOME/.cache/victory-vkd3d}"
mkdir -p "$MESA_SHADER_CACHE_DIR" "$VKD3D_SHADER_CACHE_PATH"

# IMPORTANT: explicitly override any inherited VKD3D_CONFIG (such as dxr11 or force_static_cbv).
# - nodxr: hides DXR on the host (No-RT raster phase).
# - no_upload_hvv: keeps D3D12_HEAP_TYPE_UPLOAD staging/shadow buffers in system RAM instead of
#   consuming the 12 GB ReBAR VRAM (fixes the 394x vkd3d_allocate_device_memory spill stalls).
# - NO force_static_cbv: victory-gpu declares DATA_VOLATILE/DESCRIPTORS_VOLATILE root bindings.
export VKD3D_CONFIG="${VICTORY_VKD3D_CONFIG:-nodxr,no_upload_hvv}"

# ---- victory paths (outside the repo) ------------------------------------
export VICTORY_GAME_DIR="${VICTORY_GAME_DIR_WIN:-$(winpath "$(dirname "$TITLE_EXE")")}"
export VICTORY_CACHE_DIR="$(winpath "${VICTORY_CACHE_UNIX:-$HOME/.cache/victory-b580}")"
export VICTORY_DATA_DIR="$(winpath "${VICTORY_DATA_UNIX:-$HOME/.local/share/victory-b580-data}")"
mkdir -p "${VICTORY_CACHE_UNIX:-$HOME/.cache/victory-b580}" "${VICTORY_DATA_UNIX:-$HOME/.local/share/victory-b580-data}"

# Default to 1080p instead of 4K (3840x2160) for 12 GB VRAM headroom and 30 FPS target.
export VICTORY_DISPLAY_MODE="${VICTORY_DISPLAY_MODE:-1920x1080}"
# Allocate only mip levels the title holds (saves ~2.2-3.0 GB VRAM on 12 GB cards).
export VICTORY_LEVELS_ON_DEMAND="${VICTORY_LEVELS_ON_DEMAND:-1}"
# Required so ocean/water simulation & boats work properly.
export VICTORY_TEXTURE_BACK="${VICTORY_TEXTURE_BACK:-1}"
# In-process title-memory copies instead of ReadProcessMemory syscalls (faster under Wine).
export VICTORY_COPY_PLAIN="${VICTORY_COPY_PLAIN:-1}"
export VICTORY_LOG="${VICTORY_LOG:-info}"

# ---- Core CPU->GPU unblock & async switches (active in BOTH --debug and --fast) ----
# Keeping these active in --debug ensures --debug stays interactive and measures the
# real pipeline rather than crawling behind 895 ms/frame texture-remap stalls.
export VICTORY_RELAY="${VICTORY_RELAY:-2}"
export VICTORY_LATE_WAIT="${VICTORY_LATE_WAIT:-3}"
export VICTORY_WIDE_BACK="${VICTORY_WIDE_BACK:-1}"
export VICTORY_WIDE_MERGE="${VICTORY_WIDE_MERGE:-1}"
export VICTORY_ASYNC_SUBMIT="${VICTORY_ASYNC_SUBMIT:-1}"
export VICTORY_JOIN_PARTS="${VICTORY_JOIN_PARTS:-1}"
export VICTORY_BACK_OWN_VIEW="${VICTORY_BACK_OWN_VIEW:-1}"
export VICTORY_INDIRECT_WINDOW="${VICTORY_INDIRECT_WINDOW:-1}"
export VICTORY_INDIRECT_GATHER="${VICTORY_INDIRECT_GATHER:-1}"
export VICTORY_TEXTURE_NO_WAIT="${VICTORY_TEXTURE_NO_WAIT:-1}"
export VICTORY_FILLS_PLAIN="${VICTORY_FILLS_PLAIN:-1}"
export VICTORY_STEP_INDEX="${VICTORY_STEP_INDEX:-1}"
export VICTORY_ABSENT_ONCE="${VICTORY_ABSENT_ONCE:-1}"
export VICTORY_ABSENT_MS="${VICTORY_ABSENT_MS:-told}"
export VICTORY_LIGHT_REFRESH="${VICTORY_LIGHT_REFRESH:-1}"
export VICTORY_MERGE_GAP="${VICTORY_MERGE_GAP:-64}"
export VICTORY_MERGE_RUNS="${VICTORY_MERGE_RUNS:-4096}"
# Keep async copy queue opt-in on ANV/VKD3D-Proton until direct-queue stability is verified.
export VICTORY_QUEUE2="${VICTORY_QUEUE2:-0}"

# Card-side buffer copies in 12 GB VRAM (now that CARD_COMPARE/CARD_COMPARE_WIDE compile on Wine).
export VICTORY_CARD_BUFFERS_MIN_MB="${VICTORY_CARD_BUFFERS_MIN_MB:-1}"
export VICTORY_CARD_BUFFERS_MB="${VICTORY_CARD_BUFFERS_MB:-1024}"
export VICTORY_CARD_HASH_WIDE="${VICTORY_CARD_HASH_WIDE:-1}"
export VICTORY_CARD_HASH_LEN="${VICTORY_CARD_HASH_LEN:-1}"
export VICTORY_CARD_REHASH_RUNS="${VICTORY_CARD_REHASH_RUNS:-1}"
export VICTORY_CARD_CHANGED_LIST="${VICTORY_CARD_CHANGED_LIST:-1}"
# Keep CARD_FETCH_INFLIGHT off by default on Xe2/ANV (host-RAM UAV atomics hung 1st world submit).
export VICTORY_CARD_FETCH_INFLIGHT="${VICTORY_CARD_FETCH_INFLIGHT:-0}"

# Sweep 3 Wine/B580 texture & watch unblocking (proven safe @ 29-30 FPS, 19.8k textures uploaded):
# - VICTORY_COMMITTED_QUERY=1: Wine lacks MemoryWorkingSetExInformation; VirtualQuery avoids
#   100k+ 1-byte ReadProcessMemory IPCs/frame that starved texture streaming & skin bakes.
# - VICTORY_BAKE_TEXTURES_MS=4000 / EARLY=25: let skin/decoration source textures finish
#   uploading before PS_BakeDecorations_* bakes them.
# - VICTORY_LATE_WAIT_LISTS=256: Sweep 2 proven safe value (512 kept opt-in).
export VICTORY_COMMITTED_QUERY="${VICTORY_COMMITTED_QUERY:-1}"
export VICTORY_BAKE_TEXTURES_MS="${VICTORY_BAKE_TEXTURES_MS:-4000}"
export VICTORY_EARLY_TEXTURES_MS="${VICTORY_EARLY_TEXTURES_MS:-25}"
export VICTORY_LATE_WAIT_LISTS="${VICTORY_LATE_WAIT_LISTS:-256}"

# Cap per-frame wait for background PSO compilation to avoid 500 ms frame hitches.
export VICTORY_PIPELINE_WAIT_MS="${VICTORY_PIPELINE_WAIT_MS:-24}"

LAUNCH=(umu-run "$VICTORY_EXE" run "$(winpath "$TITLE_EXE")" --execute "${EXTRA[@]}")

case "$MODE" in
    debug)
        # Controlled diagnostics: never enable PROTON_LOG=1 (+seh/+unwind dumps ~155k
        # write-watch exceptions = 264 MB / 4-18 s frames!). Capture victory.exe tracing
        # directly to logs/victory.log and VKD3D/runner output to logs/last_run.log.
        unset PROTON_LOG PROTON_LOG_DIR
        export WINEDEBUG="${VICTORY_WINEDEBUG:--all,err+all,warn+xinput,fixme+xinput}"
        export VKD3D_DEBUG="${VICTORY_VKD3D_DEBUG:-warn}"
        if [[ -n "${VICTORY_VKD3D_SHADER_DEBUG:-}" ]]; then
            export VKD3D_SHADER_DEBUG="$VICTORY_VKD3D_SHADER_DEBUG"
        else
            unset VKD3D_SHADER_DEBUG
        fi
        if [[ "$VK_VALIDATE" == "1" ]]; then
            export VK_INSTANCE_LAYERS="VK_LAYER_KHRONOS_validation"
            if [[ ! -f /usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json ]]; then
                echo "warning: Vulkan validation layer not installed (sudo pacman -S vulkan-validation-layers)" >&2
            fi
        else
            unset VK_INSTANCE_LAYERS
        fi
        export RUST_BACKTRACE=1
        export VICTORY_PROFILE_FRAME="${VICTORY_PROFILE_FRAME:-1}"
        export VICTORY_FRAME_LOG="${VICTORY_FRAME_LOG:-1}"
        # Keep card_accounting opt-in (its heap walk took 4.3-6.9 s per pass under Wine).
        export VICTORY_CARD_ACCOUNTING="${VICTORY_CARD_ACCOUNTING:-0}"
        VICTORY_LOG_UNIX="$LOG_DIR/victory.log"
        export VICTORY_LOG_FILE="$(winpath "$VICTORY_LOG_UNIX")"
        LOG="$LOG_DIR/last_run.log"
        {
            echo "=== victory-fork B580 debug run: $(date -Is) ==="
            echo "victory: $VICTORY_EXE ($PROFILE)"
            echo "proton:  $PROTONPATH"
            echo "prefix:  $WINEPREFIX"
            echo "vk_val:  $VK_VALIDATE"
            uname -r
            env | grep -E '^(VICTORY_|VKD3D_|MESA_|VK_|PROTON|WINE|UMU|GAMEID|SDL_)' | sort
            echo "==="
        } > "$LOG"
        echo "logging runner/VKD3D to $LOG and victory.exe tracing to $VICTORY_LOG_UNIX"
        set +e
        "${LAUNCH[@]}" >> "$LOG" 2>&1
        status=$?
        set -e
        echo "=== exit status: $status ===" >> "$LOG"
        echo "exit status: $status (logs: $LOG, $VICTORY_LOG_UNIX)"
        exit "$status"
        ;;
    fast)
        # Strictly strip ALL validation layers and verbose Proton/VKD3D/Wine logs.
        unset VK_INSTANCE_LAYERS VKD3D_DEBUG VKD3D_SHADER_DEBUG PROTON_LOG PROTON_LOG_DIR
        export WINEDEBUG="-all"
        # Lightweight 2-second [B580-PROFILE] telemetry to logs/victory_fast.log so real
        # DXGI VRAM (unaffected by MangoHud's xe 0.0 GiB bug) & CPU/GPU splits stay measurable.
        export VICTORY_PROFILE_FRAME="${VICTORY_PROFILE_FRAME:-1}"
        export VICTORY_LOG_FILE="${VICTORY_LOG_FILE:-$(winpath "$LOG_DIR/victory_fast.log")}"

        export MANGOHUD=1
        export MANGOHUD_CONFIG="${MANGOHUD_CONFIG:-fps,frametime,gpu_stats,gpu_temp,vram,ram,cpu_stats}"
        PRE=(mangohud)
        # Keep gamemoderun opt-in: its LD_PRELOAD of libgamemodeauto.so.0 fails inside
        # steamrt4 pressure-vessel containers and spams ld.so errors.
        if [[ "${VICTORY_GAMEMODE:-0}" == "1" ]] && command -v gamemoderun >/dev/null; then
            PRE=(gamemoderun mangohud)
        fi
        exec "${PRE[@]}" "${LAUNCH[@]}"
        ;;
esac
