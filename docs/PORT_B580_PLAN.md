# PORT_B580_PLAN — victory-fork on Arch Linux + Intel Arc B580

Local plan (excluded from git via `.git/info/exclude`). Status: 2026-11-25.
No game files were read; every finding comes from the repository's Rust sources.

## 0. Environment (checked)

| Item | State |
|---|---|
| Kernel | `7.3.5-zen1` (driver `xe`) |
| GPU | Intel Arc B580 `8086:e20b` |
| Mesa / ANV | `mesa` + `vulkan-intel` 26.3.1 |
| Rust | `rustup`, toolchain 1.98.1 (pinned), target `x86_64-pc-windows-msvc` installed |
| Cross build | `cargo-xwin` 0.24.1, MSVC CRT/SDK cached; `cargo xwin build --release --target x86_64-pc-windows-msvc -p victory` **OK** |
| Runner | `umu-launcher` 1.4.4, `proton-ge-custom-bin` GE-Proton11-14 (`/usr/share/steam/compatibilitytools.d/proton-ge-custom`, ships VKD3D-Proton) |
| Extras | `mangohud` 0.8.4, `gamemode` 1.8.2, `vm.max_map_count = 2147483642` |
| Binary | `target/x86_64-pc-windows-msvc/release/victory.exe` |
| Launcher | `scripts/run_b580.sh` (`--debug`, `--fast`, `--diag`, `--exe`) |

> [!NOTE]
> `cargo test --workspace` on the Linux host fails to build `victory-loader`/`victory-gpu`
> (code paths that are only `#[cfg(windows)]` are referenced unconditionally, e.g.
> `crash.rs` → `windows_sys`, `list.rs:1860` → `crate::texture`, `resource.rs:619` → `host_resource`)
> and 4 `victory-pe` tests fail (they parse the test binary itself as a PE; an ELF on Linux).
> Pre-existing, not caused by this port. Platform-independent crates pass:
> `victory-shader` 171, `victory-formats` 25, `victory-core` 11, `victory-pipeline` 4, `victory-game` 3.
> The Windows-only tests have to run as `.exe` under Wine (Phase 1) or be gated (Phase 2).

## 1. Adapter selection (point 4)

**Findings**
- `crates/victory-gpu/src/host.rs:827` — `D3D12CreateDevice(None, …)`: the device is made on DXGI adapter 0. No vendor or software check (only the diagnostics WARP path at `host.rs:822` / `warp_adapter()` at `host.rs:921`).
- `host.rs:896` — the DXGI adapter is found back by LUID only for the memory budget.
- `crates/victory-gpu/src/dxgi.rs:134-161` — the title sees a fake console adapter (`vendor: AMD 0x1002`). This is the console's identity and must stay as is: it is not the host GPU.

**Mitigation now (no code change)**: `run_b580.sh` exports `MESA_VK_DEVICE_SELECT=8086:e20b!` (+ `MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1`), so VKD3D-Proton enumerates only the B580 as adapter 0.

**Planned change** (`host.rs` only, behind `VICTORY_INTEL_B580=1`):
1. Before `D3D12CreateDevice`, `IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE)`; take the first adapter that is not `DXGI_ADAPTER_FLAG_SOFTWARE`, preferring `VendorId == 0x8086` with the largest `DedicatedVideoMemory`.
2. Log the chosen adapter (vendor, device id, VRAM). Fallback: today's `None`.
3. Unit test: the selection function over fake descriptions (WARP, iGPU, B580, NVIDIA).

## 2. Wave / subgroup size (point 1)

**Findings** (`crates/victory-shader`)
- SM 6.6 always (`emit/shader.rs:751-778`). `WaveSize` (tag 11 + PSV0 min/max) only when `Shader::wave_size` is `Some` (`emit/shader.rs:735-739`, `emit/container.rs:194-196`).
- `host.rs:857` feeds `WaveLaneCountMax` to `set_host_max_wave`. On ANV via VKD3D-Proton: min 8/16, max 32. When `WaveSize` is missing ANV usually compiles **SIMD16**.
- `emit/lower.rs:1281-1295`: compute gets `wave_size = Some(wave)` only if `console_lanes || (one_wave && lds_dwords > 0)`.
  - `console_lanes` (line 1284) matches `"permute"` but **not** `v_permlane16_b32` / `v_permlanex16_b32` (lowered at 7294-7331 by lane arithmetic assuming 32): on SIMD16 they read lanes that do not exist.
  - `v_readfirstlane_b32` is not in `console_lanes` either: wave elections / wave-uniform scalarization go wrong at SIMD16.
  - Multi-wave groups with wave-synchronous LDS (`one_wave == false`) get no `WaveSize`.
- `lower.rs:1303`: wave64→wave32 split requires `host_max_wave() == 32` (true on B580). If the split fails (`1311`, `1358`) the shader keeps `WaveSize(64)`, which ANV cannot honour (`maxSubgroupSize == 32`): PSO failure.
- PS: `quad_pick` (`lower.rs:4279-4300`) uses `waveReadLaneAt` instead of `quadReadLaneAt` outside mesh shaders: undefined on helper lanes in SPIR-V.
- `WaveGetLaneCount` (op 112) is never emitted; console code has 32/64 folded in.

**Planned change** (behind `VICTORY_INTEL_B580=1`, which must also go into `translation_key()` so caches do not mix):
1. Add `v_permlane16_b32 | v_permlanex16_b32 | v_readfirstlane_b32` to `console_lanes`.
2. For compute: `wave_size = Some(32)` when `console_lanes || lds_dwords > 0 || flags & WAVE_OPS != 0` (pure ALU/memory compute left free so ANV may pick SIMD16 without register spills).
3. `wave > host_max_wave()` → `ShaderError::Unsupported` instead of emitting `WaveSize(64)`; `victory-gpu` already drops pipelines that fail.
4. PS `quad_pick` → `quadReadLaneAt`.
5. Tests: existing `lower` tests plus new ones asserting the `WaveSize` tag for each case.

## 3. FP64 (no native FP64 on B580)

- `lower.rs:2021-2060` `active_f64_sum`: `makeDouble`, `waveActiveOp.f64`, `fadd double`, `splitDouble`, sets `flags::DOUBLES`. `shader.rs:457` keeps the flag even when the code is removed.
- `device.rs:246` tells the title "double-precision shader operations = 1" (console identity; leave).
- **Planned** (behind the flag): emulate the f64 sum with an integer/f32 two-sum (`hi + lo`) or refuse the shader on hosts without `DoublePrecisionFloatShaderOps`; clear `DOUBLES` after DCE. Check `D3D12_FEATURE_D3D12_OPTIONS.DoublePrecisionFloatShaderOps` at `host.rs` startup and log it.

## 4. Ray tracing off (point 2)

**Findings**
- `pipeline.rs:374`: builder stages run only with `VICTORY_BVH_BUILDER=1` (off by default). `pipeline.rs:255` names them via `victory_shader::spill::is_spilled`.
- `pipeline.rs:330`: `VICTORY_BVH_HOLD=1` holds back the 64 trace programs (picture loses indirect light, which is black anyway without the builder).
- Trace shaders still run by default: every `image_bvh*` reads 28 dwords of title memory through `t254`/`u253` with non-uniform heap indexing (`emit/intersect.rs:63-222`, `lower.rs:2803-2866`), for structures nothing built. Wasted card time; a hang risk if pointers are garbage (loop cap 4096 per lane in CS).
- `HostShader` has no `uses_bvh` flag.

**Done now**: `run_b580.sh` sets `VKD3D_CONFIG=nodxr` and `VICTORY_BVH_BUILDER=0`.

**Planned** (behind `VICTORY_INTEL_B580=1` or a new `VICTORY_NO_RT=1`):
1. `HostShader.uses_bvh = !res.bvh.is_empty()`.
2. Stub in `Lower::bvh`: box node (`(ptr & 6) == 4`) → `[0xFFFF_FFFF; 4]` (`bvh::NONE`, pops the stack); else → `bvh::MISS` `[0x7F80_0000, 0x3F80_0000, 0, 0]`. Never all zeros (pushes bogus children → traversal stalls). No memory fetch, no `INT64`.
3. Measure first with `VICTORY_BVH_HOLD=1` in `--debug` runs to compare stability.

## 5. VRAM budget 12 GB (point 3)

**Findings** (`crates/victory-gpu/src/shadow.rs`)
- `VICTORY_CARD_BUFFERS` on by default; `VICTORY_CARD_BUFFERS_MB` default 1024 (`shadow.rs:179`). Buffers shaders write also get a "before" twin (`CARD_BYTES[1]`, `shadow.rs:228`): up to ~2× the limit.
- `VICTORY_CARD_ROOM_FOR_BUFFERS` **on** by default (`shadow.rs:250-259`; the comment at 232 still says off) and allows copies up to **97 %** of the DXGI budget.
- `host.rs:126-144` `vram_idle_ms`: textures let go faster from 75 %/85 % of the budget.
- `host.rs:863-868`: GPU upload heaps (ReBAR) detected; `VICTORY_WINDOW_UPLOAD` puts buffers there. On ANV with ReBAR, VKD3D-Proton also places UPLOAD heaps in host-visible VRAM, which counts against the 12 GB.
- Shader descriptor heap index clamp needs `set_view_heap_limit` (else unclamped heap indices → GPU page fault).

**Planned** (behind `VICTORY_INTEL_B580=1`):
1. Ceiling 97 % → 90 % (env `VICTORY_CARD_CEILING_PCT`), and `vram_idle_ms` thresholds 75/85 → 70/80.
2. Log `QueryVideoMemoryInfo` budget/usage once a second in `--debug` (already there: `VICTORY_VIDEO_LOOK`).
3. Test runs: `VICTORY_LEVELS_ON_DEMAND=1`; `VICTORY_CARD_BUFFERS_MB=512…1024`; if `xe` evicts heavily, `VKD3D_CONFIG=nodxr,no_upload_hvv`.
4. Confirm `set_view_heap_limit` is called on the host path; add a log line.

## 6. Other hazards found (HLE / app / shader)

| Hazard | Where | Action |
|---|---|---|
| `monitorx`/`mwaitx` trap ~280k/s on Intel CPUs; every `#UD` under Wine is a SIGILL round trip | `victory-loader/src/console_insn.rs:369-410` | Opt-in self-patch (as `clwb` already is) behind a flag |
| Release builds cap logs at INFO | `victory-core/src/logging.rs:14-18` | Use `--diag` build for debug logs |
| `./victory.toml` in repo root is read when CWD is the repo | `victory-core/src/config.rs:62` | Script sets `VICTORY_GAME_DIR/CACHE_DIR/DATA_DIR` (env wins) |
| Offline `victory translate --warm` must use the same `VICTORY_HOST_WAVE=32` and view limit as the runtime | `apps/victory/src/main.rs:164-171` | Warm with `VICTORY_HOST_WAVE=32` |
| LDS float min/max CAS loop without cap | `victory-shader/src/emit/lower.rs:4687-4702` | Add cap (65536) as at `lower.rs:3037` |
| Loop cut-off `Ret` before a group barrier → hang | `emit/mod.rs:124-169`, `VICTORY_GROUP_SYNC=2` default | Try `VICTORY_GROUP_SYNC=1` if hangs appear |
| 64-bit typed/heap atomics | `lower.rs:9535-9585` | Check VKD3D-Proton log for missing `shaderImageInt64Atomics` |
| Media Foundation (cutscenes) | `victory-hle/src/modules/media.rs` | GE-Proton has gstreamer; check logs if video fails |
| `ReadProcessMemory` syscalls per copy | `victory-gpu/src/host.rs:8274` | Script sets `VICTORY_COPY_PLAIN=1` |

## 7. Order of work

1. **Now**: first run `./scripts/run_b580.sh --debug --exe <title exe>` → `logs/last_run.log`. Look for: `host wave lanes`, `GPU upload heaps`, the adapter, VKD3D `err:`/`fixme:`, PSO failures, `device removed`.
2. Adapter selection in `host.rs` (§1) — small, safe.
3. Shader wave fixes (§2) + FP64 (§3) — after the log confirms which pipelines fail on ANV.
4. RT stub (§4), VRAM ceiling (§5).
5. Fix Linux-host test build (cfg gating) so `cargo test --workspace` is meaningful.

Each step: short plan citing `logs/`, edit, then `cargo xwin build --release --target x86_64-pc-windows-msvc -p victory` and `cargo test --workspace`. All behaviour changes behind `VICTORY_INTEL_B580=1` / `VendorId == 0x8086`.

> [!IMPORTANT]
> `VICTORY_INTEL_B580` is exported by the launcher but **no code reads it yet**. It becomes active with the changes in §1-§5.
