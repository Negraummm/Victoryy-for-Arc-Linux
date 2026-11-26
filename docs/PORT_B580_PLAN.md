# PORT_B580_PLAN — victory-fork on Arch Linux + Intel Arc B580 (Xe2 / Battlemage)

Local technical plan & engineering log (excluded from git via `.git/info/exclude`).
Updated: **2026-11-26** — Branch `port/linux-intel-b580`.
No proprietary game files were accessed or stored in this repository.

---

## 0. Verified Environment

| Item | State |
|---|---|
| OS / Kernel | Arch Linux x86_64, `7.3.6-zen1-1-zen` (`xe` DRM driver, `vm.max_map_count = 2147483642`) |
| GPU | Intel Arc B580 (`8086:e20b`, Xe2-HPG / Battlemage, 12 GB VRAM, ReBAR active) |
| Graphics Stack | Mesa ANV `26.3.1` + VKD3D-Proton `v3.1-83` (via `GE-Proton11-14` + `umu-run 1.4.4`) |
| Toolchain | `rustup` 1.98.1 (`x86_64-pc-windows-msvc`), `cargo-xwin 0.24.1` |
| Controller | 8BitDo Ultimate 2C Wireless (`2dc8:310a`: `if00 -> xpad`, `if01/if02 -> usbhid`; `/dev/input/event31` + `/dev/input/js0`) |
| Objective (Current Phase) | **100% Raster, NO Ray Tracing, stable playable target up to 30 FPS**, full 8BitDo Ultimate 2C support |

---

## 1. Root Causes Proven from Real Run Logs (`logs/last_run.log` & `logs/steam-0.log`)

1. **4–18 s/frame stalls (0–1 FPS):**
   - `PROTON_LOG=1` forced Wine `WINEDEBUG=+seh,+unwind,...` while `victory-gpu/src/watch.rs` intentionally generates ~1,500–2,000 `PAGE_READONLY` (`0xc0000005`) write-watch exceptions/second → **155,616 synchronous exception backtraces (264 MB / 2.6M lines in ~90 s)**.
   - `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` + `VKD3D_DEBUG=warn` + `VKD3D_SHADER_DEBUG=fixme` ran on every draw call.
   - `dxgi.rs:236` defaulted to **4K (`3840x2160`)** swapchain, and VKD3D-Proton detected ReBAR (`vkd3d_memory_info_upload_hvv_memory_properties: using DEVICE_LOCAL | HOST_COHERENT for UPLOAD`) placing gigabytes of CPU-side `UPLOAD` staging/shadow buffers inside the 12 GB VRAM → **394 `vkd3d_allocate_device_memory: Memory allocation failed, falling back to system memory`** stalls starting at cutscene entry (`t=183.687s`).
   - `VICTORY_PIPELINE_WAIT_MS` defaulted to `500 ms` per frame (`pipeline/make.rs:104`), and async/pipelined runtime switches (`VICTORY_ASYNC_SUBMIT`, `VICTORY_QUEUE2`, `VICTORY_INDIRECT_WINDOW`, `VICTORY_INDIRECT_GATHER`, `VICTORY_LEVELS_ON_DEMAND`, `VICTORY_LIGHT_REFRESH`, etc.) were unset.

2. **Black 3D geometry in the cutscene (`482–532 draws/frame` vs `3,600–7,100` on RTX 4070):**
   - **Xe2 SIMD16 vs SIMD32 wave mismatches (`victory-shader/src/emit/lower.rs`)**: Without DXIL `WaveSize(32)`, Mesa ANV compiles compute shaders in SIMD16. `console_lanes` omitted `v_permlane16_b32`/`v_permlanex16_b32` (reading non-existent lanes 16..31) and `v_readfirstlane_b32`; multi-wave LDS compute shaders and wave-op compute shaders lacked `WaveSize(32)`; unsplit Wave64 CS emitted `WaveSize(64)` (rejected by ANV `maxSubgroupSize == 32` → `Invalid shader`); PS quad `ds_swizzle` used `waveReadLaneAt` instead of `quadReadLaneAt` (undefined helper lanes in SPIR-V).
   - **No hardware FP64 on Arc B580 (`lower.rs:2021`, `shader.rs:457`)**: `active_f64_sum` emitted `TypeDef::Double` (`makeDouble`/`waveActiveOp.f64`/`splitDouble`) and `flags::DOUBLES`, and `shader.rs` never cleared `flags::DOUBLES` after DCE.
   - **Inherited `VKD3D_CONFIG=dxr11,force_static_cbv`**: Overrode `run_b580.sh`'s `${VKD3D_CONFIG:-nodxr}`. `force_static_cbv` conflicts with `victory-gpu`'s `DATA_VOLATILE`/`DESCRIPTORS_VOLATILE` root descriptors, risking stale/zero constant buffers, while `dxr11` kept host DXR enabled.
   - **VRAM exhaustion (394x OOM fallbacks)** starved texture uploads and render targets at cutscene start.
   - **Unbuilt BVH / RT trace shaders**: `VICTORY_BVH_BUILDER=0` disabled only `XboxBvhBuilder`, while the 64 `image_bvh*` trace shaders still executed 28-dword raw title-memory traversals (`t254`/`u253`, `INT64`) over unbuilt structures.

3. **8BitDo Ultimate 2C (`2dc8:310a`) not responding:**
   - `if00` binds to Linux `xpad` (`/dev/input/event31`, `/dev/input/js0`), while `if01`/`if02` are vendor `usbhid` (`hidraw5`/`hidraw10`). Without `PROTON_PREFER_SDL=1`, Wine's `winebus`/`dinput` probed vendor hidraw usages (`fixme:dinput:hid_joystick_device_try_open` x60+), `winexinput.sys` loaded 3.7 s late, and `xalia.exe` ran concurrently polling SDL3/dinput8/XInput.
   - `crates/victory-hle/src/modules/gameinput.rs` (`Host::pad`) polled exclusively `XInputGetState` with no fallback backend (`winmm!joyGetPosEx`) and zero backend/slot diagnostics; if a phantom XInput slot claimed slot 0, the keyboard `FALLBACK` pad was also disconnected.

4. **Actual role of `VICTORY_COPY_PLAIN=1` and `VICTORY_BVH_BUILDER=0`:**
   - `VICTORY_COPY_PLAIN=1` (`plaincopy.rs`) does **NOT** disable texture deswizzling (which happens in `texture.rs` + `victory-formats/src/texture.rs` + `xg.rs`). It replaces `ReadProcessMemory` syscalls with an in-process VEH-guarded `rep movsb`, which is beneficial under Wine once `PROTON_LOG=1` (`+seh,+unwind`) is disabled.
   - `VICTORY_BVH_BUILDER=0` (`pipeline.rs:374`) only keeps `XboxBvhBuilder` off; it did not stub `image_bvh*_intersect_ray` trace shaders until `VICTORY_NO_RT=1` was added.

---

## 2. Implemented Changes (Phases 1–4 — All Isolated Behind `VICTORY_INTEL_B580=1` / `VendorId == 0x8086` / `VICTORY_NO_RT=1`)

### Phase 1 — Clean Runtime, No-RT Enforcement & Direct Logging
- **`scripts/run_b580.sh`**:
  - Strictly separates `--fast` (unsets `VK_INSTANCE_LAYERS`, `VKD3D_DEBUG`, `VKD3D_SHADER_DEBUG`, `PROTON_LOG`, sets `WINEDEBUG=-all`, enables MangoHud + gamemode + all verified async/caching/VRAM switches) from `--debug` (controlled `WINEDEBUG`, `VKD3D_DEBUG=warn`, `VKD3D_SHADER_DEBUG=fixme`, direct `VICTORY_LOG_FILE=logs/victory.log`, opt-in `--vk-validate` for Khronos validation).
  - Explicitly overrides `VKD3D_CONFIG="nodxr,no_upload_hvv"` (prevents inherited `dxr11,force_static_cbv` from leaking in).
  - Sets `PROTON_SET_GAME_DRIVE=0` (silences harmless `/home` parent game-drive warning), `VICTORY_NO_RT=1`, `VICTORY_BVH_BUILDER=0`, `VICTORY_DISPLAY_MODE=1920x1080`, `VICTORY_LEVELS_ON_DEMAND=1`, `VICTORY_TEXTURE_BACK=1`, and persistent shader caches (`~/.cache/victory-mesa`, `~/.cache/victory-vkd3d`, `~/.cache/victory-b580`).
- **`crates/victory-core/src/logging.rs`**:
  - Added optional `VICTORY_LOG_FILE` file sink alongside stderr so `victory.exe` tracing always lands in `logs/victory.log` under Proton/umu-run.
- **`crates/victory-gpu/src/pipeline.rs`**:
  - `builder_runs()` respects `victory_shader::emit::no_rt()` (`false` in No-RT mode).

### Phase 2 — Shader Fixes (Xe2 WaveSize, No-FP64, Safe No-RT BVH Stub, LDS CAS Cap) & GPU Adapter/VRAM
- **`crates/victory-shader/src/emit/mod.rs`**, **`lower.rs`**, **`intersect.rs`**, **`shader.rs`**, **`bitcode/opt.rs`**:
  - Added `intel_b580()` / `set_intel_b580()`, `host_doubles()` / `set_host_doubles()`, and `no_rt()` — all baked into `translation_fingerprint()` so B580 caches never collide with NVIDIA/AMD caches.
  - **Wave/SIMD16→32 (`lower.rs`)**: Added `v_permlane*` (and `v_readfirstlane_b32` under B580) to `console_lanes`; emit `WaveSize(32)` for B580 compute shaders with LDS or `WAVE_OPS` (leaving pure ALU/memory CS unconstrained for SIMD16); cleanly reject unsplit Wave64 CS (`wave > host_max_wave()`) instead of emitting invalid `WaveSize(64)`; use `quadReadLaneAt` (`quad_pick`) for PS quad `ds_swizzle` on B580.
  - **No-FP64 (`lower.rs`, `bitcode/opt.rs`, `shader.rs`)**: Emulated `active_f64_sum` in f32 via exact integer IEEE-754 `f64_to_f32_bits` + `waveActiveOp.f32` + new `f32_bits_to_f64_bits` when `!host_doubles()`, and tracked `Usage::doubles` to strip `flags::DOUBLES` after DCE.
  - **Safe No-RT BVH Stub (`intersect.rs`)**: When `no_rt()`, `Lower::bvh` returns `bvh::NONE` (`0xFFFF_FFFF` × 4) for box nodes `(ptr & 6) == 4` (popping traversal stacks immediately) and `bvh::MISS` for leaves, with zero `SLOT_MEMORY`/`SLOT_FAULTS`/`INT64` overhead.
  - **LDS Float Atomic Cap (`lower.rs`)**: Added `new == old` short-circuit + 65,536-iteration cap on `lds_float_min_max` CAS loop under B580 to prevent Xe2 subgroup livelock.
- **`crates/victory-gpu/src/host.rs`**, **`shadow.rs`**, **`resource.rs`**:
  - Added explicit discrete hardware adapter selection (`pick_hardware_adapter` / `choose_adapter_index`) preferring discrete `VendorId == 0x8086` (`Arc B580`) and rejecting software adapters (WARP/llvmpipe), plus auto-detection of `VendorId == 0x8086` and `D3D12_FEATURE_D3D12_OPTIONS::DoublePrecisionFloatShaderOps` reporting to `victory-shader`.
  - Tuned 12 GB VRAM headroom under `intel_b580()`: `vram_idle_ms` thresholds `70%/80%`, card-buffer ceiling `88%` (`VICTORY_CARD_CEILING_PCT`), texture room default `85%`.

### Phase 3 — Eliminating 4–18 s Stalls (30 FPS Raster Target)
- Removed `PROTON_LOG=1` (+seh/+unwind), `VK_LAYER_KHRONOS_validation`, `VKD3D_DEBUG`, `VKD3D_SHADER_DEBUG` from `--fast`.
- Eliminated 394x VRAM OOM spills via `VKD3D_CONFIG=nodxr,no_upload_hvv`, `VICTORY_DISPLAY_MODE=1920x1080`, `VICTORY_LEVELS_ON_DEMAND=1`, `VICTORY_CARD_BUFFERS_MB=768`, and earlier VRAM eviction thresholds.
- Enabled verified async/pipelined execution & fast refresh switches in `--fast` (`VICTORY_ASYNC_SUBMIT=1`, `VICTORY_QUEUE2=1`, `VICTORY_RELAY=2`, `VICTORY_LATE_WAIT=3`, `VICTORY_WIDE_BACK=1`, `VICTORY_JOIN_PARTS=1`, `VICTORY_BACK_OWN_VIEW=1`, `VICTORY_INDIRECT_WINDOW=1`, `VICTORY_INDIRECT_GATHER=1`, `VICTORY_TEXTURE_NO_WAIT=1`, `VICTORY_COPY_PLAIN=1`, `VICTORY_FILLS_PLAIN=1`, `VICTORY_STEP_INDEX=1`, `VICTORY_ABSENT_ONCE=1`, `VICTORY_ABSENT_MS=told`, `VICTORY_LIGHT_REFRESH=1`, `VICTORY_CARD_HASH_LEN=1`, `VICTORY_CARD_REHASH_RUNS=1`, `VICTORY_CARD_CHANGED_LIST=1`, `VICTORY_PIPELINE_WAIT_MS=24`).

### Phase 4 — 8BitDo Ultimate 2C (`2dc8:310a`) & Release Keyboard Fallback
- **`crates/victory-hle/Cargo.toml`**, **`crates/victory-hle/src/modules/gameinput.rs`**:
  - Added secondary **`winmm.dll` (`joyGetPosEx` / `joyGetDevCapsW`)** backend behind `VICTORY_INTEL_B580=1` (or `VICTORY_INPUT_WINMM=1`) whenever `XInputGetState` does not expose a slot, with 6-axis Xbox/8BitDo (`2dc8:310a`) axis/trigger/POV/button mapping.
  - Added concise state-change-only logging (`gamepad connected`, `gamepad disconnected`, `first live gamepad input received`) with zero per-frame spam.
  - Enabled release-build focused keyboard fallback coexistence (`VICTORY_KEYBOARD_COEXIST`, default on under `VICTORY_INTEL_B580=1`) so `Enter=A`, `Y=Y`, arrows/WASD remain usable even if a phantom XInput slot claims slot 0, without interfering with active physical sticks/triggers.
  - Added opt-in `VICTORY_AUTO_PRESS_A=1` (off by default, works in release builds).
- **`scripts/run_b580.sh`**:
  - Exports `PROTON_PREFER_SDL=1`, `PROTON_USE_XALIA=0`, `SDL_GAMECONTROLLER_USE_BUTTON_LABELS=0`.

---

## 2b. Sweep 2 — GPU Saturation, 3D Models & Textures Unblock (Proven from `logs/victory.log` & `logs/last_run.log`)

### Forensic Root-Cause Autopsy (Zero Guessing — All Proven by Logs + `vkd3d-compiler`)
1. **100% of Indirect 3D Draws Dropped (`2,870–6,412 indirect/frame` dropped!):**
   - `crates/victory-gpu/src/indirect.rs:39-225` (`SOURCE`) failed under Wine's `d3dcompiler_47.dll` (`libvkd3d-shader-1.dll`) for **three** independent reasons:
     - `E5005: Method 'InterlockedOr' is not defined on type 'RWByteAddressBuffer'` (lines 170, 182, 200, 201).
     - `E5017: Unhandled attribute 'allow_uav_condition'` (line 171).
     - `W5302: Ignoring unknown attribute "RootSignature"` (omits `RTS0` chunk → `CreateRootSignature(0, bytes)` fails with `0x80004005` / `vkd3d result -1`).
   - Result: `no argument clamp: indirect execution dropped` → **zero indirect 3D geometry/mesh/compute passes executed**.
2. **VRAM Buffer Copies Completely Disabled (`0 copies 0 MB`) + `685.4 MB/frame` CPU Memcmp + Phantom 1 GB VRAM Lockout:**
   - `crates/victory-gpu/src/host.rs:2093-2202` (`CARD_COMPARE` / `CARD_COMPARE_WIDE`) failed under Wine's `d3dcompiler_47.dll` (`E5005: Method 'Load4' is not defined on type 'RWByteAddressBuffer'` + ignored `[RootSignature(RS)]`). `CARD_FETCH` (`host.rs:2316`) also used `RWByteAddressBuffer.{Load,InterlockedAdd}`.
   - Result: `host.card_ready() == false` → CPU burned **507–946 ms/frame copy-back + 440–1,777 ms/frame upload** checking `685.4 MB/frame`.
   - Worse: `shadow.rs:273` (`card_room_kept`) STILL reserved **1,024 MB** of VRAM budget even while `card_ready() == false`! Combined with `targets_room_kept()` and the 85% cap, `resource::room()` returned `false` at only `7,055 / 10,134 MB` real DXGI VRAM (with >3 GB free), starving **56,121 queued texture slots**.
3. **Depth-Plane Blit from Colour Twins Disabled (`host.rs:1471`):**
   - `PLANE_STEPS` / `PLANE_FLOATS` (`host.rs:1336-1351`) compiled under `vkd3d-shader`, but `[RootSignature(RS)]` was ignored (`W5302`), so `device.CreateRootSignature(0, &ps[..])` failed (`err:vkd3d-proton:d3d12_root_signature_create_from_blob: Failed to parse root signature, vkd3d result -1`).
4. **50 Compute Shaders Killed by `WaveSize(64)` Regression (`532 → 134 draws/frame`, 100% black screen):**
   - Previous patch in `crates/victory-shader/src/emit/lower.rs:1361,1370,2404` set `needs_wave = s.lds_dwords > 0` and included `v_readfirstlane_b32` for `Wave64` multi-wave shaders (which already have explicit `s_barrier`), AND returned `Err("wave64 compute shader exceeds host max wave size")` inside `Lower::run()` — **short-circuiting `emit/mod.rs:367-514`'s entire Wave64→Wave32 retry loop** (`without_early_outs`, `without_skips`, `with_local_waves`).
5. **Refused Mesh Shading PSO (`host.rs:592`):**
   - VKD3D-Proton refused `[mesh f5e50eb2108c425b, pixel ce3f0432a08f1d35]` with `E_INVALIDARG`: `Enabling blending on RT 2 with format DXGI_FORMAT_R8_UINT`.
6. **CPU Stalls & Thread Crashes:**
   - `texture.rs:415` (`no_wait()`) was off in `--debug`, causing **`895.4 ms/frame`** waiting on title memory remaps.
   - `pipeline/make.rs:303` (`victory-pipelines-*` workers) hit **4× Wine `stack overflow`** on default 2 MiB stacks during large shader optimization.
   - Note on telemetry: MangoHud's `VRAM: 0.0 GiB` is a **known MangoHud bug with the Linux `xe` driver**; real DXGI VRAM (`video_memory_line` / `[B580-PROFILE]`) showed healthy `6,704–7,055 MB / 10,134–10,590 MB` with **0 OOM errors**.

### Implemented Fixes (Sweep 2)
- **`crates/victory-gpu/src/host.rs`**:
  - Added `root_signature_from_params`, `root_constants_param`, `root_descriptor_param` using `D3D12SerializeVersionedRootSignature` — eliminates all runtime `[RootSignature(RS)]` blob extraction failures on Wine/VKD3D-Proton.
  - Rewrote `CARD_COMPARE`, `CARD_COMPARE_WIDE`, and `CARD_FETCH` to `StructuredBuffer<uint4>` / `RWStructuredBuffer<uint4>` / `RWStructuredBuffer<uint>` + free-function `InterlockedAdd` (all verified `EXIT=0` via `vkd3d-compiler`), routed through `compile()` (logging error blobs on failure) + explicit root signatures.
  - Fixed `PlanePass::make` (`PLANE_STEPS`/`PLANE_FLOATS`) to build its pixel-visible `SRV(t0)` descriptor-table root signature via `root_signature_from_params`.
  - Wired low-overhead `VICTORY_PROFILE_FRAME=1` (`[B580-PROFILE]` every 2 s in `Meter::frame`) reporting CPU breakdown, GPU wait, draw/drop counts, card copies, texture queue, and real DXGI VRAM (`QueryVideoMemoryInfo`).
- **`crates/victory-gpu/src/indirect.rs`**:
  - Rewrote `SOURCE` `budget` to `RWStructuredBuffer<uint>` with standard `InterlockedOr`/`InterlockedCompareExchange`/`InterlockedMax`/`InterlockedAdd`, replaced `[allow_uav_condition] while` with bounded `[loop] for (attempt < 65536u)` (verified `EXIT=0` via `vkd3d-compiler`), and built the 5-param root signature via `host::root_signature_from_params` (restores all 2,870–6,412 indirect draws/frame!). Updated `compile_cs` in WARP tests to match.
- **`crates/victory-shader/src/emit/lower.rs`**:
  - Scoped B580 `v_readfirstlane_b32` and multi-wave `s.lds_dwords > 0` `WaveSize(32)` pinning strictly to `!x.native.wave64` (Wave32 shaders), kept `one_wave && s.lds_dwords > 0` for Wave64, and removed the premature `Err("wave64 compute shader exceeds host max wave size")` inside `Lower::run()` so `emit/mod.rs`'s full Wave64→Wave32 retry loop runs normally.
- **`crates/victory-gpu/src/pipeline/host.rs`**, **`make.rs`**, **`library.rs`**:
  - Added `sanitize_blend_for_integer_rts` (behind `intel_b580()`) disabling `BlendEnable`/`LogicOpEnable` on integer (`_UINT`/`_SINT`) RTs for both mesh and graphics PSOs (plus unit test).
  - Increased `victory-pipelines-*` worker stack size to `8 MiB` (`.stack_size(8 << 20)`).
  - Logged exact `HRESULT` when `CreatePipelineLibrary(&[])` is refused by VKD3D-Proton.
- **`crates/victory-gpu/src/shadow.rs`**, **`resource.rs`**, **`texture.rs`**:
  - `shadow::card_room_kept()` returns `0` whenever `!host.card_ready()` (prevents phantom 1 GB VRAM reservations); raised B580 `VICTORY_CARD_CEILING_PCT` default `88 → 92`.
  - Restored `resource::room_percent()` default `85 → 90` so queued textures use real free VRAM.
  - Defaulted `texture::no_wait()` to `true` under `intel_b580()` (unless `VICTORY_TEXTURE_NO_WAIT=0`).
- **`scripts/run_b580.sh`**:
  - Enabled all proven CPU→GPU unblock & card-buffer flags (`VICTORY_CARD_HASH_WIDE=1`, `VICTORY_WIDE_MERGE=1`, `VICTORY_CARD_BUFFERS_MB=1024`, `VICTORY_TEXTURE_NO_WAIT=1`, `VICTORY_RELAY=2`, `VICTORY_LATE_WAIT=3`, `VICTORY_ASYNC_SUBMIT=1`, `VICTORY_INDIRECT_WINDOW=1`, `VICTORY_INDIRECT_GATHER=1`, etc.) in **both** `--debug` and `--fast`; defaulted `VICTORY_QUEUE2=0` (opt-in); enabled `VICTORY_PROFILE_FRAME=1` in both modes (`logs/victory.log` in `--debug`, `logs/victory_fast.log` in `--fast`).

---

## 3. Deferred to Future Phase (Post-30 FPS Raster Milestone)

> [!IMPORTANT]
> **Ray Tracing / DXR is intentionally OFF in this milestone.**
> Once 100% rasterized rendering runs cleanly at ~30 FPS with full controller support on Arc B580:
> 1. Re-enable BVH traversal (`VICTORY_NO_RT=0`, `VICTORY_BVH_BUILDER=1`) and profile `XboxBvhBuilder` Wave64→Wave32 compute shaders on Xe2.
> 2. Measure cost of `Lower::bvh` inline DXIL ray/box/triangle tests vs Vulkan KHR ray-query acceleration on Mesa ANV Battlemage.
> 3. Optionally evaluate ambient/probe raster fallback lighting for shadowed interiors if upstream remains unlit without RT bounce light.
> 4. Phase 2 native Linux ELF (`x86_64-unknown-linux-gnu`) + Linux-host `#[cfg(windows)]` test gating cleanup in `victory-loader`/`victory-gpu`.
