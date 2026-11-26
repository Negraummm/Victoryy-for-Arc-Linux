# Port 100% Nativo Arch Linux (`x86_64-unknown-linux-gnu`) — Intel Arc B580 (Xe2 / Vulkan)

**Branch:** `port/native-arch-linux-b580` (ramificada de `port/linux-intel-b580` em `f0b14c2`)
**Alvo:** Executável binário ELF nativo `target/x86_64-unknown-linux-gnu/release/victory` — **ZERO** Wine, Proton, `umu-run`, `cargo-xwin`, `WINEPREFIX`, `d3dcompiler_47.dll` ou VKD3D-Proton.

---

## 1. Inventário do Hardware e Ambiente Arch Linux Verificado

| Componente | Especificação Verificada no Host |
|---|---|
| **SO / Kernel** | Arch Linux `7.3.6-zen1-1-zen` x86_64 (`xe` kernel driver) |
| **GPU Alvo** | Intel Arc B580 (Battlemage G21, Xe2-HPG, PCI `8086:e20b`, **12 GB VRAM**) |
| **Driver Vulkan** | Mesa ANV `26.3.1-arch1.3`, **Vulkan 1.4.363** (`VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`) |
| **Subgroup / Wave** | `subgroupSize = 32`, `minSubgroupSize = 16`, `maxSubgroupSize = 32`, `subgroupSizeControl = true` |
| **Extensões Vulkan Confirmadas** | `VK_KHR_dynamic_rendering`, `VK_KHR_synchronization2`, `VK_KHR_timeline_semaphore`, `VK_KHR_push_descriptor`, `VK_EXT_descriptor_indexing`, `VK_EXT_descriptor_buffer`, `VK_EXT_memory_budget`, `VK_EXT_mesh_shader`, `VK_EXT_subgroup_size_control`, `VK_EXT_robustness2`, `VK_EXT_extended_dynamic_state{,2,3}`, `VK_EXT_vertex_input_dynamic_state`, `VK_EXT_custom_border_color`, `VK_KHR_wayland_surface`, `VK_KHR_xcb_surface`, `VK_KHR_xlib_surface` |
| **Userfaultfd** | `vm.unprivileged_userfaultfd = 0` no Arch padrão → `mprotect(PROT_READ)` + `SIGSEGV` (`SA_SIGINFO \| SA_ONSTACK`) como padrão automático, com `userfaultfd` (`UFFDIO_WRITEPROTECT`) ativado automaticamente quando permitido ou sob `VICTORY_LINUX_WATCH=uffd` |
| **Controle Físico** | 8BitDo Ultimate 2C (`2dc8:310a`) via `/dev/input/event*` (`evdev` + `xpad`) |
| **Bibliotecas Nativas Instaladas** | `vulkan-intel 26.3.1`, `vulkan-icd-loader 1.4.363`, `vulkan-validation-layers 1.4.363`, `vkd3d 2.1` (`/usr/lib/libvkd3d-shader.so.1.19.0`, tradutor DXIL→SPIR-V nativo sem Wine), `shaderc 2026.4`, `spirv-tools 1.4.363` (`spirv-val`), `libevdev 1.14`, `liburing 2.15`, `pipewire 1.6.11`, `alsa-lib 1.2.16`, `wayland 1.26`, `libxcb 1.17` |

*(Nenhuma instalação adicional via `pacman` é necessária neste ambiente; para reprodução em um Arch limpo: `sudo pacman -S --needed vulkan-intel vulkan-icd-loader vulkan-validation-layers vkd3d spirv-tools libevdev liburing pipewire pipewire-alsa alsa-lib wayland libxcb`.)*

---

## 2. Inventário Forense do Workspace (Fase 0)

Total do workspace: **134.215 linhas Rust** em 10 crates.

| Crate | LOC | Refs `windows`/`windows-sys` | `extern "system"` (→ `extern "win64"`) | Estado Inicial Linux | Ação no Port Nativo |
|---|---:|---:|---:|---|---|
| `victory-core` | 472 | 0 | 0 | 100% Linux (11 testes OK) | Manter |
| `victory-pe` | 758 | 0 | 0 | 100% Linux | Manter |
| `victory-formats` | ~3.5k | 0 | 0 | 100% Linux (25 testes OK) | Manter |
| `victory-pipeline` | 182 | 0 | 0 | 100% Linux (4 testes OK) | Manter |
| `victory-game` | ~0.5k | 0 | 0 | 100% Linux (3 testes OK) | Manter |
| `victory-shader` | ~32k | 12 (`host.rs`, `validator.rs`, testes) | 0 | 175 testes OK em Linux; feature `host` puxa `windows` | Isolar feature `host` no Windows + adicionar `src/spirv.rs` (DXIL→SPIR-V via `libvkd3d-shader.so.1` + sanitizador B580 Wave32/No-FP64/No-RT) |
| `victory-loader` | 3.489 | 44 | 10 | Apenas `prepare.rs`/`resolve.rs` no Linux | Adicionar runtime nativo Linux (`linux.rs`, `seh_linux.rs`): `mmap` PE32+, relocações `DIR64`, tabela de exports, `ThunkBlock` executável (`extern "win64"`), TEB/PEB em `gs:` (`ARCH_SET_GS`), `sigaltstack` de 2 MiB + `sigaction` prioritário (`plaincopy` → `watch` → `SIGILL` Zen 2 `clzero`/`monitorx`/`mwaitx`/`clwb`/`sse4a` → SEH `.pdata` + crash log) |
| `victory-hle` | ~16k | 62 | 559 | Compila parcialmente; `host.rs` retorna `None`; `xmem`/`files`/`dstorage`/`apu`/`media`/`net`/`lifecycle` restritos a Windows | Migrar 559 `extern "system"` → `extern "win64"`; criar PAL Linux (`pal/linux.rs`): VMA `mmap`/`memfd_create`, `futex` sync, threads+TEB, `clock_gettime`, VFS case-insensitive em cache, `evdev` 8BitDo Ultimate 2C, `pread`/`io_uring` DirectStorage, `cpal` PipeWire/ALSA, resolver Win32/UCRT/ntdll/ws2_32/bcrypt nativo |
| `victory-gpu` | ~44k | 397 | 244 | Frontend D3D12.X quase todo portável (apenas 3 erros em `resource.rs`); backend D3D12 Windows-only | Migrar 244 `extern "system"` → `extern "win64"`; portar `watch.rs` (`mprotect`+`SIGSEGV` lock-free + `userfaultfd` opcional) e `plaincopy.rs` (System V `global_asm!` + `process_vm_readv`); implementar backend **Vulkan 1.3 nativo (`src/vulkan/`)** via `ash` + `naga` (WGSL→SPIR-V para todos os shaders internos) + `winit` |
| `apps/victory` | 1.947 | 0 | 0 | `run.rs` devolve erro no Linux; `translate.rs` importa `victory_shader::emit::host` | Habilitar `run.rs` no Linux (`#[cfg(any(windows, target_os = "linux"))]`), adaptar `translate.rs` para validar SPIR-V nativamente no Linux |

### Detalhe Crítico de ABI: `extern "system"` vs `extern "win64"`
Em `x86_64-pc-windows-msvc`, `extern "system"` equivale a `extern "win64"`. Em `x86_64-unknown-linux-gnu`, `extern "system"` vira **System V AMD64 (`rdi/rsi/rdx/rcx/r8/r9`)**, quebrando todas as 813 chamadas do binário PE64 guest (que usa **Microsoft x64 ABI: `rcx/rdx/r8/r9`, shadow space de 32 bytes, `xmm6..xmm15` callee-saved**). Todas as interfaces expostas ao guest em `victory-loader`, `victory-hle` e `victory-gpu` são convertidas para **`extern "win64"`**, mantendo compatibilidade binária idêntica em Windows e Linux.

### Shaders Internos de `victory-gpu` (Zero `d3dcompiler_47.dll`)
Todos os shaders internos que antes dependiam de `D3DCompile` em tempo de execução (`host.rs`: `PLANE_*`, `CARD_COMPARE`, `CARD_COMPARE_WIDE`, `CARD_FETCH`; `indirect.rs`: `SOURCE`/`CHECK_SOURCE`; `inplace.rs`: `SOURCE`; `queue2.rs`: `SLOW_STORE`) são reescritos em **WGSL nativo** otimizado para Intel Xe2 (Wave32) e compilados em memória para SPIR-V pelo **`naga`** (100% Rust puro, validado via `naga::valid::Validator` e `spirv-val`).

---

## 3. Arquitetura das Fases 1 a 6

1. **Fase 1 — Fundação Multiplataforma (`Cargo.toml` + `extern "win64"` + PAL):** Isolar dependências Linux (`ash`, `naga`, `libc`, `winit`, `raw-window-handle`, `evdev`, `libloading`, `cpal`, `io-uring`), migrar ABI guest para `extern "win64"`, corrigir `victory-shader`/`victory-gpu`/`apps/victory` para `cargo check --workspace` verde em Linux.
2. **Fase 2 — Runtime Nativo PE64 + HLE (`victory-loader` + `victory-hle`):** Loader `mmap` + relocações + exports + `ThunkBlock` + TEB/PEB em `gs:` (`ARCH_SET_GS`) + `sigaltstack` 2 MiB + dispatcher `SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE` + `clzero`/`monitorx`/`mwaitx`/`clwb`/`sse4a` + SEH `.pdata` + VMA `mmap`/`memfd_create` (`xmem.rs`) + `futex` sync + VFS case-insensitive (`files.rs`) + resolver Win32/UCRT/ntdll nativo (`host.rs`).
3. **Fase 3 — Memória de GPU & Write-Watch (`watch.rs`, `plaincopy.rs`):** `mprotect(PROT_READ)` + handler `SIGSEGV` *async-signal-safe* com bitset atômico lock-free + `userfaultfd` (`UFFDIO_WRITEPROTECT`) opcional via `VICTORY_LINUX_WATCH=auto|uffd|sigsegv`; `plaincopy.rs` em System V `global_asm!` + `process_vm_readv`.
4. **Fase 4 — Periféricos Nativos (`gameinput.rs`, `dstorage.rs`, `audio`):** `evdev` direto em `/dev/input/event*` com hotplug para 8BitDo Ultimate 2C (`2dc8:310a`) + teclado/mouse `winit`; DirectStorage via `pread` (`FileExt::read_at`) + `io_uring` opcional; áudio nativo PipeWire/ALSA via `cpal` com clock fallback não-bloqueante.
5. **Fase 5 — Backend Vulkan 1.3 Nativo para Arc B580 (`victory-gpu/src/vulkan/` + `victory-shader/src/spirv.rs`):** Seleção explícita `vendorID == 0x8086`, separação rígida `DEVICE_LOCAL` (12 GB VRAM) vs staging `HOST_VISIBLE` em RAM de sistema, timeline semaphores, `VK_EXT_memory_budget` no `[B580-PROFILE]`, `VK_EXT_descriptor_indexing` bindless, `VkPipelineCache` persistente + workers com pilha de 8 MiB + sanitização de blend em attachments inteiros (`*_UINT`/`*_SINT`) + `requiredSubgroupSize = 32`, DXIL→SPIR-V via `libvkd3d-shader.so.1` + WGSL→SPIR-V via `naga`, janela nativa Wayland/X11 (`winit`).
6. **Fase 6 — Integração End-to-End, Runner Nativo e Validação:** `cargo build --release --target x86_64-unknown-linux-gnu -p victory`, `cargo test --workspace`, verificação `file`/`ldd` do ELF nativo e script `scripts/run_native_b580.sh`.

---

## 4. Resultados de Validação (Fase 6 Concluída)

### Binário ELF Nativo Verificado
- **Comando de build:** `cargo build --release --target x86_64-unknown-linux-gnu -p victory`
- **Artefato:** `target/x86_64-unknown-linux-gnu/release/victory` (`50 MiB`, release com `debug_info`)
- **`file`:** `ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), dynamically linked, interpreter /lib64/ld-linux-x86-64.so.2, for GNU/Linux 4.4.0`
- **`ldd`:** apenas `linux-vdso.so.1`, `libgcc_s.so.1`, `libm.so.6`, `libc.so.6` e `/lib64/ld-linux-x86-64.so.2` (bibliotecas Vulkan, `libvkd3d-shader.so.1`, Wayland/X11 e PipeWire/ALSA carregadas dinamicamente via `dlopen`). **Zero dependências de Windows, Wine, Proton, `umu-run`, `d3dcompiler_47.dll` ou VKD3D-Proton.**

### Matriz de Testes Nativos (`cargo test --target x86_64-unknown-linux-gnu`)

| Crate | Resultado | Destaques Verificados em Hardware Real |
|---|---:|---|
| `victory` | **1 / 1 OK** | CLI nativo (`run`, `translate`, `inspect`, `census`, `config`) |
| `victory-core` | **11 / 11 OK** | Config/paths nativos |
| `victory-formats` | **25 / 25 OK** *(4 ignored)* | Decodificadores BCPack/texturas/containers |
| `victory-game` | **3 / 3 OK** | Descoberta de título e layout |
| `victory-gpu` | **34 / 34 OK** | **Execução real na Intel Arc B580 (`8086:e20b`)**: Vulkan 1.3 `vkQueueSubmit2` + timeline semaphore + compute shader WGSL (`naga` + `spirv-val`), `VK_EXT_memory_budget` >= 8 GiB VRAM, separação VRAM vs staging, sanitização de blend em attachments inteiros (`R8_UINT`), `watch_linux` lock-free + `plaincopy` |
| `victory-hle` | **76 / 76 OK** | PAL Linux (`mmap`/`memfd_create`/`futex`), VFS case-insensitive (`files_linux`), `xmem_linux`, `evdev` 8BitDo Ultimate 2C (`gameinput_linux`), DirectStorage `pread`/`io_uring`, PipeWire/ALSA (`cpal`), 808 exports `extern "win64"` |
| `victory-loader` | **5 / 5 OK** | TEB/PEB em `gs:` (`ARCH_SET_GS`), `ThunkBlock` `extern "win64"`, `sigaltstack` 2 MiB + emulação `SIGILL` de `clzero` (Zen 2) |
| `victory-pe` | **4 / 4 OK** | Parser PE32+ e verificação de overflow RVA→file offset |
| `victory-pipeline` | **4 / 4 OK** | Pipelines e hashes |
| `victory-shader` | **176 / 176 OK** *(2 ignored)* | Tradutor DXIL + compilação nativa DXIL→SPIR-V via `/usr/lib/libvkd3d-shader.so.1` + `spirv-val` + invariantes B580 (Wave <= 32, No-FP64, No-RT) |
| **Total Runtime/Libs** | **339 / 339 OK** | **0 falhas** |

*(Nota sobre `xtask`: os 3 testes de regras unitárias de `xtask` passam; `policy::tests::repository_passes_policy` apenas reporta o limite pré-existente de 512 KiB em `crates/victory-shader/src/emit/lower.rs` e dois arquivos pré-existentes em `diagnostics/timing-run-*.txt`. Nenhum arquivo do port nativo viola a asset-policy.)*

### Escopo Entregue vs. Próxima Iteração de Bring-Up do Jogo
- **100% operacional em Linux nativo:** ELF64, loader PE32+ + relocações + `gs:` TEB/PEB + SEH `.pdata` + `SIGILL` Zen 2, PAL Linux (`mmap`/`memfd_create`/`futex`/threads/VFS/DirectStorage/`evdev`/`cpal`), write-watch lock-free + `plaincopy`, tradutor DXIL→SPIR-V nativo (`libvkd3d-shader.so.1`) + 7 shaders internos WGSL (`naga` + `spirv-val`), dispositivo Vulkan 1.3 na Intel Arc B580 (Wave32, No-FP64, No-RT, 12 GB VRAM budget, `VkPipelineCache` persistente, `winit` Wayland/X11, `[B580-PROFILE]`).
- **Próxima iteração (bring-up de renderização completa de frames):** conectar o replay completo dos command lists gravados de `victory-gpu/src/list.rs` e `draw.rs` (estado gráfico/compute, uploads de textura/buffer do card heap, bindings bindless set 2, `vkCmdBeginRendering` e blit do backbuffer em `PresentX` para a swapchain `winit`) ao `VulkanHost` já inicializado e validado em hardware.

---

## 5. Zeramento de Imports (0 Missing) + Replay Vulkan 1.3 + Boot Real no Arch Linux

### 5.1. Frentes Implementadas
1. **Carregamento Transitivo de DLLs, Ordinais e Forwarders ([`crates/victory-loader/src/linux.rs`](file:///home/ayanami/dev/victory-fork/crates/victory-loader/src/linux.rs), [`apps/victory/src/run.rs`](file:///home/ayanami/dev/victory-fork/apps/victory/src/run.rs)):**
   - Resolução recursiva de exports encaminhados (*forwarded exports*, limite de profundidade 16) e ordinais;
   - Carregamento nativo em ordem topológica (com `DllMain`) das DLLs redistributables MSVC enviadas na pasta do título (`vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`, `concrt140*`, `vccorlib140*`, `vcomp140*`), mantendo `VICTORY_BVH_BUILDER=0` funcional e priorizando DLLs do título sobre stubs de host.
2. **UCRT Nativa Linux em ABI Win64 ([`crates/victory-hle/src/modules/ucrt_linux.rs`](file:///home/ayanami/dev/victory-fork/crates/victory-hle/src/modules/ucrt_linux.rs)):**
   - Cobertura completa de `api-ms-win-crt-*` e `ucrtbase.dll` em `extern "win64"`: runtime/startup (`_initterm`, `_initterm_e`, tabelas `onexit`, `_crt_atexit`, `__p___argc`/`__p___argv` com `G:\game_scarlett_master.exe`, `_errno` thread-local), heap, manipulação de strings estreitas e UTF-16 de 16 bits (`wcs*`/ctype), `FILE*`/`fd` sobre `files_linux` VFS (`_wstat64` de 56 bytes idêntico ao MSVC), `va_list` Win64 (`*const u64`) para `printf`/`scanf` (`__stdio_common_vsprintf*`/`vswprintf*`/`vsscanf`/`vswscanf`), math, convert, time (`MsvcTm` 36 bytes / `MsvcTimeb64` 16 bytes), locale (`MsvcLconv`), e `qsort`/`qsort_s`/`bsearch`/`bsearch_s` invocando comparadores `extern "win64"`.
3. **Win32 / Threadpool / User32 / COM / XAudio2 / Advapi32 / Crypto / MF / Rede ([`crates/victory-hle/src/modules/win32_linux.rs`](file:///home/ayanami/dev/victory-fork/crates/victory-hle/src/modules/win32_linux.rs), [`net_linux.rs`](file:///home/ayanami/dev/victory-fork/crates/victory-hle/src/modules/net_linux.rs), [`kernel.rs`](file:///home/ayanami/dev/victory-fork/crates/victory-hle/src/modules/kernel.rs)):**
   - Threadpool real com workers nativos inicializando TEB `gs:` (`init_guest_thread` + `notify_thread_attach`) e `sigaltstack`;
   - RTL/SEH (`RtlCaptureContext`, `RtlVirtualUnwind`, `RtlUnwind`, `RtlUnwindEx`, `RtlCaptureStackBackTrace`, `RtlPcToFileHeader`, `RaiseException`, VEH), `GetCurrentThreadStackLimits`, `IsProcessorFeaturePresent`, `GetLogicalProcessorInformation`, `GetModuleHandleExW`, Mutex/InitOnce, Global/Local heap, `VirtualQueryEx`;
   - User32, COM (`CoInitializeEx`, `CoCreateGuid` UUIDv4, `StringFromGUID2`), vtable funcional `IXAudio2` exportada em `XAudio2_9.dll!#1` e `XAudio2Create`, Advapi32, BCrypt/Crypt32, Media Foundation, todos os ordinais `#1..#151` + exports nomeados de `WS2_32.dll` e superfície completa de `WINHTTP.dll`;
   - Correção de ABI (`extern "C"` → `extern "win64"`) em `exit`/`abort`/`terminate`/`_invalid_parameter_noinfo_noreturn` e suporte a ordinais + handles sintéticos em `GetProcAddress`.
4. **Replay Vulkan 1.3 + Swapchain `winit` em `PresentX` ([`crates/victory-gpu/src/vulkan/replay.rs`](file:///home/ayanami/dev/victory-fork/crates/victory-gpu/src/vulkan/replay.rs), [`vulkan/window.rs`](file:///home/ayanami/dev/victory-fork/crates/victory-gpu/src/vulkan/window.rs), `list.rs`, `resource.rs`, `pipeline.rs`, `queue.rs`):**
   - Registro lazy de texturas exclusivamente `DEVICE_LOCAL` (`VulkanTexture`), compilação assíncrona DXIL→SPIR-V→`VkPipeline` em workers com pilha de 8 MiB (preservando `Wave32`, `VICTORY_NO_FP64=1`, `VICTORY_NO_RT=1` e sanitização de blend em attachments inteiros);
   - Replay completo de `VkRecordedList`/`VkCmd`: `vkCmdPipelineBarrier2`, uploads via `StagingRing`, `vkCmdCopyBufferToImage`, `vkCmdCopyImage`/`vkCmdBlitImage`, `vkCmdClearColorImage`/`vkCmdClearDepthStencilImage`, `vkCmdBeginRendering`/`vkCmdEndRendering`, `vkCmdPushConstants`, `vkCmdDraw`/`vkCmdDrawIndexed`/`vkCmdDispatch`, `vkQueueSubmit2` + timeline semaphore e `DeferredWrite` bottom-of-pipe;
   - Thread de apresentação `winit 0.30` (Wayland/X11) conectada ao `PresentX` via `VulkanSwapchain::present_resource` (`vkAcquireNextImageKHR` → `vkCmdBlitImage` → `vkQueueSubmit2` → `vkQueuePresentKHR`) + ponte de teclado/foco e persistência de `VkPipelineCache`.

### 5.2. Resultados de Build, Testes e Bind de Imports

- **Build Release ELF64 (`cargo build --release --target x86_64-unknown-linux-gnu -p victory`):** **0 erros**, artefato `target/x86_64-unknown-linux-gnu/release/victory` (`75 MiB`), `ldd` restrito a `linux-vdso.so.1`, `libgcc_s.so.1`, `libm.so.6`, `libc.so.6` e `/lib64/ld-linux-x86-64.so.2`.
- **Suíte de Testes Nativos (`cargo test --target x86_64-unknown-linux-gnu`):** **347 / 347 aprovados, 0 falhas** em todos os 10 crates de runtime/bibliotecas:
  - `victory`: 1/1 | `victory-core`: 11/11 | `victory-formats`: 25/25 *(4 ignored)* | `victory-game`: 3/3 | `victory-gpu`: **35/35** *(inclui novo teste em hardware real na Arc B580: clear 64×64 RGBA8 em VRAM → copy VRAM→VRAM → readback `(255, 128, 64, 255)` + `DeferredWrite` `0xB580_CAFE`)* | `victory-hle`: **82/82** *(inclui 4 testes UCRT Win64 ABI/UTF-16/`va_list`/`qsort` + 2 testes Threadpool TEB e `XAudio2_9!#1`/COM)* | `victory-loader`: **6/6** *(inclui parser de forwarders)* | `victory-pe`: 4/4 | `victory-pipeline`: 4/4 | `victory-shader`: 176/176 *(2 ignored)*.

#### Tabela de Imports Resolvidos no Boot Nativo Real (8 Imagens PE64 — **0 Missing** de 1.186 Imports)

| Imagem PE64 | HLE | Host | Title | Missing |
|---|---:|---:|---:|---:|
| `vcruntime140.dll` | 7 | 34 | 0 | **0** |
| `vcruntime140_1.dll` | 4 | 26 | 4 | **0** |
| `msvcp140.dll` | 15 | 154 | 18 | **0** |
| `xboxbvhbuilder.dll` | 9 | 33 | 15 | **0** |
| `amd_fidelityfx_loader_xbox.dll` | 4 | 15 | 3 | **0** |
| `libhttpclient.gdk.dll` | 32 | 105 | 61 | **0** |
| `bink2scarlett.dll` | 8 | 47 | 5 | **0** |
| `game_scarlett_master.exe` | 111 | 267 | 209 | **0** |
| **Total (8 imagens)** | **190** | **681** | **315** | **0** |

### 5.3. Marco Real de Boot Nativo no Arch Linux (Sem Wine)
Execução direta do binário ELF64 nativo contra o título real no Arch Linux + Intel Arc B580 (`logs/native_last_run.log`):
1. Mapeamento sem relocação em `0x140000000` e montagem dos drives virtuais `G:` e `T:` via `files_linux` VFS;
2. Attach limpo de todas as 7 DLLs em ordem topológica (`vcruntime140` → `vcruntime140_1` → `msvcp140` → `xboxbvhbuilder` → `amd_fidelityfx_loader_xbox` → `libhttpclient.gdk` → `bink2scarlett`) com **0 imports faltando**;
3. Inicialização completa de CRT/C++ estático (`_initterm`, `_initterm_e`, `__p___argv`);
4. `D3D12ConfigureVirtualMemoryX` (`flags=0`, `page_table_pages=4`);
5. `xgameruntime.dll!InitializeApiImplEx2` (`version=109083579393810`);
6. `GameInputCreate` + detecção ao vivo do controle físico **8BitDo Ultimate 2C Wireless Controller (`0x2dc8:0x310a`)** via `/dev/input/event29` (`evdev`, `is_8bitdo_ultimate_2c=true`);
7. Inicialização do `DirectStorage` (staging 32 MiB, 16 workers) e abertura nativa de `G:\appdata0.rpf` via `files_linux` VFS.
8. **Próximo ponto exato de bring-up:** logo após `dstorage: file opened path="G:\\appdata0.rpf"`, o título atinge `fatal signal 11 rip=0x142237320 addr=0x0` (com aviso anterior `WARN victory_hle::modules::kernel: a host DLL outside the host policy: refused dll="rpcrt4.dll"`, potencialmente ligado a resolução dinâmica via `LoadLibrary`/`GetProcAddress` de `rpcrt4.dll` ou a método subsequente de inicialização pós-abertura do primeiro `.rpf`).
