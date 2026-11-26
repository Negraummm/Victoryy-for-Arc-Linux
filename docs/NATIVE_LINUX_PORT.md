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
