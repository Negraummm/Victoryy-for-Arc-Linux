# Victoryy for Arc Linux

Camada de compatibilidade, tradução gráfica e runtime de alto nível (HLE) otimizada para **Arch Linux** e GPUs **Intel Arc (arquitetura Xe2 / Battlemage, ex.: Arc B580 12 GB)**, com suporte dual-target:

1. **Modo Proton-GE / VKD3D-Proton (`port/linux-intel-b580`):** binário Windows (`x86_64-pc-windows-msvc`) executado via `umu-run` / Proton-GE com otimizações específicas para Xe2, ReBAR `GPU_UPLOAD`, Intel XeSS SR + Frame Generation e isolamento de VRAM.
2. **Modo 100% Nativo ELF64 / Vulkan 1.3 (`port/native-arch-linux-b580`):** loader PE32+ nativo em Linux (`mmap`, `arch_prctl(ARCH_SET_GS)`, dispatcher de sinais async-signal-safe, tradução DXIL → SPIR-V via `libvkd3d-shader.so.1` e backend Vulkan 1.3 puro sem Wine/Proton).

---

## Principais Recursos e Arquitetura

### Workspace em Rust
* **`apps/victory`:** ponto de entrada CLI (`run --execute --unimplemented zero <executável>`).
* **`crates/victory-loader`:** carregamento PE32+, relocações `DIR64`/`HIGHLOW`, TLS estático, thunks ABI Microsoft x64 (`extern "win64"`), TEB/PEB em `gs:` e tratamento de sinais/exceções (`SIGILL` Zen 2, `SIGSEGV` write-watch, `.pdata` SEH).
* **`crates/victory-hle`:** emulação de APIs de sistema e console (`xgameruntime`, `xuser`, `xmem`, `dstorage`, `gameinput`, `files`, `audio`, `net`, `lifecycle`).
  * **DirectStorage (`dstorage.rs`):** leitura paralela com 16 workers via `pread` / `io_uring` opcional (`VICTORY_DSTORAGE_URING=1`) e staging buffer de 32 MiB.
  * **Input (`gameinput.rs` / `gameinput_linux.rs`):** suporte nativo via `evdev` (`/dev/input/event*`) e `winmm` com perfil calibrado para **8BitDo Ultimate 2C (2dc8:310a)**, fallback de teclado e pulso opcional de inicialização (`VICTORY_AUTO_PRESS_A=1`).
  * **Áudio (`audio.rs` / `linux_sink.rs`):** saída via PipeWire/ALSA (`cpal`) com fallback não-bloqueante.
* **`crates/victory-gpu`:** gerenciamento de memória de vídeo, shadow buffers, upload/detiling de texturas, cache de PSO e renderização D3D12 / Vulkan 1.3.
  * **Otimizações Intel Arc B580 (`0x8086:0xe20b`):**
    * Seleção explícita de GPU discreta Intel ignorando WARP/llvmpipe.
    * Orçamento conservador de VRAM (teto de 10–11 GB nos 12 GB físicos da B580) com evicção antecipada e memória em camadas.
    * Leitura direta via ReBAR (`D3D12_HEAP_TYPE_GPU_UPLOAD`, `VICTORY_WINDOW_UPLOAD=1`) com teto seguro de 384 MiB.
    * Preparação paralela de comandos (`VICTORY_CMD_THREADS=8`), detiling paralelo em lote e `JOURNAL` de write-watch otimizado com `RwLock` + contadores atômicos.
    * Integração com **Intel XeSS SDK** (`libxess.dll`, `libxess_fg.dll`, `libxell.dll`) para Super Resolution e Frame Generation (`[XESS-LIVE]`), com fallback seguro em GPUs AMD (`0x1002`).
    * Telemetria em tempo real via `[B580-PROFILE]`, `[B580-SUB]` e `[B580-TIMING]`.
* **`crates/victory-shader` & `crates/victory-formats`:** tradução de shaders DXIL / SM 6.6 para SPIR-V com invariantes Xe2 (`WaveSize <= 32`, emulação/bloqueio de `FP64`, stub seguro de Ray Tracing / BVH quando `VICTORY_NO_RT=1`) e suporte a containers de ativos (`.rpf`, `.ttpf`).

---

## Pré-requisitos no Arch Linux

Instale os pacotes de sistema e toolchains necessários:

```bash
sudo pacman -S --needed base-devel clang llvm lld rustup vulkan-intel mesa vulkan-tools spirv-tools vkd3d
rustup default stable
rustup target add x86_64-unknown-linux-gnu x86_64-pc-windows-msvc
cargo install --locked cargo-xwin
