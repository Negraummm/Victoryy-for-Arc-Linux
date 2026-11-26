# Projeto: Port de victory-fork para Arch Linux + Intel Arc B580 (Xe2 / Battlemage)

## Hardware e Ambiente Alvo
- SO: Arch Linux x86_64 (Kernel recente com driver `xe` ativo).
- GPU: Intel Arc B580 (Arquitetura Xe2-HPG / Battlemage, PCI ID 8086:e20b, 12 GB VRAM, ReBAR ativo).
- Driver Userspace: Mesa ANV (Vulkan) + VKD3D-Proton via Proton-GE / umu-run (D3D12 -> Vulkan).
- Objetivo gráfico: Estabilidade e maior FPS possível **SEM Ray Tracing (RT/DXR desligado)**.

## Arquitetura do Port (Fase 1)
- Cross-compile Rust `x86_64-pc-windows-msvc` via `cargo-xwin` + execução no Linux via `umu-run` (Proton-GE + VKD3D-Proton).
- Foco total em corrigir incompatibilidades de GPU/Shader/HLE para Intel Arc B580 + Mesa ANV.

## Pontos Críticos Já Mapeados para Intel Arc B580 (Xe2 / Mesa ANV)
1. **Wave / Subgroup Size**: NVIDIA usa Warp fixo de 32. Intel Xe2 opera nativamente em SIMD16/SIMD32. Em `victory-shader`, nunca assumir wave size 32 hardcoded sem verificar `WaveGetLaneCount()` ou metadados DXIL compatíveis com ANV/NIR.
2. **Sem FP64 Nativo**: A Arc B580 não possui FP64 nativo em hardware (atenção a `active_f64_sum` em `victory-shader`, que pode quebrar a compilação SPIR-V no Mesa ANV).
3. **Sem Ray Tracing**: Manter trace shaders, aceleração BVH/DXR e chamadas `image_bvh*_intersect_ray` / `XboxBvhBuilder` desabilitadas ou em stub seguro por padrão para evitar GPU hangs (`DXGI_ERROR_DEVICE_REMOVED`) no ANV.
4. **Orçamento de VRAM (12 GB)**: O gerenciador de memória do driver `xe` é sensível a oversubscription. Evitar vazamentos em descriptor heaps e respeitar `VICTORY_CARD_BUFFERS_MB`.
5. **Seleção de Adaptador e Barriers**: Priorizar dispositivo discreto Intel Arc (`VendorId == 0x8086`) e garantir `D3D12_RESOURCE_BARRIER` explícitas (exigidas pelo Vulkan/ANV).

## Regras Rígidas de Trabalho
- NUNCA ler, copiar, incluir ou commitar arquivos do jogo (`.rpf`, `.exe`, `.xvd`, etc.) dentro do repositório.
- Manter todas as correções específicas para Intel/Linux atrás de flags de ambiente (ex: `VICTORY_INTEL_B580=1` ou detecção via `VendorId == 0x8086`) sem quebrar o comportamento original de NVIDIA/AMD.
