//! Native Linux Vulkan 1.3 command-list replay engine for Intel Arc B580 (Xe2 / Mesa ANV).
//!
//! Translates recorded D3D12.X command lists (`list.rs`) into live Vulkan 1.3
//! `vk::CommandBuffer` submissions (`vkQueueSubmit2` + `VK_KHR_timeline_semaphore`):
//! - Lazy pure-`DEVICE_LOCAL` texture allocation (preserving the 12 GB VRAM budget)
//! - Batched `vkCmdPipelineBarrier2` image layout transitions
//! - `StagingRing` host-RAM uploads (`vkCmdCopyBufferToImage`, `vkCmdCopyImage`)
//! - `vkCmdClearColorImage` / `vkCmdClearDepthStencilImage`
//! - Dynamic rendering (`vkCmdBeginRendering` / `vkCmdEndRendering`)
//! - Asynchronous DXIL -> SPIR-V (`libvkd3d-shader.so.1`) -> `VkPipeline` compilation
//!   on 8 MiB-stack workers (`Wave32`, No-FP64, No-RT, integer attachment blend off)
//! - Bottom-of-pipe `DeferredWrite` memory writes & `[B580-PROFILE]` telemetry.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::Result;
use ash::vk;

use crate::object::This;
use crate::queue::Written;

use super::VulkanHost;
use super::texture::{VulkanTexture, dxgi_to_vk_format, image_aspect, is_depth_format};

/// Compact viewport rectangle matching D3D12_VIEWPORT.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VkViewportRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

/// One recorded D3D12.X command translated for native Vulkan 1.3 replay.
#[derive(Debug, Clone)]
pub enum VkCmd {
    SetPipeline(usize),
    SetTopology(u32),
    SetViewports(Vec<VkViewportRect>),
    SetScissors(Vec<[i32; 4]>),
    SetBlendFactor([f32; 4]),
    SetStencilRef(u32),
    SetRenderTargets {
        rtvs: Vec<usize>,
        dsv: Option<usize>,
    },
    SetRootConstants {
        compute: bool,
        slot: u32,
        offset: u32,
        values: Vec<u32>,
    },
    SetRootView {
        compute: bool,
        slot: u32,
        address: u64,
    },
    SetRootTable {
        compute: bool,
        slot: u32,
        handle: u64,
    },
    SetVertexBuffers {
        start: u32,
        views: Vec<(u64, u32, u32)>,
    },
    SetIndexBuffer {
        address: u64,
        size: u32,
        format: u32,
    },
    ClearRtv {
        resource: usize,
        color: [f32; 4],
    },
    ClearDsv {
        resource: usize,
        flags: u32,
        depth: f32,
        stencil: u8,
    },
    CopyBuffer {
        dst: usize,
        src: usize,
        len: usize,
    },
    CopyResource {
        dst: usize,
        src: usize,
    },
    CopyTextureFromBuffer {
        dst: usize,
        subresource: u32,
        src_ptr: usize,
        width: u32,
        height: u32,
        row_pitch: u32,
        bytes: usize,
        x: u32,
        y: u32,
        z: u32,
    },
    CopyTextureToTexture {
        dst: usize,
        src: usize,
        x: u32,
        y: u32,
        z: u32,
    },
    CopyMemory {
        dst: u64,
        src: u64,
        len: usize,
    },
    Draw {
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    ExecuteIndirect {
        kind: u32,
        stride: u32,
        max: u32,
        args_addr: u64,
        count_addr: Option<u64>,
    },
    BarrierUav,
    DeferredWrite {
        address: u64,
        what: Written,
        bytes: usize,
    },
}

/// Recorded command stream owned by each D3D12.X command list on Linux.
#[derive(Default, Clone)]
pub struct VkRecordedList {
    pub commands: Vec<VkCmd>,
    pub closed: bool,
}

impl VkRecordedList {
    pub fn push(&mut self, cmd: VkCmd) {
        self.commands.push(cmd);
    }
    pub fn reset(&mut self) {
        self.commands.clear();
        self.closed = false;
    }
    pub fn take_snapshot(&self) -> Vec<VkCmd> {
        self.commands.clone()
    }
}

// ---------------------------------------------------------------------------
// Lazy `DEVICE_LOCAL` Texture Registry (respecting Arc B580 12 GB VRAM budget)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TextureMeta {
    pub width: u32,
    pub height: u32,
    pub array_layers: u32,
    pub mip_levels: u32,
    pub dxgi_format: u32,
    pub flags: u32,
    pub cpu_ptr: usize,
}

struct RegisteredTexture {
    meta: TextureMeta,
    gpu: Option<VulkanTexture>,
    refused: bool,
}

static VK_TEXTURES: LazyLock<Mutex<HashMap<usize, RegisteredTexture>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn register_texture(resource: This, meta: TextureMeta) {
    if resource.is_null() {
        return;
    }
    VK_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            resource as usize,
            RegisteredTexture {
                meta,
                gpu: None,
                refused: false,
            },
        );
}

pub fn unregister_texture(resource: This) {
    if resource.is_null() {
        return;
    }
    let removed = VK_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(resource as usize));
    if let Some(RegisteredTexture { gpu: Some(tex), .. }) = removed
        && let Some(host) = super::host()
    {
        let _ = unsafe { host.vk_dev.device.device_wait_idle() };
        tex.destroy(&host.vk_dev);
    }
}

fn ensure_texture<'a>(
    host: &VulkanHost,
    map: &'a mut HashMap<usize, RegisteredTexture>,
    key: usize,
) -> Option<&'a mut VulkanTexture> {
    let entry = map.get_mut(&key)?;
    if entry.gpu.is_none() && !entry.refused {
        let fmt = dxgi_to_vk_format(entry.meta.dxgi_format);
        let mut usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        if is_depth_format(fmt) {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            if entry.meta.flags & 0x4 != 0 {
                usage |= vk::ImageUsageFlags::STORAGE;
            }
        }
        match VulkanTexture::new_2d(
            &host.vk_dev,
            entry.meta.width,
            entry.meta.height,
            entry.meta.mip_levels,
            entry.meta.array_layers,
            entry.meta.dxgi_format,
            usage,
        ) {
            Ok(tex) => entry.gpu = Some(tex),
            Err(e) => {
                tracing::warn!(error = %e, width = entry.meta.width, height = entry.meta.height, "lazy VkImage allocation refused");
                entry.refused = true;
                return None;
            }
        }
    }
    entry.gpu.as_mut()
}

/// Returns `(vk::Image, width, height, vk::Format)` for `PresentX` frontbuffer blit.
pub fn frontbuffer_info(resource: This) -> Option<(vk::Image, u32, u32, vk::Format, vk::ImageLayout)> {
    if resource.is_null() {
        return None;
    }
    let map = VK_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.get(&(resource as usize))?;
    let tex = entry.gpu.as_ref()?;
    Some((tex.image, tex.width, tex.height, tex.format, tex.layout))
}

pub fn set_frontbuffer_layout(resource: This, layout: vk::ImageLayout) {
    if resource.is_null() {
        return;
    }
    if let Some(entry) = VK_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(&(resource as usize))
        && let Some(tex) = entry.gpu.as_mut()
    {
        tex.layout = layout;
    }
}

// ---------------------------------------------------------------------------
// Async DXIL -> SPIR-V -> VkPipeline Cache for D3D12.X Pipelines
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct PipelineDescLinux {
    pub shaders: Vec<(&'static str, Vec<u8>)>,
    pub color_formats: Vec<u32>,
    pub depth_format: Option<u32>,
    pub topology: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompileState {
    Pending,
    Compiling,
    Ready(vk::Pipeline, bool), // (pipeline, is_compute)
    Failed,
}

struct RegisteredPipeline {
    desc: PipelineDescLinux,
    state: Arc<Mutex<CompileState>>,
}

static VK_PIPELINES: LazyLock<Mutex<HashMap<usize, RegisteredPipeline>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn register_pipeline(pipe: This, desc: PipelineDescLinux) {
    if pipe.is_null() {
        return;
    }
    VK_PIPELINES.lock().unwrap_or_else(|e| e.into_inner()).insert(
        pipe as usize,
        RegisteredPipeline {
            desc,
            state: Arc::new(Mutex::new(CompileState::Pending)),
        },
    );
}

pub fn unregister_pipeline(pipe: This) {
    if pipe.is_null() {
        return;
    }
    if let Some(reg) = VK_PIPELINES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(pipe as usize))
    {
        let st = *reg.state.lock().unwrap_or_else(|e| e.into_inner());
        if let CompileState::Ready(p, _) = st
            && let Some(host) = super::host()
        {
            unsafe { host.vk_dev.device.destroy_pipeline(p, None) };
        }
    }
}

/// Fetches a compiled `VkPipeline` if ready, or queues async compilation on the
/// 8 MiB-stack worker pool (returning `None` until ready so frames never stall).
fn ready_or_kick_pipeline(host: &'static VulkanHost, pipe_key: usize) -> Option<(vk::Pipeline, bool)> {
    let (desc, state_arc) = {
        let map = VK_PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
        let reg = map.get(&pipe_key)?;
        (reg.desc.clone(), reg.state.clone())
    };
    let mut st = state_arc.lock().unwrap_or_else(|e| e.into_inner());
    match *st {
        CompileState::Ready(p, is_compute) => return Some((p, is_compute)),
        CompileState::Compiling | CompileState::Failed => return None,
        CompileState::Pending => {
            *st = CompileState::Compiling;
        }
    }
    drop(st);

    let state_bg = state_arc.clone();
    host.pipelines.submit_async(move || {
        let built = compile_pipeline_sync(host, &desc);
        let mut st = state_bg.lock().unwrap_or_else(|e| e.into_inner());
        *st = match built {
            Ok((p, is_compute)) => CompileState::Ready(p, is_compute),
            Err(e) => {
                tracing::debug!(error = %e, "native Vulkan PSO skipped/dropped");
                CompileState::Failed
            }
        };
    });
    None
}

fn translate_stage_to_spirv(container: &[u8]) -> Result<Vec<u32>> {
    let translated = victory_shader::emit::translate(container)
        .map_err(|e| anyhow::anyhow!("victory-shader translate: {e}"))?;
    let spv = victory_shader::spirv::dxil_to_spirv(&translated)
        .map_err(|e| anyhow::anyhow!("dxil_to_spirv: {e}"))?;
    Ok(spv.words)
}

fn compile_pipeline_sync(
    host: &VulkanHost,
    desc: &PipelineDescLinux,
) -> Result<(vk::Pipeline, bool)> {
    // Compute pipeline
    if let Some((_, cs_bytes)) = desc.shaders.iter().find(|(s, _)| *s == "compute") {
        let words = translate_stage_to_spirv(cs_bytes)?;
        let pipe = host.pipelines.create_compute_pipeline(
            &host.vk_dev,
            host.bindless.pipeline_layout,
            &words,
            "main",
            true,
        )?;
        return Ok((pipe, true));
    }
    // Graphics VS + PS pipeline
    let (_, vs_bytes) = desc
        .shaders
        .iter()
        .find(|(s, _)| *s == "vertex")
        .ok_or_else(|| anyhow::anyhow!("no vertex shader"))?;
    let (_, ps_bytes) = desc
        .shaders
        .iter()
        .find(|(s, _)| *s == "pixel")
        .ok_or_else(|| anyhow::anyhow!("no pixel shader"))?;
    let vs_words = translate_stage_to_spirv(vs_bytes)?;
    let ps_words = translate_stage_to_spirv(ps_bytes)?;

    let color_fmts = if desc.color_formats.is_empty() {
        vec![28u32] // DXGI_FORMAT_R8G8B8A8_UNORM fallback
    } else {
        desc.color_formats.clone()
    };
    let blends: Vec<vk::PipelineColorBlendAttachmentState> = color_fmts
        .iter()
        .map(|_| {
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA)
        })
        .collect();
    let topo = match desc.topology {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        3 => vk::PrimitiveTopology::LINE_STRIP,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    };
    let pipe = host.pipelines.create_graphics_pipeline(
        &host.vk_dev,
        host.bindless.pipeline_layout,
        &vs_words,
        &ps_words,
        &color_fmts,
        desc.depth_format,
        &blends,
        topo,
    )?;
    Ok((pipe, false))
}

// ---------------------------------------------------------------------------
// Live Command-Buffer Replay Execution on Intel Arc B580
// ---------------------------------------------------------------------------

static DRAWN_TOTAL: AtomicU64 = AtomicU64::new(0);
static DISPATCHED_TOTAL: AtomicU64 = AtomicU64::new(0);

pub fn drawn_total() -> u64 {
    DRAWN_TOTAL.load(Ordering::Relaxed)
}
pub fn dispatched_total() -> u64 {
    DISPATCHED_TOTAL.load(Ordering::Relaxed)
}

#[derive(Default)]
struct ReplayState {
    pipeline: usize,
    rtvs: Vec<usize>,
    dsv: Option<usize>,
    viewport: Option<vk::Viewport>,
    scissor: Option<vk::Rect2D>,
    push_constants: [u32; 32],
    push_dirty: bool,
    rendering_active: bool,
}

impl ReplayState {
    fn end_rendering(&mut self, dev: &ash::Device, cmd: vk::CommandBuffer) {
        if self.rendering_active {
            unsafe { dev.cmd_end_rendering(cmd) };
            self.rendering_active = false;
        }
    }
}

/// Replays a batch of recorded D3D12.X command lists directly onto the Intel Arc B580
/// using Vulkan 1.3 `vkQueueSubmit2` + `VK_KHR_timeline_semaphore`.
pub fn execute_lists(host: &'static VulkanHost, batches: &[Vec<VkCmd>]) -> Result<()> {
    let mut deferred_writes: Vec<(u64, Written, usize)> = Vec::new();
    let mut has_gpu_ops = false;

    for list in batches {
        for c in list {
            if !matches!(
                c,
                VkCmd::CopyBuffer { .. } | VkCmd::CopyMemory { .. } | VkCmd::DeferredWrite { .. }
            ) {
                has_gpu_ops = true;
            }
        }
    }

    if !has_gpu_ops {
        for list in batches {
            for c in list {
                match *c {
                    VkCmd::CopyBuffer { dst, src, len } => {
                        if dst != 0 && src != 0 && len > 0 {
                            let _ = crate::plaincopy::copy_mapped_fallback(
                                dst as *mut u8,
                                src as *const u8,
                                len,
                            );
                        }
                    }
                    VkCmd::CopyMemory { dst, src, len } => {
                        if dst != 0 && src != 0 && len > 0 {
                            let _ = crate::plaincopy::copy_mapped_fallback(
                                dst as *mut u8,
                                src as *const u8,
                                len,
                            );
                        }
                    }
                    VkCmd::DeferredWrite {
                        address,
                        what,
                        bytes,
                    } => {
                        if address != 0 {
                            what.write(address as *mut u8, bytes);
                        }
                    }
                    _ => {}
                }
            }
        }
        return Ok(());
    }

    let dev = &host.vk_dev.device;
    let mut tex_map = VK_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let mut staging = host.staging.lock().unwrap_or_else(|e| e.into_inner());
    let completed = unsafe { dev.get_semaphore_counter_value(host.timeline) }.unwrap_or(0);
    staging.begin_frame(&host.vk_dev, host.timeline, completed)?;

    let signal_val = host.run_oneshot(|cmd| {
        let mut st = ReplayState::default();

        for list in batches {
            for op in list {
                match op {
                    VkCmd::SetPipeline(p) => {
                        st.pipeline = *p;
                    }
                    VkCmd::SetTopology(_) | VkCmd::SetBlendFactor(_) | VkCmd::SetStencilRef(_) => {}
                    VkCmd::SetViewports(vps) => {
                        if let Some(v) = vps.first() {
                            st.viewport = Some(vk::Viewport {
                                x: v.x,
                                y: v.y,
                                width: v.width.max(1.0),
                                height: v.height.max(1.0),
                                min_depth: v.min_depth,
                                max_depth: v.max_depth,
                            });
                        }
                    }
                    VkCmd::SetScissors(rects) => {
                        if let Some(r) = rects.first() {
                            st.scissor = Some(vk::Rect2D {
                                offset: vk::Offset2D {
                                    x: r[0].max(0),
                                    y: r[1].max(0),
                                },
                                extent: vk::Extent2D {
                                    width: (r[2] - r[0]).max(1) as u32,
                                    height: (r[3] - r[1]).max(1) as u32,
                                },
                            });
                        }
                    }
                    VkCmd::SetRenderTargets { rtvs, dsv } => {
                        st.end_rendering(dev, cmd);
                        st.rtvs.clone_from(rtvs);
                        st.dsv = *dsv;
                    }
                    VkCmd::SetRootConstants {
                        offset, values, ..
                    } => {
                        for (i, &v) in values.iter().enumerate() {
                            let idx = (*offset as usize) + i;
                            if idx < st.push_constants.len() {
                                st.push_constants[idx] = v;
                                st.push_dirty = true;
                            }
                        }
                    }
                    VkCmd::SetRootView { .. }
                    | VkCmd::SetRootTable { .. }
                    | VkCmd::SetVertexBuffers { .. }
                    | VkCmd::SetIndexBuffer { .. } => {}

                    VkCmd::ClearRtv { resource, color } => {
                        st.end_rendering(dev, cmd);
                        if let Some(tex) = ensure_texture(host, &mut tex_map, *resource) {
                            tex.transition(
                                &host.vk_dev,
                                cmd,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_WRITE,
                                vk::PipelineStageFlags2::TRANSFER,
                                vk::AccessFlags2::TRANSFER_WRITE,
                            );
                            let clear = vk::ClearColorValue { float32: *color };
                            let range = vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: tex.mip_levels,
                                base_array_layer: 0,
                                layer_count: tex.array_layers,
                            };
                            unsafe {
                                dev.cmd_clear_color_image(
                                    cmd,
                                    tex.image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &clear,
                                    &[range],
                                );
                            }
                        }
                    }
                    VkCmd::ClearDsv {
                        resource,
                        depth,
                        stencil,
                        ..
                    } => {
                        st.end_rendering(dev, cmd);
                        if let Some(tex) = ensure_texture(host, &mut tex_map, *resource) {
                            tex.transition(
                                &host.vk_dev,
                                cmd,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_WRITE,
                                vk::PipelineStageFlags2::TRANSFER,
                                vk::AccessFlags2::TRANSFER_WRITE,
                            );
                            let clear = vk::ClearDepthStencilValue {
                                depth: *depth,
                                stencil: u32::from(*stencil),
                            };
                            let range = vk::ImageSubresourceRange {
                                aspect_mask: image_aspect(tex.format),
                                base_mip_level: 0,
                                level_count: tex.mip_levels,
                                base_array_layer: 0,
                                layer_count: tex.array_layers,
                            };
                            unsafe {
                                dev.cmd_clear_depth_stencil_image(
                                    cmd,
                                    tex.image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &clear,
                                    &[range],
                                );
                            }
                        }
                    }
                    VkCmd::CopyBuffer { dst, src, len } => {
                        if *dst != 0 && *src != 0 && *len > 0 {
                            let _ = crate::plaincopy::copy_mapped_fallback(
                                *dst as *mut u8,
                                *src as *const u8,
                                *len,
                            );
                            host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    VkCmd::CopyMemory { dst, src, len } => {
                        if *dst != 0 && *src != 0 && *len > 0 {
                            let _ = crate::plaincopy::copy_mapped_fallback(
                                *dst as *mut u8,
                                *src as *const u8,
                                *len,
                            );
                        }
                    }
                    VkCmd::CopyTextureFromBuffer {
                        dst,
                        subresource,
                        src_ptr,
                        bytes,
                        ..
                    } => {
                        st.end_rendering(dev, cmd);
                        if *src_ptr != 0
                            && *bytes > 0
                            && let Some(tex) = ensure_texture(host, &mut tex_map, *dst)
                        {
                            let mut tmp = vec![0u8; *bytes];
                            if crate::plaincopy::copy_mapped_fallback(
                                tmp.as_mut_ptr(),
                                *src_ptr as *const u8,
                                *bytes,
                            ) {
                                let mip = (*subresource).min(tex.mip_levels.saturating_sub(1));
                                if tex.upload_mip(&host.vk_dev, cmd, &mut staging, mip, 0, &tmp).is_ok()
                                {
                                    host.profile.tex_uploads.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    VkCmd::CopyResource { dst, src }
                    | VkCmd::CopyTextureToTexture { dst, src, .. } => {
                        st.end_rendering(dev, cmd);
                        if dst == src {
                            continue;
                        }
                        let _ = ensure_texture(host, &mut tex_map, *src);
                        let _ = ensure_texture(host, &mut tex_map, *dst);
                        let (src_img, src_w, src_h, src_fmt) = match tex_map.get_mut(src) {
                            Some(RegisteredTexture { gpu: Some(t), .. }) => {
                                t.transition(
                                    &host.vk_dev,
                                    cmd,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    vk::AccessFlags2::MEMORY_WRITE,
                                    vk::PipelineStageFlags2::TRANSFER,
                                    vk::AccessFlags2::TRANSFER_READ,
                                );
                                (t.image, t.width, t.height, t.format)
                            }
                            _ => continue,
                        };
                        let (dst_img, dst_w, dst_h, dst_fmt) = match tex_map.get_mut(dst) {
                            Some(RegisteredTexture { gpu: Some(t), .. }) => {
                                t.transition(
                                    &host.vk_dev,
                                    cmd,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    vk::AccessFlags2::MEMORY_WRITE,
                                    vk::PipelineStageFlags2::TRANSFER,
                                    vk::AccessFlags2::TRANSFER_WRITE,
                                );
                                (t.image, t.width, t.height, t.format)
                            }
                            _ => continue,
                        };
                        let aspect = if is_depth_format(dst_fmt) {
                            vk::ImageAspectFlags::DEPTH
                        } else {
                            vk::ImageAspectFlags::COLOR
                        };
                        if src_fmt == dst_fmt && src_w == dst_w && src_h == dst_h {
                            let region = vk::ImageCopy {
                                src_subresource: vk::ImageSubresourceLayers {
                                    aspect_mask: aspect,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                                src_offset: vk::Offset3D::default(),
                                dst_subresource: vk::ImageSubresourceLayers {
                                    aspect_mask: aspect,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                                dst_offset: vk::Offset3D::default(),
                                extent: vk::Extent3D {
                                    width: dst_w,
                                    height: dst_h,
                                    depth: 1,
                                },
                            };
                            unsafe {
                                dev.cmd_copy_image(
                                    cmd,
                                    src_img,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    dst_img,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &[region],
                                );
                            }
                        } else if aspect == vk::ImageAspectFlags::COLOR {
                            let blit = vk::ImageBlit {
                                src_subresource: vk::ImageSubresourceLayers {
                                    aspect_mask: aspect,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                                src_offsets: [
                                    vk::Offset3D::default(),
                                    vk::Offset3D {
                                        x: src_w as i32,
                                        y: src_h as i32,
                                        z: 1,
                                    },
                                ],
                                dst_subresource: vk::ImageSubresourceLayers {
                                    aspect_mask: aspect,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                                dst_offsets: [
                                    vk::Offset3D::default(),
                                    vk::Offset3D {
                                        x: dst_w as i32,
                                        y: dst_h as i32,
                                        z: 1,
                                    },
                                ],
                            };
                            unsafe {
                                dev.cmd_blit_image(
                                    cmd,
                                    src_img,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    dst_img,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &[blit],
                                    vk::Filter::LINEAR,
                                );
                            }
                        }
                    }
                    VkCmd::BarrierUav => {
                        st.end_rendering(dev, cmd);
                        let mb = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .dst_access_mask(
                                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                            )];
                        unsafe {
                            dev.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().memory_barriers(&mb),
                            );
                        }
                    }
                    VkCmd::Draw {
                        vertices,
                        instances,
                        first,
                        first_instance,
                    } => {
                        let Some((pipe, false)) = ready_or_kick_pipeline(host, st.pipeline) else {
                            host.profile.drop_pso.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        if !st.rendering_active {
                            begin_dynamic_pass(host, dev, cmd, &mut tex_map, &mut st);
                        }
                        if !st.rendering_active {
                            continue;
                        }
                        unsafe {
                            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                            if st.push_dirty {
                                let bytes = std::slice::from_raw_parts(
                                    st.push_constants.as_ptr().cast::<u8>(),
                                    128,
                                );
                                dev.cmd_push_constants(
                                    cmd,
                                    host.bindless.pipeline_layout,
                                    vk::ShaderStageFlags::ALL,
                                    0,
                                    bytes,
                                );
                                st.push_dirty = false;
                            }
                            dev.cmd_draw(cmd, *vertices, (*instances).max(1), *first, *first_instance);
                        }
                        DRAWN_TOTAL.fetch_add(1, Ordering::Relaxed);
                        host.profile.draws.fetch_add(1, Ordering::Relaxed);
                    }
                    VkCmd::DrawIndexed {
                        indices,
                        instances,
                        first,
                        base,
                        first_instance,
                    } => {
                        let Some((pipe, false)) = ready_or_kick_pipeline(host, st.pipeline) else {
                            host.profile.drop_pso.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        if !st.rendering_active {
                            begin_dynamic_pass(host, dev, cmd, &mut tex_map, &mut st);
                        }
                        if !st.rendering_active {
                            continue;
                        }
                        unsafe {
                            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                            dev.cmd_draw_indexed(
                                cmd,
                                *indices,
                                (*instances).max(1),
                                *first,
                                *base,
                                *first_instance,
                            );
                        }
                        DRAWN_TOTAL.fetch_add(1, Ordering::Relaxed);
                        host.profile.draws.fetch_add(1, Ordering::Relaxed);
                    }
                    VkCmd::Dispatch { x, y, z } => {
                        st.end_rendering(dev, cmd);
                        let Some((pipe, true)) = ready_or_kick_pipeline(host, st.pipeline) else {
                            host.profile.drop_pso.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        unsafe {
                            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                            if st.push_dirty {
                                let bytes = std::slice::from_raw_parts(
                                    st.push_constants.as_ptr().cast::<u8>(),
                                    128,
                                );
                                dev.cmd_push_constants(
                                    cmd,
                                    host.bindless.pipeline_layout,
                                    vk::ShaderStageFlags::ALL,
                                    0,
                                    bytes,
                                );
                                st.push_dirty = false;
                            }
                            dev.cmd_dispatch(cmd, (*x).min(65535), (*y).min(65535), (*z).min(65535));
                        }
                        DISPATCHED_TOTAL.fetch_add(1, Ordering::Relaxed);
                    }
                    VkCmd::ExecuteIndirect { .. } => {
                        host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                    }
                    VkCmd::DeferredWrite {
                        address,
                        what,
                        bytes,
                    } => {
                        deferred_writes.push((*address, *what, *bytes));
                    }
                }
            }
        }
        st.end_rendering(dev, cmd);
    })?;
    staging.mark_submitted(signal_val);

    drop(staging);
    drop(tex_map);

    for (addr, what, bytes) in deferred_writes {
        if addr != 0 {
            what.write(addr as *mut u8, bytes);
        }
    }
    Ok(())
}

fn begin_dynamic_pass(
    host: &VulkanHost,
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    tex_map: &mut HashMap<usize, RegisteredTexture>,
    st: &mut ReplayState,
) {
    let mut color_atts: Vec<vk::RenderingAttachmentInfo<'_>> = Vec::with_capacity(st.rtvs.len());
    let mut extent = vk::Extent2D {
        width: 1920,
        height: 1080,
    };
    let mut have_extent = false;

    for &r in &st.rtvs {
        if let Some(tex) = ensure_texture(host, tex_map, r) {
            tex.transition(
                &host.vk_dev,
                cmd,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            if !have_extent {
                extent = vk::Extent2D {
                    width: tex.width,
                    height: tex.height,
                };
                have_extent = true;
            }
            color_atts.push(
                vk::RenderingAttachmentInfo::default()
                    .image_view(tex.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE),
            );
        }
    }

    let depth_att = st.dsv.and_then(|d| {
        let tex = ensure_texture(host, tex_map, d)?;
        tex.transition(
            &host.vk_dev,
            cmd,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );
        if !have_extent {
            extent = vk::Extent2D {
                width: tex.width,
                height: tex.height,
            };
        }
        Some(
            vk::RenderingAttachmentInfo::default()
                .image_view(tex.view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE),
        )
    });

    if color_atts.is_empty() && depth_att.is_none() {
        return;
    }

    let mut info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent,
        })
        .layer_count(1)
        .color_attachments(&color_atts);
    if let Some(ref da) = depth_att {
        info = info.depth_attachment(da);
    }
    unsafe {
        dev.cmd_begin_rendering(cmd, &info);
        let vp = st.viewport.unwrap_or(vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        });
        let sc = st.scissor.unwrap_or(vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent,
        });
        dev.cmd_set_viewport(cmd, 0, &[vp]);
        dev.cmd_set_scissor(cmd, 0, &[sc]);
    }
    st.rendering_active = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::memory::HostBuffer;

    #[test]
    fn replay_clear_copy_and_deferred_write_execute_live_on_arc_b580() {
        let host = super::super::host().expect("native VulkanHost on Arc B580");
        let tex_a = 0xDEADBEEF_0001usize as This;
        let tex_b = 0xDEADBEEF_0002usize as This;
        let meta = TextureMeta {
            width: 64,
            height: 64,
            array_layers: 1,
            mip_levels: 1,
            dxgi_format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            flags: 1,        // RENDER_TARGET
            cpu_ptr: 0,
        };
        register_texture(tex_a, meta.clone());
        register_texture(tex_b, meta);

        let mut marker: u64 = 0;
        let cmds = vec![
            VkCmd::ClearRtv {
                resource: tex_a as usize,
                color: [1.0, 0.5, 0.25, 1.0],
            },
            VkCmd::CopyResource {
                dst: tex_b as usize,
                src: tex_a as usize,
            },
            VkCmd::DeferredWrite {
                address: (&raw mut marker) as u64,
                what: Written::Value(0xB580_CAFE),
                bytes: 8,
            },
        ];
        execute_lists(host, &[cmds]).expect("replay on Arc B580");
        assert_eq!(marker, 0xB580_CAFE, "bottom-of-pipe DeferredWrite must flush");

        // Read back tex_b pixel (0,0) from Arc B580 VRAM to verify the GPU actually cleared & copied!
        let (img_b, _, _, _, _) = frontbuffer_info(tex_b).expect("tex_b allocated in VRAM");
        let rb = HostBuffer::new(&host.vk_dev, 4096, vk::BufferUsageFlags::TRANSFER_DST, true).unwrap();
        let dev = &host.vk_dev.device;
        host.run_oneshot(|cmd| unsafe {
            let b = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(img_b)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 });
            dev.cmd_copy_image_to_buffer(cmd, img_b, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buffer, &[region]);
        })
        .unwrap();
        let px = &rb.as_slice()[0..4];
        assert_eq!(px[0], 255);
        assert!((px[1] as i32 - 128).abs() <= 1);
        assert!((px[2] as i32 - 64).abs() <= 1);
        assert_eq!(px[3], 255);
        rb.destroy(&host.vk_dev);
        unregister_texture(tex_a);
        unregister_texture(tex_b);
    }
}
