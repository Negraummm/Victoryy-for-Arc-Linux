//! Native Linux Vulkan 1.3 bindless command-list replay engine for Intel Arc B580 (Xe2 / Mesa ANV).
//!
//! Translates recorded D3D12.X command lists (`list.rs`) into live Vulkan 1.3
//! `vk::CommandBuffer` submissions (`vkQueueSubmit2` + `VK_KHR_timeline_semaphore`):
//! - Lazy pure-`DEVICE_LOCAL` texture allocation (preserving the 12 GB VRAM budget)
//! - Full SM 6.6 DXIL -> SPIR-V (`libdxil-spirv-c-shared.so`) -> `VkPipeline`
//!   compilation on 8 MiB-stack workers (Graphics VS+PS, Compute Wave32, Mesh
//!   `VK_EXT_mesh_shader`, Rectangle-list GS, No-FP64, No-RT, integer blend off)
//! - Exact 1:1 `HostShader` push-constant (`0..128` VS/MS/CS, `128..256` PS),
//!   Set 0 per-draw root CBV/SRV/UAV, Set 1 cached static samplers, and Set 2
//!   bindless `ResourceDescriptorHeap[]` / `SamplerDescriptorHeap[]` mirroring
//! - Staged vertex/index/indirect buffer binding + `vkCmdDrawIndirect` /
//!   `vkCmdDrawIndexedIndirect` / `vkCmdDispatch` / `vkCmdDrawMeshTasksEXT`
//! - Bottom-of-pipe `DeferredWrite` flushes & `[B580-PROFILE]` telemetry.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::Result;
use ash::vk;
use victory_shader::emit::{StaticSampler, UserData};
use victory_shader::spirv::{
    BINDLESS_CBV_BUFFERS, BINDLESS_SAMPLED_IMAGES, BINDLESS_SAMPLERS, BINDLESS_SRV_BUFFERS,
    BINDLESS_STORAGE_IMAGES, BINDLESS_UAV_BUFFERS, PUSH_CONSTANT_WORDS, ROOT_BINDING_FAULTS,
    ROOT_BINDING_MEMORY, ROOT_BINDING_STRIDES, ROOT_CBV_BASE, SET_SAMPLERS_COUNT,
    root_cbv_binding, root_srv_binding, root_uav_binding, static_sampler_binding,
};
use victory_shader::{HwStage, RootType};

use crate::descriptor::View;
use crate::object::This;
use crate::queue::Written;

use super::VulkanHost;
use super::memory::{HostBuffer, StagingRing};
use super::pipeline::GraphicsPipelineOptions;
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
    SetDescriptorHeaps(Vec<usize>),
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
    DispatchMesh {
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
// D3D12.X Pipeline Stream Graphics State Parser (Linux)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LinuxInputElement {
    pub semantic: String,
    pub semantic_index: u32,
    pub dxgi_format: u32,
    pub input_slot: u32,
    pub aligned_offset: u32,
    pub per_instance: bool,
}

#[derive(Debug, Clone)]
pub struct LinuxGraphicsState {
    pub color_formats: Vec<u32>,
    pub depth_format: Option<u32>,
    /// D3D12_PRIMITIVE_TOPOLOGY_TYPE: 1=POINT, 2=LINE, 3=TRIANGLE, 4=PATCH, 19=RECT.
    pub topology_type: u32,
    pub cull_mode: u32,
    pub fill_mode: u32,
    pub front_ccw: bool,
    pub depth_enable: bool,
    pub depth_write: bool,
    pub depth_func: u32,
    pub stencil_enable: bool,
    pub independent_blend: bool,
    pub rt_blends: [[u32; 10]; 8],
    pub input_elements: Vec<LinuxInputElement>,
}

impl Default for LinuxGraphicsState {
    fn default() -> Self {
        let mut default_rt = [0u32; 10];
        default_rt[2] = 2; // ONE
        default_rt[3] = 1; // ZERO
        default_rt[4] = 1; // ADD
        default_rt[5] = 2; // ONE
        default_rt[6] = 1; // ZERO
        default_rt[7] = 1; // ADD
        default_rt[9] = 0xF; // RGBA
        Self {
            color_formats: Vec::new(),
            depth_format: None,
            topology_type: 3, // TRIANGLE
            cull_mode: 1,     // NONE (safe default unless stream specifies)
            fill_mode: 3,     // SOLID
            front_ccw: false,
            depth_enable: false,
            depth_write: false,
            depth_func: 4, // LESS_EQUAL
            stencil_enable: false,
            independent_blend: false,
            rt_blends: [default_rt; 8],
            input_elements: Vec::new(),
        }
    }
}

impl LinuxGraphicsState {
    /// Parses D3D12.X pipeline-state stream subobjects (`at` points to subobject kind).
    ///
    /// # Safety
    /// Caller guarantees `at` holds a complete subobject of `kind`.
    pub unsafe fn read_subobject(&mut self, kind: u32, at: *const u8) {
        let data = unsafe { at.add(4) };
        match kind {
            // D3D12_BLEND_DESC: +0 alpha_to_cov, +4 independent, +8 [RT_BLEND; 8] (40 bytes each)
            8 => unsafe {
                self.independent_blend = data.add(4).cast::<i32>().read_unaligned() != 0;
                for i in 0..8 {
                    self.rt_blends[i] = data
                        .add(8 + i * 40)
                        .cast::<[u32; 10]>()
                        .read_unaligned();
                }
            },
            // D3D12_RASTERIZER_DESC: +0 FillMode, +4 CullMode, +8 FrontCounterClockwise
            10 => unsafe {
                self.fill_mode = data.cast::<u32>().read_unaligned();
                self.cull_mode = data.add(4).cast::<u32>().read_unaligned();
                self.front_ccw = data.add(8).cast::<i32>().read_unaligned() != 0;
            },
            // D3D12_DEPTH_STENCIL_DESC / DESC1: +0 DepthEnable, +4 DepthWriteMask, +8 DepthFunc, +12 StencilEnable
            11 | 21 => unsafe {
                self.depth_enable = data.cast::<i32>().read_unaligned() != 0;
                self.depth_write = data.add(4).cast::<u32>().read_unaligned() != 0;
                self.depth_func = data.add(8).cast::<u32>().read_unaligned();
                self.stencil_enable = data.add(12).cast::<i32>().read_unaligned() != 0;
            },
            // D3D12_INPUT_LAYOUT_DESC at +8: { pInputElementDescs: *const u8, NumElements: u32 }
            12 => unsafe {
                let elems_ptr = at.add(8).cast::<*const u8>().read_unaligned();
                let count = at.add(16).cast::<u32>().read_unaligned().min(32) as usize;
                self.input_elements.clear();
                if !elems_ptr.is_null() && count > 0 {
                    for i in 0..count {
                        let e = elems_ptr.add(i * 32);
                        let name_ptr = e.cast::<*const std::ffi::c_char>().read_unaligned();
                        let semantic = if name_ptr.is_null() {
                            String::new()
                        } else {
                            std::ffi::CStr::from_ptr(name_ptr)
                                .to_string_lossy()
                                .into_owned()
                        };
                        let semantic_index = e.add(8).cast::<u32>().read_unaligned();
                        let raw_fmt = e.add(12).cast::<u32>().read_unaligned();
                        let input_slot = e.add(16).cast::<u32>().read_unaligned().min(15);
                        let aligned_offset = e.add(20).cast::<u32>().read_unaligned();
                        let slot_class = e.add(24).cast::<u32>().read_unaligned();
                        self.input_elements.push(LinuxInputElement {
                            semantic,
                            semantic_index,
                            dxgi_format: crate::resource::pc_format(raw_fmt),
                            input_slot,
                            aligned_offset,
                            per_instance: slot_class != 0,
                        });
                    }
                }
            },
            // D3D12_PRIMITIVE_TOPOLOGY_TYPE
            14 => unsafe {
                self.topology_type = data.cast::<u32>().read_unaligned();
            },
            // D3D12_RT_FORMAT_ARRAY: +0 RTFormats[8], +32 NumRenderTargets
            15 => unsafe {
                let fmts = data.cast::<[u32; 8]>().read_unaligned();
                let count = (data.add(32).cast::<u32>().read_unaligned() as usize).min(8);
                self.color_formats = fmts[..count]
                    .iter()
                    .map(|&f| crate::resource::target_format(crate::resource::pc_format(f)))
                    .collect();
            },
            // DSVFormat
            16 => unsafe {
                let raw = data.cast::<u32>().read_unaligned();
                let pc = crate::resource::pc_format(raw);
                self.depth_format = (pc != 0).then_some(pc);
            },
            _ => {}
        }
    }

    pub fn to_vk_options(&self, color_count: usize) -> GraphicsPipelineOptions {
        let cull_mode = match self.cull_mode {
            2 => vk::CullModeFlags::FRONT,
            3 => vk::CullModeFlags::BACK,
            _ => vk::CullModeFlags::NONE,
        };
        let front_face = if self.front_ccw {
            vk::FrontFace::COUNTER_CLOCKWISE
        } else {
            vk::FrontFace::CLOCKWISE
        };
        let polygon_mode = if self.fill_mode == 2 {
            vk::PolygonMode::LINE
        } else {
            vk::PolygonMode::FILL
        };
        let depth_compare = d3d_compare_to_vk(self.depth_func);
        let blends = (0..color_count)
            .map(|i| {
                let idx = if self.independent_blend { i.min(7) } else { 0 };
                let r = self.rt_blends[idx];
                let mask_bits = (r[9] & 0xF) as u32;
                let write_mask = if mask_bits == 0 && r[0] == 0 {
                    vk::ColorComponentFlags::RGBA
                } else {
                    vk::ColorComponentFlags::from_raw(mask_bits)
                };
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(r[0] != 0)
                    .src_color_blend_factor(d3d_blend_to_vk(r[2]))
                    .dst_color_blend_factor(d3d_blend_to_vk(r[3]))
                    .color_blend_op(d3d_blend_op_to_vk(r[4]))
                    .src_alpha_blend_factor(d3d_blend_to_vk(r[5]))
                    .dst_alpha_blend_factor(d3d_blend_to_vk(r[6]))
                    .alpha_blend_op(d3d_blend_op_to_vk(r[7]))
                    .color_write_mask(write_mask)
            })
            .collect();
        let mut slot_offsets = [0u32; 16];
        let mut slot_rates = [None::<vk::VertexInputRate>; 16];
        let mut vertex_attributes = Vec::with_capacity(self.input_elements.len());
        for (loc, elem) in self.input_elements.iter().enumerate() {
            let slot = (elem.input_slot as usize).min(15);
            let off = if elem.aligned_offset == u32::MAX {
                slot_offsets[slot]
            } else {
                elem.aligned_offset
            };
            let elem_bytes = dxgi_element_bytes(elem.dxgi_format);
            slot_offsets[slot] = slot_offsets[slot].max(off.saturating_add(elem_bytes));
            slot_rates[slot] = Some(if elem.per_instance {
                vk::VertexInputRate::INSTANCE
            } else {
                vk::VertexInputRate::VERTEX
            });
            vertex_attributes.push(vk::VertexInputAttributeDescription {
                location: loc as u32,
                binding: slot as u32,
                format: dxgi_to_vk_format(elem.dxgi_format),
                offset: off,
            });
        }
        let mut vertex_bindings = Vec::new();
        for (slot, rate) in slot_rates.iter().enumerate() {
            if let Some(input_rate) = *rate {
                vertex_bindings.push(vk::VertexInputBindingDescription {
                    binding: slot as u32,
                    stride: slot_offsets[slot].max(4),
                    input_rate,
                });
            }
        }
        GraphicsPipelineOptions {
            cull_mode,
            front_face,
            polygon_mode,
            depth_test: self.depth_enable,
            depth_write: self.depth_write,
            depth_compare,
            stencil_test: self.stencil_enable,
            blends,
            vertex_bindings,
            vertex_attributes,
        }
    }
}

fn dxgi_element_bytes(dxgi: u32) -> u32 {
    match dxgi {
        1..=4 => 16,
        5..=8 => 12,
        9..=18 => 8,
        23..=43 => 4,
        48..=59 => 2,
        60..=65 => 1,
        87..=93 => 4,
        _ => 16,
    }
}

fn d3d_compare_to_vk(c: u32) -> vk::CompareOp {
    match c {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::LESS_OR_EQUAL,
    }
}

fn d3d_blend_to_vk(b: u32) -> vk::BlendFactor {
    match b {
        1 => vk::BlendFactor::ZERO,
        2 => vk::BlendFactor::ONE,
        3 => vk::BlendFactor::SRC_COLOR,
        4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 => vk::BlendFactor::SRC_ALPHA,
        6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 => vk::BlendFactor::DST_ALPHA,
        8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 => vk::BlendFactor::DST_COLOR,
        10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        14 => vk::BlendFactor::CONSTANT_COLOR,
        15 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        16 => vk::BlendFactor::SRC1_COLOR,
        17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        18 => vk::BlendFactor::SRC1_ALPHA,
        19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        _ => vk::BlendFactor::ONE,
    }
}

fn d3d_blend_op_to_vk(op: u32) -> vk::BlendOp {
    match op {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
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
    pub tile_layout: Option<victory_formats::texture::Layout>,
    pub tiled_bytes: usize,
}

struct RegisteredTexture {
    meta: TextureMeta,
    gpu: Option<VulkanTexture>,
    refused: bool,
    uploaded: bool,
    rendered_to: bool,
    watch: Option<crate::watch::Tracked>,
}

const PLACED_TEX_TAG: usize = 1usize << 62;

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
                uploaded: false,
                rendered_to: false,
                watch: None,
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

const fn is_compressed_dxgi_format(dxgi: u32) -> bool {
    matches!(dxgi, 70..=84 | 94..=99)
}

fn ensure_texture<'a>(
    host: &VulkanHost,
    map: &'a mut HashMap<usize, RegisteredTexture>,
    key: usize,
) -> Option<&'a mut VulkanTexture> {
    let entry = map.get_mut(&key)?;
    if entry.gpu.is_none() && !entry.refused {
        let fmt = dxgi_to_vk_format(entry.meta.dxgi_format);
        let compressed = is_compressed_dxgi_format(entry.meta.dxgi_format);
        let mut usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        if is_depth_format(fmt) {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if !compressed {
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
                tracing::warn!(error = %e, width = entry.meta.width, height = entry.meta.height, dxgi = entry.meta.dxgi_format, "lazy VkImage allocation refused");
                entry.refused = true;
                return None;
            }
        }
    }
    entry.gpu.as_mut()
}

/// Ensures a texture exists in `DEVICE_LOCAL` VRAM and, if backed by unified guest
/// memory (`cpu_ptr != 0`) and either not yet uploaded or dirtied by CPU writes
/// (`watch_linux.rs`), detiles it via `victory-formats` and uploads all mips via
/// `StagingRing` -> `vkCmdCopyBufferToImage` + `vkCmdPipelineBarrier2`.
///
/// MUST be called outside `vkCmdBeginRendering`!
fn sync_texture_from_cpu_ptr(
    host: &VulkanHost,
    cmd: vk::CommandBuffer,
    staging: &mut StagingRing,
    tex_map: &mut HashMap<usize, RegisteredTexture>,
    key: usize,
    target_layout: vk::ImageLayout,
) -> Option<vk::ImageView> {
    let _ = ensure_texture(host, tex_map, key)?;
    let entry = tex_map.get_mut(&key)?;
    let needs_upload = if entry.meta.cpu_ptr == 0 || entry.rendered_to {
        false
    } else if !entry.uploaded {
        true
    } else if let Some(ref w) = entry.watch {
        !w.changed().is_empty()
    } else {
        false
    };

    if needs_upload {
        let cpu_ptr = entry.meta.cpu_ptr;
        let dxgi = entry.meta.dxgi_format;
        let width = entry.meta.width.max(1);
        let height = entry.meta.height.max(1);
        let mips = entry.meta.mip_levels.max(1);
        let layers = entry.meta.array_layers.max(1);
        let (_, mip0_bytes) = super::texture::mip_linear_bytes(dxgi, width, height);
        let src_bytes = if entry.meta.tiled_bytes > 0 {
            entry.meta.tiled_bytes
        } else {
            mip0_bytes.saturating_mul(layers as usize)
        };

        // Guard against absurdly large or zero-sized allocations (respect 12 GB VRAM & 64 MB staging).
        if src_bytes > 0 && src_bytes <= (32 << 20) {
            let mut tiled = vec![0u8; src_bytes];
            if crate::plaincopy::copy_mapped_fallback(
                tiled.as_mut_ptr(),
                cpu_ptr as *const u8,
                src_bytes,
            ) {
                let mut uploaded_any = false;
                if let Some(ref layout) = entry.meta.tile_layout {
                    let mip_count = mips.min(layout.mips.len() as u32).max(1);
                    let slice_count = layers.min(layout.slices.max(1)).max(1);
                    let mut linear = Vec::new();
                    for slice in 0..slice_count {
                        for mip in 0..mip_count {
                            let mw = (width >> mip).max(1);
                            let mh = (height >> mip).max(1);
                            let (row_pitch, slice_bytes) =
                                super::texture::mip_linear_bytes(dxgi, mw, mh);
                            if slice_bytes == 0 {
                                continue;
                            }
                            linear.resize(slice_bytes, 0);
                            if layout
                                .detile(&tiled, mip, slice, &mut linear, row_pitch, slice_bytes)
                                .is_ok()
                                && let Some(tex) = entry.gpu.as_mut()
                            {
                                let is_last = slice + 1 == slice_count && mip + 1 == mip_count;
                                if tex
                                    .upload_mip_ex(
                                        &host.vk_dev,
                                        cmd,
                                        staging,
                                        mip,
                                        slice,
                                        dxgi,
                                        &linear,
                                        is_last.then_some(target_layout),
                                    )
                                    .is_ok()
                                {
                                    uploaded_any = true;
                                }
                            }
                        }
                    }
                } else if mip0_bytes > 0
                    && mip0_bytes <= tiled.len()
                    && let Some(tex) = entry.gpu.as_mut()
                    && tex
                        .upload_mip_ex(
                            &host.vk_dev,
                            cmd,
                            staging,
                            0,
                            0,
                            dxgi,
                            &tiled[..mip0_bytes],
                            Some(target_layout),
                        )
                        .is_ok()
                {
                    uploaded_any = true;
                }
                if uploaded_any {
                    host.profile.tex_uploads.fetch_add(1, Ordering::Relaxed);
                }
                if entry.watch.is_none() {
                    entry.watch = crate::watch::track(cpu_ptr, src_bytes, true);
                }
            }
        }
        entry.uploaded = true;
    }

    let tex = entry.gpu.as_mut()?;
    if tex.layout != target_layout {
        tex.transition(
            &host.vk_dev,
            cmd,
            target_layout,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
    }
    Some(tex.view)
}

/// Ensures a `View::Placed` texture (described by raw D3D12.X `ResourceDesc` words +
/// guest `address`) is registered in `VK_TEXTURES` with its `victory-formats` layout.
fn register_placed_texture(
    tex_map: &mut HashMap<usize, RegisteredTexture>,
    res_desc: &[u32; 14],
    address: u64,
) -> Option<usize> {
    if address == 0 || res_desc[0] == 1 {
        return None;
    }
    let key = PLACED_TEX_TAG | ((address as usize) & !PLACED_TEX_TAG);
    if tex_map.contains_key(&key) {
        return Some(key);
    }
    let dim_raw = res_desc[0];
    let width = (u64::from(res_desc[4]) | (u64::from(res_desc[5]) << 32)).clamp(1, 16384) as u32;
    let height = res_desc[6].clamp(1, 16384);
    let array_layers = (res_desc[7] & 0xFFFF).clamp(1, 2048);
    let mip_levels = (res_desc[7] >> 16).clamp(1, 15);
    let raw_fmt = res_desc[8];
    let samples = res_desc[9].max(1);
    let layout_raw = res_desc[11];
    let flags = res_desc[12];
    let dxgi_format = crate::resource::target_format(crate::resource::pc_format(raw_fmt));

    let dim = match dim_raw {
        2 => victory_formats::texture::Dimension::Tex1d,
        3 => victory_formats::texture::Dimension::Tex2d,
        4 => victory_formats::texture::Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match layout_raw {
        0 if dim == victory_formats::texture::Dimension::Tex1d => {
            victory_formats::texture::Swizzle::LINEAR
        }
        0 if flags & 2 != 0 => victory_formats::texture::Swizzle::SW_64KB_Z_X,
        0 if flags & 1 != 0 => victory_formats::texture::Swizzle::SW_64KB_R_X,
        0 => victory_formats::texture::Swizzle::SW_4KB_S,
        1 => victory_formats::texture::Swizzle::LINEAR,
        l if l & !0xff == 0x100 => victory_formats::texture::Swizzle(l & 0xff),
        _ => victory_formats::texture::Swizzle::SW_4KB_S,
    };
    let (tile_layout, tiled_bytes) = match victory_formats::texture::Texture::new(
        &victory_formats::texture::TextureDesc {
            dimension: dim,
            width,
            height,
            depth_or_array: array_layers,
            mips: mip_levels,
            format: raw_fmt,
            samples,
            swizzle,
        },
    ) {
        Ok(t) => {
            let plane = t.planes.into_iter().next().map(|p| p.layout);
            (plane, t.size as usize)
        }
        Err(_) => (None, 0),
    };

    tex_map.insert(
        key,
        RegisteredTexture {
            meta: TextureMeta {
                width,
                height,
                array_layers,
                mip_levels,
                dxgi_format,
                flags,
                cpu_ptr: address as usize,
                tile_layout,
                tiled_bytes,
            },
            gpu: None,
            refused: false,
            uploaded: false,
            rendered_to: false,
            watch: None,
        },
    );
    Some(key)
}

/// Returns `(vk::Image, width, height, vk::Format, vk::ImageLayout)` for `PresentX` frontbuffer blit.
pub fn frontbuffer_info(
    resource: This,
) -> Option<(vk::Image, u32, u32, vk::Format, vk::ImageLayout)> {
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
// Dirty Bindless Descriptor Mirror Queue (Set 2) & Sampler Cache (Set 1 / Set 2)
// ---------------------------------------------------------------------------

static DIRTY_DESCRIPTORS: LazyLock<Mutex<Vec<(bool, u32, u64)>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

pub fn mark_descriptor_dirty(is_sampler: bool, index: u32, handle: u64) {
    let mut q = DIRTY_DESCRIPTORS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if q.len() < 16384 {
        q.push((is_sampler, index, handle));
    }
}

#[derive(Hash, PartialEq, Eq, Clone, Copy)]
struct SamplerKey {
    filter: u32,
    address: [u32; 3],
    max_anisotropy: u32,
    comparison: u32,
    border: u32,
    mip_bias_bits: u32,
    min_lod_bits: u32,
    max_lod_bits: u32,
}

impl From<StaticSampler> for SamplerKey {
    fn from(s: StaticSampler) -> Self {
        Self {
            filter: s.filter,
            address: s.address,
            max_anisotropy: s.max_anisotropy,
            comparison: s.comparison,
            border: s.border,
            mip_bias_bits: s.mip_lod_bias.to_bits(),
            min_lod_bits: s.min_lod.to_bits(),
            max_lod_bits: s.max_lod.to_bits(),
        }
    }
}

static SAMPLER_CACHE: LazyLock<Mutex<HashMap<SamplerKey, vk::Sampler>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn get_or_create_sampler(host: &VulkanHost, s: StaticSampler) -> vk::Sampler {
    let key = SamplerKey::from(s);
    let mut cache = SAMPLER_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&samp) = cache.get(&key) {
        return samp;
    }
    if cache.len() >= 2000 {
        return host.bindless.null_sampler;
    }
    let addr = |a: u32| match a {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    let min_linear = (s.filter & 0x10) != 0;
    let mag_linear = (s.filter & 0x04) != 0;
    let mip_linear = (s.filter & 0x01) != 0;
    let aniso = (s.filter & 0x40) != 0 && s.max_anisotropy > 1;
    let cmp_en = (s.filter & 0x80) != 0;
    let border_color = match s.border {
        1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
    };
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(if mag_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        })
        .min_filter(if min_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        })
        .mipmap_mode(if mip_linear {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        })
        .address_mode_u(addr(s.address[0]))
        .address_mode_v(addr(s.address[1]))
        .address_mode_w(addr(s.address[2]))
        .mip_lod_bias(s.mip_lod_bias.clamp(-15.0, 15.0))
        .anisotropy_enable(aniso)
        .max_anisotropy((s.max_anisotropy as f32).clamp(1.0, 16.0))
        .compare_enable(cmp_en)
        .compare_op(d3d_compare_to_vk(s.comparison))
        .min_lod(s.min_lod.clamp(0.0, 16.0))
        .max_lod(s.max_lod.max(s.min_lod).clamp(0.0, vk::LOD_CLAMP_NONE))
        .border_color(border_color);
    let samp = unsafe { host.vk_dev.device.create_sampler(&info, None) }
        .unwrap_or(host.bindless.null_sampler);
    cache.insert(key, samp);
    samp
}

/// Reusable Set 1 static sampler descriptor sets, cached by `(binding, SamplerKey)` list.
struct StaticSamplerSets {
    pool: vk::DescriptorPool,
    sets: HashMap<Vec<(u32, SamplerKey)>, vk::DescriptorSet>,
}

static STATIC_SAMPLER_SETS: LazyLock<Mutex<Option<StaticSamplerSets>>> =
    LazyLock::new(|| Mutex::new(None));

fn get_or_create_static_sampler_set(
    host: &VulkanHost,
    stages: &[StageMeta],
) -> vk::DescriptorSet {
    let mut entries: Vec<(u32, StaticSampler)> = Vec::new();
    for st in stages {
        for (i, &samp) in st.static_samplers.iter().enumerate() {
            let b = static_sampler_binding(st.stage, i as u32);
            if b < SET_SAMPLERS_COUNT {
                entries.push((b, samp));
            }
        }
    }
    if entries.is_empty() {
        return host.bindless.global_set1;
    }
    let key: Vec<(u32, SamplerKey)> = entries
        .iter()
        .map(|&(b, s)| (b, SamplerKey::from(s)))
        .collect();

    let mut guard = STATIC_SAMPLER_SETS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(|| {
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLER,
            descriptor_count: SET_SAMPLERS_COUNT * 512,
        }];
        let pool = unsafe {
            host.vk_dev.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(512)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .expect("create static sampler descriptor pool");
        StaticSamplerSets {
            pool,
            sets: HashMap::new(),
        }
    });
    if let Some(&ds) = state.sets.get(&key) {
        return ds;
    }
    if state.sets.len() >= 500 {
        return host.bindless.global_set1;
    }
    let layouts = [host.bindless.set1_samplers];
    let Ok(allocated) = (unsafe {
        host.vk_dev.device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(state.pool)
                .set_layouts(&layouts),
        )
    }) else {
        return host.bindless.global_set1;
    };
    let ds = allocated[0];
    let mut infos: Vec<vk::DescriptorImageInfo> = Vec::with_capacity(entries.len());
    for &(_, s) in &entries {
        let samp = get_or_create_sampler(host, s);
        infos.push(vk::DescriptorImageInfo::default().sampler(samp));
    }
    let writes: Vec<vk::WriteDescriptorSet<'_>> = entries
        .iter()
        .enumerate()
        .map(|(idx, &(b, _))| {
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(b)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&infos[idx..idx + 1])
        })
        .collect();
    unsafe { host.vk_dev.device.update_descriptor_sets(&writes, &[]) };
    state.sets.insert(key, ds);
    ds
}

/// Per-submission transient Set 0 pool (reset at the start of every `execute_lists` after fence wait).
static TRANSIENT_SET0_POOL: LazyLock<Mutex<Option<vk::DescriptorPool>>> =
    LazyLock::new(|| Mutex::new(None));

fn reset_and_get_transient_pool(host: &VulkanHost) -> Option<vk::DescriptorPool> {
    let mut guard = TRANSIENT_SET0_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let pool = match *guard {
        Some(p) => p,
        None => {
            const MAX_SETS: u32 = 2048;
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::UNIFORM_BUFFER,
                    descriptor_count: MAX_SETS * 32,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: MAX_SETS * 67,
                },
            ];
            let p = unsafe {
                host.vk_dev.device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                        .max_sets(MAX_SETS)
                        .pool_sizes(&sizes),
                    None,
                )
            }
            .ok()?;
            *guard = Some(p);
            p
        }
    };
    let _ = unsafe {
        host.vk_dev
            .device
            .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
    };
    Some(pool)
}

// ---------------------------------------------------------------------------
// Async DXIL -> SPIR-V -> VkPipeline Cache for D3D12.X Pipelines
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct PipelineDescLinux {
    pub shaders: Vec<(&'static str, Vec<u8>)>,
    pub gfx: LinuxGraphicsState,
}

#[derive(Clone)]
struct StageMeta {
    stage: HwStage,
    user_data: Vec<UserData>,
    push_offset_words: u32,
    root_cbvs: Vec<u8>,
    root_srvs: Vec<u8>,
    root_uavs: Vec<u8>,
    static_samplers: Vec<StaticSampler>,
}

#[derive(Clone)]
struct CompiledPipeline {
    pipeline: vk::Pipeline,
    is_compute: bool,
    is_mesh: bool,
    has_dynamic_topology: bool,
    topology_class: u32,
    stages: Vec<StageMeta>,
    sampler_set: vk::DescriptorSet,
    vb_slots: Vec<(u32, u32)>, // (binding_slot, default_stride)
}

enum CompileState {
    Pending,
    Compiling,
    Ready(Arc<CompiledPipeline>),
    Failed,
}

struct RegisteredPipeline {
    desc: PipelineDescLinux,
    /// Variant cache keyed by `(effective_color_formats, effective_depth_format)` so
    /// dynamic rendering attachments ALWAYS match `VkPipelineRenderingCreateInfo`!
    variants: Mutex<HashMap<(Vec<u32>, Option<u32>), Arc<Mutex<CompileState>>>>,
}

static VK_PIPELINES: LazyLock<Mutex<HashMap<usize, Arc<RegisteredPipeline>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn register_pipeline(pipe: This, desc: PipelineDescLinux) {
    if pipe.is_null() {
        return;
    }
    VK_PIPELINES.lock().unwrap_or_else(|e| e.into_inner()).insert(
        pipe as usize,
        Arc::new(RegisteredPipeline {
            desc,
            variants: Mutex::new(HashMap::new()),
        }),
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
        && let Some(host) = super::host()
    {
        let map = reg.variants.lock().unwrap_or_else(|e| e.into_inner());
        for st_arc in map.values() {
            let st = st_arc.lock().unwrap_or_else(|e| e.into_inner());
            if let CompileState::Ready(cp) = &*st {
                unsafe { host.vk_dev.device.destroy_pipeline(cp.pipeline, None) };
            }
        }
    }
}

fn ready_or_kick_pipeline(
    host: &'static VulkanHost,
    pipe_key: usize,
    active_color_fmts: &[u32],
    active_depth_fmt: Option<u32>,
) -> Option<Arc<CompiledPipeline>> {
    let reg = VK_PIPELINES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pipe_key)?
        .clone();

    let is_compute_desc = reg.desc.shaders.iter().any(|(s, _)| *s == "compute");
    let variant_key = if is_compute_desc {
        (Vec::new(), None)
    } else {
        let cf = if !active_color_fmts.is_empty() {
            active_color_fmts.to_vec()
        } else if !reg.desc.gfx.color_formats.is_empty() {
            reg.desc.gfx.color_formats.clone()
        } else {
            vec![28u32]
        };
        let df = active_depth_fmt.or(reg.desc.gfx.depth_format);
        (cf, df)
    };

    let state_arc = {
        let mut variants = reg.variants.lock().unwrap_or_else(|e| e.into_inner());
        variants
            .entry(variant_key.clone())
            .or_insert_with(|| Arc::new(Mutex::new(CompileState::Pending)))
            .clone()
    };

    let mut st = state_arc.lock().unwrap_or_else(|e| e.into_inner());
    match &*st {
        CompileState::Ready(cp) => return Some(cp.clone()),
        CompileState::Compiling | CompileState::Failed => return None,
        CompileState::Pending => {
            *st = CompileState::Compiling;
        }
    }
    drop(st);

    let desc = reg.desc.clone();
    let state_bg = state_arc.clone();
    host.pipelines.submit_async(move || {
        let built = compile_pipeline_sync(host, &desc, &variant_key.0, variant_key.1);
        let mut st = state_bg.lock().unwrap_or_else(|e| e.into_inner());
        *st = match built {
            Ok(cp) => CompileState::Ready(Arc::new(cp)),
            Err(e) => {
                static WARNED: AtomicU64 = AtomicU64::new(0);
                if WARNED.fetch_add(1, Ordering::Relaxed) < 20 {
                    let stage_names: Vec<&str> = desc.shaders.iter().map(|(s, _)| *s).collect();
                    tracing::warn!(
                        error = %e,
                        ?stage_names,
                        color_fmts = ?variant_key.0,
                        depth_fmt = ?variant_key.1,
                        "native Vulkan PSO build failed"
                    );
                }
                CompileState::Failed
            }
        };
    });
    None
}

fn translate_stage_full(
    container: &[u8],
    vertex_inputs: &[(&str, u32, u32)],
) -> Result<(victory_shader::spirv::SpirvModule, StageMeta, Vec<u8>)> {
    let translated = victory_shader::emit::translate(container)
        .map_err(|e| anyhow::anyhow!("victory-shader translate: {e}"))?;
    let spv = victory_shader::spirv::dxil_to_spirv_with_vertex_inputs(&translated, vertex_inputs)
        .map_err(|e| anyhow::anyhow!("dxil_to_spirv: {e}"))?;
    let meta = StageMeta {
        stage: translated.stage,
        user_data: translated.user_data,
        push_offset_words: spv.push_offset_words,
        root_cbvs: translated.root_cbvs,
        root_srvs: translated.root_srvs,
        root_uavs: translated.root_uavs,
        static_samplers: translated.static_samplers,
    };
    Ok((spv, meta, translated.dxil))
}

fn rect_gs_spirv(vs_dxil: &[u8], ps_dxil: Option<&[u8]>) -> Result<Vec<u32>> {
    let gs_dxil = victory_shader::emit::rect_list_gs(vs_dxil, ps_dxil)
        .map_err(|e| anyhow::anyhow!("rect_list_gs: {e}"))?;
    let host = victory_shader::emit::HostShader {
        stage: HwStage::Vs,
        dxil: gs_dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
    };
    victory_shader::spirv::dxil_to_spirv(&host)
        .map(|m| m.words)
        .map_err(anyhow::Error::msg)
}

fn compile_pipeline_sync(
    host: &VulkanHost,
    desc: &PipelineDescLinux,
    color_fmts: &[u32],
    depth_fmt: Option<u32>,
) -> Result<CompiledPipeline> {
    // 1. Compute pipeline
    if let Some((_, cs_bytes)) = desc.shaders.iter().find(|(s, _)| *s == "compute") {
        let (spv, meta, _) = translate_stage_full(cs_bytes, &[])?;
        let pipe = host.pipelines.create_compute_pipeline_ex(
            &host.vk_dev,
            host.bindless.pipeline_layout,
            &spv.words,
            spv.entry_point,
            spv.wave_size,
            spv.uses_subgroup_size,
            spv.workgroup_size,
        )?;
        let stages = vec![meta];
        let sampler_set = get_or_create_static_sampler_set(host, &stages);
        return Ok(CompiledPipeline {
            pipeline: pipe,
            is_compute: true,
            is_mesh: false,
            has_dynamic_topology: false,
            topology_class: 0,
            stages,
            sampler_set,
            vb_slots: Vec::new(),
        });
    }

    // 2. Mesh + Pixel pipeline (`VK_EXT_mesh_shader`)
    if let Some((_, ms_bytes)) = desc.shaders.iter().find(|(s, _)| *s == "mesh") {
        let (ms_spv, ms_meta, _) = translate_stage_full(ms_bytes, &[])?;
        let (fs_spv, fs_meta) = match desc.shaders.iter().find(|(s, _)| *s == "pixel") {
            Some((_, ps_bytes)) => {
                let (s, m, _) = translate_stage_full(ps_bytes, &[])?;
                (Some(s), Some(m))
            }
            None => (None, None),
        };
        let opts = desc.gfx.to_vk_options(color_fmts.len());
        let pipe = host.pipelines.create_mesh_pipeline(
            &host.vk_dev,
            host.bindless.pipeline_layout,
            &ms_spv.words,
            fs_spv.as_ref().map(|s| s.words.as_slice()),
            ms_spv.uses_subgroup_size,
            fs_spv.as_ref().is_some_and(|s| s.uses_subgroup_size),
            color_fmts,
            depth_fmt,
            &opts,
        )?;
        let mut stages = vec![ms_meta];
        if let Some(m) = fs_meta {
            stages.push(m);
        }
        let sampler_set = get_or_create_static_sampler_set(host, &stages);
        return Ok(CompiledPipeline {
            pipeline: pipe,
            is_compute: false,
            is_mesh: true,
            has_dynamic_topology: false,
            topology_class: 0,
            stages,
            sampler_set,
            vb_slots: Vec::new(),
        });
    }

    // 3. Graphics VS (+ optional Rect-List GS) + optional PS pipeline
    let (_, vs_bytes) = desc
        .shaders
        .iter()
        .find(|(s, _)| *s == "vertex")
        .ok_or_else(|| anyhow::anyhow!("pipeline has neither vertex, mesh, nor compute shader"))?;
    let vin_map: Vec<(&str, u32, u32)> = desc
        .gfx
        .input_elements
        .iter()
        .enumerate()
        .map(|(loc, e)| (e.semantic.as_str(), e.semantic_index, loc as u32))
        .collect();
    let (vs_spv, vs_meta, vs_dxil) = translate_stage_full(vs_bytes, &vin_map)?;
    let (fs_spv, fs_meta, fs_dxil) = match desc.shaders.iter().find(|(s, _)| *s == "pixel") {
        Some((_, ps_bytes)) => {
            let (s, m, d) = translate_stage_full(ps_bytes, &[])?;
            (Some(s), Some(m), Some(d))
        }
        None => (None, None, None),
    };
    let gs_words = if desc.gfx.topology_type == 19 {
        rect_gs_spirv(&vs_dxil, fs_dxil.as_deref()).ok()
    } else {
        None
    };

    let mut opts = desc.gfx.to_vk_options(color_fmts.len());
    // Ensure any VS Input Location declared in SPIR-V (even if stream omitted InputLayout)
    // has a matching VkVertexInputAttributeDescription (prevents VUID-07904).
    ensure_vs_spirv_input_locations(&vs_spv.words, &mut opts);

    let vb_slots: Vec<(u32, u32)> = opts
        .vertex_bindings
        .iter()
        .map(|b| (b.binding, b.stride))
        .collect();
    let topo = match desc.gfx.topology_type {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    };
    let pipe = host.pipelines.create_graphics_pipeline_ex(
        &host.vk_dev,
        host.bindless.pipeline_layout,
        &vs_spv.words,
        gs_words.as_deref(),
        fs_spv.as_ref().map(|s| s.words.as_slice()),
        vs_spv.uses_subgroup_size,
        fs_spv.as_ref().is_some_and(|s| s.uses_subgroup_size),
        color_fmts,
        depth_fmt,
        topo,
        &opts,
    )?;
    let mut stages = vec![vs_meta];
    if let Some(m) = fs_meta {
        stages.push(m);
    }
    let sampler_set = get_or_create_static_sampler_set(host, &stages);
    Ok(CompiledPipeline {
        pipeline: pipe,
        is_compute: false,
        is_mesh: false,
        has_dynamic_topology: gs_words.is_none(),
        topology_class: desc.gfx.topology_type,
        stages,
        sampler_set,
        vb_slots,
    })
}

/// Scans SPIR-V `OpVariable ... Input` + `OpDecorate ... Location` to guarantee every
/// Vertex shader input location has a matching `VkVertexInputAttributeDescription`.
fn ensure_vs_spirv_input_locations(words: &[u32], opts: &mut GraphicsPipelineOptions) {
    if words.len() < 5 {
        return;
    }
    const OP_DECORATE: u16 = 71;
    const OP_VARIABLE: u16 = 59;
    const STORAGE_INPUT: u32 = 1;
    const DEC_LOCATION: u32 = 30;
    const DEC_BUILTIN: u32 = 11;

    let mut loc_by_id: HashMap<u32, u32> = HashMap::new();
    let mut builtin_ids: Vec<u32> = Vec::new();
    let mut input_var_ids: Vec<u32> = Vec::new();

    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_DECORATE && wc >= 3 {
            let id = words[i + 1];
            let dec = words[i + 2];
            if dec == DEC_LOCATION && wc >= 4 {
                loc_by_id.insert(id, words[i + 3]);
            } else if dec == DEC_BUILTIN {
                builtin_ids.push(id);
            }
        } else if op == OP_VARIABLE && wc >= 4 && words[i + 3] == STORAGE_INPUT {
            input_var_ids.push(words[i + 2]);
        }
        i += wc;
    }

    let mut missing_locs: Vec<u32> = Vec::new();
    for id in input_var_ids {
        if builtin_ids.contains(&id) {
            continue;
        }
        if let Some(&loc) = loc_by_id.get(&id)
            && !opts.vertex_attributes.iter().any(|a| a.location == loc)
            && !missing_locs.contains(&loc)
        {
            missing_locs.push(loc);
        }
    }
    if missing_locs.is_empty() {
        return;
    }
    if !opts.vertex_bindings.iter().any(|b| b.binding == 0) {
        opts.vertex_bindings.push(vk::VertexInputBindingDescription {
            binding: 0,
            stride: 16,
            input_rate: vk::VertexInputRate::VERTEX,
        });
    }
    for loc in missing_locs {
        opts.vertex_attributes.push(vk::VertexInputAttributeDescription {
            location: loc,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 0,
        });
    }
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

#[derive(Clone)]
enum RootSlot {
    Empty,
    Constants(Vec<u32>),
    View(u64),
    Table(u64),
}

struct ReplayState {
    pipeline: usize,
    topology_raw: u32,
    rtvs: Vec<usize>,
    dsv: Option<usize>,
    heaps: [usize; 2], // [0] view heap, [1] sampler heap
    graphics_roots: Vec<RootSlot>,
    compute_roots: Vec<RootSlot>,
    vb_views: Vec<(u64, u32, u32)>,
    ib_view: Option<(u64, u32, u32)>,
    viewport: Option<vk::Viewport>,
    scissor: Option<vk::Rect2D>,
    blend_factor: [f32; 4],
    stencil_ref: u32,
    rendering_active: bool,
    active_color_formats: Vec<u32>,
    active_depth_format: Option<u32>,
}

impl Default for ReplayState {
    fn default() -> Self {
        Self {
            pipeline: 0,
            topology_raw: 4, // D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
            rtvs: Vec::new(),
            dsv: None,
            heaps: [0; 2],
            graphics_roots: Vec::new(),
            compute_roots: Vec::new(),
            vb_views: Vec::new(),
            ib_view: None,
            viewport: None,
            scissor: None,
            blend_factor: [0.0; 4],
            stencil_ref: 0,
            rendering_active: false,
            active_color_formats: Vec::new(),
            active_depth_format: None,
        }
    }
}

impl ReplayState {
    fn end_rendering(&mut self, dev: &ash::Device, cmd: vk::CommandBuffer) {
        if self.rendering_active {
            unsafe { dev.cmd_end_rendering(cmd) };
            self.rendering_active = false;
            self.active_color_formats.clear();
            self.active_depth_format = None;
        }
    }

    fn roots_mut(&mut self, compute: bool) -> &mut Vec<RootSlot> {
        if compute {
            &mut self.compute_roots
        } else {
            &mut self.graphics_roots
        }
    }

    fn roots_ref(&self, compute: bool) -> &[RootSlot] {
        if compute {
            &self.compute_roots
        } else {
            &self.graphics_roots
        }
    }

    fn set_root_slot(&mut self, compute: bool, slot: u32, val: RootSlot) {
        let r = self.roots_mut(compute);
        let idx = slot as usize;
        if idx >= r.len() {
            r.resize(idx + 1, RootSlot::Empty);
        }
        r[idx] = val;
    }

    fn table_byte_offset(&self, handle: u64) -> u32 {
        for &h in &self.heaps {
            if h == 0 {
                continue;
            }
            let heap = crate::descriptor::heap(h as This);
            if let Some(idx) = heap.index(handle) {
                let stride = if heap.samplers() { 16u32 } else { 32u32 };
                return idx.saturating_mul(stride);
            }
        }
        if let Some((heap, idx)) = crate::descriptor::shader_slot(handle) {
            let stride = if heap.samplers() { 16u32 } else { 32u32 };
            return idx.saturating_mul(stride);
        }
        0
    }

    fn pack_push_constants(&self, compiled: &CompiledPipeline, compute: bool) -> [u32; PUSH_CONSTANT_WORDS as usize] {
        let mut out = [0u32; PUSH_CONSTANT_WORDS as usize];
        let roots = self.roots_ref(compute);
        for st in &compiled.stages {
            let base = st.push_offset_words as usize;
            for u in &st.user_data {
                let dst = base + u.index as usize;
                if dst >= out.len() {
                    continue;
                }
                let slot = usize::from(u.slot);
                let val = match u.root {
                    RootType::Constants => match roots.get(slot) {
                        Some(RootSlot::Constants(vs)) => {
                            vs.get(u.dword as usize).copied().unwrap_or(0)
                        }
                        _ => 0,
                    },
                    RootType::Table => match roots.get(slot) {
                        Some(RootSlot::Table(handle)) => self.table_byte_offset(*handle),
                        _ => 0,
                    },
                    RootType::Other(kind) => {
                        if kind == victory_shader::emit::USER_VIEW_BIAS {
                            // `stage_guest_bytes` stages starting at exact `addr`, so byte bias is 0.
                            0
                        } else if kind == victory_shader::emit::USER_VIEW_ADDRESS
                            || kind == victory_shader::emit::USER_VIEW_ADDRESS + 1
                        {
                            let addr = match roots.get(slot) {
                                Some(RootSlot::Table(h)) => {
                                    let entry = *h + u64::from(u.dword) * 4;
                                    crate::descriptor::view(entry)
                                        .and_then(|v| linux_buffer_range_and_stride(&v))
                                        .map(|(a, _, _)| a)
                                        .unwrap_or(0)
                                }
                                Some(RootSlot::View(a)) => *a,
                                _ => 0,
                            };
                            if kind == victory_shader::emit::USER_VIEW_ADDRESS {
                                addr as u32
                            } else {
                                (addr >> 32) as u32
                            }
                        } else {
                            0
                        }
                    }
                    _ => 0,
                };
                out[dst] = val;
            }
        }
        out
    }
}

/// Computes `(guest_addr, byte_len, element_stride)` for a D3D12.X buffer view,
/// matching `descriptor/host.rs` `buffer_range` + `view_stride` layouts.
fn linux_buffer_range_and_stride(view: &View) -> Option<(u64, usize, u32)> {
    const BUFFER: u32 = 1;
    let elem_bytes = |fmt: u32| -> u64 {
        crate::resource::element(crate::resource::pc_format(fmt)).map_or(0, |(b, _)| b)
    };
    match view {
        View::Constant(addr, size) => (*addr != 0 && *size > 0).then(|| (*addr, (*size as usize).clamp(16, 65536), 16)),
        View::Shader(res, None) | View::Unordered(res, _, None) => {
            let (ptr, bytes) = crate::resource::buffer_bytes(*res as This)?;
            Some((ptr as u64, (bytes as usize).clamp(16, 4 << 20), 4))
        }
        View::Shader(res, Some(w)) => {
            let (ptr, full_bytes) = crate::resource::buffer_bytes(*res as This)?;
            let base = ptr as u64;
            if w[1] != BUFFER {
                return Some((base, (full_bytes as usize).clamp(16, 4 << 20), 4));
            }
            let first = u64::from(w[4]) | (u64::from(w[5]) << 32);
            let count = u64::from(w[6]);
            let struct_stride = w[7];
            let raw = (w[8] & 1) != 0;
            let elem = if struct_stride > 0 {
                u64::from(struct_stride)
            } else if raw {
                4
            } else {
                elem_bytes(w[0]).max(4)
            };
            let start = base.saturating_add(first.saturating_mul(elem));
            let view_len = count.saturating_mul(elem);
            let len = if view_len > 0 {
                view_len
            } else {
                full_bytes.saturating_sub(first.saturating_mul(elem))
            };
            let stride = if struct_stride > 0 {
                struct_stride
            } else if raw {
                1
            } else {
                elem as u32
            };
            Some((start, (len as usize).clamp(16, 4 << 20), stride))
        }
        View::Unordered(res, _, Some(w)) => {
            let (ptr, full_bytes) = crate::resource::buffer_bytes(*res as This)?;
            let base = ptr as u64;
            if w[1] != BUFFER {
                return Some((base, (full_bytes as usize).clamp(16, 4 << 20), 4));
            }
            let first = u64::from(w[2]) | (u64::from(w[3]) << 32);
            let count = u64::from(w[4]);
            let struct_stride = w[5];
            let raw = (w[8] & 1) != 0;
            let elem = if struct_stride > 0 {
                u64::from(struct_stride)
            } else if raw {
                4
            } else {
                elem_bytes(w[0]).max(4)
            };
            let start = base.saturating_add(first.saturating_mul(elem));
            let view_len = count.saturating_mul(elem);
            let len = if view_len > 0 {
                view_len
            } else {
                full_bytes.saturating_sub(first.saturating_mul(elem))
            };
            let stride = if struct_stride > 0 {
                struct_stride
            } else if raw {
                1
            } else {
                elem as u32
            };
            Some((start, (len as usize).clamp(16, 4 << 20), stride))
        }
        View::Placed(unordered, res_desc, view_desc) if res_desc[0] == BUFFER => {
            let base = u64::from(view_desc[10]) | (u64::from(view_desc[11]) << 32);
            if base == 0 {
                return None;
            }
            let full_bytes = u64::from(res_desc[4]) | (u64::from(res_desc[5]) << 32);
            let (first, count, struct_stride, raw, fmt) = if *unordered {
                (
                    u64::from(view_desc[2]) | (u64::from(view_desc[3]) << 32),
                    u64::from(view_desc[4]),
                    view_desc[5],
                    (view_desc[8] & 1) != 0,
                    view_desc[0],
                )
            } else {
                (
                    u64::from(view_desc[4]) | (u64::from(view_desc[5]) << 32),
                    u64::from(view_desc[6]),
                    view_desc[7],
                    (view_desc[8] & 1) != 0,
                    view_desc[0],
                )
            };
            let elem = if struct_stride > 0 {
                u64::from(struct_stride)
            } else if raw {
                4
            } else {
                elem_bytes(fmt).max(4)
            };
            let start = base.saturating_add(first.saturating_mul(elem));
            let view_len = count.saturating_mul(elem);
            let len = if view_len > 0 {
                view_len
            } else {
                full_bytes.saturating_sub(first.saturating_mul(elem))
            };
            let stride = if struct_stride > 0 {
                struct_stride
            } else if raw {
                1
            } else {
                elem as u32
            };
            Some((start, (len as usize).clamp(16, 4 << 20), stride))
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct PersistentSet2Slot {
    slab_idx: usize,
    offset: u64,
    capacity: usize,
    guest_addr: u64,
    byte_len: usize,
    stride: u32,
    buffer: vk::Buffer,
}

/// Persistent `HOST_VISIBLE | HOST_COHERENT` system-RAM arena for background Set 2
/// buffer descriptors (`ResourceDescriptorHeap`), avoiding per-frame `StagingRing`
/// copies and `vkUpdateDescriptorSets` churn when slot ranges are unchanged.
struct Set2BufferArena {
    slabs: Vec<HostBuffer>,
    cursor: usize,
    total_bytes: usize,
    slots: HashMap<(u32, u32), PersistentSet2Slot>,
}

impl Set2BufferArena {
    const SLAB_BYTES: usize = 32 << 20;
    const MAX_ARENA_BYTES: usize = 1024 << 20;

    fn new() -> Self {
        Self {
            slabs: Vec::new(),
            cursor: 0,
            total_bytes: 0,
            slots: HashMap::new(),
        }
    }

    fn upload(
        &mut self,
        host: &VulkanHost,
        key: (u32, u32),
        guest_addr: u64,
        len: usize,
        align: usize,
        stride: u32,
    ) -> Option<(vk::Buffer, u64, u64, bool)> {
        if guest_addr == 0 || len == 0 {
            return None;
        }
        let clamped = len.clamp(16, 4 << 20);
        if let Some(slot) = self.slots.get_mut(&key)
            && slot.capacity >= clamped
            && let Some(slab) = self.slabs.get(slot.slab_idx)
        {
            let dst = unsafe { slab.mapped.as_ptr().add(slot.offset as usize) };
            if !crate::plaincopy::copy_mapped_fallback(dst, guest_addr as *const u8, clamped) {
                return None;
            }
            host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
            let len_changed = slot.byte_len != clamped;
            slot.guest_addr = guest_addr;
            slot.byte_len = clamped;
            slot.stride = stride;
            return Some((slot.buffer, slot.offset, clamped as u64, len_changed));
        }

        let align = align.max(16);
        let need_new_slab = match self.slabs.last() {
            Some(slab) => {
                let aligned = (self.cursor + align - 1) & !(align - 1);
                aligned.checked_add(clamped).is_none_or(|end| end as u64 > slab.size)
            }
            None => true,
        };
        if need_new_slab {
            let slab_sz = Self::SLAB_BYTES.max(clamped);
            if self.total_bytes.saturating_add(slab_sz) > Self::MAX_ARENA_BYTES {
                return None;
            }
            let slab = HostBuffer::new(
                &host.vk_dev,
                slab_sz as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                false,
            )
            .ok()?;
            self.total_bytes += slab.size as usize;
            self.slabs.push(slab);
            self.cursor = 0;
        }

        let slab_idx = self.slabs.len() - 1;
        let aligned = (self.cursor + align - 1) & !(align - 1);
        let slab = &self.slabs[slab_idx];
        let dst = unsafe { slab.mapped.as_ptr().add(aligned) };
        if !crate::plaincopy::copy_mapped_fallback(dst, guest_addr as *const u8, clamped) {
            return None;
        }
        self.cursor = aligned + clamped;
        host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
        let buffer = slab.buffer;
        let offset = aligned as u64;
        self.slots.insert(
            key,
            PersistentSet2Slot {
                slab_idx,
                offset,
                capacity: clamped,
                guest_addr,
                byte_len: clamped,
                stride,
                buffer,
            },
        );
        Some((buffer, offset, clamped as u64, true))
    }

    fn refresh_small_inplace(
        &self,
        host: &VulkanHost,
        touched: &std::collections::HashSet<(u32, u32)>,
    ) {
        let mut refresh_bytes = 0usize;
        for (&key, slot) in &self.slots {
            if touched.contains(&key) || slot.byte_len > (64 << 10) {
                continue;
            }
            if refresh_bytes.saturating_add(slot.byte_len) > (2 << 20) {
                continue;
            }
            if let Some(slab) = self.slabs.get(slot.slab_idx) {
                let dst = unsafe { slab.mapped.as_ptr().add(slot.offset as usize) };
                if crate::plaincopy::copy_mapped_fallback(
                    dst,
                    slot.guest_addr as *const u8,
                    slot.byte_len,
                ) {
                    refresh_bytes += slot.byte_len;
                    host.bindless.set_view_stride(key.1, slot.stride);
                    host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

static SET2_BUFFER_ARENA: LazyLock<Mutex<Set2BufferArena>> =
    LazyLock::new(|| Mutex::new(Set2BufferArena::new()));

#[allow(clippy::too_many_arguments)]
fn sync_set2_buffer_slot(
    host: &VulkanHost,
    arena: &mut Set2BufferArena,
    staging: &mut StagingRing,
    staged_cache: &mut StagedCache,
    is_bg_flush: bool,
    binding: u32,
    index: u32,
    addr: u64,
    sz: usize,
    align: usize,
    stride: u32,
    touched_buf_keys: &mut std::collections::HashSet<(u32, u32)>,
    buf_infos: &mut Vec<vk::DescriptorBufferInfo>,
    pending: &mut Vec<(u32, u32, vk::DescriptorType, usize, bool)>,
) {
    host.bindless.set_view_stride(index, stride);
    touched_buf_keys.insert((binding, index));
    let updated = if is_bg_flush {
        match arena.upload(host, (binding, index), addr, sz, align, stride) {
            Some((buf, off, range, true)) => Some((buf, off, range)),
            Some((_, _, _, false)) => None,
            None => stage_guest_bytes(host, staging, staged_cache, addr, sz, align),
        }
    } else {
        if let Some(slot) = arena.slots.get_mut(&(binding, index)) {
            slot.byte_len = 0;
        }
        stage_guest_bytes(host, staging, staged_cache, addr, sz, align)
    };
    if let Some((buf, off, range)) = updated {
        let idx = buf_infos.len();
        buf_infos.push(
            vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(off)
                .range(range),
        );
        pending.push((
            binding,
            index,
            vk::DescriptorType::STORAGE_BUFFER,
            idx,
            false,
        ));
    }
}

type StagedCache = HashMap<(u64, usize), (vk::Buffer, u64, u64)>;

/// Uploads `len` guest bytes starting at `guest_addr` into the active staging ring slice
/// (or an overflow host-RAM buffer if the primary slice fills up), deduplicating identical
/// `(addr, len)` ranges within the same submission and updating `card_copies` telemetry.
fn stage_guest_bytes(
    host: &VulkanHost,
    staging: &mut StagingRing,
    cache: &mut StagedCache,
    guest_addr: u64,
    len: usize,
    align: usize,
) -> Option<(vk::Buffer, u64, u64)> {
    if guest_addr == 0 || len == 0 {
        return None;
    }
    let clamped = len.min(4 << 20);
    if let Some(&cached) = cache.get(&(guest_addr, clamped)) {
        return Some(cached);
    }
    let (buf, off, dst) = staging.alloc_with_dev(&host.vk_dev, clamped, align).ok()?;
    if !crate::plaincopy::copy_mapped_fallback(dst, guest_addr as *const u8, clamped) {
        return None;
    }
    host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
    let res = (buf, off, clamped as u64);
    cache.insert((guest_addr, clamped), res);
    Some(res)
}

/// Mirrors dirty descriptors written into shader-visible heaps AND refreshes active
/// Set 2 dynamic buffers into the current submission's `StagingRing` slice before
/// commands execute on the GPU.
fn flush_dirty_descriptors_to_set2(
    host: &VulkanHost,
    cmd: vk::CommandBuffer,
    tex_map: &mut HashMap<usize, RegisteredTexture>,
    staging: &mut StagingRing,
    staged_cache: &mut StagedCache,
    extra_handles: &[(bool, u32, u64)],
) {
    let mut dirty: Vec<(bool, u32, u64)> = {
        let mut q = DIRTY_DESCRIPTORS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    dirty.extend_from_slice(extra_handles);

    let max_view = host.bindless.view_slots.saturating_sub(1);
    let max_samp = host.bindless.sampler_slots.saturating_sub(1);

    let mut img_infos: Vec<vk::DescriptorImageInfo> = Vec::new();
    let mut buf_infos: Vec<vk::DescriptorBufferInfo> = Vec::new();
    // (binding, array_element, ty, info_idx, is_image)
    let mut pending: Vec<(u32, u32, vk::DescriptorType, usize, bool)> = Vec::new();
    let mut arena = SET2_BUFFER_ARENA
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut touched_buf_keys: std::collections::HashSet<(u32, u32)> =
        std::collections::HashSet::new();
    let mut deferred_tex_dirty: Vec<(bool, u32, u64)> = Vec::new();
    let mut bg_tex_uploads: usize = 0;
    let is_bg_flush = extra_handles.is_empty();

    for (is_sampler, index, handle) in dirty {
        let Some(v) = crate::descriptor::view(handle) else {
            continue;
        };
        if is_sampler {
            if index >= max_samp {
                continue;
            }
            let samp = match v {
                View::Sampler(words) => {
                    let s = StaticSampler {
                        filter: words[0],
                        address: [words[1], words[2], words[3]],
                        mip_lod_bias: f32::from_bits(words[4]),
                        max_anisotropy: words[5].clamp(1, 16),
                        comparison: words[6],
                        border: 0,
                        min_lod: f32::from_bits(words[11]),
                        max_lod: f32::from_bits(words[12]),
                    };
                    get_or_create_sampler(host, s)
                }
                View::ConsoleSampler(_) => host.bindless.null_sampler,
                _ => continue,
            };
            let idx = img_infos.len();
            img_infos.push(vk::DescriptorImageInfo::default().sampler(samp));
            pending.push((
                BINDLESS_SAMPLERS,
                index,
                vk::DescriptorType::SAMPLER,
                idx,
                true,
            ));
            continue;
        }
        if index >= max_view {
            continue;
        }
        match v {
            View::Shader(res, _) => {
                if tex_map.contains_key(&res) {
                    let already_gpu = tex_map.get(&res).is_some_and(|e| e.uploaded);
                    if is_bg_flush && !already_gpu && bg_tex_uploads >= 16 {
                        deferred_tex_dirty.push((false, index, handle));
                        continue;
                    }
                    let before_up = host.profile.tex_uploads.load(Ordering::Relaxed);
                    if let Some(view) = sync_texture_from_cpu_ptr(
                        host,
                        cmd,
                        staging,
                        tex_map,
                        res,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    ) {
                        if host.profile.tex_uploads.load(Ordering::Relaxed) > before_up {
                            bg_tex_uploads += 1;
                        }
                        let idx = img_infos.len();
                        img_infos.push(
                            vk::DescriptorImageInfo::default()
                                .image_view(view)
                                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                        );
                        pending.push((
                            BINDLESS_SAMPLED_IMAGES,
                            index,
                            vk::DescriptorType::SAMPLED_IMAGE,
                            idx,
                            true,
                        ));
                    }
                } else if let Some((addr, sz, stride)) = linux_buffer_range_and_stride(&v) {
                    sync_set2_buffer_slot(
                        host,
                        &mut arena,
                        staging,
                        staged_cache,
                        is_bg_flush,
                        BINDLESS_SRV_BUFFERS,
                        index,
                        addr,
                        sz,
                        16,
                        stride,
                        &mut touched_buf_keys,
                        &mut buf_infos,
                        &mut pending,
                    );
                }
            }
            View::Unordered(res, _, _) => {
                if tex_map.contains_key(&res) {
                    if let Some(view) = sync_texture_from_cpu_ptr(
                        host,
                        cmd,
                        staging,
                        tex_map,
                        res,
                        vk::ImageLayout::GENERAL,
                    ) {
                        let supports_storage = tex_map
                            .get(&res)
                            .and_then(|e| e.gpu.as_ref())
                            .is_some_and(|t| t.usage.contains(vk::ImageUsageFlags::STORAGE));
                        if supports_storage {
                            let idx = img_infos.len();
                            img_infos.push(
                                vk::DescriptorImageInfo::default()
                                    .image_view(view)
                                    .image_layout(vk::ImageLayout::GENERAL),
                            );
                            pending.push((
                                BINDLESS_STORAGE_IMAGES,
                                index,
                                vk::DescriptorType::STORAGE_IMAGE,
                                idx,
                                true,
                            ));
                        }
                    }
                } else if let Some((addr, sz, stride)) = linux_buffer_range_and_stride(&v) {
                    sync_set2_buffer_slot(
                        host,
                        &mut arena,
                        staging,
                        staged_cache,
                        is_bg_flush,
                        BINDLESS_UAV_BUFFERS,
                        index,
                        addr,
                        sz,
                        16,
                        stride,
                        &mut touched_buf_keys,
                        &mut buf_infos,
                        &mut pending,
                    );
                }
            }
            View::Constant(addr, size) => {
                let sz = (size as usize).clamp(16, 65536);
                sync_set2_buffer_slot(
                    host,
                    &mut arena,
                    staging,
                    staged_cache,
                    is_bg_flush,
                    BINDLESS_CBV_BUFFERS,
                    index,
                    addr,
                    sz,
                    256,
                    16,
                    &mut touched_buf_keys,
                    &mut buf_infos,
                    &mut pending,
                );
            }
            View::Placed(unordered, ref res_desc, _) => {
                if res_desc[0] == 1 {
                    if let Some((addr, width, stride)) = linux_buffer_range_and_stride(&v) {
                        let binding = if unordered {
                            BINDLESS_UAV_BUFFERS
                        } else {
                            BINDLESS_SRV_BUFFERS
                        };
                        sync_set2_buffer_slot(
                            host,
                            &mut arena,
                            staging,
                            staged_cache,
                            is_bg_flush,
                            binding,
                            index,
                            addr,
                            width,
                            16,
                            stride,
                            &mut touched_buf_keys,
                            &mut buf_infos,
                            &mut pending,
                        );
                    }
                } else if let View::Placed(unordered, res_desc, view_desc) = v {
                    let address = u64::from(view_desc[10]) | (u64::from(view_desc[11]) << 32);
                    if address != 0
                        && let Some(key) = register_placed_texture(tex_map, &res_desc, address)
                    {
                        let already_gpu = tex_map.get(&key).is_some_and(|e| e.uploaded);
                        if is_bg_flush && !already_gpu && bg_tex_uploads >= 16 {
                            deferred_tex_dirty.push((false, index, handle));
                            continue;
                        }
                        let (binding, ty, layout) = if unordered {
                            (
                                BINDLESS_STORAGE_IMAGES,
                                vk::DescriptorType::STORAGE_IMAGE,
                                vk::ImageLayout::GENERAL,
                            )
                        } else {
                            (
                                BINDLESS_SAMPLED_IMAGES,
                                vk::DescriptorType::SAMPLED_IMAGE,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            )
                        };
                        let before_up = host.profile.tex_uploads.load(Ordering::Relaxed);
                        if let Some(view) =
                            sync_texture_from_cpu_ptr(host, cmd, staging, tex_map, key, layout)
                        {
                            if host.profile.tex_uploads.load(Ordering::Relaxed) > before_up {
                                bg_tex_uploads += 1;
                            }
                            let idx = img_infos.len();
                            img_infos.push(
                                vk::DescriptorImageInfo::default()
                                    .image_view(view)
                                    .image_layout(layout),
                            );
                            pending.push((binding, index, ty, idx, true));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if !deferred_tex_dirty.is_empty() {
        let mut q = DIRTY_DESCRIPTORS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let room = 16384usize.saturating_sub(q.len());
        q.extend(deferred_tex_dirty.into_iter().take(room));
    }

    // Refresh small (<= 64 KiB) persistent Set 2 arena slots in-place once per
    // presented frame (bounded to <= 2 MiB/frame) with ZERO vkUpdateDescriptorSets calls.
    static LAST_REFRESH_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    let cur_frame = crate::frame::current();
    if is_bg_flush && LAST_REFRESH_FRAME.swap(cur_frame, Ordering::Relaxed) != cur_frame {
        arena.refresh_small_inplace(host, &touched_buf_keys);
    }
    drop(arena);

    if pending.is_empty() {
        return;
    }
    let writes: Vec<vk::WriteDescriptorSet<'_>> = pending
        .iter()
        .map(|&(binding, elem, ty, info_idx, is_image)| {
            let w = vk::WriteDescriptorSet::default()
                .dst_set(host.bindless.global_set2)
                .dst_binding(binding)
                .dst_array_element(elem)
                .descriptor_type(ty);
            if is_image {
                w.image_info(&img_infos[info_idx..info_idx + 1])
            } else {
                w.buffer_info(&buf_infos[info_idx..info_idx + 1])
            }
        })
        .collect();
    unsafe { host.vk_dev.device.update_descriptor_sets(&writes, &[]) };
}

/// Scans active root descriptor tables for any descriptors copied directly into
/// placed shader-visible heaps without calling `Create*View` / `CopyDescriptors`.
fn collect_bound_table_handles(st: &ReplayState, compute: bool) -> Vec<(bool, u32, u64)> {
    let mut out = Vec::new();
    for slot in st.roots_ref(compute) {
        if let RootSlot::Table(base_handle) = *slot
            && let Some((heap, base_idx)) = crate::descriptor::shader_slot(base_handle)
        {
            let is_samp = heap.samplers();
            let step = if is_samp { 16u64 } else { 32u64 };
            for i in 0..16u32 {
                let h = base_handle.wrapping_add(u64::from(i) * step);
                if crate::descriptor::view(h).is_some() {
                    out.push((is_samp, base_idx + i, h));
                }
            }
        }
    }
    out
}

/// Allocates a per-draw Set 0 if the pipeline uses any root CBVs/SRVs/UAVs,
/// uploading guest buffer bytes into `staging` so multiple draws in the same
/// submission never overwrite each other's descriptors.
fn build_set0_for_draw(
    host: &VulkanHost,
    transient_pool: Option<vk::DescriptorPool>,
    compiled: &CompiledPipeline,
    st: &ReplayState,
    compute: bool,
    staging: &mut StagingRing,
    staged_cache: &mut StagedCache,
) -> vk::DescriptorSet {
    let needs_per_draw_root = compiled.stages.iter().any(|s| {
        !s.root_cbvs.is_empty()
            || s.root_srvs.iter().any(|&slot| {
                slot != victory_shader::emit::SLOT_STRIDES
                    && slot != victory_shader::emit::SLOT_MEMORY
            })
            || s.root_uavs
                .iter()
                .any(|&slot| slot != victory_shader::emit::SLOT_FAULTS)
    });
    if !needs_per_draw_root {
        return host.bindless.global_set0;
    }
    let Some(pool) = transient_pool else {
        return host.bindless.global_set0;
    };
    let layouts = [host.bindless.set0_root];
    let Ok(allocated) = (unsafe {
        host.vk_dev.device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )
    }) else {
        return host.bindless.global_set0;
    };
    let ds = allocated[0];

    let roots = st.roots_ref(compute);
    let mut infos: Vec<vk::DescriptorBufferInfo> = Vec::new();
    let mut specs: Vec<(u32, vk::DescriptorType, usize)> = Vec::new();

    let mut bind_buf = |binding: u32, ty: vk::DescriptorType, guest_addr: Option<u64>, max_sz: usize| {
        if specs.iter().any(|&(b, _, _)| b == binding) {
            return;
        }
        let info = match guest_addr.and_then(|a| stage_guest_bytes(host, staging, staged_cache, a, max_sz, 256)) {
            Some((buf, off, sz)) => vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(off)
                .range(sz),
            None => vk::DescriptorBufferInfo::default()
                .buffer(host.bindless.null_buffer.buffer)
                .offset(0)
                .range(65536),
        };
        let idx = infos.len();
        infos.push(info);
        specs.push((binding, ty, idx));
    };

    let mut bind_strides = false;
    for stage in &compiled.stages {
        for &slot in &stage.root_cbvs {
            let addr = match roots.get(usize::from(slot)) {
                Some(RootSlot::View(a)) if *a != 0 => Some(*a),
                _ => None,
            };
            bind_buf(
                root_cbv_binding(u32::from(slot)),
                vk::DescriptorType::UNIFORM_BUFFER,
                addr,
                65536,
            );
        }
        for &slot in &stage.root_srvs {
            if slot == victory_shader::emit::SLOT_STRIDES {
                bind_strides = true;
                continue;
            }
            if slot == victory_shader::emit::SLOT_MEMORY {
                bind_buf(ROOT_BINDING_MEMORY, vk::DescriptorType::STORAGE_BUFFER, None, 65536);
                continue;
            }
            let addr = match roots.get(usize::from(slot)) {
                Some(RootSlot::View(a)) if *a != 0 => Some(*a),
                _ => None,
            };
            bind_buf(
                root_srv_binding(u32::from(slot)),
                vk::DescriptorType::STORAGE_BUFFER,
                addr,
                2 << 20,
            );
        }
        for &slot in &stage.root_uavs {
            if slot == victory_shader::emit::SLOT_FAULTS {
                bind_buf(ROOT_BINDING_FAULTS, vk::DescriptorType::STORAGE_BUFFER, None, 65536);
                continue;
            }
            let addr = match roots.get(usize::from(slot)) {
                Some(RootSlot::View(a)) if *a != 0 => Some(*a),
                _ => None,
            };
            bind_buf(
                root_uav_binding(u32::from(slot)),
                vk::DescriptorType::STORAGE_BUFFER,
                addr,
                2 << 20,
            );
        }
    }
    if bind_strides && !specs.iter().any(|&(b, _, _)| b == ROOT_BINDING_STRIDES) {
        let idx = infos.len();
        infos.push(
            vk::DescriptorBufferInfo::default()
                .buffer(host.bindless.strides_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
        );
        specs.push((ROOT_BINDING_STRIDES, vk::DescriptorType::STORAGE_BUFFER, idx));
    }

    if !specs.is_empty() {
        let writes: Vec<vk::WriteDescriptorSet<'_>> = specs
            .iter()
            .map(|&(binding, ty, idx)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(binding)
                    .descriptor_type(ty)
                    .buffer_info(&infos[idx..idx + 1])
            })
            .collect();
        unsafe { host.vk_dev.device.update_descriptor_sets(&writes, &[]) };
    } else {
        // Fallback: bind binding 0 to null_buffer.
        let null_info = [vk::DescriptorBufferInfo::default()
            .buffer(host.bindless.null_buffer.buffer)
            .offset(0)
            .range(65536)];
        let w = [vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(ROOT_CBV_BASE)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&null_info)];
        unsafe { host.vk_dev.device.update_descriptor_sets(&w, &[]) };
    }
    ds
}

/// Records a concise diagnostic of the first few draws when `VICTORY_VK_DRAW_TRACE=1` so
/// black-screen issues can be pinned down to exact RT/viewport/scissor/PSO/VB/root values.
fn debug_trace_draw(
    kind: &str,
    count_a: u32,
    count_b: u32,
    cp: &CompiledPipeline,
    st: &ReplayState,
    push_words: &[u32],
) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    if !std::env::var_os("VICTORY_VK_DRAW_TRACE").is_some_and(|v| v == "1") {
        return;
    }
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    let f = crate::frame::current();
    if n < 12 || f == 30 || f == 120 || f == 195 || f == 256 {
        static FRAME_LOGGED: AtomicU64 = AtomicU64::new(u64::MAX);
        if n >= 12 && FRAME_LOGGED.swap(f, Ordering::Relaxed) == f {
            return;
        }
        let ud_len: usize = cp
            .stages
            .iter()
            .map(|s| s.user_data.len() + s.push_offset_words as usize)
            .max()
            .unwrap_or(0)
            .min(push_words.len());
        let nonzero_push: Vec<(usize, String)> = push_words[..ud_len]
            .iter()
            .enumerate()
            .filter(|&(_, &w)| w != 0)
            .take(16)
            .map(|(i, w)| (i, format!("{w:#x}")))
            .collect();
        tracing::info!(
            draw_idx = n,
            frame = f,
            kind,
            count_a,
            count_b,
            rtvs = ?st.rtvs,
            dsv = ?st.dsv,
            color_fmts = ?st.active_color_formats,
            depth_fmt = ?st.active_depth_format,
            viewport = ?st.viewport,
            scissor = ?st.scissor,
            topo_raw = st.topology_raw,
            topo_class = cp.topology_class,
            dyn_topo = cp.has_dynamic_topology,
            vb_slots = ?cp.vb_slots,
            vb_bound = ?st.vb_views.iter().take(4).collect::<Vec<_>>(),
            ib = ?st.ib_view,
            ?nonzero_push,
            "[VK-DRAW-TRACE]"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn bind_pipeline_and_state(
    host: &VulkanHost,
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    transient_pool: Option<vk::DescriptorPool>,
    compiled: &CompiledPipeline,
    st: &ReplayState,
    compute: bool,
    staging: &mut StagingRing,
    staged_cache: &mut StagedCache,
) {
    let bp = if compute {
        vk::PipelineBindPoint::COMPUTE
    } else {
        vk::PipelineBindPoint::GRAPHICS
    };
    let set0 = build_set0_for_draw(
        host,
        transient_pool,
        compiled,
        st,
        compute,
        staging,
        staged_cache,
    );
    let sets = [set0, compiled.sampler_set, host.bindless.global_set2];
    let push_words = st.pack_push_constants(compiled, compute);
    if !compute {
        debug_trace_draw("gfx", 0, 0, compiled, st, &push_words);
    }
    unsafe {
        dev.cmd_bind_pipeline(cmd, bp, compiled.pipeline);
        dev.cmd_bind_descriptor_sets(cmd, bp, host.bindless.pipeline_layout, 0, &sets, &[]);
        let bytes = std::slice::from_raw_parts(
            push_words.as_ptr().cast::<u8>(),
            push_words.len() * 4,
        );
        dev.cmd_push_constants(
            cmd,
            host.bindless.pipeline_layout,
            vk::ShaderStageFlags::ALL,
            0,
            bytes,
        );
        if !compute {
            dev.cmd_set_blend_constants(cmd, &st.blend_factor);
            dev.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, st.stencil_ref);
            if compiled.has_dynamic_topology {
                let topo = match (compiled.topology_class, st.topology_raw) {
                    (1, _) | (_, 1) => vk::PrimitiveTopology::POINT_LIST,
                    (2, 3) | (_, 3) if compiled.topology_class == 2 => vk::PrimitiveTopology::LINE_STRIP,
                    (2, _) => vk::PrimitiveTopology::LINE_LIST,
                    (_, 5) => vk::PrimitiveTopology::TRIANGLE_STRIP,
                    (_, 6) => vk::PrimitiveTopology::TRIANGLE_FAN,
                    _ => vk::PrimitiveTopology::TRIANGLE_LIST,
                };
                dev.cmd_set_primitive_topology(cmd, topo);
            }
        }
    }
}

fn bind_vertex_buffers(
    host: &VulkanHost,
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    compiled: &CompiledPipeline,
    st: &ReplayState,
    staging: &mut StagingRing,
    staged_cache: &mut StagedCache,
) {
    if compiled.vb_slots.is_empty() {
        return;
    }
    for &(slot, default_stride) in &compiled.vb_slots {
        let view = st.vb_views.get(slot as usize).copied().unwrap_or((0, 0, 0));
        let (buf, off, sz, stride) = if view.0 != 0 && view.1 > 0 {
            if let Some((b, o, s)) =
                stage_guest_bytes(host, staging, staged_cache, view.0, view.1 as usize, 16)
            {
                (b, o, s, u64::from(view.2.max(default_stride)))
            } else {
                (host.bindless.null_buffer.buffer, 0, 65536, u64::from(default_stride))
            }
        } else {
            (host.bindless.null_buffer.buffer, 0, 65536, u64::from(default_stride))
        };
        unsafe {
            dev.cmd_bind_vertex_buffers2(cmd, slot, &[buf], &[off], Some(&[sz]), Some(&[stride]));
        }
    }
}

fn bind_index_buffer(
    host: &VulkanHost,
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    st: &ReplayState,
    staging: &mut StagingRing,
    staged_cache: &mut StagedCache,
) -> bool {
    let Some((addr, size, fmt)) = st.ib_view else {
        return false;
    };
    if addr == 0 || size == 0 {
        return false;
    }
    let idx_ty = if fmt == 42 {
        vk::IndexType::UINT32
    } else {
        vk::IndexType::UINT16
    };
    let Some((buf, off, _)) =
        stage_guest_bytes(host, staging, staged_cache, addr, size as usize, 16)
    else {
        return false;
    };
    unsafe { dev.cmd_bind_index_buffer(cmd, buf, off, idx_ty) };
    true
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

    crate::descriptor::sync_heaps_linux();
    let dev = &host.vk_dev.device;
    let mut tex_map = VK_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let mut staging = host.staging.lock().unwrap_or_else(|e| e.into_inner());
    let completed = unsafe { dev.get_semaphore_counter_value(host.timeline) }.unwrap_or(0);
    staging.begin_frame(&host.vk_dev, host.timeline, completed)?;
    let transient_pool = reset_and_get_transient_pool(host);
    let mesh_ext = host
        .vk_dev
        .features
        .has_mesh_shader
        .then(|| ash::ext::mesh_shader::Device::new(&host.vk_dev.instance, &host.vk_dev.device));

    let signal_val = host.run_oneshot(|cmd| {
        let mut staged_cache = StagedCache::new();
        let mut synced_tables: std::collections::HashSet<(bool, u32, u64)> =
            std::collections::HashSet::new();
        flush_dirty_descriptors_to_set2(
            host,
            cmd,
            &mut tex_map,
            &mut staging,
            &mut staged_cache,
            &[],
        );

        let mut st = ReplayState::default();

        for list in batches {
            for op in list {
                match op {
                    VkCmd::SetPipeline(p) => {
                        st.pipeline = *p;
                    }
                    VkCmd::SetTopology(t) => {
                        st.topology_raw = *t;
                    }
                    VkCmd::SetBlendFactor(f) => {
                        st.blend_factor = *f;
                    }
                    VkCmd::SetStencilRef(r) => {
                        st.stencil_ref = *r;
                    }
                    VkCmd::SetDescriptorHeaps(hs) => {
                        st.heaps = [0, 0];
                        for &h in hs {
                            if h == 0 {
                                continue;
                            }
                            let heap = crate::descriptor::heap(h as This);
                            if heap.samplers() {
                                st.heaps[1] = h;
                            } else {
                                st.heaps[0] = h;
                            }
                        }
                    }
                    VkCmd::SetViewports(vps) => {
                        if let Some(v) = vps.first() {
                            let h = v.height.max(1.0);
                            st.viewport = Some(vk::Viewport {
                                x: v.x,
                                y: v.y + h,
                                width: v.width.max(1.0),
                                height: -h,
                                min_depth: v.min_depth,
                                max_depth: v.max_depth,
                            });
                            if st.rendering_active {
                                unsafe { dev.cmd_set_viewport(cmd, 0, &[st.viewport.unwrap()]) };
                            }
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
                            if st.rendering_active {
                                unsafe { dev.cmd_set_scissor(cmd, 0, &[st.scissor.unwrap()]) };
                            }
                        }
                    }
                    VkCmd::SetRenderTargets { rtvs, dsv } => {
                        st.end_rendering(dev, cmd);
                        st.rtvs.clone_from(rtvs);
                        st.dsv = *dsv;
                    }
                    VkCmd::SetRootConstants {
                        compute,
                        slot,
                        offset,
                        values,
                    } => {
                        let roots = st.roots_mut(*compute);
                        let idx = *slot as usize;
                        if idx >= roots.len() {
                            roots.resize(idx + 1, RootSlot::Empty);
                        }
                        if !matches!(roots[idx], RootSlot::Constants(_)) {
                            roots[idx] = RootSlot::Constants(Vec::new());
                        }
                        if let RootSlot::Constants(ref mut vec) = roots[idx] {
                            let need = (*offset as usize) + values.len();
                            if vec.len() < need {
                                vec.resize(need, 0);
                            }
                            vec[*offset as usize..need].copy_from_slice(values);
                        }
                    }
                    VkCmd::SetRootView {
                        compute,
                        slot,
                        address,
                    } => {
                        st.set_root_slot(*compute, *slot, RootSlot::View(*address));
                    }
                    VkCmd::SetRootTable {
                        compute,
                        slot,
                        handle,
                    } => {
                        st.set_root_slot(*compute, *slot, RootSlot::Table(*handle));
                    }
                    VkCmd::SetVertexBuffers { start, views } => {
                        let end = (*start as usize) + views.len();
                        if st.vb_views.len() < end {
                            st.vb_views.resize(end, (0, 0, 0));
                        }
                        for (i, &v) in views.iter().enumerate() {
                            st.vb_views[(*start as usize) + i] = v;
                        }
                    }
                    VkCmd::SetIndexBuffer {
                        address,
                        size,
                        format,
                    } => {
                        st.ib_view = Some((*address, *size, *format));
                    }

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
                                if tex
                                    .upload_mip(&host.vk_dev, cmd, &mut staging, mip, 0, &tmp)
                                    .is_ok()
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
                        let table_handles: Vec<(bool, u32, u64)> = collect_bound_table_handles(&st, false)
                            .into_iter()
                            .filter(|h| synced_tables.insert(*h))
                            .collect();
                        if !table_handles.is_empty() {
                            st.end_rendering(dev, cmd);
                            flush_dirty_descriptors_to_set2(
                                host,
                                cmd,
                                &mut tex_map,
                                &mut staging,
                                &mut staged_cache,
                                &table_handles,
                            );
                        }
                        if !st.rendering_active {
                            begin_dynamic_pass(host, dev, cmd, &mut tex_map, &mut st);
                        }
                        if !st.rendering_active {
                            host.profile.skip_rt.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let Some(cp) = ready_or_kick_pipeline(
                            host,
                            st.pipeline,
                            &st.active_color_formats,
                            st.active_depth_format,
                        ) else {
                            host.profile.drop_pso.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        if cp.is_compute || cp.is_mesh {
                            host.profile.skip_kind.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        bind_pipeline_and_state(
                            host,
                            dev,
                            cmd,
                            transient_pool,
                            &cp,
                            &st,
                            false,
                            &mut staging,
                            &mut staged_cache,
                        );
                        bind_vertex_buffers(
                            host,
                            dev,
                            cmd,
                            &cp,
                            &st,
                            &mut staging,
                            &mut staged_cache,
                        );
                        unsafe {
                            dev.cmd_draw(
                                cmd,
                                *vertices,
                                (*instances).max(1),
                                *first,
                                *first_instance,
                            );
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
                        let table_handles: Vec<(bool, u32, u64)> = collect_bound_table_handles(&st, false)
                            .into_iter()
                            .filter(|h| synced_tables.insert(*h))
                            .collect();
                        if !table_handles.is_empty() {
                            st.end_rendering(dev, cmd);
                            flush_dirty_descriptors_to_set2(
                                host,
                                cmd,
                                &mut tex_map,
                                &mut staging,
                                &mut staged_cache,
                                &table_handles,
                            );
                        }
                        if !st.rendering_active {
                            begin_dynamic_pass(host, dev, cmd, &mut tex_map, &mut st);
                        }
                        if !st.rendering_active {
                            host.profile.skip_rt.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let Some(cp) = ready_or_kick_pipeline(
                            host,
                            st.pipeline,
                            &st.active_color_formats,
                            st.active_depth_format,
                        ) else {
                            host.profile.drop_pso.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        if cp.is_compute || cp.is_mesh {
                            host.profile.skip_kind.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if !bind_index_buffer(host, dev, cmd, &st, &mut staging, &mut staged_cache) {
                            host.profile.skip_ib.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        bind_pipeline_and_state(
                            host,
                            dev,
                            cmd,
                            transient_pool,
                            &cp,
                            &st,
                            false,
                            &mut staging,
                            &mut staged_cache,
                        );
                        bind_vertex_buffers(
                            host,
                            dev,
                            cmd,
                            &cp,
                            &st,
                            &mut staging,
                            &mut staged_cache,
                        );
                        unsafe {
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
                    VkCmd::DispatchMesh { x, y, z } => {
                        let Some(ref mesh_dev) = mesh_ext else {
                            host.profile.skip_kind.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        let table_handles: Vec<(bool, u32, u64)> = collect_bound_table_handles(&st, false)
                            .into_iter()
                            .filter(|h| synced_tables.insert(*h))
                            .collect();
                        if !table_handles.is_empty() {
                            st.end_rendering(dev, cmd);
                            flush_dirty_descriptors_to_set2(
                                host,
                                cmd,
                                &mut tex_map,
                                &mut staging,
                                &mut staged_cache,
                                &table_handles,
                            );
                        }
                        if !st.rendering_active {
                            begin_dynamic_pass(host, dev, cmd, &mut tex_map, &mut st);
                        }
                        if !st.rendering_active {
                            host.profile.skip_rt.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let Some(cp) = ready_or_kick_pipeline(
                            host,
                            st.pipeline,
                            &st.active_color_formats,
                            st.active_depth_format,
                        ) else {
                            host.profile.drop_pso.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        if !cp.is_mesh {
                            host.profile.skip_kind.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        bind_pipeline_and_state(
                            host,
                            dev,
                            cmd,
                            transient_pool,
                            &cp,
                            &st,
                            false,
                            &mut staging,
                            &mut staged_cache,
                        );
                        unsafe {
                            mesh_dev.cmd_draw_mesh_tasks(
                                cmd,
                                (*x).min(65535),
                                (*y).max(1).min(65535),
                                (*z).max(1).min(65535),
                            );
                        }
                        DRAWN_TOTAL.fetch_add(1, Ordering::Relaxed);
                        host.profile.draws.fetch_add(1, Ordering::Relaxed);
                    }
                    VkCmd::Dispatch { x, y, z } => {
                        st.end_rendering(dev, cmd);
                        let table_handles: Vec<(bool, u32, u64)> = collect_bound_table_handles(&st, true)
                            .into_iter()
                            .filter(|h| synced_tables.insert(*h))
                            .collect();
                        if !table_handles.is_empty() {
                            flush_dirty_descriptors_to_set2(
                                host,
                                cmd,
                                &mut tex_map,
                                &mut staging,
                                &mut staged_cache,
                                &table_handles,
                            );
                        }
                        let Some(cp) = ready_or_kick_pipeline(host, st.pipeline, &[], None) else {
                            host.profile.drop_pso.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        if !cp.is_compute {
                            host.profile.skip_kind.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        bind_pipeline_and_state(
                            host,
                            dev,
                            cmd,
                            transient_pool,
                            &cp,
                            &st,
                            true,
                            &mut staging,
                            &mut staged_cache,
                        );
                        unsafe {
                            dev.cmd_dispatch(
                                cmd,
                                (*x).min(65535),
                                (*y).min(65535),
                                (*z).min(65535),
                            );
                        }
                        DISPATCHED_TOTAL.fetch_add(1, Ordering::Relaxed);
                    }
                    VkCmd::ExecuteIndirect {
                        kind,
                        stride,
                        max,
                        args_addr,
                        count_addr,
                    } => {
                        let count = match count_addr {
                            Some(ca) if *ca != 0 => {
                                let mut c = 0u32;
                                if crate::plaincopy::copy_mapped_fallback(
                                    (&raw mut c).cast::<u8>(),
                                    *ca as *const u8,
                                    4,
                                ) {
                                    c.min(*max).min(1024)
                                } else {
                                    0
                                }
                            }
                            _ => (*max).min(1024),
                        };
                        if count == 0 || *args_addr == 0 || *stride < 12 {
                            host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let total_bytes = (count as usize).saturating_mul(*stride as usize);
                        match *kind {
                            // DrawIndirect (0) / DrawIndexedIndirect (1)
                            0 | 1 => {
                                let table_handles: Vec<(bool, u32, u64)> = collect_bound_table_handles(&st, false)
                                    .into_iter()
                                    .filter(|h| synced_tables.insert(*h))
                                    .collect();
                                if !table_handles.is_empty() {
                                    st.end_rendering(dev, cmd);
                                    flush_dirty_descriptors_to_set2(
                                        host,
                                        cmd,
                                        &mut tex_map,
                                        &mut staging,
                                        &mut staged_cache,
                                        &table_handles,
                                    );
                                }
                                if !st.rendering_active {
                                    begin_dynamic_pass(host, dev, cmd, &mut tex_map, &mut st);
                                }
                                if !st.rendering_active {
                                    host.profile.skip_rt.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                let Some(cp) = ready_or_kick_pipeline(
                                    host,
                                    st.pipeline,
                                    &st.active_color_formats,
                                    st.active_depth_format,
                                ) else {
                                    host.profile.drop_pso.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                };
                                if cp.is_compute || cp.is_mesh {
                                    host.profile.skip_kind.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                if *kind == 1
                                    && !bind_index_buffer(
                                        host,
                                        dev,
                                        cmd,
                                        &st,
                                        &mut staging,
                                        &mut staged_cache,
                                    )
                                {
                                    host.profile.skip_ib.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                let Some((buf, off, _)) = stage_guest_bytes(
                                    host,
                                    &mut staging,
                                    &mut staged_cache,
                                    *args_addr,
                                    total_bytes,
                                    16,
                                ) else {
                                    host.profile.skip_stage.fetch_add(1, Ordering::Relaxed);
                                    host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                };
                                bind_pipeline_and_state(
                                    host,
                                    dev,
                                    cmd,
                                    transient_pool,
                                    &cp,
                                    &st,
                                    false,
                                    &mut staging,
                                    &mut staged_cache,
                                );
                                bind_vertex_buffers(
                                    host,
                                    dev,
                                    cmd,
                                    &cp,
                                    &st,
                                    &mut staging,
                                    &mut staged_cache,
                                );
                                unsafe {
                                    if *kind == 0 {
                                        dev.cmd_draw_indirect(cmd, buf, off, count, *stride);
                                    } else {
                                        dev.cmd_draw_indexed_indirect(
                                            cmd, buf, off, count, *stride,
                                        );
                                    }
                                }
                                DRAWN_TOTAL.fetch_add(u64::from(count), Ordering::Relaxed);
                                host.profile.draws.fetch_add(u64::from(count), Ordering::Relaxed);
                            }
                            // DispatchIndirect (2)
                            2 => {
                                st.end_rendering(dev, cmd);
                                let Some(cp) = ready_or_kick_pipeline(host, st.pipeline, &[], None)
                                else {
                                    host.profile.drop_pso.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                };
                                if !cp.is_compute {
                                    host.profile.skip_kind.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                let mut raw = vec![0u8; total_bytes];
                                if !crate::plaincopy::copy_mapped_fallback(
                                    raw.as_mut_ptr(),
                                    *args_addr as *const u8,
                                    total_bytes,
                                ) {
                                    host.profile.skip_stage.fetch_add(1, Ordering::Relaxed);
                                    host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                bind_pipeline_and_state(
                                    host,
                                    dev,
                                    cmd,
                                    transient_pool,
                                    &cp,
                                    &st,
                                    true,
                                    &mut staging,
                                    &mut staged_cache,
                                );
                                for i in 0..count as usize {
                                    let base = i * (*stride as usize);
                                    if base + 12 > raw.len() {
                                        break;
                                    }
                                    let x = u32::from_le_bytes(
                                        raw[base..base + 4].try_into().unwrap(),
                                    )
                                    .min(65535);
                                    let y = u32::from_le_bytes(
                                        raw[base + 4..base + 8].try_into().unwrap(),
                                    )
                                    .min(65535);
                                    let z = u32::from_le_bytes(
                                        raw[base + 8..base + 12].try_into().unwrap(),
                                    )
                                    .min(65535);
                                    if x > 0 && y > 0 && z > 0 {
                                        unsafe { dev.cmd_dispatch(cmd, x, y, z) };
                                        DISPATCHED_TOTAL.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            _ => {
                                host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                            }
                        }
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
    let mut color_fmts: Vec<u32> = Vec::with_capacity(st.rtvs.len());
    let mut extent = vk::Extent2D {
        width: 1920,
        height: 1080,
    };
    let mut have_extent = false;

    for &r in &st.rtvs {
        let dxgi_fmt = tex_map.get(&r).map(|e| e.meta.dxgi_format).unwrap_or(28);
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
            color_fmts.push(dxgi_fmt);
            color_atts.push(
                vk::RenderingAttachmentInfo::default()
                    .image_view(tex.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE),
            );
            if let Some(entry) = tex_map.get_mut(&r) {
                entry.rendered_to = true;
            }
        }
    }

    let mut depth_dxgi: Option<u32> = None;
    let mut has_stencil = false;
    let depth_att = st.dsv.and_then(|d| {
        let dxgi_fmt = tex_map.get(&d).map(|e| e.meta.dxgi_format)?;
        let tex = ensure_texture(host, tex_map, d)?;
        if !is_depth_format(tex.format) {
            return None;
        }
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
        depth_dxgi = Some(dxgi_fmt);
        has_stencil = matches!(
            tex.format,
            vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
        );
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
        if has_stencil {
            info = info.stencil_attachment(da);
        }
    }
    unsafe {
        dev.cmd_begin_rendering(cmd, &info);
        let vp = st.viewport.unwrap_or(vk::Viewport {
            x: 0.0,
            y: extent.height as f32,
            width: extent.width as f32,
            height: -(extent.height as f32),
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
    st.active_color_formats = color_fmts;
    st.active_depth_format = depth_dxgi;
    st.rendering_active = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::memory::HostBuffer;

    #[test]
    fn linux_graphics_state_parses_stream_subobjects() {
        let mut gfx = LinuxGraphicsState::default();
        // Subobject 14: topology_type = 3 (TRIANGLE)
        let topo: [u32; 2] = [14, 3];
        unsafe { gfx.read_subobject(14, topo.as_ptr().cast()) };
        assert_eq!(gfx.topology_type, 3);

        // Subobject 15: RT formats [28, 62], count = 2
        let mut rt = [0u32; 10];
        rt[0] = 15;
        rt[1] = 28; // R8G8B8A8_UNORM
        rt[2] = 62; // R8_UINT (integer!)
        rt[9] = 2;
        unsafe { gfx.read_subobject(15, rt.as_ptr().cast()) };
        assert_eq!(gfx.color_formats, vec![28, 62]);

        // Subobject 16: DSV format 40 (D32_FLOAT)
        let dsv: [u32; 2] = [16, 40];
        unsafe { gfx.read_subobject(16, dsv.as_ptr().cast()) };
        assert_eq!(gfx.depth_format, Some(40));
    }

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
            tile_layout: None,
            tiled_bytes: 0,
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
        let rb =
            HostBuffer::new(&host.vk_dev, 4096, vk::BufferUsageFlags::TRANSFER_DST, true).unwrap();
        crate::descriptor::sync_heaps_linux();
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
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&b),
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                });
            dev.cmd_copy_image_to_buffer(
                cmd,
                img_b,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                rb.buffer,
                &[region],
            );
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

    #[test]
    fn cpu_ptr_detiled_texture_uploads_to_vram_and_matches_readback() {
        use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

        let host = super::super::host().expect("native VulkanHost on Arc B580");
        let w = 32u32;
        let h = 32u32;
        let dxgi = 28u32; // DXGI_FORMAT_R8G8B8A8_UNORM
        let tex_info = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth_or_array: 1,
            mips: 1,
            format: dxgi,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .expect("SW_4KB_S layout");
        let layout = tex_info.planes[0].layout.clone();

        // Build linear RGBA pattern and tile it into console SW_4KB_S memory.
        let mut linear = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                linear[off] = (x * 8) as u8;
                linear[off + 1] = (y * 8) as u8;
                linear[off + 2] = 0xA5;
                linear[off + 3] = 0xFF;
            }
        }
        let mut tiled = vec![0u8; tex_info.size as usize];
        layout
            .tile(&mut tiled, 0, 0, &linear, (w * 4) as usize, linear.len())
            .expect("tile into SW_4KB_S");

        // Place guest tiled memory in an isolated 64 KiB-aligned anonymous mmap so
        // `watch::track`'s 64 KiB `mprotect(PROT_READ)` never touches the glibc heap.
        let map_len = ((tiled.len() + 0x1_FFFF) & !0xFFFF).max(0x2_0000);
        let raw_map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(raw_map, libc::MAP_FAILED, "mmap guest texture");
        let aligned_ptr = ((raw_map as usize + 0xFFFF) & !0xFFFF) as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(tiled.as_ptr(), aligned_ptr, tiled.len());
        }

        let fake_res = 0xDEADBEEF_0010usize as This;
        register_texture(
            fake_res,
            TextureMeta {
                width: w,
                height: h,
                array_layers: 1,
                mip_levels: 1,
                dxgi_format: dxgi,
                flags: 0,
                cpu_ptr: aligned_ptr as usize,
                tile_layout: Some(layout),
                tiled_bytes: tiled.len(),
            },
        );

        let before = host.profile.tex_uploads.load(Ordering::Relaxed);
        {
            let mut tex_map = VK_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
            let mut staging = host.staging.lock().unwrap_or_else(|e| e.into_inner());
            let completed =
                unsafe { host.vk_dev.device.get_semaphore_counter_value(host.timeline) }
                    .unwrap_or(0);
            staging
                .begin_frame(&host.vk_dev, host.timeline, completed)
                .unwrap();
            let sig = host
                .run_oneshot(|cmd| {
                    let view = sync_texture_from_cpu_ptr(
                        host,
                        cmd,
                        &mut staging,
                        &mut tex_map,
                        fake_res as usize,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                    assert!(view.is_some(), "detiled texture must allocate & upload");
                })
                .unwrap();
            staging.mark_submitted(sig);
        }
        let after = host.profile.tex_uploads.load(Ordering::Relaxed);
        assert!(after > before, "tex_uploads counter must increment");

        // Read back pixel (10, 7) from Arc B580 VRAM and verify detiled bytes match!
        let (img, _, _, _, old_layout) = frontbuffer_info(fake_res).expect("in VRAM");
        let rb =
            HostBuffer::new(&host.vk_dev, 4096, vk::BufferUsageFlags::TRANSFER_DST, true).unwrap();
        crate::descriptor::sync_heaps_linux();
    let dev = &host.vk_dev.device;
        host.run_oneshot(|cmd| unsafe {
            let b = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(img)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&b),
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: 10, y: 7, z: 0 })
                .image_extent(vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                });
            dev.cmd_copy_image_to_buffer(
                cmd,
                img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                rb.buffer,
                &[region],
            );
        })
        .unwrap();
        assert_eq!(&rb.as_slice()[0..4], &[80, 56, 0xA5, 0xFF]);
        rb.destroy(&host.vk_dev);
        unregister_texture(fake_res);
        unsafe {
            libc::munmap(raw_map, map_len);
        }
    }

    #[test]
    fn dynamic_buffer_staging_and_cache_dedup_increments_card_copies() {
        let host = super::super::host().expect("native VulkanHost on Arc B580");
        let guest_data: Vec<u32> = (0..64).map(|i| 0xB580_0000 | i).collect();
        let bytes_len = guest_data.len() * 4;

        let before = host.profile.card_copies.load(Ordering::Relaxed);
        let mut staging = host.staging.lock().unwrap_or_else(|e| e.into_inner());
        let completed =
            unsafe { host.vk_dev.device.get_semaphore_counter_value(host.timeline) }.unwrap_or(0);
        staging
            .begin_frame(&host.vk_dev, host.timeline, completed)
            .unwrap();
        let mut cache = StagedCache::new();
        let a = stage_guest_bytes(
            host,
            &mut staging,
            &mut cache,
            guest_data.as_ptr() as u64,
            bytes_len,
            256,
        )
        .expect("stage guest dynamic buffer");
        let b = stage_guest_bytes(
            host,
            &mut staging,
            &mut cache,
            guest_data.as_ptr() as u64,
            bytes_len,
            256,
        )
        .expect("cached hit");
        assert_eq!(a, b, "same (addr, len) in one submission must deduplicate");
        assert_eq!(
            host.profile.card_copies.load(Ordering::Relaxed),
            before + 1,
            "card_copies must increment once for deduplicated staging"
        );
    }
}
