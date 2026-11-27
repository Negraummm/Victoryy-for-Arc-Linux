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
    ROOT_BINDING_MEMORY, ROOT_BINDING_STRIDES, ROOT_CBV_BASE, SET_SAMPLERS_COUNT, root_cbv_binding,
    root_srv_binding, root_uav_binding, static_sampler_binding,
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
        source_box: Option<[u32; 6]>,
    },
    CopyTextureToTexture {
        dst: usize,
        dst_subresource: u32,
        src: usize,
        src_subresource: u32,
        x: u32,
        y: u32,
        z: u32,
        source_box: Option<[u32; 6]>,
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
                    self.rt_blends[i] = data.add(8 + i * 40).cast::<[u32; 10]>().read_unaligned();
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
    host_written: bool,
    watch: Option<crate::watch::Tracked>,
    watched_pages: Option<(usize, usize)>,
    last_fingerprint: u64,
    last_used_frame: u64,
}

const PLACED_TEX_TAG: usize = 1usize << 62;

static VK_TEXTURES: LazyLock<Mutex<HashMap<usize, RegisteredTexture>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Reverse map from 64 KiB console page index -> registered texture keys watched on that page,
/// enabling O(1) dirty-texture detection when guest CPU writes to movie frames (Bink2) or
/// dynamic UI glyph atlases without rewriting descriptors.
static PAGE_TO_TEXTURES: LazyLock<Mutex<HashMap<usize, Vec<usize>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Reverse map from `cpu_ptr` -> live `Resource` texture key so placed SRVs aliasing
/// GPU-written / CopyTextureRegion-populated committed/placed resources reuse the same `VkImage`.
static CPU_PTR_TO_RESOURCE: LazyLock<Mutex<HashMap<usize, usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Tracks the most recently GPU-rendered/UAV-written texture owning `(cpu_ptr, width, height, vk_format)`
/// so transient render-target aliasing (multiple `CreatePlacedResource` wrappers over the same
/// heap address in RAGE's 3D frame graph) reads the live GPU-rendered `VkImage` instead of zeros!
static LIVE_RT_BY_ADDR: LazyLock<Mutex<HashMap<(usize, u32, u32, i32), usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn note_live_gpu_texture(tex_map: &HashMap<usize, RegisteredTexture>, key: usize) {
    if let Some(e) = tex_map.get(&key)
        && e.meta.cpu_ptr != 0
        && let Some(ref gpu) = e.gpu
    {
        LIVE_RT_BY_ADDR
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                (
                    e.meta.cpu_ptr,
                    e.meta.width,
                    e.meta.height,
                    gpu.format.as_raw(),
                ),
                key,
            );
    }
}

fn resolve_aliased_gpu_texture(tex_map: &HashMap<usize, RegisteredTexture>, key: usize) -> usize {
    if let Some(e) = tex_map.get(&key)
        && !e.rendered_to
        && !e.host_written
        && e.meta.cpu_ptr != 0
    {
        let fmt_raw = dxgi_to_vk_format(e.meta.dxgi_format).as_raw();
        if let Some(&live_key) = LIVE_RT_BY_ADDR
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(e.meta.cpu_ptr, e.meta.width, e.meta.height, fmt_raw))
            && live_key != key
            && tex_map
                .get(&live_key)
                .is_some_and(|le| le.gpu.is_some() && (le.rendered_to || le.host_written))
        {
            return live_key;
        }
    }
    key
}

/// Timeline-fenced retired textures destroyed lazily once `completed >= retire_val`
/// (eliminating synchronous `vkDeviceWaitIdle()` stalls during streaming!).
static RETIRED_TEXTURES: LazyLock<Mutex<Vec<(u64, VulkanTexture)>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));
static LAST_SUBMIT_TIMELINE: AtomicU64 = AtomicU64::new(0);
static LAST_WATCH_EPOCH: AtomicU64 = AtomicU64::new(0);
static LAST_WATCH_STAMP: AtomicU64 = AtomicU64::new(0);
static FRAME_GRAPH_CAPTURED: AtomicU64 = AtomicU64::new(0);
static FRAME_GRAPH_RT_TARGETS: LazyLock<Mutex<Vec<usize>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));
pub(super) fn frame_graph_captured() -> u64 {
    FRAME_GRAPH_CAPTURED.load(Ordering::Acquire)
}

fn frame_graph_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("VICTORY_FRAME_GRAPH_DUMP").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

pub(super) fn timing_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("VICTORY_TIMING").as_deref() == Some(std::ffi::OsStr::new("1"))
            || std::env::var_os("VICTORY_VK_DEBUG").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

#[inline]
fn is_redundant_adjacent_uav_barrier(previous_was_barrier: bool, command: &VkCmd) -> bool {
    previous_was_barrier && matches!(command, VkCmd::BarrierUav)
}

fn batch_needs_shader_descriptors(batches: &[Vec<VkCmd>]) -> bool {
    batches.iter().flatten().any(|command| {
        matches!(
            command,
            VkCmd::Draw { .. }
                | VkCmd::DrawIndexed { .. }
                | VkCmd::Dispatch { .. }
                | VkCmd::DispatchMesh { .. }
                | VkCmd::ExecuteIndirect { .. }
        )
    })
}

fn record_known_uav_writes(
    hazards: &mut super::hazard::HazardTracker,
    pipeline: &CompiledPipeline,
) {
    for stage in pipeline
        .stages
        .iter()
        .filter(|stage| !stage.root_uavs.is_empty())
    {
        let flags = match stage.stage {
            HwStage::Cs => vk::PipelineStageFlags2::COMPUTE_SHADER,
            HwStage::Ps => vk::PipelineStageFlags2::FRAGMENT_SHADER,
            HwStage::Ms => vk::PipelineStageFlags2::MESH_SHADER_EXT,
            _ => vk::PipelineStageFlags2::VERTEX_SHADER,
        };
        hazards.mark_global_uav_write(flags);
    }
}

fn emit_pending_uav_dependency(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    hazards: &mut super::hazard::HazardTracker,
    force_legacy: bool,
) -> bool {
    let dependency = hazards.take_global_uav_dependency();
    let dependency = if force_legacy {
        Some((
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
        ))
    } else {
        dependency
    };
    let Some((src_stage, src_access)) = dependency else {
        return false;
    };
    let barriers = [vk::MemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    unsafe {
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barriers),
        );
    }
    true
}

fn dump_frame_graph_once(batches: &[Vec<VkCmd>], tex_map: &HashMap<usize, RegisteredTexture>) {
    if !frame_graph_enabled() {
        return;
    }
    let frame = crate::frame::current();
    let requested = std::env::var("VICTORY_FRAME_GRAPH_FRAME")
        .ok()
        .and_then(|v| v.parse::<u64>().ok());
    let draw_count = batches
        .iter()
        .flatten()
        .filter(|c| {
            matches!(
                c,
                VkCmd::Draw { .. }
                    | VkCmd::DrawIndexed { .. }
                    | VkCmd::ExecuteIndirect { .. }
                    | VkCmd::DispatchMesh { .. }
            )
        })
        .count();
    if requested.map_or(frame < 2000 || draw_count < 100, |n| frame != n) {
        return;
    }
    if FRAME_GRAPH_CAPTURED
        .compare_exchange(0, frame.max(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    tracing::info!(
        frame,
        draws = draw_count,
        "[B580-FRAME-GRAPH] begin (intermediate pixel probes unavailable in this recorder)"
    );
    let mut index = 0usize;
    let mut active_rts = Vec::new();
    let mut unique_targets = Vec::new();
    let mut pass_draws = 0u32;
    let mut pass_dispatches = 0u32;
    let mut active_pass_drew = false;
    for (list_index, list) in batches.iter().enumerate() {
        for cmd in list {
            if matches!(cmd, VkCmd::SetRenderTargets { .. }) && active_pass_drew {
                for &addr in &active_rts {
                    if addr != 0 && !unique_targets.contains(&addr) {
                        unique_targets.push(addr);
                    }
                }
                active_pass_drew = false;
            }
            let (kind, resource) = match cmd {
                VkCmd::SetRenderTargets { rtvs, .. } => {
                    active_rts.clone_from(rtvs);
                    ("BeginRendering", rtvs.first().copied().unwrap_or(0))
                }
                VkCmd::Dispatch { .. } => ("Dispatch", 0),
                VkCmd::DispatchMesh { .. } => ("DispatchMesh", 0),
                VkCmd::ExecuteIndirect { .. } => ("ExecuteIndirect", 0),
                VkCmd::CopyTextureToTexture { dst, .. } => {
                    ("ResolveSubresource/CopyTextureToTexture", *dst)
                }
                VkCmd::Draw { .. } | VkCmd::DrawIndexed { .. } => {
                    pass_draws += 1;
                    active_pass_drew = true;
                    continue;
                }
                _ => continue,
            };
            if matches!(cmd, VkCmd::Dispatch { .. } | VkCmd::DispatchMesh { .. }) {
                pass_dispatches += 1;
            }
            let meta = tex_map
                .get(&resource)
                .map(|t| (t.meta.width, t.meta.height, t.meta.dxgi_format));
            tracing::info!(index, list_index, kind, resource=format_args!("0x{resource:x}"), meta=?meta, active_rts=?active_rts.iter().map(|r| format!("0x{r:x}")).collect::<Vec<_>>(), pass_draws, pass_dispatches, drop_pso=super::host().map(|h| h.profile.drop_pso.load(Ordering::Relaxed)).unwrap_or(0), "[B580-FRAME-GRAPH]");
            index += 1;
            pass_draws = 0;
            pass_dispatches = 0;
        }
    }
    if active_pass_drew {
        for &addr in &active_rts {
            if addr != 0 && !unique_targets.contains(&addr) {
                unique_targets.push(addr);
            }
        }
    }
    let start = unique_targets.len().saturating_sub(6);
    *FRAME_GRAPH_RT_TARGETS
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = unique_targets[start..].to_vec();
}

fn frame_graph_probe_targets() -> Vec<usize> {
    FRAME_GRAPH_RT_TARGETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn frame_graph_probes_enabled(frame: u64) -> bool {
    std::env::var_os("VICTORY_FRAME_GRAPH_DUMP").is_some_and(|v| v == "1")
        && std::env::var_os("VICTORY_FRAME_GRAPH_PROBES").is_some_and(|v| v == "1")
        && frame != 0
        && FRAME_GRAPH_CAPTURED.load(Ordering::Acquire) == frame
}

struct RtReadback {
    address: usize,
    width: u32,
    height: u32,
    format: vk::Format,
    byte_len: usize,
    buffer: HostBuffer,
}

#[inline]
fn diag_frame_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_DIAG_FRAME").is_some_and(|v| v == "1")
            || std::env::var_os("VICTORY_VK_DEBUG").is_some_and(|v| v == "1")
    })
}

fn link_watched_pages(key: usize, first_page: usize, last_page: usize) {
    let mut map = PAGE_TO_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    for p in first_page..last_page {
        let list = map.entry(p).or_default();
        if !list.contains(&key) {
            list.push(key);
        }
    }
}

fn unlink_watched_pages(key: usize, range: Option<(usize, usize)>) {
    let Some((first_page, last_page)) = range else {
        return;
    };
    let mut map = PAGE_TO_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    for p in first_page..last_page {
        if let Some(list) = map.get_mut(&p) {
            list.retain(|&k| k != key);
            if list.is_empty() {
                map.remove(&p);
            }
        }
    }
}

fn retire_texture(tex: VulkanTexture) {
    let retire_val = LAST_SUBMIT_TIMELINE.load(Ordering::Acquire);
    RETIRED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((retire_val, tex));
}

fn drain_retired_textures(host: &VulkanHost, completed: u64) {
    let mut ready = Vec::new();
    {
        let mut q = RETIRED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < q.len() {
            if q[i].0 <= completed {
                ready.push(q.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
    }
    for tex in ready {
        tex.destroy(&host.vk_dev);
    }
}

pub fn register_texture(resource: This, meta: TextureMeta) {
    if resource.is_null() {
        return;
    }
    let key = resource as usize;
    if meta.cpu_ptr != 0 {
        CPU_PTR_TO_RESOURCE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(meta.cpu_ptr, key);
    }
    let old = VK_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            key,
            RegisteredTexture {
                meta,
                gpu: None,
                refused: false,
                uploaded: false,
                rendered_to: false,
                host_written: false,
                watch: None,
                watched_pages: None,
                last_fingerprint: 0,
                last_used_frame: 0,
            },
        );
    if let Some(prev) = old {
        unlink_watched_pages(key, prev.watched_pages);
        if let Some(tex) = prev.gpu {
            retire_texture(tex);
        }
    }
}

pub fn unregister_texture(resource: This) {
    if resource.is_null() {
        return;
    }
    let key = resource as usize;
    let removed = VK_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
    if let Some(entry) = removed {
        unlink_watched_pages(key, entry.watched_pages);
        if entry.meta.cpu_ptr != 0 {
            let mut by_ptr = CPU_PTR_TO_RESOURCE
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if by_ptr.get(&entry.meta.cpu_ptr) == Some(&key) {
                by_ptr.remove(&entry.meta.cpu_ptr);
            }
            let fmt_raw = dxgi_to_vk_format(entry.meta.dxgi_format).as_raw();
            let mut live_rt = LIVE_RT_BY_ADDR.lock().unwrap_or_else(|e| e.into_inner());
            let k4 = (
                entry.meta.cpu_ptr,
                entry.meta.width,
                entry.meta.height,
                fmt_raw,
            );
            if live_rt.get(&k4) == Some(&key) {
                live_rt.remove(&k4);
            }
        }
        if let Some(tex) = entry.gpu {
            retire_texture(tex);
        }
    }
}

const fn is_compressed_dxgi_format(dxgi: u32) -> bool {
    matches!(dxgi, 70..=84 | 94..=99)
}

/// Returns `(block_side_texels, bytes_per_block, is_compressed, is_integer)` for a `vk::Format`,
/// used to pick valid `vkCmdCopyImage` (including size-compatible uncompressed <-> BCn copies
/// like `R32G32B32A32_UINT -> BC3_SRGB_BLOCK`) vs `vkCmdBlitImage` without validation errors.
const fn vk_format_copy_info(fmt: vk::Format) -> (u32, u32, bool, bool) {
    match fmt {
        vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK => (4, 8, true, false),
        vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK => (4, 16, true, false),
        vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT => (1, 16, false, true),
        vk::Format::R32G32B32A32_SFLOAT => (1, 16, false, false),
        vk::Format::R32G32B32_UINT | vk::Format::R32G32B32_SINT => (1, 12, false, true),
        vk::Format::R32G32B32_SFLOAT => (1, 12, false, false),
        vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => (1, 8, false, true),
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R32G32_SFLOAT => (1, 8, false, false),
        vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SINT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::A2B10G10R10_UINT_PACK32 => (1, 4, false, true),
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SNORM
        | vk::Format::R32_SFLOAT
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32 => (1, 4, false, false),
        vk::Format::R8G8_UINT
        | vk::Format::R8G8_SINT
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT => (1, 2, false, true),
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_SNORM => (1, 2, false, false),
        vk::Format::R8_UINT | vk::Format::R8_SINT => (1, 1, false, true),
        vk::Format::R8_UNORM | vk::Format::R8_SNORM => (1, 1, false, false),
        _ => (1, 0, false, false),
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
        let compressed = is_compressed_dxgi_format(entry.meta.dxgi_format);
        let mut usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        if is_depth_format(fmt) {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if !compressed {
            // Request both COLOR_ATTACHMENT and STORAGE; `VulkanTexture::new_2d` filters
            // against Arc B580's `FormatFeatureFlags` so placed UAVs never drop writes.
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::STORAGE;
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

/// Fast sampled content fingerprint (start + middle + end 4 KiB windows, <= 12 KiB)
/// used on actively-bound textures to catch CPU writes through aliased `memfd` views
/// (e.g., Bink2 Y/Cb/Cr planes where `mprotect` on one virtual alias never faults).
fn fast_memory_fingerprint(cpu_ptr: usize, src_bytes: usize) -> u64 {
    if cpu_ptr == 0 || src_bytes == 0 {
        return 0;
    }
    const WIN: usize = 4096;
    let mut buf = [0u8; WIN];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (src_bytes as u64);
    let mix = |h: &mut u64, slice: &[u8]| {
        for chunk in slice.chunks_exact(8) {
            let v = u64::from_le_bytes(chunk.try_into().unwrap());
            *h = (*h ^ v).wrapping_mul(0x1000_0000_01b3);
        }
        for &b in slice.chunks_exact(8).remainder() {
            *h = (*h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
        }
    };
    let offsets = if src_bytes <= WIN {
        vec![(0usize, src_bytes)]
    } else if src_bytes <= WIN * 2 {
        vec![(0, WIN), (src_bytes - WIN, WIN)]
    } else {
        vec![
            (0, WIN),
            ((src_bytes / 2).saturating_sub(WIN / 2), WIN),
            (src_bytes - WIN, WIN),
        ]
    };
    let mut any_ok = false;
    for (off, len) in offsets {
        if crate::plaincopy::copy_mapped_fallback(
            buf.as_mut_ptr(),
            (cpu_ptr + off) as *const u8,
            len,
        ) {
            any_ok = true;
            mix(&mut h, &buf[..len]);
        }
    }
    if any_ok { h.max(1) } else { 0 }
}

/// Evicts cold CPU-backed textures from `DEVICE_LOCAL` VRAM when Arc B580 VRAM usage
/// crosses 78% of budget, preserving active/RT textures and keeping headroom for 3D scenes.
fn evict_cold_textures_if_needed(
    host: &VulkanHost,
    tex_map: &mut HashMap<usize, RegisteredTexture>,
) {
    static LAST_CHECK_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static LAST_CHECK_UPLOADS: AtomicU64 = AtomicU64::new(0);
    let cur_frame = crate::frame::current();
    let cur_uploads = host.profile.tex_uploads.load(Ordering::Relaxed);
    let prev_frame = LAST_CHECK_FRAME.load(Ordering::Relaxed);
    let prev_uploads = LAST_CHECK_UPLOADS.load(Ordering::Relaxed);
    // Check once per presented frame OR every 64 texture uploads within a heavy streaming burst
    // so `story000.rpf` never spikes VRAM into host-swap before `PresentX` ticks.
    if cur_frame == prev_frame && cur_uploads.saturating_sub(prev_uploads) < 64 {
        return;
    }
    LAST_CHECK_FRAME.store(cur_frame, Ordering::Relaxed);
    LAST_CHECK_UPLOADS.store(cur_uploads, Ordering::Relaxed);

    let Some([used_b, budget_b, _, _]) = host.vk_dev.video_memory() else {
        return;
    };
    let used_mb = used_b >> 20;
    let budget_mb = budget_b >> 20;
    let soft_limit_mb = (budget_mb.saturating_mul(78) / 100).max(4096);
    if budget_mb == 0 || used_mb < soft_limit_mb {
        return;
    }
    let target_reclaim_bytes = ((used_mb.saturating_sub(budget_mb * 68 / 100)).max(256)) << 20;
    let mut candidates: Vec<(u64, u64, usize)> = tex_map
        .iter()
        .filter_map(|(&k, e)| {
            let gpu = e.gpu.as_ref()?;
            if e.rendered_to || e.host_written || e.meta.cpu_ptr == 0 {
                return None;
            }
            if cur_frame.saturating_sub(e.last_used_frame) < 4 {
                return None;
            }
            Some((e.last_used_frame, gpu.alloc_size, k))
        })
        .collect();
    // Evict oldest-used first (and largest first among ties).
    candidates.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut reclaimed = 0u64;
    let mut count = 0usize;
    for (_, sz, key) in candidates {
        if reclaimed >= target_reclaim_bytes {
            break;
        }
        if let Some(e) = tex_map.get_mut(&key)
            && let Some(tex) = e.gpu.take()
        {
            unlink_watched_pages(key, e.watched_pages.take());
            e.watch = None;
            e.uploaded = false;
            e.last_fingerprint = 0;
            retire_texture(tex);
            reclaimed += sz;
            count += 1;
        }
    }
    if count > 0 {
        tracing::info!(
            used_mb,
            budget_mb,
            evicted = count,
            reclaimed_mb = reclaimed >> 20,
            "VRAM budget guard evicted cold CPU-backed textures"
        );
    }
}

/// Ensures a texture exists in `DEVICE_LOCAL` VRAM and, if backed by unified guest
/// memory (`cpu_ptr != 0`) and either not yet uploaded, dirtied by `watch_linux.rs`,
/// or changed via an aliased `memfd` mapping (`check_content_hash`), detiles it via
/// `victory-formats` and uploads all mips via `StagingRing` -> `vkCmdCopyBufferToImage`.
///
/// MUST be called outside `vkCmdBeginRendering`!
fn sync_texture_from_cpu_ptr(
    host: &VulkanHost,
    cmd: vk::CommandBuffer,
    staging: &mut StagingRing,
    tex_map: &mut HashMap<usize, RegisteredTexture>,
    key: usize,
    target_layout: vk::ImageLayout,
    check_content_hash: bool,
) -> Option<vk::ImageView> {
    let _ = ensure_texture(host, tex_map, key)?;
    let entry = tex_map.get_mut(&key)?;
    entry.last_used_frame = crate::frame::current();
    let (_, mip0_bytes_pre) = super::texture::mip_linear_bytes(
        entry.meta.dxgi_format,
        entry.meta.width.max(1),
        entry.meta.height.max(1),
    );
    let src_bytes_pre = if entry.meta.tiled_bytes > 0 {
        entry.meta.tiled_bytes
    } else {
        mip0_bytes_pre.saturating_mul(entry.meta.array_layers.max(1) as usize)
    };
    let mut probed_fp: u64 = 0;
    let needs_upload = if entry.meta.cpu_ptr == 0 || entry.rendered_to || entry.host_written {
        false
    } else if !entry.uploaded {
        true
    } else if entry
        .watch
        .as_ref()
        .is_some_and(|w| !w.changed().is_empty())
    {
        true
    } else if check_content_hash && src_bytes_pre > 0 && src_bytes_pre <= (32 << 20) {
        probed_fp = fast_memory_fingerprint(entry.meta.cpu_ptr, src_bytes_pre);
        probed_fp != 0 && probed_fp != entry.last_fingerprint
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
        let src_bytes = src_bytes_pre;

        // XOR swizzle modes (SW_64KB_Z_X / SW_64KB_R_X, `!addressable()`) are GPU-rendered
        // targets/depth surfaces, never CPU-tiled uploads — skip detiling silently.
        if entry
            .meta
            .tile_layout
            .as_ref()
            .is_some_and(|l| !l.addressable())
        {
            entry.uploaded = true;
        } else if src_bytes > 0 && src_bytes <= (32 << 20) {
            let mut tiled = vec![0u8; src_bytes];
            if crate::plaincopy::copy_mapped_fallback(
                tiled.as_mut_ptr(),
                cpu_ptr as *const u8,
                src_bytes,
            ) {
                let mut uploaded_any = false;
                if let Some(ref layout) = entry.meta.tile_layout {
                    let mip_count = mips.min(layout.mips.len() as u32).max(1);
                    let is_3d = layout.desc.dimension == victory_formats::texture::Dimension::Tex3d;
                    let mut linear = Vec::new();
                    let mut detile_err: Option<victory_formats::texture::Error> = None;
                    if is_3d {
                        for mip in 0..mip_count {
                            let mw = (width >> mip).max(1);
                            let mh = (height >> mip).max(1);
                            let depth = layout.subresource_depth(mip).max(1);
                            let (row_pitch, slice_bytes) =
                                super::texture::mip_linear_bytes(dxgi, mw, mh);
                            let total_3d = slice_bytes.saturating_mul(depth as usize);
                            if total_3d == 0 {
                                continue;
                            }
                            linear.resize(total_3d, 0);
                            match layout.detile(&tiled, mip, 0, &mut linear, row_pitch, slice_bytes)
                            {
                                Ok(()) => {
                                    if let Some(tex) = entry.gpu.as_mut() {
                                        let upload_slices = depth.min(tex.array_layers.max(1));
                                        for z in 0..upload_slices {
                                            let z_off = (z as usize) * slice_bytes;
                                            let is_last =
                                                z + 1 == upload_slices && mip + 1 == mip_count;
                                            if tex
                                                .upload_mip_ex(
                                                    &host.vk_dev,
                                                    cmd,
                                                    staging,
                                                    mip,
                                                    z,
                                                    dxgi,
                                                    &linear[z_off..z_off + slice_bytes],
                                                    is_last.then_some(target_layout),
                                                )
                                                .is_ok()
                                            {
                                                uploaded_any = true;
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    detile_err = Some(e);
                                }
                            }
                        }
                    } else {
                        let slice_count = layers.min(layout.slices.max(1)).max(1);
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
                                match layout.detile(
                                    &tiled,
                                    mip,
                                    slice,
                                    &mut linear,
                                    row_pitch,
                                    slice_bytes,
                                ) {
                                    Ok(()) => {
                                        if let Some(tex) = entry.gpu.as_mut() {
                                            let is_last =
                                                slice + 1 == slice_count && mip + 1 == mip_count;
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
                                    Err(e) => {
                                        detile_err = Some(e);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(e) = detile_err {
                        static DETILE_WARN: AtomicU64 = AtomicU64::new(0);
                        if DETILE_WARN.fetch_add(1, Ordering::Relaxed) < 20 {
                            tracing::warn!(
                                ?e,
                                key = format_args!("{key:#x}"),
                                width,
                                height,
                                dxgi,
                                swizzle = ?layout.desc.swizzle,
                                addressable = layout.addressable(),
                                src_bytes,
                                "texture detile failed during sync_texture_from_cpu_ptr"
                            );
                        }
                        // If non-addressable or fallback needed and mip0 fits linearly, still upload mip0.
                        if !uploaded_any
                            && mip0_bytes > 0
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
                    entry.last_fingerprint = if probed_fp != 0 {
                        probed_fp
                    } else {
                        fast_memory_fingerprint(cpu_ptr, src_bytes)
                    };
                }
                if entry.watch.is_none() {
                    entry.watch = crate::watch::track(cpu_ptr, src_bytes, true);
                    if entry.watch.is_some() {
                        let first_p = cpu_ptr / crate::watch::PAGE;
                        let last_p = cpu_ptr
                            .saturating_add(src_bytes)
                            .div_ceil(crate::watch::PAGE);
                        entry.watched_pages = Some((first_p, last_p));
                        link_watched_pages(key, first_p, last_p);
                    }
                }
                entry.uploaded = uploaded_any;
            }
        } else {
            entry.uploaded = true;
        }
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

/// Polls `watch_linux` in O(1) for any guest CPU writes to already-uploaded bindless
/// textures (e.g., Bink2 Y/Cb/Cr movie planes or dynamic UI glyph atlases written directly
/// to unified console memory without rewriting their descriptors) and re-uploads them.
fn refresh_dirty_watched_textures(
    host: &VulkanHost,
    cmd: vk::CommandBuffer,
    staging: &mut StagingRing,
    tex_map: &mut HashMap<usize, RegisteredTexture>,
) {
    let epoch = crate::watch::dirty_epoch();
    if epoch == LAST_WATCH_EPOCH.load(Ordering::Acquire) {
        return;
    }
    LAST_WATCH_EPOCH.store(epoch, Ordering::Release);
    let since = LAST_WATCH_STAMP.load(Ordering::Acquire);
    let (new_stamp, dirty_pages) = crate::watch::global_dirty_console_pages(since);
    LAST_WATCH_STAMP.store(new_stamp, Ordering::Release);
    if dirty_pages.is_empty() {
        return;
    }

    let mut affected: Vec<usize> = Vec::new();
    {
        let page_map = PAGE_TO_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        for p in dirty_pages {
            if let Some(keys) = page_map.get(&p) {
                for &k in keys {
                    if !affected.contains(&k) {
                        affected.push(k);
                    }
                }
            }
        }
    }
    if affected.is_empty() {
        return;
    }

    static LOG_COUNT: AtomicU64 = AtomicU64::new(0);
    for key in affected {
        let should = tex_map
            .get(&key)
            .is_some_and(|e| e.uploaded && !e.rendered_to && !e.host_written && e.watch.is_some());
        if !should {
            continue;
        }
        let prev_up = host.profile.tex_uploads.load(Ordering::Relaxed);
        let target_layout = tex_map
            .get(&key)
            .and_then(|e| e.gpu.as_ref())
            .map(|t| {
                if t.layout == vk::ImageLayout::GENERAL {
                    vk::ImageLayout::GENERAL
                } else {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                }
            })
            .unwrap_or(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let _ = sync_texture_from_cpu_ptr(host, cmd, staging, tex_map, key, target_layout, false);
        if diag_frame_enabled()
            && host.profile.tex_uploads.load(Ordering::Relaxed) > prev_up
            && LOG_COUNT.fetch_add(1, Ordering::Relaxed) < 60
            && let Some(e) = tex_map.get(&key)
        {
            tracing::info!(
                frame = crate::frame::current(),
                key = format_args!("{key:#x}"),
                w = e.meta.width,
                h = e.meta.height,
                dxgi = e.meta.dxgi_format,
                cpu_ptr = format_args!("{:#x}", e.meta.cpu_ptr),
                "[DIAG-WATCH-REUPLOAD] dirty watched texture re-uploaded"
            );
        }
    }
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

    // If a live Resource or aliased RT already owns this exact address and was GPU-rendered,
    // UAV-written, or CopyTextureRegion-populated with matching dimensions, alias its VkImage!
    let fmt_raw = dxgi_to_vk_format(dxgi_format).as_raw();
    if let Some(&live_key) = LIVE_RT_BY_ADDR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(address as usize, width, height, fmt_raw))
        && tex_map
            .get(&live_key)
            .is_some_and(|e| e.gpu.is_some() && (e.rendered_to || e.host_written))
    {
        return Some(live_key);
    }
    if let Some(&res_key) = CPU_PTR_TO_RESOURCE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(address as usize))
        && let Some(existing) = tex_map.get(&res_key)
        && (existing.rendered_to || existing.host_written)
        && existing.meta.width == width
        && existing.meta.height == height
    {
        return Some(res_key);
    }

    let key = PLACED_TEX_TAG | ((address as usize) & !PLACED_TEX_TAG);
    if let Some(existing) = tex_map.get(&key)
        && existing.meta.width == width
        && existing.meta.height == height
        && existing.meta.array_layers == array_layers
        && existing.meta.mip_levels == mip_levels
        && existing.meta.dxgi_format == dxgi_format
    {
        return Some(key);
    }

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
    let (tile_layout, tiled_bytes) =
        match victory_formats::texture::Texture::new(&victory_formats::texture::TextureDesc {
            dimension: dim,
            width,
            height,
            depth_or_array: array_layers,
            mips: mip_levels,
            format: raw_fmt,
            samples,
            swizzle,
        }) {
            Ok(t) => {
                let plane = t.planes.into_iter().next().map(|p| p.layout);
                (plane, t.size as usize)
            }
            Err(_) => (None, 0),
        };

    if let Some(old) = tex_map.insert(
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
            host_written: false,
            watch: None,
            watched_pages: None,
            last_fingerprint: 0,
            last_used_frame: 0,
        },
    ) {
        unlink_watched_pages(key, old.watched_pages);
        if let Some(tex) = old.gpu {
            retire_texture(tex);
        }
    }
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
    let mut q = DIRTY_DESCRIPTORS.lock().unwrap_or_else(|e| e.into_inner());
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

fn get_or_create_static_sampler_set(host: &VulkanHost, stages: &[StageMeta]) -> vk::DescriptorSet {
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
static TRANSIENT_SET0_FLIGHT_POOLS: LazyLock<Mutex<HashMap<usize, vk::DescriptorPool>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn create_transient_pool(host: &VulkanHost) -> Option<vk::DescriptorPool> {
    const MAX_SETS: u32 = 16384;
    let sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: MAX_SETS * 16,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: MAX_SETS * 32,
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
    Some(p)
}

fn reset_and_get_transient_pool(
    host: &VulkanHost,
    slot: Option<usize>,
) -> Option<vk::DescriptorPool> {
    let pool = if let Some(slot) = slot {
        let mut pools = TRANSIENT_SET0_FLIGHT_POOLS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *pools
            .entry(slot)
            .or_insert_with(|| create_transient_pool(host).unwrap_or(vk::DescriptorPool::null()))
    } else {
        let mut guard = TRANSIENT_SET0_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard.get_or_insert_with(|| {
            create_transient_pool(host).unwrap_or(vk::DescriptorPool::null())
        })
    };
    if pool == vk::DescriptorPool::null() {
        return None;
    }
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
    shader_hash: u64,
    is_compute: bool,
    is_mesh: bool,
    has_dynamic_topology: bool,
    topology_class: u32,
    stages: Vec<StageMeta>,
    sampler_set: vk::DescriptorSet,
    vb_slots: Vec<(u32, u32)>, // (binding_slot, default_stride)
}

fn hash_pipeline_shaders(desc: &PipelineDescLinux) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (name, bytes) in &desc.shaders {
        for &b in name.as_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
        }
        h = (h ^ (bytes.len() as u64)).wrapping_mul(0x1000_0000_01b3);
        for chunk in bytes.chunks_exact(8).step_by(8) {
            let v = u64::from_le_bytes(chunk.try_into().unwrap());
            h = (h ^ v).wrapping_mul(0x1000_0000_01b3);
        }
    }
    h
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
    VK_PIPELINES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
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
    static DROP_NOT_FOUND: AtomicU64 = AtomicU64::new(0);
    static DROP_COMPILING: AtomicU64 = AtomicU64::new(0);
    static DROP_FAILED: AtomicU64 = AtomicU64::new(0);
    static DROP_PENDING: AtomicU64 = AtomicU64::new(0);
    static LAST_DROP_DIAG: LazyLock<Mutex<std::time::Instant>> =
        LazyLock::new(|| Mutex::new(std::time::Instant::now()));
    static DROP_DIAG_SEEN: LazyLock<Mutex<std::collections::HashSet<(usize, &'static str)>>> =
        LazyLock::new(|| Mutex::new(std::collections::HashSet::new()));
    let maybe_log_drop_diag = || {
        if diag_frame_enabled() {
            let f = crate::frame::current();
            let mut last = LAST_DROP_DIAG.lock().unwrap_or_else(|e| e.into_inner());
            if f >= 2500 && last.elapsed() >= std::time::Duration::from_secs(5) {
                *last = std::time::Instant::now();
                tracing::info!(
                    frame = f,
                    not_found = DROP_NOT_FOUND.load(Ordering::Relaxed),
                    pending = DROP_PENDING.load(Ordering::Relaxed),
                    compiling = DROP_COMPILING.load(Ordering::Relaxed),
                    failed = DROP_FAILED.load(Ordering::Relaxed),
                    "[DIAG-DROP-PSO]"
                );
            }
        }
    };
    let log_drop_reason = |reason: &'static str, hash: u64, stages: &[&str]| {
        let first = DROP_DIAG_SEEN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((pipe_key, reason));
        if diag_frame_enabled() && first {
            tracing::info!(frame=crate::frame::current(), pipe_key=format_args!("0x{pipe_key:x}"), shader_hash=format_args!("{hash:016x}"), reason, stages=?stages, color_fmts=?active_color_fmts, depth_fmt=?active_depth_fmt, "[DIAG-DROP-PSO]");
        }
    };
    let Some(reg) = VK_PIPELINES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pipe_key)
        .cloned()
    else {
        DROP_NOT_FOUND.fetch_add(1, Ordering::Relaxed);
        log_drop_reason("not_found", pipe_key as u64, &[]);
        maybe_log_drop_diag();
        return None;
    };

    let is_compute_desc = reg.desc.shaders.iter().any(|(s, _)| *s == "compute");
    let variant_key = if is_compute_desc {
        (Vec::new(), None)
    } else {
        // Always match the active Vulkan 1.3 dynamic rendering pass attachments 1:1
        // (including 0 color attachments for depth-only or attachmentless UAV-only passes).
        (active_color_fmts.to_vec(), active_depth_fmt)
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
        CompileState::Compiling => {
            DROP_COMPILING.fetch_add(1, Ordering::Relaxed);
            let stages: Vec<_> = reg.desc.shaders.iter().map(|(s, _)| *s).collect();
            log_drop_reason("compiling", hash_pipeline_shaders(&reg.desc), &stages);
            maybe_log_drop_diag();
            return None;
        }
        CompileState::Failed => {
            DROP_FAILED.fetch_add(1, Ordering::Relaxed);
            let stages: Vec<_> = reg.desc.shaders.iter().map(|(s, _)| *s).collect();
            log_drop_reason("failed", hash_pipeline_shaders(&reg.desc), &stages);
            maybe_log_drop_diag();
            return None;
        }
        CompileState::Pending => {
            *st = CompileState::Compiling;
            DROP_PENDING.fetch_add(1, Ordering::Relaxed);
            let stages: Vec<_> = reg.desc.shaders.iter().map(|(s, _)| *s).collect();
            log_drop_reason("pending", hash_pipeline_shaders(&reg.desc), &stages);
            maybe_log_drop_diag();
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

type TranslatedStageEntry = Arc<(victory_shader::spirv::SpirvModule, StageMeta, Vec<u8>)>;

const STAGE_CACHE_MAGIC: &[u8; 8] = b"VSPVC001";
const STAGE_CACHE_VERSION: u32 = 1;
static STAGE_CACHE_DISK: LazyLock<Mutex<HashMap<u64, Vec<u8>>>> =
    LazyLock::new(|| Mutex::new(load_stage_cache()));
static STAGE_CACHE_DIRTY: AtomicU64 = AtomicU64::new(0);

fn stage_cache_path() -> std::path::PathBuf {
    super::pipeline::default_cache_path().with_file_name("translated_stage.cache")
}

fn load_stage_cache() -> HashMap<u64, Vec<u8>> {
    let path = stage_cache_path();
    let Ok(data) = std::fs::read(&path) else {
        tracing::info!(path=%path.display(),spirv_stages=0,"[B580-CACHE]");
        return HashMap::new();
    };
    let loaded = decode_stage_cache(&data).unwrap_or_else(|reason| {
        tracing::warn!(%reason, "ignoring invalid translated SPIR-V cache");
        HashMap::new()
    });
    tracing::info!(path=%path.display(),spirv_stages=loaded.len(),"[B580-CACHE]");
    loaded
}

fn save_stage_cache() {
    let entries = STAGE_CACHE_DISK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let bytes = encode_stage_cache(&entries);
    let path = stage_cache_path();
    let Some(parent) = path.parent() else { return };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let tmp = path.with_extension(format!("cache.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(tmp);
    }
}

pub(super) fn flush_translated_stage_cache() {
    if STAGE_CACHE_DIRTY.load(Ordering::Relaxed) != 0 {
        save_stage_cache();
    }
}

fn encode_stage_cache(entries: &HashMap<u64, Vec<u8>>) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    let mut sorted: Vec<_> = entries.iter().collect();
    sorted.sort_unstable_by_key(|(key, _)| *key);
    for (key, value) in sorted {
        body.extend_from_slice(&key.to_le_bytes());
        body.extend_from_slice(&(value.len() as u32).to_le_bytes());
        body.extend_from_slice(value);
    }
    let checksum = blake3::hash(&body);
    let mut out = Vec::with_capacity(8 + 4 + 32 + body.len());
    out.extend_from_slice(STAGE_CACHE_MAGIC);
    out.extend_from_slice(&STAGE_CACHE_VERSION.to_le_bytes());
    out.extend_from_slice(checksum.as_bytes());
    out.extend_from_slice(&body);
    out
}

fn decode_stage_cache(data: &[u8]) -> Result<HashMap<u64, Vec<u8>>, &'static str> {
    if data.len() < 44 || &data[..8] != STAGE_CACHE_MAGIC {
        return Err("bad magic or truncated header");
    }
    if u32::from_le_bytes(data[8..12].try_into().map_err(|_| "bad version")?) != STAGE_CACHE_VERSION
    {
        return Err("unsupported version");
    }
    if blake3::hash(&data[44..]).as_bytes() != &data[12..44] {
        return Err("checksum mismatch");
    }
    let body = &data[44..];
    let mut at = 0usize;
    let take = |at: &mut usize, n: usize| -> Result<&[u8], &'static str> {
        let end = at.checked_add(n).ok_or("length overflow")?;
        let v = body.get(*at..end).ok_or("truncated entries")?;
        *at = end;
        Ok(v)
    };
    let count = u32::from_le_bytes(take(&mut at, 4)?.try_into().map_err(|_| "bad count")?) as usize;
    if count > 4096 {
        return Err("entry count exceeds limit");
    }
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let key = u64::from_le_bytes(take(&mut at, 8)?.try_into().map_err(|_| "bad key")?);
        let len =
            u32::from_le_bytes(take(&mut at, 4)?.try_into().map_err(|_| "bad length")?) as usize;
        if len > 64 * 1024 * 1024 {
            return Err("entry exceeds size limit");
        }
        if map.insert(key, take(&mut at, len)?.to_vec()).is_some() {
            return Err("duplicate key");
        }
    }
    if at != body.len() {
        return Err("trailing data");
    }
    Ok(map)
}

fn encode_spirv_module(module: &victory_shader::spirv::SpirvModule) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(32 + module.words.len() * 4);
    bytes.extend_from_slice(&module.wave_size.unwrap_or(0).to_le_bytes());
    bytes.push(u8::from(module.uses_subgroup_size));
    bytes.extend_from_slice(&[0; 3]);
    for value in module.workgroup_size {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(&module.push_offset_words.to_le_bytes());
    bytes.extend_from_slice(&(module.words.len() as u32).to_le_bytes());
    for word in &module.words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn decode_spirv_module(bytes: &[u8], stage: HwStage) -> Option<victory_shader::spirv::SpirvModule> {
    if bytes.len() < 32 {
        return None;
    }
    let u32_at = |i: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(i..i + 4)?.try_into().ok()?))
    };
    let wave = u32_at(0)?;
    let count = u32_at(24)? as usize;
    if count < 5 || count > 16 * 1024 * 1024 || bytes.len() != 28 + count * 4 {
        return None;
    }
    let words: Vec<u32> = bytes[28..]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if words.first() != Some(&0x0723_0203) {
        return None;
    }
    Some(victory_shader::spirv::SpirvModule {
        words,
        stage,
        wave_size: (wave != 0).then_some(wave),
        uses_subgroup_size: bytes[4] == 1,
        workgroup_size: [u32_at(8)?, u32_at(12)?, u32_at(16)?],
        push_offset_words: u32_at(20)?,
        entry_point: "main",
    })
}

#[cfg(test)]
mod translated_cache_tests {
    use super::{
        VkCmd, batch_needs_shader_descriptors, decode_spirv_module, decode_stage_cache,
        encode_spirv_module, encode_stage_cache, is_redundant_adjacent_uav_barrier,
    };
    use std::collections::HashMap;

    #[test]
    fn translated_spirv_disk_cache_round_trips_and_rejects_damage_or_versions() {
        let module = victory_shader::spirv::SpirvModule {
            words: vec![0x0723_0203, 0x0001_0600, 0, 1, 0],
            stage: victory_shader::HwStage::Cs,
            wave_size: Some(32),
            uses_subgroup_size: true,
            workgroup_size: [8, 4, 1],
            push_offset_words: 0,
            entry_point: "main",
        };
        let expected = HashMap::from([(7u64, encode_spirv_module(&module)), (99, vec![1, 2])]);
        let encoded = encode_stage_cache(&expected);
        assert_eq!(decode_stage_cache(&encoded).unwrap(), expected);
        let decoded = decode_spirv_module(&expected[&7], victory_shader::HwStage::Cs).unwrap();
        assert_eq!(decoded.words, module.words);
        assert_eq!(decoded.wave_size, Some(32));
        assert_eq!(decoded.workgroup_size, [8, 4, 1]);
        assert!(decoded.uses_subgroup_size);

        let mut corrupt = encoded.clone();
        *corrupt.last_mut().unwrap() ^= 0x80;
        assert_eq!(decode_stage_cache(&corrupt), Err("checksum mismatch"));

        let mut incompatible = encoded;
        incompatible[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode_stage_cache(&incompatible),
            Err("unsupported version")
        );
    }

    #[test]
    fn only_elides_consecutive_uav_barriers_without_intervening_commands() {
        assert!(is_redundant_adjacent_uav_barrier(true, &VkCmd::BarrierUav));
        assert!(!is_redundant_adjacent_uav_barrier(
            false,
            &VkCmd::BarrierUav
        ));
        assert!(!is_redundant_adjacent_uav_barrier(
            true,
            &VkCmd::Dispatch { x: 1, y: 1, z: 1 }
        ));
    }

    #[test]
    fn copies_and_clears_skip_descriptor_heap_sync() {
        assert!(!batch_needs_shader_descriptors(&[vec![VkCmd::BarrierUav]]));
        assert!(batch_needs_shader_descriptors(&[vec![VkCmd::Dispatch {
            x: 1,
            y: 1,
            z: 1
        }]]));
        assert!(batch_needs_shader_descriptors(&[vec![VkCmd::Draw {
            vertices: 3,
            instances: 1,
            first: 0,
            first_instance: 0
        }]]));
    }
}

/// Deduplicates `victory_shader::emit::translate` + `dxil_to_spirv` across material PSOs
/// that share identical shader bytecode + vertex-input bindings (huge 3D compile speedup!).
static TRANSLATED_STAGE_CACHE: LazyLock<Mutex<HashMap<u64, TranslatedStageEntry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn hash_stage_key(container: &[u8], vertex_inputs: &[(&str, u32, u32)]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (container.len() as u64);
    for chunk in container.chunks_exact(8) {
        let v = u64::from_le_bytes(chunk.try_into().unwrap());
        h = (h ^ v).wrapping_mul(0x1000_0000_01b3);
    }
    for &b in container.chunks_exact(8).remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
    }
    for &(sem, sem_idx, loc) in vertex_inputs {
        for &b in sem.as_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
        }
        h = (h ^ u64::from(sem_idx) ^ (u64::from(loc) << 32)).wrapping_mul(0x1000_0000_01b3);
    }
    h
}

fn translate_stage_full(
    container: &[u8],
    vertex_inputs: &[(&str, u32, u32)],
) -> Result<TranslatedStageEntry> {
    let key = hash_stage_key(container, vertex_inputs);
    if let Some(hit) = TRANSLATED_STAGE_CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned()
    {
        return Ok(hit);
    }
    let translated = victory_shader::emit::translate(container)
        .map_err(|e| anyhow::anyhow!("victory-shader translate: {e}"))?;
    if let Some(spv) = STAGE_CACHE_DISK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .and_then(|v| decode_spirv_module(v, translated.stage))
    {
        let meta = StageMeta {
            stage: translated.stage,
            user_data: translated.user_data,
            push_offset_words: spv.push_offset_words,
            root_cbvs: translated.root_cbvs,
            root_srvs: translated.root_srvs,
            root_uavs: translated.root_uavs,
            static_samplers: translated.static_samplers,
        };
        let entry = Arc::new((spv, meta, translated.dxil));
        TRANSLATED_STAGE_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, entry.clone());
        return Ok(entry);
    }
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
    let entry = Arc::new((spv, meta, translated.dxil));
    let mut cache = TRANSLATED_STAGE_CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if cache.len() < 4096 {
        cache.insert(key, entry.clone());
    }
    drop(cache);
    let mut disk = STAGE_CACHE_DISK.lock().unwrap_or_else(|e| e.into_inner());
    if !disk.contains_key(&key) {
        disk.insert(key, encode_spirv_module(&entry.0));
        if STAGE_CACHE_DIRTY.fetch_add(1, Ordering::Relaxed) % 100 == 99 {
            drop(disk);
            save_stage_cache();
        }
    }
    Ok(entry)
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
    let shader_hash = hash_pipeline_shaders(desc);
    // 1. Compute pipeline
    if let Some((_, cs_bytes)) = desc.shaders.iter().find(|(s, _)| *s == "compute") {
        let cs_entry = translate_stage_full(cs_bytes, &[])?;
        let (spv, meta, _) = &*cs_entry;
        let pipe = host.pipelines.create_compute_pipeline_ex(
            &host.vk_dev,
            host.bindless.pipeline_layout,
            &spv.words,
            spv.entry_point,
            spv.wave_size,
            spv.uses_subgroup_size,
            spv.workgroup_size,
        )?;
        let stages = vec![meta.clone()];
        let sampler_set = get_or_create_static_sampler_set(host, &stages);
        return Ok(CompiledPipeline {
            pipeline: pipe,
            shader_hash,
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
        let ms_entry = translate_stage_full(ms_bytes, &[])?;
        let (ms_spv, ms_meta, _) = &*ms_entry;
        let fs_entry = match desc.shaders.iter().find(|(s, _)| *s == "pixel") {
            Some((_, ps_bytes)) => Some(translate_stage_full(ps_bytes, &[])?),
            None => None,
        };
        let opts = desc.gfx.to_vk_options(color_fmts.len());
        let pipe = host.pipelines.create_mesh_pipeline(
            &host.vk_dev,
            host.bindless.pipeline_layout,
            &ms_spv.words,
            fs_entry.as_ref().map(|e| e.0.words.as_slice()),
            ms_spv.uses_subgroup_size,
            fs_entry.as_ref().is_some_and(|e| e.0.uses_subgroup_size),
            color_fmts,
            depth_fmt,
            &opts,
        )?;
        let mut stages = vec![ms_meta.clone()];
        if let Some(ref e) = fs_entry {
            stages.push(e.1.clone());
        }
        let sampler_set = get_or_create_static_sampler_set(host, &stages);
        return Ok(CompiledPipeline {
            pipeline: pipe,
            shader_hash,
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
    let vs_entry = translate_stage_full(vs_bytes, &vin_map)?;
    let (vs_spv, vs_meta, vs_dxil) = &*vs_entry;
    let fs_entry = match desc.shaders.iter().find(|(s, _)| *s == "pixel") {
        Some((_, ps_bytes)) => Some(translate_stage_full(ps_bytes, &[])?),
        None => None,
    };
    let gs_words = if desc.gfx.topology_type == 19 {
        rect_gs_spirv(vs_dxil, fs_entry.as_ref().map(|e| e.2.as_slice())).ok()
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
        fs_entry.as_ref().map(|e| e.0.words.as_slice()),
        vs_spv.uses_subgroup_size,
        fs_entry.as_ref().is_some_and(|e| e.0.uses_subgroup_size),
        color_fmts,
        depth_fmt,
        topo,
        &opts,
    )?;
    let mut stages = vec![vs_meta.clone()];
    if let Some(ref e) = fs_entry {
        stages.push(e.1.clone());
    }
    let sampler_set = get_or_create_static_sampler_set(host, &stages);
    Ok(CompiledPipeline {
        pipeline: pipe,
        shader_hash,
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
        opts.vertex_bindings
            .push(vk::VertexInputBindingDescription {
                binding: 0,
                stride: 16,
                input_rate: vk::VertexInputRate::VERTEX,
            });
    }
    for loc in missing_locs {
        opts.vertex_attributes
            .push(vk::VertexInputAttributeDescription {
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

    fn pack_push_constants(
        &self,
        compiled: &CompiledPipeline,
        compute: bool,
    ) -> [u32; PUSH_CONSTANT_WORDS as usize] {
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
        View::Constant(addr, size) => {
            (*addr != 0 && *size > 0).then(|| (*addr, (*size as usize).clamp(16, 65536), 16))
        }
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
    last_frame: u64,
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
    recent_cbv_slots: std::collections::BTreeMap<u64, std::collections::HashSet<(u32, u32)>>,
    /// Tracks GPU-written UAV buffer ranges (`guest_start -> (slab_idx, slab_off, byte_len)`)
    /// so subsequent SRVs, root SRVs/UAVs, and `ExecuteIndirect` read live GPU compute output
    /// instead of stale zeros from guest CPU RAM!
    gpu_uav_ranges: std::collections::BTreeMap<u64, (usize, u64, usize)>,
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
            recent_cbv_slots: std::collections::BTreeMap::new(),
            gpu_uav_ranges: std::collections::BTreeMap::new(),
        }
    }

    fn lookup_gpu_uav(
        &self,
        addr: u64,
        need: usize,
        align: usize,
    ) -> Option<(vk::Buffer, u64, u64, *const u8)> {
        let (&start, &(slab_idx, slab_off, len)) =
            self.gpu_uav_ranges.range(..=addr).next_back()?;
        let rel = (addr - start) as usize;
        if rel >= len {
            return None;
        }
        let avail = len - rel;
        let off = slab_off + rel as u64;
        if align > 1 && !(off as usize).is_multiple_of(align) {
            return None;
        }
        let slab = self.slabs.get(slab_idx)?;
        let ptr = unsafe { slab.mapped.as_ptr().add(off as usize) };
        Some((slab.buffer, off, avail.min(need.max(16)) as u64, ptr))
    }

    fn lookup_gpu_uav_bytes(&self, addr: u64, dst: *mut u8, len: usize) -> bool {
        let Some((&start, &(slab_idx, slab_off, rlen))) =
            self.gpu_uav_ranges.range(..=addr).next_back()
        else {
            return false;
        };
        let rel = (addr - start) as usize;
        if rel + len > rlen {
            return false;
        }
        let Some(slab) = self.slabs.get(slab_idx) else {
            return false;
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                slab.mapped.as_ptr().add((slab_off as usize) + rel),
                dst,
                len,
            );
        }
        true
    }

    fn mirror_cpu_write(&self, dst_addr: u64, src_ptr: *const u8, len: usize) {
        if let Some((&start, &(slab_idx, slab_off, rlen))) =
            self.gpu_uav_ranges.range(..=dst_addr).next_back()
        {
            let rel = (dst_addr - start) as usize;
            if rel < rlen
                && let Some(slab) = self.slabs.get(slab_idx)
            {
                let copy_len = len.min(rlen - rel);
                let dst = unsafe { slab.mapped.as_ptr().add((slab_off as usize) + rel) };
                let _ = crate::plaincopy::copy_mapped_fallback(dst, src_ptr, copy_len);
            }
        }
    }

    fn ensure_gpu_uav_range(
        &mut self,
        host: &VulkanHost,
        guest_addr: u64,
        len: usize,
        align: usize,
    ) -> Option<(vk::Buffer, u64, u64)> {
        if guest_addr == 0 || len == 0 {
            return None;
        }
        let clamped = len.clamp(16, 4 << 20);
        let eff_align = align.max(64);
        if let Some((buf, off, avail, _)) = self.lookup_gpu_uav(guest_addr, clamped, eff_align)
            && avail >= clamped as u64
        {
            return Some((buf, off, clamped as u64));
        }
        let need_new_slab = match self.slabs.last() {
            Some(slab) => {
                let aligned = (self.cursor + eff_align - 1) & !(eff_align - 1);
                aligned
                    .checked_add(clamped)
                    .is_none_or(|end| end as u64 > slab.size)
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
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER,
                false,
            )
            .ok()?;
            self.total_bytes += slab.size as usize;
            self.slabs.push(slab);
            self.cursor = 0;
        }
        let slab_idx = self.slabs.len() - 1;
        let aligned = (self.cursor + eff_align - 1) & !(eff_align - 1);
        let slab = &self.slabs[slab_idx];
        let dst = unsafe { slab.mapped.as_ptr().add(aligned) };
        if !crate::plaincopy::copy_mapped_fallback(dst, guest_addr as *const u8, clamped) {
            return None;
        }
        self.cursor = aligned + clamped;
        host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
        let buffer = slab.buffer;
        let offset = aligned as u64;
        self.gpu_uav_ranges
            .insert(guest_addr, (slab_idx, offset, clamped));
        Some((buffer, offset, clamped as u64))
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
        let eff_align = align.max(64);
        // Preserve GPU-to-GPU coherency: UAV buffers live in `gpu_uav_ranges` so
        // subsequent SRV/UAV/ExecuteIndirect reads see live GPU compute writes!
        if key.0 == BINDLESS_UAV_BUFFERS {
            let (buf, off, range) =
                self.ensure_gpu_uav_range(host, guest_addr, clamped, eff_align)?;
            return Some((buf, off, range, true));
        }
        if key.0 == BINDLESS_SRV_BUFFERS
            && let Some((buf, off, avail, _)) = self.lookup_gpu_uav(guest_addr, clamped, eff_align)
        {
            return Some((buf, off, avail, true));
        }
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
            slot.last_frame = crate::frame::current();
            if key.0 == BINDLESS_CBV_BUFFERS {
                self.recent_cbv_slots
                    .entry(slot.last_frame)
                    .or_default()
                    .insert(key);
            }
            return Some((slot.buffer, slot.offset, clamped as u64, len_changed));
        }

        let align = eff_align;
        let need_new_slab = match self.slabs.last() {
            Some(slab) => {
                let aligned = (self.cursor + align - 1) & !(align - 1);
                aligned
                    .checked_add(clamped)
                    .is_none_or(|end| end as u64 > slab.size)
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
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER,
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
        let current_frame = crate::frame::current();
        self.slots.insert(
            key,
            PersistentSet2Slot {
                slab_idx,
                offset,
                capacity: clamped,
                guest_addr,
                byte_len: clamped,
                stride,
                last_frame: current_frame,
                buffer,
            },
        );
        if key.0 == BINDLESS_CBV_BUFFERS {
            self.recent_cbv_slots
                .entry(current_frame)
                .or_default()
                .insert(key);
        }
        Some((buffer, offset, clamped as u64, true))
    }

    fn refresh_small_inplace(
        &mut self,
        host: &VulkanHost,
        cur_frame: u64,
        touched: &std::collections::HashSet<(u32, u32)>,
    ) {
        let oldest = cur_frame.saturating_sub(2);
        self.recent_cbv_slots.retain(|frame, _| *frame >= oldest);
        let candidates: std::collections::HashSet<_> = self
            .recent_cbv_slots
            .range(oldest..=cur_frame)
            .flat_map(|(_, keys)| keys.iter().copied())
            .collect();
        let mut refresh_bytes = 0usize;
        for key in candidates {
            let Some(slot) = self.slots.get(&key) else {
                continue;
            };
            // Only refresh recently active CBVs (within last 2 frames); the game's
            // ring descriptor heap retires older CBV slots every frame, so skipping
            // stale historical slots avoids ~350k-1M redundant `card_copies`/2s!
            if cur_frame.saturating_sub(slot.last_frame) > 2
                || touched.contains(&key)
                || slot.byte_len > (64 << 10)
            {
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
    let updated = if is_bg_flush || binding == BINDLESS_UAV_BUFFERS {
        match arena.upload(host, (binding, index), addr, sz, align, stride) {
            Some((buf, off, range, true)) => Some((buf, off, range)),
            Some((_, _, _, false)) => None,
            None => stage_guest_bytes(host, staging, staged_cache, addr, sz, align),
        }
    } else if binding == BINDLESS_SRV_BUFFERS
        && let Some((buf, off, avail, _)) = arena.lookup_gpu_uav(addr, sz, align.max(64))
    {
        Some((buf, off, avail))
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

#[derive(Default)]
struct StagedCache {
    exact: HashMap<(u64, usize), (vk::Buffer, u64, u64)>,
    /// 1 MiB aligned guest virtual chunks staged once per submission so thousands
    /// of 3D draws sharing an upload ring buffer reuse one copy with zero overhead.
    chunks: HashMap<u64, Option<(vk::Buffer, u64, usize)>>,
}

impl StagedCache {
    fn new() -> Self {
        Self::default()
    }

    fn clear(&mut self) {
        self.exact.clear();
        self.chunks.clear();
    }
}

/// Uploads `len` guest bytes starting at `guest_addr` into the active staging ring slice
/// (or an overflow host-RAM buffer if the primary slice fills up), coalescing scattered
/// aligned sub-ranges into 1 MiB chunk copies within the same submission.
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
    let clamped = len.min(16 << 20);
    if let Some(&cached) = cache.exact.get(&(guest_addr, clamped)) {
        return Some(cached);
    }

    // Coalesce aligned draws/views inside a 1 MiB virtual page window so 4,000+ 3D draws
    // pointing into a shared per-frame upload ring do ~16 copies instead of 20,000!
    const CHUNK: u64 = 1 << 20;
    let eff_align = align.max(16);
    if eff_align <= 256
        && (guest_addr as usize).is_multiple_of(eff_align)
        && clamped <= (CHUNK as usize)
    {
        let base = guest_addr & !(CHUNK - 1);
        let rel = (guest_addr - base) as usize;
        if rel + clamped <= (CHUNK as usize) {
            if let Some(entry) = cache.chunks.get(&base) {
                if let Some((buf, off, clen)) = *entry
                    && rel + clamped <= clen
                {
                    return Some((buf, off + rel as u64, clamped as u64));
                }
            } else {
                let ckpt = staging.checkpoint();
                if let Ok((buf, off, dst)) =
                    staging.alloc_with_dev(&host.vk_dev, CHUNK as usize, 256)
                {
                    if crate::plaincopy::copy_guarded_only(dst, base as *const u8, CHUNK as usize) {
                        host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
                        cache.chunks.insert(base, Some((buf, off, CHUNK as usize)));
                        return Some((buf, off + rel as u64, clamped as u64));
                    }
                    staging.rollback(ckpt);
                }
                // Remember that this 1 MiB window crosses an unmapped boundary so we don't retry it.
                cache.chunks.insert(base, None);
            }
        }
    }

    let (buf, off, dst) = staging.alloc_with_dev(&host.vk_dev, clamped, align).ok()?;
    if !crate::plaincopy::copy_mapped_fallback(dst, guest_addr as *const u8, clamped) {
        return None;
    }
    host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
    let res = (buf, off, clamped as u64);
    cache.exact.insert((guest_addr, clamped), res);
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
    let sync_started = timing_enabled().then(std::time::Instant::now);
    let mut dirty: Vec<(bool, u32, u64)> = {
        let mut q = DIRTY_DESCRIPTORS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    dirty.extend_from_slice(extra_handles);

    let max_view = host.bindless.view_slots.saturating_sub(1);
    let max_samp = host.bindless.sampler_slots.saturating_sub(1);

    let mut img_infos: Vec<vk::DescriptorImageInfo> = Vec::new();
    let mut buf_infos: Vec<vk::DescriptorBufferInfo> = Vec::new();
    // (binding, array_element, ty, info_idx, is_image)
    let mut pending: Vec<(u32, u32, vk::DescriptorType, usize, bool)> = Vec::new();
    let mut arena = SET2_BUFFER_ARENA.lock().unwrap_or_else(|e| e.into_inner());
    let mut touched_buf_keys: std::collections::HashSet<(u32, u32)> =
        std::collections::HashSet::new();
    let mut deferred_tex_dirty: Vec<(bool, u32, u64)> = Vec::new();
    let mut bg_tex_uploads: usize = 0;
    let is_bg_flush = extra_handles.is_empty();
    let bg_upload_cap: usize = if is_bg_flush
        && host
            .vk_dev
            .video_memory()
            .is_some_and(|[u, b, _, _]| b > 0 && u.saturating_mul(100) / b >= 70)
    {
        8
    } else {
        16
    };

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
                    let res = resolve_aliased_gpu_texture(tex_map, res);
                    let already_gpu = tex_map.get(&res).is_some_and(|e| e.uploaded);
                    if is_bg_flush && !already_gpu && bg_tex_uploads >= bg_upload_cap {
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
                        !is_bg_flush,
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
                        64,
                        stride,
                        &mut touched_buf_keys,
                        &mut buf_infos,
                        &mut pending,
                    );
                }
            }
            View::Unordered(res, _, _) => {
                if tex_map.contains_key(&res) {
                    let res = resolve_aliased_gpu_texture(tex_map, res);
                    if let Some(view) = sync_texture_from_cpu_ptr(
                        host,
                        cmd,
                        staging,
                        tex_map,
                        res,
                        vk::ImageLayout::GENERAL,
                        !is_bg_flush,
                    ) {
                        let supports_storage = tex_map
                            .get(&res)
                            .and_then(|e| e.gpu.as_ref())
                            .is_some_and(|t| t.usage.contains(vk::ImageUsageFlags::STORAGE));
                        if supports_storage {
                            if let Some(entry) = tex_map.get_mut(&res) {
                                entry.rendered_to = true;
                                entry.uploaded = true;
                            }
                            note_live_gpu_texture(tex_map, res);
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
                        true,
                        BINDLESS_UAV_BUFFERS,
                        index,
                        addr,
                        sz,
                        64,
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
                        if is_bg_flush && !already_gpu && bg_tex_uploads >= bg_upload_cap {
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
                        if let Some(view) = sync_texture_from_cpu_ptr(
                            host,
                            cmd,
                            staging,
                            tex_map,
                            key,
                            layout,
                            !is_bg_flush,
                        ) {
                            if host.profile.tex_uploads.load(Ordering::Relaxed) > before_up {
                                bg_tex_uploads += 1;
                            }
                            if unordered {
                                let supports_storage =
                                    tex_map.get(&key).and_then(|e| e.gpu.as_ref()).is_some_and(
                                        |t| t.usage.contains(vk::ImageUsageFlags::STORAGE),
                                    );
                                if !supports_storage {
                                    continue;
                                }
                                if let Some(entry) = tex_map.get_mut(&key) {
                                    entry.rendered_to = true;
                                    entry.uploaded = true;
                                }
                                note_live_gpu_texture(tex_map, key);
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
        let mut q = DIRTY_DESCRIPTORS.lock().unwrap_or_else(|e| e.into_inner());
        let room = 16384usize.saturating_sub(q.len());
        q.extend(deferred_tex_dirty.into_iter().take(room));
    }

    // Refresh small (<= 64 KiB) persistent Set 2 arena slots in-place once per
    // presented frame (bounded to <= 2 MiB/frame) with ZERO vkUpdateDescriptorSets calls.
    static LAST_REFRESH_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    let cur_frame = crate::frame::current();
    if is_bg_flush && LAST_REFRESH_FRAME.swap(cur_frame, Ordering::Relaxed) != cur_frame {
        arena.refresh_small_inplace(host, cur_frame, &touched_buf_keys);
    }
    drop(arena);

    if pending.is_empty() {
        if let Some(t) = sync_started {
            host.profile.desc_sync_ns.fetch_add(
                t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
        }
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
    if let Some(t) = sync_started {
        host.profile.desc_sync_ns.fetch_add(
            t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
    }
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

    let mut bind_buf = |binding: u32,
                        ty: vk::DescriptorType,
                        guest_addr: Option<u64>,
                        max_sz: usize,
                        is_uav: bool| {
        if specs.iter().any(|&(b, _, _)| b == binding) {
            return;
        }
        let resolved = guest_addr.and_then(|a| {
            if ty == vk::DescriptorType::STORAGE_BUFFER {
                let mut arena = SET2_BUFFER_ARENA.lock().unwrap_or_else(|e| e.into_inner());
                if is_uav {
                    if let Some(hit) = arena.ensure_gpu_uav_range(host, a, max_sz, 256) {
                        return Some(hit);
                    }
                } else if let Some((b, o, r, _)) = arena.lookup_gpu_uav(a, max_sz, 256) {
                    return Some((b, o, r));
                }
            }
            stage_guest_bytes(host, staging, staged_cache, a, max_sz, 256)
        });
        let info = match resolved {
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
                false,
            );
        }
        for &slot in &stage.root_srvs {
            if slot == victory_shader::emit::SLOT_STRIDES {
                bind_strides = true;
                continue;
            }
            if slot == victory_shader::emit::SLOT_MEMORY {
                bind_buf(
                    ROOT_BINDING_MEMORY,
                    vk::DescriptorType::STORAGE_BUFFER,
                    None,
                    65536,
                    false,
                );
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
                512 << 10,
                false,
            );
        }
        for &slot in &stage.root_uavs {
            if slot == victory_shader::emit::SLOT_FAULTS {
                bind_buf(
                    ROOT_BINDING_FAULTS,
                    vk::DescriptorType::STORAGE_BUFFER,
                    None,
                    65536,
                    false,
                );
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
                512 << 10,
                true,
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
        specs.push((
            ROOT_BINDING_STRIDES,
            vk::DescriptorType::STORAGE_BUFFER,
            idx,
        ));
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

fn diag_inspect_draw_textures(
    f: u64,
    cp: &CompiledPipeline,
    st: &ReplayState,
    push_words: &[u32],
    tex_map: &HashMap<usize, RegisteredTexture>,
) {
    if !diag_frame_enabled() || !matches!(f, 360 | 480 | 721 | 840 | 901) {
        return;
    }
    static LOGGED_PER_FRAME: LazyLock<Mutex<HashMap<u64, u32>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let draw_n = {
        let mut m = LOGGED_PER_FRAME.lock().unwrap_or_else(|e| e.into_inner());
        let e = m.entry(f).or_insert(0);
        *e += 1;
        *e
    };
    if draw_n > 60 {
        return;
    }
    let ud_len: usize = cp
        .stages
        .iter()
        .map(|s| s.user_data.len() + s.push_offset_words as usize)
        .max()
        .unwrap_or(0)
        .min(push_words.len());
    let nz_push: Vec<(usize, String)> = push_words[..ud_len]
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w != 0)
        .take(16)
        .map(|(i, w)| (i, format!("{w:#x}")))
        .collect();
    let mut tex_summaries: Vec<String> = Vec::new();
    for (is_samp, idx, h) in collect_bound_table_handles(st, false) {
        if is_samp {
            continue;
        }
        match crate::descriptor::view(h) {
            Some(View::Shader(res, desc)) => {
                if let Some(e) = tex_map.get(&res) {
                    let mut sample = [0u8; 512];
                    let nz = if e.meta.cpu_ptr != 0
                        && crate::plaincopy::copy_mapped_fallback(
                            sample.as_mut_ptr(),
                            e.meta.cpu_ptr as *const u8,
                            512,
                        ) {
                        sample.iter().filter(|&&b| b != 0).count()
                    } else {
                        0
                    };
                    let extra_a8 = if e.meta.dxgi_format == 65 && e.meta.cpu_ptr != 0 {
                        let scan_len = e.meta.tiled_bytes.clamp(512, 8 << 20);
                        let mut full = vec![0u8; scan_len];
                        let total_nz = if crate::plaincopy::copy_mapped_fallback(
                            full.as_mut_ptr(),
                            e.meta.cpu_ptr as *const u8,
                            scan_len,
                        ) {
                            full.iter().filter(|&&b| b != 0).count()
                        } else {
                            0
                        };
                        format!(
                            " a8_nz={total_nz}/{scan_len} tiled={} watch={}",
                            e.meta.tile_layout.is_some(),
                            e.watch.is_some()
                        )
                    } else {
                        String::new()
                    };
                    let (vfmt, vdim, cmap) = desc.map_or((0, 0, 0), |d| (d[0], d[1], d[2]));
                    tex_summaries.push(format!(
                        "slot={idx} SHADER res={res:#x} {}x{} dxgi={} vf={} vd={} cm={cmap:#x} up={} hw={} rt={} nz512={nz}{extra_a8}",
                        e.meta.width, e.meta.height, e.meta.dxgi_format, vfmt, vdim,
                        e.uploaded, e.host_written, e.rendered_to
                    ));
                }
            }
            Some(View::Placed(false, rdesc, vdesc)) if rdesc[0] != 1 => {
                let addr = u64::from(vdesc[10]) | (u64::from(vdesc[11]) << 32);
                let key = PLACED_TEX_TAG | ((addr as usize) & !PLACED_TEX_TAG);
                let mut sample = [0u8; 512];
                let nz = if addr != 0
                    && crate::plaincopy::copy_mapped_fallback(
                        sample.as_mut_ptr(),
                        addr as *const u8,
                        512,
                    ) {
                    sample.iter().filter(|&&b| b != 0).count()
                } else {
                    0
                };
                let state = tex_map.get(&key).map_or("unreg".to_string(), |e| {
                    format!(
                        "{}x{} dxgi={} up={} hw={} rt={}",
                        e.meta.width,
                        e.meta.height,
                        e.meta.dxgi_format,
                        e.uploaded,
                        e.host_written,
                        e.rendered_to
                    )
                });
                tex_summaries.push(format!(
                    "slot={idx} PLACED addr={addr:#x} vf={} vd={} cm={:#x} lay={:#x} {state} nz512={nz}",
                    vdesc[0], vdesc[1], vdesc[2], rdesc[11]
                ));
            }
            _ => {}
        }
    }
    tracing::info!(
        frame = f,
        draw_n,
        pipe = format_args!("{:#x}", st.pipeline),
        topo_raw = st.topology_raw,
        topo_class = cp.topology_class,
        rtvs = ?st.rtvs.iter().map(|r| format!("{r:#x}")).collect::<Vec<_>>(),
        color_fmts = ?st.active_color_formats,
        vp = ?st.viewport,
        sc = ?st.scissor,
        vb = ?st.vb_views.iter().take(2).collect::<Vec<_>>(),
        ib = ?st.ib_view,
        ?nz_push,
        ?tex_summaries,
        "[DIAG-FRAME-DRAW]"
    );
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
    tex_map: &HashMap<usize, RegisteredTexture>,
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
        diag_inspect_draw_textures(crate::frame::current(), compiled, st, &push_words, tex_map);
    }
    unsafe {
        dev.cmd_bind_pipeline(cmd, bp, compiled.pipeline);
        dev.cmd_bind_descriptor_sets(cmd, bp, host.bindless.pipeline_layout, 0, &sets, &[]);
        let bytes =
            std::slice::from_raw_parts(push_words.as_ptr().cast::<u8>(), push_words.len() * 4);
        dev.cmd_push_constants(
            cmd,
            host.bindless.pipeline_layout,
            vk::ShaderStageFlags::ALL,
            0,
            bytes,
        );
        if !compute {
            dev.cmd_set_blend_constants(cmd, &st.blend_factor);
            dev.cmd_set_stencil_reference(
                cmd,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                st.stencil_ref,
            );
            if compiled.has_dynamic_topology {
                let topo = match (compiled.topology_class, st.topology_raw) {
                    (1, _) | (_, 1) => vk::PrimitiveTopology::POINT_LIST,
                    (2, 3) | (_, 3) if compiled.topology_class == 2 => {
                        vk::PrimitiveTopology::LINE_STRIP
                    }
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
                (
                    host.bindless.null_buffer.buffer,
                    0,
                    65536,
                    u64::from(default_stride),
                )
            }
        } else {
            (
                host.bindless.null_buffer.buffer,
                0,
                65536,
                u64::from(default_stride),
            )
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
    static SKIP_IB_LOG: AtomicU64 = AtomicU64::new(0);
    let Some((addr, size, fmt)) = st.ib_view else {
        if SKIP_IB_LOG.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::warn!(
                frame = crate::frame::current(),
                "[DIAG-SKIP-IB] st.ib_view is None"
            );
        }
        return false;
    };
    if addr == 0 || size == 0 {
        if SKIP_IB_LOG.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::warn!(
                frame = crate::frame::current(),
                addr = format_args!("{addr:#x}"),
                size,
                fmt,
                "[DIAG-SKIP-IB] zero addr or size"
            );
        }
        return false;
    }
    let idx_ty = if fmt == 42 {
        vk::IndexType::UINT32
    } else {
        vk::IndexType::UINT16
    };
    let staged =
        stage_guest_bytes(host, staging, staged_cache, addr, size as usize, 16).or_else(|| {
            // If `size` crosses into an unmapped trailing page (e.g. ring buffer view),
            // binary-search the largest readable 4 KiB-aligned prefix so indexed draws succeed!
            let max_len = (size as usize).min(16 << 20);
            let mut lo = 0usize;
            let mut hi = max_len;
            let mut scratch = vec![0u8; 4096];
            while lo + 4096 <= hi {
                let mid = ((lo + hi) / 2) & !4095;
                let probe_addr = addr.saturating_add(mid as u64);
                let probe_len = max_len.saturating_sub(mid).min(4096);
                if probe_len > 0
                    && crate::plaincopy::copy_mapped_fallback(
                        scratch.as_mut_ptr(),
                        probe_addr as *const u8,
                        probe_len,
                    )
                {
                    lo = mid + probe_len;
                } else {
                    hi = mid;
                }
            }
            if lo >= 4 {
                stage_guest_bytes(host, staging, staged_cache, addr, lo, 16)
            } else {
                None
            }
        });
    let Some((buf, off, _)) = staged else {
        if SKIP_IB_LOG.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::warn!(
                frame = crate::frame::current(),
                addr = format_args!("{addr:#x}"),
                size,
                fmt,
                "[DIAG-SKIP-IB] stage_guest_bytes failed even after prefix probe"
            );
        }
        return false;
    };
    unsafe { dev.cmd_bind_index_buffer(cmd, buf, off, idx_ty) };
    true
}

/// Replays a batch of recorded D3D12.X command lists directly onto the Intel Arc B580
/// using Vulkan 1.3 `vkQueueSubmit2` + `VK_KHR_timeline_semaphore`.
pub fn execute_lists(host: &'static VulkanHost, batches: &[Vec<VkCmd>]) -> Result<()> {
    let replay_started = timing_enabled().then(std::time::Instant::now);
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

    let needs_descriptors = batch_needs_shader_descriptors(batches);
    if needs_descriptors {
        let desc_started = timing_enabled().then(std::time::Instant::now);
        crate::descriptor::sync_heaps_linux();
        if let Some(t) = desc_started {
            host.profile.desc_sync_ns.fetch_add(
                t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
        }
    }
    let dev = &host.vk_dev.device;
    let mut tex_map = VK_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    dump_frame_graph_once(batches, &tex_map);
    let frame = crate::frame::current();
    let do_rt_probes = frame_graph_probes_enabled(frame);
    let probe_targets = if do_rt_probes {
        frame_graph_probe_targets()
    } else {
        Vec::new()
    };
    let mut rt_readbacks = Vec::new();
    let mut staging = host.staging.lock().unwrap_or_else(|e| e.into_inner());
    let completed = unsafe { dev.get_semaphore_counter_value(host.timeline) }.unwrap_or(0);
    drain_retired_textures(host, completed);
    evict_cold_textures_if_needed(host, &mut tex_map);
    let staging_started = timing_enabled().then(std::time::Instant::now);
    staging.begin_frame(&host.vk_dev, host.timeline, completed)?;
    if let Some(t) = staging_started {
        host.profile.staging_ns.fetch_add(
            t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
    }
    // Captured readbacks require the command submission to retire before CPU sampling.
    let pipelined_slot = if do_rt_probes {
        None
    } else {
        host.begin_pipelined_slot()?
    };
    let transient_pool = reset_and_get_transient_pool(host, pipelined_slot);
    let mesh_ext =
        host.vk_dev.features.has_mesh_shader.then(|| {
            ash::ext::mesh_shader::Device::new(&host.vk_dev.instance, &host.vk_dev.device)
        });

    let mut flight_ops: Vec<(&'static str, u64, u32, u32, u32)> = Vec::new();
    let record_submission = |cmd| {
        let mut staged_cache = StagedCache::new();
        let mut synced_tables: std::collections::HashSet<(bool, u32, u64)> =
            std::collections::HashSet::new();
        if needs_descriptors {
            flush_dirty_descriptors_to_set2(
                host,
                cmd,
                &mut tex_map,
                &mut staging,
                &mut staged_cache,
                &[],
            );
        }
        let tex_sync_started = timing_enabled().then(std::time::Instant::now);
        refresh_dirty_watched_textures(host, cmd, &mut staging, &mut tex_map);
        if let Some(t) = tex_sync_started {
            host.profile.tex_sync_ns.fetch_add(
                t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
        }

        let mut st = ReplayState::default();
        let mut hazards = super::hazard::HazardTracker::default();
        let mut previous_was_uav_barrier = false;

        for list in batches {
            for op in list {
                if is_redundant_adjacent_uav_barrier(previous_was_uav_barrier, op) {
                    continue;
                }
                previous_was_uav_barrier = matches!(op, VkCmd::BarrierUav);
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
                            if let Some(entry) = tex_map.get_mut(resource) {
                                entry.rendered_to = true;
                                entry.uploaded = true;
                            }
                            note_live_gpu_texture(&tex_map, *resource);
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
                            if let Some(entry) = tex_map.get_mut(resource) {
                                entry.rendered_to = true;
                                entry.uploaded = true;
                            }
                            note_live_gpu_texture(&tex_map, *resource);
                        }
                    }
                    VkCmd::CopyBuffer { dst, src, len } => {
                        if *dst != 0 && *src != 0 && *len > 0 {
                            if crate::plaincopy::copy_mapped_fallback(
                                *dst as *mut u8,
                                *src as *const u8,
                                *len,
                            ) {
                                crate::watch::title_memory_written(*dst, *len, false);
                                SET2_BUFFER_ARENA
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .mirror_cpu_write(*dst as u64, *src as *const u8, *len);
                                staged_cache.clear();
                            }
                            host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    VkCmd::CopyMemory { dst, src, len } => {
                        if *dst != 0 && *src != 0 && *len > 0 {
                            if crate::plaincopy::copy_mapped_fallback(
                                *dst as *mut u8,
                                *src as *const u8,
                                *len,
                            ) {
                                crate::watch::title_memory_written(*dst as usize, *len, false);
                                SET2_BUFFER_ARENA
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .mirror_cpu_write(*dst, *src as *const u8, *len);
                                staged_cache.clear();
                            }
                        }
                    }
                    VkCmd::CopyTextureFromBuffer {
                        dst,
                        subresource,
                        src_ptr,
                        width,
                        height,
                        row_pitch,
                        bytes,
                        x,
                        y,
                        z: _,
                        source_box,
                    } => {
                        st.end_rendering(dev, cmd);
                        if *src_ptr != 0
                            && *bytes > 0
                            && let Some(dxgi) = tex_map.get(dst).map(|e| e.meta.dxgi_format)
                            && let Some(tex) = ensure_texture(host, &mut tex_map, *dst)
                        {
                            let mut tmp = vec![0u8; *bytes];
                            if crate::plaincopy::copy_mapped_fallback(
                                tmp.as_mut_ptr(),
                                *src_ptr as *const u8,
                                *bytes,
                            ) {
                                let mips = tex.mip_levels.max(1);
                                let mip = (*subresource % mips).min(mips - 1);
                                let layer =
                                    (*subresource / mips).min(tex.array_layers.saturating_sub(1));
                                let tw = tex.width;
                                let th = tex.height;
                                if diag_frame_enabled() {
                                    static COPY_LOG: AtomicU64 = AtomicU64::new(0);
                                    let f = crate::frame::current();
                                    let interesting = COPY_LOG.load(Ordering::Relaxed) < 80
                                        || matches!(f, 238..=245 | 718..=724 | 898..=904)
                                        || dxgi == 65
                                        || dxgi == 61
                                        || *x > 0
                                        || *y > 0
                                        || source_box.is_some();
                                    if interesting && COPY_LOG.fetch_add(1, Ordering::Relaxed) < 300
                                    {
                                        let nz = tmp.iter().filter(|&&b| b != 0).count();
                                        let sample: Vec<u8> =
                                            tmp.iter().copied().take(12).collect();
                                        tracing::info!(
                                            frame = f,
                                            dst = format_args!("{dst:#x}"),
                                            tex_dim = format_args!("{tw}x{th}"),
                                            dxgi,
                                            sub = *subresource,
                                            mip,
                                            layer,
                                            dst_xy = format_args!("({x},{y})"),
                                            src_dim = format_args!("{width}x{height}"),
                                            row_pitch = *row_pitch,
                                            bytes = *bytes,
                                            box_ = ?source_box,
                                            nz,
                                            sample = ?sample,
                                            "[DIAG-COPY-BUF2TEX]"
                                        );
                                    }
                                }
                                if tex
                                    .upload_subregion(
                                        &host.vk_dev,
                                        cmd,
                                        &mut staging,
                                        mip,
                                        layer,
                                        dxgi,
                                        *x,
                                        *y,
                                        *width,
                                        *height,
                                        *row_pitch,
                                        *source_box,
                                        &tmp,
                                        Some(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                                    )
                                    .is_ok()
                                {
                                    host.profile.tex_uploads.fetch_add(1, Ordering::Relaxed);
                                    if let Some(entry) = tex_map.get_mut(dst) {
                                        entry.uploaded = true;
                                        entry.host_written = true;
                                    }
                                }
                            }
                        }
                    }
                    VkCmd::CopyResource { dst, src } => {
                        st.end_rendering(dev, cmd);
                        if dst == src {
                            continue;
                        }
                        if tex_map.get(src).is_some_and(|e| {
                            !e.uploaded && !e.rendered_to && !e.host_written && e.meta.cpu_ptr != 0
                        }) {
                            let _ = sync_texture_from_cpu_ptr(
                                host,
                                cmd,
                                &mut staging,
                                &mut tex_map,
                                *src,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                false,
                            );
                        }
                        let _ = ensure_texture(host, &mut tex_map, *src);
                        let _ = ensure_texture(host, &mut tex_map, *dst);
                        let (src_img, src_w, src_h, src_fmt, src_mips, src_layers) =
                            match tex_map.get_mut(src) {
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
                                    (
                                        t.image,
                                        t.width,
                                        t.height,
                                        t.format,
                                        t.mip_levels,
                                        t.array_layers,
                                    )
                                }
                                _ => continue,
                            };
                        let (dst_img, dst_w, dst_h, dst_fmt, dst_mips, dst_layers) =
                            match tex_map.get_mut(dst) {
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
                                    (
                                        t.image,
                                        t.width,
                                        t.height,
                                        t.format,
                                        t.mip_levels,
                                        t.array_layers,
                                    )
                                }
                                _ => continue,
                            };
                        let aspect = if is_depth_format(dst_fmt) {
                            vk::ImageAspectFlags::DEPTH
                        } else {
                            vk::ImageAspectFlags::COLOR
                        };
                        if src_fmt == dst_fmt && src_w == dst_w && src_h == dst_h {
                            let mips = src_mips.min(dst_mips).max(1);
                            let layers = src_layers.min(dst_layers).max(1);
                            let regions: Vec<vk::ImageCopy> = (0..mips)
                                .map(|m| vk::ImageCopy {
                                    src_subresource: vk::ImageSubresourceLayers {
                                        aspect_mask: aspect,
                                        mip_level: m,
                                        base_array_layer: 0,
                                        layer_count: layers,
                                    },
                                    src_offset: vk::Offset3D::default(),
                                    dst_subresource: vk::ImageSubresourceLayers {
                                        aspect_mask: aspect,
                                        mip_level: m,
                                        base_array_layer: 0,
                                        layer_count: layers,
                                    },
                                    dst_offset: vk::Offset3D::default(),
                                    extent: vk::Extent3D {
                                        width: (dst_w >> m).max(1),
                                        height: (dst_h >> m).max(1),
                                        depth: 1,
                                    },
                                })
                                .collect();
                            unsafe {
                                dev.cmd_copy_image(
                                    cmd,
                                    src_img,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    dst_img,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &regions,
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
                        if let Some(entry) = tex_map.get_mut(dst) {
                            entry.uploaded = true;
                            entry.host_written = true;
                        }
                        note_live_gpu_texture(&tex_map, *dst);
                    }
                    VkCmd::CopyTextureToTexture {
                        dst,
                        dst_subresource,
                        src,
                        src_subresource,
                        x,
                        y,
                        z: _,
                        source_box,
                    } => {
                        st.end_rendering(dev, cmd);
                        if dst == src && src_subresource == dst_subresource {
                            continue;
                        }
                        if tex_map.get(src).is_some_and(|e| {
                            !e.uploaded && !e.rendered_to && !e.host_written && e.meta.cpu_ptr != 0
                        }) {
                            let _ = sync_texture_from_cpu_ptr(
                                host,
                                cmd,
                                &mut staging,
                                &mut tex_map,
                                *src,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                false,
                            );
                        }
                        let _ = ensure_texture(host, &mut tex_map, *src);
                        let _ = ensure_texture(host, &mut tex_map, *dst);
                        let (src_img, src_w, src_h, src_fmt, src_mips, src_layers) =
                            match tex_map.get_mut(src) {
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
                                    (
                                        t.image,
                                        t.width,
                                        t.height,
                                        t.format,
                                        t.mip_levels,
                                        t.array_layers,
                                    )
                                }
                                _ => continue,
                            };
                        let (dst_img, dst_w, dst_h, dst_fmt, dst_mips, dst_layers) =
                            match tex_map.get_mut(dst) {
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
                                    (
                                        t.image,
                                        t.width,
                                        t.height,
                                        t.format,
                                        t.mip_levels,
                                        t.array_layers,
                                    )
                                }
                                _ => continue,
                            };
                        let sm =
                            (*src_subresource % src_mips.max(1)).min(src_mips.saturating_sub(1));
                        let sl =
                            (*src_subresource / src_mips.max(1)).min(src_layers.saturating_sub(1));
                        let dm =
                            (*dst_subresource % dst_mips.max(1)).min(dst_mips.saturating_sub(1));
                        let dl =
                            (*dst_subresource / dst_mips.max(1)).min(dst_layers.saturating_sub(1));
                        let sm_w = (src_w >> sm).max(1);
                        let sm_h = (src_h >> sm).max(1);
                        let dm_w = (dst_w >> dm).max(1);
                        let dm_h = (dst_h >> dm).max(1);
                        let (sx, sy, raw_w, raw_h) = match *source_box {
                            Some([l, t, _f, r, b, _bk]) => {
                                (l, t, r.saturating_sub(l), b.saturating_sub(t))
                            }
                            None => (0, 0, sm_w, sm_h),
                        };
                        let cw = raw_w
                            .min(sm_w.saturating_sub(sx))
                            .min(dm_w.saturating_sub(*x));
                        let ch = raw_h
                            .min(sm_h.saturating_sub(sy))
                            .min(dm_h.saturating_sub(*y));
                        if cw == 0 || ch == 0 {
                            continue;
                        }
                        if diag_frame_enabled() {
                            static T2T_LOG: AtomicU64 = AtomicU64::new(0);
                            if T2T_LOG.fetch_add(1, Ordering::Relaxed) < 120 {
                                tracing::info!(
                                    frame = crate::frame::current(),
                                    src = format_args!("{src:#x}"),
                                    dst = format_args!("{dst:#x}"),
                                    src_sub = format_args!("m{sm}/l{sl}"),
                                    dst_sub = format_args!("m{dm}/l{dl}"),
                                    src_xy = format_args!("({sx},{sy})"),
                                    dst_xy = format_args!("({x},{y})"),
                                    extent = format_args!("{cw}x{ch}"),
                                    src_fmt = ?src_fmt,
                                    dst_fmt = ?dst_fmt,
                                    "[DIAG-COPY-TEX2TEX]"
                                );
                            }
                        }
                        let (sb, sbpe, scomp, sint) = vk_format_copy_info(src_fmt);
                        let (db, dbpe, dcomp, dint) = vk_format_copy_info(dst_fmt);
                        let size_compat = sbpe > 0 && sbpe == dbpe;
                        let aspect = if is_depth_format(dst_fmt) {
                            vk::ImageAspectFlags::DEPTH
                        } else {
                            vk::ImageAspectFlags::COLOR
                        };
                        if src_fmt == dst_fmt
                            || (size_compat && aspect == vk::ImageAspectFlags::COLOR)
                        {
                            let sx_b = sx / sb;
                            let sy_b = sy / sb;
                            let dx_b = *x / db;
                            let dy_b = *y / db;
                            let s_avail_bw = sm_w.div_ceil(sb).saturating_sub(sx_b);
                            let s_avail_bh = sm_h.div_ceil(sb).saturating_sub(sy_b);
                            let d_avail_bw = dm_w.div_ceil(db).saturating_sub(dx_b);
                            let d_avail_bh = dm_h.div_ceil(db).saturating_sub(dy_b);
                            let copy_bw = raw_w.div_ceil(sb).min(s_avail_bw).min(d_avail_bw);
                            let copy_bh = raw_h.div_ceil(sb).min(s_avail_bh).min(d_avail_bh);
                            let ext_w = (copy_bw * sb).min(sm_w.saturating_sub(sx));
                            let ext_h = (copy_bh * sb).min(sm_h.saturating_sub(sy));
                            if ext_w > 0 && ext_h > 0 {
                                let region = vk::ImageCopy {
                                    src_subresource: vk::ImageSubresourceLayers {
                                        aspect_mask: aspect,
                                        mip_level: sm,
                                        base_array_layer: sl,
                                        layer_count: 1,
                                    },
                                    src_offset: vk::Offset3D {
                                        x: (sx_b * sb) as i32,
                                        y: (sy_b * sb) as i32,
                                        z: 0,
                                    },
                                    dst_subresource: vk::ImageSubresourceLayers {
                                        aspect_mask: aspect,
                                        mip_level: dm,
                                        base_array_layer: dl,
                                        layer_count: 1,
                                    },
                                    dst_offset: vk::Offset3D {
                                        x: (dx_b * db) as i32,
                                        y: (dy_b * db) as i32,
                                        z: 0,
                                    },
                                    extent: vk::Extent3D {
                                        width: ext_w,
                                        height: ext_h,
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
                            }
                        } else if aspect == vk::ImageAspectFlags::COLOR
                            && !scomp
                            && !dcomp
                            && !sint
                            && !dint
                        {
                            let blit = vk::ImageBlit {
                                src_subresource: vk::ImageSubresourceLayers {
                                    aspect_mask: aspect,
                                    mip_level: sm,
                                    base_array_layer: sl,
                                    layer_count: 1,
                                },
                                src_offsets: [
                                    vk::Offset3D {
                                        x: sx as i32,
                                        y: sy as i32,
                                        z: 0,
                                    },
                                    vk::Offset3D {
                                        x: (sx + cw) as i32,
                                        y: (sy + ch) as i32,
                                        z: 1,
                                    },
                                ],
                                dst_subresource: vk::ImageSubresourceLayers {
                                    aspect_mask: aspect,
                                    mip_level: dm,
                                    base_array_layer: dl,
                                    layer_count: 1,
                                },
                                dst_offsets: [
                                    vk::Offset3D {
                                        x: *x as i32,
                                        y: *y as i32,
                                        z: 0,
                                    },
                                    vk::Offset3D {
                                        x: (*x + cw) as i32,
                                        y: (*y + ch) as i32,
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
                        if let Some(entry) = tex_map.get_mut(dst) {
                            entry.uploaded = true;
                            entry.host_written = true;
                        }
                        note_live_gpu_texture(&tex_map, *dst);
                    }
                    VkCmd::BarrierUav => {
                        let legacy =
                            std::env::var_os("VICTORY_LEGACY_BARRIERS").is_some_and(|v| v == "1");
                        if legacy || hazards.has_global_uav_dependency() {
                            st.end_rendering(dev, cmd);
                            if emit_pending_uav_dependency(dev, cmd, &mut hazards, legacy) {
                                if timing_enabled() {
                                    host.profile.barrier_count.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    VkCmd::Draw {
                        vertices,
                        instances,
                        first,
                        first_instance,
                    } => {
                        if *vertices == 0 || *vertices >= (1 << 23) {
                            continue;
                        }
                        let table_handles: Vec<(bool, u32, u64)> =
                            collect_bound_table_handles(&st, false)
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
                            &tex_map,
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
                        let eff_inst = (*instances).max(1).min((1 << 26) / (*vertices).max(1));
                        flight_ops.push(("draw", cp.shader_hash, *vertices, eff_inst, 0));
                        unsafe {
                            dev.cmd_draw(cmd, *vertices, eff_inst, *first, *first_instance);
                        }
                        record_known_uav_writes(&mut hazards, &cp);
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
                        if *indices == 0 || *indices >= (1 << 23) {
                            continue;
                        }
                        let table_handles: Vec<(bool, u32, u64)> =
                            collect_bound_table_handles(&st, false)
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
                        if !bind_index_buffer(host, dev, cmd, &st, &mut staging, &mut staged_cache)
                        {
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
                            &tex_map,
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
                        let eff_inst = (*instances).max(1).min((1 << 26) / (*indices).max(1));
                        flight_ops.push(("draw_idx", cp.shader_hash, *indices, eff_inst, 0));
                        unsafe {
                            dev.cmd_draw_indexed(
                                cmd,
                                *indices,
                                eff_inst,
                                *first,
                                *base,
                                *first_instance,
                            );
                        }
                        record_known_uav_writes(&mut hazards, &cp);
                        DRAWN_TOTAL.fetch_add(1, Ordering::Relaxed);
                        host.profile.draws.fetch_add(1, Ordering::Relaxed);
                    }
                    VkCmd::DispatchMesh { x, y, z } => {
                        if timing_enabled() {
                            host.profile.dispatches.fetch_add(1, Ordering::Relaxed);
                        }
                        if *x == 0 || *x > 65535 || *y > 65535 || *z > 65535 {
                            continue;
                        }
                        let Some(ref mesh_dev) = mesh_ext else {
                            host.profile.skip_kind.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        let table_handles: Vec<(bool, u32, u64)> =
                            collect_bound_table_handles(&st, false)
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
                            &tex_map,
                        );
                        let (gx, gy, gz) = (*x, (*y).max(1), (*z).max(1));
                        flight_ops.push(("mesh", cp.shader_hash, gx, gy, gz));
                        unsafe {
                            mesh_dev.cmd_draw_mesh_tasks(cmd, gx, gy, gz);
                        }
                        record_known_uav_writes(&mut hazards, &cp);
                        DRAWN_TOTAL.fetch_add(1, Ordering::Relaxed);
                        host.profile.draws.fetch_add(1, Ordering::Relaxed);
                    }
                    VkCmd::Dispatch { x, y, z } => {
                        if timing_enabled() {
                            host.profile.dispatches.fetch_add(1, Ordering::Relaxed);
                        }
                        st.end_rendering(dev, cmd);
                        if *x == 0
                            || *y == 0
                            || *z == 0
                            || *x > 65535
                            || *y > 65535
                            || *z > 65535
                            || (u64::from(*x) * u64::from(*y)).saturating_mul(u64::from(*z))
                                > (1 << 20)
                        {
                            continue;
                        }
                        let table_handles: Vec<(bool, u32, u64)> =
                            collect_bound_table_handles(&st, true)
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
                            &tex_map,
                        );
                        flight_ops.push(("cs", cp.shader_hash, *x, *y, *z));
                        unsafe {
                            dev.cmd_dispatch(cmd, *x, *y, *z);
                        }
                        record_known_uav_writes(&mut hazards, &cp);
                        let legacy =
                            std::env::var_os("VICTORY_LEGACY_BARRIERS").is_some_and(|v| v == "1");
                        emit_pending_uav_dependency(dev, cmd, &mut hazards, legacy);
                        DISPATCHED_TOTAL.fetch_add(1, Ordering::Relaxed);
                    }
                    VkCmd::ExecuteIndirect {
                        kind,
                        stride,
                        max,
                        args_addr,
                        count_addr,
                    } => {
                        if *args_addr == 0 || *stride < 12 {
                            static BAD_IND_LOG: AtomicU64 = AtomicU64::new(0);
                            if BAD_IND_LOG.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    frame = crate::frame::current(),
                                    kind = *kind,
                                    stride = *stride,
                                    max = *max,
                                    args_addr = format_args!("{:#x}", *args_addr),
                                    "[DIAG-DROP-INDIRECT] invalid args_addr or stride"
                                );
                            }
                            host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if *max == 0 {
                            continue;
                        }
                        let read_guest_or_uav = |addr: u64, dst: *mut u8, len: usize| -> bool {
                            if SET2_BUFFER_ARENA
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .lookup_gpu_uav_bytes(addr, dst, len)
                            {
                                return true;
                            }
                            crate::plaincopy::copy_mapped_fallback(dst, addr as *const u8, len)
                        };
                        let count = match count_addr {
                            Some(ca) if *ca != 0 => {
                                let mut c = 0u32;
                                if read_guest_or_uav(*ca, (&raw mut c).cast::<u8>(), 4) {
                                    c.min(*max).min(1024)
                                } else {
                                    host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                            }
                            _ => (*max).min(1024),
                        };
                        // `count == 0` is a valid GPU/CPU-culled empty indirect bucket (NOT a drop).
                        if count == 0 {
                            continue;
                        }
                        let total_bytes = (count as usize).saturating_mul(*stride as usize);
                        match *kind {
                            // DrawIndirect (0) / DrawIndexedIndirect (1)
                            0 | 1 => {
                                let table_handles: Vec<(bool, u32, u64)> =
                                    collect_bound_table_handles(&st, false)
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
                                let mut raw = vec![0u8; total_bytes];
                                if !read_guest_or_uav(*args_addr, raw.as_mut_ptr(), total_bytes) {
                                    host.profile.skip_stage.fetch_add(1, Ordering::Relaxed);
                                    host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                // Clamp indirect draw records identically to `indirect.rs` so
                                // uninitialized/sentinel `0xFFFFFFFF` records never hang Arc B580.
                                let mut any_active = false;
                                for i in 0..count as usize {
                                    let base = i * (*stride as usize);
                                    if base + 8 > raw.len() {
                                        break;
                                    }
                                    let vc =
                                        u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
                                    let ic = u32::from_le_bytes(
                                        raw[base + 4..base + 8].try_into().unwrap(),
                                    );
                                    let (cv, ci) = if vc == 0
                                        || ic == 0
                                        || vc >= (1 << 23)
                                        || ic > (1 << 24)
                                    {
                                        (0u32, 0u32)
                                    } else {
                                        let ci = ic.min((1 << 26) / vc.max(1));
                                        any_active = true;
                                        (vc, ci)
                                    };
                                    raw[base..base + 4].copy_from_slice(&cv.to_le_bytes());
                                    raw[base + 4..base + 8].copy_from_slice(&ci.to_le_bytes());
                                }
                                if !any_active {
                                    continue;
                                }
                                let Ok((buf, off, dst)) =
                                    staging.alloc_with_dev(&host.vk_dev, total_bytes, 16)
                                else {
                                    host.profile.skip_stage.fetch_add(1, Ordering::Relaxed);
                                    host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                };
                                unsafe {
                                    std::ptr::copy_nonoverlapping(raw.as_ptr(), dst, total_bytes);
                                }
                                host.profile.card_copies.fetch_add(1, Ordering::Relaxed);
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
                                    &tex_map,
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
                                flight_ops.push((
                                    "ind_draw",
                                    cp.shader_hash,
                                    *kind,
                                    count,
                                    *stride,
                                ));
                                unsafe {
                                    if *kind == 0 {
                                        dev.cmd_draw_indirect(cmd, buf, off, count, *stride);
                                    } else {
                                        dev.cmd_draw_indexed_indirect(
                                            cmd, buf, off, count, *stride,
                                        );
                                    }
                                }
                                record_known_uav_writes(&mut hazards, &cp);
                                DRAWN_TOTAL.fetch_add(u64::from(count), Ordering::Relaxed);
                                host.profile
                                    .draws
                                    .fetch_add(u64::from(count), Ordering::Relaxed);
                            }
                            // DispatchIndirect (2)
                            2 => {
                                st.end_rendering(dev, cmd);
                                let table_handles: Vec<(bool, u32, u64)> =
                                    collect_bound_table_handles(&st, true)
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
                                if !read_guest_or_uav(*args_addr, raw.as_mut_ptr(), total_bytes) {
                                    host.profile.skip_stage.fetch_add(1, Ordering::Relaxed);
                                    host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                let mut dispatches: Vec<(u32, u32, u32)> = Vec::new();
                                for i in 0..count as usize {
                                    let base = i * (*stride as usize);
                                    if base + 12 > raw.len() {
                                        break;
                                    }
                                    let x =
                                        u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
                                    let y = u32::from_le_bytes(
                                        raw[base + 4..base + 8].try_into().unwrap(),
                                    );
                                    let z = u32::from_le_bytes(
                                        raw[base + 8..base + 12].try_into().unwrap(),
                                    );
                                    // Skip unfilled sentinel (`0xFFFFFFFF`) or out-of-budget records.
                                    if x == 0
                                        || y == 0
                                        || z == 0
                                        || x > 65535
                                        || y > 65535
                                        || z > 65535
                                        || (u64::from(x) * u64::from(y))
                                            .saturating_mul(u64::from(z))
                                            > (1 << 20)
                                    {
                                        continue;
                                    }
                                    dispatches.push((x, y, z));
                                }
                                if dispatches.is_empty() {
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
                                    &tex_map,
                                );
                                for (x, y, z) in dispatches {
                                    flight_ops.push(("ind_cs", cp.shader_hash, x, y, z));
                                    unsafe { dev.cmd_dispatch(cmd, x, y, z) };
                                    record_known_uav_writes(&mut hazards, &cp);
                                    DISPATCHED_TOTAL.fetch_add(1, Ordering::Relaxed);
                                }
                                let legacy = std::env::var_os("VICTORY_LEGACY_BARRIERS")
                                    .is_some_and(|v| v == "1");
                                emit_pending_uav_dependency(dev, cmd, &mut hazards, legacy);
                            }
                            // DispatchMeshIndirect (`D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH` == 10)
                            10 => {
                                let Some(ref mesh_dev) = mesh_ext else {
                                    host.profile.skip_kind.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                };
                                let table_handles: Vec<(bool, u32, u64)> =
                                    collect_bound_table_handles(&st, false)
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
                                let mut raw = vec![0u8; total_bytes];
                                if !read_guest_or_uav(*args_addr, raw.as_mut_ptr(), total_bytes) {
                                    host.profile.skip_stage.fetch_add(1, Ordering::Relaxed);
                                    host.profile.drop_indirect.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                let mut tasks: Vec<(u32, u32, u32)> = Vec::new();
                                for i in 0..count as usize {
                                    let base = i * (*stride as usize);
                                    if base + 12 > raw.len() {
                                        break;
                                    }
                                    let gx =
                                        u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
                                    let gy = u32::from_le_bytes(
                                        raw[base + 4..base + 8].try_into().unwrap(),
                                    );
                                    let gz = u32::from_le_bytes(
                                        raw[base + 8..base + 12].try_into().unwrap(),
                                    );
                                    // Unfilled title slots contain `0` or `0xFFFFFFFF`; skip safely.
                                    if gx == 0 || gx > 65535 || gy > 65535 || gz > 65535 {
                                        continue;
                                    }
                                    tasks.push((gx, gy.max(1), gz.max(1)));
                                }
                                if tasks.is_empty() {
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
                                    &tex_map,
                                );
                                for (gx, gy, gz) in tasks {
                                    flight_ops.push(("ind_mesh", cp.shader_hash, gx, gy, gz));
                                    unsafe { mesh_dev.cmd_draw_mesh_tasks(cmd, gx, gy, gz) };
                                    DRAWN_TOTAL.fetch_add(1, Ordering::Relaxed);
                                    host.profile.draws.fetch_add(1, Ordering::Relaxed);
                                }
                                record_known_uav_writes(&mut hazards, &cp);
                            }
                            // DispatchRaysIndirect (9): safe RT-off no-op under `VICTORY_NO_RT=1`.
                            9 => {}
                            other => {
                                static UNK_IND_LOG: AtomicU64 = AtomicU64::new(0);
                                if UNK_IND_LOG.fetch_add(1, Ordering::Relaxed) < 16 {
                                    tracing::warn!(
                                        frame = crate::frame::current(),
                                        kind = other,
                                        stride = *stride,
                                        count,
                                        "[DIAG-DROP-INDIRECT] unhandled indirect kind"
                                    );
                                }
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
        if do_rt_probes {
            for &address in &probe_targets {
                let Some(entry) = tex_map.get_mut(&address) else {
                    continue;
                };
                let Some(gpu) = entry.gpu.as_mut() else {
                    continue;
                };
                let Some(bpp) = super::rt_probe::bytes_per_pixel(gpu.format) else {
                    continue;
                };
                if !gpu.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
                    || gpu.layout == vk::ImageLayout::UNDEFINED
                {
                    continue;
                }
                let full_width = gpu.width.max(1);
                let full_height = gpu.height.max(1);
                let (width, height, x, y) =
                    if u64::from(full_width) * u64::from(full_height) > 1_000_000 {
                        let width = full_width.min(512);
                        let height = full_height.min(512);
                        (
                            width,
                            height,
                            (full_width - width) / 2,
                            (full_height - height) / 2,
                        )
                    } else {
                        (full_width, full_height, 0, 0)
                    };
                let byte_len = width as usize * height as usize * bpp;
                let Ok(buffer) = HostBuffer::new(
                    &host.vk_dev,
                    byte_len as u64,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    true,
                ) else {
                    continue;
                };
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let to_copy = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(gpu.layout)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(gpu.image)
                    .subresource_range(range)];
                unsafe {
                    dev.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_copy),
                    );
                }
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D {
                        x: x as i32,
                        y: y as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })];
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cmd,
                        gpu.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffer.buffer,
                        &region,
                    );
                }
                let back = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(gpu.layout)
                    .image(gpu.image)
                    .subresource_range(range)];
                unsafe {
                    dev.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&back),
                    );
                }
                rt_readbacks.push(RtReadback {
                    address,
                    width,
                    height,
                    format: gpu.format,
                    byte_len,
                    buffer,
                });
            }
        }
    };
    let submit_res = if let Some(slot) = pipelined_slot {
        host.run_oneshot_pipelined(slot, record_submission)
    } else {
        host.run_oneshot(record_submission)
    };
    let signal_val = match submit_res {
        Ok(v) => v,
        Err(e) => {
            static FAULT_LOGGED: AtomicU64 = AtomicU64::new(0);
            if FAULT_LOGGED.fetch_add(1, Ordering::Relaxed) < 4 {
                let tail: Vec<String> = flight_ops
                    .iter()
                    .rev()
                    .take(20)
                    .rev()
                    .map(|(k, h, a, b, c)| format!("{k}:{h:016x}({a},{b},{c})"))
                    .collect();
                tracing::error!(
                    frame = crate::frame::current(),
                    total_ops = flight_ops.len(),
                    error = ?e,
                    last_ops = ?tail,
                    "[B580-GPU-FAULT] command batch failed on Arc B580"
                );
            }
            for probe in rt_readbacks.drain(..) {
                probe.buffer.destroy(&host.vk_dev);
            }
            return Err(e);
        }
    };
    for probe in rt_readbacks {
        if let Some(summary) =
            super::rt_probe::summarize(probe.format, &probe.buffer.as_slice()[..probe.byte_len])
        {
            let denom = summary.sampled.max(1) as f64;
            tracing::info!(
                "[B580-RT-PROBE] pass=pre-present addr={:#x} size={}x{} fmt={:?} nonzero={}/{} max_rgb=({},{},{}) avg_rgb=({:.1},{:.1},{:.1})",
                probe.address,
                probe.width,
                probe.height,
                probe.format,
                summary.nonzero,
                summary.sampled,
                summary.max_rgb[0],
                summary.max_rgb[1],
                summary.max_rgb[2],
                summary.sum_rgb[0] as f64 / denom,
                summary.sum_rgb[1] as f64 / denom,
                summary.sum_rgb[2] as f64 / denom,
            );
        }
        probe.buffer.destroy(&host.vk_dev);
    }
    if pipelined_slot.is_some() && !deferred_writes.is_empty() {
        let wait_started = timing_enabled().then(std::time::Instant::now);
        host.wait_for_timeline_value(signal_val)?;
        if let Some(t) = wait_started {
            host.profile.submit_wait_ns.fetch_add(
                t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
        }
    }
    LAST_SUBMIT_TIMELINE.store(signal_val, Ordering::Release);
    staging.mark_submitted(signal_val);

    drop(staging);
    drop(tex_map);

    for (addr, what, bytes) in deferred_writes {
        if addr != 0 {
            what.write(addr as *mut u8, bytes);
        }
    }
    if let Some(t) = replay_started {
        host.profile.replay_ns.fetch_add(
            t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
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
                vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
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
            note_live_gpu_texture(tex_map, r);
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

    // Vulkan 1.3 dynamic rendering supports attachmentless passes (0 RTVs + 0 DSV,
    // e.g. UAV-only 3D rasterization / virtual texture feedback / voxelization) as
    // long as `renderArea` is non-empty and the pipeline matches `(color=[], depth=None)`.
    if color_atts.is_empty() && depth_att.is_none() {
        if let Some(sc) = st.scissor {
            extent = vk::Extent2D {
                width: (sc.offset.x.max(0) as u32)
                    .saturating_add(sc.extent.width)
                    .clamp(1, 16384),
                height: (sc.offset.y.max(0) as u32)
                    .saturating_add(sc.extent.height)
                    .clamp(1, 16384),
            };
        } else if let Some(vp) = st.viewport {
            extent = vk::Extent2D {
                width: (vp.x.max(0.0) + vp.width.abs()).ceil().clamp(1.0, 16384.0) as u32,
                height: (vp.y.max(0.0).max(vp.height.abs()))
                    .ceil()
                    .clamp(1.0, 16384.0) as u32,
            };
        }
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
        assert_eq!(
            marker, 0xB580_CAFE,
            "bottom-of-pipe DeferredWrite must flush"
        );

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
            let completed = unsafe {
                host.vk_dev
                    .device
                    .get_semaphore_counter_value(host.timeline)
            }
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
                        false,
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
        let completed = unsafe {
            host.vk_dev
                .device
                .get_semaphore_counter_value(host.timeline)
        }
        .unwrap_or(0);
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

    #[test]
    fn bink2_aliased_memfd_r8_unorm_planes_refresh_on_frame_update() {
        use std::ffi::CString;

        let host = super::super::host().expect("native VulkanHost on Arc B580");
        let w = 64u32;
        let h = 64u32;
        let dxgi = 61u32; // DXGI_FORMAT_R8_UNORM (Bink2 Y / Cb / Cr video planes)
        let map_len = 0x2_0000usize; // 128 KiB (2 console pages)

        // Simulate `xmem_linux` physical-page aliasing via `memfd_create` + two MAP_SHARED views:
        // Bink2 writes into `va_write`, while the D3D12 placed texture points at `va_tex`
        // (so `mprotect(PROT_READ)` on `va_tex` never faults on writes through `va_write`).
        let name = CString::new("bink2_alias_test").unwrap();
        let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0, "memfd_create");
        assert_eq!(unsafe { libc::ftruncate(fd, map_len as libc::off_t) }, 0);

        let va_write = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        let va_tex = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        assert_ne!(va_write, libc::MAP_FAILED);
        assert_ne!(va_tex, libc::MAP_FAILED);
        assert_ne!(va_write, va_tex);

        let fake_res = 0xDEADBEEF_0022usize as This;
        register_texture(
            fake_res,
            TextureMeta {
                width: w,
                height: h,
                array_layers: 1,
                mip_levels: 1,
                dxgi_format: dxgi,
                flags: 0,
                cpu_ptr: va_tex as usize,
                tile_layout: None,
                tiled_bytes: (w * h) as usize,
            },
        );

        let read_pixel_32_32 = |old_layout: vk::ImageLayout| -> u8 {
            let (img, _, _, _, _) = frontbuffer_info(fake_res).expect("in VRAM");
            let rb = HostBuffer::new(&host.vk_dev, 4096, vk::BufferUsageFlags::TRANSFER_DST, true)
                .unwrap();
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
                    .image_offset(vk::Offset3D { x: 32, y: 32, z: 0 })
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
                let restore = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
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
                    &vk::DependencyInfo::default().image_memory_barriers(&restore),
                );
            })
            .unwrap();
            let px = rb.as_slice()[0];
            rb.destroy(&host.vk_dev);
            px
        };

        // Frame 1: write Y=16 through `va_write` and sync via `va_tex`.
        unsafe { std::ptr::write_bytes(va_write.cast::<u8>(), 16, (w * h) as usize) };
        {
            let mut tex_map = VK_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
            let mut staging = host.staging.lock().unwrap_or_else(|e| e.into_inner());
            let completed = unsafe {
                host.vk_dev
                    .device
                    .get_semaphore_counter_value(host.timeline)
            }
            .unwrap_or(0);
            staging
                .begin_frame(&host.vk_dev, host.timeline, completed)
                .unwrap();
            let sig = host
                .run_oneshot(|cmd| {
                    assert!(
                        sync_texture_from_cpu_ptr(
                            host,
                            cmd,
                            &mut staging,
                            &mut tex_map,
                            fake_res as usize,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            true,
                        )
                        .is_some()
                    );
                })
                .unwrap();
            staging.mark_submitted(sig);
        }
        assert_eq!(
            read_pixel_32_32(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            16,
            "Frame 1 Y plane must upload to Arc B580 VRAM"
        );

        // Frame 2: mutate memory ONLY through `va_write` (bypassing mprotect on `va_tex`)!
        let uploads_before = host.profile.tex_uploads.load(Ordering::Relaxed);
        unsafe { std::ptr::write_bytes(va_write.cast::<u8>(), 212, (w * h) as usize) };
        {
            let mut tex_map = VK_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
            let mut staging = host.staging.lock().unwrap_or_else(|e| e.into_inner());
            let completed = unsafe {
                host.vk_dev
                    .device
                    .get_semaphore_counter_value(host.timeline)
            }
            .unwrap_or(0);
            staging
                .begin_frame(&host.vk_dev, host.timeline, completed)
                .unwrap();
            let sig = host
                .run_oneshot(|cmd| {
                    assert!(
                        sync_texture_from_cpu_ptr(
                            host,
                            cmd,
                            &mut staging,
                            &mut tex_map,
                            fake_res as usize,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            true,
                        )
                        .is_some()
                    );
                })
                .unwrap();
            staging.mark_submitted(sig);
        }
        assert!(
            host.profile.tex_uploads.load(Ordering::Relaxed) > uploads_before,
            "content fingerprint must detect memfd-aliased Bink2 plane update"
        );
        assert_eq!(
            read_pixel_32_32(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            212,
            "Frame 2 Y plane must refresh in Arc B580 VRAM (no stale green frame)"
        );

        unregister_texture(fake_res);
        unsafe {
            libc::munmap(va_tex, map_len);
            libc::munmap(va_write, map_len);
            libc::close(fd);
        }
    }
}
