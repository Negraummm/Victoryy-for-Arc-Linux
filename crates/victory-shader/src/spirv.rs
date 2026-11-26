//! Native Linux DXIL -> Vulkan SPIR-V translation using standalone native ELF64
//! `libdxil-spirv-c-shared.so` (full SM 6.6: `ResourceDescriptorHeap[]`,
//! `SamplerDescriptorHeap[]`, `createHandleFromBinding`, `annotateHandle`,
//! `ms_6_6` mesh shaders — MIT license, zero Wine/Proton!), with Arch Linux's
//! `libvkd3d-shader.so.1` kept as secondary fallback for SM 6.0-6.5 shaders.
//!
//! Takes the Intel Arc B580-tuned DXIL emitted by `victory-shader`
//! (WaveSize <= 32, No-FP64 when `!host_doubles()`, No-RT stub for `image_bvh*`),
//! translates it in-process to Vulkan 1.3 SPIR-V (`Vec<u32>`), verifies B580
//! invariants (no `OpCapability Float64` when disabled), and optionally runs
//! `spirv-val` for offline validation / tests.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use libloading::Library;

use crate::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES,
    USER_DATA_SPACE, host_doubles,
};
use crate::HwStage;

/// SPIR-V magic number (`SpvMagicNumber`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_CAPABILITY: u16 = 17;
const CAP_FLOAT64: u32 = 10;

// ---------------------------------------------------------------------------
// Shared Vulkan 1.3 Bindless Descriptor Contract (1:1 with `victory-gpu/vulkan`)
// ---------------------------------------------------------------------------

/// Total push-constant window shared by all stages (64 dwords = 256 bytes,
/// matching Intel Arc B580's `maxPushConstantsSize = 256`).
pub const PUSH_CONSTANT_WORDS: u32 = 64;
pub const PUSH_CONSTANT_BYTES: u32 = PUSH_CONSTANT_WORDS * 4;
/// Push-constant word offset for VS / MS / GS / CS user data (`0..32` or `0..64` for CS).
pub const PUSH_OFFSET_WORDS_MAIN: u32 = 0;
/// Push-constant word offset for PS user data (`32..64`, bytes `128..256`).
pub const PUSH_OFFSET_WORDS_PIXEL: u32 = 32;

/// Set 0: root CBVs (`0..32`), root SRVs (`32..64`), root UAVs (`64..96`),
/// plus `SLOT_STRIDES` (`96`), `SLOT_MEMORY` (`97`), `SLOT_FAULTS` (`98`).
pub const SET_ROOT: u32 = 0;
pub const ROOT_CBV_BASE: u32 = 0;
pub const ROOT_SRV_BASE: u32 = 32;
pub const ROOT_UAV_BASE: u32 = 64;
pub const ROOT_BINDING_STRIDES: u32 = 96;
pub const ROOT_BINDING_MEMORY: u32 = 97;
pub const ROOT_BINDING_FAULTS: u32 = 98;
pub const SET_ROOT_BINDING_COUNT: u32 = 99;

/// Set 1: per-stage immediate static samplers (`0..32` VS/MS/CS, `32..64` PS).
pub const SET_SAMPLERS: u32 = 1;
pub const SAMPLER_MAIN_BASE: u32 = 0;
pub const SAMPLER_PIXEL_BASE: u32 = 32;
pub const SET_SAMPLERS_COUNT: u32 = 64;

/// Set 2: SM 6.6 `ResourceDescriptorHeap[]` & `SamplerDescriptorHeap[]` bindless arrays.
pub const SET_BINDLESS: u32 = 2;
pub const BINDLESS_SAMPLED_IMAGES: u32 = 0;
pub const BINDLESS_SRV_BUFFERS: u32 = 1;
pub const BINDLESS_STORAGE_IMAGES: u32 = 2;
pub const BINDLESS_UAV_BUFFERS: u32 = 3;
pub const BINDLESS_SRV_TEXEL_BUFFERS: u32 = 4;
pub const BINDLESS_UAV_TEXEL_BUFFERS: u32 = 5;
pub const BINDLESS_SAMPLERS: u32 = 6;
pub const BINDLESS_CBV_BUFFERS: u32 = 7;

/// Maps a `ROOT_CBV_SPACE` SRV register index (`t<i>`) to its Set 0 binding.
pub const fn root_srv_binding(slot: u32) -> u32 {
    if slot == SLOT_STRIDES as u32 {
        ROOT_BINDING_STRIDES
    } else if slot == SLOT_MEMORY as u32 {
        ROOT_BINDING_MEMORY
    } else {
        ROOT_SRV_BASE + (slot & 31)
    }
}

/// Maps a `ROOT_CBV_SPACE` UAV register index (`u<i>`) to its Set 0 binding.
pub const fn root_uav_binding(slot: u32) -> u32 {
    if slot == SLOT_FAULTS as u32 {
        ROOT_BINDING_FAULTS
    } else {
        ROOT_UAV_BASE + (slot & 31)
    }
}

/// Maps a `ROOT_CBV_SPACE` CBV register index (`b<i>`) to its Set 0 binding.
pub const fn root_cbv_binding(slot: u32) -> u32 {
    ROOT_CBV_BASE + (slot & 31)
}

/// Maps a `SAMPLER_SPACE` static sampler index (`s<i>`) for `stage` to Set 1.
pub const fn static_sampler_binding(stage: HwStage, index: u32) -> u32 {
    let base = if matches!(stage, HwStage::Ps) {
        SAMPLER_PIXEL_BASE
    } else {
        SAMPLER_MAIN_BASE
    };
    base + (index & 31)
}

/// Maps `stage` to its push-constant word offset (`0` for VS/MS/CS, `32` for PS).
pub const fn stage_push_offset_words(stage: HwStage) -> u32 {
    if matches!(stage, HwStage::Ps) {
        PUSH_OFFSET_WORDS_PIXEL
    } else {
        PUSH_OFFSET_WORDS_MAIN
    }
}

// ---------------------------------------------------------------------------
// Primary Backend: Native Linux `libdxil-spirv-c-shared.so` (SM 6.6 + Mesh)
// ---------------------------------------------------------------------------

type DxilSpvBool = u8;
const DXIL_SPV_FALSE: DxilSpvBool = 0;
const DXIL_SPV_TRUE: DxilSpvBool = 1;
const DXIL_SPV_SUCCESS: c_int = 0;

const DXIL_SPV_RESOURCE_KIND_TEXTURE_1D: c_uint = 1;
const DXIL_SPV_RESOURCE_KIND_TEXTURE_CUBE_ARRAY: c_uint = 9;
const DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER: c_uint = 10;
const DXIL_SPV_RESOURCE_KIND_RAW_BUFFER: c_uint = 11;
const DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER: c_uint = 12;
const DXIL_SPV_RESOURCE_KIND_TBUFFER: c_uint = 15;
const DXIL_SPV_RESOURCE_KIND_FEEDBACK_TEXTURE_2D: c_uint = 17;
const DXIL_SPV_RESOURCE_KIND_FEEDBACK_TEXTURE_2D_ARRAY: c_uint = 18;

const DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY: c_uint = 0;
const DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO: c_uint = 1;

const DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER: c_uint = 1;
const DXIL_SPV_OPTION_BINDLESS_CBV_SSBO_EMULATION: c_uint = 6;
const DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER: c_uint = 7;
const DXIL_SPV_OPTION_SSBO_ALIGNMENT: c_uint = 9;
const DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT: c_uint = 10;
const DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT: c_uint = 20;
const DXIL_SPV_OPTION_BARYCENTRIC_KHR: c_uint = 21;
const DXIL_SPV_OPTION_FORCE_SUBGROUP_SIZE: c_uint = 25;
const DXIL_SPV_OPTION_DENORM_PRESERVE_SUPPORT: c_uint = 26;
const DXIL_SPV_OPTION_DEAD_CODE_ELIMINATE: c_uint = 29;
const DXIL_SPV_OPTION_SUBGROUP_PROPERTIES: c_uint = 34;

#[repr(C)]
#[derive(Clone, Copy)]
struct DxilSpvD3dBinding {
    stage: c_uint,
    kind: c_uint,
    resource_index: c_uint,
    register_space: c_uint,
    register_index: c_uint,
    range_size: c_uint,
    alignment: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DxilSpvBindlessInfo {
    heap_root_offset: c_uint,
    use_heap: DxilSpvBool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DxilSpvVulkanBinding {
    set: c_uint,
    binding: c_uint,
    root_constant_index: c_uint,
    bindless: DxilSpvBindlessInfo,
    descriptor_type: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DxilSpvUavD3dBinding {
    d3d_binding: DxilSpvD3dBinding,
    has_counter: DxilSpvBool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DxilSpvSrvVulkanBinding {
    buffer_binding: DxilSpvVulkanBinding,
    offset_binding: DxilSpvVulkanBinding,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DxilSpvUavVulkanBinding {
    buffer_binding: DxilSpvVulkanBinding,
    counter_binding: DxilSpvVulkanBinding,
    offset_binding: DxilSpvVulkanBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
union DxilSpvCbvVulkanUnion {
    uniform_binding: DxilSpvVulkanBinding,
    push_constant_offset_in_words: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DxilSpvCbvVulkanBinding {
    vulkan: DxilSpvCbvVulkanUnion,
    push_constant: DxilSpvBool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DxilSpvD3dVertexInput {
    semantic: *const c_char,
    semantic_index: c_uint,
    start_row: c_uint,
    rows: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DxilSpvVulkanVertexInput {
    location: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DxilSpvCompiledSpirv {
    data: *const c_void,
    size: usize,
}

#[repr(C)]
struct DxilSpvOptionBase {
    ty: c_uint,
}

#[repr(C)]
struct DxilSpvOptionBool {
    base: DxilSpvOptionBase,
    val: DxilSpvBool,
}

#[repr(C)]
struct DxilSpvOptionBool2 {
    base: DxilSpvOptionBase,
    a: DxilSpvBool,
    b: DxilSpvBool,
}

#[repr(C)]
struct DxilSpvOptionU32 {
    base: DxilSpvOptionBase,
    val: c_uint,
}

#[repr(C)]
struct DxilSpvOptionU32Bool {
    base: DxilSpvOptionBase,
    val: c_uint,
    flag: DxilSpvBool,
}

#[repr(C)]
struct DxilSpvOptionU32x2 {
    base: DxilSpvOptionBase,
    a: c_uint,
    b: c_uint,
}

type DxilSpvParsedBlob = *mut c_void;
type DxilSpvConverter = *mut c_void;

type LogCb = unsafe extern "C" fn(*mut c_void, c_uint, *const c_char);
type SrvRemapperCb =
    unsafe extern "C" fn(*mut c_void, *const DxilSpvD3dBinding, *mut DxilSpvSrvVulkanBinding) -> DxilSpvBool;
type SamplerRemapperCb =
    unsafe extern "C" fn(*mut c_void, *const DxilSpvD3dBinding, *mut DxilSpvVulkanBinding) -> DxilSpvBool;
type UavRemapperCb =
    unsafe extern "C" fn(*mut c_void, *const DxilSpvUavD3dBinding, *mut DxilSpvUavVulkanBinding) -> DxilSpvBool;
type CbvRemapperCb =
    unsafe extern "C" fn(*mut c_void, *const DxilSpvD3dBinding, *mut DxilSpvCbvVulkanBinding) -> DxilSpvBool;
type VertexInputRemapperCb =
    unsafe extern "C" fn(*mut c_void, *const DxilSpvD3dVertexInput, *mut DxilSpvVulkanVertexInput) -> DxilSpvBool;

struct DxilSpirvLib {
    _lib: Library,
    get_version: unsafe extern "C" fn(*mut c_uint, *mut c_uint, *mut c_uint),
    parse_dxil_blob: unsafe extern "C" fn(*const c_void, usize, *mut DxilSpvParsedBlob) -> c_int,
    parsed_blob_free: unsafe extern "C" fn(DxilSpvParsedBlob),
    create_converter: unsafe extern "C" fn(DxilSpvParsedBlob, *mut DxilSpvConverter) -> c_int,
    converter_free: unsafe extern "C" fn(DxilSpvConverter),
    set_thread_log_cb: unsafe extern "C" fn(Option<LogCb>, *mut c_void),
    set_srv_remapper: unsafe extern "C" fn(DxilSpvConverter, SrvRemapperCb, *mut c_void),
    set_sampler_remapper: unsafe extern "C" fn(DxilSpvConverter, SamplerRemapperCb, *mut c_void),
    set_uav_remapper: unsafe extern "C" fn(DxilSpvConverter, UavRemapperCb, *mut c_void),
    set_cbv_remapper: unsafe extern "C" fn(DxilSpvConverter, CbvRemapperCb, *mut c_void),
    set_vertex_input_remapper:
        unsafe extern "C" fn(DxilSpvConverter, VertexInputRemapperCb, *mut c_void),
    set_root_constant_word_count: unsafe extern "C" fn(DxilSpvConverter, c_uint),
    add_option: unsafe extern "C" fn(DxilSpvConverter, *const DxilSpvOptionBase) -> c_int,
    run: unsafe extern "C" fn(DxilSpvConverter) -> c_int,
    get_compiled_spirv:
        unsafe extern "C" fn(DxilSpvConverter, *mut DxilSpvCompiledSpirv) -> c_int,
    uses_subgroup_size: unsafe extern "C" fn(DxilSpvConverter) -> DxilSpvBool,
    get_compute_workgroup_dimensions:
        unsafe extern "C" fn(DxilSpvConverter, *mut c_uint, *mut c_uint, *mut c_uint) -> c_int,
    get_compute_required_wave_size:
        unsafe extern "C" fn(DxilSpvConverter, *mut c_uint) -> c_int,
}

// SAFETY: `dxil-spirv` C API converters are independent per-call instances and thread-safe.
unsafe impl Send for DxilSpirvLib {}
unsafe impl Sync for DxilSpirvLib {}

static DXIL_SPIRV: OnceLock<Result<DxilSpirvLib, String>> = OnceLock::new();

fn dxil_spirv_lib() -> Result<&'static DxilSpirvLib, String> {
    DXIL_SPIRV
        .get_or_init(|| {
            let mut candidates: Vec<PathBuf> = Vec::new();
            if let Some(p) = std::env::var_os("VICTORY_DXIL_SPIRV") {
                candidates.push(PathBuf::from(p));
            }
            candidates.push(PathBuf::from("libdxil-spirv-c-shared.so"));
            if let Some(home) = std::env::var_os("HOME") {
                candidates.push(PathBuf::from(home).join(".local/lib/libdxil-spirv-c-shared.so"));
            }
            candidates.push(PathBuf::from("/usr/local/lib/libdxil-spirv-c-shared.so"));
            candidates.push(PathBuf::from("/usr/lib/libdxil-spirv-c-shared.so"));

            let mut last_err = String::new();
            for cand in &candidates {
                // SAFETY: loading native Linux `libdxil-spirv-c-shared.so`.
                match unsafe { Library::new(cand) } {
                    Ok(lib) => unsafe {
                        macro_rules! sym {
                            ($name:literal) => {
                                *lib.get($name).map_err(|e| {
                                    format!("{}: {e}", String::from_utf8_lossy($name))
                                })?
                            };
                        }
                        let api = DxilSpirvLib {
                            get_version: sym!(b"dxil_spv_get_version\0"),
                            parse_dxil_blob: sym!(b"dxil_spv_parse_dxil_blob\0"),
                            parsed_blob_free: sym!(b"dxil_spv_parsed_blob_free\0"),
                            create_converter: sym!(b"dxil_spv_create_converter\0"),
                            converter_free: sym!(b"dxil_spv_converter_free\0"),
                            set_thread_log_cb: sym!(b"dxil_spv_set_thread_log_callback\0"),
                            set_srv_remapper: sym!(b"dxil_spv_converter_set_srv_remapper\0"),
                            set_sampler_remapper: sym!(b"dxil_spv_converter_set_sampler_remapper\0"),
                            set_uav_remapper: sym!(b"dxil_spv_converter_set_uav_remapper\0"),
                            set_cbv_remapper: sym!(b"dxil_spv_converter_set_cbv_remapper\0"),
                            set_vertex_input_remapper: sym!(
                                b"dxil_spv_converter_set_vertex_input_remapper\0"
                            ),
                            set_root_constant_word_count: sym!(
                                b"dxil_spv_converter_set_root_constant_word_count\0"
                            ),
                            add_option: sym!(b"dxil_spv_converter_add_option\0"),
                            run: sym!(b"dxil_spv_converter_run\0"),
                            get_compiled_spirv: sym!(b"dxil_spv_converter_get_compiled_spirv\0"),
                            uses_subgroup_size: sym!(b"dxil_spv_converter_uses_subgroup_size\0"),
                            get_compute_workgroup_dimensions: sym!(
                                b"dxil_spv_converter_get_compute_workgroup_dimensions\0"
                            ),
                            get_compute_required_wave_size: sym!(
                                b"dxil_spv_converter_get_compute_required_wave_size\0"
                            ),
                            _lib: lib,
                        };
                        let (mut maj, mut min, mut pat) = (0u32, 0u32, 0u32);
                        (api.get_version)(&mut maj, &mut min, &mut pat);
                        let _ = (maj, min, pat);
                        return Ok(api);
                    },
                    Err(e) => last_err = format!("{}: {e}", cand.display()),
                }
            }
            Err(format!("cannot load libdxil-spirv-c-shared.so: {last_err}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

struct RemapCtx<'a> {
    stage: HwStage,
    push_offset_words: u32,
    vertex_inputs: &'a [(&'a str, u32, u32)],
}

fn is_global_heap(b: &DxilSpvD3dBinding) -> bool {
    b.register_index == u32::MAX && b.register_space == u32::MAX && b.range_size == u32::MAX
}

fn is_texture_kind(kind: c_uint) -> bool {
    (DXIL_SPV_RESOURCE_KIND_TEXTURE_1D..=DXIL_SPV_RESOURCE_KIND_TEXTURE_CUBE_ARRAY).contains(&kind)
        || kind == DXIL_SPV_RESOURCE_KIND_FEEDBACK_TEXTURE_2D
        || kind == DXIL_SPV_RESOURCE_KIND_FEEDBACK_TEXTURE_2D_ARRAY
}

fn is_typed_buffer_kind(kind: c_uint) -> bool {
    kind == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER || kind == DXIL_SPV_RESOURCE_KIND_TBUFFER
}

unsafe extern "C" fn dxil_spv_remap_srv(
    _userdata: *mut c_void,
    binding: *const DxilSpvD3dBinding,
    vk_binding: *mut DxilSpvSrvVulkanBinding,
) -> DxilSpvBool {
    let b = unsafe { &*binding };
    let out = unsafe { &mut *vk_binding };
    *out = DxilSpvSrvVulkanBinding::default();

    if is_global_heap(b) {
        out.buffer_binding.bindless.use_heap = DXIL_SPV_TRUE;
        out.buffer_binding.set = SET_BINDLESS;
        if is_texture_kind(b.kind) {
            out.buffer_binding.binding = BINDLESS_SAMPLED_IMAGES;
            out.buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
        } else if is_typed_buffer_kind(b.kind) {
            out.buffer_binding.binding = BINDLESS_SRV_TEXEL_BUFFERS;
            out.buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
        } else {
            out.buffer_binding.binding = BINDLESS_SRV_BUFFERS;
            out.buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
    } else if b.register_space == ROOT_CBV_SPACE {
        out.buffer_binding.bindless.use_heap = DXIL_SPV_FALSE;
        out.buffer_binding.set = SET_ROOT;
        out.buffer_binding.binding = root_srv_binding(b.register_index);
        out.buffer_binding.descriptor_type = if matches!(
            b.kind,
            DXIL_SPV_RESOURCE_KIND_RAW_BUFFER | DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER
        ) {
            DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO
        } else {
            DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY
        };
    } else {
        out.buffer_binding.bindless.use_heap = DXIL_SPV_FALSE;
        out.buffer_binding.set = SET_ROOT;
        out.buffer_binding.binding = root_srv_binding(b.register_index);
        out.buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn dxil_spv_remap_uav(
    _userdata: *mut c_void,
    binding: *const DxilSpvUavD3dBinding,
    vk_binding: *mut DxilSpvUavVulkanBinding,
) -> DxilSpvBool {
    let ub = unsafe { &*binding };
    let b = &ub.d3d_binding;
    let out = unsafe { &mut *vk_binding };
    *out = DxilSpvUavVulkanBinding::default();

    if is_global_heap(b) {
        out.buffer_binding.bindless.use_heap = DXIL_SPV_TRUE;
        out.buffer_binding.set = SET_BINDLESS;
        if is_texture_kind(b.kind) {
            out.buffer_binding.binding = BINDLESS_STORAGE_IMAGES;
            out.buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
        } else if is_typed_buffer_kind(b.kind) {
            out.buffer_binding.binding = BINDLESS_UAV_TEXEL_BUFFERS;
            out.buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
        } else {
            out.buffer_binding.binding = BINDLESS_UAV_BUFFERS;
            out.buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
        if ub.has_counter != 0 {
            out.counter_binding.bindless.use_heap = DXIL_SPV_TRUE;
            out.counter_binding.set = SET_BINDLESS;
            out.counter_binding.binding = BINDLESS_UAV_BUFFERS;
            out.counter_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
    } else {
        out.buffer_binding.bindless.use_heap = DXIL_SPV_FALSE;
        out.buffer_binding.set = SET_ROOT;
        out.buffer_binding.binding = root_uav_binding(b.register_index);
        out.buffer_binding.descriptor_type = if matches!(
            b.kind,
            DXIL_SPV_RESOURCE_KIND_RAW_BUFFER | DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER
        ) {
            DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO
        } else {
            DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY
        };
        if ub.has_counter != 0 {
            out.counter_binding.bindless.use_heap = DXIL_SPV_FALSE;
            out.counter_binding.set = SET_ROOT;
            out.counter_binding.binding = ROOT_BINDING_FAULTS;
            out.counter_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn dxil_spv_remap_cbv(
    userdata: *mut c_void,
    binding: *const DxilSpvD3dBinding,
    vk_binding: *mut DxilSpvCbvVulkanBinding,
) -> DxilSpvBool {
    let ctx = unsafe { &*userdata.cast::<RemapCtx>() };
    let b = unsafe { &*binding };
    let out = unsafe { &mut *vk_binding };

    if b.register_space == USER_DATA_SPACE && b.register_index == 0 && !is_global_heap(b) {
        out.push_constant = DXIL_SPV_TRUE;
        out.vulkan.push_constant_offset_in_words = ctx.push_offset_words;
    } else if is_global_heap(b) {
        out.push_constant = DXIL_SPV_FALSE;
        out.vulkan.uniform_binding = DxilSpvVulkanBinding {
            set: SET_BINDLESS,
            binding: BINDLESS_CBV_BUFFERS,
            root_constant_index: 0,
            bindless: DxilSpvBindlessInfo {
                heap_root_offset: 0,
                use_heap: DXIL_SPV_TRUE,
            },
            descriptor_type: DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO,
        };
    } else {
        out.push_constant = DXIL_SPV_FALSE;
        out.vulkan.uniform_binding = DxilSpvVulkanBinding {
            set: SET_ROOT,
            binding: root_cbv_binding(b.register_index),
            root_constant_index: 0,
            bindless: DxilSpvBindlessInfo {
                heap_root_offset: 0,
                use_heap: DXIL_SPV_FALSE,
            },
            descriptor_type: DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY,
        };
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn dxil_spv_remap_sampler(
    userdata: *mut c_void,
    binding: *const DxilSpvD3dBinding,
    vk_binding: *mut DxilSpvVulkanBinding,
) -> DxilSpvBool {
    let ctx = unsafe { &*userdata.cast::<RemapCtx>() };
    let b = unsafe { &*binding };
    let out = unsafe { &mut *vk_binding };
    *out = DxilSpvVulkanBinding::default();

    if is_global_heap(b) {
        out.bindless.use_heap = DXIL_SPV_TRUE;
        out.set = SET_BINDLESS;
        out.binding = BINDLESS_SAMPLERS;
    } else {
        out.bindless.use_heap = DXIL_SPV_FALSE;
        out.set = SET_SAMPLERS;
        out.binding = static_sampler_binding(ctx.stage, b.register_index);
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn dxil_spv_remap_vertex_input(
    userdata: *mut c_void,
    d3d_input: *const DxilSpvD3dVertexInput,
    vk_input: *mut DxilSpvVulkanVertexInput,
) -> DxilSpvBool {
    let ctx = unsafe { &*userdata.cast::<RemapCtx<'_>>() };
    let inp = unsafe { &*d3d_input };
    let mut loc = inp.start_row;
    if !ctx.vertex_inputs.is_empty() && !inp.semantic.is_null() {
        let sem = unsafe { CStr::from_ptr(inp.semantic) }.to_string_lossy();
        if let Some(&(_, _, mapped_loc)) = ctx
            .vertex_inputs
            .iter()
            .find(|&&(s, idx, _)| idx == inp.semantic_index && s.eq_ignore_ascii_case(&sem))
        {
            loc = mapped_loc;
        }
    }
    unsafe {
        (*vk_input).location = loc;
    }
    DXIL_SPV_TRUE
}

thread_local! {
    static DXIL_SPV_LOG_BUF: RefCell<String> = const { RefCell::new(String::new()) };
}

unsafe extern "C" fn dxil_spv_log_capture(
    _userdata: *mut c_void,
    level: c_uint,
    msg: *const c_char,
) {
    if level < 1 || msg.is_null() {
        return;
    }
    let s = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
    DXIL_SPV_LOG_BUF.with(|buf| {
        let mut b = buf.borrow_mut();
        if b.len() < 2048 {
            if !b.is_empty() {
                b.push_str(" | ");
            }
            b.push_str(s.trim());
        }
    });
}

fn compile_with_dxil_spirv(
    api: &DxilSpirvLib,
    shader: &HostShader,
    vertex_inputs: &[(&str, u32, u32)],
) -> Result<SpirvModule, String> {
    DXIL_SPV_LOG_BUF.with(|b| b.borrow_mut().clear());
    unsafe { (api.set_thread_log_cb)(Some(dxil_spv_log_capture), null_mut()) };

    let mut blob: DxilSpvParsedBlob = null_mut();
    let rc = unsafe {
        (api.parse_dxil_blob)(shader.dxil.as_ptr().cast(), shader.dxil.len(), &mut blob)
    };
    if rc != DXIL_SPV_SUCCESS || blob.is_null() {
        let log = DXIL_SPV_LOG_BUF.with(|b| b.borrow().clone());
        return Err(format!("dxil_spv_parse_dxil_blob rc={rc}: {log}"));
    }

    let mut converter: DxilSpvConverter = null_mut();
    let rc = unsafe { (api.create_converter)(blob, &mut converter) };
    if rc != DXIL_SPV_SUCCESS || converter.is_null() {
        unsafe { (api.parsed_blob_free)(blob) };
        let log = DXIL_SPV_LOG_BUF.with(|b| b.borrow().clone());
        return Err(format!("dxil_spv_create_converter rc={rc}: {log}"));
    }

    // For graphics stages, VS/MS use words 0..32 (128B) and PS uses words 32..64 (128B),
    // unless PS needs >32 dwords (rare), in which case it falls back to offset 0.
    let push_offset_words = if shader.stage == HwStage::Ps && shader.user_data_dwords() <= 32 {
        PUSH_OFFSET_WORDS_PIXEL
    } else {
        PUSH_OFFSET_WORDS_MAIN
    };
    let mut ctx = RemapCtx {
        stage: shader.stage,
        push_offset_words,
        vertex_inputs,
    };
    let ctx_ptr = (&raw mut ctx).cast::<c_void>();

    unsafe {
        (api.set_srv_remapper)(converter, dxil_spv_remap_srv, ctx_ptr);
        (api.set_uav_remapper)(converter, dxil_spv_remap_uav, ctx_ptr);
        (api.set_cbv_remapper)(converter, dxil_spv_remap_cbv, ctx_ptr);
        (api.set_sampler_remapper)(converter, dxil_spv_remap_sampler, ctx_ptr);
        (api.set_vertex_input_remapper)(converter, dxil_spv_remap_vertex_input, ctx_ptr);
        (api.set_root_constant_word_count)(converter, PUSH_CONSTANT_WORDS);

        let opt_demote = DxilSpvOptionBool {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER,
            },
            val: DXIL_SPV_TRUE,
        };
        (api.add_option)(converter, &opt_demote.base);

        let opt_cbv_ssbo = DxilSpvOptionBool {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_BINDLESS_CBV_SSBO_EMULATION,
            },
            val: DXIL_SPV_TRUE,
        };
        (api.add_option)(converter, &opt_cbv_ssbo.base);

        let opt_phys = DxilSpvOptionBool {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER,
            },
            val: DXIL_SPV_FALSE,
        };
        (api.add_option)(converter, &opt_phys.base);

        let opt_align = DxilSpvOptionU32 {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_SSBO_ALIGNMENT,
            },
            val: 4,
        };
        (api.add_option)(converter, &opt_align.base);

        let opt_typed_uav = DxilSpvOptionBool {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT,
            },
            val: DXIL_SPV_TRUE,
        };
        (api.add_option)(converter, &opt_typed_uav.base);

        let opt_scalar = DxilSpvOptionBool2 {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT,
            },
            a: DXIL_SPV_TRUE,
            b: DXIL_SPV_TRUE,
        };
        (api.add_option)(converter, &opt_scalar.base);

        let opt_bary = DxilSpvOptionBool {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_BARYCENTRIC_KHR,
            },
            val: DXIL_SPV_TRUE,
        };
        (api.add_option)(converter, &opt_bary.base);

        let opt_denorm = DxilSpvOptionBool2 {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_DENORM_PRESERVE_SUPPORT,
            },
            a: DXIL_SPV_TRUE,
            b: if host_doubles() {
                DXIL_SPV_TRUE
            } else {
                DXIL_SPV_FALSE
            },
        };
        (api.add_option)(converter, &opt_denorm.base);

        let opt_dce = DxilSpvOptionBool {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_DEAD_CODE_ELIMINATE,
            },
            val: DXIL_SPV_TRUE,
        };
        (api.add_option)(converter, &opt_dce.base);

        // Intel Arc B580 (Xe2-HPG): native subgroup range is SIMD16..SIMD32.
        let opt_sg = DxilSpvOptionU32x2 {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_SUBGROUP_PROPERTIES,
            },
            a: 16,
            b: 32,
        };
        (api.add_option)(converter, &opt_sg.base);

        if shader.stage == HwStage::Cs {
            let opt_force_sg = DxilSpvOptionU32Bool {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_FORCE_SUBGROUP_SIZE,
                },
                val: 32,
                flag: DXIL_SPV_TRUE,
            };
            (api.add_option)(converter, &opt_force_sg.base);
        }
    }

    let rc = unsafe { (api.run)(converter) };
    if rc != DXIL_SPV_SUCCESS {
        unsafe {
            (api.converter_free)(converter);
            (api.parsed_blob_free)(blob);
        }
        let log = DXIL_SPV_LOG_BUF.with(|b| b.borrow().clone());
        return Err(format!("dxil_spv_converter_run rc={rc}: {log}"));
    }

    let mut compiled = DxilSpvCompiledSpirv::default();
    let rc = unsafe { (api.get_compiled_spirv)(converter, &mut compiled) };
    let uses_subgroup_size = unsafe { (api.uses_subgroup_size)(converter) } != 0;
    let mut req_wave = 0u32;
    let mut wg = [0u32; 3];
    if shader.stage == HwStage::Cs {
        let _ = unsafe { (api.get_compute_required_wave_size)(converter, &mut req_wave) };
        let _ = unsafe {
            (api.get_compute_workgroup_dimensions)(converter, &mut wg[0], &mut wg[1], &mut wg[2])
        };
    }

    if rc != DXIL_SPV_SUCCESS
        || compiled.data.is_null()
        || compiled.size < 20
        || !compiled.size.is_multiple_of(4)
    {
        unsafe {
            (api.converter_free)(converter);
            (api.parsed_blob_free)(blob);
        }
        let log = DXIL_SPV_LOG_BUF.with(|b| b.borrow().clone());
        return Err(format!("dxil_spv_converter_get_compiled_spirv rc={rc}: {log}"));
    }

    // SAFETY: valid SPIR-V byte buffer owned by `converter` until `converter_free`.
    let bytes = unsafe { std::slice::from_raw_parts(compiled.data.cast::<u8>(), compiled.size) };
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    unsafe {
        (api.converter_free)(converter);
        (api.parsed_blob_free)(blob);
    }

    verify_spirv_b580_invariants(&words)?;

    let wave_size = if shader.stage == HwStage::Cs {
        if req_wave > 0 {
            Some(req_wave.clamp(16, 32))
        } else {
            Some(32)
        }
    } else {
        None
    };

    Ok(SpirvModule {
        words,
        stage: shader.stage,
        wave_size,
        uses_subgroup_size,
        workgroup_size: wg,
        push_offset_words,
        entry_point: "main",
    })
}

// ---------------------------------------------------------------------------
// Fallback Backend: System `libvkd3d-shader.so.1` (SM 6.0-6.5)
// ---------------------------------------------------------------------------

const VKD3D_SHADER_STRUCTURE_TYPE_COMPILE_INFO: u32 = 0;
const VKD3D_SHADER_STRUCTURE_TYPE_SPIRV_TARGET_INFO: u32 = 1;
const VKD3D_SHADER_STRUCTURE_TYPE_INTERFACE_INFO: u32 = 3;

const VKD3D_SHADER_SOURCE_DXBC_DXIL: u32 = 4;
const VKD3D_SHADER_TARGET_SPIRV_BINARY: u32 = 1;
const VKD3D_SHADER_SPIRV_ENVIRONMENT_VULKAN_1_1: u32 = 3;

const VKD3D_SHADER_SPIRV_EXTENSION_EXT_DEMOTE_TO_HELPER_INVOCATION: u32 = 1;
const VKD3D_SHADER_SPIRV_EXTENSION_EXT_DESCRIPTOR_INDEXING: u32 = 2;
const VKD3D_SHADER_SPIRV_EXTENSION_KHR_FLOAT_CONTROLS: u32 = 6;

const VKD3D_SHADER_DESCRIPTOR_TYPE_SRV: u32 = 0;
const VKD3D_SHADER_DESCRIPTOR_TYPE_UAV: u32 = 1;
const VKD3D_SHADER_DESCRIPTOR_TYPE_CBV: u32 = 2;
const VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER: u32 = 3;

const VKD3D_SHADER_VISIBILITY_ALL: u32 = 0;
const VKD3D_SHADER_BINDING_FLAG_BUFFER: u32 = 1;
const VKD3D_SHADER_BINDING_FLAG_IMAGE: u32 = 2;

const VKD3D_SHADER_COMPILE_OPTION_FEATURE: u32 = 9;
const VKD3D_SHADER_COMPILE_OPTION_FEATURE_WAVE_OPS: u32 = 0x0000_0004;

#[repr(C)]
#[derive(Clone, Copy)]
struct Vkd3dShaderCode {
    code: *const c_void,
    size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vkd3dShaderCompileOption {
    name: u32,
    value: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vkd3dShaderDescriptorBinding {
    set: c_uint,
    binding: c_uint,
    count: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vkd3dShaderResourceBinding {
    kind: u32,
    register_space: c_uint,
    register_index: c_uint,
    shader_visibility: u32,
    flags: c_uint,
    binding: Vkd3dShaderDescriptorBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vkd3dShaderPushConstantBuffer {
    register_space: c_uint,
    register_index: c_uint,
    shader_visibility: u32,
    offset: c_uint,
    size: c_uint,
}

#[repr(C)]
struct Vkd3dShaderInterfaceInfo {
    kind: u32,
    next: *const c_void,
    bindings: *const Vkd3dShaderResourceBinding,
    binding_count: c_uint,
    push_constant_buffers: *const Vkd3dShaderPushConstantBuffer,
    push_constant_buffer_count: c_uint,
    combined_samplers: *const c_void,
    combined_sampler_count: c_uint,
    uav_counters: *const c_void,
    uav_counter_count: c_uint,
}

#[repr(C)]
struct Vkd3dShaderSpirvTargetInfo {
    kind: u32,
    next: *const c_void,
    entry_point: *const c_char,
    environment: u32,
    extensions: *const u32,
    extension_count: c_uint,
    parameters: *const c_void,
    parameter_count: c_uint,
    dual_source_blending: bool,
    output_swizzles: *const c_uint,
    output_swizzle_count: c_uint,
}

#[repr(C)]
struct Vkd3dShaderCompileInfo {
    kind: u32,
    next: *const c_void,
    source: Vkd3dShaderCode,
    source_type: u32,
    target_type: u32,
    options: *const Vkd3dShaderCompileOption,
    option_count: c_uint,
    log_level: u32,
    source_name: *const c_char,
}

type CompileFn = unsafe extern "C" fn(
    *const Vkd3dShaderCompileInfo,
    *mut Vkd3dShaderCode,
    *mut *mut c_char,
) -> c_int;
type FreeCodeFn = unsafe extern "C" fn(*mut Vkd3dShaderCode);
type FreeMessagesFn = unsafe extern "C" fn(*mut c_char);

struct Vkd3dShaderLib {
    _lib: Library,
    compile: CompileFn,
    free_code: FreeCodeFn,
    free_messages: FreeMessagesFn,
}

// SAFETY: `libvkd3d-shader` compilation entry points are thread-safe stateless C functions.
unsafe impl Send for Vkd3dShaderLib {}
unsafe impl Sync for Vkd3dShaderLib {}

static VKD3D: OnceLock<Result<Vkd3dShaderLib, String>> = OnceLock::new();

fn vkd3d_lib() -> Result<&'static Vkd3dShaderLib, String> {
    VKD3D
        .get_or_init(|| {
            let candidates = ["libvkd3d-shader.so.1", "/usr/lib/libvkd3d-shader.so.1"];
            let mut last_err = String::new();
            for name in candidates {
                match unsafe { Library::new(name) } {
                    Ok(lib) => unsafe {
                        let compile = *lib
                            .get::<CompileFn>(b"vkd3d_shader_compile\0")
                            .map_err(|e| format!("vkd3d_shader_compile: {e}"))?;
                        let free_code = *lib
                            .get::<FreeCodeFn>(b"vkd3d_shader_free_shader_code\0")
                            .map_err(|e| format!("vkd3d_shader_free_shader_code: {e}"))?;
                        let free_messages = *lib
                            .get::<FreeMessagesFn>(b"vkd3d_shader_free_messages\0")
                            .map_err(|e| format!("vkd3d_shader_free_messages: {e}"))?;
                        return Ok(Vkd3dShaderLib {
                            _lib: lib,
                            compile,
                            free_code,
                            free_messages,
                        });
                    },
                    Err(e) => last_err = format!("{name}: {e}"),
                }
            }
            Err(format!("cannot load libvkd3d-shader.so.1: {last_err}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn compile_with_vkd3d(api: &Vkd3dShaderLib, shader: &HostShader) -> Result<SpirvModule, String> {
    let push_offset_words = if shader.stage == HwStage::Ps && shader.user_data_dwords() <= 32 {
        PUSH_OFFSET_WORDS_PIXEL
    } else {
        PUSH_OFFSET_WORDS_MAIN
    };
    let push_bytes = (shader.user_data_dwords().max(1) * 4).min(128);
    let push_cb = [Vkd3dShaderPushConstantBuffer {
        register_space: USER_DATA_SPACE,
        register_index: 0,
        shader_visibility: VKD3D_SHADER_VISIBILITY_ALL,
        offset: push_offset_words * 4,
        size: push_bytes,
    }];

    let mut bindings = Vec::new();
    for &slot in &shader.root_cbvs {
        let idx = u32::from(slot);
        bindings.push(Vkd3dShaderResourceBinding {
            kind: VKD3D_SHADER_DESCRIPTOR_TYPE_CBV,
            register_space: ROOT_CBV_SPACE,
            register_index: idx,
            shader_visibility: VKD3D_SHADER_VISIBILITY_ALL,
            flags: VKD3D_SHADER_BINDING_FLAG_BUFFER,
            binding: Vkd3dShaderDescriptorBinding {
                set: SET_ROOT,
                binding: root_cbv_binding(idx),
                count: 1,
            },
        });
    }
    for &slot in &shader.root_srvs {
        let idx = u32::from(slot);
        bindings.push(Vkd3dShaderResourceBinding {
            kind: VKD3D_SHADER_DESCRIPTOR_TYPE_SRV,
            register_space: ROOT_CBV_SPACE,
            register_index: idx,
            shader_visibility: VKD3D_SHADER_VISIBILITY_ALL,
            flags: VKD3D_SHADER_BINDING_FLAG_BUFFER,
            binding: Vkd3dShaderDescriptorBinding {
                set: SET_ROOT,
                binding: root_srv_binding(idx),
                count: 1,
            },
        });
    }
    for &slot in &shader.root_uavs {
        let idx = u32::from(slot);
        bindings.push(Vkd3dShaderResourceBinding {
            kind: VKD3D_SHADER_DESCRIPTOR_TYPE_UAV,
            register_space: ROOT_CBV_SPACE,
            register_index: idx,
            shader_visibility: VKD3D_SHADER_VISIBILITY_ALL,
            flags: VKD3D_SHADER_BINDING_FLAG_BUFFER,
            binding: Vkd3dShaderDescriptorBinding {
                set: SET_ROOT,
                binding: root_uav_binding(idx),
                count: 1,
            },
        });
    }
    for i in 0..shader.samplers.len() as u32 {
        bindings.push(Vkd3dShaderResourceBinding {
            kind: VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER,
            register_space: SAMPLER_SPACE,
            register_index: i,
            shader_visibility: VKD3D_SHADER_VISIBILITY_ALL,
            flags: 0,
            binding: Vkd3dShaderDescriptorBinding {
                set: SET_SAMPLERS,
                binding: static_sampler_binding(shader.stage, i),
                count: 1,
            },
        });
    }
    for (idx, (kind, flags)) in [
        (VKD3D_SHADER_DESCRIPTOR_TYPE_SRV, VKD3D_SHADER_BINDING_FLAG_IMAGE),
        (VKD3D_SHADER_DESCRIPTOR_TYPE_SRV, VKD3D_SHADER_BINDING_FLAG_BUFFER),
        (VKD3D_SHADER_DESCRIPTOR_TYPE_UAV, VKD3D_SHADER_BINDING_FLAG_IMAGE),
        (VKD3D_SHADER_DESCRIPTOR_TYPE_UAV, VKD3D_SHADER_BINDING_FLAG_BUFFER),
    ]
    .into_iter()
    .enumerate()
    {
        bindings.push(Vkd3dShaderResourceBinding {
            kind,
            register_space: 0,
            register_index: 0,
            shader_visibility: VKD3D_SHADER_VISIBILITY_ALL,
            flags,
            binding: Vkd3dShaderDescriptorBinding {
                set: SET_BINDLESS,
                binding: idx as u32,
                count: u32::MAX,
            },
        });
    }

    let extensions = [
        VKD3D_SHADER_SPIRV_EXTENSION_EXT_DEMOTE_TO_HELPER_INVOCATION,
        VKD3D_SHADER_SPIRV_EXTENSION_EXT_DESCRIPTOR_INDEXING,
        VKD3D_SHADER_SPIRV_EXTENSION_KHR_FLOAT_CONTROLS,
    ];
    let options = [Vkd3dShaderCompileOption {
        name: VKD3D_SHADER_COMPILE_OPTION_FEATURE,
        value: VKD3D_SHADER_COMPILE_OPTION_FEATURE_WAVE_OPS,
    }];

    let interface_info = Vkd3dShaderInterfaceInfo {
        kind: VKD3D_SHADER_STRUCTURE_TYPE_INTERFACE_INFO,
        next: null(),
        bindings: bindings.as_ptr(),
        binding_count: bindings.len() as c_uint,
        push_constant_buffers: push_cb.as_ptr(),
        push_constant_buffer_count: push_cb.len() as c_uint,
        combined_samplers: null(),
        combined_sampler_count: 0,
        uav_counters: null(),
        uav_counter_count: 0,
    };

    let target_info = Vkd3dShaderSpirvTargetInfo {
        kind: VKD3D_SHADER_STRUCTURE_TYPE_SPIRV_TARGET_INFO,
        next: (&raw const interface_info).cast(),
        entry_point: c"main".as_ptr(),
        environment: VKD3D_SHADER_SPIRV_ENVIRONMENT_VULKAN_1_1,
        extensions: extensions.as_ptr(),
        extension_count: extensions.len() as c_uint,
        parameters: null(),
        parameter_count: 0,
        dual_source_blending: false,
        output_swizzles: null(),
        output_swizzle_count: 0,
    };

    let compile_info = Vkd3dShaderCompileInfo {
        kind: VKD3D_SHADER_STRUCTURE_TYPE_COMPILE_INFO,
        next: (&raw const target_info).cast(),
        source: Vkd3dShaderCode {
            code: shader.dxil.as_ptr().cast(),
            size: shader.dxil.len(),
        },
        source_type: VKD3D_SHADER_SOURCE_DXBC_DXIL,
        target_type: VKD3D_SHADER_TARGET_SPIRV_BINARY,
        options: options.as_ptr(),
        option_count: options.len() as c_uint,
        log_level: 1,
        source_name: c"victory_dxil".as_ptr(),
    };

    let mut out = Vkd3dShaderCode {
        code: null(),
        size: 0,
    };
    let mut messages: *mut c_char = null_mut();
    let rc = unsafe { (api.compile)(&compile_info, &mut out, &mut messages) };
    let msg_text = if !messages.is_null() {
        let s = unsafe { CStr::from_ptr(messages) }
            .to_string_lossy()
            .into_owned();
        unsafe { (api.free_messages)(messages) };
        s
    } else {
        String::new()
    };

    if rc != 0 || out.code.is_null() || out.size < 20 || !out.size.is_multiple_of(4) {
        if !out.code.is_null() {
            unsafe { (api.free_code)(&mut out) };
        }
        return Err(format!(
            "vkd3d_shader_compile(DXIL->SPIR-V) rc={rc}: {}",
            msg_text.trim()
        ));
    }

    let bytes = unsafe { std::slice::from_raw_parts(out.code.cast::<u8>(), out.size) };
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    unsafe { (api.free_code)(&mut out) };

    verify_spirv_b580_invariants(&words)?;

    Ok(SpirvModule {
        words,
        stage: shader.stage,
        wave_size: (shader.stage == HwStage::Cs).then_some(32),
        uses_subgroup_size: false,
        workgroup_size: [0; 3],
        push_offset_words,
        entry_point: "main",
    })
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Translated Vulkan SPIR-V module ready for `vkCreateShaderModule`.
#[derive(Debug, Clone)]
pub struct SpirvModule {
    pub words: Vec<u32>,
    pub stage: HwStage,
    pub wave_size: Option<u32>,
    pub uses_subgroup_size: bool,
    pub workgroup_size: [u32; 3],
    pub push_offset_words: u32,
    pub entry_point: &'static str,
}

/// Translates a `victory-shader` DXIL [`HostShader`] into Vulkan 1.3 SPIR-V words
/// using native Linux `libdxil-spirv-c-shared.so` (primary, full SM 6.6 + mesh),
/// falling back to system `libvkd3d-shader.so.1` only if `dxil-spirv` is absent.
pub fn dxil_to_spirv(shader: &HostShader) -> Result<SpirvModule, String> {
    dxil_to_spirv_with_vertex_inputs(shader, &[])
}

/// Same as [`dxil_to_spirv`], with explicit `(semantic, semantic_index, vk_location)`
/// vertex input remapping matching a D3D12 `D3D12_INPUT_LAYOUT_DESC`.
pub fn dxil_to_spirv_with_vertex_inputs(
    shader: &HostShader,
    vertex_inputs: &[(&str, u32, u32)],
) -> Result<SpirvModule, String> {
    if let Ok(api) = dxil_spirv_lib() {
        return compile_with_dxil_spirv(api, shader, vertex_inputs);
    }
    let api = vkd3d_lib()?;
    compile_with_vkd3d(api, shader)
}

/// Checks SPIR-V magic header and Intel Arc B580 invariants (forbids
/// `OpCapability Float64` when `!host_doubles()`).
pub fn verify_spirv_b580_invariants(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return Err("invalid SPIR-V header/magic".into());
    }
    if !host_doubles() {
        let mut i = 5usize;
        while i < words.len() {
            let word_count = (words[i] >> 16) as usize;
            let opcode = (words[i] & 0xFFFF) as u16;
            if word_count == 0 || i + word_count > words.len() {
                return Err("truncated SPIR-V instruction".into());
            }
            if opcode == OP_CAPABILITY && word_count >= 2 && words[i + 1] == CAP_FLOAT64 {
                return Err(
                    "SPIR-V contains OpCapability Float64 while VICTORY_NO_FP64 / B580 mode forbids FP64"
                        .into(),
                );
            }
            i += word_count;
        }
    }
    Ok(())
}

/// Runs Arch Linux's `spirv-val` binary (if installed in `PATH`) on SPIR-V words.
pub fn validate_with_spirv_val(words: &[u32]) -> Result<(), String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut child = Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg("--scalar-block-layout")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to run spirv-val: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        stdin
            .write_all(&bytes)
            .map_err(|e| format!("writing SPIR-V to spirv-val: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("waiting for spirv-val: {e}"))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).trim().to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_native_dxil_spirv_and_checks_float64_guard() {
        assert!(
            dxil_spirv_lib().is_ok() || vkd3d_lib().is_ok(),
            "native DXIL->SPIR-V translator library should load on Arch Linux without Wine"
        );
        // Minimal SPIR-V header + OpCapability Shader (1) passes.
        let ok_spv = [
            SPIRV_MAGIC,
            0x0001_0300,
            0,
            1,
            0,
            (2 << 16) | u32::from(OP_CAPABILITY),
            1,
        ];
        assert!(verify_spirv_b580_invariants(&ok_spv).is_ok());

        // OpCapability Float64 (10) MUST be rejected when host_doubles() == false.
        crate::emit::set_host_doubles(false);
        let bad_spv = [
            SPIRV_MAGIC,
            0x0001_0300,
            0,
            1,
            0,
            (2 << 16) | u32::from(OP_CAPABILITY),
            CAP_FLOAT64,
        ];
        assert!(verify_spirv_b580_invariants(&bad_spv).is_err());
    }

    #[test]
    fn sm66_dxil_shaders_translate_to_valid_vulkan13_spirv() {
        // Synthesize a minimal SM 6.6 VS + PS + GS via `victory-shader::emit` and translate
        // every stage through native Linux `libdxil-spirv-c-shared.so` -> SPIR-V 1.3+!
        let (vs, ps) = crate::emit::test_pass_through_vs_ps();
        let gs_dxil = crate::emit::rect_list_gs(&vs.dxil, Some(&ps.dxil))
            .expect("emit rect_list_gs SM 6.6 DXIL");
        let gs = HostShader {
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
        for (name, shader) in [("vs_6_6", &vs), ("ps_6_6", &ps), ("gs_6_6", &gs)] {
            let spv = dxil_to_spirv(shader)
                .unwrap_or_else(|e| panic!("SM 6.6 {name} failed dxil_to_spirv: {e}"));
            assert!(spv.words.len() > 16, "{name}: SPIR-V too short");
            assert_eq!(spv.words[0], SPIRV_MAGIC, "{name}: bad SPIR-V magic");
            if let Err(err) = validate_with_spirv_val(&spv.words)
                && !err.contains("failed to run spirv-val")
            {
                panic!("spirv-val rejected {name} SPIR-V: {err}");
            }
        }
    }
}
