//! Native Linux DXIL -> Vulkan SPIR-V translation via Arch Linux's system
//! `libvkd3d-shader.so.1` (upstream vkd3d-shader 2.1 — zero Wine/Proton!).
//!
//! Takes the Intel Arc B580-tuned DXIL already emitted by `victory-shader`
//! (WaveSize <= 32, No-FP64 when `!host_doubles()`, No-RT stub for `image_bvh*`),
//! translates it in-process to Vulkan SPIR-V (`Vec<u32>`), verifies B580
//! invariants (no `OpCapability Float64` when disabled), and optionally runs
//! `spirv-val` for offline validation / tests.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use libloading::Library;

use crate::emit::{HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE, host_doubles};
use crate::HwStage;

/// SPIR-V magic number (`SpvMagicNumber`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_CAPABILITY: u16 = 17;
const CAP_FLOAT64: u32 = 10;

// C-ABI structs & constants from `/usr/include/vkd3d/vkd3d_shader.h` (vkd3d 2.1).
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

fn lib() -> Result<&'static Vkd3dShaderLib, String> {
    VKD3D
        .get_or_init(|| {
            let candidates = ["libvkd3d-shader.so.1", "/usr/lib/libvkd3d-shader.so.1"];
            let mut last_err = String::new();
            for name in candidates {
                // SAFETY: loading standard system shared library `libvkd3d-shader.so.1`.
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

/// Translated Vulkan SPIR-V module ready for `vkCreateShaderModule`.
#[derive(Debug, Clone)]
pub struct SpirvModule {
    pub words: Vec<u32>,
    pub stage: HwStage,
    pub wave_size: Option<u32>,
    pub entry_point: &'static str,
}

/// Translates a `victory-shader` DXIL [`HostShader`] into Vulkan SPIR-V words
/// using native Arch Linux `libvkd3d-shader.so.1`.
pub fn dxil_to_spirv(shader: &HostShader) -> Result<SpirvModule, String> {
    let api = lib()?;

    // Build Vulkan descriptor binding map matching `victory-gpu/src/vulkan/descriptors.rs`:
    // - Push constants: user data `b0, space USER_DATA_SPACE`
    // - Set 0: root CBVs (`b0..b31`, space ROOT_CBV_SPACE) & root SRVs (`t0..t31`, space ROOT_CBV_SPACE)
    // - Set 1: static samplers (`s0..s15`, space SAMPLER_SPACE)
    // - Set 2: bindless SRV/UAV/CBV descriptor arrays (EXT_descriptor_indexing)
    let push_bytes = (shader.user_data_dwords().max(1) * 4).min(256);
    let push_cb = [Vkd3dShaderPushConstantBuffer {
        register_space: USER_DATA_SPACE,
        register_index: 0,
        shader_visibility: VKD3D_SHADER_VISIBILITY_ALL,
        offset: 0,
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
                set: 0,
                binding: idx,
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
                set: 0,
                binding: 32 + idx,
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
                set: 0,
                binding: 64 + idx,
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
                set: 1,
                binding: i,
                count: 1,
            },
        });
    }
    // Bindless fallback ranges (SRV / UAV / CBV) in set 2.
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
                set: 2,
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
        log_level: 1, // errors
        source_name: c"victory_dxil".as_ptr(),
    };

    let mut out = Vkd3dShaderCode {
        code: null(),
        size: 0,
    };
    let mut messages: *mut c_char = null_mut();
    // SAFETY: all chained structs live until `vkd3d_shader_compile` returns.
    let rc = unsafe { (api.compile)(&compile_info, &mut out, &mut messages) };
    let msg_text = if !messages.is_null() {
        // SAFETY: NUL-terminated diagnostic string owned by libvkd3d-shader.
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

    // SAFETY: valid SPIR-V byte slice of length `out.size` (multiple of 4).
    let bytes = unsafe { std::slice::from_raw_parts(out.code.cast::<u8>(), out.size) };
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // SAFETY: freeing `out` returned by `vkd3d_shader_compile`.
    unsafe { (api.free_code)(&mut out) };

    verify_spirv_b580_invariants(&words)?;

    Ok(SpirvModule {
        words,
        stage: shader.stage,
        wave_size: (shader.stage == HwStage::Cs).then_some(32),
        entry_point: "main",
    })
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
    fn loads_system_libvkd3d_shader_and_checks_float64_guard() {
        // Confirms libvkd3d-shader.so.1 loads cleanly on Arch Linux without Wine.
        assert!(lib().is_ok(), "libvkd3d-shader.so.1 should load on Arch Linux");

        // Minimal SPIR-V header + OpCapability Shader (1) passes.
        let ok_spv = [SPIRV_MAGIC, 0x0001_0300, 0, 1, 0, (2 << 16) | u32::from(OP_CAPABILITY), 1];
        assert!(verify_spirv_b580_invariants(&ok_spv).is_ok());
    }
}
