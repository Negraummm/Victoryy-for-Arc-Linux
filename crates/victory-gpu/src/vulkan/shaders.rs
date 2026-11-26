//! Internal Vulkan compute and presentation shaders written in native WGSL and
//! compiled deterministically to Vulkan 1.3 SPIR-V via pure-Rust `naga`.
//!
//! Eliminates `d3dcompiler_47.dll` / FXC completely and optimizes workgroup sizes
//! for Intel Arc B580 (Xe2 SIMD16/SIMD32, Wave32).

use naga::back::spv;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

/// Parallel indirect-argument clamp shader for Xe2 (Wave32, zero global spin-lock).
/// Clamps console Draw/DrawIndexed/Dispatch/DispatchMesh indirect arguments into a
/// validated Vulkan indirect buffer.
pub const INDIRECT_CLAMP_WGSL: &str = r#"
struct Params {
    record_count: u32,
    stride_dwords: u32,
    kind: u32,        // 0 = Draw, 1 = DrawIndexed, 2 = Dispatch, 3 = DispatchMesh
    max_limit: u32,
};

@group(0) @binding(0) var<storage, read> src_args: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_args: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.record_count) {
        return;
    }
    let base = idx * params.stride_dwords;
    if (params.kind == 0u) {
        // VkDrawIndirectCommand: vertexCount, instanceCount, firstVertex, firstInstance
        let v = min(src_args[base + 0u], params.max_limit);
        let inst = min(src_args[base + 1u], 65535u);
        dst_args[base + 0u] = v;
        dst_args[base + 1u] = inst;
        dst_args[base + 2u] = src_args[base + 2u];
        dst_args[base + 3u] = src_args[base + 3u];
    } else if (params.kind == 1u) {
        // VkDrawIndexedIndirectCommand: indexCount, instanceCount, firstIndex, vertexOffset, firstInstance
        let ic = min(src_args[base + 0u], params.max_limit);
        let inst = min(src_args[base + 1u], 65535u);
        dst_args[base + 0u] = ic;
        dst_args[base + 1u] = inst;
        dst_args[base + 2u] = src_args[base + 2u];
        dst_args[base + 3u] = src_args[base + 3u];
        dst_args[base + 4u] = src_args[base + 4u];
    } else {
        // Dispatch / DispatchMesh: x, y, z
        dst_args[base + 0u] = min(src_args[base + 0u], 65535u);
        dst_args[base + 1u] = min(src_args[base + 1u], 65535u);
        dst_args[base + 2u] = min(src_args[base + 2u], 65535u);
    }
}
"#;

/// Card-copy page-diff compute shader (Xe2 Wave32 workgroup reduction).
/// Compares two buffers in 64 KiB page chunks and sets `flags[page] = 1` if any
/// dword changed.
pub const CARD_COMPARE_WGSL: &str = r#"
struct CompareParams {
    page_count: u32,
    dwords_per_page: u32,
};

@group(0) @binding(0) var<storage, read> before_buf: array<u32>;
@group(0) @binding(1) var<storage, read> after_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dirty_flags: array<u32>;
@group(0) @binding(3) var<uniform> params: CompareParams;

var<workgroup> wg_dirty: atomic<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let page = wgid.x;
    if (page >= params.page_count) {
        return;
    }
    if (lid.x == 0u) {
        atomicStore(&wg_dirty, 0u);
    }
    workgroupBarrier();

    let start = page * params.dwords_per_page;
    var diff: u32 = 0u;
    var i: u32 = lid.x;
    loop {
        if (i >= params.dwords_per_page) {
            break;
        }
        if (before_buf[start + i] != after_buf[start + i]) {
            diff = 1u;
            break;
        }
        i = i + 64u;
    }
    if (diff != 0u) {
        atomicOr(&wg_dirty, 1u);
    }
    workgroupBarrier();

    if (lid.x == 0u) {
        dirty_flags[page] = atomicLoad(&wg_dirty);
    }
}
"#;

/// Wide card-copy page-diff shader (vec4 loads for higher memory bandwidth on Arc B580).
pub const CARD_COMPARE_WIDE_WGSL: &str = r#"
struct CompareParams {
    page_count: u32,
    vec4s_per_page: u32,
};

@group(0) @binding(0) var<storage, read> before_buf: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> after_buf: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> dirty_flags: array<u32>;
@group(0) @binding(3) var<uniform> params: CompareParams;

var<workgroup> wg_dirty: atomic<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let page = wgid.x;
    if (page >= params.page_count) {
        return;
    }
    if (lid.x == 0u) {
        atomicStore(&wg_dirty, 0u);
    }
    workgroupBarrier();

    let start = page * params.vec4s_per_page;
    var diff: u32 = 0u;
    var i: u32 = lid.x;
    loop {
        if (i >= params.vec4s_per_page) {
            break;
        }
        let a = before_buf[start + i];
        let b = after_buf[start + i];
        if (any(a != b)) {
            diff = 1u;
            break;
        }
        i = i + 64u;
    }
    if (diff != 0u) {
        atomicOr(&wg_dirty, 1u);
    }
    workgroupBarrier();

    if (lid.x == 0u) {
        dirty_flags[page] = atomicLoad(&wg_dirty);
    }
}
"#;

/// Card-copy readback gather shader (opt-in staging compaction).
pub const CARD_FETCH_WGSL: &str = r#"
struct FetchParams {
    page_count: u32,
    dwords_per_page: u32,
    max_slots: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> src_buf: array<u32>;
@group(0) @binding(1) var<storage, read> dirty_flags: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> slot_table: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> params: FetchParams;

var<workgroup> wg_slot: u32;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let page = wgid.x;
    if (page >= params.page_count || dirty_flags[page] == 0u) {
        return;
    }
    if (lid.x == 0u) {
        let s = atomicAdd(&slot_table[0u], 1u);
        wg_slot = s;
        if (s < params.max_slots) {
            atomicStore(&slot_table[1u + s], page);
        }
    }
    workgroupBarrier();
    let slot = wg_slot;
    if (slot >= params.max_slots) {
        return;
    }
    let src_base = page * params.dwords_per_page;
    let dst_base = slot * params.dwords_per_page;
    var i: u32 = lid.x;
    loop {
        if (i >= params.dwords_per_page) {
            break;
        }
        out_buf[dst_base + i] = src_buf[src_base + i];
        i = i + 64u;
    }
}
"#;

/// In-place buffer dword add/copy compute shader (replaces `inplace.rs` HLSL test/helper).
pub const INPLACE_COPY_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
    data[2u] = data[0u] + data[1u];
}
"#;

/// Full-screen triangle vertex shader for presenting console render targets onto
/// the native Wayland/X11 Vulkan swapchain.
pub const PLANE_PASS_VS_WGSL: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    return VsOut(vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0), vec2<f32>(x, y));
}
"#;

/// Presentation fragment shader sampling the console's frontbuffer texture.
pub const PLANE_PASS_FS_WGSL: &str = r#"
@group(0) @binding(0) var front_tex: texture_2d<f32>;
@group(0) @binding(1) var front_smp: sampler;

@fragment
fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let c = textureSample(front_tex, front_smp, uv);
    return vec4<f32>(c.rgb, 1.0);
}
"#;

/// Compiles WGSL source to validated Vulkan 1.3 SPIR-V words via pure-Rust `naga`.
pub fn compile_wgsl_to_spirv(source: &str, name: &str) -> Result<Vec<u32>, String> {
    let module = wgsl::parse_str(source).map_err(|e| format!("WGSL parse ({name}): {e:?}"))?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(&module)
        .map_err(|e| format!("WGSL validate ({name}): {e:?}"))?;

    let mut options = spv::Options::default();
    options.lang_version = (1, 5); // SPIR-V 1.5 (Vulkan 1.2 / 1.3 core)
    options.flags.remove(spv::WriterFlags::DEBUG);

    spv::write_vec(&module, &info, &options, None)
        .map_err(|e| format!("SPIR-V emit ({name}): {e:?}"))
}

/// Pre-compiled internal Vulkan SPIR-V shaders.
pub struct InternalShaders {
    pub indirect_clamp: Vec<u32>,
    pub card_compare: Vec<u32>,
    pub card_compare_wide: Vec<u32>,
    pub card_fetch: Vec<u32>,
    pub inplace_copy: Vec<u32>,
    pub plane_pass_vs: Vec<u32>,
    pub plane_pass_fs: Vec<u32>,
}

impl InternalShaders {
    pub fn compile_all() -> Result<Self, String> {
        Ok(Self {
            indirect_clamp: compile_wgsl_to_spirv(INDIRECT_CLAMP_WGSL, "indirect_clamp")?,
            card_compare: compile_wgsl_to_spirv(CARD_COMPARE_WGSL, "card_compare")?,
            card_compare_wide: compile_wgsl_to_spirv(CARD_COMPARE_WIDE_WGSL, "card_compare_wide")?,
            card_fetch: compile_wgsl_to_spirv(CARD_FETCH_WGSL, "card_fetch")?,
            inplace_copy: compile_wgsl_to_spirv(INPLACE_COPY_WGSL, "inplace_copy")?,
            plane_pass_vs: compile_wgsl_to_spirv(PLANE_PASS_VS_WGSL, "plane_pass_vs")?,
            plane_pass_fs: compile_wgsl_to_spirv(PLANE_PASS_FS_WGSL, "plane_pass_fs")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_internal_wgsl_shaders_compile_to_valid_vulkan13_spirv() {
        let all = InternalShaders::compile_all().expect("all internal WGSL shaders compile");
        for (name, words) in [
            ("indirect_clamp", &all.indirect_clamp),
            ("card_compare", &all.card_compare),
            ("card_compare_wide", &all.card_compare_wide),
            ("card_fetch", &all.card_fetch),
            ("inplace_copy", &all.inplace_copy),
            ("plane_pass_vs", &all.plane_pass_vs),
            ("plane_pass_fs", &all.plane_pass_fs),
        ] {
            victory_shader::spirv::verify_spirv_b580_invariants(words)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            // Validate with Arch Linux's `spirv-val --target-env vulkan1.3` when present.
            if std::process::Command::new("spirv-val")
                .arg("--version")
                .output()
                .is_ok()
            {
                victory_shader::spirv::validate_with_spirv_val(words)
                    .unwrap_or_else(|e| panic!("spirv-val failed on {name}: {e}"));
            }
        }
    }
}
