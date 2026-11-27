//! Persistent `VkPipelineCache`, 8 MiB-stack parallel compilation workers,
//! Wave32 subgroup-size control for Xe2 compute pipelines, mesh shader pipeline
//! support (`VK_EXT_mesh_shader`), dynamic state (`VIEWPORT`, `SCISSOR`,
//! `BLEND_CONSTANTS`, `STENCIL_REFERENCE`), and automatic integer render-target
//! blend sanitization (`*_UINT` / `*_SINT`).

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};
use ash::vk;

use super::device::VulkanDevice;
use super::texture::{dxgi_to_vk_format, is_depth_format, is_integer_dxgi_format};

/// Worker stack size matching our proven B580 safe setting (8 MiB).
pub const PIPELINE_WORKER_STACK_BYTES: usize = 8 << 20;

static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();
static PIPELINES_BUILT: AtomicU64 = AtomicU64::new(0);
static PIPELINES_REFUSED: AtomicU64 = AtomicU64::new(0);

pub fn set_pipeline_cache_dir(dir: PathBuf) {
    let _ = CACHE_DIR.set(dir);
}

pub fn default_cache_path() -> PathBuf {
    if let Some(dir) = CACHE_DIR.get() {
        return dir.join("vk_pipeline.cache");
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    home.join(".cache/victory/cache/vk_pipeline.cache")
}

pub fn pipelines_built() -> u64 {
    PIPELINES_BUILT.load(Ordering::Relaxed)
}

pub fn pipelines_refused() -> u64 {
    PIPELINES_REFUSED.load(Ordering::Relaxed)
}

/// Graphics rasterizer/depth-stencil/vertex-input parameters decoded from a D3D12.X stream.
#[derive(Debug, Clone)]
pub struct GraphicsPipelineOptions {
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub polygon_mode: vk::PolygonMode,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub stencil_test: bool,
    pub blends: Vec<vk::PipelineColorBlendAttachmentState>,
    pub vertex_bindings: Vec<vk::VertexInputBindingDescription>,
    pub vertex_attributes: Vec<vk::VertexInputAttributeDescription>,
}

impl Default for GraphicsPipelineOptions {
    fn default() -> Self {
        Self {
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::CLOCKWISE,
            polygon_mode: vk::PolygonMode::FILL,
            depth_test: true,
            depth_write: true,
            depth_compare: vk::CompareOp::LESS_OR_EQUAL,
            stencil_test: false,
            blends: Vec::new(),
            vertex_bindings: Vec::new(),
            vertex_attributes: Vec::new(),
        }
    }
}

/// Manages a persistent `VkPipelineCache` and parallel 8 MiB-stack compilation pool.
pub struct PipelineManager {
    pub cache: vk::PipelineCache,
    cache_path: PathBuf,
    worker_tx: Mutex<Option<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send + 'static>>>>,
}

impl PipelineManager {
    pub fn new(vk_dev: &VulkanDevice, path: Option<PathBuf>) -> Result<Self> {
        let cache_path = path.unwrap_or_else(default_cache_path);
        let initial = std::fs::read(&cache_path).unwrap_or_default();
        let create = vk::PipelineCacheCreateInfo::default().initial_data(&initial);
        let cache = unsafe { vk_dev.device.create_pipeline_cache(&create, None) }
            .context("vkCreatePipelineCache")?;
        if !initial.is_empty() {
            tracing::info!(
                kb = initial.len() >> 10,
                path = %cache_path.display(),
                "[B580-CACHE] loaded persistent Vulkan pipeline cache"
            );
        }

        // Spawn dedicated background compiler workers with 8 MiB stacks.
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send + 'static>>();
        let rx = Arc::new(Mutex::new(rx));
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2).clamp(4, 10))
            .unwrap_or(4);
        for i in 0..workers {
            let rx = rx.clone();
            let _ = std::thread::Builder::new()
                .name(format!("vk-pso-{i}"))
                .stack_size(PIPELINE_WORKER_STACK_BYTES)
                .spawn(move || loop {
                    let job = {
                        let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                        guard.recv()
                    };
                    match job {
                        Ok(f) => f(),
                        Err(_) => break,
                    }
                });
        }

        Ok(Self {
            cache,
            cache_path,
            worker_tx: Mutex::new(Some(tx)),
        })
    }

    pub fn submit_async(&self, job: impl FnOnce() + Send + 'static) {
        if let Some(tx) = self
            .worker_tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let _ = tx.send(Box::new(job));
        }
    }

    /// Atomically persists the Vulkan pipeline cache to disk.
    pub fn save_cache(&self, vk_dev: &VulkanDevice) -> Result<usize> {
        let data = unsafe { vk_dev.device.get_pipeline_cache_data(self.cache) }
            .context("vkGetPipelineCacheData")?;
        if let Some(parent) = self.cache_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = self.cache_path.with_extension("tmp");
        std::fs::write(&tmp, &data)
            .with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &self.cache_path)
            .with_context(|| format!("renaming to {}", self.cache_path.display()))?;
        tracing::info!(
            kb = data.len() >> 10,
            path = %self.cache_path.display(),
            "saved persistent Vulkan pipeline cache"
        );
        Ok(data.len())
    }

    /// Creates a `VkShaderModule` from validated SPIR-V words.
    pub fn create_shader_module(
        &self,
        vk_dev: &VulkanDevice,
        words: &[u32],
    ) -> Result<vk::ShaderModule> {
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        unsafe { vk_dev.device.create_shader_module(&info, None) }.context("vkCreateShaderModule")
    }

    /// Creates a Vulkan compute pipeline enforcing Wave32 subgroup size on Intel
    /// Arc B580 (Xe2) via `VK_EXT_subgroup_size_control` when `require_wave32` is true.
    pub fn create_compute_pipeline(
        &self,
        vk_dev: &VulkanDevice,
        layout: vk::PipelineLayout,
        spirv: &[u32],
        entry: &str,
        require_wave32: bool,
    ) -> Result<vk::Pipeline> {
        self.create_compute_pipeline_ex(
            vk_dev,
            layout,
            spirv,
            entry,
            require_wave32.then_some(32),
            false,
            [32, 1, 1],
        )
    }

    /// Extended compute pipeline creation respecting Vulkan 1.3 subgroup-size
    /// validation rules (`REQUIRE_FULL_SUBGROUPS` only when `wg_x % req == 0`,
    /// `ALLOW_VARYING_SUBGROUP_SIZE` only when no `required_subgroup_size` is set).
    #[allow(clippy::too_many_arguments)]
    pub fn create_compute_pipeline_ex(
        &self,
        vk_dev: &VulkanDevice,
        layout: vk::PipelineLayout,
        spirv: &[u32],
        entry: &str,
        wave_size: Option<u32>,
        uses_subgroup_size: bool,
        workgroup_size: [u32; 3],
    ) -> Result<vk::Pipeline> {
        let module = self.create_shader_module(vk_dev, spirv)?;
        let entry_c = CString::new(entry).unwrap_or_else(|_| CString::new("main").unwrap());
        let req_size = wave_size.unwrap_or(0);
        let can_force = req_size > 0
            && req_size >= vk_dev.features.min_subgroup_size
            && req_size <= vk_dev.features.max_subgroup_size;
        let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(req_size.clamp(
                vk_dev.features.min_subgroup_size.max(16),
                vk_dev.features.max_subgroup_size.max(32),
            ));

        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_c);
        if can_force {
            let wg_x = workgroup_size[0];
            if wg_x > 0 && wg_x.is_multiple_of(req_size) {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            stage = stage.push_next(&mut req_sg);
        } else if uses_subgroup_size {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE);
        }

        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let res = unsafe { vk_dev.device.create_compute_pipelines(self.cache, &[info], None) };
        unsafe { vk_dev.device.destroy_shader_module(module, None) };
        match res {
            Ok(mut pipes) => {
                PIPELINES_BUILT.fetch_add(1, Ordering::Relaxed);
                Ok(pipes.remove(0))
            }
            Err((_, e)) => {
                PIPELINES_REFUSED.fetch_add(1, Ordering::Relaxed);
                Err(e).context("vkCreateComputePipelines")
            }
        }
    }

    /// Creates a Vulkan 1.3 dynamic-rendering graphics pipeline, automatically
    /// disabling blending on integer (`*_UINT` / `*_SINT`) color attachments.
    #[allow(clippy::too_many_arguments)]
    pub fn create_graphics_pipeline(
        &self,
        vk_dev: &VulkanDevice,
        layout: vk::PipelineLayout,
        vs_spirv: &[u32],
        fs_spirv: &[u32],
        color_dxgi_formats: &[u32],
        depth_dxgi_format: Option<u32>,
        blend_states: &[vk::PipelineColorBlendAttachmentState],
        topology: vk::PrimitiveTopology,
    ) -> Result<vk::Pipeline> {
        let opts = GraphicsPipelineOptions {
            blends: blend_states.to_vec(),
            ..Default::default()
        };
        self.create_graphics_pipeline_ex(
            vk_dev,
            layout,
            vs_spirv,
            None,
            Some(fs_spirv),
            false,
            false,
            color_dxgi_formats,
            depth_dxgi_format,
            topology,
            &opts,
        )
    }

    /// Extended graphics pipeline builder supporting optional GS (rectangle lists),
    /// depth-only (no PS) pipelines, full rasterizer/depth/blend state, and
    /// `ALLOW_VARYING_SUBGROUP_SIZE` for shaders reading `SubgroupSize`.
    #[allow(clippy::too_many_arguments)]
    pub fn create_graphics_pipeline_ex(
        &self,
        vk_dev: &VulkanDevice,
        layout: vk::PipelineLayout,
        vs_spirv: &[u32],
        gs_spirv: Option<&[u32]>,
        fs_spirv: Option<&[u32]>,
        vs_uses_sg: bool,
        fs_uses_sg: bool,
        color_dxgi_formats: &[u32],
        depth_dxgi_format: Option<u32>,
        topology: vk::PrimitiveTopology,
        opts: &GraphicsPipelineOptions,
    ) -> Result<vk::Pipeline> {
        let mut owned_mods: Vec<vk::ShaderModule> = Vec::with_capacity(3);
        let vs_mod = self.create_shader_module(vk_dev, vs_spirv)?;
        owned_mods.push(vs_mod);
        let gs_mod = match gs_spirv {
            Some(w) => match self.create_shader_module(vk_dev, w) {
                Ok(m) => {
                    owned_mods.push(m);
                    Some(m)
                }
                Err(e) => {
                    for m in owned_mods {
                        unsafe { vk_dev.device.destroy_shader_module(m, None) };
                    }
                    return Err(e);
                }
            },
            None => None,
        };
        let fs_mod = match fs_spirv {
            Some(w) => match self.create_shader_module(vk_dev, w) {
                Ok(m) => {
                    owned_mods.push(m);
                    Some(m)
                }
                Err(e) => {
                    for m in owned_mods {
                        unsafe { vk_dev.device.destroy_shader_module(m, None) };
                    }
                    return Err(e);
                }
            },
            None => None,
        };

        let entry = c"main";
        let mut stages: Vec<vk::PipelineShaderStageCreateInfo<'_>> = Vec::with_capacity(3);
        let mut vs_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs_mod)
            .name(entry);
        if vs_uses_sg {
            vs_stage =
                vs_stage.flags(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE);
        }
        stages.push(vs_stage);

        if let Some(gm) = gs_mod {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(gm)
                    .name(entry),
            );
        }
        if let Some(fm) = fs_mod {
            let mut fs_stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fm)
                .name(entry);
            if fs_uses_sg {
                fs_stage =
                    fs_stage.flags(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE);
            }
            stages.push(fs_stage);
        }

        let res = self.finish_graphics_pipeline(
            vk_dev,
            layout,
            &stages,
            color_dxgi_formats,
            depth_dxgi_format,
            Some(topology),
            opts,
        );
        for m in owned_mods {
            unsafe { vk_dev.device.destroy_shader_module(m, None) };
        }
        res
    }

    /// Creates a Vulkan 1.3 mesh-shader graphics pipeline (`VK_EXT_mesh_shader`,
    /// native on Intel Arc B580 Xe2).
    #[allow(clippy::too_many_arguments)]
    pub fn create_mesh_pipeline(
        &self,
        vk_dev: &VulkanDevice,
        layout: vk::PipelineLayout,
        ms_spirv: &[u32],
        fs_spirv: Option<&[u32]>,
        ms_uses_sg: bool,
        fs_uses_sg: bool,
        color_dxgi_formats: &[u32],
        depth_dxgi_format: Option<u32>,
        opts: &GraphicsPipelineOptions,
    ) -> Result<vk::Pipeline> {
        if !vk_dev.features.has_mesh_shader {
            anyhow::bail!("VK_EXT_mesh_shader not supported on this device");
        }
        let mut owned_mods = Vec::with_capacity(2);
        let ms_mod = self.create_shader_module(vk_dev, ms_spirv)?;
        owned_mods.push(ms_mod);
        let fs_mod = match fs_spirv {
            Some(w) => match self.create_shader_module(vk_dev, w) {
                Ok(m) => {
                    owned_mods.push(m);
                    Some(m)
                }
                Err(e) => {
                    for m in owned_mods {
                        unsafe { vk_dev.device.destroy_shader_module(m, None) };
                    }
                    return Err(e);
                }
            },
            None => None,
        };
        let entry = c"main";
        let mut stages = Vec::with_capacity(2);
        let mut ms_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::MESH_EXT)
            .module(ms_mod)
            .name(entry);
        if ms_uses_sg {
            ms_stage =
                ms_stage.flags(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE);
        }
        stages.push(ms_stage);
        if let Some(fm) = fs_mod {
            let mut fs_stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fm)
                .name(entry);
            if fs_uses_sg {
                fs_stage =
                    fs_stage.flags(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE);
            }
            stages.push(fs_stage);
        }
        let res = self.finish_graphics_pipeline(
            vk_dev,
            layout,
            &stages,
            color_dxgi_formats,
            depth_dxgi_format,
            None,
            opts,
        );
        for m in owned_mods {
            unsafe { vk_dev.device.destroy_shader_module(m, None) };
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_graphics_pipeline(
        &self,
        vk_dev: &VulkanDevice,
        layout: vk::PipelineLayout,
        stages: &[vk::PipelineShaderStageCreateInfo<'_>],
        color_dxgi_formats: &[u32],
        depth_dxgi_format: Option<u32>,
        topology: Option<vk::PrimitiveTopology>,
        opts: &GraphicsPipelineOptions,
    ) -> Result<vk::Pipeline> {
        let color_formats: Vec<vk::Format> = color_dxgi_formats
            .iter()
            .map(|&f| dxgi_to_vk_format(f))
            .collect();
        let sanitized_blends = sanitize_color_blend_attachments(color_dxgi_formats, &opts.blends);

        let depth_fmt = depth_dxgi_format
            .filter(|&f| f != 0)
            .map(dxgi_to_vk_format)
            .filter(|&f| is_depth_format(f))
            .unwrap_or(vk::Format::UNDEFINED);
        let stencil_fmt = match depth_fmt {
            vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => depth_fmt,
            _ => vk::Format::UNDEFINED,
        };
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_fmt)
            .stencil_attachment_format(stencil_fmt);

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&opts.vertex_bindings)
            .vertex_attribute_descriptions(&opts.vertex_attributes);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(topology.unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST));
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(opts.polygon_mode)
            .cull_mode(opts.cull_mode)
            .front_face(opts.front_face)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_fmt != vk::Format::UNDEFINED && opts.depth_test)
            .depth_write_enable(depth_fmt != vk::Format::UNDEFINED && opts.depth_write)
            .depth_compare_op(opts.depth_compare)
            .stencil_test_enable(stencil_fmt != vk::Format::UNDEFINED && opts.stencil_test);
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&sanitized_blends);
        let has_gs = stages
            .iter()
            .any(|s| s.stage == vk::ShaderStageFlags::GEOMETRY);
        let allow_dyn_topo = topology.is_some() && !has_gs;
        let has_vb = topology.is_some() && !opts.vertex_bindings.is_empty();
        let dyn_states: Vec<vk::DynamicState> = {
            let mut v = vec![
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::BLEND_CONSTANTS,
                vk::DynamicState::STENCIL_REFERENCE,
            ];
            if has_vb {
                v.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
            }
            if allow_dyn_topo {
                v.push(vk::DynamicState::PRIMITIVE_TOPOLOGY);
            }
            v
        };
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(stages)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);
        if topology.is_some() {
            info = info
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly);
        }

        let res = unsafe { vk_dev.device.create_graphics_pipelines(self.cache, &[info], None) };
        match res {
            Ok(mut pipes) => {
                PIPELINES_BUILT.fetch_add(1, Ordering::Relaxed);
                Ok(pipes.remove(0))
            }
            Err((_, e)) => {
                PIPELINES_REFUSED.fetch_add(1, Ordering::Relaxed);
                Err(e).context("vkCreateGraphicsPipelines")
            }
        }
    }

    pub fn destroy(self, vk_dev: &VulkanDevice) {
        let _ = self.save_cache(vk_dev);
        // Drop sender so background workers exit cleanly.
        let _ = self
            .worker_tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        unsafe { vk_dev.device.destroy_pipeline_cache(self.cache, None) };
    }
}

/// Sanitizes Vulkan color blend attachment states for Intel Arc B580 / Mesa ANV:
/// forces `blend_enable = VK_FALSE` on any integer format (`*_UINT` / `*_SINT`).
pub fn sanitize_color_blend_attachments(
    dxgi_formats: &[u32],
    requested: &[vk::PipelineColorBlendAttachmentState],
) -> Vec<vk::PipelineColorBlendAttachmentState> {
    dxgi_formats
        .iter()
        .enumerate()
        .map(|(i, &fmt)| {
            let mut st = requested.get(i).copied().unwrap_or_else(|| {
                vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA)
            });
            if is_integer_dxgi_format(fmt) {
                st.blend_enable = vk::FALSE;
            }
            st
        })
        .collect()
}

pub fn cache_path_for_test(dir: &Path) -> PathBuf {
    dir.join("vk_pipeline.cache")
}
