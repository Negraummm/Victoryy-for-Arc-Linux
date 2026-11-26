//! Persistent `VkPipelineCache`, 8 MiB-stack parallel compilation workers,
//! Wave32 subgroup-size control for Xe2 compute pipelines, and automatic
//! integer render-target blend sanitization (`*_UINT` / `*_SINT`).

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};
use ash::vk;

use super::device::VulkanDevice;
use super::texture::{dxgi_to_vk_format, is_integer_dxgi_format};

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
    home.join(".cache/victory-native-b580/vk_pipeline.cache")
}

pub fn pipelines_built() -> u64 {
    PIPELINES_BUILT.load(Ordering::Relaxed)
}

pub fn pipelines_refused() -> u64 {
    PIPELINES_REFUSED.load(Ordering::Relaxed)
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
                "loaded persistent Vulkan pipeline cache"
            );
        }

        // Spawn dedicated background compiler workers with 8 MiB stacks.
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send + 'static>>();
        let rx = Arc::new(Mutex::new(rx));
        let workers = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 6))
            .unwrap_or(2);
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
        if let Some(tx) = self.worker_tx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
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
    pub fn create_shader_module(&self, vk_dev: &VulkanDevice, words: &[u32]) -> Result<vk::ShaderModule> {
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        unsafe { vk_dev.device.create_shader_module(&info, None) }
            .context("vkCreateShaderModule")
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
        let module = self.create_shader_module(vk_dev, spirv)?;
        let entry_c = CString::new(entry).unwrap_or_else(|_| CString::new("main").unwrap());
        let mut req_sg =
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(32);

        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_c);
        if require_wave32
            && vk_dev.features.min_subgroup_size <= 32
            && vk_dev.features.max_subgroup_size >= 32
        {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(&mut req_sg);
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
    /// disabling blending on integer (`*_UINT` / `*_SINT`) color attachments
    /// (e.g., `R8_UINT`) as required by Vulkan & Mesa ANV.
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
        let vs_mod = self.create_shader_module(vk_dev, vs_spirv)?;
        let fs_mod = match self.create_shader_module(vk_dev, fs_spirv) {
            Ok(m) => m,
            Err(e) => {
                unsafe { vk_dev.device.destroy_shader_module(vs_mod, None) };
                return Err(e);
            }
        };

        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs_mod)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_mod)
                .name(entry),
        ];

        let color_formats: Vec<vk::Format> = color_dxgi_formats
            .iter()
            .map(|&f| dxgi_to_vk_format(f))
            .collect();
        let sanitized_blends = sanitize_color_blend_attachments(color_dxgi_formats, blend_states);

        let depth_fmt = depth_dxgi_format
            .filter(|&f| f != 0)
            .map(dxgi_to_vk_format)
            .unwrap_or(vk::Format::UNDEFINED);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_fmt);

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(topology);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_fmt != vk::Format::UNDEFINED)
            .depth_write_enable(depth_fmt != vk::Format::UNDEFINED)
            .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&sanitized_blends);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);

        let res = unsafe { vk_dev.device.create_graphics_pipelines(self.cache, &[info], None) };
        unsafe {
            vk_dev.device.destroy_shader_module(vs_mod, None);
            vk_dev.device.destroy_shader_module(fs_mod, None);
        }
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
        let _ = self.worker_tx.lock().unwrap_or_else(|e| e.into_inner()).take();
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
