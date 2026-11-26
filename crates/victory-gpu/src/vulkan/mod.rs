//! Native Linux Vulkan 1.3 backend for Intel Arc B580 (Xe2 / Mesa ANV).
//!
//! Replaces the Windows D3D12/DXGI host backend on `target_os = "linux"` with:
//! - Direct `ash` Vulkan 1.3 device selection (`vendorID == 0x8086`, Arc B580)
//! - Strict 12 GB VRAM budget (`DEVICE_LOCAL` VRAM vs host RAM staging rings)
//! - Timeline semaphores (`VK_KHR_timeline_semaphore`) + `vkQueueSubmit2`
//! - Pure-Rust `naga` WGSL -> SPIR-V internal shaders (zero `d3dcompiler_47.dll`)
//! - `libvkd3d-shader.so.1` DXIL -> SPIR-V translation for `victory-shader` output
//! - Persistent `VkPipelineCache` + 8 MiB stack compiler workers + Wave32 control
//! - Live `[B580-PROFILE]` telemetry backed by `VK_EXT_memory_budget`

pub mod device;
pub mod memory;
pub mod pipeline;
pub mod replay;
pub mod shaders;
pub mod texture;
pub mod window;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result};
use ash::vk;

use self::device::VulkanDevice;
use self::memory::{DeviceBuffer, HostBuffer, StagingRing};
use self::pipeline::PipelineManager;
use self::shaders::InternalShaders;

static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

#[allow(dead_code)]
pub(crate) fn fail(what: &str) -> ! {
    if let Some(f) = ON_FAILURE.get() {
        f(what)
    }
    eprintln!("VIctory(vulkan): fatal GPU error: {what}");
    std::process::abort()
}

/// Bindless descriptor set layouts matching `victory-shader/src/spirv.rs`:
/// - Set 0: root CBVs (`binding 0..31`) & root SRVs (`binding 32..63`)
/// - Set 1: static samplers (`binding 0..15`)
/// - Set 2: bindless SRV/UAV images & storage buffers (`VK_EXT_descriptor_indexing`)
pub struct BindlessLayouts {
    pub set0_root: vk::DescriptorSetLayout,
    pub set1_samplers: vk::DescriptorSetLayout,
    pub set2_bindless: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub descriptor_pool: vk::DescriptorPool,
}

impl BindlessLayouts {
    pub fn new(vk_dev: &VulkanDevice) -> Result<Self> {
        // Set 0: root CBVs & root SRVs
        let mut s0_bindings = Vec::with_capacity(64);
        for i in 0..32u32 {
            s0_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL),
            );
        }
        for i in 0..32u32 {
            s0_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(32 + i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL),
            );
        }
        let set0_root = unsafe {
            vk_dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&s0_bindings),
                None,
            )
        }
        .context("create set0 root layout")?;

        // Set 1: immediate/static samplers
        let s1_bindings: Vec<_> = (0..16u32)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL)
            })
            .collect();
        let set1_samplers = unsafe {
            vk_dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&s1_bindings),
                None,
            )
        }
        .context("create set1 sampler layout")?;

        // Set 2: bindless ResourceDescriptorHeap arrays (PARTIALLY_BOUND + UPDATE_AFTER_BIND)
        const BINDLESS_SLOTS: u32 = 4096;
        let s2_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(BINDLESS_SLOTS)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(BINDLESS_SLOTS)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(BINDLESS_SLOTS)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(BINDLESS_SLOTS)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];
        let bflags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND; 4];
        let mut ext_flags =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bflags);
        let set2_bindless = unsafe {
            vk_dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .bindings(&s2_bindings)
                    .push_next(&mut ext_flags),
                None,
            )
        }
        .context("create set2 bindless layout")?;

        let set_layouts = [set0_root, set1_samplers, set2_bindless];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .offset(0)
            .size(128)];
        let pipeline_layout = unsafe {
            vk_dev.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )
        }
        .context("vkCreatePipelineLayout(bindless)")?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 512,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: BINDLESS_SLOTS * 2 + 512,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: BINDLESS_SLOTS,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: BINDLESS_SLOTS,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 256,
            },
        ];
        let descriptor_pool = unsafe {
            vk_dev.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(64)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .context("vkCreateDescriptorPool(bindless)")?;

        Ok(Self {
            set0_root,
            set1_samplers,
            set2_bindless,
            pipeline_layout,
            descriptor_pool,
        })
    }

    pub fn destroy(self, vk_dev: &VulkanDevice) {
        unsafe {
            vk_dev.device.destroy_descriptor_pool(self.descriptor_pool, None);
            vk_dev.device.destroy_pipeline_layout(self.pipeline_layout, None);
            vk_dev.device.destroy_descriptor_set_layout(self.set2_bindless, None);
            vk_dev.device.destroy_descriptor_set_layout(self.set1_samplers, None);
            vk_dev.device.destroy_descriptor_set_layout(self.set0_root, None);
        }
    }
}

/// Live `[B580-PROFILE]` telemetry emitted every 2 seconds on native Linux using
/// real VRAM numbers from `VK_EXT_memory_budget`.
pub struct ProfileCounters {
    pub frames: AtomicU64,
    pub draws: AtomicU64,
    pub drop_pso: AtomicU64,
    pub drop_indirect: AtomicU64,
    pub tex_uploads: AtomicU64,
    pub card_copies: AtomicU64,
    pub last_report: Mutex<(Instant, u64)>,
}

impl Default for ProfileCounters {
    fn default() -> Self {
        Self {
            frames: AtomicU64::new(0),
            draws: AtomicU64::new(0),
            drop_pso: AtomicU64::new(0),
            drop_indirect: AtomicU64::new(0),
            tex_uploads: AtomicU64::new(0),
            card_copies: AtomicU64::new(0),
            last_report: Mutex::new((Instant::now(), 0)),
        }
    }
}

/// Process-wide native Vulkan 1.3 host GPU runtime.
pub struct VulkanHost {
    pub vk_dev: VulkanDevice,
    pub timeline: vk::Semaphore,
    pub timeline_value: AtomicU64,
    pub cmd_pool: Mutex<vk::CommandPool>,
    pub staging: Mutex<StagingRing>,
    pub shaders: InternalShaders,
    pub pipelines: PipelineManager,
    pub bindless: BindlessLayouts,
    pub profile: ProfileCounters,
}

impl VulkanHost {
    pub fn init(headless: bool) -> Result<Self> {
        let exts = if headless {
            Vec::new()
        } else {
            window::required_instance_extensions()
        };
        let vk_dev = VulkanDevice::new(&exts)?;

        let mut tl_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let timeline = unsafe {
            vk_dev
                .device
                .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl_type), None)
        }
        .context("vkCreateSemaphore(TIMELINE)")?;

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(vk_dev.graphics_queue_family)
            .flags(
                vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER
                    | vk::CommandPoolCreateFlags::TRANSIENT,
            );
        let cmd_pool = unsafe { vk_dev.device.create_command_pool(&pool_info, None) }
            .context("vkCreateCommandPool")?;

        let staging_mb = std::env::var("VICTORY_STAGING_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(64)
            .clamp(8, 512);
        let staging = StagingRing::new(&vk_dev, 3, staging_mb << 20)?;
        let shaders = InternalShaders::compile_all().map_err(anyhow::Error::msg)?;
        let pipelines = PipelineManager::new(&vk_dev, None)?;
        let bindless = BindlessLayouts::new(&vk_dev)?;

        Ok(Self {
            vk_dev,
            timeline,
            timeline_value: AtomicU64::new(0),
            cmd_pool: Mutex::new(cmd_pool),
            staging: Mutex::new(staging),
            shaders,
            pipelines,
            bindless,
            profile: ProfileCounters::default(),
        })
    }

    /// Submits a one-shot command buffer using Vulkan 1.3 `vkQueueSubmit2` +
    /// `VK_KHR_timeline_semaphore` and waits for its exact timeline signal.
    pub fn run_oneshot(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<u64> {
        let pool = self.cmd_pool.lock().unwrap_or_else(|e| e.into_inner());
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(*pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.vk_dev.device.allocate_command_buffers(&alloc) }
            .context("vkAllocateCommandBuffers")?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { self.vk_dev.device.begin_command_buffer(cmd, &begin) }
            .context("vkBeginCommandBuffer")?;
        record(cmd);
        unsafe { self.vk_dev.device.end_command_buffer(cmd) }.context("vkEndCommandBuffer")?;

        let signal_val = self.timeline_value.fetch_add(1, Ordering::AcqRel) + 1;
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let sig_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline)
            .value(signal_val)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&sig_infos);

        {
            let queue = self.vk_dev.graphics_queue.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { self.vk_dev.device.queue_submit2(*queue, &[submit], vk::Fence::null()) }
                .context("vkQueueSubmit2")?;
        }
        let sems = [self.timeline];
        let vals = [signal_val];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe { self.vk_dev.device.wait_semaphores(&wait, u64::MAX) }
            .context("vkWaitSemaphores")?;
        unsafe { self.vk_dev.device.free_command_buffers(*pool, &[cmd]) };
        Ok(signal_val)
    }

    /// Emits `[B580-PROFILE]` every 2 seconds when `VICTORY_PROFILE_FRAME=1`.
    pub fn tick_profile_frame(&self) {
        let f = self.profile.frames.fetch_add(1, Ordering::Relaxed) + 1;
        if !std::env::var_os("VICTORY_PROFILE_FRAME").is_some_and(|v| v == "1") {
            return;
        }
        let mut last = self.profile.last_report.lock().unwrap_or_else(|e| e.into_inner());
        let elapsed = last.0.elapsed();
        if elapsed.as_secs_f64() < 2.0 {
            return;
        }
        let df = f.saturating_sub(last.1).max(1);
        let secs = elapsed.as_secs_f64();
        let fps = df as f64 / secs;
        let ms = (secs * 1000.0) / df as f64;
        *last = (Instant::now(), f);

        let (vram_used_mb, vram_budget_mb) = self
            .vk_dev
            .video_memory()
            .map(|m| (m[0] >> 20, m[1] >> 20))
            .unwrap_or((0, 0));
        tracing::info!(
            "[B580-PROFILE] native-vulkan fps={fps:.1} ms={ms:.1} vram={vram_used_mb}/{vram_budget_mb}MB \
             draws={} drop_pso={} drop_indirect={} tex_up={} card_copies={} pso_built={} pso_refused={}",
            self.profile.draws.swap(0, Ordering::Relaxed) / df,
            self.profile.drop_pso.load(Ordering::Relaxed),
            self.profile.drop_indirect.load(Ordering::Relaxed),
            self.profile.tex_uploads.swap(0, Ordering::Relaxed),
            self.profile.card_copies.swap(0, Ordering::Relaxed),
            pipeline::pipelines_built(),
            pipeline::pipelines_refused(),
        );
    }

    pub fn save_pipeline_cache(&self) {
        let _ = self.pipelines.save_cache(&self.vk_dev);
    }

    /// Runs our `INPLACE_COPY_WGSL` (`data[2] = data[0] + data[1]`) directly on
    /// the Arc B580 GPU via `vkQueueSubmit2` + timeline semaphore to verify the
    /// complete Vulkan compute path end-to-end.
    pub fn self_test_compute(&self, a: u32, b: u32) -> Result<u32> {
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let ds_layout = unsafe {
            self.vk_dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )
        }
        .context("self_test ds_layout")?;
        let pipe_layout = unsafe {
            self.vk_dev.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[ds_layout]),
                None,
            )
        }
        .context("self_test pipe_layout")?;
        let pipe = self.pipelines.create_compute_pipeline(
            &self.vk_dev,
            pipe_layout,
            &self.shaders.inplace_copy,
            "main",
            true,
        )?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
        }];
        let pool = unsafe {
            self.vk_dev.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }?;
        let dset = unsafe {
            self.vk_dev.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[ds_layout]),
            )
        }?[0];

        let mut host_io = HostBuffer::new(
            &self.vk_dev,
            4096,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?;
        let gpu_buf = DeviceBuffer::new(
            &self.vk_dev,
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        )?;

        host_io.as_mut_slice()[0..4].copy_from_slice(&a.to_le_bytes());
        host_io.as_mut_slice()[4..8].copy_from_slice(&b.to_le_bytes());
        host_io.as_mut_slice()[8..12].copy_from_slice(&0u32.to_le_bytes());

        let buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(gpu_buf.buffer)
            .offset(0)
            .range(16)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buf_info);
        unsafe { self.vk_dev.device.update_descriptor_sets(&[write], &[]) };

        let dev = &self.vk_dev.device;
        let _ = self.run_oneshot(|cmd| unsafe {
            let copy = [vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: 16,
            }];
            dev.cmd_copy_buffer(cmd, host_io.buffer, gpu_buf.buffer, &copy);
            let b1 = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b1));
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe_layout,
                0,
                &[dset],
                &[],
            );
            dev.cmd_dispatch(cmd, 1, 1, 1);
            let b2 = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b2));
            dev.cmd_copy_buffer(cmd, gpu_buf.buffer, host_io.buffer, &copy);
        })?;

        let result = u32::from_le_bytes(host_io.as_slice()[8..12].try_into().unwrap());
        gpu_buf.destroy(&self.vk_dev);
        host_io.destroy(&self.vk_dev);
        unsafe {
            self.vk_dev.device.destroy_descriptor_pool(pool, None);
            self.vk_dev.device.destroy_pipeline(pipe, None);
            self.vk_dev.device.destroy_pipeline_layout(pipe_layout, None);
            self.vk_dev.device.destroy_descriptor_set_layout(ds_layout, None);
        }
        Ok(result)
    }
}

static HOST: OnceLock<Option<VulkanHost>> = OnceLock::new();

/// Returns the lazily-initialized native Linux Vulkan host GPU runtime.
pub fn host() -> Option<&'static VulkanHost> {
    HOST.get_or_init(|| match VulkanHost::init(false) {
        Ok(h) => Some(h),
        Err(e) => {
            tracing::warn!(error = %e, "native Vulkan host init failed (trying headless)");
            VulkanHost::init(true).ok()
        }
    })
    .as_ref()
}

pub fn save_pipeline_cache() {
    if let Some(h) = HOST.get().and_then(|o| o.as_ref()) {
        h.save_pipeline_cache();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use self::pipeline::sanitize_color_blend_attachments;

    #[test]
    fn integer_render_target_blend_sanitization_disables_blend_for_r8_uint() {
        let on = vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        // DXGI 28 = R8G8B8A8_UNORM (blend allowed), 62 = R8_UINT (integer: blend forbidden!)
        let sanitized = sanitize_color_blend_attachments(&[28, 62], &[on, on]);
        assert_eq!(sanitized[0].blend_enable, vk::TRUE);
        assert_eq!(sanitized[1].blend_enable, vk::FALSE);
    }

    #[test]
    fn arc_b580_native_vulkan_device_budget_and_wgsl_compute_dispatch() {
        let host = VulkanHost::init(true).expect("native Vulkan 1.3 init on Intel Arc B580");
        assert_eq!(
            host.vk_dev.features.vendor_id,
            device::INTEL_VENDOR_ID,
            "must select Intel Arc GPU, got {}",
            host.vk_dev.features.device_name
        );
        assert!(
            host.vk_dev.features.max_subgroup_size <= 32,
            "Intel Xe2 subgroup size must be <= 32"
        );
        assert_ne!(
            host.vk_dev.device_local_mem_type, host.vk_dev.host_upload_mem_type,
            "staging/upload heap must stay separate from pure DEVICE_LOCAL 12 GB VRAM"
        );
        let mem = host
            .vk_dev
            .video_memory()
            .expect("VK_EXT_memory_budget must report live VRAM on Mesa ANV");
        assert!(
            mem[1] >= (8u64 << 30),
            "expected >= 8 GiB VRAM budget on Arc B580, got {} MiB",
            mem[1] >> 20
        );
        // Run real naga-compiled WGSL compute shader on the Arc B580 GPU!
        let sum = host
            .self_test_compute(0x1337, 0x4200)
            .expect("Vulkan compute dispatch on Arc B580");
        assert_eq!(sum, 0x1337 + 0x4200);
    }
}
