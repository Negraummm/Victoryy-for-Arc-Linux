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
pub mod hazard;
pub mod memory;
pub mod pipeline;
pub mod replay;
pub mod rt_probe;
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
pub const MAX_FRAMES_IN_FLIGHT: usize = 2;

struct SubmitSlot {
    pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
}

struct SubmitRing {
    slots: Vec<SubmitSlot>,
    tracker: memory::FlightSlotTracker,
}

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

/// Bindless descriptor set layouts matching `victory-shader/src/spirv.rs` 1:1:
/// - Push constants: 256 bytes (`0..128` VS/MS/CS, `128..256` PS)
/// - Set 0: root CBVs (`0..32`), root SRVs (`32..64`), root UAVs (`64..96`),
///   `SLOT_STRIDES` (`96`), `SLOT_MEMORY` (`97`), `SLOT_FAULTS` (`98`)
/// - Set 1: static samplers (`0..32` VS/MS/CS, `32..64` PS)
/// - Set 2: SM 6.6 `ResourceDescriptorHeap[]` / `SamplerDescriptorHeap[]` bindless arrays
pub struct BindlessLayouts {
    pub set0_root: vk::DescriptorSetLayout,
    pub set1_samplers: vk::DescriptorSetLayout,
    pub set2_bindless: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub descriptor_pool: vk::DescriptorPool,
    pub global_set0: vk::DescriptorSet,
    pub global_set1: vk::DescriptorSet,
    pub global_set2: vk::DescriptorSet,
    pub view_slots: u32,
    pub sampler_slots: u32,
    pub null_buffer: DeviceBuffer,
    pub null_buffer_view: vk::BufferView,
    pub null_image: vk::Image,
    pub null_image_mem: vk::DeviceMemory,
    pub null_image_view: vk::ImageView,
    pub null_sampler: vk::Sampler,
    pub strides_buffer: HostBuffer,
}

impl BindlessLayouts {
    pub fn set_view_stride(&self, slot: u32, stride: u32) {
        if slot < self.view_slots {
            let off = (slot as usize) * 4;
            // SAFETY: `strides_buffer` is persistently mapped for `view_slots * 4` bytes.
            unsafe {
                self.strides_buffer
                    .mapped
                    .as_ptr()
                    .add(off)
                    .cast::<u32>()
                    .write_unaligned(stride);
            }
        }
    }

    pub fn new(vk_dev: &VulkanDevice, cmd_pool: vk::CommandPool) -> Result<Self> {
        use victory_shader::spirv::{
            BINDLESS_CBV_BUFFERS, BINDLESS_SAMPLED_IMAGES, BINDLESS_SAMPLERS, BINDLESS_SRV_BUFFERS,
            BINDLESS_SRV_TEXEL_BUFFERS, BINDLESS_STORAGE_IMAGES, BINDLESS_UAV_BUFFERS,
            BINDLESS_UAV_TEXEL_BUFFERS, PUSH_CONSTANT_BYTES, ROOT_BINDING_FAULTS,
            ROOT_BINDING_MEMORY, ROOT_BINDING_STRIDES, ROOT_CBV_BASE, ROOT_SRV_BASE, ROOT_UAV_BASE,
            SET_ROOT_BINDING_COUNT, SET_SAMPLERS_COUNT,
        };

        let view_slots: u32 = std::env::var("VICTORY_BINDLESS_SLOTS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(1_310_720)
            .clamp(4096, 2_097_152);
        let sampler_slots: u32 = 2048;

        // Clamp translated shaders' heap accesses to our last bindless slot (`view_slots - 1`)
        // which stays bound to valid zero/dummy descriptors so OOB indices never GPU-fault.
        victory_shader::emit::set_view_heap_limit(view_slots - 1);

        let strides_buffer = HostBuffer::new(
            vk_dev,
            u64::from(view_slots) * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        unsafe {
            std::ptr::write_bytes(strides_buffer.mapped.as_ptr(), 0, (view_slots as usize) * 4);
        }

        // Set 0: root CBVs (0..32), root SRVs (32..64), root UAVs (64..96),
        // SLOT_STRIDES (96), SLOT_MEMORY (97), SLOT_FAULTS (98).
        let mut s0_bindings = Vec::with_capacity(SET_ROOT_BINDING_COUNT as usize);
        for i in 0..32u32 {
            s0_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(ROOT_CBV_BASE + i)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL),
            );
        }
        for i in 0..32u32 {
            s0_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(ROOT_SRV_BASE + i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL),
            );
        }
        for i in 0..32u32 {
            s0_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(ROOT_UAV_BASE + i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL),
            );
        }
        for b in [
            ROOT_BINDING_STRIDES,
            ROOT_BINDING_MEMORY,
            ROOT_BINDING_FAULTS,
        ] {
            s0_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL),
            );
        }
        let s0_flags = vec![
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
            s0_bindings.len()
        ];
        let mut s0_ext =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&s0_flags);
        let set0_root = unsafe {
            vk_dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .bindings(&s0_bindings)
                    .push_next(&mut s0_ext),
                None,
            )
        }
        .context("create set0 root layout")?;

        // Set 1: per-stage immediate/static samplers (0..32 VS/MS/CS, 32..64 PS)
        let s1_bindings: Vec<_> = (0..SET_SAMPLERS_COUNT)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL)
            })
            .collect();
        let s1_flags = vec![
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
            s1_bindings.len()
        ];
        let mut s1_ext =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&s1_flags);
        let set1_samplers = unsafe {
            vk_dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .bindings(&s1_bindings)
                    .push_next(&mut s1_ext),
                None,
            )
        }
        .context("create set1 sampler layout")?;

        // Set 2: bindless SM 6.6 ResourceDescriptorHeap[] / SamplerDescriptorHeap[]
        let s2_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_SAMPLED_IMAGES)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_SRV_BUFFERS)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_STORAGE_IMAGES)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_UAV_BUFFERS)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_SRV_TEXEL_BUFFERS)
                .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_UAV_TEXEL_BUFFERS)
                .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_SAMPLERS)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(sampler_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_CBV_BUFFERS)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(view_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];
        let bflags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND; 8];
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
            .size(PUSH_CONSTANT_BYTES)];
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
                descriptor_count: view_slots * 3 + 1024,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: view_slots,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: view_slots,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                descriptor_count: view_slots,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                descriptor_count: view_slots,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: sampler_slots + 512,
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

        let alloc_sets = unsafe {
            vk_dev.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .context("allocate global bindless descriptor sets")?;
        let (global_set0, global_set1, global_set2) = (alloc_sets[0], alloc_sets[1], alloc_sets[2]);

        // Allocate valid zeroed dummy buffer, 1x1 dummy image, and default sampler so
        // unbound root slots & clamped heap slots never read invalid descriptors.
        let null_buffer = DeviceBuffer::new(
            vk_dev,
            65536,
            vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
                | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let null_buffer_view = unsafe {
            vk_dev.device.create_buffer_view(
                &vk::BufferViewCreateInfo::default()
                    .buffer(null_buffer.buffer)
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .offset(0)
                    .range(65536),
                None,
            )
        }
        .context("create null VkBufferView")?;

        let null_image = unsafe {
            vk_dev.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::STORAGE
                            | vk::ImageUsageFlags::TRANSFER_DST,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .context("create null VkImage")?;
        let req = unsafe { vk_dev.device.get_image_memory_requirements(null_image) };
        let mem_type = vk_dev
            .find_memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            )
            .ok_or_else(|| anyhow::anyhow!("no DEVICE_LOCAL memory for null VkImage"))?;
        let null_image_mem = unsafe {
            vk_dev.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
        }
        .context("allocate null VkImage memory")?;
        unsafe {
            vk_dev
                .device
                .bind_image_memory(null_image, null_image_mem, 0)
        }?;
        let null_image_view = unsafe {
            vk_dev.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(null_image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .context("create null VkImageView")?;

        let null_sampler = unsafe {
            vk_dev.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(vk::LOD_CLAMP_NONE),
                None,
            )
        }
        .context("create null VkSampler")?;

        // Zero-fill `null_buffer` and transition `null_image` to GENERAL layout once at startup.
        {
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = unsafe { vk_dev.device.allocate_command_buffers(&alloc) }?[0];
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                vk_dev.device.begin_command_buffer(cmd, &begin)?;
                vk_dev
                    .device
                    .cmd_fill_buffer(cmd, null_buffer.buffer, 0, 65536, 0);
                let to_dst = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(null_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })];
                vk_dev.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );
                let clear = vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                };
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                vk_dev.device.cmd_clear_color_image(
                    cmd,
                    null_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
                let to_gen = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(null_image)
                    .subresource_range(range)];
                vk_dev.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_gen),
                );
                vk_dev.device.end_command_buffer(cmd)?;
                let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let submit = vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos);
                let queue = vk_dev
                    .graphics_queue
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                vk_dev
                    .device
                    .queue_submit2(*queue, &[submit], vk::Fence::null())?;
                vk_dev.device.queue_wait_idle(*queue)?;
                vk_dev.device.free_command_buffers(cmd_pool, &[cmd]);
            }
        }

        // Populate all Set 0 bindings, all Set 1 bindings, and Set 2 sentinel slots (0 & null_slot).
        let buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(null_buffer.buffer)
            .offset(0)
            .range(65536)];
        let strides_info = [vk::DescriptorBufferInfo::default()
            .buffer(strides_buffer.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let img_info = [vk::DescriptorImageInfo::default()
            .image_view(null_image_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let samp_info = [vk::DescriptorImageInfo::default().sampler(null_sampler)];
        let texel_views = [null_buffer_view];

        let mut writes: Vec<vk::WriteDescriptorSet<'_>> = Vec::with_capacity(200);
        for i in 0..32u32 {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set0)
                    .dst_binding(ROOT_CBV_BASE + i)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&buf_info),
            );
        }
        for i in 32..SET_ROOT_BINDING_COUNT {
            let info = if i == ROOT_BINDING_STRIDES {
                &strides_info
            } else {
                &buf_info
            };
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set0)
                    .dst_binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info),
            );
        }
        for i in 0..SET_SAMPLERS_COUNT {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set1)
                    .dst_binding(i)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&samp_info),
            );
        }
        let null_slot = view_slots - 1;
        for slot in [0u32, null_slot] {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set2)
                    .dst_binding(BINDLESS_SAMPLED_IMAGES)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&img_info),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set2)
                    .dst_binding(BINDLESS_SRV_BUFFERS)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set2)
                    .dst_binding(BINDLESS_STORAGE_IMAGES)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&img_info),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set2)
                    .dst_binding(BINDLESS_UAV_BUFFERS)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set2)
                    .dst_binding(BINDLESS_SRV_TEXEL_BUFFERS)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                    .texel_buffer_view(&texel_views),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set2)
                    .dst_binding(BINDLESS_UAV_TEXEL_BUFFERS)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                    .texel_buffer_view(&texel_views),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set2)
                    .dst_binding(BINDLESS_CBV_BUFFERS)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
            );
        }
        for slot in [0u32, sampler_slots - 1] {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(global_set2)
                    .dst_binding(BINDLESS_SAMPLERS)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&samp_info),
            );
        }
        unsafe { vk_dev.device.update_descriptor_sets(&writes, &[]) };

        Ok(Self {
            set0_root,
            set1_samplers,
            set2_bindless,
            pipeline_layout,
            descriptor_pool,
            global_set0,
            global_set1,
            global_set2,
            view_slots,
            sampler_slots,
            null_buffer,
            null_buffer_view,
            null_image,
            null_image_mem,
            null_image_view,
            null_sampler,
            strides_buffer,
        })
    }

    pub fn destroy(self, vk_dev: &VulkanDevice) {
        self.strides_buffer.destroy(vk_dev);
        self.null_buffer.destroy(vk_dev);
        unsafe {
            vk_dev.device.destroy_sampler(self.null_sampler, None);
            vk_dev.device.destroy_image_view(self.null_image_view, None);
            vk_dev.device.destroy_image(self.null_image, None);
            vk_dev.device.free_memory(self.null_image_mem, None);
            vk_dev
                .device
                .destroy_buffer_view(self.null_buffer_view, None);
            vk_dev
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            vk_dev
                .device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            vk_dev
                .device
                .destroy_descriptor_set_layout(self.set2_bindless, None);
            vk_dev
                .device
                .destroy_descriptor_set_layout(self.set1_samplers, None);
            vk_dev
                .device
                .destroy_descriptor_set_layout(self.set0_root, None);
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
    pub skip_rt: AtomicU64,
    pub skip_ib: AtomicU64,
    pub skip_stage: AtomicU64,
    pub skip_kind: AtomicU64,
    pub tex_uploads: AtomicU64,
    pub card_copies: AtomicU64,
    pub replay_ns: AtomicU64,
    pub staging_ns: AtomicU64,
    pub tex_sync_ns: AtomicU64,
    pub desc_sync_ns: AtomicU64,
    pub submit_wait_ns: AtomicU64,
    pub present_ns: AtomicU64,
    pub barrier_count: AtomicU64,
    pub dispatches: AtomicU64,
    pub last_report: Mutex<(Instant, u64)>,
}

impl Default for ProfileCounters {
    fn default() -> Self {
        Self {
            frames: AtomicU64::new(0),
            draws: AtomicU64::new(0),
            drop_pso: AtomicU64::new(0),
            drop_indirect: AtomicU64::new(0),
            skip_rt: AtomicU64::new(0),
            skip_ib: AtomicU64::new(0),
            skip_stage: AtomicU64::new(0),
            skip_kind: AtomicU64::new(0),
            tex_uploads: AtomicU64::new(0),
            card_copies: AtomicU64::new(0),
            replay_ns: AtomicU64::new(0),
            staging_ns: AtomicU64::new(0),
            tex_sync_ns: AtomicU64::new(0),
            desc_sync_ns: AtomicU64::new(0),
            submit_wait_ns: AtomicU64::new(0),
            present_ns: AtomicU64::new(0),
            barrier_count: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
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
    pipelined_submits: Mutex<SubmitRing>,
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
            vk_dev.device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut tl_type),
                None,
            )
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
            .unwrap_or(128)
            .clamp(8, 512);
        let staging = StagingRing::new(&vk_dev, 3, staging_mb << 20)?;
        let shaders = InternalShaders::compile_all().map_err(anyhow::Error::msg)?;
        let pipelines = PipelineManager::new(&vk_dev, None)?;
        let bindless = BindlessLayouts::new(&vk_dev, cmd_pool)?;

        let mut pipelined = SubmitRing {
            slots: Vec::new(),
            tracker: memory::FlightSlotTracker::new(MAX_FRAMES_IN_FLIGHT),
        };
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            let pool = unsafe { vk_dev.device.create_command_pool(&pool_info, None) }
                .context("vkCreateCommandPool(in-flight slot)")?;
            let command_buffer = unsafe {
                vk_dev.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }?[0];
            pipelined.slots.push(SubmitSlot {
                pool,
                command_buffer,
            });
        }

        Ok(Self {
            vk_dev,
            timeline,
            timeline_value: AtomicU64::new(0),
            cmd_pool: Mutex::new(cmd_pool),
            pipelined_submits: Mutex::new(pipelined),
            staging: Mutex::new(staging),
            shaders,
            pipelines,
            bindless,
            profile: ProfileCounters::default(),
        })
    }

    pub fn pipelined_submit_enabled() -> bool {
        std::env::var_os("VICTORY_PIPELINED_SUBMIT").is_some_and(|v| v == "1")
            && !std::env::var_os("VICTORY_SYNC_SUBMIT").is_some_and(|v| v == "1")
    }

    /// Waits only for the slot being recycled and resets its pool after retirement.
    pub fn begin_pipelined_slot(&self) -> Result<Option<usize>> {
        if !Self::pipelined_submit_enabled() {
            return Ok(None);
        }
        let mut ring = self
            .pipelined_submits
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let needed = ring.tracker.required_value();
        let mut completed = unsafe {
            self.vk_dev
                .device
                .get_semaphore_counter_value(self.timeline)
        }
        .unwrap_or(0);
        if needed > completed {
            let wait_started = replay::timing_enabled().then(Instant::now);
            let semaphores = [self.timeline];
            let values = [needed];
            let wait = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            unsafe { self.vk_dev.device.wait_semaphores(&wait, u64::MAX) }
                .context("vkWaitSemaphores(in-flight slot)")?;
            completed = needed;
            if let Some(t) = wait_started {
                self.profile.submit_wait_ns.fetch_add(
                    t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    Ordering::Relaxed,
                );
            }
        }
        let index = ring
            .tracker
            .acquire_if_complete(completed)
            .context("flight slot reused before retirement")?;
        let slot = &ring.slots[index];
        unsafe {
            self.vk_dev
                .device
                .reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())
        }
        .context("vkResetCommandPool(in-flight slot)")?;
        Ok(Some(index))
    }

    /// Records and queues a replay submission without waiting for its completion.
    /// The command pool is retained until `begin_pipelined_slot` observes retirement.
    pub fn run_oneshot_pipelined(
        &self,
        slot_index: usize,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<u64> {
        let mut ring = self
            .pipelined_submits
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let slot = ring
            .slots
            .get(slot_index)
            .context("invalid in-flight slot")?;
        let cmd = slot.command_buffer;
        unsafe {
            self.vk_dev.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .context("vkBeginCommandBuffer(pipelined)")?;
        record(cmd);
        unsafe { self.vk_dev.device.end_command_buffer(cmd) }
            .context("vkEndCommandBuffer(pipelined)")?;
        let value = self.timeline_value.fetch_add(1, Ordering::AcqRel) + 1;
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline)
            .value(value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&commands)
            .signal_semaphore_infos(&signals);
        let queue = self
            .vk_dev
            .graphics_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            self.vk_dev
                .device
                .queue_submit2(*queue, &[submit], vk::Fence::null())
        }
        .context("vkQueueSubmit2(pipelined)")?;
        ring.tracker.mark_submitted(slot_index, value);
        Ok(value)
    }

    pub fn wait_for_timeline_value(&self, value: u64) -> Result<()> {
        let semaphores = [self.timeline];
        let values = [value];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        unsafe { self.vk_dev.device.wait_semaphores(&wait, u64::MAX) }
            .context("vkWaitSemaphores(required guest visibility)")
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
            let queue = self
                .vk_dev
                .graphics_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            unsafe {
                self.vk_dev
                    .device
                    .queue_submit2(*queue, &[submit], vk::Fence::null())
            }
            .context("vkQueueSubmit2")?;
        }
        let sems = [self.timeline];
        let vals = [signal_val];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        let wait_started = replay::timing_enabled().then(Instant::now);
        match unsafe { self.vk_dev.device.wait_semaphores(&wait, 5_000_000_000) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => {
                tracing::warn!(
                    signal_val,
                    frame = crate::frame::current(),
                    "vkWaitSemaphores exceeded 5s on Arc B580 (continuing wait)"
                );
                unsafe { self.vk_dev.device.wait_semaphores(&wait, u64::MAX) }
                    .context("vkWaitSemaphores")?;
            }
            Err(e) => return Err(e).context("vkWaitSemaphores"),
        }
        if let Some(t) = wait_started {
            self.profile.submit_wait_ns.fetch_add(
                t.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
        }
        unsafe { self.vk_dev.device.free_command_buffers(*pool, &[cmd]) };
        Ok(signal_val)
    }

    /// Emits `[B580-PROFILE]` every 2 seconds when `VICTORY_PROFILE_FRAME=1`.
    pub fn tick_profile_frame(&self) {
        let f = self.profile.frames.fetch_add(1, Ordering::Relaxed) + 1;
        if !std::env::var_os("VICTORY_PROFILE_FRAME").is_some_and(|v| v == "1") {
            return;
        }
        let mut last = self
            .profile
            .last_report
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
        let built = pipeline::pipelines_built();
        let draws = self.profile.draws.swap(0, Ordering::Relaxed) / df;
        tracing::info!(
            "[B580-PROFILE] native-vulkan fps={fps:.1} ms={ms:.1} vram={vram_used_mb}/{vram_budget_mb}MB \
             draws={} drop_pso={} drop_indirect={} skip_rt={} skip_ib={} skip_stage={} skip_kind={} \
             tex_up={} card_copies={} pso_built={} pso_refused={}",
            draws,
            self.profile.drop_pso.load(Ordering::Relaxed),
            self.profile.drop_indirect.load(Ordering::Relaxed),
            self.profile.skip_rt.load(Ordering::Relaxed),
            self.profile.skip_ib.load(Ordering::Relaxed),
            self.profile.skip_stage.load(Ordering::Relaxed),
            self.profile.skip_kind.load(Ordering::Relaxed),
            self.profile.tex_uploads.swap(0, Ordering::Relaxed),
            self.profile.card_copies.swap(0, Ordering::Relaxed),
            built,
            pipeline::pipelines_refused(),
        );
        if replay::timing_enabled() {
            let ms = |v: u64| v as f64 / 1_000_000.0 / df as f64;
            let replay = self.profile.replay_ns.swap(0, Ordering::Relaxed);
            let staging = self.profile.staging_ns.swap(0, Ordering::Relaxed);
            let tex_sync = self.profile.tex_sync_ns.swap(0, Ordering::Relaxed);
            let desc_sync = self.profile.desc_sync_ns.swap(0, Ordering::Relaxed);
            let submit = self.profile.submit_wait_ns.swap(0, Ordering::Relaxed);
            let present = self.profile.present_ns.swap(0, Ordering::Relaxed);
            tracing::info!(
                "[B580-TIMING] total_ms={:.3} replay_cpu_ms={:.3} staging_ms={:.3} tex_sync_ms={:.3} desc_sync_ms={:.3} barrier_count={} submit_wait_ms={:.3} present_ms={:.3} draws={} dispatches={}",
                ms(replay + present),
                ms(replay.saturating_sub(staging + tex_sync + desc_sync + submit)),
                ms(staging),
                ms(tex_sync),
                ms(desc_sync),
                self.profile.barrier_count.swap(0, Ordering::Relaxed),
                ms(submit),
                ms(present),
                draws,
                self.profile.dispatches.swap(0, Ordering::Relaxed) / df,
            );
        }
        // Periodically persist `VkPipelineCache` whenever new pipelines have been built
        // so `SIGTERM`/`timeout` runs keep warm shader caches across restarts.
        static LAST_SAVED_BUILT: AtomicU64 = AtomicU64::new(0);
        let prev = LAST_SAVED_BUILT.load(Ordering::Relaxed);
        if built > prev && (built - prev >= 100 || (prev == 0 && built >= 10)) {
            LAST_SAVED_BUILT.store(built, Ordering::Relaxed);
            self.save_pipeline_cache();
        }
    }

    pub fn save_pipeline_cache(&self) {
        replay::flush_translated_stage_cache();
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
            self.vk_dev
                .device
                .destroy_pipeline_layout(pipe_layout, None);
            self.vk_dev
                .device
                .destroy_descriptor_set_layout(ds_layout, None);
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
    replay::flush_translated_stage_cache();
    if let Some(h) = HOST.get().and_then(|o| o.as_ref()) {
        h.save_pipeline_cache();
    }
}

#[cfg(test)]
mod tests {
    use self::pipeline::sanitize_color_blend_attachments;
    use super::*;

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
