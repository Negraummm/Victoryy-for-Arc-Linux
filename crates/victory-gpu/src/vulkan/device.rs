//! Native Vulkan 1.3 instance & device initialization targeting Intel Arc B580
//! (Xe2-HPG / Battlemage, PCI `8086:e20b`, 12 GB VRAM) on Mesa ANV.

use std::ffi::{CStr, CString};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use ash::vk;

/// Intel PCI Vendor ID.
pub const INTEL_VENDOR_ID: u32 = 0x8086;
/// Intel Arc B580 (Battlemage G21) PCI Device ID.
pub const ARC_B580_DEVICE_ID: u32 = 0xE20B;

#[derive(Debug, Clone)]
pub struct DeviceFeatures {
    pub is_intel_arc: bool,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_name: String,
    pub api_version: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub has_memory_budget: bool,
    pub has_mesh_shader: bool,
    pub has_robustness2: bool,
    pub has_custom_border_color: bool,
    pub has_push_descriptor: bool,
    pub has_descriptor_buffer: bool,
    pub vram_total_bytes: u64,
    pub sys_ram_heap_bytes: u64,
}

pub struct VulkanDevice {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub graphics_queue_family: u32,
    pub graphics_queue: Mutex<vk::Queue>,
    pub transfer_queue_family: u32,
    pub memory_props: vk::PhysicalDeviceMemoryProperties,
    pub features: DeviceFeatures,
    /// Pure `DEVICE_LOCAL` VRAM memory type index (textures, RTs, GPU buffers).
    pub device_local_mem_type: u32,
    /// Non-`DEVICE_LOCAL` `HOST_VISIBLE | HOST_COHERENT` system RAM memory type
    /// index (staging rings, upload buffers, readbacks — never pollutes 12 GB VRAM!).
    pub host_upload_mem_type: u32,
    /// Cached host readback memory type (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`).
    pub host_readback_mem_type: u32,
}

impl VulkanDevice {
    /// Creates a native Vulkan 1.3 instance and selects the discrete Intel Arc
    /// B580 (`vendorID == 0x8086`) over Mesa ANV, rejecting CPU `llvmpipe`.
    pub fn new(surface_extensions: &[*const libc::c_char]) -> Result<Self> {
        // SAFETY: dynamically loads `libvulkan.so.1` via ash.
        let entry = unsafe { ash::Entry::load() }.context("loading libvulkan.so.1")?;

        let app_name = CString::new("VIctory Native Linux (Arc B580)").unwrap();
        let engine_name = CString::new("victory-gpu-vulkan").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 1, 0, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 1, 0, 0))
            .api_version(vk::API_VERSION_1_3);

        let mut inst_exts: Vec<*const libc::c_char> = surface_extensions.to_vec();
        let avail_inst_exts = unsafe { entry.enumerate_instance_extension_properties(None) }
            .unwrap_or_default();
        let has_inst_ext = |name: &CStr| {
            avail_inst_exts.iter().any(|e| {
                // SAFETY: Vulkan guarantees NUL-terminated ASCII extension name.
                unsafe { CStr::from_ptr(e.extension_name.as_ptr()) == name }
            })
        };
        if has_inst_ext(ash::ext::debug_utils::NAME)
            && std::env::var_os("VICTORY_VK_DEBUG").is_some_and(|v| v == "1")
        {
            inst_exts.push(ash::ext::debug_utils::NAME.as_ptr());
        }

        let mut layer_names: Vec<CString> = Vec::new();
        if std::env::var_os("VICTORY_VK_VALIDATE").is_some_and(|v| v == "1") {
            let val = CString::new("VK_LAYER_KHRONOS_validation").unwrap();
            let avail_layers =
                unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
            if avail_layers
                .iter()
                .any(|l| unsafe { CStr::from_ptr(l.layer_name.as_ptr()) == val.as_c_str() })
            {
                layer_names.push(val);
            }
        }
        let layer_ptrs: Vec<*const libc::c_char> = layer_names.iter().map(|c| c.as_ptr()).collect();

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&inst_exts)
            .enabled_layer_names(&layer_ptrs);

        // SAFETY: valid Vulkan instance creation info.
        let instance =
            unsafe { entry.create_instance(&create_info, None) }.context("vkCreateInstance")?;

        let physical_device = select_physical_device(&instance)?;
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        // Query subgroup size control properties (Xe2: min=16, max=32, default=32).
        let mut subgroup_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut subgroup_basic = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup_props)
            .push_next(&mut subgroup_basic);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

        // Enumerate device extensions.
        let avail_dev_exts =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }
                .context("enumerate_device_extension_properties")?;
        let has_dev_ext = |name: &CStr| {
            avail_dev_exts.iter().any(|e| {
                // SAFETY: Vulkan guarantees NUL-terminated ASCII extension name.
                unsafe { CStr::from_ptr(e.extension_name.as_ptr()) == name }
            })
        };

        let mut dev_exts: Vec<*const libc::c_char> = Vec::new();
        if !surface_extensions.is_empty() && has_dev_ext(ash::khr::swapchain::NAME) {
            dev_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        let has_memory_budget = has_dev_ext(ash::ext::memory_budget::NAME);
        if has_memory_budget {
            dev_exts.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        let has_mesh_shader = has_dev_ext(ash::ext::mesh_shader::NAME);
        if has_mesh_shader {
            dev_exts.push(ash::ext::mesh_shader::NAME.as_ptr());
        }
        let has_robustness2 = has_dev_ext(ash::ext::robustness2::NAME);
        if has_robustness2 {
            dev_exts.push(ash::ext::robustness2::NAME.as_ptr());
        }
        let has_custom_border_color = has_dev_ext(ash::ext::custom_border_color::NAME);
        if has_custom_border_color {
            dev_exts.push(ash::ext::custom_border_color::NAME.as_ptr());
        }
        let has_push_descriptor = has_dev_ext(ash::khr::push_descriptor::NAME);
        if has_push_descriptor {
            dev_exts.push(ash::khr::push_descriptor::NAME.as_ptr());
        }
        let has_barycentric = has_dev_ext(ash::khr::fragment_shader_barycentric::NAME);
        if has_barycentric {
            dev_exts.push(ash::khr::fragment_shader_barycentric::NAME.as_ptr());
        }
        let has_image_atomic_i64 = has_dev_ext(ash::ext::shader_image_atomic_int64::NAME);
        if has_image_atomic_i64 {
            dev_exts.push(ash::ext::shader_image_atomic_int64::NAME.as_ptr());
        }
        let has_descriptor_buffer = has_dev_ext(ash::ext::descriptor_buffer::NAME);

        // Select graphics+compute queue family (and optional dedicated transfer family).
        let qfamilies =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let graphics_queue_family = qfamilies
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            .ok_or_else(|| anyhow::anyhow!("no Vulkan graphics+compute queue family"))?
            as u32;
        let transfer_queue_family = qfamilies
            .iter()
            .position(|q| {
                q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                    && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            })
            .map(|i| i as u32)
            .unwrap_or(graphics_queue_family);

        let queue_prio = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics_queue_family)
            .queue_priorities(&queue_prio)];

        // Probe supported features before enabling them.
        let mut supported_11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut supported_12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut supported_13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut supported_rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut supported_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut supported_img64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut supported_feats = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut supported_11)
            .push_next(&mut supported_12)
            .push_next(&mut supported_13);
        if has_mesh_shader {
            supported_feats = supported_feats.push_next(&mut supported_mesh);
        }
        if has_robustness2 {
            supported_feats = supported_feats.push_next(&mut supported_rob2);
        }
        if has_barycentric {
            supported_feats = supported_feats.push_next(&mut supported_bary);
        }
        if has_image_atomic_i64 {
            supported_feats = supported_feats.push_next(&mut supported_img64);
        }
        unsafe { instance.get_physical_device_features2(physical_device, &mut supported_feats) };

        let mut core_features = vk::PhysicalDeviceFeatures::default();
        core_features.robust_buffer_access = supported_feats.features.robust_buffer_access;
        core_features.sampler_anisotropy = supported_feats.features.sampler_anisotropy;
        core_features.texture_compression_bc = supported_feats.features.texture_compression_bc;
        core_features.multi_draw_indirect = supported_feats.features.multi_draw_indirect;
        core_features.draw_indirect_first_instance =
            supported_feats.features.draw_indirect_first_instance;
        core_features.independent_blend = supported_feats.features.independent_blend;
        core_features.fragment_stores_and_atomics =
            supported_feats.features.fragment_stores_and_atomics;
        core_features.vertex_pipeline_stores_and_atomics =
            supported_feats.features.vertex_pipeline_stores_and_atomics;
        core_features.shader_int64 = supported_feats.features.shader_int64;
        core_features.shader_int16 = supported_feats.features.shader_int16;
        core_features.image_cube_array = supported_feats.features.image_cube_array;
        core_features.fill_mode_non_solid = supported_feats.features.fill_mode_non_solid;
        core_features.depth_clamp = supported_feats.features.depth_clamp;
        core_features.depth_bias_clamp = supported_feats.features.depth_bias_clamp;
        core_features.depth_bounds = supported_feats.features.depth_bounds;
        core_features.geometry_shader = supported_feats.features.geometry_shader;
        core_features.dual_src_blend = supported_feats.features.dual_src_blend;
        core_features.logic_op = supported_feats.features.logic_op;
        core_features.sample_rate_shading = supported_feats.features.sample_rate_shading;
        core_features.shader_clip_distance = supported_feats.features.shader_clip_distance;
        core_features.shader_cull_distance = supported_feats.features.shader_cull_distance;
        core_features.shader_image_gather_extended =
            supported_feats.features.shader_image_gather_extended;
        core_features.shader_storage_image_extended_formats =
            supported_feats.features.shader_storage_image_extended_formats;
        core_features.shader_storage_image_read_without_format =
            supported_feats.features.shader_storage_image_read_without_format;
        core_features.shader_storage_image_write_without_format =
            supported_feats.features.shader_storage_image_write_without_format;
        core_features.shader_uniform_buffer_array_dynamic_indexing =
            supported_feats.features.shader_uniform_buffer_array_dynamic_indexing;
        core_features.shader_sampled_image_array_dynamic_indexing =
            supported_feats.features.shader_sampled_image_array_dynamic_indexing;
        core_features.shader_storage_buffer_array_dynamic_indexing =
            supported_feats.features.shader_storage_buffer_array_dynamic_indexing;
        core_features.shader_storage_image_array_dynamic_indexing =
            supported_feats.features.shader_storage_image_array_dynamic_indexing;
        // Never request native shaderFloat64 on Intel Arc B580 (Xe2 lacks native FP64 HW).
        core_features.shader_float64 = vk::FALSE;

        let mut features_11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(supported_11.storage_buffer16_bit_access == vk::TRUE)
            .uniform_and_storage_buffer16_bit_access(
                supported_11.uniform_and_storage_buffer16_bit_access == vk::TRUE,
            )
            .shader_draw_parameters(supported_11.shader_draw_parameters == vk::TRUE);

        let mut features_12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(supported_12.timeline_semaphore == vk::TRUE)
            .buffer_device_address(supported_12.buffer_device_address == vk::TRUE)
            .descriptor_indexing(supported_12.descriptor_indexing == vk::TRUE)
            .runtime_descriptor_array(supported_12.runtime_descriptor_array == vk::TRUE)
            .descriptor_binding_partially_bound(
                supported_12.descriptor_binding_partially_bound == vk::TRUE,
            )
            .descriptor_binding_sampled_image_update_after_bind(
                supported_12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_storage_image_update_after_bind(
                supported_12.descriptor_binding_storage_image_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_storage_buffer_update_after_bind(
                supported_12.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_uniform_buffer_update_after_bind(
                supported_12.descriptor_binding_uniform_buffer_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_uniform_texel_buffer_update_after_bind(
                supported_12.descriptor_binding_uniform_texel_buffer_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_storage_texel_buffer_update_after_bind(
                supported_12.descriptor_binding_storage_texel_buffer_update_after_bind == vk::TRUE,
            )
            .shader_sampled_image_array_non_uniform_indexing(
                supported_12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_storage_buffer_array_non_uniform_indexing(
                supported_12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_storage_image_array_non_uniform_indexing(
                supported_12.shader_storage_image_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_uniform_buffer_array_non_uniform_indexing(
                supported_12.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_uniform_texel_buffer_array_non_uniform_indexing(
                supported_12.shader_uniform_texel_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_storage_texel_buffer_array_non_uniform_indexing(
                supported_12.shader_storage_texel_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_uniform_texel_buffer_array_dynamic_indexing(
                supported_12.shader_uniform_texel_buffer_array_dynamic_indexing == vk::TRUE,
            )
            .shader_storage_texel_buffer_array_dynamic_indexing(
                supported_12.shader_storage_texel_buffer_array_dynamic_indexing == vk::TRUE,
            )
            .shader_float16(supported_12.shader_float16 == vk::TRUE)
            .shader_int8(supported_12.shader_int8 == vk::TRUE)
            .storage_buffer8_bit_access(supported_12.storage_buffer8_bit_access == vk::TRUE)
            .uniform_and_storage_buffer8_bit_access(
                supported_12.uniform_and_storage_buffer8_bit_access == vk::TRUE,
            )
            .shader_subgroup_extended_types(
                supported_12.shader_subgroup_extended_types == vk::TRUE,
            )
            .shader_output_viewport_index(supported_12.shader_output_viewport_index == vk::TRUE)
            .shader_output_layer(supported_12.shader_output_layer == vk::TRUE)
            .sampler_filter_minmax(supported_12.sampler_filter_minmax == vk::TRUE)
            .vulkan_memory_model(supported_12.vulkan_memory_model == vk::TRUE)
            .vulkan_memory_model_device_scope(
                supported_12.vulkan_memory_model_device_scope == vk::TRUE,
            )
            .scalar_block_layout(supported_12.scalar_block_layout == vk::TRUE)
            .draw_indirect_count(supported_12.draw_indirect_count == vk::TRUE);

        let mut features_13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(supported_13.dynamic_rendering == vk::TRUE)
            .synchronization2(supported_13.synchronization2 == vk::TRUE)
            .maintenance4(supported_13.maintenance4 == vk::TRUE)
            .subgroup_size_control(supported_13.subgroup_size_control == vk::TRUE)
            .compute_full_subgroups(supported_13.compute_full_subgroups == vk::TRUE)
            .shader_demote_to_helper_invocation(
                supported_13.shader_demote_to_helper_invocation == vk::TRUE,
            );

        let mut features_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(supported_mesh.mesh_shader == vk::TRUE)
            .task_shader(supported_mesh.task_shader == vk::TRUE);
        let mut features_rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .null_descriptor(supported_rob2.null_descriptor == vk::TRUE)
            .robust_buffer_access2(
                supported_rob2.robust_buffer_access2 == vk::TRUE
                    && core_features.robust_buffer_access == vk::TRUE,
            )
            .robust_image_access2(supported_rob2.robust_image_access2 == vk::TRUE);
        let mut features_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
            .fragment_shader_barycentric(supported_bary.fragment_shader_barycentric == vk::TRUE);
        let mut features_img64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
            .shader_image_int64_atomics(supported_img64.shader_image_int64_atomics == vk::TRUE);

        let mut dev_create = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&dev_exts)
            .enabled_features(&core_features)
            .push_next(&mut features_11)
            .push_next(&mut features_12)
            .push_next(&mut features_13);
        if has_mesh_shader && supported_mesh.mesh_shader == vk::TRUE {
            dev_create = dev_create.push_next(&mut features_mesh);
        }
        if has_robustness2 {
            dev_create = dev_create.push_next(&mut features_rob2);
        }
        if has_barycentric && supported_bary.fragment_shader_barycentric == vk::TRUE {
            dev_create = dev_create.push_next(&mut features_bary);
        }
        if has_image_atomic_i64 && supported_img64.shader_image_int64_atomics == vk::TRUE {
            dev_create = dev_create.push_next(&mut features_img64);
        }

        // SAFETY: valid device creation info with verified features & extensions.
        let device = unsafe { instance.create_device(physical_device, &dev_create, None) }
            .context("vkCreateDevice")?;
        // Ensure any signal handler overridden by Vulkan loader/driver init is restored.
        victory_loader::linux_signal::install_signal_handlers();
        let graphics_queue = unsafe { device.get_device_queue(graphics_queue_family, 0) };

        let memory_props =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let (vram_total_bytes, sys_ram_heap_bytes) = summarize_heaps(&memory_props);
        let (device_local_mem_type, host_upload_mem_type, host_readback_mem_type) =
            pick_memory_types(&memory_props)?;

        let is_intel_arc = props.vendor_id == INTEL_VENDOR_ID
            && props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;

        let max_wave = subgroup_props.max_subgroup_size.clamp(16, 32);
        // Push real B580 hardware invariants into `victory-shader` immediately!
        if is_intel_arc || std::env::var_os("VICTORY_INTEL_B580").is_some_and(|v| v == "1") {
            victory_shader::emit::set_intel_b580(true);
            victory_shader::emit::set_host_max_wave(max_wave);
            victory_shader::emit::set_host_doubles(false);
        } else {
            victory_shader::emit::set_host_max_wave(subgroup_basic.subgroup_size.max(32));
        }

        let features = DeviceFeatures {
            is_intel_arc,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            device_name,
            api_version: props.api_version,
            subgroup_size: subgroup_basic.subgroup_size,
            min_subgroup_size: subgroup_props.min_subgroup_size,
            max_subgroup_size: subgroup_props.max_subgroup_size,
            has_memory_budget,
            has_mesh_shader: has_mesh_shader && supported_mesh.mesh_shader == vk::TRUE,
            has_robustness2,
            has_custom_border_color,
            has_push_descriptor,
            has_descriptor_buffer,
            vram_total_bytes,
            sys_ram_heap_bytes,
        };

        tracing::info!(
            device = %features.device_name,
            vendor = format_args!("{:#06x}", features.vendor_id),
            pci_id = format_args!("{:#06x}", features.device_id),
            vram_mb = features.vram_total_bytes >> 20,
            sys_heap_mb = features.sys_ram_heap_bytes >> 20,
            wave = format_args!("{}-{}", features.min_subgroup_size, features.max_subgroup_size),
            mesh_shader = features.has_mesh_shader,
            memory_budget = features.has_memory_budget,
            device_local_type = device_local_mem_type,
            host_upload_type = host_upload_mem_type,
            "Native Vulkan 1.3 device initialized on Linux"
        );

        Ok(Self {
            entry,
            instance,
            physical_device,
            device,
            graphics_queue_family,
            graphics_queue: Mutex::new(graphics_queue),
            transfer_queue_family,
            memory_props,
            features,
            device_local_mem_type,
            host_upload_mem_type,
            host_readback_mem_type,
        })
    }

    /// Queries real VRAM usage & budget directly from the Linux `xe` driver via
    /// `VK_EXT_memory_budget` (`[vram_used, vram_budget, sys_used, sys_budget]`).
    pub fn video_memory(&self) -> Option<[u64; 4]> {
        if !self.features.has_memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mem_props = {
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            // SAFETY: `VK_EXT_memory_budget` was verified present on `physical_device`.
            unsafe {
                self.instance
                    .get_physical_device_memory_properties2(self.physical_device, &mut props);
            }
            props.memory_properties
        };
        let mut vram_used = 0u64;
        let mut vram_budget = 0u64;
        let mut sys_used = 0u64;
        let mut sys_budget = 0u64;
        let count = mem_props.memory_heap_count as usize;
        for i in 0..count {
            let heap = mem_props.memory_heaps[i];
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                vram_used = vram_used.saturating_add(budget.heap_usage[i]);
                vram_budget = vram_budget.saturating_add(budget.heap_budget[i]);
            } else {
                sys_used = sys_used.saturating_add(budget.heap_usage[i]);
                sys_budget = sys_budget.saturating_add(budget.heap_budget[i]);
            }
        }
        Some([vram_used, vram_budget, sys_used, sys_budget])
    }

    /// Finds a memory type matching `type_bits` and required/forbidden flags.
    pub fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        forbidden: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        for i in 0..self.memory_props.memory_type_count {
            if (type_bits & (1 << i)) == 0 {
                continue;
            }
            let flags = self.memory_props.memory_types[i as usize].property_flags;
            if flags.contains(required) && (flags & forbidden).is_empty() {
                return Some(i);
            }
        }
        None
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // SAFETY: tearing down Vulkan device and instance on process exit.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn select_physical_device(instance: &ash::Instance) -> Result<vk::PhysicalDevice> {
    let devices =
        unsafe { instance.enumerate_physical_devices() }.context("vkEnumeratePhysicalDevices")?;
    if devices.is_empty() {
        bail!("no Vulkan physical devices found");
    }
    let allow_sw = std::env::var_os("VICTORY_ALLOW_SW_VULKAN").is_some_and(|v| v == "1");

    let score = |dev: vk::PhysicalDevice| -> i32 {
        let props = unsafe { instance.get_physical_device_properties(dev) };
        if props.device_type == vk::PhysicalDeviceType::CPU && !allow_sw {
            return -1;
        }
        let mut s = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 200,
            vk::PhysicalDeviceType::CPU => 10,
            _ => 50,
        };
        if props.vendor_id == INTEL_VENDOR_ID {
            s += 500;
            if props.device_id == ARC_B580_DEVICE_ID {
                s += 500;
            }
        }
        s
    };

    devices
        .into_iter()
        .filter(|&d| score(d) >= 0)
        .max_by_key(|&d| score(d))
        .ok_or_else(|| anyhow::anyhow!("no hardware Vulkan GPU found (set VICTORY_ALLOW_SW_VULKAN=1 for llvmpipe)"))
}

fn summarize_heaps(props: &vk::PhysicalDeviceMemoryProperties) -> (u64, u64) {
    let mut vram = 0u64;
    let mut sys = 0u64;
    for i in 0..props.memory_heap_count as usize {
        let h = props.memory_heaps[i];
        if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            vram = vram.saturating_add(h.size);
        } else {
            sys = sys.saturating_add(h.size);
        }
    }
    (vram, sys)
}

fn pick_memory_types(props: &vk::PhysicalDeviceMemoryProperties) -> Result<(u32, u32, u32)> {
    let find = |req: vk::MemoryPropertyFlags, forbid: vk::MemoryPropertyFlags| -> Option<u32> {
        (0..props.memory_type_count).find(|&i| {
            let f = props.memory_types[i as usize].property_flags;
            f.contains(req) && (f & forbid).is_empty()
        })
    };
    // 1. Pure DEVICE_LOCAL VRAM (prefer non-host-visible if available, else any DEVICE_LOCAL).
    let device_local = find(vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::HOST_VISIBLE)
        .or_else(|| find(vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty()))
        .ok_or_else(|| anyhow::anyhow!("no DEVICE_LOCAL Vulkan memory type"))?;

    // 2. Host upload/staging strictly OUTSIDE DEVICE_LOCAL so we never pollute the 12 GB VRAM!
    let host_upload = find(
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .or_else(|| {
        find(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::empty(),
        )
    })
    .ok_or_else(|| anyhow::anyhow!("no HOST_VISIBLE|HOST_COHERENT Vulkan memory type"))?;

    // 3. Cached system RAM readback.
    let host_readback = find(
        vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .unwrap_or(host_upload);

    Ok((device_local, host_upload, host_readback))
}
