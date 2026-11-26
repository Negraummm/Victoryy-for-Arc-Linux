//! DXGI format -> Vulkan `VkFormat` mapping, integer render-target blend
//! sanitization (`*_UINT`/`*_SINT`, e.g., `R8_UINT`), and batched
//! `vkCmdCopyBufferToImage` + `vkCmdPipelineBarrier2` texture uploads in
//! pure `DEVICE_LOCAL` Arc B580 VRAM.

use anyhow::{Context, Result};
use ash::vk;

use super::device::VulkanDevice;
use super::memory::StagingRing;

/// Maps a console/PC `DXGI_FORMAT` integer code to its native `vk::Format`.
pub fn dxgi_to_vk_format(dxgi: u32) -> vk::Format {
    match dxgi {
        // 128-bit
        1 | 2 => vk::Format::R32G32B32A32_SFLOAT,
        3 => vk::Format::R32G32B32A32_UINT,
        4 => vk::Format::R32G32B32A32_SINT,
        // 96-bit
        5 | 6 => vk::Format::R32G32B32_SFLOAT,
        7 => vk::Format::R32G32B32_UINT,
        8 => vk::Format::R32G32B32_SINT,
        // 64-bit
        9 | 10 => vk::Format::R16G16B16A16_SFLOAT,
        11 => vk::Format::R16G16B16A16_UNORM,
        12 => vk::Format::R16G16B16A16_UINT,
        13 => vk::Format::R16G16B16A16_SNORM,
        14 => vk::Format::R16G16B16A16_SINT,
        15 | 16 => vk::Format::R32G32_SFLOAT,
        17 => vk::Format::R32G32_UINT,
        18 => vk::Format::R32G32_SINT,
        19 | 20 => vk::Format::D32_SFLOAT_S8_UINT,
        // 32-bit
        23 | 24 => vk::Format::A2B10G10R10_UNORM_PACK32,
        25 => vk::Format::A2B10G10R10_UINT_PACK32,
        26 => vk::Format::B10G11R11_UFLOAT_PACK32,
        27 | 28 => vk::Format::R8G8B8A8_UNORM,
        29 => vk::Format::R8G8B8A8_SRGB,
        30 => vk::Format::R8G8B8A8_UINT,
        31 => vk::Format::R8G8B8A8_SNORM,
        32 => vk::Format::R8G8B8A8_SINT,
        33 | 34 => vk::Format::R16G16_SFLOAT,
        35 => vk::Format::R16G16_UNORM,
        36 => vk::Format::R16G16_UINT,
        37 => vk::Format::R16G16_SNORM,
        38 => vk::Format::R16G16_SINT,
        39 | 40 => vk::Format::D32_SFLOAT,
        41 => vk::Format::R32_SFLOAT,
        42 => vk::Format::R32_UINT,
        43 => vk::Format::R32_SINT,
        44 | 45 => vk::Format::D24_UNORM_S8_UINT,
        // 16-bit
        48 | 49 => vk::Format::R8G8_UNORM,
        50 => vk::Format::R8G8_UINT,
        51 => vk::Format::R8G8_SNORM,
        52 => vk::Format::R8G8_SINT,
        53 | 54 => vk::Format::R16_SFLOAT,
        55 => vk::Format::D16_UNORM,
        56 => vk::Format::R16_UNORM,
        57 => vk::Format::R16_UINT,
        58 => vk::Format::R16_SNORM,
        59 => vk::Format::R16_SINT,
        // 8-bit
        60 | 61 => vk::Format::R8_UNORM,
        62 => vk::Format::R8_UINT,
        63 => vk::Format::R8_SNORM,
        64 => vk::Format::R8_SINT,
        65 => vk::Format::R8_UNORM,
        // Packed 32-bit
        67 => vk::Format::E5B9G9R9_UFLOAT_PACK32,
        // BC1-BC7 block-compressed
        70 | 71 => vk::Format::BC1_RGBA_UNORM_BLOCK,
        72 => vk::Format::BC1_RGBA_SRGB_BLOCK,
        73 | 74 => vk::Format::BC2_UNORM_BLOCK,
        75 => vk::Format::BC2_SRGB_BLOCK,
        76 | 77 => vk::Format::BC3_UNORM_BLOCK,
        78 => vk::Format::BC3_SRGB_BLOCK,
        79 | 80 => vk::Format::BC4_UNORM_BLOCK,
        81 => vk::Format::BC4_SNORM_BLOCK,
        82 | 83 => vk::Format::BC5_UNORM_BLOCK,
        84 => vk::Format::BC5_SNORM_BLOCK,
        // BGRA
        87 | 90 | 92 => vk::Format::B8G8R8A8_UNORM,
        88 => vk::Format::B8G8R8A8_UNORM,
        91 | 93 => vk::Format::B8G8R8A8_SRGB,
        // BC6H & BC7
        94 | 95 => vk::Format::BC6H_UFLOAT_BLOCK,
        96 => vk::Format::BC6H_SFLOAT_BLOCK,
        97 | 98 => vk::Format::BC7_UNORM_BLOCK,
        99 => vk::Format::BC7_SRGB_BLOCK,
        _ => vk::Format::R8G8B8A8_UNORM,
    }
}

/// Returns `true` if `dxgi` is an integer (`*_UINT` / `*_SINT`) format where
/// Vulkan & Mesa ANV forbid blending (`blendEnable` MUST be `VK_FALSE`).
pub const fn is_integer_dxgi_format(dxgi: u32) -> bool {
    matches!(
        dxgi,
        3 | 4
            | 7
            | 8
            | 12
            | 14
            | 17
            | 18
            | 25
            | 30
            | 32
            | 36
            | 38
            | 42
            | 43
            | 50
            | 52
            | 57
            | 59
            | 62
            | 64
    )
}

/// Returns `(block_side_texels, bytes_per_block)` for DXGI formats supported on Arc B580.
pub const fn dxgi_format_block_info(dxgi: u32) -> (u32, u32) {
    match dxgi {
        // 128-bit uncompressed
        1..=4 => (1, 16),
        // 96-bit
        5..=8 => (1, 12),
        // 64-bit uncompressed (R16G16B16A16_FLOAT, etc.)
        9..=20 => (1, 8),
        // 32-bit uncompressed (R8G8B8A8(_SRGB), B8G8R8A8(_SRGB), R11G11B10_FLOAT, etc.)
        23..=45 | 67 | 87..=93 => (1, 4),
        // 16-bit uncompressed (R8G8, R16, etc.)
        48..=59 => (1, 2),
        // 8-bit uncompressed (R8, etc.)
        60..=65 => (1, 1),
        // BC1 & BC4: 4x4 block = 8 bytes
        70..=72 | 79..=81 => (4, 8),
        // BC2, BC3, BC5, BC6H, BC7: 4x4 block = 16 bytes
        73..=78 | 82..=84 | 94..=99 => (4, 16),
        _ => (1, 4),
    }
}

/// Tightly-packed linear byte size for one 2D mip level `(w, h)` of `dxgi` format.
pub fn mip_linear_bytes(dxgi: u32, width: u32, height: u32) -> (usize, usize) {
    let (block, bpe) = dxgi_format_block_info(dxgi);
    let cols = width.max(1).div_ceil(block) as usize;
    let rows = height.max(1).div_ceil(block) as usize;
    let row_pitch = cols * (bpe as usize);
    (row_pitch, row_pitch * rows)
}

pub const fn is_depth_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::D16_UNORM
            | vk::Format::D32_SFLOAT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}

pub const fn image_aspect(fmt: vk::Format) -> vk::ImageAspectFlags {
    match fmt {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::from_raw(
                vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw(),
            )
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

pub struct VulkanTexture {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub usage: vk::ImageUsageFlags,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub layout: vk::ImageLayout,
    pub alloc_size: u64,
}

impl VulkanTexture {
    #[allow(clippy::too_many_arguments)]
    pub fn new_2d(
        vk_dev: &VulkanDevice,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_layers: u32,
        dxgi_format: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self> {
        let format = dxgi_to_vk_format(dxgi_format);
        let mip_levels = mip_levels.max(1);
        let array_layers = array_layers.max(1);

        // Sanitize usage flags against actual optimal tiling format features on the
        // physical device (Intel Arc B580 / Mesa ANV). Prevents VUIDs 02251/02275/08931
        // on sRGB, E5B9G9R9, BCn, and depth formats.
        let props = unsafe {
            vk_dev
                .instance
                .get_physical_device_format_properties(vk_dev.physical_device, format)
        };
        let feat = props.optimal_tiling_features;
        let mut safe_usage =
            usage | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        if !feat.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            safe_usage &= !vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if !feat.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
            safe_usage &= !vk::ImageUsageFlags::STORAGE;
        }
        if !feat.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
            safe_usage &= !vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        }
        if !feat.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
            safe_usage &= !vk::ImageUsageFlags::SAMPLED;
        }

        let create = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(safe_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { vk_dev.device.create_image(&create, None) }
            .context("vkCreateImage(DEVICE_LOCAL)")?;
        let req = unsafe { vk_dev.device.get_image_memory_requirements(image) };
        let mem_type = vk_dev
            .find_memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
            )
            .or_else(|| {
                vk_dev.find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    vk::MemoryPropertyFlags::empty(),
                )
            })
            .ok_or_else(|| anyhow::anyhow!("no DEVICE_LOCAL memory type for VkImage"))?;

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { vk_dev.device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { vk_dev.device.destroy_image(image, None) };
                return Err(e).context("vkAllocateMemory(VkImage)");
            }
        };
        unsafe { vk_dev.device.bind_image_memory(image, memory, 0) }
            .context("vkBindImageMemory")?;

        let view_type = if array_layers > 1 {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        };
        let aspect = if is_depth_format(format) {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
            });
        let view = unsafe { vk_dev.device.create_image_view(&view_info, None) }
            .context("vkCreateImageView")?;

        Ok(Self {
            image,
            memory,
            view,
            format,
            usage: safe_usage,
            width: width.max(1),
            height: height.max(1),
            depth: 1,
            mip_levels,
            array_layers,
            layout: vk::ImageLayout::UNDEFINED,
            alloc_size: req.size,
        })
    }

    /// Emits a Vulkan 1.3 `vkCmdPipelineBarrier2` layout transition on `cmd`.
    pub fn transition(
        &mut self,
        vk_dev: &VulkanDevice,
        cmd: vk::CommandBuffer,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        if self.layout == new_layout {
            return;
        }
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(self.layout)
            .new_layout(new_layout)
            .image(self.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: image_aspect(self.format),
                base_mip_level: 0,
                level_count: self.mip_levels,
                base_array_layer: 0,
                layer_count: self.array_layers,
            });
        let barriers = [barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        unsafe { vk_dev.device.cmd_pipeline_barrier2(cmd, &dep) };
        self.layout = new_layout;
    }

    /// Copies linear pixel/BC-block bytes from host RAM staging into mip `mip` / layer `layer`.
    /// When `final_layout` is `Some(layout)`, transitions the image after the copy.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_mip_ex(
        &mut self,
        vk_dev: &VulkanDevice,
        cmd: vk::CommandBuffer,
        staging: &mut StagingRing,
        mip: u32,
        layer: u32,
        dxgi_format: u32,
        bytes: &[u8],
        final_layout: Option<vk::ImageLayout>,
    ) -> Result<()> {
        let mip_w = (self.width >> mip).max(1);
        let mip_h = (self.height >> mip).max(1);
        let (_, needed) = mip_linear_bytes(dxgi_format, mip_w, mip_h);
        if needed == 0 {
            return Ok(());
        }
        let alloc_len = needed;
        let (buf, off, dst) = staging.alloc_with_dev(vk_dev, alloc_len, 16)?;
        let copy_len = bytes.len().min(alloc_len);
        // SAFETY: `dst` has `alloc_len` writable mapped host RAM bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy_len);
            if copy_len < alloc_len {
                std::ptr::write_bytes(dst.add(copy_len), 0, alloc_len - copy_len);
            }
        }
        self.transition(
            vk_dev,
            cmd,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let region = vk::BufferImageCopy::default()
            .buffer_offset(off)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: if is_depth_format(self.format) {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::COLOR
                },
                mip_level: mip,
                base_array_layer: layer,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: mip_w,
                height: mip_h,
                depth: 1,
            });
        unsafe {
            vk_dev.device.cmd_copy_buffer_to_image(
                cmd,
                buf,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        if let Some(target_layout) = final_layout {
            self.transition(
                vk_dev,
                cmd,
                target_layout,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
        }
        Ok(())
    }

    /// Copies linear pixel/BC-block bytes from host RAM staging into mip `mip` / layer `layer`.
    pub fn upload_mip(
        &mut self,
        vk_dev: &VulkanDevice,
        cmd: vk::CommandBuffer,
        staging: &mut StagingRing,
        mip: u32,
        layer: u32,
        bytes: &[u8],
    ) -> Result<()> {
        let (buf, off, dst) = staging.alloc_with_dev(vk_dev, bytes.len(), 16)?;
        // SAFETY: `dst` has `bytes.len()` writable mapped host RAM bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        self.transition(
            vk_dev,
            cmd,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let region = vk::BufferImageCopy::default()
            .buffer_offset(off)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: if is_depth_format(self.format) {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::COLOR
                },
                mip_level: mip,
                base_array_layer: layer,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: (self.width >> mip).max(1),
                height: (self.height >> mip).max(1),
                depth: 1,
            });
        unsafe {
            vk_dev.device.cmd_copy_buffer_to_image(
                cmd,
                buf,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        self.transition(
            vk_dev,
            cmd,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
        Ok(())
    }

    pub fn destroy(self, vk_dev: &VulkanDevice) {
        unsafe {
            vk_dev.device.destroy_image_view(self.view, None);
            vk_dev.device.destroy_image(self.image, None);
            vk_dev.device.free_memory(self.memory, None);
        }
    }
}
