//! Native Linux Wayland / X11 presentation window & Vulkan swapchain (`winit`
//! + `raw-window-handle` + `ash::khr::surface` + `ash::khr::swapchain`).
//!
//! Architecture (zero KWin/Wayland stalls):
//! - Dedicated `winit 0.30` thread (`victory-vk-window`) ONLY pumps Wayland/X11
//!   events (`ping/pong`, keyboard, focus, resize, close) and updates window
//!   titles (`ControlFlow::WaitUntil(8ms)`). It NEVER calls `vkAcquireNextImageKHR`,
//!   `vkQueueSubmit2`, `vkQueuePresentKHR`, or `vkQueueWaitIdle`.
//! - `VulkanSwapchain` owns its own dedicated `present_cmd_pool` and is driven
//!   from the GPU/present thread (`present_frame`), eliminating lock contention
//!   with `winit` and guaranteeing sub-8ms Wayland compositor responsiveness.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::platform::wayland::EventLoopBuilderExtWayland;
use winit::platform::x11::EventLoopBuilderExtX11;
use winit::window::{Window, WindowId};

use super::VulkanHost;
use super::device::VulkanDevice;
use crate::object::This;

/// Current window focus state shared with `victory-hle::modules::gameinput`.
static WINDOW_FOCUSED: AtomicBool = AtomicBool::new(true);
/// Currently pressed Linux keyboard virtual keys (Windows VK codes) from native window.
static PRESSED_VKS: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static WINDOW_WIDTH: AtomicU32 = AtomicU32::new(1920);
static WINDOW_HEIGHT: AtomicU32 = AtomicU32::new(1080);

/// Pending swapchain resize requested by the `winit` thread (non-blocking handoff).
static PENDING_RESIZE: Mutex<Option<(u32, u32)>> = Mutex::new(None);
/// Shared swapchain driven exclusively by the GPU/present thread after creation.
static SHARED_SWAPCHAIN: Mutex<Option<VulkanSwapchain>> = Mutex::new(None);
/// Rate-limiter for `set_title` IPC to Wayland/X11 (~2 Hz).
static LAST_TITLE_UPDATE: Mutex<Option<Instant>> = Mutex::new(None);

pub fn is_window_focused() -> bool {
    WINDOW_FOCUSED.load(Ordering::Relaxed)
}

pub fn set_window_focused(focused: bool) {
    WINDOW_FOCUSED.store(focused, Ordering::Relaxed);
}

pub fn push_window_key(vk_code: u8, pressed: bool) {
    let mut keys = PRESSED_VKS.lock().unwrap_or_else(|e| e.into_inner());
    if pressed {
        if !keys.contains(&vk_code) {
            keys.push(vk_code);
        }
    } else {
        keys.retain(|&k| k != vk_code);
    }
}

pub fn pressed_window_keys() -> Vec<u8> {
    PRESSED_VKS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn pump_events_nonblocking() {
    // Dedicated `victory-vk-window` thread pumps the winit EventLoop continuously.
}

pub fn configured_resolution() -> (u32, u32) {
    if let Ok(mode) = std::env::var("VICTORY_DISPLAY_MODE")
        && let Some((w, h)) = mode.split_once(['x', 'X'])
        && let (Ok(w), Ok(h)) = (w.trim().parse::<u32>(), h.trim().parse::<u32>())
        && w >= 320
        && h >= 240
    {
        WINDOW_WIDTH.store(w, Ordering::Relaxed);
        WINDOW_HEIGHT.store(h, Ordering::Relaxed);
        return (w, h);
    }
    (
        WINDOW_WIDTH.load(Ordering::Relaxed),
        WINDOW_HEIGHT.load(Ordering::Relaxed),
    )
}

pub fn has_display() -> bool {
    if std::env::var_os("VICTORY_HEADLESS").is_some_and(|v| v == "1") {
        return false;
    }
    std::env::var_os("WAYLAND_DISPLAY").is_some() || std::env::var_os("DISPLAY").is_some()
}

/// Returns the Vulkan instance surface extensions required by the active Linux
/// display server (`WAYLAND_DISPLAY` / `DISPLAY`).
pub fn required_instance_extensions() -> Vec<*const libc::c_char> {
    let mut exts = Vec::new();
    let has_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
    let has_x11 = std::env::var_os("DISPLAY").is_some();
    if has_wayland || has_x11 {
        exts.push(ash::khr::surface::NAME.as_ptr());
        if has_wayland {
            exts.push(ash::khr::wayland_surface::NAME.as_ptr());
        }
        if has_x11 {
            exts.push(ash::khr::xcb_surface::NAME.as_ptr());
            exts.push(ash::khr::xlib_surface::NAME.as_ptr());
        }
    }
    exts
}

/// Native Vulkan swapchain bound to a Wayland or X11 `VkSurfaceKHR`.
/// Owns a dedicated `present_cmd_pool` so presentation never blocks `host.cmd_pool`.
pub struct VulkanSwapchain {
    pub surface_loader: ash::khr::surface::Instance,
    pub swapchain_loader: ash::khr::swapchain::Device,
    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
    pub present_cmd_pool: vk::CommandPool,
    pub acquire_sem: vk::Semaphore,
    pub present_sem: vk::Semaphore,
}

// SAFETY: Vulkan handles are synchronized via `SHARED_SWAPCHAIN` mutex.
unsafe impl Send for VulkanSwapchain {}

impl VulkanSwapchain {
    pub fn from_window<W: HasDisplayHandle + HasWindowHandle>(
        vk_dev: &VulkanDevice,
        window: &W,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let display_handle = window
            .display_handle()
            .context("querying native display handle")?
            .as_raw();
        let window_handle = window
            .window_handle()
            .context("querying native window handle")?
            .as_raw();

        let surface =
            create_linux_surface(&vk_dev.entry, &vk_dev.instance, display_handle, window_handle)?;
        let surface_loader = ash::khr::surface::Instance::new(&vk_dev.entry, &vk_dev.instance);
        let swapchain_loader = ash::khr::swapchain::Device::new(&vk_dev.instance, &vk_dev.device);

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(vk_dev.graphics_queue_family)
            .flags(
                vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER
                    | vk::CommandPoolCreateFlags::TRANSIENT,
            );
        let present_cmd_pool = unsafe { vk_dev.device.create_command_pool(&pool_info, None) }
            .context("vkCreateCommandPool(present)")?;

        let sem_info = vk::SemaphoreCreateInfo::default();
        let acquire_sem = unsafe { vk_dev.device.create_semaphore(&sem_info, None) }?;
        let present_sem = unsafe { vk_dev.device.create_semaphore(&sem_info, None) }?;

        let (swapchain, format, extent, images, views) = build_swapchain_images(
            vk_dev,
            &surface_loader,
            &swapchain_loader,
            surface,
            vk::SwapchainKHR::null(),
            width,
            height,
        )?;

        Ok(Self {
            surface_loader,
            swapchain_loader,
            surface,
            swapchain,
            format,
            extent,
            images,
            views,
            present_cmd_pool,
            acquire_sem,
            present_sem,
        })
    }

    /// Recreates the swapchain in-place on the GPU thread without touching `winit::Window`.
    pub fn recreate(&mut self, vk_dev: &VulkanDevice, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        {
            let queue = vk_dev.graphics_queue.lock().unwrap_or_else(|e| e.into_inner());
            let _ = unsafe { vk_dev.device.queue_wait_idle(*queue) };
        }
        let old_sc = self.swapchain;
        let (new_sc, format, extent, images, views) = build_swapchain_images(
            vk_dev,
            &self.surface_loader,
            &self.swapchain_loader,
            self.surface,
            old_sc,
            width,
            height,
        )?;
        unsafe {
            for v in self.views.drain(..) {
                vk_dev.device.destroy_image_view(v, None);
            }
            self.swapchain_loader.destroy_swapchain(old_sc, None);
        }
        self.swapchain = new_sc;
        self.format = format;
        self.extent = extent;
        self.images = images;
        self.views = views;
        Ok(())
    }

    pub fn present_resource(
        &mut self,
        host: &VulkanHost,
        front_res: This,
        frame: u64,
    ) -> Result<()> {
        // Handle any resize queued asynchronously by the `winit` thread.
        if let Some((nw, nh)) = PENDING_RESIZE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = self.recreate(&host.vk_dev, nw, nh);
        }

        let acquire = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                50_000_000,
                self.acquire_sem,
                vk::Fence::null(),
            )
        };
        let (img_idx, suboptimal) = match acquire {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                let (w, h) = (
                    WINDOW_WIDTH.load(Ordering::Relaxed),
                    WINDOW_HEIGHT.load(Ordering::Relaxed),
                );
                let _ = self.recreate(&host.vk_dev, w, h);
                return Ok(());
            }
            Err(e) => return Err(e).context("vkAcquireNextImageKHR"),
        };

        let sc_img = self.images[img_idx as usize];
        let dev = &host.vk_dev.device;

        // Query frontbuffer info BEFORE recording; `present_cmd_pool` is private to swapchain.
        let front_info = super::replay::frontbuffer_info(front_res);
        static PREV_DRAWN_FOR_PROBE: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        static LAST_3D_PROBE_FRAME: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let cur_drawn = super::replay::drawn_total();
        let delta_drawn = cur_drawn.saturating_sub(PREV_DRAWN_FOR_PROBE.swap(cur_drawn, Ordering::Relaxed));
        let frame_graph_frame = super::replay::frame_graph_captured();
        let graph_dump = frame_graph_frame != 0 && frame == frame_graph_frame;
        let probe_3d = delta_drawn >= 30
            && frame.saturating_sub(LAST_3D_PROBE_FRAME.load(Ordering::Relaxed)) >= 3;
        let want_probe = std::env::var_os("VICTORY_PIXEL_PROBE").is_some_and(|v| v == "1")
            && (frame == 30 || (frame >= 120 && frame % 120 == 0) || probe_3d)
            || graph_dump;
        if want_probe && probe_3d {
            LAST_3D_PROBE_FRAME.store(frame, Ordering::Relaxed);
        }
        if want_probe
            || (std::env::var_os("VICTORY_VK_DRAW_TRACE").is_some_and(|v| v == "1") && frame <= 4)
        {
            tracing::info!(
                frame,
                front_res = format_args!("{:#x}", front_res as usize),
                front_info = ?front_info.map(|(_, w, h, f, l)| (w, h, f, l)),
                "[VK-PRESENT-TRACE]"
            );
        }

        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.present_cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { dev.allocate_command_buffers(&alloc) }?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { dev.begin_command_buffer(cmd, &begin) }?;

        // Transition swapchain image UNDEFINED -> TRANSFER_DST_OPTIMAL
        let to_dst = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(sc_img)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        unsafe {
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );
        }

        let mut blitted_front = false;
        let mut probe_rb: Option<(super::memory::HostBuffer, u32, u32, vk::Format)> = None;

        if let Some((src_img, sw, sh, fmt, old_layout)) = front_info {
            let to_src = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(src_img)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })];
            let blit = vk::ImageBlit {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                src_offsets: [
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: sw as i32,
                        y: sh as i32,
                        z: 1,
                    },
                ],
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                dst_offsets: [
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: self.extent.width as i32,
                        y: self.extent.height as i32,
                        z: 1,
                    },
                ],
            };
            unsafe {
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_src),
                );
                dev.cmd_blit_image(
                    cmd,
                    src_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    sc_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[blit],
                    vk::Filter::LINEAR,
                );
            }
            if want_probe {
                let bpp: u64 = if fmt == vk::Format::R16G16B16A16_SFLOAT {
                    8
                } else {
                    4
                };
                let rb_bytes = u64::from(sw.max(1)) * u64::from(sh.max(1)) * bpp;
                if let Ok(rb) = super::memory::HostBuffer::new(
                    &host.vk_dev,
                    rb_bytes,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    true,
                ) {
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: sw.max(1),
                            height: sh.max(1),
                            depth: 1,
                        });
                    unsafe {
                        dev.cmd_copy_image_to_buffer(
                            cmd,
                            src_img,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            rb.buffer,
                            &[region],
                        );
                    }
                    probe_rb = Some((rb, sw.max(1), sh.max(1), fmt));
                }
            }
            blitted_front = true;
        } else {
            let clear = vk::ClearColorValue {
                float32: [0.02, 0.02, 0.05, 1.0],
            };
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            unsafe {
                dev.cmd_clear_color_image(
                    cmd,
                    sc_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
            }
        }

        // Transition swapchain image TRANSFER_DST_OPTIMAL -> PRESENT_SRC_KHR
        let to_present = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .image(sc_img)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        unsafe {
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_present),
            );
            dev.end_command_buffer(cmd)?;
        }

        let wait_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.acquire_sem)
            .stage_mask(vk::PipelineStageFlags2::TRANSFER)];
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let sig_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.present_sem)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&sig_infos);

        let present_res = {
            let queue = host
                .vk_dev
                .graphics_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            unsafe { dev.queue_submit2(*queue, &[submit], vk::Fence::null()) }?;
            let scs = [self.swapchain];
            let idxs = [img_idx];
            let sems = [self.present_sem];
            let pi = vk::PresentInfoKHR::default()
                .wait_semaphores(&sems)
                .swapchains(&scs)
                .image_indices(&idxs);
            let pr = unsafe { self.swapchain_loader.queue_present(*queue, &pi) };
            let _ = unsafe { dev.queue_wait_idle(*queue) };
            pr
        };
        unsafe { dev.free_command_buffers(self.present_cmd_pool, &[cmd]) };

        if let Some((rb, pw, ph, fmt)) = probe_rb {
            emit_pixel_probe(frame, pw, ph, fmt, blitted_front, rb.as_slice());
            rb.destroy(&host.vk_dev);
        } else if want_probe {
            tracing::info!(
                "[B580-PIXEL-PROBE] frame={frame} size=0x0 fmt=NONE blitted={blitted_front} \
                 nonzero_pixels=0/0 max_rgb=(0,0,0) avg_rgb=(0.0,0.0,0.0)"
            );
        }

        if blitted_front {
            super::replay::set_frontbuffer_layout(
                front_res,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
        }
        if suboptimal || matches!(present_res, Err(vk::Result::ERROR_OUT_OF_DATE_KHR)) {
            let (w, h) = (
                WINDOW_WIDTH.load(Ordering::Relaxed),
                WINDOW_HEIGHT.load(Ordering::Relaxed),
            );
            let _ = self.recreate(&host.vk_dev, w, h);
        }
        Ok(())
    }

    pub fn destroy(self, vk_dev: &VulkanDevice) {
        unsafe {
            vk_dev.device.destroy_command_pool(self.present_cmd_pool, None);
            vk_dev.device.destroy_semaphore(self.acquire_sem, None);
            vk_dev.device.destroy_semaphore(self.present_sem, None);
            for v in self.views {
                vk_dev.device.destroy_image_view(v, None);
            }
            self.swapchain_loader.destroy_swapchain(self.swapchain, None);
            self.surface_loader.destroy_surface(self.surface, None);
        }
    }
}

fn build_swapchain_images(
    vk_dev: &VulkanDevice,
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    old_swapchain: vk::SwapchainKHR,
    width: u32,
    height: u32,
) -> Result<(
    vk::SwapchainKHR,
    vk::Format,
    vk::Extent2D,
    Vec<vk::Image>,
    Vec<vk::ImageView>,
)> {
    let caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(vk_dev.physical_device, surface)
    }
    .context("get_physical_device_surface_capabilities")?;
    let formats = unsafe {
        surface_loader.get_physical_device_surface_formats(vk_dev.physical_device, surface)
    }
    .context("get_physical_device_surface_formats")?;
    let modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(vk_dev.physical_device, surface)
    }
    .context("get_physical_device_surface_present_modes")?;

    let chosen_fmt = formats
        .iter()
        .copied()
        .find(|f| {
            f.format == vk::Format::B8G8R8A8_UNORM
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| formats.first().copied())
        .ok_or_else(|| anyhow::anyhow!("no supported Vulkan surface formats"))?;

    let want_fifo = std::env::var("VICTORY_PRESENT_MODE")
        .is_ok_and(|v| v.eq_ignore_ascii_case("fifo"));
    let present_mode = if !want_fifo && modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else {
        vk::PresentModeKHR::FIFO
    };

    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };
    let image_count = (caps.min_image_count + 1)
        .max(3)
        .min(if caps.max_image_count > 0 {
            caps.max_image_count
        } else {
            3
        });

    let sc_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(chosen_fmt.format)
        .image_color_space(chosen_fmt.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let swapchain = unsafe { swapchain_loader.create_swapchain(&sc_info, None) }
        .context("vkCreateSwapchainKHR")?;
    let images = unsafe { swapchain_loader.get_swapchain_images(swapchain) }
        .context("vkGetSwapchainImagesKHR")?;

    let mut views = Vec::with_capacity(images.len());
    for &img in &images {
        let vi = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(chosen_fmt.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        views.push(
            unsafe { vk_dev.device.create_image_view(&vi, None) }
                .context("vkCreateImageView(swapchain)")?,
        );
    }

    tracing::info!(
        width = extent.width,
        height = extent.height,
        images = images.len(),
        ?present_mode,
        "Native Linux Vulkan swapchain created"
    );

    Ok((swapchain, chosen_fmt.format, extent, images, views))
}

// ---------------------------------------------------------------------------
// Dedicated Non-Blocking `winit` Wayland/X11 Event Loop Thread
// ---------------------------------------------------------------------------

enum WindowMsg {
    SetTitle(String),
}

struct WindowEventApp {
    host: &'static VulkanHost,
    window: Option<Arc<Window>>,
}

impl ApplicationHandler<WindowMsg> for WindowEventApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let (w, h) = configured_resolution();
        let attrs = Window::default_attributes()
            .with_title("Americas | Victory Native Vulkan — Intel Arc B580")
            .with_inner_size(LogicalSize::new(w, h));
        match event_loop.create_window(attrs) {
            Ok(win) => {
                let win = Arc::new(win);
                match VulkanSwapchain::from_window(&self.host.vk_dev, &*win, w, h) {
                    Ok(sc) => {
                        *SHARED_SWAPCHAIN.lock().unwrap_or_else(|e| e.into_inner()) = Some(sc);
                        self.window = Some(win);
                    }
                    Err(e) => tracing::warn!(error = %e, "VulkanSwapchain init failed"),
                }
            }
            Err(e) => tracing::warn!(error = %e, "winit window creation failed"),
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, msg: WindowMsg) {
        match msg {
            WindowMsg::SetTitle(title) => {
                if let Some(win) = &self.window {
                    win.set_title(&title);
                }
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // Keep Wayland/X11 compositor ping/pong responsive every <= 8ms with ~0% CPU.
        event_loop.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_millis(8),
        ));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.host.save_pipeline_cache();
                event_loop.exit();
                std::process::exit(0);
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    WINDOW_WIDTH.store(new_size.width, Ordering::Relaxed);
                    WINDOW_HEIGHT.store(new_size.height, Ordering::Relaxed);
                    *PENDING_RESIZE.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((new_size.width, new_size.height));
                }
            }
            WindowEvent::Focused(f) => set_window_focused(f),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key
                    && let Some(vk_code) = keycode_to_win_vk(code)
                {
                    push_window_key(vk_code, event.state == ElementState::Pressed);
                }
            }
            _ => {}
        }
    }
}

fn keycode_to_win_vk(code: KeyCode) -> Option<u8> {
    Some(match code {
        KeyCode::Enter | KeyCode::NumpadEnter => 0x0D,
        KeyCode::Escape => 0x1B,
        KeyCode::Space => 0x20,
        KeyCode::ArrowLeft => 0x25,
        KeyCode::ArrowUp => 0x26,
        KeyCode::ArrowRight => 0x27,
        KeyCode::ArrowDown => 0x28,
        KeyCode::KeyA => b'A',
        KeyCode::KeyB => b'B',
        KeyCode::KeyD => b'D',
        KeyCode::KeyE => b'E',
        KeyCode::KeyQ => b'Q',
        KeyCode::KeyS => b'S',
        KeyCode::KeyW => b'W',
        KeyCode::KeyX => b'X',
        KeyCode::KeyY => b'Y',
        KeyCode::ShiftLeft | KeyCode::ShiftRight => 0x10,
        KeyCode::ControlLeft | KeyCode::ControlRight => 0x11,
        KeyCode::Tab => 0x09,
        KeyCode::Backspace => 0x08,
        _ => return None,
    })
}

static WINDOW_PROXY: OnceLock<Option<EventLoopProxy<WindowMsg>>> = OnceLock::new();

/// Performs Vulkan swapchain presentation on the calling GPU thread (never blocking `winit`!).
pub fn present_frame(
    host: &'static VulkanHost,
    front_resource: This,
    frame: u64,
    title: Option<String>,
) {
    if !has_display() {
        return;
    }
    let proxy = WINDOW_PROXY.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<Option<EventLoopProxy<WindowMsg>>>(1);
        let _ = std::thread::Builder::new()
            .name("victory-vk-window".into())
            .spawn(move || {
                // Window callbacks can enter guest PE code (e.g. title UI or
                // device callbacks). Give this host-created thread its own
                // Win64 TEB so __chkstk reads stack bounds for this pthread.
                let _ = victory_loader::linux_teb::init_guest_thread();
                let mut builder = EventLoop::<WindowMsg>::with_user_event();
                EventLoopBuilderExtWayland::with_any_thread(&mut builder, true);
                EventLoopBuilderExtX11::with_any_thread(&mut builder, true);
                let Ok(event_loop) = builder.build() else {
                    let _ = tx.send(None);
                    return;
                };
                event_loop.set_control_flow(ControlFlow::WaitUntil(
                    Instant::now() + Duration::from_millis(8),
                ));
                let proxy = event_loop.create_proxy();
                let _ = tx.send(Some(proxy));
                let mut app = WindowEventApp { host, window: None };
                let _ = event_loop.run_app(&mut app);
            });
        rx.recv().ok().flatten()
    });

    if let (Some(p), Some(t)) = (proxy, title) {
        let mut last = LAST_TITLE_UPDATE.lock().unwrap_or_else(|e| e.into_inner());
        let due = last.is_none_or(|prev| prev.elapsed() >= Duration::from_millis(500));
        if due {
            *last = Some(Instant::now());
            drop(last);
            let _ = p.send_event(WindowMsg::SetTitle(t));
        }
    }

    if let Ok(mut guard) = SHARED_SWAPCHAIN.try_lock()
        && let Some(sc) = guard.as_mut()
    {
        let started = super::replay::timing_enabled().then(Instant::now);
        let _ = sc.present_resource(host, front_resource, frame);
        if let Some(t) = started { host.profile.present_ns.fetch_add(t.elapsed().as_nanos().min(u64::MAX as u128) as u64, std::sync::atomic::Ordering::Relaxed); }
        let captured = super::replay::frame_graph_captured();
        if captured != 0 && captured == frame {
            let info = super::replay::frontbuffer_info(front_resource).map(|(_, w, h, f, _)| (w, h, f));
            tracing::info!(index="present", kind="PresentX", frame, resource=format_args!("0x{:x}", front_resource as usize), info=?info, "[B580-FRAME-GRAPH]");
        }
    }
}

fn emit_pixel_probe(
    frame: u64,
    w: u32,
    h: u32,
    fmt: vk::Format,
    blitted: bool,
    data: &[u8],
) {
    let total = u64::from(w) * u64::from(h);
    let mut nonzero = 0u64;
    let (mut mr, mut mg, mut mb) = (0u8, 0u8, 0u8);
    let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);

    if fmt == vk::Format::R16G16B16A16_SFLOAT {
        for px in data.chunks_exact(8).take(total as usize) {
            let f16_to_u8 = |lo: u8, hi: u8| -> u8 {
                let bits = u16::from_le_bytes([lo, hi]);
                let sign = (bits >> 15) & 1;
                if sign != 0 || (bits & 0x7FFF) == 0 {
                    return 0;
                }
                let exp = ((bits >> 10) & 0x1F) as i32 - 15;
                let mant = (bits & 0x3FF) as f32 / 1024.0;
                let v = (1.0 + mant) * (2.0f32).powi(exp);
                (v.clamp(0.0, 1.0) * 255.0) as u8
            };
            let (r, g, b) = (f16_to_u8(px[0], px[1]), f16_to_u8(px[2], px[3]), f16_to_u8(px[4], px[5]));
            if r != 0 || g != 0 || b != 0 {
                nonzero += 1;
            }
            mr = mr.max(r);
            mg = mg.max(g);
            mb = mb.max(b);
            sr += u64::from(r);
            sg += u64::from(g);
            sb += u64::from(b);
        }
    } else if fmt == vk::Format::A2B10G10R10_UNORM_PACK32 {
        for px in data.chunks_exact(4).take(total as usize) {
            let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            let r = (((v & 0x3FF) * 255) / 1023) as u8;
            let g = ((((v >> 10) & 0x3FF) * 255) / 1023) as u8;
            let b = ((((v >> 20) & 0x3FF) * 255) / 1023) as u8;
            if r != 0 || g != 0 || b != 0 {
                nonzero += 1;
            }
            mr = mr.max(r);
            mg = mg.max(g);
            mb = mb.max(b);
            sr += u64::from(r);
            sg += u64::from(g);
            sb += u64::from(b);
        }
    } else {
        let is_bgra = matches!(fmt, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB);
        for px in data.chunks_exact(4).take(total as usize) {
            let (r, g, b) = if is_bgra {
                (px[2], px[1], px[0])
            } else {
                (px[0], px[1], px[2])
            };
            if r != 0 || g != 0 || b != 0 {
                nonzero += 1;
            }
            mr = mr.max(r);
            mg = mg.max(g);
            mb = mb.max(b);
            sr += u64::from(r);
            sg += u64::from(g);
            sb += u64::from(b);
        }
    }
    let denom = total.max(1) as f64;
    tracing::info!(
        "[B580-PIXEL-PROBE] frame={frame} size={w}x{h} fmt={fmt:?} blitted={blitted} \
         nonzero_pixels={nonzero}/{total} max_rgb=({mr},{mg},{mb}) avg_rgb=({:.1},{:.1},{:.1})",
        sr as f64 / denom,
        sg as f64 / denom,
        sb as f64 / denom
    );
    // Optional diagnostic frame dump to `VICTORY_DUMP_DIR` (outside repository) for visual QA.
    let graph_dump = super::replay::frame_graph_captured() == frame && frame != 0;
    let dump_dir = std::env::var("VICTORY_DUMP_DIR").ok();
    if (graph_dump || dump_dir.as_deref().is_some_and(|d| !d.is_empty()))
        && blitted
        && w > 0
        && h > 0
        && matches!(
            fmt,
            vk::Format::R8G8B8A8_UNORM
                | vk::Format::R8G8B8A8_SRGB
                | vk::Format::B8G8R8A8_UNORM
                | vk::Format::B8G8R8A8_SRGB
        )
    {
        let is_bgra = matches!(fmt, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB);
        // Write 2x-downscaled full frame PPM for fast visual inspection.
        let step = if w >= 1920 { 2usize } else { 1usize };
        let ow = (w as usize) / step;
        let oh = (h as usize) / step;
        let mut rgb = Vec::with_capacity(ow * oh * 3);
        for y in 0..oh {
            let sy = y * step;
            for x in 0..ow {
                let sx = x * step;
                let off = (sy * (w as usize) + sx) * 4;
                if off + 4 <= data.len() {
                    if is_bgra {
                        rgb.push(data[off + 2]);
                        rgb.push(data[off + 1]);
                        rgb.push(data[off]);
                    } else {
                        rgb.push(data[off]);
                        rgb.push(data[off + 1]);
                        rgb.push(data[off + 2]);
                    }
                } else {
                    rgb.extend_from_slice(&[0, 0, 0]);
                }
            }
        }
        let dir = if graph_dump {
            std::path::PathBuf::from("logs")
        } else {
            std::path::PathBuf::from(dump_dir.unwrap_or_default())
        };
        let _ = std::fs::create_dir_all(&dir);
        let file_name = if graph_dump {
            format!("cutscene_frame_{frame}.ppm")
        } else {
            format!("frame_{frame:05}.ppm")
        };
        let path = dir.join(file_name);
        if let Ok(mut f) = std::fs::File::create(&path) {
            use std::io::Write;
            let _ = write!(f, "P6\n{ow} {oh}\n255\n");
            let _ = f.write_all(&rgb);
        }
    }
}

fn create_linux_surface(
    entry: &ash::Entry,
    instance: &ash::Instance,
    display: RawDisplayHandle,
    window: RawWindowHandle,
) -> Result<vk::SurfaceKHR> {
    match (display, window) {
        (RawDisplayHandle::Wayland(d), RawWindowHandle::Wayland(w)) => {
            let loader = ash::khr::wayland_surface::Instance::new(entry, instance);
            let info = vk::WaylandSurfaceCreateInfoKHR::default()
                .display(d.display.as_ptr())
                .surface(w.surface.as_ptr());
            unsafe { loader.create_wayland_surface(&info, None) }
                .context("vkCreateWaylandSurfaceKHR")
        }
        (RawDisplayHandle::Xcb(d), RawWindowHandle::Xcb(w)) => {
            let loader = ash::khr::xcb_surface::Instance::new(entry, instance);
            let conn = d
                .connection
                .map(|p| p.as_ptr())
                .unwrap_or(std::ptr::null_mut());
            let info = vk::XcbSurfaceCreateInfoKHR::default()
                .connection(conn)
                .window(w.window.get());
            unsafe { loader.create_xcb_surface(&info, None) }.context("vkCreateXcbSurfaceKHR")
        }
        (RawDisplayHandle::Xlib(d), RawWindowHandle::Xlib(w)) => {
            let loader = ash::khr::xlib_surface::Instance::new(entry, instance);
            let dpy = d
                .display
                .map(|p| p.as_ptr())
                .unwrap_or(std::ptr::null_mut());
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(dpy)
                .window(w.window);
            unsafe { loader.create_xlib_surface(&info, None) }.context("vkCreateXlibSurfaceKHR")
        }
        _ => anyhow::bail!("unsupported Linux window/display handle pair"),
    }
}
