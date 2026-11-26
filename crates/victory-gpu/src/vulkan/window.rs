//! Native Linux Wayland / X11 presentation surface & Vulkan swapchain (`winit`
//! + `raw-window-handle` + `ash::khr::surface` + `ash::khr::swapchain`).
//!
//! Defaults to 1920x1080 (overridable via `VICTORY_DISPLAY_MODE=WxH`) and
//! selects `MAILBOX` or `FIFO` present mode cleanly. Gracefully reports
//! headless mode when neither `WAYLAND_DISPLAY` nor `DISPLAY` is set.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;

use anyhow::{Context, Result};
use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};

use super::device::VulkanDevice;

/// Current window focus state shared with `victory-hle::modules::gameinput`.
static WINDOW_FOCUSED: AtomicBool = AtomicBool::new(true);
/// Currently pressed Linux keyboard virtual keys (Windows VK codes) from native window.
static PRESSED_VKS: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static WINDOW_WIDTH: AtomicU32 = AtomicU32::new(1920);
static WINDOW_HEIGHT: AtomicU32 = AtomicU32::new(1080);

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
pub struct VulkanSwapchain {
    pub surface_loader: ash::khr::surface::Instance,
    pub swapchain_loader: ash::khr::swapchain::Device,
    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
}

impl VulkanSwapchain {
    /// Creates a Vulkan Wayland/X11 surface and swapchain from any `winit` window.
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

        let surface = create_linux_surface(&vk_dev.entry, &vk_dev.instance, display_handle, window_handle)?;
        let surface_loader = ash::khr::surface::Instance::new(&vk_dev.entry, &vk_dev.instance);
        let swapchain_loader = ash::khr::swapchain::Device::new(&vk_dev.instance, &vk_dev.device);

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
            .min(if caps.max_image_count > 0 { caps.max_image_count } else { 3 });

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
            .clipped(true);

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

        Ok(Self {
            surface_loader,
            swapchain_loader,
            surface,
            swapchain,
            format: chosen_fmt.format,
            extent,
            images,
            views,
        })
    }

    pub fn destroy(self, vk_dev: &VulkanDevice) {
        unsafe {
            for v in self.views {
                vk_dev.device.destroy_image_view(v, None);
            }
            self.swapchain_loader.destroy_swapchain(self.swapchain, None);
            self.surface_loader.destroy_surface(self.surface, None);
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
            let dpy = d.display.map(|p| p.as_ptr()).unwrap_or(std::ptr::null_mut());
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(dpy)
                .window(w.window);
            unsafe { loader.create_xlib_surface(&info, None) }.context("vkCreateXlibSurfaceKHR")
        }
        _ => anyhow::bail!("unsupported Linux window/display handle pair"),
    }
}
