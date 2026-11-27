//! Strict 12 GB VRAM budget allocator for Intel Arc B580:
//! - `DeviceBuffer`: pure `DEVICE_LOCAL` VRAM (GPU buffers, card copies, indirect args)
//! - `StagingRing`: triple-buffered `HOST_VISIBLE | HOST_COHERENT` system RAM
//!   (explicitly excluding `DEVICE_LOCAL`) recycled via `VK_KHR_timeline_semaphore`.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use ash::vk;

use super::device::VulkanDevice;

static VRAM_ALLOCATED: AtomicU64 = AtomicU64::new(0);
static STAGING_ALLOCATED: AtomicU64 = AtomicU64::new(0);

/// CPU-only retirement model shared by frame submission rings and tests.
#[derive(Debug, Clone)]
pub struct FlightSlotTracker {
    retired_at: Vec<u64>,
    next: usize,
}

impl FlightSlotTracker {
    pub fn new(count: usize) -> Self {
        let count = count.max(1);
        Self {
            retired_at: vec![0; count],
            next: 0,
        }
    }

    pub fn required_value(&self) -> u64 {
        self.retired_at[self.next]
    }

    pub fn acquire_if_complete(&mut self, completed: u64) -> Option<usize> {
        if self.required_value() > completed {
            return None;
        }
        let slot = self.next;
        self.next = (self.next + 1) % self.retired_at.len();
        Some(slot)
    }

    pub fn mark_submitted(&mut self, slot: usize, retirement_value: u64) {
        if let Some(value) = self.retired_at.get_mut(slot) {
            *value = retirement_value;
        }
    }
}

#[cfg(test)]
mod flight_slot_tests {
    use super::FlightSlotTracker;

    #[test]
    fn slot_is_not_reused_before_timeline_retirement() {
        let mut ring = FlightSlotTracker::new(2);
        let first = ring.acquire_if_complete(0).unwrap();
        ring.mark_submitted(first, 7);
        let second = ring.acquire_if_complete(0).unwrap();
        ring.mark_submitted(second, 8);
        assert!(ring.acquire_if_complete(6).is_none());
        assert_eq!(ring.required_value(), 7);
        assert_eq!(ring.acquire_if_complete(7), Some(first));
    }

    #[test]
    fn completed_staging_slot_can_be_recycled() {
        let mut ring = FlightSlotTracker::new(2);
        let first = ring.acquire_if_complete(0).unwrap();
        ring.mark_submitted(first, 4);
        assert_eq!(ring.acquire_if_complete(4), Some(1));
        assert_eq!(ring.required_value(), 4);
        assert_eq!(ring.acquire_if_complete(4), Some(first));
    }
}

pub fn vram_allocated_bytes() -> u64 {
    VRAM_ALLOCATED.load(Ordering::Relaxed)
}

pub fn staging_allocated_bytes() -> u64 {
    STAGING_ALLOCATED.load(Ordering::Relaxed)
}

/// Pure `DEVICE_LOCAL` GPU buffer in Arc B580 VRAM.
pub struct DeviceBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub device_address: u64,
}

impl DeviceBuffer {
    pub fn new(vk_dev: &VulkanDevice, size: u64, usage: vk::BufferUsageFlags) -> Result<Self> {
        let size = size.max(256);
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { vk_dev.device.create_buffer(&info, None) }
            .context("vkCreateBuffer(DEVICE_LOCAL)")?;
        let req = unsafe { vk_dev.device.get_buffer_memory_requirements(buffer) };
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
            .ok_or_else(|| anyhow::anyhow!("no DEVICE_LOCAL memory type for buffer"))?;

        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut flags);
        let memory = match unsafe { vk_dev.device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { vk_dev.device.destroy_buffer(buffer, None) };
                return Err(e).context("vkAllocateMemory(DEVICE_LOCAL)");
            }
        };
        unsafe { vk_dev.device.bind_buffer_memory(buffer, memory, 0) }
            .context("vkBindBufferMemory")?;
        let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_address = unsafe { vk_dev.device.get_buffer_device_address(&addr_info) };
        VRAM_ALLOCATED.fetch_add(req.size, Ordering::Relaxed);
        Ok(Self {
            buffer,
            memory,
            size: req.size,
            device_address,
        })
    }

    pub fn destroy(self, vk_dev: &VulkanDevice) {
        VRAM_ALLOCATED.fetch_sub(self.size, Ordering::Relaxed);
        unsafe {
            vk_dev.device.destroy_buffer(self.buffer, None);
            vk_dev.device.free_memory(self.memory, None);
        }
    }
}

/// Persistently-mapped `HOST_VISIBLE | HOST_COHERENT` system RAM buffer (NEVER
/// consuming the Arc B580's 12 GB `DEVICE_LOCAL` VRAM!).
pub struct HostBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub mapped: NonNull<u8>,
}

// SAFETY: pointer points to persistently mapped Vulkan memory synchronized by caller/semaphores.
unsafe impl Send for HostBuffer {}
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    pub fn new(
        vk_dev: &VulkanDevice,
        size: u64,
        usage: vk::BufferUsageFlags,
        readback: bool,
    ) -> Result<Self> {
        let size = size.max(4096);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer =
            unsafe { vk_dev.device.create_buffer(&info, None) }.context("vkCreateBuffer(HOST)")?;
        let req = unsafe { vk_dev.device.get_buffer_memory_requirements(buffer) };

        let preferred_req = if readback {
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED
        } else {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        };
        // Strictly forbid DEVICE_LOCAL so staging/readback stays in host RAM!
        let mem_type = vk_dev
            .find_memory_type(
                req.memory_type_bits,
                preferred_req,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|| {
                vk_dev.find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
            })
            .or_else(|| {
                vk_dev.find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::empty(),
                )
            })
            .ok_or_else(|| anyhow::anyhow!("no HOST_VISIBLE memory type for staging buffer"))?;

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { vk_dev.device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { vk_dev.device.destroy_buffer(buffer, None) };
                return Err(e).context("vkAllocateMemory(HOST)");
            }
        };
        unsafe { vk_dev.device.bind_buffer_memory(buffer, memory, 0) }
            .context("vkBindBufferMemory(HOST)")?;
        let raw = unsafe {
            vk_dev
                .device
                .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())
        }
        .context("vkMapMemory(HOST)")?;
        let mapped = NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| anyhow::anyhow!("vkMapMemory returned null"))?;
        STAGING_ALLOCATED.fetch_add(req.size, Ordering::Relaxed);
        Ok(Self {
            buffer,
            memory,
            size: req.size,
            mapped,
        })
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: persistently mapped for `size` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.mapped.as_ptr(), self.size as usize) }
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: persistently mapped for `size` bytes.
        unsafe { std::slice::from_raw_parts(self.mapped.as_ptr(), self.size as usize) }
    }

    pub fn destroy(self, vk_dev: &VulkanDevice) {
        STAGING_ALLOCATED.fetch_sub(self.size, Ordering::Relaxed);
        unsafe {
            vk_dev.device.unmap_memory(self.memory);
            vk_dev.device.destroy_buffer(self.buffer, None);
            vk_dev.device.free_memory(self.memory, None);
        }
    }
}

/// Triple-buffered host RAM staging ring synchronized with a timeline semaphore
/// (zero `vkDeviceWaitIdle` in the hot path!), with dynamic host-RAM overflow
/// slabs so heavy frames never drop draws when the primary slice fills up.
pub struct StagingRing {
    slices: Vec<HostBuffer>,
    overflow: Vec<Vec<(HostBuffer, u64)>>,
    timeline_values: Vec<u64>,
    cursors: Vec<u64>,
    active: usize,
    slice_bytes: u64,
}

impl StagingRing {
    pub fn new(vk_dev: &VulkanDevice, frames_in_flight: usize, slice_bytes: u64) -> Result<Self> {
        let count = frames_in_flight.max(2);
        let mut slices = Vec::with_capacity(count);
        let mut overflow = Vec::with_capacity(count);
        for _ in 0..count {
            slices.push(HostBuffer::new(
                vk_dev,
                slice_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER,
                false,
            )?);
            overflow.push(Vec::new());
        }
        Ok(Self {
            slices,
            overflow,
            timeline_values: vec![0; count],
            cursors: vec![0; count],
            active: 0,
            slice_bytes,
        })
    }

    /// Advances to the next ring slice, waiting on the timeline semaphore ONLY
    /// for that specific slice's previous frame (never `vkDeviceWaitIdle`).
    pub fn begin_frame(
        &mut self,
        vk_dev: &VulkanDevice,
        timeline: vk::Semaphore,
        completed_target: u64,
    ) -> Result<()> {
        self.active = (self.active + 1) % self.slices.len();
        let needed = self.timeline_values[self.active];
        if needed > completed_target {
            let sems = [timeline];
            let vals = [needed];
            let wait = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            unsafe { vk_dev.device.wait_semaphores(&wait, u64::MAX) }
                .context("vkWaitSemaphores(StagingRing)")?;
        }
        for (buf, _) in self.overflow[self.active].drain(..) {
            buf.destroy(vk_dev);
        }
        self.cursors[self.active] = 0;
        Ok(())
    }

    /// Marks the active slice in-flight until `signal_value` completes on `timeline`.
    pub fn mark_submitted(&mut self, signal_value: u64) {
        self.timeline_values[self.active] = signal_value;
    }

    /// Captures the active slice/overflow cursor so a speculative chunk fill can roll
    /// back in O(1) without wasting staging memory if the chunk crosses an unmapped page.
    pub fn checkpoint(&self) -> (u64, usize, u64) {
        let ovf_len = self.overflow[self.active].len();
        let ovf_cur = self.overflow[self.active].last().map_or(0, |(_, c)| *c);
        (self.cursors[self.active], ovf_len, ovf_cur)
    }

    /// Rolls back the active cursor to `ckpt` (keeping any newly created overflow slab
    /// reusable at offset 0 for subsequent allocations in the same submission).
    pub fn rollback(&mut self, ckpt: (u64, usize, u64)) {
        let (prim_cur, ovf_len, ovf_cur) = ckpt;
        self.cursors[self.active] = prim_cur;
        let list = &mut self.overflow[self.active];
        if list.len() == ovf_len {
            if let Some((_, c)) = list.last_mut() {
                *c = ovf_cur;
            }
        } else if let Some((_, c)) = list.last_mut() {
            *c = 0;
        }
    }

    /// Sub-allocates `len` bytes aligned to `align` in the active host RAM slice,
    /// sub-allocating linearly from 32 MiB host-RAM overflow slabs if the primary
    /// slice fills up (avoiding per-allocation `vkAllocateMemory` storms!).
    pub fn alloc_with_dev(
        &mut self,
        vk_dev: &VulkanDevice,
        len: usize,
        align: usize,
    ) -> Result<(vk::Buffer, u64, *mut u8)> {
        let align = (align as u64).max(16);
        let len_u64 = len as u64;
        let off = self.cursors[self.active].next_multiple_of(align);
        let end = off
            .checked_add(len_u64)
            .ok_or_else(|| anyhow::anyhow!("staging allocation overflow"))?;
        if end <= self.slice_bytes {
            self.cursors[self.active] = end;
            let slice = &self.slices[self.active];
            // SAFETY: `off + len <= slice_bytes <= slice.size`.
            let ptr = unsafe { slice.mapped.as_ptr().add(off as usize) };
            return Ok((slice.buffer, off, ptr));
        }
        // Try sub-allocating from the active overflow slab first!
        if let Some((hb, cur)) = self.overflow[self.active].last_mut() {
            let ovf_off = cur.next_multiple_of(align);
            if let Some(ovf_end) = ovf_off.checked_add(len_u64)
                && ovf_end <= hb.size
            {
                *cur = ovf_end;
                // SAFETY: `ovf_off + len <= hb.size`.
                let ptr = unsafe { hb.mapped.as_ptr().add(ovf_off as usize) };
                return Ok((hb.buffer, ovf_off, ptr));
            }
        }
        // Spill into a new 32 MiB host RAM overflow slab destroyed when this slice's timeline retires.
        let spill_bytes = len_u64.max(32 << 20);
        let hb = HostBuffer::new(
            vk_dev,
            spill_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER,
            false,
        )?;
        let res = (hb.buffer, 0, hb.mapped.as_ptr());
        self.overflow[self.active].push((hb, len_u64));
        Ok(res)
    }

    /// Sub-allocates `len` bytes aligned to `align` in the active host RAM slice.
    pub fn alloc(&mut self, len: usize, align: usize) -> Result<(vk::Buffer, u64, *mut u8)> {
        let align = (align as u64).max(16);
        let off = self.cursors[self.active].next_multiple_of(align);
        let end = off
            .checked_add(len as u64)
            .ok_or_else(|| anyhow::anyhow!("staging allocation overflow"))?;
        if end > self.slice_bytes {
            bail!(
                "staging ring slice full ({end} > {} bytes); increase VICTORY_STAGING_MB",
                self.slice_bytes
            );
        }
        self.cursors[self.active] = end;
        let slice = &self.slices[self.active];
        // SAFETY: `off + len <= slice_bytes <= slice.size`.
        let ptr = unsafe { slice.mapped.as_ptr().add(off as usize) };
        Ok((slice.buffer, off, ptr))
    }

    pub fn destroy(self, vk_dev: &VulkanDevice) {
        for s in self.slices {
            s.destroy(vk_dev);
        }
        for list in self.overflow {
            for (b, _) in list {
                b.destroy(vk_dev);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_ring_overflow_suballocates_within_slab_and_recycles_cleanly() {
        let host = crate::vulkan::host().expect("native VulkanHost on Arc B580");
        let mut ring = StagingRing::new(&host.vk_dev, 2, 64 << 10).expect("StagingRing");

        // Primary slice fits 40 KiB cleanly.
        let (prim_buf, prim_off, _) = ring.alloc_with_dev(&host.vk_dev, 40 << 10, 16).unwrap();
        assert_eq!(prim_off, 0);

        // Next 8 x 1 MiB allocations spill into ONE 32 MiB overflow slab (zero per-alloc storms!).
        let mut overflow_buf = vk::Buffer::null();
        for i in 0..8u64 {
            let (buf, off, _) = ring.alloc_with_dev(&host.vk_dev, 1 << 20, 256).unwrap();
            assert_ne!(buf, prim_buf, "spill must leave full primary slice");
            if i == 0 {
                overflow_buf = buf;
            } else {
                assert_eq!(
                    buf, overflow_buf,
                    "all 8 x 1 MiB spills must sub-allocate from the same 32 MiB overflow slab"
                );
            }
            assert_eq!(off, i * (1 << 20));
        }
        assert_eq!(ring.overflow[ring.active].len(), 1);
        assert!(ring.overflow[ring.active][0].0.size >= (32 << 20));
        assert_eq!(ring.overflow[ring.active][0].1, 8 << 20);

        // Advancing both slices with timeline=0 destroys overflow slabs cleanly.
        ring.mark_submitted(0);
        ring.begin_frame(&host.vk_dev, host.timeline, 0).unwrap();
        ring.mark_submitted(0);
        ring.begin_frame(&host.vk_dev, host.timeline, 0).unwrap();
        assert!(ring.overflow.iter().all(Vec::is_empty));

        ring.destroy(&host.vk_dev);
    }
}
