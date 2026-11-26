//! Native Linux `xmem.dll` over `mmap` + `memfd_create` (`pal_linux`).
//!
//! Preserves 100% of Xbox Series unified memory semantics natively on Linux:
//! - Address-bit limits (32-bit `< 4 GiB` and 40-bit `4 GiB..1 TiB` pools);
//! - 64 KiB / 2 MiB alignment and physical-page sections backed by `memfd_create`
//!   so multiple virtual views alias the exact same physical pages (`MAP_SHARED`);
//! - Full integration with `victory_gpu::title_memory_*` write-watch hooks.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::os::fd::{AsRawFd, OwnedFd};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use crate::pal_linux::{
    BOOL, HANDLE, MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READWRITE,
    create_memfd_section, map_memfd_view, process_memory_bytes, unmap_memfd_view,
    virtual_alloc_range, virtual_query,
};
use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;
const PAGE: usize = 64 << 10;
const FRAMES: usize = PAGE >> 12;

const PAGES_2M: u32 = 0x2000_0000;
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
const HOST_PROTECTION: u32 = 0x1FF;
const GRAPHICS: u64 = 3;
const ADDRESS_32BIT: u64 = 4;
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
const HEADER: usize = 2 * size_of::<usize>();

static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn on_wine() -> bool {
    false
}

fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0x1000_0000, u32::MAX as usize),
    };
    (1 << 32, (1usize << bits) - 1)
}

pub extern "win64" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let (lowest, highest) = address_range(flags);
    let align = if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
        2 * MIB
    } else {
        PAGE
    };
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    let prot = if placeholder {
        PAGE_NOACCESS
    } else {
        match protect & HOST_PROTECTION {
            0 => PAGE_NOACCESS,
            p => p,
        }
    };
    let mut clean_kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if base.is_null() {
        clean_kind |= MEM_RESERVE;
    }
    let at = virtual_alloc_range(base, size, clean_kind, prot, lowest, highest, align);
    if !at.is_null() && clean_kind & MEM_COMMIT != 0 {
        let start = if base.is_null() { at } else { base };
        victory_gpu::title_memory_committed(start as usize, size);
    }
    at
}

#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

pub extern "win64" fn XMemVirtualQuery(
    _process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    if out.is_null() {
        return 0;
    }
    unsafe {
        if virtual_query(address, out.cast()) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1F).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "win64" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "win64" fn(*mut c_void, u64);

fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                let sym = victory_pe::ImportSymbol::Name {
                    hint: 0,
                    name: "__XMemAllocationHooks__".into(),
                };
                let found = victory_loader::linux::find_export_in_mapped(base, &sym).unwrap_or(0);
                tracing::info!(found = found != 0, "xmem allocation hooks (Linux)");
                found
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: exported array of two Win64 routine pointers in the title image.
    unsafe { (at as *const [usize; 2]).read() }
}

pub extern "win64" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            let f: AllocRoutine = unsafe { std::mem::transmute(hook) };
            f(size, attributes)
        }
    }
}

pub extern "win64" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            let f: FreeRoutine = unsafe { std::mem::transmute(hook) };
            f(address, attributes)
        }
    }
}

pub extern "win64" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        let len = size.max(1).next_multiple_of(4096);
        return virtual_alloc_range(
            null_mut(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            0x1000_0000,
            u32::MAX as usize,
            PAGE,
        );
    }
    let Some(lay) = layout(size, attributes) else {
        return null_mut();
    };
    let raw = unsafe { alloc(lay) };
    if raw.is_null() {
        return null_mut();
    }
    let user = unsafe { raw.add(lay.align()) };
    unsafe {
        (user.sub(HEADER) as *mut [usize; 2]).write([lay.size(), lay.align()]);
    }
    user.cast()
}

pub extern "win64" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    if attributes & ALLOC_32BIT != 0 {
        crate::pal_linux::virtual_free(address, 0, crate::pal_linux::MEM_RELEASE);
        return;
    }
    let user = address.cast::<u8>();
    let [size, align] = unsafe { (user.sub(HEADER) as *const [usize; 2]).read() };
    if let Ok(lay) = Layout::from_size_align(size, align) {
        unsafe { dealloc(user.sub(align), lay) };
    }
}

pub extern "win64" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages backed by `memfd_create` sections.

struct Section(OwnedFd);

#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Clone)]
struct MappedView {
    base: usize,
    len: usize,
    slice: Slice,
}

struct PhysicalState {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    views: BTreeMap<usize, MappedView>,
}

static PHYSICAL: LazyLock<Mutex<PhysicalState>> = LazyLock::new(|| {
    Mutex::new(PhysicalState {
        next_page: FRAMES,
        pages: HashMap::new(),
        views: BTreeMap::new(),
    })
});

fn physical() -> MutexGuard<'static, PhysicalState> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

pub extern "win64" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    let n = unsafe { *count };
    if n == 0 {
        return 1;
    }
    let Some(size) = n.checked_mul(PAGE) else {
        return 0;
    };
    let Some(fd) = create_memfd_section(size) else {
        tracing::warn!(n, "XMemAllocatePhysicalPages: memfd_create failed");
        unsafe { count.write(0) };
        return 0;
    };
    let fd_id = fd.as_raw_fd() as usize;
    victory_gpu::title_memory_section(fd_id, size as u64, true);
    let section = Arc::new(Section(fd));
    let mut phys = physical();
    let first = phys.next_page;
    phys.next_page += n * FRAMES;
    for index in 0..n {
        let number = first + index * FRAMES;
        phys.pages.insert(
            number,
            Slice {
                section: section.clone(),
                index,
            },
        );
        unsafe { pages.add(index).write(number) };
    }
    tracing::debug!(n, flags = format_args!("{flags:#x}"), "XMemAllocatePhysicalPages (memfd)");
    1
}

pub extern "win64" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut phys = physical();
    for i in 0..n {
        phys.pages.remove(&unsafe { *pages.add(i) });
    }
    1
}

pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let first = offset / PAGE;
    let last = offset.saturating_add(len).div_ceil(PAGE);
    if last > pages.len() {
        return false;
    }
    let phys = physical();
    pages[first..last].iter().all(|p| phys.pages.contains_key(p))
}

pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let mut done = 0usize;
    while done < data.len() {
        let pos = offset + done;
        let pi = pos / PAGE;
        let in_page = pos % PAGE;
        let step = (PAGE - in_page).min(data.len() - done);
        let Some(&page_no) = pages.get(pi) else {
            return false;
        };
        let slice = {
            let phys = physical();
            let Some(s) = phys.pages.get(&page_no) else {
                return false;
            };
            s.clone()
        };
        let file_off = (slice.index * PAGE + in_page) as libc::off_t;
        let wrote = unsafe {
            libc::pwrite(
                slice.section.0.as_raw_fd(),
                data[done..done + step].as_ptr().cast(),
                step,
                file_off,
            )
        };
        if wrote != step as isize {
            return false;
        }
        done += step;
    }
    pages_written(pages, offset, data.len());
    true
}

/// Scratch-mapped window over physical pages (used by `dstorage.rs`).
pub(crate) struct PageWindow {
    ptr: *mut u8,
    len: usize,
    pages: Vec<usize>,
    offset: usize,
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PageWindow {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            let slice = unsafe { std::slice::from_raw_parts(self.ptr, self.len) };
            let _ = write_physical(&self.pages, self.offset, slice);
            let lay = Layout::from_size_align(self.len, 64).unwrap();
            unsafe { dealloc(self.ptr, lay) };
        }
    }
}

pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    if len == 0 || !pages_known(pages, offset, len) {
        return None;
    }
    let lay = Layout::from_size_align(len, 64).ok()?;
    let ptr = unsafe { alloc(lay) };
    if ptr.is_null() {
        return None;
    }
    Some(PageWindow {
        ptr,
        len,
        pages: pages.to_vec(),
        offset,
    })
}

pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let first = offset / PAGE;
    let last = offset.saturating_add(len).div_ceil(PAGE).min(pages.len());
    let phys = physical();
    let mut out = Vec::new();
    for &p in &pages[first..last] {
        let Some(slice) = phys.pages.get(&p) else { continue };
        let fd = slice.section.0.as_raw_fd();
        for v in phys.views.values() {
            if v.slice.section.0.as_raw_fd() == fd
                && slice.index >= v.slice.index
                && (slice.index - v.slice.index) * PAGE < v.len
            {
                let at = v.base + (slice.index - v.slice.index) * PAGE;
                out.push((at, PAGE));
            }
        }
    }
    out
}

pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    for (at, bytes) in shown_at(pages, offset, len) {
        victory_gpu::title_memory_written(at, bytes, true);
    }
}

pub extern "win64" fn XMemMapPhysicalPages(
    base: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    if base.is_null() || n == 0 {
        return null_mut();
    }
    let _changing = victory_gpu::title_memory_remapping();
    let base_addr = base as usize;
    if pages.is_null() {
        let len = n * PAGE;
        unmap_memfd_view(base, len, true);
        physical()
            .views
            .retain(|&b, v| b + v.len <= base_addr || b >= base_addr + len);
        victory_gpu::title_memory_remapped(base_addr, len);
        return base;
    }
    let page_list = unsafe { std::slice::from_raw_parts(pages, n) };
    let mut phys = physical();
    for (i, &pno) in page_list.iter().enumerate() {
        let Some(slice) = phys.pages.get(&pno).cloned() else {
            return null_mut();
        };
        let target = (base_addr + i * PAGE) as *mut c_void;
        let off = (slice.index * PAGE) as u64;
        let mapped = map_memfd_view(slice.section.0.as_raw_fd(), off, target, PAGE, PAGE_READWRITE);
        if mapped.is_null() {
            return null_mut();
        }
        phys.views.insert(
            base_addr + i * PAGE,
            MappedView {
                base: base_addr + i * PAGE,
                len: PAGE,
                slice: slice.clone(),
            },
        );
        victory_gpu::title_memory_view(
            base_addr + i * PAGE,
            PAGE,
            slice.section.0.as_raw_fd() as usize,
            off,
        );
    }
    base
}

pub extern "win64" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    for i in 0..n {
        let address = unsafe { *addresses.add(i) };
        let page = unsafe {
            if pages.is_null() || *pages.add(i) == 0 {
                std::ptr::null()
            } else {
                pages.add(i)
            }
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps `len` bytes at `to` aliasing the same `memfd` backing pages as `from`.
/// When `from == 0` (D3D12_TILE_RANGE_FLAG_NULL), unmaps `[to, to + len)` back to a
/// `PROT_NONE` placeholder matching Windows `xmem.rs`.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let _changing = victory_gpu::title_memory_remapping();
    let total = len as usize;
    if total == 0 {
        return true;
    }
    if from == 0 {
        let ok = unmap_memfd_view(to as *mut c_void, total, true) != 0;
        let base_addr = to as usize;
        physical()
            .views
            .retain(|&b, v| b + v.len <= base_addr || b >= base_addr + total);
        victory_gpu::title_memory_remapped(base_addr, total);
        return ok;
    }
    let mut phys = physical();
    let mut off = 0usize;
    let mut new_views = Vec::new();
    while off < total {
        let src = (from as usize) + off;
        let Some((_, view)) = phys
            .views
            .range(..=src)
            .next_back()
            .filter(|(b, v)| src < **b + v.len)
        else {
            return false;
        };
        let delta = src - view.base;
        let step = (view.len - delta).min(total - off);
        let fd_off = (view.slice.index * PAGE + delta) as u64;
        let dst_addr = (to as usize) + off;
        let mapped = map_memfd_view(
            view.slice.section.0.as_raw_fd(),
            fd_off,
            dst_addr as *mut c_void,
            step,
            PAGE_READWRITE,
        );
        if mapped.is_null() {
            return false;
        }
        new_views.push((
            dst_addr,
            MappedView {
                base: dst_addr,
                len: step,
                slice: Slice {
                    section: view.slice.section.clone(),
                    index: view.slice.index + delta / PAGE,
                },
            },
        ));
        off += step;
    }
    for (k, v) in new_views {
        phys.views.insert(k, v);
    }
    victory_gpu::title_memory_remapped(to as usize, total);
    true
}

#[repr(C)]
#[derive(Default)]
pub struct WorkingSet {
    pub size: usize,
    pub total_physical: usize,
    pub available_physical: usize,
    pub working_set: usize,
    pub peak_working_set: usize,
}

pub extern "win64" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let (rss, _, _) = process_memory_bytes();
    let total = gpu_optimal + standard;
    let used = (rss as usize).min(total);
    unsafe {
        (*out).total_physical = total;
        (*out).available_physical = total.saturating_sub(used);
        (*out).working_set = used;
        (*out).peak_working_set = used;
    }
    1
}

pub extern "win64" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    let standard = victory_gpu::console::current().title_memory().1;
    if kind == 0 {
        TRANSFERRED.fetch_add(size, Ordering::Relaxed);
        i32::from(TRANSFERRED.load(Ordering::Relaxed) <= standard)
    } else {
        TRANSFERRED.fetch_sub(size.min(TRANSFERRED.load(Ordering::Relaxed)), Ordering::Relaxed);
        1
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}
