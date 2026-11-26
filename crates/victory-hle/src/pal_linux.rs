//! Native Linux Platform Abstraction Layer (PAL) & Win32/UCRT/ntdll host API
//! implementation (`extern "win64"` ABI) replacing Windows host pass-through.
//!
//! Provides:
//! - Virtual memory manager (`mmap`/`mprotect`/`madvise`/`memfd_create`) with
//!   64 KiB Windows allocation granularity and physical-page section aliasing;
//! - 100% native Linux `futex` synchronization (`CRITICAL_SECTION`, `SRWLOCK`,
//!   `CONDITION_VARIABLE`, `WaitOnAddress`, `Event`, `Semaphore`, `Mutex`);
//! - Guest thread creation installing `ARCH_SET_GS` TEB/PEB + 2 MiB `sigaltstack`;
//! - High-precision clocks (`CLOCK_MONOTONIC` / `CLOCK_REALTIME`), TLS/FLS,
//!   heaps, strings, `getrandom`, and `.pdata` `RtlLookupFunctionEntry`.

#![allow(non_snake_case, non_camel_case_types)]
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, c_char, c_void};
use std::fs::File;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::PathBuf;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_loader::linux_teb::{current_teb, get_last_error, init_guest_thread, set_last_error};
use victory_pe::ImportSymbol;

pub type BOOL = i32;
pub type HANDLE = *mut c_void;
pub const INVALID_HANDLE_VALUE: HANDLE = (-1isize) as HANDLE;

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x1_0000;
pub const MEM_PRIVATE: u32 = 0x2_0000;
pub const MEM_MAPPED: u32 = 0x4_0000;
pub const MEM_RESET: u32 = 0x8_0000;

pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_GUARD: u32 = 0x100;

pub const WAIT_OBJECT_0: u32 = 0;
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
pub const INFINITE: u32 = 0xFFFF_FFFF;

pub const ERROR_SUCCESS: u32 = 0;
pub const ERROR_FILE_NOT_FOUND: u32 = 2;
pub const ERROR_PATH_NOT_FOUND: u32 = 3;
pub const ERROR_ACCESS_DENIED: u32 = 5;
pub const ERROR_INVALID_HANDLE: u32 = 6;
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
pub const ERROR_NO_MORE_FILES: u32 = 18;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
pub const ERROR_ALREADY_EXISTS: u32 = 183;
pub const ERROR_TIMEOUT: u32 = 1460;

// ---------------------------------------------------------------------------
// 1. Virtual Memory Manager (64 KiB granularity, address-range constraints,
//    and `memfd_create` sections for Xbox physical-page aliasing)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MEMORY_BASIC_INFORMATION {
    pub BaseAddress: *mut c_void,
    pub AllocationBase: *mut c_void,
    pub AllocationProtect: u32,
    pub PartitionId: u16,
    pub _pad0: u16,
    pub RegionSize: usize,
    pub State: u32,
    pub Protect: u32,
    pub Type: u32,
    pub _pad1: u32,
}
const _: () = assert!(size_of::<MEMORY_BASIC_INFORMATION>() == 0x30);

#[derive(Debug, Clone)]
struct VmaEntry {
    alloc_base: usize,
    len: usize,
    alloc_protect: u32,
    protect: u32,
    state: u32,
    kind: u32,
}

static VMAS: LazyLock<Mutex<BTreeMap<usize, VmaEntry>>> = LazyLock::new(|| Mutex::new(BTreeMap::new()));

pub fn win_protect_to_posix(protect: u32) -> i32 {
    match protect & 0xFF {
        PAGE_NOACCESS => libc::PROT_NONE,
        PAGE_READONLY => libc::PROT_READ,
        PAGE_READWRITE | PAGE_WRITECOPY => libc::PROT_READ | libc::PROT_WRITE,
        PAGE_EXECUTE => libc::PROT_EXEC,
        PAGE_EXECUTE_READ => libc::PROT_READ | libc::PROT_EXEC,
        PAGE_EXECUTE_READWRITE => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        _ => libc::PROT_READ | libc::PROT_WRITE,
    }
}

/// Allocates/commits virtual memory in `[lowest, highest]` respecting `align`
/// (minimum 64 KiB Windows allocation granularity).
pub fn virtual_alloc_range(
    base: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
    lowest: usize,
    highest: usize,
    align: usize,
) -> *mut c_void {
    if size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return null_mut();
    }
    let page_len = size.next_multiple_of(4096);
    let prot = if alloc_type & MEM_COMMIT != 0 {
        win_protect_to_posix(protect)
    } else {
        libc::PROT_NONE
    };

    // Committing inside an existing reservation.
    if !base.is_null() && (alloc_type & MEM_RESERVE == 0) && (alloc_type & MEM_COMMIT != 0) {
        let addr = (base as usize) & !4095;
        let end = ((base as usize) + size).next_multiple_of(4096);
        let span = end - addr;
        // SAFETY: updates protection on existing reservation.
        if unsafe { libc::mprotect(addr as *mut c_void, span, prot) } != 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return null_mut();
        }
        let mut map = VMAS.lock().unwrap_or_else(|e| e.into_inner());
        let alloc_base = map
            .range(..=addr)
            .next_back()
            .filter(|(s, e)| addr < **s + e.len)
            .map(|(_, e)| e.alloc_base)
            .unwrap_or(addr);
        map.insert(
            addr,
            VmaEntry {
                alloc_base,
                len: span,
                alloc_protect: protect,
                protect,
                state: MEM_COMMIT,
                kind: MEM_PRIVATE,
            },
        );
        return addr as *mut c_void;
    }

    let gran = align.max(0x1_0000);
    let mapped = if !base.is_null() {
        let addr = (base as usize) & !4095;
        // SAFETY: explicit address reservation via MAP_FIXED_NOREPLACE.
        let p = unsafe {
            libc::mmap(
                addr as *mut c_void,
                page_len,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            null_mut()
        } else {
            p
        }
    } else if highest != 0 && highest < (1usize << 47) {
        map_within_bounds(page_len, prot, lowest.max(0x1000_0000), highest, gran)
    } else {
        // Reserve over-aligned chunk to guarantee `gran` (64 KiB / 2 MiB) alignment.
        let extra = page_len + gran;
        // SAFETY: anonymous mapping trimmed to aligned slice.
        let raw = unsafe {
            libc::mmap(
                null_mut(),
                extra,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            null_mut()
        } else {
            let raw_u = raw as usize;
            let aligned = raw_u.next_multiple_of(gran);
            let head = aligned - raw_u;
            let tail = (raw_u + extra) - (aligned + page_len);
            if head > 0 {
                unsafe { libc::munmap(raw, head) };
            }
            if tail > 0 {
                unsafe { libc::munmap((aligned + page_len) as *mut c_void, tail) };
            }
            aligned as *mut c_void
        }
    };

    if mapped.is_null() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return null_mut();
    }

    let state = if alloc_type & MEM_COMMIT != 0 {
        MEM_COMMIT
    } else {
        MEM_RESERVE
    };
    VMAS.lock().unwrap_or_else(|e| e.into_inner()).insert(
        mapped as usize,
        VmaEntry {
            alloc_base: mapped as usize,
            len: page_len,
            alloc_protect: protect,
            protect,
            state,
            kind: MEM_PRIVATE,
        },
    );
    mapped
}

fn map_within_bounds(len: usize, prot: i32, lowest: usize, highest: usize, align: usize) -> *mut c_void {
    static NEXT_LOW: AtomicUsize = AtomicUsize::new(0x4000_0000);
    static NEXT_HIGH: AtomicUsize = AtomicUsize::new(0x0002_0000_0000);
    let cursor = if highest <= u32::MAX as usize {
        &NEXT_LOW
    } else {
        &NEXT_HIGH
    };
    let start_bound = lowest.next_multiple_of(align);
    let end_bound = highest.saturating_sub(len) & !(align - 1);
    if start_bound > end_bound {
        return null_mut();
    }
    let mut cand = cursor
        .load(Ordering::Relaxed)
        .clamp(start_bound, end_bound)
        .next_multiple_of(align);

    let step = (len.max(align)).next_multiple_of(align);
    for _ in 0..4096 {
        if cand > end_bound {
            cand = start_bound;
        }
        // SAFETY: `MAP_FIXED_NOREPLACE` safely fails with EEXIST if occupied.
        let p = unsafe {
            libc::mmap(
                cand as *mut c_void,
                len,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p != libc::MAP_FAILED && p as usize == cand {
            cursor.store(cand.saturating_add(step), Ordering::Relaxed);
            return p;
        }
        cand = cand.saturating_add(step.max(0x10_0000));
    }
    null_mut()
}

pub fn virtual_free(base: *mut c_void, size: usize, free_type: u32) -> BOOL {
    if base.is_null() {
        return 0;
    }
    let addr = (base as usize) & !4095;
    if free_type & MEM_RELEASE != 0 {
        let mut map = VMAS.lock().unwrap_or_else(|e| e.into_inner());
        let len = map.remove(&addr).map(|e| e.len).unwrap_or(size.next_multiple_of(4096));
        if len > 0 {
            // SAFETY: releasing allocation created by `virtual_alloc_range`.
            unsafe { libc::munmap(addr as *mut c_void, len) };
        }
        return 1;
    }
    if free_type & MEM_DECOMMIT != 0 && size > 0 {
        let len = size.next_multiple_of(4096);
        // SAFETY: releases backing RAM pages while preserving address reservation.
        unsafe {
            libc::madvise(addr as *mut c_void, len, libc::MADV_DONTNEED);
            libc::mprotect(addr as *mut c_void, len, libc::PROT_NONE);
        }
        return 1;
    }
    1
}

pub fn virtual_protect(base: *mut c_void, size: usize, new_protect: u32, old_protect: *mut u32) -> BOOL {
    if base.is_null() || size == 0 {
        return 0;
    }
    let addr = (base as usize) & !4095;
    let end = ((base as usize) + size).next_multiple_of(4096);
    let prev = VMAS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=addr)
        .next_back()
        .map(|(_, e)| e.protect)
        .unwrap_or(PAGE_READWRITE);
    if !old_protect.is_null() {
        unsafe { old_protect.write(prev) };
    }
    let rc = unsafe { libc::mprotect(addr as *mut c_void, end - addr, win_protect_to_posix(new_protect)) };
    if rc == 0 {
        if let Some((_, e)) = VMAS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .range_mut(..=addr)
            .next_back()
            .filter(|(s, e)| addr < **s + e.len)
        {
            e.protect = new_protect;
        }
        1
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
        0
    }
}

pub fn virtual_query(address: *const c_void, out: *mut MEMORY_BASIC_INFORMATION) -> usize {
    if out.is_null() {
        return 0;
    }
    let addr = (address as usize) & !4095;
    let map = VMAS.lock().unwrap_or_else(|e| e.into_inner());
    let mbi = if let Some((start, entry)) = map
        .range(..=addr)
        .next_back()
        .filter(|(s, e)| addr < **s + e.len)
    {
        let start = *start;
        MEMORY_BASIC_INFORMATION {
            BaseAddress: addr as *mut c_void,
            AllocationBase: entry.alloc_base as *mut c_void,
            AllocationProtect: entry.alloc_protect,
            PartitionId: 0,
            _pad0: 0,
            RegionSize: (start + entry.len) - addr,
            State: entry.state,
            Protect: entry.protect,
            Type: entry.kind,
            _pad1: 0,
        }
    } else {
        MEMORY_BASIC_INFORMATION {
            BaseAddress: addr as *mut c_void,
            AllocationBase: null_mut(),
            AllocationProtect: 0,
            PartitionId: 0,
            _pad0: 0,
            RegionSize: 4096,
            State: MEM_FREE,
            Protect: PAGE_NOACCESS,
            Type: 0,
            _pad1: 0,
        }
    };
    // SAFETY: checked non-null.
    unsafe { out.write(mbi) };
    size_of::<MEMORY_BASIC_INFORMATION>()
}

/// Creates an anonymous Linux `memfd_create` section of `size` bytes so Xbox
/// physical pages (`XMemAllocatePhysicalPages` / `XMemMapPhysicalPages`) can
/// be mapped into multiple aliased virtual views via `mmap(MAP_SHARED)`.
pub fn create_memfd_section(size: usize) -> Option<OwnedFd> {
    let name = c"victory-xmem-section";
    // SAFETY: Linux memfd_create syscall with MFD_CLOEXEC.
    let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return None;
    }
    // SAFETY: newly created fd owned exclusively by us.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    if unsafe { libc::ftruncate(owned.as_raw_fd(), size as libc::off_t) } != 0 {
        return None;
    }
    Some(owned)
}

/// Maps `[offset, offset + len)` of a `memfd` section into `target_base` (or
/// kernel-chosen address if `target_base` is null) using `MAP_SHARED` so writes
/// through any aliased view are immediately visible through every other view.
pub fn map_memfd_view(
    fd: RawFd,
    offset: u64,
    target_base: *mut c_void,
    len: usize,
    protect: u32,
) -> *mut c_void {
    let mut flags = libc::MAP_SHARED;
    if !target_base.is_null() {
        flags |= libc::MAP_FIXED;
    }
    // SAFETY: maps shared section pages into reserved placeholder or fresh VA.
    let p = unsafe {
        libc::mmap(
            target_base,
            len,
            win_protect_to_posix(protect),
            flags,
            fd,
            offset as libc::off_t,
        )
    };
    if p == libc::MAP_FAILED {
        null_mut()
    } else {
        VMAS.lock().unwrap_or_else(|e| e.into_inner()).insert(
            p as usize,
            VmaEntry {
                alloc_base: p as usize,
                len,
                alloc_protect: protect,
                protect,
                state: MEM_COMMIT,
                kind: MEM_MAPPED,
            },
        );
        p
    }
}

/// Replaces an unmapped view with a `PROT_NONE` anonymous reservation when
/// `preserve_placeholder` is true (matches `UnmapViewOfFile2(..., MEM_PRESERVE_PLACEHOLDER)`).
pub fn unmap_memfd_view(base: *mut c_void, len: usize, preserve_placeholder: bool) -> BOOL {
    if base.is_null() || len == 0 {
        return 0;
    }
    if preserve_placeholder {
        // SAFETY: atomically replaces the shared view with a PROT_NONE placeholder.
        let p = unsafe {
            libc::mmap(
                base,
                len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return 0;
        }
    } else {
        unsafe { libc::munmap(base, len) };
    }
    1
}

/// Reads process RSS and host RAM stats from `/proc/self/statm` & `/proc/meminfo`.
pub fn process_memory_bytes() -> (u64, u64, u64) {
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
    let rss = std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map(|p| p * page)
        .unwrap_or(0);
    let (mut total, mut avail) = (16u64 << 30, 8u64 << 30);
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                    total = kb * 1024;
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:")
                && let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok())
            {
                avail = kb * 1024;
            }
        }
    }
    (rss, total, avail)
}

// ---------------------------------------------------------------------------
// 2. Native Linux `futex` primitives & Kernel Object Handle Table
// ---------------------------------------------------------------------------

const FUTEX_WAIT_PRIVATE: i32 = 128;
const FUTEX_WAKE_PRIVATE: i32 = 129;

#[inline]
fn futex_wait(word: &AtomicU32, expected: u32, timeout_ms: Option<u32>) -> i64 {
    let ts = timeout_ms.map(|ms| libc::timespec {
        tv_sec: (ms / 1000) as libc::time_t,
        tv_nsec: ((ms % 1000) as libc::c_long) * 1_000_000,
    });
    let ts_ptr = ts
        .as_ref()
        .map_or(null(), |t| std::ptr::from_ref(t));
    // SAFETY: direct Linux `FUTEX_WAIT_PRIVATE` syscall on aligned `AtomicU32`.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            FUTEX_WAIT_PRIVATE,
            expected,
            ts_ptr,
            null::<u32>(),
            0u32,
        )
    }
}

#[inline]
fn futex_wake(word: &AtomicU32, count: i32) {
    // SAFETY: direct Linux `FUTEX_WAKE_PRIVATE` syscall.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            FUTEX_WAKE_PRIVATE,
            count,
            null::<libc::timespec>(),
            null::<u32>(),
            0u32,
        );
    }
}

pub struct EventObj {
    manual_reset: bool,
    state: AtomicU32, // 0 = unsignaled, 1 = signaled
}

impl EventObj {
    pub fn new(manual_reset: bool, initial: bool) -> Self {
        Self {
            manual_reset,
            state: AtomicU32::new(u32::from(initial)),
        }
    }
    pub fn set(&self) {
        self.state.store(1, Ordering::Release);
        futex_wake(&self.state, if self.manual_reset { i32::MAX } else { 1 });
    }
    pub fn reset(&self) {
        self.state.store(0, Ordering::Release);
    }
    pub fn wait(&self, timeout_ms: u32) -> u32 {
        let start = Instant::now();
        loop {
            if self.manual_reset {
                if self.state.load(Ordering::Acquire) != 0 {
                    return WAIT_OBJECT_0;
                }
            } else if self
                .state
                .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return WAIT_OBJECT_0;
            }
            if timeout_ms == 0 {
                return WAIT_TIMEOUT;
            }
            let rem = if timeout_ms == INFINITE {
                None
            } else {
                let elapsed = start.elapsed().as_millis() as u32;
                if elapsed >= timeout_ms {
                    return WAIT_TIMEOUT;
                }
                Some(timeout_ms - elapsed)
            };
            let _ = futex_wait(&self.state, 0, rem);
        }
    }
}

pub struct SemaphoreObj {
    count: AtomicI32,
    max: i32,
    futex: AtomicU32,
}

impl SemaphoreObj {
    pub fn new(initial: i32, max: i32) -> Self {
        Self {
            count: AtomicI32::new(initial),
            max: max.max(1),
            futex: AtomicU32::new(0),
        }
    }
    pub fn release(&self, add: i32) -> Option<i32> {
        let mut cur = self.count.load(Ordering::Acquire);
        loop {
            if add <= 0 || cur + add > self.max {
                return None;
            }
            match self
                .count
                .compare_exchange(cur, cur + add, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(prev) => {
                    self.futex.fetch_add(1, Ordering::Release);
                    futex_wake(&self.futex, add);
                    return Some(prev);
                }
                Err(v) => cur = v,
            }
        }
    }
    pub fn wait(&self, timeout_ms: u32) -> u32 {
        let start = Instant::now();
        loop {
            let seq = self.futex.load(Ordering::Acquire);
            let cur = self.count.load(Ordering::Acquire);
            if cur > 0 {
                if self
                    .count
                    .compare_exchange(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return WAIT_OBJECT_0;
                }
                continue;
            }
            if timeout_ms == 0 {
                return WAIT_TIMEOUT;
            }
            let rem = if timeout_ms == INFINITE {
                None
            } else {
                let elapsed = start.elapsed().as_millis() as u32;
                if elapsed >= timeout_ms {
                    return WAIT_TIMEOUT;
                }
                Some(timeout_ms - elapsed)
            };
            let _ = futex_wait(&self.futex, seq, rem);
        }
    }
}

pub struct ThreadObj {
    pub tid: AtomicU32,
    pub exit_code: AtomicU32,
    pub done: EventObj,
    pub resume: EventObj,
    pub suspend_count: AtomicU32,
}

pub struct FileObj {
    pub file: File,
    pub path: PathBuf,
}

pub struct FindObj {
    pub entries: Vec<(String, std::fs::Metadata)>,
    pub index: usize,
}

pub struct MutexObj {
    owner: AtomicU32,
    depth: AtomicU32,
    futex: AtomicU32,
}

impl MutexObj {
    pub fn new(initial_owner: bool) -> Self {
        let tid = if initial_owner { GetCurrentThreadId() } else { 0 };
        Self {
            owner: AtomicU32::new(tid),
            depth: AtomicU32::new(u32::from(initial_owner)),
            futex: AtomicU32::new(0),
        }
    }
    pub fn release(&self) -> bool {
        let me = GetCurrentThreadId();
        if self.owner.load(Ordering::Acquire) != me {
            return false;
        }
        let d = self.depth.load(Ordering::Relaxed);
        if d > 1 {
            self.depth.store(d - 1, Ordering::Relaxed);
            return true;
        }
        self.depth.store(0, Ordering::Relaxed);
        self.owner.store(0, Ordering::Release);
        self.futex.fetch_add(1, Ordering::Release);
        futex_wake(&self.futex, 1);
        true
    }
    pub fn wait(&self, timeout_ms: u32) -> u32 {
        let me = GetCurrentThreadId();
        let start = Instant::now();
        loop {
            let cur = self.owner.load(Ordering::Acquire);
            if cur == me {
                self.depth.fetch_add(1, Ordering::Relaxed);
                return WAIT_OBJECT_0;
            }
            let seq = self.futex.load(Ordering::Acquire);
            if cur == 0
                && self
                    .owner
                    .compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                self.depth.store(1, Ordering::Relaxed);
                return WAIT_OBJECT_0;
            }
            if timeout_ms == 0 {
                return WAIT_TIMEOUT;
            }
            let rem = if timeout_ms == INFINITE {
                None
            } else {
                let elapsed = start.elapsed().as_millis() as u32;
                if elapsed >= timeout_ms {
                    return WAIT_TIMEOUT;
                }
                Some(timeout_ms - elapsed)
            };
            let _ = futex_wait(&self.futex, seq, rem);
        }
    }
}

pub enum HandleKind {
    Event(Arc<EventObj>),
    Semaphore(Arc<SemaphoreObj>),
    Mutex(Arc<MutexObj>),
    Thread(Arc<ThreadObj>),
    File(Arc<Mutex<FileObj>>),
    Find(Arc<Mutex<FindObj>>),
    Section(Arc<OwnedFd>),
}

static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x1000);
static HANDLES: LazyLock<Mutex<HashMap<usize, HandleKind>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn insert_handle(kind: HandleKind) -> HANDLE {
    let id = NEXT_HANDLE.fetch_add(4, Ordering::Relaxed);
    HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, kind);
    id as HANDLE
}

pub fn get_handle(h: HANDLE) -> Option<HandleKind> {
    let map = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(h as usize)).map(|k| match k {
        HandleKind::Event(e) => HandleKind::Event(e.clone()),
        HandleKind::Semaphore(s) => HandleKind::Semaphore(s.clone()),
        HandleKind::Mutex(m) => HandleKind::Mutex(m.clone()),
        HandleKind::Thread(t) => HandleKind::Thread(t.clone()),
        HandleKind::File(f) => HandleKind::File(f.clone()),
        HandleKind::Find(f) => HandleKind::Find(f.clone()),
        HandleKind::Section(s) => HandleKind::Section(s.clone()),
    })
}

pub fn close_handle(h: HANDLE) -> BOOL {
    if h.is_null() || h == INVALID_HANDLE_VALUE {
        return 0;
    }
    let removed = HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(h as usize));
    i32::from(removed.is_some())
}

// Hashed futex table for `WaitOnAddress` / `WakeByAddressSingle` / `WakeByAddressAll`.
const WOA_BUCKETS: usize = 256;
static WOA_FUTEX: [AtomicU32; WOA_BUCKETS] = [const { AtomicU32::new(0) }; WOA_BUCKETS];

#[inline]
fn woa_bucket(addr: usize) -> &'static AtomicU32 {
    &WOA_FUTEX[(addr.wrapping_mul(0x9E37_79B9) >> 24) & (WOA_BUCKETS - 1)]
}

pub extern "win64" fn WaitOnAddress(
    address: *const c_void,
    compare: *const c_void,
    size: usize,
    timeout_ms: u32,
) -> BOOL {
    if address.is_null() || compare.is_null() || !matches!(size, 1 | 2 | 4 | 8) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let bucket = woa_bucket(address as usize);
    let start = Instant::now();
    loop {
        let seq = bucket.load(Ordering::Acquire);
        let equal = unsafe {
            match size {
                1 => (address as *const u8).read_volatile() == (compare as *const u8).read_unaligned(),
                2 => (address as *const u16).read_volatile() == (compare as *const u16).read_unaligned(),
                4 => (address as *const u32).read_volatile() == (compare as *const u32).read_unaligned(),
                8 => (address as *const u64).read_volatile() == (compare as *const u64).read_unaligned(),
                _ => false,
            }
        };
        if !equal {
            return 1;
        }
        if timeout_ms == 0 {
            set_last_error(ERROR_TIMEOUT);
            return 0;
        }
        let rem = if timeout_ms == INFINITE {
            None
        } else {
            let elapsed = start.elapsed().as_millis() as u32;
            if elapsed >= timeout_ms {
                set_last_error(ERROR_TIMEOUT);
                return 0;
            }
            Some(timeout_ms - elapsed)
        };
        let _ = futex_wait(bucket, seq, rem);
    }
}

pub extern "win64" fn WakeByAddressSingle(address: *const c_void) {
    let b = woa_bucket(address as usize);
    b.fetch_add(1, Ordering::Release);
    futex_wake(b, 1);
}

pub extern "win64" fn WakeByAddressAll(address: *const c_void) {
    let b = woa_bucket(address as usize);
    b.fetch_add(1, Ordering::Release);
    futex_wake(b, i32::MAX);
}

// CRITICAL_SECTION (40 bytes on Win64) backed by a side-table recursive futex lock.
struct CsState {
    owner: AtomicU32,
    depth: AtomicU32,
    lock: Mutex<()>,
    cv: Condvar,
}

static CS_TABLE: LazyLock<Mutex<HashMap<usize, Arc<CsState>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn cs_for(ptr: *mut c_void) -> Arc<CsState> {
    let mut t = CS_TABLE.lock().unwrap_or_else(|e| e.into_inner());
    t.entry(ptr as usize)
        .or_insert_with(|| {
            Arc::new(CsState {
                owner: AtomicU32::new(0),
                depth: AtomicU32::new(0),
                lock: Mutex::new(()),
                cv: Condvar::new(),
            })
        })
        .clone()
}

pub extern "win64" fn InitializeCriticalSection(cs: *mut c_void) {
    let _ = cs_for(cs);
}
pub extern "win64" fn InitializeCriticalSectionEx(cs: *mut c_void, _spin: u32, _flags: u32) -> BOOL {
    let _ = cs_for(cs);
    1
}
pub extern "win64" fn InitializeCriticalSectionAndSpinCount(cs: *mut c_void, _spin: u32) -> BOOL {
    let _ = cs_for(cs);
    1
}
pub extern "win64" fn DeleteCriticalSection(cs: *mut c_void) {
    CS_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(cs as usize));
}
pub extern "win64" fn EnterCriticalSection(cs: *mut c_void) {
    let me = GetCurrentThreadId();
    let st = cs_for(cs);
    if st.owner.load(Ordering::Relaxed) == me {
        st.depth.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let mut g = st.lock.lock().unwrap_or_else(|e| e.into_inner());
    while st.owner.load(Ordering::Acquire) != 0 {
        g = st.cv.wait(g).unwrap_or_else(|e| e.into_inner());
    }
    st.owner.store(me, Ordering::Release);
    st.depth.store(1, Ordering::Relaxed);
}
pub extern "win64" fn TryEnterCriticalSection(cs: *mut c_void) -> BOOL {
    let me = GetCurrentThreadId();
    let st = cs_for(cs);
    if st.owner.load(Ordering::Relaxed) == me {
        st.depth.fetch_add(1, Ordering::Relaxed);
        return 1;
    }
    let _g = st.lock.lock().unwrap_or_else(|e| e.into_inner());
    if st.owner.load(Ordering::Acquire) == 0 {
        st.owner.store(me, Ordering::Release);
        st.depth.store(1, Ordering::Relaxed);
        1
    } else {
        0
    }
}
pub extern "win64" fn LeaveCriticalSection(cs: *mut c_void) {
    let st = cs_for(cs);
    let _g = st.lock.lock().unwrap_or_else(|e| e.into_inner());
    let d = st.depth.load(Ordering::Relaxed);
    if d > 1 {
        st.depth.store(d - 1, Ordering::Relaxed);
    } else {
        st.depth.store(0, Ordering::Relaxed);
        st.owner.store(0, Ordering::Release);
        st.cv.notify_one();
    }
}

// SRWLOCK (8 bytes, zero-initialized = unlocked): futex RW lock state.
// State word: 0 = unlocked, >0 = shared reader count, u32::MAX = exclusive writer.
fn srw_word(srw: *mut c_void) -> &'static AtomicU32 {
    // SAFETY: Win64 SRWLOCK is an 8-byte aligned pointer-sized slot.
    unsafe { &*(srw as *const AtomicU32) }
}
pub extern "win64" fn InitializeSRWLock(srw: *mut c_void) {
    if !srw.is_null() {
        srw_word(srw).store(0, Ordering::Release);
    }
}
pub extern "win64" fn AcquireSRWLockExclusive(srw: *mut c_void) {
    let w = srw_word(srw);
    loop {
        match w.compare_exchange(0, u32::MAX, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(cur) => {
                let _ = futex_wait(w, cur, None);
            }
        }
    }
}
pub extern "win64" fn TryAcquireSRWLockExclusive(srw: *mut c_void) -> u8 {
    u8::from(
        srw_word(srw)
            .compare_exchange(0, u32::MAX, Ordering::AcqRel, Ordering::Acquire)
            .is_ok(),
    )
}
pub extern "win64" fn ReleaseSRWLockExclusive(srw: *mut c_void) {
    let w = srw_word(srw);
    w.store(0, Ordering::Release);
    futex_wake(w, i32::MAX);
}
pub extern "win64" fn AcquireSRWLockShared(srw: *mut c_void) {
    let w = srw_word(srw);
    loop {
        let cur = w.load(Ordering::Acquire);
        if cur == u32::MAX {
            let _ = futex_wait(w, cur, None);
            continue;
        }
        if w.compare_exchange(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return;
        }
    }
}
pub extern "win64" fn TryAcquireSRWLockShared(srw: *mut c_void) -> u8 {
    let w = srw_word(srw);
    loop {
        let cur = w.load(Ordering::Acquire);
        if cur == u32::MAX {
            return 0;
        }
        if w.compare_exchange(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return 1;
        }
    }
}
pub extern "win64" fn ReleaseSRWLockShared(srw: *mut c_void) {
    let w = srw_word(srw);
    if w.fetch_sub(1, Ordering::AcqRel) == 1 {
        futex_wake(w, 1);
    }
}

// CONDITION_VARIABLE (8 bytes, zero-initialized): futex generation counter.
fn cv_word(cv: *mut c_void) -> &'static AtomicU32 {
    unsafe { &*(cv as *const AtomicU32) }
}
pub extern "win64" fn InitializeConditionVariable(cv: *mut c_void) {
    if !cv.is_null() {
        cv_word(cv).store(0, Ordering::Release);
    }
}
pub extern "win64" fn WakeConditionVariable(cv: *mut c_void) {
    if !cv.is_null() {
        let w = cv_word(cv);
        w.fetch_add(1, Ordering::Release);
        futex_wake(w, 1);
    }
}
pub extern "win64" fn WakeAllConditionVariable(cv: *mut c_void) {
    if !cv.is_null() {
        let w = cv_word(cv);
        w.fetch_add(1, Ordering::Release);
        futex_wake(w, i32::MAX);
    }
}
pub extern "win64" fn SleepConditionVariableCS(cv: *mut c_void, cs: *mut c_void, ms: u32) -> BOOL {
    let w = cv_word(cv);
    let seq = w.load(Ordering::Acquire);
    LeaveCriticalSection(cs);
    let rc = futex_wait(w, seq, (ms != INFINITE).then_some(ms));
    EnterCriticalSection(cs);
    if rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ETIMEDOUT) {
        set_last_error(ERROR_TIMEOUT);
        0
    } else {
        1
    }
}
pub extern "win64" fn SleepConditionVariableSRW(
    cv: *mut c_void,
    srw: *mut c_void,
    ms: u32,
    flags: u32,
) -> BOOL {
    let shared = (flags & 1) != 0;
    let w = cv_word(cv);
    let seq = w.load(Ordering::Acquire);
    if shared {
        ReleaseSRWLockShared(srw);
    } else {
        ReleaseSRWLockExclusive(srw);
    }
    let rc = futex_wait(w, seq, (ms != INFINITE).then_some(ms));
    if shared {
        AcquireSRWLockShared(srw);
    } else {
        AcquireSRWLockExclusive(srw);
    }
    if rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ETIMEDOUT) {
        set_last_error(ERROR_TIMEOUT);
        0
    } else {
        1
    }
}

// Kernel Event / Semaphore / Wait APIs.
pub extern "win64" fn CreateEventW(
    _sa: *const c_void,
    manual_reset: BOOL,
    initial: BOOL,
    _name: *const u16,
) -> HANDLE {
    insert_handle(HandleKind::Event(Arc::new(EventObj::new(
        manual_reset != 0,
        initial != 0,
    ))))
}
pub extern "win64" fn CreateEventA(
    sa: *const c_void,
    manual_reset: BOOL,
    initial: BOOL,
    _name: *const c_char,
) -> HANDLE {
    CreateEventW(sa, manual_reset, initial, null())
}
pub extern "win64" fn CreateEventExW(
    sa: *const c_void,
    name: *const u16,
    flags: u32,
    _access: u32,
) -> HANDLE {
    CreateEventW(sa, i32::from(flags & 1 != 0), i32::from(flags & 2 != 0), name)
}
pub extern "win64" fn SetEvent(h: HANDLE) -> BOOL {
    match get_handle(h) {
        Some(HandleKind::Event(e)) => {
            e.set();
            1
        }
        _ => 0,
    }
}
pub extern "win64" fn ResetEvent(h: HANDLE) -> BOOL {
    match get_handle(h) {
        Some(HandleKind::Event(e)) => {
            e.reset();
            1
        }
        _ => 0,
    }
}
pub extern "win64" fn CreateSemaphoreW(
    _sa: *const c_void,
    initial: i32,
    max: i32,
    _name: *const u16,
) -> HANDLE {
    insert_handle(HandleKind::Semaphore(Arc::new(SemaphoreObj::new(initial, max))))
}
pub extern "win64" fn CreateSemaphoreExW(
    sa: *const c_void,
    initial: i32,
    max: i32,
    name: *const u16,
    _flags: u32,
    _access: u32,
) -> HANDLE {
    CreateSemaphoreW(sa, initial, max, name)
}
pub extern "win64" fn ReleaseSemaphore(h: HANDLE, count: i32, prev: *mut i32) -> BOOL {
    match get_handle(h) {
        Some(HandleKind::Semaphore(s)) => match s.release(count) {
            Some(old) => {
                if !prev.is_null() {
                    unsafe { prev.write(old) };
                }
                1
            }
            None => 0,
        },
        _ => 0,
    }
}
pub extern "win64" fn WaitForSingleObject(h: HANDLE, timeout_ms: u32) -> u32 {
    match get_handle(h) {
        Some(HandleKind::Event(e)) => e.wait(timeout_ms),
        Some(HandleKind::Semaphore(s)) => s.wait(timeout_ms),
        Some(HandleKind::Mutex(m)) => m.wait(timeout_ms),
        Some(HandleKind::Thread(t)) => t.done.wait(timeout_ms),
        other => {
            static LOGGED: AtomicU32 = AtomicU32::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    handle = format_args!("{:#x}", h as usize),
                    known = other.is_some(),
                    timeout_ms,
                    "WaitForSingleObject on non-waitable/unknown handle"
                );
            }
            WAIT_FAILED
        }
    }
}
pub extern "win64" fn WaitForSingleObjectEx(h: HANDLE, timeout_ms: u32, _alertable: BOOL) -> u32 {
    WaitForSingleObject(h, timeout_ms)
}
pub extern "win64" fn WaitForMultipleObjects(
    count: u32,
    handles: *const HANDLE,
    wait_all: BOOL,
    timeout_ms: u32,
) -> u32 {
    if count == 0 || handles.is_null() {
        return WAIT_FAILED;
    }
    let slice = unsafe { std::slice::from_raw_parts(handles, count as usize) };
    if wait_all != 0 {
        for &h in slice {
            let r = WaitForSingleObject(h, timeout_ms);
            if r != WAIT_OBJECT_0 {
                return r;
            }
        }
        return WAIT_OBJECT_0;
    }
    let start = Instant::now();
    let mut logged_stall = false;
    loop {
        for (i, &h) in slice.iter().enumerate() {
            if WaitForSingleObject(h, 0) == WAIT_OBJECT_0 {
                return WAIT_OBJECT_0 + i as u32;
            }
        }
        if !logged_stall && start.elapsed().as_millis() >= 1500 {
            logged_stall = true;
            let desc: Vec<String> = slice
                .iter()
                .map(|&h| match get_handle(h) {
                    Some(HandleKind::Event(e)) => format!(
                        "{:#x}:Event(man={},st={})",
                        h as usize,
                        e.manual_reset,
                        e.state.load(Ordering::Relaxed)
                    ),
                    Some(HandleKind::Semaphore(s)) => {
                        format!("{:#x}:Sem(cnt={})", h as usize, s.count.load(Ordering::Relaxed))
                    }
                    Some(HandleKind::Mutex(m)) => format!(
                        "{:#x}:Mutex(owner={})",
                        h as usize,
                        m.owner.load(Ordering::Relaxed)
                    ),
                    Some(HandleKind::Thread(t)) => format!(
                        "{:#x}:Thread(tid={},done={})",
                        h as usize,
                        t.tid.load(Ordering::Relaxed),
                        t.done.state.load(Ordering::Relaxed)
                    ),
                    Some(_) => format!("{:#x}:Other", h as usize),
                    None => format!("{:#x}:UNKNOWN", h as usize),
                })
                .collect();
            tracing::warn!(
                tid = GetCurrentThreadId(),
                count,
                timeout_ms,
                handles = ?desc,
                "WaitForMultipleObjects stalled > 1.5s"
            );
        }
        if timeout_ms == 0 || (timeout_ms != INFINITE && start.elapsed().as_millis() as u32 >= timeout_ms)
        {
            return WAIT_TIMEOUT;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
}
pub extern "win64" fn WaitForMultipleObjectsEx(
    count: u32,
    handles: *const HANDLE,
    wait_all: BOOL,
    timeout_ms: u32,
    _alertable: BOOL,
) -> u32 {
    WaitForMultipleObjects(count, handles, wait_all, timeout_ms)
}
pub extern "win64" fn CloseHandle(h: HANDLE) -> BOOL {
    close_handle(h)
}
pub extern "win64" fn DuplicateHandle(
    _src_proc: HANDLE,
    src: HANDLE,
    _dst_proc: HANDLE,
    dst: *mut HANDLE,
    _access: u32,
    _inherit: BOOL,
    _opts: u32,
) -> BOOL {
    if dst.is_null() {
        return 0;
    }
    if let Some(kind) = get_handle(src) {
        unsafe { dst.write(insert_handle(kind)) };
        1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// 3. Threads, TLS/FLS, Time, Memory & System Info (`extern "win64"`)
// ---------------------------------------------------------------------------

pub extern "win64" fn GetCurrentThreadId() -> u32 {
    // SAFETY: Linux gettid syscall.
    unsafe { libc::syscall(libc::SYS_gettid) as u32 }
}
pub extern "win64" fn GetCurrentProcessId() -> u32 {
    unsafe { libc::getpid() as u32 }
}
pub extern "win64" fn GetCurrentProcess() -> HANDLE {
    (-1isize) as HANDLE
}
pub extern "win64" fn GetCurrentThread() -> HANDLE {
    (-2isize) as HANDLE
}
pub extern "win64" fn GetLastError() -> u32 {
    get_last_error()
}
pub extern "win64" fn SetLastError(code: u32) {
    set_last_error(code);
}
pub extern "win64" fn Sleep(ms: u32) {
    if ms == 0 {
        std::thread::yield_now();
    } else {
        std::thread::sleep(Duration::from_millis(u64::from(ms)));
    }
}
pub extern "win64" fn SleepEx(ms: u32, _alertable: BOOL) -> u32 {
    Sleep(ms);
    0
}
pub extern "win64" fn SwitchToThread() -> BOOL {
    std::thread::yield_now();
    1
}

pub extern "win64" fn CreateThread(
    _sa: *const c_void,
    stack_size: usize,
    start_addr: usize,
    param: usize,
    flags: u32,
    tid_out: *mut u32,
) -> HANDLE {
    const CREATE_SUSPENDED: u32 = 0x4;
    let suspended = (flags & CREATE_SUSPENDED) != 0;
    let obj = Arc::new(ThreadObj {
        tid: AtomicU32::new(0),
        exit_code: AtomicU32::new(0),
        done: EventObj::new(true, false),
        resume: EventObj::new(true, !suspended),
        suspend_count: AtomicU32::new(u32::from(suspended)),
    });
    let (tx, rx) = std::sync::mpsc::sync_channel::<u32>(1);
    let obj_bg = obj.clone();
    let stack = stack_size.max(4 << 20);
    let spawned = std::thread::Builder::new()
        .name("guest-worker".into())
        .stack_size(stack)
        .spawn(move || {
            init_guest_thread();
            let tid = GetCurrentThreadId();
            obj_bg.tid.store(tid, Ordering::Release);
            let _ = tx.send(tid);
            if suspended {
                obj_bg.resume.wait(INFINITE);
            }
            victory_loader::linux::notify_thread_attach();
            type ThreadEntry = unsafe extern "win64" fn(usize) -> u32;
            // SAFETY: guest start routine using Microsoft x64 ABI.
            let entry: ThreadEntry = unsafe { std::mem::transmute(start_addr) };
            let code = unsafe { entry(param) };
            victory_loader::linux::notify_thread_detach();
            obj_bg.exit_code.store(code, Ordering::Release);
            obj_bg.done.set();
        });
    if spawned.is_err() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return null_mut();
    }
    let tid = rx.recv().unwrap_or(0);
    if !tid_out.is_null() {
        unsafe { tid_out.write(tid) };
    }
    insert_handle(HandleKind::Thread(obj))
}

pub extern "win64" fn SetThreadAffinityMask(_thread: HANDLE, mask: usize) -> usize {
    if mask != 0 {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            for cpu in 0..usize::BITS.min(64) as usize {
                if (mask >> cpu) & 1 != 0 {
                    libc::CPU_SET(cpu, &mut set);
                }
            }
            libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
        }
    }
    mask.max(1)
}
pub extern "win64" fn SetThreadPriority(_thread: HANDLE, _prio: i32) -> BOOL {
    1
}
static THREAD_NAMES: LazyLock<Mutex<HashMap<u32, String>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn decode_utf16_str(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    while len < 512 {
        // SAFETY: guest passed NUL-terminated UTF-16 string.
        let ch = unsafe { ptr.add(len).read_unaligned() };
        if ch == 0 {
            break;
        }
        len += 1;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    Some(String::from_utf16_lossy(slice))
}

fn set_linux_thread_comm(target_tid: Option<u32>, name: &str) {
    let mut buf = [0u8; 16];
    let bytes = name.as_bytes();
    let n = bytes.len().min(15);
    buf[..n].copy_from_slice(&bytes[..n]);
    buf[n] = 0;
    let cur = GetCurrentThreadId();
    if target_tid.is_none_or(|t| t == cur) {
        // SAFETY: NUL-terminated <= 16 byte buffer for PR_SET_NAME.
        unsafe { libc::prctl(libc::PR_SET_NAME, buf.as_ptr(), 0, 0, 0) };
    } else if let Some(tid) = target_tid {
        let _ = std::fs::write(format!("/proc/self/task/{tid}/comm"), &bytes[..n]);
    }
}

pub extern "win64" fn SetThreadDescription(thread: HANDLE, desc: *const u16) -> i32 {
    let Some(name) = decode_utf16_str(desc) else {
        return 0;
    };
    let target_tid = if (thread as isize) == -2 {
        Some(GetCurrentThreadId())
    } else if let Some(HandleKind::Thread(t)) = get_handle(thread) {
        let tid = t.tid.load(Ordering::Acquire);
        (tid != 0).then_some(tid)
    } else {
        None
    };
    if let Some(tid) = target_tid {
        THREAD_NAMES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(tid, name.clone());
        set_linux_thread_comm(Some(tid), &name);
    } else if (thread as isize) == -2 {
        set_linux_thread_comm(None, &name);
    }
    tracing::debug!(tid = target_tid.unwrap_or(0), name = %name, "SetThreadDescription");
    0
}
pub extern "win64" fn ResumeThread(thread: HANDLE) -> u32 {
    if let Some(HandleKind::Thread(t)) = get_handle(thread) {
        let prev = t.suspend_count.load(Ordering::Acquire);
        if prev > 0 {
            let next = prev - 1;
            t.suspend_count.store(next, Ordering::Release);
            if next == 0 {
                t.resume.set();
            }
        }
        prev
    } else {
        0
    }
}
pub extern "win64" fn GetExitCodeThread(h: HANDLE, out: *mut u32) -> BOOL {
    if out.is_null() {
        return 0;
    }
    match get_handle(h) {
        Some(HandleKind::Thread(t)) => {
            let code = if t.done.state.load(Ordering::Acquire) != 0 {
                t.exit_code.load(Ordering::Acquire)
            } else {
                259 // STILL_ACTIVE
            };
            unsafe { out.write(code) };
            1
        }
        _ => 0,
    }
}

// Dynamic TLS & FLS backed directly by `GuestTeb.tls_slots[64]`.
static NEXT_TLS: AtomicU32 = AtomicU32::new(0);
pub extern "win64" fn TlsAlloc() -> u32 {
    let idx = NEXT_TLS.fetch_add(1, Ordering::Relaxed);
    if idx < 64 { idx } else { u32::MAX }
}
pub extern "win64" fn TlsFree(_idx: u32) -> BOOL {
    1
}
pub extern "win64" fn TlsGetValue(idx: u32) -> *mut c_void {
    set_last_error(ERROR_SUCCESS);
    if idx < 64 {
        let teb = current_teb();
        // SAFETY: current thread's GuestTeb.
        unsafe { (*teb).tls_slots[idx as usize] as *mut c_void }
    } else {
        null_mut()
    }
}
pub extern "win64" fn TlsSetValue(idx: u32, val: *mut c_void) -> BOOL {
    if idx < 64 {
        let teb = current_teb();
        // SAFETY: current thread's GuestTeb.
        unsafe { (*teb).tls_slots[idx as usize] = val as usize };
        1
    } else {
        0
    }
}
pub extern "win64" fn FlsAlloc(_cb: usize) -> u32 {
    TlsAlloc()
}
pub extern "win64" fn FlsFree(idx: u32) -> BOOL {
    TlsFree(idx)
}
pub extern "win64" fn FlsGetValue(idx: u32) -> *mut c_void {
    TlsGetValue(idx)
}
pub extern "win64" fn FlsSetValue(idx: u32, val: *mut c_void) -> BOOL {
    TlsSetValue(idx, val)
}

// High-precision monotonic & wall-clock time.
pub extern "win64" fn QueryPerformanceFrequency(out: *mut i64) -> BOOL {
    if !out.is_null() {
        unsafe { out.write(10_000_000) }; // 10 MHz Windows standard QPC frequency
    }
    1
}
pub extern "win64" fn QueryPerformanceCounter(out: *mut i64) -> BOOL {
    if !out.is_null() {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        let ticks = (ts.tv_sec as i64)
            .saturating_mul(10_000_000)
            .saturating_add((ts.tv_nsec as i64) / 100);
        unsafe { out.write(ticks) };
    }
    1
}
pub extern "win64" fn GetTickCount64() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    (ts.tv_sec as u64) * 1000 + (ts.tv_nsec as u64) / 1_000_000
}
pub extern "win64" fn GetTickCount() -> u32 {
    GetTickCount64() as u32
}
pub extern "win64" fn GetSystemTimeAsFileTime(out: *mut u64) {
    if !out.is_null() {
        // Windows FILETIME epoch = 1601-01-01 (11644473600 s before Unix epoch), 100 ns units.
        const EPOCH_DIFF_100NS: u64 = 116_444_736_000_000_000;
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        unsafe { out.write(EPOCH_DIFF_100NS + ns / 100) };
    }
}

// Virtual memory Win32 exports.
pub extern "win64" fn VirtualAlloc(base: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void {
    virtual_alloc_range(base, size, kind, protect, 0, 0, 0x1_0000)
}
pub extern "win64" fn VirtualFree(base: *mut c_void, size: usize, free_type: u32) -> BOOL {
    virtual_free(base, size, free_type)
}
pub extern "win64" fn VirtualProtect(
    base: *mut c_void,
    size: usize,
    new_protect: u32,
    old_protect: *mut u32,
) -> BOOL {
    virtual_protect(base, size, new_protect, old_protect)
}
pub extern "win64" fn VirtualQuery(
    addr: *const c_void,
    out: *mut MEMORY_BASIC_INFORMATION,
    _len: usize,
) -> usize {
    virtual_query(addr, out)
}

// Heap APIs backed by libc malloc/calloc/realloc/free.
pub extern "win64" fn GetProcessHeap() -> HANDLE {
    0x0001_0000 as HANDLE
}
pub extern "win64" fn HeapCreate(_opts: u32, _init: usize, _max: usize) -> HANDLE {
    0x0001_0000 as HANDLE
}
pub extern "win64" fn HeapDestroy(_h: HANDLE) -> BOOL {
    1
}
pub extern "win64" fn HeapAlloc(_heap: HANDLE, flags: u32, bytes: usize) -> *mut c_void {
    let n = bytes.max(1);
    if flags & 0x08 != 0 {
        unsafe { libc::calloc(1, n) }
    } else {
        unsafe { libc::malloc(n) }
    }
}
pub extern "win64" fn HeapReAlloc(_heap: HANDLE, _flags: u32, ptr: *mut c_void, bytes: usize) -> *mut c_void {
    unsafe { libc::realloc(ptr, bytes.max(1)) }
}
pub extern "win64" fn HeapFree(_heap: HANDLE, _flags: u32, ptr: *mut c_void) -> BOOL {
    if !ptr.is_null() {
        unsafe { libc::free(ptr) };
    }
    1
}
pub extern "win64" fn HeapSize(_heap: HANDLE, _flags: u32, ptr: *const c_void) -> usize {
    if ptr.is_null() {
        0
    } else {
        unsafe { libc::malloc_usable_size(ptr.cast_mut()) }
    }
}

// UTF-8 / UTF-16 conversion, crypto random, and system queries.
pub extern "win64" fn MultiByteToWideChar(
    _cp: u32,
    _flags: u32,
    src: *const c_char,
    src_len: i32,
    dst: *mut u16,
    dst_len: i32,
) -> i32 {
    if src.is_null() {
        return 0;
    }
    let bytes = unsafe {
        if src_len < 0 {
            CStr::from_ptr(src).to_bytes_with_nul()
        } else {
            std::slice::from_raw_parts(src.cast::<u8>(), src_len as usize)
        }
    };
    let text = String::from_utf8_lossy(bytes);
    let wide: Vec<u16> = text.encode_utf16().collect();
    if dst.is_null() || dst_len == 0 {
        return wide.len() as i32;
    }
    if wide.len() > dst_len as usize {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len()) };
    wide.len() as i32
}

pub extern "win64" fn WideCharToMultiByte(
    _cp: u32,
    _flags: u32,
    src: *const u16,
    src_len: i32,
    dst: *mut c_char,
    dst_len: i32,
    _def: *const c_char,
    _used_def: *mut BOOL,
) -> i32 {
    if src.is_null() {
        return 0;
    }
    let units = unsafe {
        let len = if src_len < 0 {
            (0..).take_while(|&i| *src.add(i) != 0).count() + 1
        } else {
            src_len as usize
        };
        std::slice::from_raw_parts(src, len)
    };
    let text = String::from_utf16_lossy(units);
    let bytes = text.as_bytes();
    if dst.is_null() || dst_len == 0 {
        return bytes.len() as i32;
    }
    if bytes.len() > dst_len as usize {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.cast(), bytes.len()) };
    bytes.len() as i32
}

pub extern "win64" fn BCryptGenRandom(_alg: *mut c_void, buf: *mut u8, len: u32, _flags: u32) -> i32 {
    if buf.is_null() {
        return -1;
    }
    let mut off = 0usize;
    let total = len as usize;
    while off < total {
        let n = unsafe { libc::getrandom(buf.add(off).cast(), total - off, 0) };
        if n <= 0 {
            return -1;
        }
        off += n as usize;
    }
    0 // STATUS_SUCCESS
}

pub extern "win64" fn IsDebuggerPresent() -> BOOL {
    0
}
pub extern "win64" fn EncodePointer(p: *mut c_void) -> *mut c_void {
    p
}
pub extern "win64" fn DecodePointer(p: *mut c_void) -> *mut c_void {
    p
}
pub extern "win64" fn RtlLookupFunctionEntry(
    rip: usize,
    image_base_out: *mut usize,
    _history: *mut c_void,
) -> *const victory_loader::linux_signal::RuntimeFunction {
    // Returns null if not found; populates `image_base_out` if found in `.pdata`.
    if let Some((base, _entry)) = victory_loader::linux_signal::lookup_runtime_function(rip) {
        if !image_base_out.is_null() {
            unsafe { image_base_out.write(base) };
        }
    }
    null()
}

pub extern "win64" fn GetSystemInfo(out: *mut u8) {
    if out.is_null() {
        return;
    }
    // SYSTEM_INFO (48 bytes on x64): ProcessorArchitecture=9 (AMD64), PageSize=4096,
    // NumberOfProcessors, AllocationGranularity=65536.
    unsafe {
        std::ptr::write_bytes(out, 0, 48);
        (out as *mut u16).write_unaligned(9); // PROCESSOR_ARCHITECTURE_AMD64
        (out.add(4) as *mut u32).write_unaligned(4096);
        (out.add(8) as *mut usize).write_unaligned(0x1_0000);
        (out.add(16) as *mut usize).write_unaligned(0x0000_7FFF_FFFE_FFFF);
        let cpus = std::thread::available_parallelism().map_or(8, |n| n.get()) as u32;
        (out.add(32) as *mut u32).write_unaligned(cpus);
        (out.add(36) as *mut u32).write_unaligned(8664); // AMD64
        (out.add(40) as *mut u32).write_unaligned(0x1_0000);
    }
}

pub extern "win64" fn GlobalMemoryStatusEx(out: *mut u64) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let (_rss, total, avail) = process_memory_bytes();
    unsafe {
        // MEMORYSTATUSEX (64 bytes): dwLength(4), dwMemoryLoad(4), ullTotalPhys(+8),
        // ullAvailPhys(+16), ullTotalPageFile(+24), ullAvailPageFile(+32),
        // ullTotalVirtual(+40), ullAvailVirtual(+48), ullAvailExtendedVirtual(+56).
        let load = (((total.saturating_sub(avail)) * 100) / total.max(1)).min(100) as u32;
        (out as *mut u32).add(1).write_unaligned(load);
        out.add(1).write_unaligned(total);
        out.add(2).write_unaligned(avail);
        out.add(3).write_unaligned(total);
        out.add(4).write_unaligned(avail);
        out.add(5).write_unaligned(1u64 << 47);
        out.add(6).write_unaligned((1u64 << 47) - (4u64 << 30));
        out.add(7).write_unaligned(0);
    }
    1
}

/// Resolves Windows host API-set imports natively on Linux (`victory-hle/src/host.rs`).
pub fn resolve_host_symbol(dll: &str, symbol: &ImportSymbol) -> Option<usize> {
    // Extended Win32 / Threadpool / User32 / COM / XAudio2 (ordinal #1) / Crypto / Advapi32 / MF
    if let Some(addr) = crate::modules::win32_linux::resolve_win32_symbol(dll, symbol) {
        return Some(addr);
    }
    let ImportSymbol::Name { name, .. } = symbol else {
        return None;
    };
    // Native Linux UCRT (`api-ms-win-crt-*` / `ucrtbase.dll` + fallback vcruntime)
    if let Some(addr) = crate::modules::ucrt_linux::resolve_ucrt_symbol(name) {
        return Some(addr);
    }
    let addr: usize = match name.as_str() {
        // Memory
        "VirtualAlloc" => VirtualAlloc as *const () as usize,
        "VirtualFree" => VirtualFree as *const () as usize,
        "VirtualProtect" => VirtualProtect as *const () as usize,
        "VirtualQuery" => VirtualQuery as *const () as usize,
        "GetProcessHeap" => GetProcessHeap as *const () as usize,
        "HeapCreate" => HeapCreate as *const () as usize,
        "HeapDestroy" => HeapDestroy as *const () as usize,
        "HeapAlloc" => HeapAlloc as *const () as usize,
        "HeapReAlloc" => HeapReAlloc as *const () as usize,
        "HeapFree" => HeapFree as *const () as usize,
        "HeapSize" => HeapSize as *const () as usize,
        // Synchronization (native Linux futex)
        "InitializeCriticalSection" => InitializeCriticalSection as *const () as usize,
        "InitializeCriticalSectionEx" => InitializeCriticalSectionEx as *const () as usize,
        "InitializeCriticalSectionAndSpinCount" => {
            InitializeCriticalSectionAndSpinCount as *const () as usize
        }
        "DeleteCriticalSection" => DeleteCriticalSection as *const () as usize,
        "EnterCriticalSection" => EnterCriticalSection as *const () as usize,
        "TryEnterCriticalSection" => TryEnterCriticalSection as *const () as usize,
        "LeaveCriticalSection" => LeaveCriticalSection as *const () as usize,
        "InitializeSRWLock" => InitializeSRWLock as *const () as usize,
        "AcquireSRWLockExclusive" => AcquireSRWLockExclusive as *const () as usize,
        "TryAcquireSRWLockExclusive" => TryAcquireSRWLockExclusive as *const () as usize,
        "ReleaseSRWLockExclusive" => ReleaseSRWLockExclusive as *const () as usize,
        "AcquireSRWLockShared" => AcquireSRWLockShared as *const () as usize,
        "TryAcquireSRWLockShared" => TryAcquireSRWLockShared as *const () as usize,
        "ReleaseSRWLockShared" => ReleaseSRWLockShared as *const () as usize,
        "InitializeConditionVariable" => InitializeConditionVariable as *const () as usize,
        "WakeConditionVariable" => WakeConditionVariable as *const () as usize,
        "WakeAllConditionVariable" => WakeAllConditionVariable as *const () as usize,
        "SleepConditionVariableCS" => SleepConditionVariableCS as *const () as usize,
        "SleepConditionVariableSRW" => SleepConditionVariableSRW as *const () as usize,
        "WaitOnAddress" => WaitOnAddress as *const () as usize,
        "WakeByAddressSingle" => WakeByAddressSingle as *const () as usize,
        "WakeByAddressAll" => WakeByAddressAll as *const () as usize,
        "CreateEventW" => CreateEventW as *const () as usize,
        "CreateEventA" => CreateEventA as *const () as usize,
        "CreateEventExW" => CreateEventExW as *const () as usize,
        "SetEvent" => SetEvent as *const () as usize,
        "ResetEvent" => ResetEvent as *const () as usize,
        "CreateSemaphoreW" => CreateSemaphoreW as *const () as usize,
        "CreateSemaphoreExW" => CreateSemaphoreExW as *const () as usize,
        "ReleaseSemaphore" => ReleaseSemaphore as *const () as usize,
        "WaitForSingleObject" => WaitForSingleObject as *const () as usize,
        "WaitForSingleObjectEx" => WaitForSingleObjectEx as *const () as usize,
        "WaitForMultipleObjects" => WaitForMultipleObjects as *const () as usize,
        "WaitForMultipleObjectsEx" => WaitForMultipleObjectsEx as *const () as usize,
        "CloseHandle" => CloseHandle as *const () as usize,
        "DuplicateHandle" => DuplicateHandle as *const () as usize,
        // Threads & TLS/FLS
        "CreateThread" => CreateThread as *const () as usize,
        "GetCurrentThreadId" => GetCurrentThreadId as *const () as usize,
        "GetCurrentProcessId" => GetCurrentProcessId as *const () as usize,
        "GetCurrentProcess" => GetCurrentProcess as *const () as usize,
        "GetCurrentThread" => GetCurrentThread as *const () as usize,
        "SetThreadAffinityMask" => SetThreadAffinityMask as *const () as usize,
        "SetThreadPriority" => SetThreadPriority as *const () as usize,
        "SetThreadDescription" => SetThreadDescription as *const () as usize,
        "ResumeThread" => ResumeThread as *const () as usize,
        "GetExitCodeThread" => GetExitCodeThread as *const () as usize,
        "Sleep" => Sleep as *const () as usize,
        "SleepEx" => SleepEx as *const () as usize,
        "SwitchToThread" => SwitchToThread as *const () as usize,
        "TlsAlloc" => TlsAlloc as *const () as usize,
        "TlsFree" => TlsFree as *const () as usize,
        "TlsGetValue" => TlsGetValue as *const () as usize,
        "TlsSetValue" => TlsSetValue as *const () as usize,
        "FlsAlloc" => FlsAlloc as *const () as usize,
        "FlsFree" => FlsFree as *const () as usize,
        "FlsGetValue" => FlsGetValue as *const () as usize,
        "FlsSetValue" => FlsSetValue as *const () as usize,
        // Time, Errors, System, Strings, Crypto, SEH
        "QueryPerformanceFrequency" => QueryPerformanceFrequency as *const () as usize,
        "QueryPerformanceCounter" => QueryPerformanceCounter as *const () as usize,
        "GetTickCount64" => GetTickCount64 as *const () as usize,
        "GetTickCount" => GetTickCount as *const () as usize,
        "GetSystemTimeAsFileTime" | "GetSystemTimePreciseAsFileTime" => {
            GetSystemTimeAsFileTime as *const () as usize
        }
        "GetLastError" => GetLastError as *const () as usize,
        "SetLastError" => SetLastError as *const () as usize,
        "GetSystemInfo" | "GetNativeSystemInfo" => GetSystemInfo as *const () as usize,
        "GlobalMemoryStatusEx" => GlobalMemoryStatusEx as *const () as usize,
        "MultiByteToWideChar" => MultiByteToWideChar as *const () as usize,
        "WideCharToMultiByte" => WideCharToMultiByte as *const () as usize,
        "BCryptGenRandom" => BCryptGenRandom as *const () as usize,
        "IsDebuggerPresent" => IsDebuggerPresent as *const () as usize,
        "EncodePointer" => EncodePointer as *const () as usize,
        "DecodePointer" => DecodePointer as *const () as usize,
        "RtlLookupFunctionEntry" => RtlLookupFunctionEntry as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_futex_event_and_wait_on_address_work() {
        let ev = CreateEventW(null(), 1, 0, null());
        assert!(!ev.is_null());
        assert_eq!(WaitForSingleObject(ev, 1), WAIT_TIMEOUT);
        assert_eq!(SetEvent(ev), 1);
        assert_eq!(WaitForSingleObject(ev, 100), WAIT_OBJECT_0);
        assert_eq!(CloseHandle(ev), 1);

        let word = Arc::new(AtomicU32::new(7));
        let w2 = word.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            w2.store(99, Ordering::Release);
            WakeByAddressAll(w2.as_ptr().cast());
        });
        let expected = 7u32;
        assert_eq!(
            WaitOnAddress(
                word.as_ptr().cast(),
                (&raw const expected).cast(),
                4,
                2_000
            ),
            1
        );
        assert_eq!(word.load(Ordering::Acquire), 99);
        t.join().unwrap();
    }

    #[test]
    fn memfd_section_aliases_physical_pages_across_two_virtual_views() {
        let sec = create_memfd_section(65536).expect("memfd_create");
        let v1 = map_memfd_view(sec.as_raw_fd(), 0, null_mut(), 65536, PAGE_READWRITE);
        let v2 = map_memfd_view(sec.as_raw_fd(), 0, null_mut(), 65536, PAGE_READWRITE);
        assert!(!v1.is_null() && !v2.is_null() && v1 != v2);
        unsafe {
            (v1 as *mut u64).write_volatile(0xCAFE_BABE_1234_5678);
            assert_eq!((v2 as *const u64).read_volatile(), 0xCAFE_BABE_1234_5678);
        }
        assert_eq!(unmap_memfd_view(v1, 65536, false), 1);
        assert_eq!(unmap_memfd_view(v2, 65536, false), 1);
    }
}
