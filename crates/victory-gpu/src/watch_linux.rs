//! Native Linux GPU write-watch (`mprotect(PROT_READ)` + lock-free async-signal-safe
//! `SIGSEGV` fault handler, with optional `userfaultfd` `UFFDIO_WRITEPROTECT` probing).
//!
//! Tracks guest writes at 64 KiB console page granularity (`PAGE = 64 KiB`).
//! Strictly async-signal-safe inside the `SIGSEGV` handler: zero heap allocations,
//! zero mutexes, purely atomic open-addressed guard table + lock-free dirty ring +
//! `mprotect(PROT_READ | PROT_WRITE)`.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

use victory_loader::linux_signal::{FAULT_PRIO_WATCH, register_fault_handler};

/// The unit tracked and copied: 64 KiB console page.
pub(crate) const PAGE: usize = 64 << 10;

/// Selected Linux write-watch backend (`VICTORY_LINUX_WATCH=auto|uffd|sigsegv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchBackend {
    SigsegvMprotect,
    UserfaultfdWp,
}

static BACKEND: OnceLock<WatchBackend> = OnceLock::new();

/// Probes whether unprivileged `userfaultfd` with write-protect is usable in
/// this kernel (Arch Linux ships `vm.unprivileged_userfaultfd = 0` by default).
fn probe_userfaultfd_wp() -> bool {
    const UFFD_API: u64 = 0xAA;
    const UFFD_FEATURE_PAGEFAULT_FLAG_WP: u64 = 1 << 7;
    const UFFDIO_API: libc::c_ulong = 0xC018_AA3F;

    #[repr(C)]
    struct UffdioApi {
        api: u64,
        features: u64,
        ioctls: u64,
    }

    // SAFETY: probes userfaultfd syscall with non-blocking CLOEXEC flags.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_userfaultfd,
            (libc::O_CLOEXEC | libc::O_NONBLOCK) as libc::c_long,
        )
    };
    if fd < 0 {
        return false;
    }
    let mut api = UffdioApi {
        api: UFFD_API,
        features: UFFD_FEATURE_PAGEFAULT_FLAG_WP,
        ioctls: 0,
    };
    // SAFETY: valid UffdioApi pointer on newly opened userfaultfd fd.
    let ok = unsafe { libc::ioctl(fd as libc::c_int, UFFDIO_API as _, &mut api) } == 0
        && (api.features & UFFD_FEATURE_PAGEFAULT_FLAG_WP) != 0;
    // SAFETY: closing our probe fd.
    unsafe { libc::close(fd as libc::c_int) };
    ok
}

pub fn active_backend() -> WatchBackend {
    *BACKEND.get_or_init(|| {
        let mode = std::env::var("VICTORY_LINUX_WATCH").unwrap_or_else(|_| "auto".into());
        let chosen = match mode.trim().to_ascii_lowercase().as_str() {
            "sigsegv" | "mprotect" => WatchBackend::SigsegvMprotect,
            "uffd" | "userfaultfd" => {
                if probe_userfaultfd_wp() {
                    WatchBackend::UserfaultfdWp
                } else {
                    tracing::warn!(
                        "VICTORY_LINUX_WATCH=uffd requested but unprivileged userfaultfd is \
                         disabled (vm.unprivileged_userfaultfd=0); falling back to mprotect+SIGSEGV"
                    );
                    WatchBackend::SigsegvMprotect
                }
            }
            _ => {
                // In `auto` mode we probe UFFD, and default to our lock-free mprotect+SIGSEGV
                // engine which works out-of-the-box on stock Arch Linux without sysctl tweaks.
                if probe_userfaultfd_wp()
                    && std::env::var_os("VICTORY_LINUX_PREFER_UFFD").is_some_and(|v| v == "1")
                {
                    WatchBackend::UserfaultfdWp
                } else {
                    WatchBackend::SigsegvMprotect
                }
            }
        };
        tracing::info!(?chosen, "Linux native GPU write-watch initialized");
        chosen
    })
}

// ---------------------------------------------------------------------------
// Lock-free async-signal-safe guard table & dirty page ring
// ---------------------------------------------------------------------------

/// Power-of-two capacity of the lock-free open-addressed guarded-page set.
/// Each slot holds `page_index + 1` (0 = empty, usize::MAX = tombstone).
const GUARD_SLOTS: usize = 1 << 17; // 131,072 * 64 KiB = 8 GiB simultaneously guarded
const GUARD_MASK: usize = GUARD_SLOTS - 1;
const TOMBSTONE: usize = usize::MAX;

static GUARDED: [AtomicUsize; GUARD_SLOTS] = [const { AtomicUsize::new(0) }; GUARD_SLOTS];

/// Lock-free multi-producer ring buffer capturing dirty page indices written
/// inside the `SIGSEGV` handler.
const DIRTY_RING_CAP: usize = 1 << 16;
const DIRTY_RING_MASK: usize = DIRTY_RING_CAP - 1;
static DIRTY_RING: [AtomicUsize; DIRTY_RING_CAP] = [const { AtomicUsize::new(0) }; DIRTY_RING_CAP];
static DIRTY_WRITE: AtomicUsize = AtomicUsize::new(0);
static DIRTY_READ: AtomicUsize = AtomicUsize::new(0);
static DIRTY_OVERFLOW: AtomicU64 = AtomicU64::new(0);

/// Telemetry: `[write_faults, pages_guarded, explicit_writes, remaps]`.
pub(crate) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[inline]
const fn hash_page(page_idx: usize) -> usize {
    // Fibonacci / Murmur-style mix for 64 KiB page numbers.
    (page_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) & GUARD_MASK
}

/// Inserts `page_idx` into the lock-free guarded set. Returns false only if full.
fn guard_insert(page_idx: usize) -> bool {
    let key = page_idx.wrapping_add(1);
    let start = hash_page(page_idx);
    let mut first_tomb: Option<usize> = None;
    for step in 0..64 {
        let idx = (start + step) & GUARD_MASK;
        let cur = GUARDED[idx].load(Ordering::Acquire);
        if cur == key {
            return true;
        }
        if cur == TOMBSTONE && first_tomb.is_none() {
            first_tomb = Some(idx);
        }
        if cur == 0 {
            let target = first_tomb.unwrap_or(idx);
            let expected = if first_tomb.is_some() { TOMBSTONE } else { 0 };
            if GUARDED[target]
                .compare_exchange(expected, key, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return true;
            }
            // Retry from this slot on contention.
            if GUARDED[target].load(Ordering::Acquire) == key {
                return true;
            }
        }
    }
    if let Some(t) = first_tomb {
        return GUARDED[t]
            .compare_exchange(TOMBSTONE, key, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();
    }
    false
}

/// Removes `page_idx` from the lock-free guarded set (async-signal-safe).
/// Returns `true` if `page_idx` was guarded.
#[inline]
fn guard_remove(page_idx: usize) -> bool {
    let key = page_idx.wrapping_add(1);
    let start = hash_page(page_idx);
    for step in 0..64 {
        let idx = (start + step) & GUARD_MASK;
        let cur = GUARDED[idx].load(Ordering::Acquire);
        if cur == 0 {
            return false;
        }
        if cur == key {
            return GUARDED[idx]
                .compare_exchange(key, TOMBSTONE, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        }
    }
    false
}

/// Pushes a dirty 64 KiB page index from inside a signal handler (async-signal-safe).
#[inline]
fn push_dirty_signal_safe(page_idx: usize) {
    let pos = DIRTY_WRITE.fetch_add(1, Ordering::AcqRel);
    let read = DIRTY_READ.load(Ordering::Acquire);
    if pos.wrapping_sub(read) >= DIRTY_RING_CAP {
        DIRTY_OVERFLOW.fetch_add(1, Ordering::Relaxed);
        return;
    }
    DIRTY_RING[pos & DIRTY_RING_MASK].store(page_idx.wrapping_add(1), Ordering::Release);
}

/// Async-signal-safe `SIGSEGV` handler for write-watched 64 KiB pages.
unsafe fn on_write_fault(
    sig: libc::c_int,
    info: *const libc::siginfo_t,
    uc: *mut libc::ucontext_t,
) -> bool {
    if sig != libc::SIGSEGV || info.is_null() || uc.is_null() {
        return false;
    }
    // Check x86-64 error code bit 1 (0x2): only handle write faults.
    // SAFETY: kernel-provided ucontext.
    let err = unsafe { (*uc).uc_mcontext.gregs[libc::REG_ERR as usize] };
    if (err & 2) == 0 {
        return false;
    }
    // SAFETY: kernel-provided siginfo.
    let addr = unsafe { (*info).si_addr() as usize };
    let page_idx = addr / PAGE;
    if !guard_remove(page_idx) {
        return false;
    }
    let page_base = (page_idx * PAGE) as *mut c_void;
    // SAFETY: `mprotect` is async-signal-safe on Linux; restores RW to guarded page.
    let rc = unsafe { libc::mprotect(page_base, PAGE, libc::PROT_READ | libc::PROT_WRITE) };
    if rc != 0 {
        return false;
    }
    push_dirty_signal_safe(page_idx);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    true
}

fn ensure_installed() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = active_backend();
        register_fault_handler(FAULT_PRIO_WATCH, on_write_fault);
    });
}

// ---------------------------------------------------------------------------
// Journal & public/crate API matching Windows `watch.rs`
// ---------------------------------------------------------------------------

struct Journal {
    asked: u64,
    written: BTreeMap<usize, u64>,
    tracked_pages: BTreeSet<usize>,
}

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    tracked_pages: BTreeSet::new(),
});

/// Remapping/reading RwLock matching `watch.rs`'s public API (`victory-hle::xmem`).
static REMAP_LOCK: RwLock<()> = RwLock::new(());

pub struct Remapping(
    #[allow(dead_code)] RwLockWriteGuard<'static, ()>,
    #[allow(dead_code)] Instant,
);

pub struct Reading(#[allow(dead_code)] RwLockReadGuard<'static, ()>);

pub fn title_memory_remapping() -> Remapping {
    Remapping(
        REMAP_LOCK.write().unwrap_or_else(|e| e.into_inner()),
        Instant::now(),
    )
}

pub fn title_memory_reading() -> Reading {
    Reading(REMAP_LOCK.read().unwrap_or_else(|e| e.into_inner()))
}

pub fn title_memory_reading_now() -> Option<Reading> {
    REMAP_LOCK.try_read().ok().map(Reading)
}

/// Drains all signal-handler dirty pages into the journal.
fn drain_dirty_into(j: &mut Journal) {
    let write_pos = DIRTY_WRITE.load(Ordering::Acquire);
    let mut read_pos = DIRTY_READ.load(Ordering::Relaxed);
    if read_pos == write_pos {
        return;
    }
    j.asked += 1;
    let stamp = j.asked;
    while read_pos != write_pos {
        let slot = &DIRTY_RING[read_pos & DIRTY_RING_MASK];
        let val = slot.swap(0, Ordering::AcqRel);
        if val != 0 {
            j.written.insert(val - 1, stamp);
        }
        read_pos = read_pos.wrapping_add(1);
    }
    DIRTY_READ.store(read_pos, Ordering::Release);
}

/// Guards `[start, end)` with `mprotect(PROT_READ)` so the next guest write
/// trips `on_write_fault`, marks the page dirty, and restores `PROT_READ|PROT_WRITE`.
pub(crate) fn arm_range(start: usize, end: usize) {
    ensure_installed();
    if start >= end {
        return;
    }
    let first = start / PAGE;
    let last = end.div_ceil(PAGE);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    drain_dirty_into(&mut j);
    for p in first..last {
        if guard_insert(p) {
            let base = (p * PAGE) as *mut c_void;
            // SAFETY: protects tracked guest memory read-only; if unmapped, mprotect returns ENOMEM.
            let rc = unsafe { libc::mprotect(base, PAGE, libc::PROT_READ) };
            if rc == 0 {
                j.tracked_pages.insert(p);
                STATS[1].fetch_add(1, Ordering::Relaxed);
            } else {
                guard_remove(p);
            }
        }
    }
}

/// Opens (unprotects) any guarded pages in `[at, at + len)` before the kernel
/// or HLE (`ReadFile`, `DirectStorage`, `xmem`) writes into guest memory.
pub fn writing(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let first = at / PAGE;
    let last = at.saturating_add(len).div_ceil(PAGE);
    for p in first..last {
        if guard_remove(p) {
            // SAFETY: restores RW before kernel/HLE writes.
            unsafe {
                libc::mprotect((p * PAGE) as *mut c_void, PAGE, libc::PROT_READ | libc::PROT_WRITE);
            }
        }
    }
    title_memory_written(at, len, false);
}

pub fn title_memory_written(at: usize, len: usize, _pages: bool) {
    if len == 0 {
        return;
    }
    let first = at / PAGE;
    let last = at.saturating_add(len).div_ceil(PAGE);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    drain_dirty_into(&mut j);
    j.asked += 1;
    let stamp = j.asked;
    for p in first..last {
        j.written.insert(p, stamp);
    }
    STATS[2].fetch_add(1, Ordering::Relaxed);
}

pub fn title_memory_committed(at: usize, len: usize) {
    title_memory_written(at, len, false);
}

pub fn title_memory_remapped(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let first = at / PAGE;
    let last = at.saturating_add(len).div_ceil(PAGE);
    for p in first..last {
        guard_remove(p);
    }
    title_memory_written(at, len, true);
    STATS[3].fetch_add(1, Ordering::Relaxed);
}

/// Alias tracking placeholders for `xmem` sections/views on Linux (`memfd_create`).
pub fn title_memory_section(_section: usize, _size: u64, _shared: bool) {}
pub fn title_memory_view(at: usize, len: usize, _section: usize, _offset: u64) {
    title_memory_remapped(at, len);
}
pub fn title_memory_freeing(at: usize, len: usize) {
    title_memory_remapped(at, len);
}

/// A tracked title-memory range whose changed 64 KiB pages a GPU resource polls.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

pub(crate) fn track(start: usize, len: usize, _views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 {
        return None;
    }
    arm_range(start, end);
    Some(Tracked {
        start,
        end,
        seen: Mutex::new(BTreeMap::new()),
    })
}

impl Tracked {
    /// Returns the 64 KiB pages in `[start, end)` written since the previous poll,
    /// and re-arms write-watching on them.
    pub(crate) fn changed(&self) -> Vec<usize> {
        let first = self.start / PAGE;
        let last = self.end.div_ceil(PAGE);
        let mut dirty = Vec::new();
        {
            let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
            drain_dirty_into(&mut j);
            let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
            for (&page, &stamp) in j.written.range(first..last) {
                let prev = seen.get(&page).copied().unwrap_or(0);
                if stamp > prev {
                    dirty.push(page * PAGE);
                    seen.insert(page, stamp);
                }
            }
        }
        if !dirty.is_empty() {
            for &addr in &dirty {
                arm_range(addr, addr + PAGE);
            }
        }
        dirty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::null_mut;

    #[test]
    fn mprotect_sigsegv_write_watch_detects_concurrent_guest_writes() {
        let pages = 8usize;
        let len = pages * PAGE;
        // Allocate an extra 64 KiB so we can align cleanly to a 64 KiB boundary.
        let raw = unsafe {
            libc::mmap(
                null_mut(),
                len + PAGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(raw, libc::MAP_FAILED);
        let base = (raw as usize).next_multiple_of(PAGE);

        let tracked = track(base, len, true).expect("track must succeed");
        // Initially nothing written since arming.
        assert!(tracked.changed().is_empty());

        // Spawn 4 threads writing into distinct even pages concurrently.
        let threads: Vec<_> = [0usize, 2, 4, 6]
            .into_iter()
            .map(|p| {
                std::thread::spawn(move || {
                    victory_loader::linux_teb::ensure_alt_stack();
                    let ptr = (base + p * PAGE + 128) as *mut u64;
                    // SAFETY: within our mmap'd RW region; write-watch unlocks on fault.
                    unsafe { ptr.write_volatile(0xDEAD_BEEF_0000_0000 | p as u64) };
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }

        let mut dirty = tracked.changed();
        dirty.sort_unstable();
        let expected: Vec<usize> = [0, 2, 4, 6].into_iter().map(|p| base + p * PAGE).collect();
        assert_eq!(dirty, expected, "every written 64 KiB page must be reported");

        // Re-armed automatically: a second write to page 2 is caught again.
        unsafe { ((base + 2 * PAGE + 64) as *mut u32).write_volatile(42) };
        let again = tracked.changed();
        assert_eq!(again, vec![base + 2 * PAGE]);

        // Unprotect before munmap.
        title_memory_remapped(base, len);
        unsafe { libc::munmap(raw, len + PAGE) };
    }
}
