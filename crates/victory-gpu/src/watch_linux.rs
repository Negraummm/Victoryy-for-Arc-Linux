//! Native Linux GPU write-watch (`mprotect(PROT_READ)` + lock-free async-signal-safe
//! `SIGSEGV` fault handler, with optional `userfaultfd` `UFFDIO_WRITEPROTECT` probing).
//!
//! Tracks guest writes internally at exact 4 KiB OS page granularity (`OS_PAGE`)
//! using a tombstone-free, collision-free 2-level radix bitmap covering the entire
//! 48-bit x86-64 user address space (`1,048,576` L1 pointers x `65,536` pages/leaf =
//! `256 MiB`/leaf), while reporting changed ranges at 64 KiB console page granularity
//! (`PAGE = 64 KiB`) to match `watch.rs`.
//!
//! Concurrency & safety invariants:
//! - `L2Leaf` is installed atomically into `L1` and never freed, so `on_write_fault`
//!   reads `L1` + `L2Leaf` with zero locks, zero heap allocations, and zero tombstones.
//! - A page's `tracked` bit is ALWAYS set with `Release` ordering BEFORE `mprotect(PROT_READ)`
//!   and is cleared ONLY in `title_memory_freeing` AFTER `mprotect(PROT_READ | PROT_WRITE)`.
//! - Concurrent write faults from multiple guest/host threads on the same `PROT_READ` page,
//!   or races between `arm_range` and `on_write_fault`, are all handled idempotently because
//!   `tracked` stays `1` while the page is live.
//! - If `DIRTY_RING` ever overflows under extreme fault bursts, `drain_dirty_into` sweeps
//!   every active `L2Leaf`'s `dirty` bitmap so zero dirty pages are ever lost.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, Once, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

use victory_loader::linux_signal::{FAULT_PRIO_WATCH, register_fault_handler};

/// The console unit reported to callers: 64 KiB page.
pub(crate) const PAGE: usize = 64 << 10;
/// Internal Linux MMU granularity: 4 KiB OS page.
const OS_PAGE: usize = 4096;
const OS_PAGE_SHIFT: usize = 12;
const OS_PAGES_PER_CONSOLE_PAGE: usize = PAGE / OS_PAGE; // 16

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
// Lock-free 2-level 4 KiB radix page table & dirty page ring
// ---------------------------------------------------------------------------

const L2_BITS: usize = 16; // 65,536 * 4 KiB = 256 MiB per leaf
const L2_PAGES: usize = 1 << L2_BITS;
const L2_MASK: usize = L2_PAGES - 1;
const L2_WORDS: usize = L2_PAGES / 64; // 1024 * u64 = 8 KiB per bitmap

const L1_BITS: usize = 20; // 2^20 * 256 MiB = 256 TiB (full 48-bit user VA)
const L1_SIZE: usize = 1 << L1_BITS;

struct L2Leaf {
    /// `1` while this 4 KiB page belongs to write-watched guest/heap memory.
    /// Set BEFORE `mprotect(PROT_READ)` and cleared ONLY in `title_memory_freeing`
    /// AFTER `mprotect(PROT_READ | PROT_WRITE)`.
    tracked: [AtomicU64; L2_WORDS],
    /// `1` while `mprotect(PROT_READ)` is active (optimization to skip redundant syscalls).
    armed: [AtomicU64; L2_WORDS],
    /// `1` when a fault dirtied this page since the last drain (overflow-safe backup).
    dirty: [AtomicU64; L2_WORDS],
}

impl L2Leaf {
    fn new_boxed() -> Box<Self> {
        // SAFETY: `AtomicU64` has identical layout to `u64`; all-zero is valid (`0`).
        let layout = std::alloc::Layout::new::<Self>();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Self>();
        assert!(!ptr.is_null(), "OOM allocating watch_linux L2Leaf");
        unsafe { Box::from_raw(ptr) }
    }
}

/// Static `.bss` L1 table (8 MiB virtual, demand-paged by Linux so only touched pages use RAM).
static L1: [AtomicPtr<L2Leaf>; L1_SIZE] = [const { AtomicPtr::new(null_mut()) }; L1_SIZE];

/// List of installed `(l1_index, leaf_ptr)` for overflow fallback scans.
static ACTIVE_LEAVES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Lock-free multi-producer ring buffer capturing dirty 4 KiB page indices written
/// inside the `SIGSEGV` handler.
const DIRTY_RING_CAP: usize = 1 << 17; // 131,072 entries
const DIRTY_RING_MASK: usize = DIRTY_RING_CAP - 1;
static DIRTY_RING: [AtomicUsize; DIRTY_RING_CAP] = [const { AtomicUsize::new(0) }; DIRTY_RING_CAP];
static DIRTY_WRITE: AtomicUsize = AtomicUsize::new(0);
static DIRTY_READ: AtomicUsize = AtomicUsize::new(0);
static DIRTY_OVERFLOW: AtomicU64 = AtomicU64::new(0);

/// Telemetry: `[write_faults, pages_guarded, explicit_writes, remaps]`.
pub(crate) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[inline]
pub(crate) fn dirty_epoch() -> u64 {
    STATS[0]
        .load(Ordering::Acquire)
        .wrapping_add(STATS[2].load(Ordering::Acquire))
}

#[inline]
fn get_leaf(l1: usize) -> *const L2Leaf {
    if l1 >= L1_SIZE {
        return null_mut();
    }
    L1[l1].load(Ordering::Acquire)
}

fn get_or_alloc_leaf(l1: usize) -> Option<&'static L2Leaf> {
    if l1 >= L1_SIZE {
        return None;
    }
    let existing = L1[l1].load(Ordering::Acquire);
    if !existing.is_null() {
        // SAFETY: installed leaves live for `'static`.
        return Some(unsafe { &*existing });
    }
    let fresh = Box::into_raw(L2Leaf::new_boxed());
    match L1[l1].compare_exchange(null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => {
            ACTIVE_LEAVES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((l1, fresh as usize));
            // SAFETY: just installed for `'static`.
            Some(unsafe { &*fresh })
        }
        Err(winner) => {
            // SAFETY: we lost the race; drop our unused allocation.
            unsafe { drop(Box::from_raw(fresh)) };
            Some(unsafe { &*winner })
        }
    }
}

/// Pushes a dirty 4 KiB OS page index from inside a signal handler (async-signal-safe).
#[inline]
fn push_dirty_signal_safe(os_page: usize) {
    let pos = DIRTY_WRITE.fetch_add(1, Ordering::AcqRel);
    let read = DIRTY_READ.load(Ordering::Acquire);
    if pos.wrapping_sub(read) >= DIRTY_RING_CAP {
        DIRTY_OVERFLOW.fetch_add(1, Ordering::Release);
        return;
    }
    DIRTY_RING[pos & DIRTY_RING_MASK].store(os_page.wrapping_add(1), Ordering::Release);
}

/// Async-signal-safe `SIGSEGV` handler for write-watched 4 KiB pages.
///
/// Strictly zero-alloc, zero-lock, tombstone-free. Handles simultaneous write faults
/// from any number of guest or host threads (`descriptor::record` writing `"vVIE"`,
/// guest CPU writes to Bink2 planes / glyph atlases / descriptor heaps) idempotently.
unsafe fn on_write_fault(
    sig: libc::c_int,
    info: *const libc::siginfo_t,
    uc: *mut libc::ucontext_t,
) -> bool {
    if sig != libc::SIGSEGV || info.is_null() || uc.is_null() {
        return false;
    }
    // Check x86-64 page-fault error code bit 1 (0x2): only handle write faults.
    // SAFETY: kernel-provided ucontext.
    let err = unsafe { (*uc).uc_mcontext.gregs[libc::REG_ERR as usize] };
    if (err & 2) == 0 {
        return false;
    }
    // SAFETY: kernel-provided siginfo.
    let addr = unsafe { (*info).si_addr() as usize };
    let os_page = addr >> OS_PAGE_SHIFT;
    let l1 = os_page >> L2_BITS;
    let leaf_ptr = get_leaf(l1);
    if leaf_ptr.is_null() {
        return false;
    }
    let l2 = os_page & L2_MASK;
    let word = l2 >> 6;
    let bit = 1u64 << (l2 & 63);
    // SAFETY: installed leaves live for `'static`.
    let leaf = unsafe { &*leaf_ptr };
    if (leaf.tracked[word].load(Ordering::Acquire) & bit) == 0 {
        return false;
    }
    let page_base = (os_page << OS_PAGE_SHIFT) as *mut c_void;
    // SAFETY: `mprotect` is async-signal-safe on Linux; restores RW to tracked page.
    let rc = unsafe { libc::mprotect(page_base, OS_PAGE, libc::PROT_READ | libc::PROT_WRITE) };
    if rc != 0 {
        return false;
    }
    leaf.armed[word].fetch_and(!bit, Ordering::Release);
    if (leaf.dirty[word].fetch_or(bit, Ordering::AcqRel) & bit) == 0 {
        push_dirty_signal_safe(os_page);
    }
    STATS[0].fetch_add(1, Ordering::Release);
    true
}

fn ensure_installed() {
    victory_loader::linux_teb::ensure_alt_stack();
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
    /// Map of 64 KiB console page index -> last dirty stamp.
    written: BTreeMap<usize, u64>,
    /// Incremental index for the global dirty-page consumer.
    dirty_by_stamp: BTreeMap<u64, Vec<usize>>,
    /// Reference count of active `Tracked` registrations per 4 KiB OS page.
    os_refs: HashMap<usize, u32>,
}

static JOURNAL: LazyLock<Mutex<Journal>> = LazyLock::new(|| {
    Mutex::new(Journal {
        asked: 0,
        written: BTreeMap::new(),
        dirty_by_stamp: BTreeMap::new(),
        os_refs: HashMap::new(),
    })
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

/// Drains all signal-handler dirty 4 KiB pages into `j.written` (keyed by 64 KiB
/// console page index). Sweeps active leaves if the ring ever overflowed.
fn drain_dirty_into(j: &mut Journal) {
    let write_pos = DIRTY_WRITE.load(Ordering::Acquire);
    let mut read_pos = DIRTY_READ.load(Ordering::Relaxed);
    let overflowed = DIRTY_OVERFLOW.swap(0, Ordering::AcqRel) > 0;
    if read_pos == write_pos && !overflowed {
        return;
    }
    j.asked = j.asked.wrapping_add(1);
    let stamp = j.asked;

    while read_pos != write_pos {
        let slot = &DIRTY_RING[read_pos & DIRTY_RING_MASK];
        let val = slot.swap(0, Ordering::AcqRel);
        if val != 0 {
            let os_page = val - 1;
            let l1 = os_page >> L2_BITS;
            let leaf_ptr = get_leaf(l1);
            if !leaf_ptr.is_null() {
                let l2 = os_page & L2_MASK;
                let word = l2 >> 6;
                let bit = 1u64 << (l2 & 63);
                // SAFETY: `'static` leaf.
                unsafe { (*leaf_ptr).dirty[word].fetch_and(!bit, Ordering::AcqRel) };
            }
            let console_page = os_page / OS_PAGES_PER_CONSOLE_PAGE;
            record_dirty_page(j, console_page, stamp);
        }
        read_pos = read_pos.wrapping_add(1);
    }
    DIRTY_READ.store(read_pos, Ordering::Release);

    if overflowed {
        let leaves: Vec<(usize, usize)> = ACTIVE_LEAVES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for (l1, ptr) in leaves {
            // SAFETY: `'static` leaf.
            let leaf = unsafe { &*(ptr as *const L2Leaf) };
            for (word_idx, word_atom) in leaf.dirty.iter().enumerate() {
                let mut bits = word_atom.swap(0, Ordering::AcqRel);
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let os_page = (l1 << L2_BITS) | (word_idx << 6) | tz;
                    let console_page = os_page / OS_PAGES_PER_CONSOLE_PAGE;
                    record_dirty_page(j, console_page, stamp);
                }
            }
        }
    }
}

/// Arms `mprotect(PROT_READ)` on 4 KiB OS pages in `[first_os, last_os)` using
/// coalesced runs of unarmed pages to minimize syscall overhead.
fn arm_os_pages_locked(first_os: usize, last_os: usize) {
    let mut run_start: Option<usize> = None;
    let flush_run = |rs: usize, re: usize| {
        let len = (re - rs) << OS_PAGE_SHIFT;
        let base = (rs << OS_PAGE_SHIFT) as *mut c_void;
        // SAFETY: `tracked` bits were already set with Release ordering for `[rs, re)`.
        let rc = unsafe { libc::mprotect(base, len, libc::PROT_READ) };
        if rc == 0 {
            STATS[1].fetch_add((re - rs) as u64, Ordering::Relaxed);
        } else {
            // Fall back per-4KiB page so one unmapped hole doesn't leave valid pages unarmed.
            for p in rs..re {
                let b = (p << OS_PAGE_SHIFT) as *mut c_void;
                let prc = unsafe { libc::mprotect(b, OS_PAGE, libc::PROT_READ) };
                if prc == 0 {
                    STATS[1].fetch_add(1, Ordering::Relaxed);
                } else {
                    let leaf_ptr = get_leaf(p >> L2_BITS);
                    if !leaf_ptr.is_null() {
                        let l2 = p & L2_MASK;
                        let bit = 1u64 << (l2 & 63);
                        unsafe { (*leaf_ptr).armed[l2 >> 6].fetch_and(!bit, Ordering::Release) };
                    }
                }
            }
        }
    };

    for p in first_os..last_os {
        let Some(leaf) = get_or_alloc_leaf(p >> L2_BITS) else {
            continue;
        };
        let l2 = p & L2_MASK;
        let word = l2 >> 6;
        let bit = 1u64 << (l2 & 63);
        // INVARIANT: `tracked` MUST be visible BEFORE `mprotect(PROT_READ)`.
        leaf.tracked[word].fetch_or(bit, Ordering::Release);
        let was_armed = (leaf.armed[word].fetch_or(bit, Ordering::AcqRel) & bit) != 0;
        if !was_armed {
            if run_start.is_none() {
                run_start = Some(p);
            }
        } else if let Some(rs) = run_start.take() {
            flush_run(rs, p);
        }
    }
    if let Some(rs) = run_start {
        flush_run(rs, last_os);
    }
}

/// Restores `PROT_READ | PROT_WRITE` on all tracked/armed 4 KiB OS pages in
/// `[first_os, last_os)`. When `clear_tracked` is true (only on actual unmap/free),
/// clears `tracked` AFTER `mprotect(RW)` succeeds.
fn unprotect_os_pages(first_os: usize, last_os: usize, clear_tracked: bool) {
    let mut run_start: Option<usize> = None;
    let flush_unprotect = |rs: usize, re: usize| {
        let len = (re - rs) << OS_PAGE_SHIFT;
        let base = (rs << OS_PAGE_SHIFT) as *mut c_void;
        let rc = unsafe { libc::mprotect(base, len, libc::PROT_READ | libc::PROT_WRITE) };
        if rc != 0 {
            for p in rs..re {
                unsafe {
                    libc::mprotect(
                        (p << OS_PAGE_SHIFT) as *mut c_void,
                        OS_PAGE,
                        libc::PROT_READ | libc::PROT_WRITE,
                    );
                }
            }
        }
        for p in rs..re {
            let leaf_ptr = get_leaf(p >> L2_BITS);
            if !leaf_ptr.is_null() {
                let l2 = p & L2_MASK;
                let word = l2 >> 6;
                let bit = 1u64 << (l2 & 63);
                let leaf = unsafe { &*leaf_ptr };
                leaf.armed[word].fetch_and(!bit, Ordering::Release);
                if clear_tracked {
                    leaf.tracked[word].fetch_and(!bit, Ordering::Release);
                    leaf.dirty[word].fetch_and(!bit, Ordering::Release);
                }
            }
        }
    };

    for p in first_os..last_os {
        let leaf_ptr = get_leaf(p >> L2_BITS);
        if leaf_ptr.is_null() {
            if let Some(rs) = run_start.take() {
                flush_unprotect(rs, p);
            }
            continue;
        }
        let l2 = p & L2_MASK;
        let word = l2 >> 6;
        let bit = 1u64 << (l2 & 63);
        let leaf = unsafe { &*leaf_ptr };
        let relevant = (leaf.armed[word].load(Ordering::Acquire) & bit) != 0
            || (clear_tracked && (leaf.tracked[word].load(Ordering::Acquire) & bit) != 0);
        if relevant {
            if run_start.is_none() {
                run_start = Some(p);
            }
        } else if let Some(rs) = run_start.take() {
            flush_unprotect(rs, p);
        }
    }
    if let Some(rs) = run_start {
        flush_unprotect(rs, last_os);
    }
}

/// Guards `[start, end)` with `mprotect(PROT_READ)` so the next guest write
/// trips `on_write_fault`, marks the page dirty, and restores `PROT_READ|PROT_WRITE`.
pub(crate) fn arm_range(start: usize, end: usize) {
    ensure_installed();
    if start >= end {
        return;
    }
    let first_os = start >> OS_PAGE_SHIFT;
    let last_os = end.div_ceil(OS_PAGE);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    drain_dirty_into(&mut j);
    arm_os_pages_locked(first_os, last_os);
}

/// Opens (unprotects) any guarded pages in `[at, at + len)` before the kernel
/// or HLE (`ReadFile`, `DirectStorage`, `xmem`) writes into guest memory.
pub fn writing(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let first_os = at >> OS_PAGE_SHIFT;
    let last_os = at.saturating_add(len).div_ceil(OS_PAGE);
    unprotect_os_pages(first_os, last_os, false);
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
    j.asked = j.asked.wrapping_add(1);
    let stamp = j.asked;
    for p in first..last {
        record_dirty_page(&mut j, p, stamp);
    }
    STATS[2].fetch_add(1, Ordering::Release);
}

pub fn title_memory_committed(at: usize, len: usize) {
    title_memory_written(at, len, false);
}

pub fn title_memory_remapped(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let first_os = at >> OS_PAGE_SHIFT;
    let last_os = at.saturating_add(len).div_ceil(OS_PAGE);
    // INVARIANT: ALWAYS restore RW BEFORE removing/updating watch state!
    unprotect_os_pages(first_os, last_os, false);
    title_memory_written(at, len, true);
    STATS[3].fetch_add(1, Ordering::Relaxed);
}

/// Alias tracking placeholders for `xmem` sections/views on Linux (`memfd_create`).
pub fn title_memory_section(_section: usize, _size: u64, _shared: bool) {}
pub fn title_memory_view(at: usize, len: usize, _section: usize, _offset: u64) {
    title_memory_remapped(at, len);
}
pub fn title_memory_freeing(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let first_os = at >> OS_PAGE_SHIFT;
    let last_os = at.saturating_add(len).div_ceil(OS_PAGE);
    {
        let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
        drain_dirty_into(&mut j);
        unprotect_os_pages(first_os, last_os, true);
        for p in first_os..last_os {
            j.os_refs.remove(&p);
        }
    }
    title_memory_written(at, len, true);
    STATS[3].fetch_add(1, Ordering::Relaxed);
}

/// Returns `(new_stamp, changed_console_page_indices)` for all 64 KiB pages written
/// globally since `since_stamp` (O(1) fast-path when no faults occurred).
pub(crate) fn global_dirty_console_pages(since_stamp: u64) -> (u64, Vec<usize>) {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    drain_dirty_into(&mut j);
    if j.asked <= since_stamp {
        return (j.asked, Vec::new());
    }
    let current = j.asked;
    let out = select_dirty_pages_since(&j.dirty_by_stamp, since_stamp, current);
    j.dirty_by_stamp.retain(|stamp, _| *stamp > current);
    (j.asked, out)
}

fn record_dirty_page(j: &mut Journal, page: usize, stamp: u64) {
    j.written.insert(page, stamp);
    j.dirty_by_stamp.entry(stamp).or_default().push(page);
}

fn select_dirty_pages_since(
    index: &BTreeMap<u64, Vec<usize>>,
    since_stamp: u64,
    current: u64,
) -> Vec<usize> {
    let mut pages = Vec::new();
    for (_, stamped) in index.range((
        std::ops::Bound::Excluded(since_stamp),
        std::ops::Bound::Included(current),
    )) {
        pages.extend_from_slice(stamped);
    }
    pages.sort_unstable();
    pages.dedup();
    pages
}

/// A tracked title-memory range whose changed 64 KiB pages a GPU resource polls.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        let first_os = self.start >> OS_PAGE_SHIFT;
        let last_os = self.end.div_ceil(OS_PAGE);
        let mut to_unprotect: Vec<usize> = Vec::new();
        {
            let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
            for p in first_os..last_os {
                if let Some(rc) = j.os_refs.get_mut(&p) {
                    if *rc <= 1 {
                        j.os_refs.remove(&p);
                        to_unprotect.push(p);
                    } else {
                        *rc -= 1;
                    }
                }
            }
        }
        // Unprotect pages whose last tracker dropped, leaving `tracked` intact for any
        // concurrent in-flight fault on still-mapped memory (`title_memory_freeing` clears it).
        let mut i = 0;
        while i < to_unprotect.len() {
            let rs = to_unprotect[i];
            let mut re = rs + 1;
            while i + 1 < to_unprotect.len() && to_unprotect[i + 1] == re {
                i += 1;
                re += 1;
            }
            unprotect_os_pages(rs, re, false);
            i += 1;
        }
    }
}

pub(crate) fn track(start: usize, len: usize, _views: bool) -> Option<Tracked> {
    ensure_installed();
    let end = start.checked_add(len)?;
    if len == 0 {
        return None;
    }
    let first_os = start >> OS_PAGE_SHIFT;
    let last_os = end.div_ceil(OS_PAGE);
    let first_console = start / PAGE;
    let last_console = end.div_ceil(PAGE);
    let mut initial_seen = BTreeMap::new();
    {
        let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
        drain_dirty_into(&mut j);
        for (&page, &stamp) in j.written.range(first_console..last_console) {
            initial_seen.insert(page, stamp);
        }
        for p in first_os..last_os {
            *j.os_refs.entry(p).or_insert(0) += 1;
        }
        arm_os_pages_locked(first_os, last_os);
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::new(initial_seen),
    })
}

impl Tracked {
    /// Returns the 64 KiB pages in `[start, end)` written since the previous poll,
    /// and re-arms write-watching on the overlapping OS pages.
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
            for &addr in &dirty {
                let rearm_start = addr.max(self.start);
                let rearm_end = (addr + PAGE).min(self.end);
                if rearm_start < rearm_end {
                    arm_os_pages_locked(rearm_start >> OS_PAGE_SHIFT, rearm_end.div_ceil(OS_PAGE));
                }
            }
        }
        dirty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn dirty_page_stamp_index_scales_with_new_pages_not_history() {
        let mut index = BTreeMap::new();
        index.insert(1, (0..30_000).collect());
        index.insert(2, (10_000..10_020).collect());
        let started = std::time::Instant::now();
        let dirty = select_dirty_pages_since(&index, 1, 2);
        assert_eq!(dirty, (10_000..10_020).collect::<Vec<_>>());
        assert!(started.elapsed() < std::time::Duration::from_millis(5));
    }

    #[test]
    fn mprotect_sigsegv_write_watch_detects_concurrent_guest_writes() {
        let pages = 8usize;
        let len = pages * PAGE;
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
        assert!(tracked.changed().is_empty());

        let threads: Vec<_> = [0usize, 2, 4, 6]
            .into_iter()
            .map(|p| {
                std::thread::spawn(move || {
                    victory_loader::linux_teb::ensure_alt_stack();
                    let ptr = (base + p * PAGE + 128) as *mut u64;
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
        assert_eq!(
            dirty, expected,
            "every written 64 KiB page must be reported"
        );

        unsafe { ((base + 2 * PAGE + 64) as *mut u32).write_volatile(42) };
        let again = tracked.changed();
        assert_eq!(again, vec![base + 2 * PAGE]);

        drop(tracked);
        title_memory_freeing(base, len);
        unsafe { libc::munmap(raw, len + PAGE) };
    }

    #[test]
    fn stress_40000_regions_and_40mb_heap_under_8_concurrent_writers() {
        // 1. Allocate 40 MiB descriptor-heap-like buffer + 160 MiB pool backing 40,000 4 KiB regions.
        let heap_len: usize = 40 << 20;
        let pool_len: usize = 40_000 * OS_PAGE;
        let heap_raw = unsafe {
            libc::mmap(
                null_mut(),
                heap_len + PAGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(heap_raw, libc::MAP_FAILED);
        let heap_base = (heap_raw as usize).next_multiple_of(PAGE);

        let pool_raw = unsafe {
            libc::mmap(
                null_mut(),
                pool_len + PAGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(pool_raw, libc::MAP_FAILED);
        let pool_base = (pool_raw as usize).next_multiple_of(PAGE);

        // Track the 40 MiB descriptor heap AND 40,000 distinct 4 KiB regions (simulating
        // story000.rpf streaming 25,000+ textures alongside descriptor heap `0x40000000`).
        let heap_tracked = Arc::new(track(heap_base, heap_len, true).expect("track 40 MiB heap"));
        let mut regions = Vec::with_capacity(40_000);
        for i in 0..40_000usize {
            let addr = pool_base + i * OS_PAGE;
            regions.push(track(addr, OS_PAGE, true).expect("track 4 KiB region"));
        }

        // 8 concurrent writers hammering the SAME 40 MiB descriptor heap (simulating
        // `descriptor::record` writing `"vVIE"` from multiple `guest-worker` threads)
        // while a GPU-submit thread repeatedly drains + re-arms `heap_tracked.changed()`.
        let stop = Arc::new(AtomicBool::new(false));
        let mut writers = Vec::new();
        for tid in 0..8usize {
            let stop_c = stop.clone();
            writers.push(std::thread::spawn(move || {
                victory_loader::linux_teb::ensure_alt_stack();
                let tag: u32 = u32::from_le_bytes(*b"vVIE");
                let mut iter = 0usize;
                while !stop_c.load(Ordering::Acquire) {
                    // Overlap across shared pages AND unique pages to maximize race contention!
                    let shared_off = ((iter * 4096) + tid * 32) % (4 << 20);
                    let unique_off = ((tid * 64 + (iter % 64)) * PAGE) + 0x8e0;
                    for off in [shared_off, unique_off.min(heap_len - 16)] {
                        let ptr = (heap_base + off) as *mut [u32; 3];
                        unsafe { ptr.write_unaligned([tag, iter as u32, tid as u32]) };
                    }
                    iter += 1;
                    if iter >= 2000 {
                        break;
                    }
                }
            }));
        }

        let mut total_dirty_seen = 0usize;
        for _ in 0..60 {
            total_dirty_seen += heap_tracked.changed().len();
            // Also poke a few of the 40,000 regions concurrently.
            let p = pool_base + (total_dirty_seen % 40_000) * OS_PAGE;
            unsafe { (p as *mut u32).write_volatile(0x1234_5678) };
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        stop.store(true, Ordering::Release);
        for w in writers {
            w.join().expect("writer thread must not crash with SIGSEGV");
        }
        total_dirty_seen += heap_tracked.changed().len();
        assert!(
            total_dirty_seen > 0,
            "write-watch must detect dirty pages across concurrent writers"
        );

        // Verify a final deterministic write to a specific heap page is still detected after
        // 40,000 regions + heavy multi-thread churn (no tombstone exhaustion!).
        let probe_page = heap_base + 0x190000;
        let probe_addr = probe_page + 0x48e0;
        unsafe { (probe_addr as *mut u32).write_volatile(u32::from_le_bytes(*b"vVIE")) };
        let final_dirty = heap_tracked.changed();
        assert!(
            final_dirty.contains(&probe_page),
            "page 0x190000 must still be detected dirty after 40k regions + multi-thread churn"
        );

        drop(regions);
        drop(heap_tracked);
        title_memory_freeing(pool_base, pool_len);
        title_memory_freeing(heap_base, heap_len);
        unsafe {
            libc::munmap(pool_raw, pool_len + PAGE);
            libc::munmap(heap_raw, heap_len + PAGE);
        }
    }
}
