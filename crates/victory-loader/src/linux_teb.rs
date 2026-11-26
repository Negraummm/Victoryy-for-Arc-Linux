//! Win64 Thread Environment Block (TEB), Process Environment Block (PEB),
//! static TLS slot allocation, and 2 MiB alternate signal stacks for Linux.
//!
//! Linux glibc uses `fs:` for its own TLS. We install a Win64-compatible TEB
//! exclusively on `gs:` via `arch_prctl(ARCH_SET_GS, teb_ptr)` on every guest
//! thread, leaving `fs:` completely untouched.

use std::cell::Cell;
use std::ffi::c_void;
use std::mem::offset_of;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

const ARCH_SET_GS: libc::c_long = 0x1001;
const MAX_STATIC_TLS_SLOTS: usize = 64;
const ALT_STACK_BYTES: usize = 2 << 20; // 2 MiB dedicated signal stack per thread

/// Win64-compatible Process Environment Block (PEB) with the fields read by
/// MSVC CRT, Xbox GameOS runtime, and middleware.
#[repr(C, align(16))]
pub struct GuestPeb {
    pub inherited_address_space: u8,
    pub read_image_file_exec_options: u8,
    pub being_debugged: u8,
    pub bit_field: u8,
    pub _pad0: u32,
    pub mutant: usize,
    pub image_base_address: usize,
    pub ldr: usize,
    pub process_parameters: usize,
    pub sub_system_data: usize,
    pub process_heap: usize,
    pub fast_peb_lock: usize,
    pub _reserved1: [u8; 0x78],
    pub number_of_processors: u32,
    pub nt_global_flag: u32,
    pub _reserved2: [u8; 0x58],
    pub os_major_version: u32,
    pub os_minor_version: u32,
    pub os_build_number: u16,
    pub os_csd_version: u16,
    pub os_platform_id: u32,
    pub image_subsystem: u32,
}

const _: () = {
    assert!(offset_of!(GuestPeb, being_debugged) == 0x02);
    assert!(offset_of!(GuestPeb, image_base_address) == 0x10);
    assert!(offset_of!(GuestPeb, process_heap) == 0x30);
    assert!(offset_of!(GuestPeb, number_of_processors) == 0xB8);
    assert!(offset_of!(GuestPeb, os_major_version) == 0x118);
    assert!(offset_of!(GuestPeb, os_minor_version) == 0x11C);
    assert!(offset_of!(GuestPeb, os_build_number) == 0x120);
};

/// Win64-compatible Thread Environment Block (TEB) addressed via `gs:`.
#[repr(C, align(4096))]
pub struct GuestTeb {
    // NT_TIB (0x00..0x38)
    pub exception_list: usize,          // 0x00
    pub stack_base: usize,              // 0x08
    pub stack_limit: usize,             // 0x10
    pub sub_system_tib: usize,          // 0x18
    pub fiber_data: usize,              // 0x20
    pub arbitrary_user_pointer: usize,  // 0x28
    pub self_ptr: *mut GuestTeb,        // 0x30  gs:[0x30] -> TEB self
    // TEB body
    pub environment_pointer: usize,     // 0x38
    pub process_id: usize,              // 0x40  ClientId.UniqueProcess
    pub thread_id: usize,               // 0x48  ClientId.UniqueThread
    pub active_rpc_handle: usize,       // 0x50
    pub tls_array: *mut *mut u8,        // 0x58  gs:[0x58] -> ThreadLocalStoragePointer
    pub peb: *mut GuestPeb,             // 0x60  gs:[0x60] -> PEB
    pub last_error: u32,                // 0x68  gs:[0x68] -> LastErrorValue
    pub count_of_owned_critical_sections: u32, // 0x6C
    pub _pad_mid: [u8; 0x1480 - 0x70],
    pub tls_slots: [usize; 64],         // 0x1480
    pub _pad_exp: [u8; 0x1780 - (0x1480 + 64 * 8)],
    pub tls_expansion_slots: *mut usize, // 0x1780
    pub _pad_end: [u8; 0x80],
    // Private backing arrays right after the Win64 TEB region.
    pub static_tls_ptrs: [*mut u8; MAX_STATIC_TLS_SLOTS],
    pub fls_data: *mut c_void,
}

const _: () = {
    assert!(offset_of!(GuestTeb, exception_list) == 0x00);
    assert!(offset_of!(GuestTeb, stack_base) == 0x08);
    assert!(offset_of!(GuestTeb, stack_limit) == 0x10);
    assert!(offset_of!(GuestTeb, self_ptr) == 0x30);
    assert!(offset_of!(GuestTeb, process_id) == 0x40);
    assert!(offset_of!(GuestTeb, thread_id) == 0x48);
    assert!(offset_of!(GuestTeb, tls_array) == 0x58);
    assert!(offset_of!(GuestTeb, peb) == 0x60);
    assert!(offset_of!(GuestTeb, last_error) == 0x68);
    assert!(offset_of!(GuestTeb, tls_slots) == 0x1480);
    assert!(offset_of!(GuestTeb, tls_expansion_slots) == 0x1780);
};

/// Process-wide PEB shared by all guest threads.
struct SharedPeb(Box<GuestPeb>);
// SAFETY: fields are written once during process init and read concurrently.
unsafe impl Send for SharedPeb {}
unsafe impl Sync for SharedPeb {}

static PEB: LazyLock<SharedPeb> = LazyLock::new(|| {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(8);
    let peb = Box::new(GuestPeb {
        inherited_address_space: 0,
        read_image_file_exec_options: 0,
        being_debugged: 0,
        bit_field: 0,
        _pad0: 0,
        mutant: usize::MAX,
        image_base_address: 0,
        ldr: 0,
        process_parameters: 0,
        sub_system_data: 0,
        process_heap: 0x0001_0000,
        fast_peb_lock: 0,
        _reserved1: [0; 0x78],
        number_of_processors: cpus,
        nt_global_flag: 0,
        _reserved2: [0; 0x58],
        os_major_version: 10,
        os_minor_version: 0,
        os_build_number: 22621,
        os_csd_version: 0,
        os_platform_id: 2, // VER_PLATFORM_WIN32_NT
        image_subsystem: 2, // IMAGE_SUBSYSTEM_WINDOWS_GUI
    });
    SharedPeb(peb)
});

/// Updates `PEB.ImageBaseAddress` once the main PE64 image is mapped.
pub fn set_peb_image_base(base: usize) {
    let peb_ptr = std::ptr::from_ref(&*PEB.0).cast_mut();
    // SAFETY: single atomic-sized write at startup before guest code runs.
    unsafe { (*peb_ptr).image_base_address = base };
}

pub fn peb_ptr() -> *mut GuestPeb {
    std::ptr::from_ref(&*PEB.0).cast_mut()
}

/// Static `.tls` template registered by a mapped PE64 image.
#[derive(Clone)]
pub struct StaticTlsTemplate {
    pub slot: u32,
    pub raw_data: Vec<u8>,
    pub zero_fill: usize,
}

static STATIC_TLS: LazyLock<Mutex<Vec<Option<StaticTlsTemplate>>>> =
    LazyLock::new(|| Mutex::new(vec![None; MAX_STATIC_TLS_SLOTS]));

/// Registers a PE image's static `.tls` directory.
/// The main executable (`is_dll == false`) always claims slot 0 (as Windows
/// guarantees for an `.exe`, so `mov reg, gs:[0x58]; mov ..., [reg]` works
/// directly without rewriting `.text`); DLLs receive slots `1..63`.
pub fn register_static_tls(
    is_dll: bool,
    raw_data: Vec<u8>,
    zero_fill: usize,
    index_ptr: *mut u32,
) -> Option<u32> {
    let mut table = STATIC_TLS.lock().unwrap_or_else(|e| e.into_inner());
    let slot = if !is_dll {
        0
    } else {
        (1..MAX_STATIC_TLS_SLOTS).find(|&i| table[i].is_none())?
    };
    table[slot] = Some(StaticTlsTemplate {
        slot: slot as u32,
        raw_data,
        zero_fill,
    });
    if !index_ptr.is_null() {
        // SAFETY: pointer lies inside writable image data.
        unsafe { index_ptr.write_unaligned(slot as u32) };
    }
    Some(slot as u32)
}

/// Per-thread state holding the leaked/thread-owned TEB, TLS blocks, and 2 MiB altstack.
struct ThreadContext {
    teb: *mut GuestTeb,
    tls_blocks: Vec<*mut u8>,
    alt_stack: *mut c_void,
    alt_stack_len: usize,
}

impl Drop for ThreadContext {
    fn drop(&mut self) {
        for block in self.tls_blocks.drain(..) {
            if !block.is_null() {
                // SAFETY: allocated with libc::calloc in `populate_static_tls`.
                unsafe { libc::free(block.cast()) };
            }
        }
        if !self.teb.is_null() {
            // SAFETY: allocated with `mmap` in `init_guest_thread`.
            unsafe { libc::munmap(self.teb.cast(), size_of::<GuestTeb>()) };
        }
        if !self.alt_stack.is_null() {
            let disable = libc::stack_t {
                ss_sp: null_mut(),
                ss_flags: libc::SS_DISABLE,
                ss_size: 0,
            };
            // SAFETY: disabling altstack before unmapping on thread exit.
            unsafe {
                libc::sigaltstack(&disable, null_mut());
                libc::munmap(self.alt_stack, self.alt_stack_len);
            }
        }
    }
}

thread_local! {
    static THREAD_CTX: Cell<Option<Box<ThreadContext>>> = const { Cell::new(None) };
    static CURRENT_TEB: Cell<*mut GuestTeb> = const { Cell::new(null_mut()) };
    static LAST_ERROR_FALLBACK: Cell<u32> = const { Cell::new(0) };
}

static INSTALLED_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Installs a dedicated 2 MiB `sigaltstack` on the current thread so signal
/// handlers never overflow the thread's execution stack.
pub fn ensure_alt_stack() -> (*mut c_void, usize) {
    // SAFETY: anonymous private RW mapping for alternate signal stack.
    let ptr = unsafe {
        libc::mmap(
            null_mut(),
            ALT_STACK_BYTES,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return (null_mut(), 0);
    }
    let ss = libc::stack_t {
        ss_sp: ptr,
        ss_flags: 0,
        ss_size: ALT_STACK_BYTES,
    };
    // SAFETY: valid mmap region of ALT_STACK_BYTES.
    if unsafe { libc::sigaltstack(&ss, null_mut()) } != 0 {
        unsafe { libc::munmap(ptr, ALT_STACK_BYTES) };
        return (null_mut(), 0);
    }
    (ptr, ALT_STACK_BYTES)
}

/// Queries the calling thread's native pthread stack bounds `(stack_base, stack_limit)`.
pub fn current_stack_bounds() -> (usize, usize) {
    // SAFETY: standard glibc pthread_getattr_np / pthread_attr_getstack query.
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) == 0 {
            let mut addr: *mut c_void = null_mut();
            let mut size: usize = 0;
            let ok = libc::pthread_attr_getstack(&attr, &mut addr, &mut size) == 0;
            libc::pthread_attr_destroy(&mut attr);
            if ok && !addr.is_null() && size > 0 {
                let limit = addr as usize;
                return (limit + size, limit);
            }
        }
    }
    let rsp: usize = 0;
    let approx = (&raw const rsp) as usize;
    (approx + (1 << 20), approx.saturating_sub(1 << 20))
}

/// Initializes Win64 TEB + PEB (`gs:` via `ARCH_SET_GS`), static TLS blocks,
/// and 2 MiB `sigaltstack` for the calling thread. Idempotent per thread.
pub fn init_guest_thread() -> *mut GuestTeb {
    if let Some(existing) = CURRENT_TEB.with(|c| {
        let p = c.get();
        (!p.is_null()).then_some(p)
    }) {
        refresh_static_tls(existing);
        return existing;
    }

    let (stack_base, stack_limit) = current_stack_bounds();
    let (alt_stack, alt_stack_len) = ensure_alt_stack();

    let teb_size = size_of::<GuestTeb>().next_multiple_of(4096);
    // SAFETY: anonymous zero-initialized page-aligned mapping for GuestTeb.
    let mem = unsafe {
        libc::mmap(
            null_mut(),
            teb_size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert!(mem != libc::MAP_FAILED, "mmap(GuestTeb) failed");
    let teb = mem.cast::<GuestTeb>();

    let pid = unsafe { libc::getpid() } as usize;
    let tid = unsafe { libc::syscall(libc::SYS_gettid) } as usize;

    // SAFETY: freshly mmap'd zeroed GuestTeb exclusively owned by this thread.
    unsafe {
        (*teb).exception_list = usize::MAX;
        (*teb).stack_base = stack_base;
        (*teb).stack_limit = stack_limit;
        (*teb).self_ptr = teb;
        (*teb).process_id = pid;
        (*teb).thread_id = tid;
        (*teb).tls_array = (*teb).static_tls_ptrs.as_mut_ptr();
        (*teb).peb = peb_ptr();
        (*teb).last_error = LAST_ERROR_FALLBACK.with(Cell::get);
    }

    let tls_blocks = populate_static_tls(teb);

    // SAFETY: sets ONLY `gs:` base for this thread; `fs:` (glibc TLS) is untouched.
    let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, teb as usize) };
    assert!(
        rc == 0,
        "arch_prctl(ARCH_SET_GS) failed: {}",
        std::io::Error::last_os_error()
    );

    CURRENT_TEB.with(|c| c.set(teb));
    THREAD_CTX.with(|c| {
        c.set(Some(Box::new(ThreadContext {
            teb,
            tls_blocks,
            alt_stack,
            alt_stack_len,
        })));
    });
    INSTALLED_THREADS.fetch_add(1, Ordering::Relaxed);
    teb
}

fn populate_static_tls(teb: *mut GuestTeb) -> Vec<*mut u8> {
    let table = STATIC_TLS.lock().unwrap_or_else(|e| e.into_inner());
    let mut blocks = Vec::new();
    for entry in table.iter().flatten() {
        let total = (entry.raw_data.len() + entry.zero_fill).max(64);
        // SAFETY: zero-initialized allocation for thread's static TLS block.
        let block = unsafe { libc::calloc(1, total) }.cast::<u8>();
        assert!(!block.is_null(), "calloc(static TLS) failed");
        if !entry.raw_data.is_empty() {
            // SAFETY: `total >= raw_data.len()`.
            unsafe {
                std::ptr::copy_nonoverlapping(entry.raw_data.as_ptr(), block, entry.raw_data.len())
            };
        }
        // SAFETY: `entry.slot < MAX_STATIC_TLS_SLOTS`.
        unsafe { (*teb).static_tls_ptrs[entry.slot as usize] = block };
        blocks.push(block);
    }
    blocks
}

/// Allocates any static TLS blocks for DLLs mapped after this thread started.
fn refresh_static_tls(teb: *mut GuestTeb) {
    let table = STATIC_TLS.lock().unwrap_or_else(|e| e.into_inner());
    let mut added = Vec::new();
    for entry in table.iter().flatten() {
        // SAFETY: `teb` belongs to the current thread.
        let existing = unsafe { (*teb).static_tls_ptrs[entry.slot as usize] };
        if existing.is_null() {
            let total = (entry.raw_data.len() + entry.zero_fill).max(64);
            // SAFETY: zero-initialized allocation for newly registered module TLS.
            let block = unsafe { libc::calloc(1, total) }.cast::<u8>();
            if !block.is_null() {
                if !entry.raw_data.is_empty() {
                    // SAFETY: `total >= raw_data.len()`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            entry.raw_data.as_ptr(),
                            block,
                            entry.raw_data.len(),
                        )
                    };
                }
                // SAFETY: `teb` belongs to the current thread.
                unsafe { (*teb).static_tls_ptrs[entry.slot as usize] = block };
                added.push(block);
            }
        }
    }
    if !added.is_empty() {
        THREAD_CTX.with(|c| {
            if let Some(mut ctx) = c.take() {
                ctx.tls_blocks.extend(added);
                c.set(Some(ctx));
            }
        });
    }
}

/// Returns the calling thread's `GuestTeb`, initializing it lazily if needed.
pub fn current_teb() -> *mut GuestTeb {
    CURRENT_TEB.with(|c| {
        let p = c.get();
        if p.is_null() {
            init_guest_thread()
        } else {
            p
        }
    })
}

/// Win32 `GetLastError()` backed by `gs:[0x68]` when TEB is installed.
pub fn get_last_error() -> u32 {
    CURRENT_TEB.with(|c| {
        let p = c.get();
        if p.is_null() {
            LAST_ERROR_FALLBACK.with(Cell::get)
        } else {
            // SAFETY: `p` is this thread's GuestTeb.
            unsafe { (*p).last_error }
        }
    })
}

/// Win32 `SetLastError()` updating `gs:[0x68]` and thread-local mirror.
pub fn set_last_error(code: u32) {
    LAST_ERROR_FALLBACK.with(|c| c.set(code));
    CURRENT_TEB.with(|c| {
        let p = c.get();
        if !p.is_null() {
            // SAFETY: `p` is this thread's GuestTeb.
            unsafe { (*p).last_error = code };
        }
    });
}
