//! Native Linux signal dispatcher (`SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE`/`SIGTRAP`)
//! running on a dedicated 2 MiB `sigaltstack` (`SA_SIGINFO | SA_ONSTACK`).
//!
//! Dispatch priority (strictly async-signal-safe in priorities 0..2):
//! 0. `plaincopy` read-fault recovery (`victory-gpu/src/plaincopy.rs`)
//! 1. GPU write-watch (`victory-gpu/src/watch.rs`)
//! 2. Zen 2 console-only instruction emulation (`SIGILL`: `clzero`, `monitorx`,
//!    `mwaitx`, `clwb`, `rdpru`, `rdpid`, SSE4a `extrq`/`insertq`)
//! 3. Guest SEH `.pdata` (`RUNTIME_FUNCTION`) lookup + crash logging to `crashes.log`.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};

#[path = "console_insn_decode.rs"]
pub mod console_insn_decode;

use console_insn_decode::ConsoleOnly;

/// Priority slots in the Linux fault handler chain.
pub const FAULT_PRIO_PLAINCOPY: usize = 0;
pub const FAULT_PRIO_WATCH: usize = 1;
pub const FAULT_PRIO_CUSTOM: usize = 2;
const MAX_HANDLERS: usize = 4;

/// Signature of a registered async-signal-safe fault handler.
/// Returns `true` if the signal was handled and execution should resume at `uc`'s RIP.
pub type FaultHandler =
    unsafe fn(sig: libc::c_int, info: *const libc::siginfo_t, uc: *mut libc::ucontext_t) -> bool;

static HANDLERS: [AtomicUsize; MAX_HANDLERS] = [const { AtomicUsize::new(0) }; MAX_HANDLERS];

/// Registers an async-signal-safe fault handler at `priority` (0 = highest) and
/// ensures the process-wide `sigaction` dispatcher is installed.
pub fn register_fault_handler(priority: usize, handler: FaultHandler) {
    assert!(priority < MAX_HANDLERS, "invalid fault handler priority");
    HANDLERS[priority].store(handler as *const () as usize, Ordering::Release);
    install_signal_handlers();
}

/// One PE64 `.pdata` entry (`IMAGE_RUNTIME_FUNCTION_ENTRY`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RuntimeFunction {
    pub begin_address: u32,
    pub end_address: u32,
    pub unwind_data: u32,
}

#[derive(Debug, Clone)]
struct MappedImageRecord {
    name: String,
    base: usize,
    size: usize,
    pdata_rva: u32,
    pdata_size: u32,
}

static MAPPED_IMAGES: Mutex<Vec<MappedImageRecord>> = Mutex::new(Vec::new());

pub fn register_mapped_image(
    name: String,
    base: usize,
    size: usize,
    pdata_rva: u32,
    pdata_size: u32,
) {
    let mut imgs = MAPPED_IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    imgs.retain(|r| r.base != base);
    imgs.push(MappedImageRecord {
        name,
        base,
        size,
        pdata_rva,
        pdata_size,
    });
}

pub fn unregister_mapped_image(base: usize) {
    let mut imgs = MAPPED_IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    imgs.retain(|r| r.base != base);
}

/// Looks up the `.pdata` `RUNTIME_FUNCTION` covering `rip`, returning `(image_base, entry)`.
pub fn lookup_runtime_function(rip: usize) -> Option<(usize, RuntimeFunction)> {
    let imgs = MAPPED_IMAGES.try_lock().ok()?;
    let img = imgs
        .iter()
        .find(|r| rip >= r.base && rip < r.base.saturating_add(r.size))?;
    if img.pdata_rva == 0 || img.pdata_size < size_of::<RuntimeFunction>() as u32 {
        return None;
    }
    let rel = u32::try_from(rip - img.base).ok()?;
    let count = img.pdata_size as usize / size_of::<RuntimeFunction>();
    let table_ptr = (img.base + img.pdata_rva as usize) as *const RuntimeFunction;
    // SAFETY: `.pdata` lies within the mapped image.
    let entries = unsafe { std::slice::from_raw_parts(table_ptr, count) };
    let idx = entries
        .binary_search_by(|e| {
            if rel < e.begin_address {
                std::cmp::Ordering::Greater
            } else if rel >= e.end_address {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .ok()?;
    Some((img.base, entries[idx]))
}

/// Describes an address as `image+rva` if inside a mapped title PE image.
pub fn locate(addr: usize) -> String {
    if let Ok(imgs) = MAPPED_IMAGES.try_lock()
        && let Some(img) = imgs
            .iter()
            .find(|r| addr >= r.base && addr < r.base.saturating_add(r.size))
    {
        return format!("{}+{:#x}", img.name, addr - img.base);
    }
    format!("{addr:#x}")
}

// Crash logging and title debug output ring (matches `crash.rs` API).

static LOG: OnceLock<PathBuf> = OnceLock::new();
static SAID: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
const SAID_LINES: usize = 8;

/// Fixed-size zero-allocation ring buffer of recent loader/HLE trace events
/// dumped on fatal signals so crashes always show the exact preceding calls.
const TRACE_SLOTS: usize = 24;
const TRACE_LINE_LEN: usize = 128;

struct TraceRing {
    slots: [[u8; TRACE_LINE_LEN]; TRACE_SLOTS],
    lens: [u8; TRACE_SLOTS],
    head: usize,
    count: usize,
}

impl TraceRing {
    const fn new() -> Self {
        Self {
            slots: [[0u8; TRACE_LINE_LEN]; TRACE_SLOTS],
            lens: [0u8; TRACE_SLOTS],
            head: 0,
            count: 0,
        }
    }
}

static TRACE_RING: Mutex<TraceRing> = Mutex::new(TraceRing::new());

/// Records a short diagnostic line (e.g. `LoadLibrary`, `GetProcAddress`,
/// `unimplemented_import`) into the crash trace ring buffer.
pub fn record_trace_event(msg: &str) {
    let Ok(mut ring) = TRACE_RING.try_lock() else {
        return;
    };
    let idx = ring.head % TRACE_SLOTS;
    let bytes = msg.as_bytes();
    let n = bytes.len().min(TRACE_LINE_LEN);
    ring.slots[idx][..n].copy_from_slice(&bytes[..n]);
    ring.lens[idx] = n as u8;
    ring.head = ring.head.wrapping_add(1);
    if ring.count < TRACE_SLOTS {
        ring.count += 1;
    }
}

#[cfg(feature = "diagnostics")]
static SAVE: OnceLock<Vec<(usize, usize, PathBuf)>> = OnceLock::new();

#[cfg(feature = "diagnostics")]
pub fn save_on_crash(ranges: Vec<(usize, usize, PathBuf)>) {
    let _ = SAVE.set(ranges);
}

pub fn log_crashes_to(file: PathBuf) {
    if LOG.set(file).is_ok() {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            prev(info);
            append_to_log(&format!(
                "VIctory: panic on thread {:?}: {info}\n{}",
                std::thread::current().name().unwrap_or("?"),
                title_output()
            ));
        }));
    }
}

pub fn log_crash(text: &str) {
    let text = format!("{text}\n{}", title_output());
    eprint!("{text}");
    append_to_log(&text);
}

pub fn note_title_output(line: &str) {
    if line.is_empty() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() == SAID_LINES {
        said.pop_front();
    }
    said.push_back(line.to_owned());
}

fn title_output() -> String {
    let Ok(said) = SAID.try_lock() else {
        return String::new();
    };
    said.iter().map(|l| format!("  title said: {l}\n")).collect()
}

fn append_to_log(text: &str) {
    use std::io::Write;
    let Some(file) = LOG.get() else { return };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
    {
        let _ = write!(f, "unix time {now}, process {}\n{text}\n", std::process::id());
    }
}

/// Installs the Linux signal dispatcher for title execution.
pub fn report_crashes() {
    install_signal_handlers();
}

/// Placeholder for parity with `victory-loader::report_unhandled`.
pub unsafe fn report_unhandled(rip: usize, fault_addr: usize, code: u32) {
    let loc = locate(rip);
    log_crash(&format!(
        "VIctory: unhandled exception {code:#x} at {loc} (addr={fault_addr:#x})"
    ));
}

// Zen 2 console-only instruction emulation on Linux `ucontext_t`.

static EMULATED_INSNS: AtomicU64 = AtomicU64::new(0);

pub fn emulated_console_insns() -> u64 {
    EMULATED_INSNS.load(Ordering::Relaxed)
}

/// Maps Windows `CONTEXT` GPR index (0..16: rax, rcx, rdx, rbx, rsp, rbp, rsi,
/// rdi, r8..r15) to Linux `gregset_t` index.
#[inline]
const fn win_reg_to_linux_greg(reg: u8) -> usize {
    match reg {
        0 => libc::REG_RAX as usize,
        1 => libc::REG_RCX as usize,
        2 => libc::REG_RDX as usize,
        3 => libc::REG_RBX as usize,
        4 => libc::REG_RSP as usize,
        5 => libc::REG_RBP as usize,
        6 => libc::REG_RSI as usize,
        7 => libc::REG_RDI as usize,
        8 => libc::REG_R8 as usize,
        9 => libc::REG_R9 as usize,
        10 => libc::REG_R10 as usize,
        11 => libc::REG_R11 as usize,
        12 => libc::REG_R12 as usize,
        13 => libc::REG_R13 as usize,
        14 => libc::REG_R14 as usize,
        15 => libc::REG_R15 as usize,
        _ => libc::REG_RAX as usize,
    }
}

/// EFLAGS bits updated by `cmp a, b` (CF, PF, AF, ZF, SF, OF).
const CMP_FLAGS: i64 = 0x8D5;

#[inline]
fn cmp_flags_u64(a: u64, b: u64) -> i64 {
    let (res, borrow) = a.overflowing_sub(b);
    let (_, signed_ovf) = (a as i64).overflowing_sub(b as i64);
    let mut f = 0i64;
    if borrow {
        f |= 0x001; // CF
    }
    if (res as u8).count_ones() % 2 == 0 {
        f |= 0x004; // PF
    }
    if (a & 0xF) < (b & 0xF) {
        f |= 0x010; // AF
    }
    if res == 0 {
        f |= 0x040; // ZF
    }
    if (res as i64) < 0 {
        f |= 0x080; // SF
    }
    if signed_ovf {
        f |= 0x800; // OF
    }
    f
}

/// Emulates Zen 2 console-only instructions (`clzero`, `monitorx`, `mwaitx`,
/// `clwb`, `rdpru`, `rdpid`, SSE4a `extrq`/`insertq`) directly on `ucontext_t`.
/// Strictly async-signal-safe (no heap allocation, no locks).
unsafe fn emulate_console_insn_linux(uc: *mut libc::ucontext_t) -> bool {
    // SAFETY: kernel passes a valid ucontext_t for the faulting thread.
    let gregs = unsafe { &mut (*uc).uc_mcontext.gregs };
    let rip = gregs[libc::REG_RIP as usize] as usize;
    if rip < 0x1000 {
        return false;
    }

    // Read only up to the end of the faulting page so we never fault on an unmapped next page.
    let page_room = 0x1000 - (rip & 0xFFF);
    let mut bytes = [0u8; 32];
    let n = page_room.min(bytes.len());
    // SAFETY: CPU just fetched the instruction at `rip`.
    unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), n) };

    let Some((insn, len)) = console_insn_decode::decode(&bytes[..n]) else {
        return false;
    };

    match insn {
        ConsoleOnly::Ud2 => return false,
        ConsoleOnly::Clwb | ConsoleOnly::Monitorx => {}
        ConsoleOnly::Mwaitx => {
            // SAFETY: sched_yield is async-signal-safe.
            unsafe { libc::sched_yield() };
        }
        ConsoleOnly::Clzero => {
            let line = (gregs[libc::REG_RAX as usize] as usize) & !63;
            if line < 0x1000 {
                return false;
            }
            // SAFETY: guest passed a valid writable cache-line address in rax.
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, 64) };
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            let mut ptr = (gregs[libc::REG_RAX as usize] as usize) & !63;
            let end = gregs[win_reg_to_linux_greg(end_reg)] as usize;
            if ptr < 0x1000 {
                return false;
            }
            if ptr < end && end - ptr <= (64 << 20) {
                let total = (end - ptr).next_multiple_of(64);
                // SAFETY: contiguous zeroing loop requested by guest.
                unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, total) };
                ptr = ptr.wrapping_add(total);
            } else {
                // SAFETY: single line step.
                unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, 64) };
                ptr = ptr.wrapping_add(64);
            }
            gregs[libc::REG_RAX as usize] = ptr as i64;
            gregs[libc::REG_EFL as usize] =
                (gregs[libc::REG_EFL as usize] & !CMP_FLAGS) | cmp_flags_u64(ptr as u64, end as u64);
        }
        ConsoleOnly::ClzeroStep { ptr_reg, end_reg } => {
            let line = (gregs[libc::REG_RAX as usize] as usize) & !63;
            if line < 0x1000 {
                return false;
            }
            // Zero the current line; if preceding 7 bytes match the 15-byte loop, finish the loop.
            // SAFETY: guest passed writable cache-line address in rax.
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, 64) };
            let ptr_idx = win_reg_to_linux_greg(ptr_reg);
            let end_idx = win_reg_to_linux_greg(end_reg);
            let cur_ptr = gregs[ptr_idx] as usize;
            let end = gregs[end_idx] as usize;
            if (rip & 0xFFF) >= 7 && cur_ptr < end && end - cur_ptr <= (64 << 20) {
                let mut before = [0u8; 7];
                // SAFETY: inside the same executable page.
                unsafe {
                    std::ptr::copy_nonoverlapping((rip - 7) as *const u8, before.as_mut_ptr(), 7)
                };
                if console_insn_decode::loop15_head(&before, ptr_reg) && cur_ptr == line + 64 {
                    let rem = (end - cur_ptr).next_multiple_of(64);
                    // SAFETY: contiguous remainder of the zeroing loop.
                    unsafe { std::ptr::write_bytes(cur_ptr as *mut u8, 0, rem) };
                    let final_ptr = cur_ptr.wrapping_add(rem);
                    gregs[libc::REG_RAX as usize] = final_ptr.wrapping_sub(64) as i64;
                    gregs[ptr_idx] = final_ptr as i64;
                }
            }
        }
        ConsoleOnly::Rdpru => {
            let tsc = unsafe { core::arch::x86_64::_rdtsc() };
            gregs[libc::REG_RAX as usize] = (tsc & 0xFFFF_FFFF) as i64;
            gregs[libc::REG_RDX as usize] = (tsc >> 32) as i64;
        }
        ConsoleOnly::Rdpid(reg) => {
            let cpu = unsafe { libc::sched_getcpu() }.max(0) as i64;
            gregs[win_reg_to_linux_greg(reg)] = cpu;
        }
        ConsoleOnly::Extrq {
            dst,
            src,
            len: flen,
            idx,
        } => {
            // SAFETY: `uc_mcontext.fpregs` holds the 16 XMM registers (`_xmm`).
            let fpregs = unsafe { (*uc).uc_mcontext.fpregs };
            if fpregs.is_null() {
                return false;
            }
            let xmm = unsafe { &mut (*fpregs)._xmm };
            let read_lo = |r: u8| -> u64 {
                let e = xmm[usize::from(r & 15)].element;
                u64::from(e[0]) | (u64::from(e[1]) << 32)
            };
            let (real_len, real_idx) = match src {
                Some(s) => {
                    let ctrl = read_lo(s);
                    ((ctrl & 0x3F) as u8, ((ctrl >> 8) & 0x3F) as u8)
                }
                None => (flen, idx),
            };
            let res = console_insn_decode::extrq(read_lo(dst), real_len, real_idx);
            xmm[usize::from(dst & 15)].element = [res as u32, (res >> 32) as u32, 0, 0];
        }
        ConsoleOnly::Insertq {
            dst,
            src,
            reg,
            len: flen,
            idx,
        } => {
            // SAFETY: `uc_mcontext.fpregs` holds the 16 XMM registers (`_xmm`).
            let fpregs = unsafe { (*uc).uc_mcontext.fpregs };
            if fpregs.is_null() {
                return false;
            }
            let xmm = unsafe { &mut (*fpregs)._xmm };
            let read_pair = |r: u8| -> (u64, u64) {
                let e = xmm[usize::from(r & 15)].element;
                (
                    u64::from(e[0]) | (u64::from(e[1]) << 32),
                    u64::from(e[2]) | (u64::from(e[3]) << 32),
                )
            };
            let (dst_lo, dst_hi) = read_pair(dst);
            let (src_lo, src_hi) = read_pair(src);
            let (real_len, real_idx) = if reg {
                ((src_hi & 0x3F) as u8, ((src_hi >> 8) & 0x3F) as u8)
            } else {
                (flen, idx)
            };
            let res = console_insn_decode::insertq(dst_lo, src_lo, real_len, real_idx);
            xmm[usize::from(dst & 15)].element = [
                res as u32,
                (res >> 32) as u32,
                dst_hi as u32,
                (dst_hi >> 32) as u32,
            ];
        }
    }

    gregs[libc::REG_RIP as usize] = (rip + len) as i64;
    EMULATED_INSNS.fetch_add(1, Ordering::Relaxed);
    true
}

struct StaticSignalBuf(UnsafeCell<[u8; 8192]>);
// SAFETY: guarded by `FATAL_BUF_LOCK` / `USR1_BUF_LOCK` atomic locks before any access.
unsafe impl Sync for StaticSignalBuf {}

static FATAL_BUF_LOCK: AtomicBool = AtomicBool::new(false);
static FATAL_BUF: StaticSignalBuf = StaticSignalBuf(UnsafeCell::new([0u8; 8192]));
static USR1_BUF_LOCK: AtomicBool = AtomicBool::new(false);
static USR1_BUF: StaticSignalBuf = StaticSignalBuf(UnsafeCell::new([0u8; 8192]));

/// Cold fatal-signal handler kept strictly out-of-line so `signal_trampoline`'s
/// hot path (write-watch / plaincopy / Zen 2 insn emulation) uses a tiny stack
/// frame (< 256 bytes) that never overflows even a default 8 KiB `sigaltstack`.
#[cold]
#[inline(never)]
unsafe fn handle_fatal_signal_cold(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uc: *mut libc::ucontext_t,
) -> ! {
    if FATAL_BUF_LOCK
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        // SAFETY: exclusive ownership via `FATAL_BUF_LOCK`; `write(2, ...)` is async-signal-safe.
        let buf = unsafe { &mut *FATAL_BUF.0.get() };
        let msg = format_fatal_forensic(buf, sig, info, uc);
        unsafe {
            libc::write(libc::STDERR_FILENO, msg.as_ptr().cast(), msg.len());
        }
        FATAL_BUF_LOCK.store(false, Ordering::Release);
    } else {
        let fallback = b"\nVIctory(linux): concurrent fatal signal\n";
        unsafe {
            libc::write(
                libc::STDERR_FILENO,
                fallback.as_ptr().cast(),
                fallback.len(),
            );
        }
    }
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
        libc::_exit(128 + (sig & 0x7F));
    }
}

unsafe extern "C" fn signal_trampoline(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    ucontext: *mut libc::c_void,
) {
    let uc = ucontext.cast::<libc::ucontext_t>();

    // 1. Registered async-signal-safe fast handlers (plaincopy, watch, custom).
    for slot in &HANDLERS {
        let addr = slot.load(Ordering::Acquire);
        if addr != 0 {
            // SAFETY: registered via `register_fault_handler` with `FaultHandler` signature.
            let f: FaultHandler = unsafe { std::mem::transmute(addr) };
            if unsafe { f(sig, info, uc) } {
                return;
            }
        }
    }

    // 2. Zen 2 console-only instructions (`SIGILL`).
    if sig == libc::SIGILL && !uc.is_null() && unsafe { emulate_console_insn_linux(uc) } {
        return;
    }

    // 3. Unhandled fatal fault (out-of-line so hot path keeps tiny altstack frame).
    unsafe { handle_fatal_signal_cold(sig, info, uc) };
}

/// Safely reads up to `out.len()` bytes from this process's address space via
/// `process_vm_readv` (raw syscall, async-signal-safe, never double-faults).
fn safe_read_self(addr: usize, out: &mut [u8]) -> usize {
    if addr < 0x1000 || out.is_empty() {
        return 0;
    }
    let local = libc::iovec {
        iov_base: out.as_mut_ptr().cast(),
        iov_len: out.len(),
    };
    let remote = libc::iovec {
        iov_base: addr as *mut libc::c_void,
        iov_len: out.len(),
    };
    // SAFETY: valid iovecs targeting our own PID; kernel returns -1/EFAULT if unmapped.
    let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    if n > 0 { n as usize } else { 0 }
}

fn write_addr_loc(w: &mut std::io::Cursor<&mut [u8]>, addr: usize) {
    use std::io::Write;
    if let Ok(imgs) = MAPPED_IMAGES.try_lock()
        && let Some(img) = imgs
            .iter()
            .find(|r| addr >= r.base && addr < r.base.saturating_add(r.size))
    {
        let _ = write!(w, "{}+{:#x}", img.name, addr - img.base);
        return;
    }
    // Resolve host ELF binaries / shared libraries via dladdr so host PCs never show `<unmapped>`.
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    if addr >= 0x1000 && unsafe { libc::dladdr(addr as *const libc::c_void, &mut info) } != 0 {
        let fname = if !info.dli_fname.is_null() {
            unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }
                .to_str()
                .ok()
                .and_then(|s| s.rsplit('/').next())
                .unwrap_or("host")
        } else {
            "host"
        };
        let fbase = info.dli_fbase as usize;
        let off = addr.saturating_sub(fbase);
        if !info.dli_sname.is_null()
            && let Ok(sname) = unsafe { std::ffi::CStr::from_ptr(info.dli_sname) }.to_str()
        {
            let soff = addr.saturating_sub(info.dli_saddr as usize);
            let _ = write!(w, "{fname}!{sname}+{soff:#x} (base+{off:#x})");
        } else {
            let _ = write!(w, "{fname}+{off:#x}");
        }
        return;
    }
    let _ = write!(w, "<unmapped>");
}

fn format_fatal_forensic<'a>(
    buf: &'a mut [u8],
    sig: i32,
    info: *const libc::siginfo_t,
    uc: *const libc::ucontext_t,
) -> &'a [u8] {
    use std::io::Write;
    let mut w = std::io::Cursor::new(buf);
    let tid = unsafe { libc::syscall(libc::SYS_gettid) };
    let (si_code, fault_addr) = if !info.is_null() {
        // SAFETY: kernel-provided siginfo_t.
        unsafe { ((*info).si_code, (*info).si_addr() as usize) }
    } else {
        (0, 0)
    };
    if uc.is_null() {
        let _ = writeln!(
            w,
            "\nVIctory(linux): fatal signal {sig} si_code={si_code} addr={fault_addr:#x} tid={tid} (null ucontext)"
        );
        let len = w.position() as usize;
        return &w.into_inner()[..len];
    }
    // SAFETY: kernel-provided ucontext_t.
    let g = unsafe { &(*uc).uc_mcontext.gregs };
    let reg = |idx: libc::c_int| g[idx as usize] as u64;
    let rip = reg(libc::REG_RIP) as usize;
    let rsp = reg(libc::REG_RSP) as usize;
    let err = reg(libc::REG_ERR);
    let trap = reg(libc::REG_TRAPNO);
    let efl = reg(libc::REG_EFL);

    let mut comm = [0u8; 16];
    // SAFETY: PR_GET_NAME writes up to 16 NUL-terminated bytes and is async-signal-safe.
    unsafe { libc::prctl(libc::PR_GET_NAME, comm.as_mut_ptr(), 0, 0, 0) };
    let comm_len = comm.iter().position(|&b| b == 0).unwrap_or(comm.len());
    let comm_str = std::str::from_utf8(&comm[..comm_len]).unwrap_or("?");

    let _ = write!(
        w,
        "\n==================== VIctory(linux) FATAL SIGNAL ====================\n"
    );
    let _ = write!(
        w,
        "sig={sig} si_code={si_code} tid={tid} comm={comm_str} err={err:#x} trap={trap} efl={efl:#x} addr={fault_addr:#018x}\n"
    );
    let _ = write!(w, "rip={rip:#018x} (");
    write_addr_loc(&mut w, rip);
    let _ = writeln!(w, ")");
    let _ = writeln!(
        w,
        "rax={:#018x} rbx={:#018x} rcx={:#018x} rdx={:#018x}",
        reg(libc::REG_RAX),
        reg(libc::REG_RBX),
        reg(libc::REG_RCX),
        reg(libc::REG_RDX)
    );
    let _ = writeln!(
        w,
        "rsi={:#018x} rdi={:#018x} rbp={:#018x} rsp={:#018x}",
        reg(libc::REG_RSI),
        reg(libc::REG_RDI),
        reg(libc::REG_RBP),
        reg(libc::REG_RSP)
    );
    let _ = writeln!(
        w,
        "r8 ={:#018x} r9 ={:#018x} r10={:#018x} r11={:#018x}",
        reg(libc::REG_R8),
        reg(libc::REG_R9),
        reg(libc::REG_R10),
        reg(libc::REG_R11)
    );
    let _ = writeln!(
        w,
        "r12={:#018x} r13={:#018x} r14={:#018x} r15={:#018x}",
        reg(libc::REG_R12),
        reg(libc::REG_R13),
        reg(libc::REG_R14),
        reg(libc::REG_R15)
    );

    // Dump 48 bytes before RIP and 32 bytes at RIP.
    let mut pre = [0u8; 48];
    let n_pre = if rip >= 0x1030 {
        safe_read_self(rip - 48, &mut pre)
    } else {
        0
    };
    if n_pre > 0 {
        let _ = write!(w, "code[rip-{n_pre}..rip]:");
        for &b in &pre[..n_pre] {
            let _ = write!(w, " {b:02x}");
        }
        let _ = writeln!(w);
    }
    let mut code = [0u8; 32];
    let n_code = safe_read_self(rip, &mut code);
    if n_code > 0 {
        let _ = write!(w, "code[rip..rip+{n_code}]:");
        for &b in &code[..n_code] {
            let _ = write!(w, " {b:02x}");
        }
        let _ = writeln!(w);
    }

    // Peek at pointer registers (rdx, rcx, rsi, rdi, rax) for ASCII strings / qwords.
    for (name, val) in [
        ("rax", reg(libc::REG_RAX) as usize),
        ("rcx", reg(libc::REG_RCX) as usize),
        ("rdx", reg(libc::REG_RDX) as usize),
        ("rsi", reg(libc::REG_RSI) as usize),
        ("rdi", reg(libc::REG_RDI) as usize),
    ] {
        let mut peek = [0u8; 48];
        let n = safe_read_self(val, &mut peek);
        if n >= 8 {
            let mut q0 = [0u8; 8];
            q0.copy_from_slice(&peek[..8]);
            let first_q = u64::from_le_bytes(q0);
            let _ = write!(w, "mem[{name}={val:#x}]: q0={first_q:#018x} ascii=\"");
            for &b in &peek[..n] {
                if b == 0 {
                    break;
                }
                let ch = if (0x20..0x7f).contains(&b) { b as char } else { '.' };
                let _ = write!(w, "{ch}");
            }
            let _ = writeln!(w, "\"");
        }
    }

    // Dump top 12 qwords on the stack (with module+RVA resolution for return addresses).
    let mut stack_raw = [0u8; 12 * 8];
    let n_stack = safe_read_self(rsp, &mut stack_raw);
    let qwords = n_stack / 8;
    if qwords > 0 {
        let _ = writeln!(w, "stack[rsp..+{:#x}]:", qwords * 8);
        for i in 0..qwords {
            let mut b = [0u8; 8];
            b.copy_from_slice(&stack_raw[i * 8..(i + 1) * 8]);
            let val = u64::from_le_bytes(b) as usize;
            let _ = write!(w, "  [rsp+{:#04x}] = {val:#018x}", i * 8);
            if let Ok(imgs) = MAPPED_IMAGES.try_lock()
                && let Some(img) = imgs
                    .iter()
                    .find(|r| val >= r.base && val < r.base.saturating_add(r.size))
            {
                let _ = write!(w, "  ({}+{:#x})", img.name, val - img.base);
            }
            let _ = writeln!(w);
        }
    }

    // Recent HLE / loader events.
    if let Ok(ring) = TRACE_RING.try_lock()
        && ring.count > 0
    {
        let _ = writeln!(w, "recent trace ({} events):", ring.count);
        let start = ring.head.wrapping_sub(ring.count);
        for i in 0..ring.count {
            let idx = start.wrapping_add(i) % TRACE_SLOTS;
            let n = ring.lens[idx] as usize;
            if let Ok(s) = std::str::from_utf8(&ring.slots[idx][..n]) {
                let _ = writeln!(w, "  {s}");
            }
        }
    }
    if let Ok(said) = SAID.try_lock()
        && !said.is_empty()
    {
        let _ = writeln!(w, "title output:");
        for line in said.iter() {
            let _ = writeln!(w, "  {line}");
        }
    }
    let _ = writeln!(
        w,
        "====================================================================="
    );
    let len = w.position() as usize;
    &w.into_inner()[..len]
}

#[cold]
#[inline(never)]
unsafe extern "C" fn usr1_dump_handler(
    _sig: libc::c_int,
    info: *mut libc::siginfo_t,
    ucontext: *mut libc::c_void,
) {
    if USR1_BUF_LOCK
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let uc = ucontext.cast::<libc::ucontext_t>();
    // SAFETY: exclusive ownership via `USR1_BUF_LOCK`; `write(2, ...)` is async-signal-safe.
    let buf = unsafe { &mut *USR1_BUF.0.get() };
    let msg = format_fatal_forensic(buf, libc::SIGUSR1, info, uc);
    unsafe {
        libc::write(libc::STDERR_FILENO, msg.as_ptr().cast(), msg.len());
    }
    USR1_BUF_LOCK.store(false, Ordering::Release);
}

static INSTALLED: Once = Once::new();

/// Installs `sigaction` with `SA_SIGINFO | SA_ONSTACK` for fault signals
/// (and `SIGUSR1` for non-destructive live thread stack inspection).
///
/// Re-checks `SIGSEGV`'s current `sa_sigaction` on every call so that shared
/// libraries loaded later (e.g., Vulkan drivers / Mesa / LLVM) that overwrite
/// `SIGSEGV` never disable `plaincopy` / `watch` / guest SEH recovery.
pub fn install_signal_handlers() {
    crate::linux_teb::ensure_alt_stack();
    let expected = signal_trampoline as *const () as usize;
    let already_ours = unsafe {
        let mut cur_segv: libc::sigaction = std::mem::zeroed();
        let mut cur_trap: libc::sigaction = std::mem::zeroed();
        libc::sigaction(libc::SIGSEGV, null_mut(), &mut cur_segv) == 0
            && cur_segv.sa_sigaction == expected
            && libc::sigaction(libc::SIGTRAP, null_mut(), &mut cur_trap) == 0
            && cur_trap.sa_sigaction == expected
    };
    if already_ours && INSTALLED.is_completed() {
        return;
    }
    for &sig in &[
        libc::SIGSEGV,
        libc::SIGBUS,
        libc::SIGILL,
        libc::SIGFPE,
        libc::SIGTRAP,
    ] {
        // SAFETY: valid sigaction struct pointing to `signal_trampoline`.
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = expected;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            libc::sigemptyset(&mut sa.sa_mask);
            let rc = libc::sigaction(sig, &sa, null_mut());
            if rc != 0 {
                tracing::error!(
                    sig,
                    error = %std::io::Error::last_os_error(),
                    "sigaction failed"
                );
            }
        }
    }
    INSTALLED.call_once(|| unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = usr1_dump_handler as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        let _ = libc::sigaction(libc::SIGUSR1, &sa, null_mut());
    });
}
