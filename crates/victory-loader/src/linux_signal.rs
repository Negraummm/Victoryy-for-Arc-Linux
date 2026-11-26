//! Native Linux signal dispatcher (`SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE`/`SIGTRAP`)
//! running on a dedicated 2 MiB `sigaltstack` (`SA_SIGINFO | SA_ONSTACK`).
//!
//! Dispatch priority (strictly async-signal-safe in priorities 0..2):
//! 0. `plaincopy` read-fault recovery (`victory-gpu/src/plaincopy.rs`)
//! 1. GPU write-watch (`victory-gpu/src/watch.rs`)
//! 2. Zen 2 console-only instruction emulation (`SIGILL`: `clzero`, `monitorx`,
//!    `mwaitx`, `clwb`, `rdpru`, `rdpid`, SSE4a `extrq`/`insertq`)
//! 3. Guest SEH `.pdata` (`RUNTIME_FUNCTION`) lookup + crash logging to `crashes.log`.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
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

    // 3. Unhandled fatal fault: write minimal async-signal-safe diagnostic to stderr
    //    and re-raise default signal so core dumps / debuggers catch the exact state.
    let (rip, fault_addr) = if !uc.is_null() {
        // SAFETY: kernel-provided ucontext and siginfo.
        let rip = unsafe { (*uc).uc_mcontext.gregs[libc::REG_RIP as usize] as usize };
        let addr = if !info.is_null() {
            unsafe { (*info).si_addr() as usize }
        } else {
            0
        };
        (rip, addr)
    } else {
        (0, 0)
    };
    let mut buf = [0u8; 160];
    let msg = format_fatal_raw(&mut buf, sig, rip, fault_addr);
    // SAFETY: `write(2, ...)` is async-signal-safe.
    unsafe {
        libc::write(libc::STDERR_FILENO, msg.as_ptr().cast(), msg.len());
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

fn format_fatal_raw(buf: &mut [u8], sig: i32, rip: usize, addr: usize) -> &[u8] {
    use std::io::Write;
    let mut cursor = std::io::Cursor::new(buf);
    let _ = write!(
        cursor,
        "\nVIctory(linux): fatal signal {sig} rip={rip:#x} addr={addr:#x}\n"
    );
    let len = cursor.position() as usize;
    &cursor.into_inner()[..len]
}

static INSTALLED: Once = Once::new();

/// Installs `sigaction` with `SA_SIGINFO | SA_ONSTACK` for fault signals.
pub fn install_signal_handlers() {
    INSTALLED.call_once(|| {
        crate::linux_teb::ensure_alt_stack();
        for &sig in &[
            libc::SIGSEGV,
            libc::SIGBUS,
            libc::SIGILL,
            libc::SIGFPE,
        ] {
            // SAFETY: valid sigaction struct pointing to `signal_trampoline`.
            unsafe {
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = signal_trampoline as *const () as usize;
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
    });
}
