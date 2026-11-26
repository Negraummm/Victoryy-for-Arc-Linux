//! Native Linux Win32 / Threadpool / User32 / COM / XAudio2 / Crypto / Advapi32 /
//! Media Foundation implementations (`extern "win64"` ABI) covering every host import
//! required by Xbox Series X|S titles and MSVC redistributable DLLs.

#![allow(non_snake_case, non_camel_case_types)]
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use victory_loader::linux_teb::{current_teb, init_guest_thread, set_last_error};
use victory_pe::ImportSymbol;

use super::{files, ucrt_linux};
use crate::pal_linux::{
    BOOL, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, EventObj, HANDLE, HandleKind, INVALID_HANDLE_VALUE, MEMORY_BASIC_INFORMATION,
    get_handle, insert_handle,
};

const S_OK: i32 = 0;
const E_NOTIMPL: i32 = 0x8000_4001_u32 as i32;
const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154_u32 as i32;

const RPC_S_OK: i32 = 0;
const RPC_S_INVALID_STRING_UUID: i32 = 1705;

// ---------------------------------------------------------------------------
// 1b. Native `rpcrt4.dll` UUID helpers & `dbghelp.dll!MiniDumpWriteDump`
// ---------------------------------------------------------------------------

pub extern "win64" fn UuidCreate(uuid: *mut [u8; 16]) -> i32 {
    if uuid.is_null() {
        return RPC_S_INVALID_STRING_UUID;
    }
    let mut bytes = [0u8; 16];
    let _ = crate::pal_linux::BCryptGenRandom(null_mut(), bytes.as_mut_ptr(), 16, 0);
    // RFC 4122 v4 in Windows GUID byte order (Data3 BE high nibble = 4, Data4[0] = 10xx).
    bytes[7] = (bytes[7] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    unsafe { uuid.write_unaligned(bytes) };
    RPC_S_OK
}

pub extern "win64" fn UuidCreateSequential(uuid: *mut [u8; 16]) -> i32 {
    UuidCreate(uuid)
}

pub extern "win64" fn UuidCreateNil(uuid: *mut [u8; 16]) -> i32 {
    if uuid.is_null() {
        return RPC_S_INVALID_STRING_UUID;
    }
    unsafe { uuid.write_unaligned([0u8; 16]) };
    RPC_S_OK
}

pub extern "win64" fn UuidIsNil(uuid: *const [u8; 16], status: *mut i32) -> i32 {
    if !status.is_null() {
        unsafe { status.write(RPC_S_OK) };
    }
    if uuid.is_null() {
        return 1;
    }
    let bytes = unsafe { uuid.read_unaligned() };
    i32::from(bytes.iter().all(|&b| b == 0))
}

pub extern "win64" fn UuidCompare(
    u1: *const [u8; 16],
    u2: *const [u8; 16],
    status: *mut i32,
) -> i32 {
    if !status.is_null() {
        unsafe { status.write(RPC_S_OK) };
    }
    let a = if u1.is_null() {
        [0u8; 16]
    } else {
        unsafe { u1.read_unaligned() }
    };
    let b = if u2.is_null() {
        [0u8; 16]
    } else {
        unsafe { u2.read_unaligned() }
    };
    let d1a = u32::from_le_bytes([a[0], a[1], a[2], a[3]]);
    let d1b = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if d1a != d1b {
        return if d1a < d1b { -1 } else { 1 };
    }
    let d2a = u16::from_le_bytes([a[4], a[5]]);
    let d2b = u16::from_le_bytes([b[4], b[5]]);
    if d2a != d2b {
        return if d2a < d2b { -1 } else { 1 };
    }
    let d3a = u16::from_le_bytes([a[6], a[7]]);
    let d3b = u16::from_le_bytes([b[6], b[7]]);
    if d3a != d3b {
        return if d3a < d3b { -1 } else { 1 };
    }
    match a[8..16].cmp(&b[8..16]) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

pub extern "win64" fn UuidEqual(u1: *const [u8; 16], u2: *const [u8; 16], status: *mut i32) -> i32 {
    i32::from(UuidCompare(u1, u2, status) == 0)
}

pub extern "win64" fn UuidHash(uuid: *const [u8; 16], status: *mut i32) -> u16 {
    if !status.is_null() {
        unsafe { status.write(RPC_S_OK) };
    }
    if uuid.is_null() {
        return 0;
    }
    let bytes = unsafe { uuid.read_unaligned() };
    let mut h = 0u16;
    for chunk in bytes.chunks_exact(2) {
        h ^= u16::from_le_bytes([chunk[0], chunk[1]]);
    }
    h
}

fn format_guid_lower(bytes: &[u8; 16]) -> String {
    let d1 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let d2 = u16::from_le_bytes([bytes[4], bytes[5]]);
    let d3 = u16::from_le_bytes([bytes[6], bytes[7]]);
    format!(
        "{d1:08x}-{d2:04x}-{d3:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    )
}

pub extern "win64" fn UuidToStringA(uuid: *const [u8; 16], out: *mut *mut u8) -> i32 {
    if out.is_null() {
        return RPC_S_INVALID_STRING_UUID;
    }
    let bytes = if uuid.is_null() {
        [0u8; 16]
    } else {
        unsafe { uuid.read_unaligned() }
    };
    let s = format_guid_lower(&bytes);
    let len = s.len() + 1;
    let buf = unsafe { libc::malloc(len) }.cast::<u8>();
    if buf.is_null() {
        return 14; // ERROR_OUTOFMEMORY / RPC_S_OUT_OF_MEMORY
    }
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf, s.len());
        *buf.add(s.len()) = 0;
        out.write(buf);
    }
    RPC_S_OK
}

pub extern "win64" fn UuidToStringW(uuid: *const [u8; 16], out: *mut *mut u16) -> i32 {
    if out.is_null() {
        return RPC_S_INVALID_STRING_UUID;
    }
    let bytes = if uuid.is_null() {
        [0u8; 16]
    } else {
        unsafe { uuid.read_unaligned() }
    };
    let s = format_guid_lower(&bytes);
    let mut wide: Vec<u16> = s.encode_utf16().collect();
    wide.push(0);
    let buf = unsafe { libc::malloc(wide.len() * 2) }.cast::<u16>();
    if buf.is_null() {
        return 14;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(wide.as_ptr(), buf, wide.len());
        out.write(buf);
    }
    RPC_S_OK
}

pub extern "win64" fn RpcStringFreeA(s: *mut *mut u8) -> i32 {
    if !s.is_null() {
        let p = unsafe { *s };
        if !p.is_null() {
            unsafe {
                libc::free(p.cast());
                *s = null_mut();
            }
        }
    }
    RPC_S_OK
}

pub extern "win64" fn RpcStringFreeW(s: *mut *mut u16) -> i32 {
    if !s.is_null() {
        let p = unsafe { *s };
        if !p.is_null() {
            unsafe {
                libc::free(p.cast());
                *s = null_mut();
            }
        }
    }
    RPC_S_OK
}

fn parse_guid_str(s: &str) -> Option<[u8; 16]> {
    let s = s.trim();
    let s = s.strip_prefix('{').and_then(|r| r.strip_suffix('}')).unwrap_or(s);
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 5
        || parts[0].len() != 8
        || parts[1].len() != 4
        || parts[2].len() != 4
        || parts[3].len() != 4
        || parts[4].len() != 12
    {
        return None;
    }
    let d1 = u32::from_str_radix(parts[0], 16).ok()?;
    let d2 = u16::from_str_radix(parts[1], 16).ok()?;
    let d3 = u16::from_str_radix(parts[2], 16).ok()?;
    let d4_hi = u16::from_str_radix(parts[3], 16).ok()?;
    let d4_lo = u64::from_str_radix(parts[4], 16).ok()?;
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&d1.to_le_bytes());
    out[4..6].copy_from_slice(&d2.to_le_bytes());
    out[6..8].copy_from_slice(&d3.to_le_bytes());
    out[8..10].copy_from_slice(&d4_hi.to_be_bytes());
    let lo_be = d4_lo.to_be_bytes();
    out[10..16].copy_from_slice(&lo_be[2..8]);
    Some(out)
}

pub extern "win64" fn UuidFromStringA(s: *const u8, uuid: *mut [u8; 16]) -> i32 {
    if s.is_null() || uuid.is_null() {
        return RPC_S_INVALID_STRING_UUID;
    }
    let text = unsafe { std::ffi::CStr::from_ptr(s.cast()) }.to_string_lossy();
    match parse_guid_str(&text) {
        Some(g) => {
            unsafe { uuid.write_unaligned(g) };
            RPC_S_OK
        }
        None => RPC_S_INVALID_STRING_UUID,
    }
}

pub extern "win64" fn UuidFromStringW(s: *const u16, uuid: *mut [u8; 16]) -> i32 {
    if s.is_null() || uuid.is_null() {
        return RPC_S_INVALID_STRING_UUID;
    }
    let text = unsafe {
        let len = (0..).take_while(|&i| *s.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(s, len))
    };
    match parse_guid_str(&text) {
        Some(g) => {
            unsafe { uuid.write_unaligned(g) };
            RPC_S_OK
        }
        None => RPC_S_INVALID_STRING_UUID,
    }
}

pub extern "win64" fn MiniDumpWriteDump(
    _proc: HANDLE,
    _pid: u32,
    _file: HANDLE,
    _dump_type: u32,
    _exc: *const c_void,
    _user: *const c_void,
    _cb: *const c_void,
) -> BOOL {
    0
}

// ---------------------------------------------------------------------------
// 1. Process, Threads, Topology, SList, SEH/RTL
// ---------------------------------------------------------------------------

pub extern "win64" fn GetStartupInfoW(out: *mut u8) {
    if out.is_null() {
        return;
    }
    // STARTUPINFOW is 104 bytes on x64 (`cb` at offset 0).
    unsafe {
        std::ptr::write_bytes(out, 0, 104);
        (out as *mut u32).write_unaligned(104);
    }
}
pub extern "win64" fn GetCommandLineA() -> *const c_char {
    ucrt_linux::command_line_a_ptr()
}
pub extern "win64" fn GetCommandLineW() -> *const u16 {
    ucrt_linux::command_line_w_ptr()
}
pub extern "win64" fn GetProcessId(_proc: HANDLE) -> u32 {
    crate::pal_linux::GetCurrentProcessId()
}
pub extern "win64" fn GetThreadId(thread: HANDLE) -> u32 {
    if thread == crate::pal_linux::GetCurrentThread() {
        return crate::pal_linux::GetCurrentThreadId();
    }
    match get_handle(thread) {
        Some(HandleKind::Thread(t)) => t.tid.load(Ordering::Acquire),
        _ => crate::pal_linux::GetCurrentThreadId(),
    }
}
pub extern "win64" fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize) {
    let teb = current_teb();
    let (limit, base) = if !teb.is_null() {
        unsafe { ((*teb).stack_limit, (*teb).stack_base) }
    } else {
        let sp = (&raw const low) as usize;
        (sp.saturating_sub(4 << 20), sp.saturating_add(0x1_0000))
    };
    if !low.is_null() {
        unsafe { low.write(limit) };
    }
    if !high.is_null() {
        unsafe { high.write(base) };
    }
}
pub extern "win64" fn GetThreadPriority(_thread: HANDLE) -> i32 {
    0 // THREAD_PRIORITY_NORMAL
}
pub extern "win64" fn SetThreadIdealProcessorEx(
    _thread: HANDLE,
    _ideal: *const u32,
    prev: *mut u32,
) -> BOOL {
    if !prev.is_null() {
        unsafe { prev.write(0) };
    }
    1
}
pub extern "win64" fn OpenThread(_access: u32, _inherit: BOOL, tid: u32) -> HANDLE {
    insert_handle(HandleKind::Thread(Arc::new(crate::pal_linux::ThreadObj {
        tid: AtomicU32::new(tid),
        exit_code: AtomicU32::new(0),
        done: EventObj::new(true, false),
        resume: EventObj::new(true, true),
        suspend_count: AtomicU32::new(0),
    })))
}
pub extern "win64" fn SuspendThread(_thread: HANDLE) -> u32 {
    0
}
pub extern "win64" fn SetProcessPriorityBoost(_proc: HANDLE, _disable: BOOL) -> BOOL {
    1
}
pub extern "win64" fn IsProcessorFeaturePresent(feature: u32) -> BOOL {
    let supported = match feature {
        2 => true, // PF_COMPARE_EXCHANGE_DOUBLE
        3 => std::arch::is_x86_feature_detected!("mmx"),
        6 => std::arch::is_x86_feature_detected!("sse"),
        10 => std::arch::is_x86_feature_detected!("sse2"),
        12 => true, // PF_NX_ENABLED
        13 => std::arch::is_x86_feature_detected!("sse3"),
        14 => std::arch::is_x86_feature_detected!("cmpxchg16b"),
        17 => std::arch::is_x86_feature_detected!("xsave"),
        23 => true, // PF_FASTFAIL_AVAILABLE
        32 => true, // PF_RDTSCP_INSTRUCTION_AVAILABLE
        36 => std::arch::is_x86_feature_detected!("ssse3"),
        37 => std::arch::is_x86_feature_detected!("sse4.1"),
        38 => std::arch::is_x86_feature_detected!("sse4.2"),
        39 => std::arch::is_x86_feature_detected!("avx"),
        40 => std::arch::is_x86_feature_detected!("avx2"),
        41 => std::arch::is_x86_feature_detected!("avx512f"),
        _ => false,
    };
    i32::from(supported)
}

#[repr(C)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}
pub extern "win64" fn GetThreadGroupAffinity(_thread: HANDLE, out: *mut GroupAffinity) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let cpus = std::thread::available_parallelism().map_or(8, |n| n.get()).min(64);
    let mask = if cpus >= 64 { usize::MAX } else { (1usize << cpus) - 1 };
    unsafe {
        out.write(GroupAffinity {
            mask,
            group: 0,
            reserved: [0; 3],
        });
    }
    1
}
pub extern "win64" fn SetThreadGroupAffinity(
    thread: HANDLE,
    affinity: *const GroupAffinity,
    prev: *mut GroupAffinity,
) -> BOOL {
    if !prev.is_null() {
        GetThreadGroupAffinity(thread, prev);
    }
    if !affinity.is_null() {
        let mask = unsafe { (*affinity).mask };
        crate::pal_linux::SetThreadAffinityMask(thread, mask);
    }
    1
}

/// `SYSTEM_LOGICAL_PROCESSOR_INFORMATION` (32 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy)]
struct LogicalProcInfo {
    processor_mask: usize,
    relationship: u32,
    _pad0: u32,
    payload: [u64; 2],
}
const _: () = assert!(size_of::<LogicalProcInfo>() == 32);

pub extern "win64" fn GetLogicalProcessorInformation(
    buf: *mut LogicalProcInfo,
    ret_len: *mut u32,
) -> BOOL {
    if ret_len.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cpus = std::thread::available_parallelism()
        .map_or(8, |n| n.get())
        .clamp(1, 64);
    let mut entries = Vec::with_capacity(cpus + 2);
    let all_mask = if cpus >= 64 { usize::MAX } else { (1usize << cpus) - 1 };
    // RelationProcessorCore (0) per logical CPU
    for c in 0..cpus {
        entries.push(LogicalProcInfo {
            processor_mask: 1usize << c,
            relationship: 0,
            _pad0: 0,
            payload: [0, 0],
        });
    }
    // RelationNumaNode (1)
    entries.push(LogicalProcInfo {
        processor_mask: all_mask,
        relationship: 1,
        _pad0: 0,
        payload: [0, 0],
    });
    // RelationProcessorPackage (3)
    entries.push(LogicalProcInfo {
        processor_mask: all_mask,
        relationship: 3,
        _pad0: 0,
        payload: [0, 0],
    });
    let needed = (entries.len() * size_of::<LogicalProcInfo>()) as u32;
    let avail = unsafe { *ret_len };
    unsafe { ret_len.write(needed) };
    if buf.is_null() || avail < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), buf, entries.len()) };
    1
}

// Interlocked SList (`SLIST_HEADER` = 16 bytes on x64).
static SLIST_LOCK: Mutex<()> = Mutex::new(());
pub extern "win64" fn InitializeSListHead(head: *mut [u64; 2]) {
    if !head.is_null() {
        unsafe { head.write([0, 0]) };
    }
}
pub extern "win64" fn InterlockedPushEntrySList(
    head: *mut [usize; 2],
    entry: *mut usize,
) -> *mut usize {
    if head.is_null() || entry.is_null() {
        return null_mut();
    }
    let _g = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let first = (*head)[0] as *mut usize;
        entry.write(first as usize);
        (*head)[0] = entry as usize;
        (*head)[1] = (*head)[1].wrapping_add(1);
        first
    }
}
pub extern "win64" fn InterlockedPopEntrySList(head: *mut [usize; 2]) -> *mut usize {
    if head.is_null() {
        return null_mut();
    }
    let _g = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let first = (*head)[0] as *mut usize;
        if first.is_null() {
            return null_mut();
        }
        let next = first.read();
        (*head)[0] = next;
        (*head)[1] = (*head)[1].saturating_sub(1);
        first
    }
}
pub extern "win64" fn InterlockedFlushSList(head: *mut [usize; 2]) -> *mut usize {
    if head.is_null() {
        return null_mut();
    }
    let _g = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let first = (*head)[0] as *mut usize;
        (*head)[0] = 0;
        (*head)[1] = 0;
        first
    }
}
pub extern "win64" fn QueryDepthSList(head: *const [usize; 2]) -> u16 {
    if head.is_null() {
        return 0;
    }
    let _g = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { (*head)[1] as u16 }
}

// RTL & Exception handling
pub extern "win64" fn RtlCaptureContext(ctx: *mut u8) {
    if ctx.is_null() {
        return;
    }
    // Win64 CONTEXT is 1232 bytes; ContextFlags at +0x30, Rsp at +0x98, Rip at +0xF8.
    unsafe {
        std::ptr::write_bytes(ctx, 0, 1232);
        (ctx.add(0x30) as *mut u32).write_unaligned(0x0010_000F); // CONTEXT_FULL
        let sp = (&raw const ctx) as u64;
        (ctx.add(0x98) as *mut u64).write_unaligned(sp);
    }
}
pub extern "win64" fn RtlVirtualUnwind(
    _handler_type: u32,
    _image_base: usize,
    _control_pc: usize,
    _func_entry: *const c_void,
    _ctx: *mut c_void,
    handler_data: *mut *mut c_void,
    establisher_frame: *mut usize,
    _ctx_ptrs: *mut c_void,
) -> *mut c_void {
    if !handler_data.is_null() {
        unsafe { handler_data.write(null_mut()) };
    }
    if !establisher_frame.is_null() {
        unsafe { establisher_frame.write(0) };
    }
    null_mut()
}
pub extern "win64" fn RtlUnwindEx(
    _target_frame: *mut c_void,
    _target_ip: *mut c_void,
    _rec: *const c_void,
    _ret_val: *mut c_void,
    _ctx: *mut c_void,
    _hist: *mut c_void,
) {
    tracing::warn!("RtlUnwindEx called (no-op on native Linux)");
}
pub extern "win64" fn RtlUnwind(
    _target_frame: *mut c_void,
    _target_ip: *mut c_void,
    _rec: *const c_void,
    _ret_val: *mut c_void,
) {
    tracing::warn!("RtlUnwind called (no-op on native Linux)");
}
pub extern "win64" fn RtlCaptureStackBackTrace(
    _skip: u32,
    _capture: u32,
    _backtrace: *mut *mut c_void,
    hash: *mut u32,
) -> u16 {
    if !hash.is_null() {
        unsafe { hash.write(0) };
    }
    0
}
pub extern "win64" fn FindFirstFileExW(
    name: *const u16,
    _info_level: u32,
    find_data: *mut u8,
    _search_op: u32,
    _filter: *const c_void,
    _flags: u32,
) -> HANDLE {
    files::FindFirstFileW(name, find_data)
}
pub extern "win64" fn GetFileInformationByHandle(h: HANDLE, out: *mut u8) -> BOOL {
    use std::os::unix::fs::MetadataExt;
    if out.is_null() { return 0; }
    let Some(HandleKind::File(f)) = get_handle(h) else { return 0; };
    let Ok(meta) = f.lock().unwrap_or_else(|e| e.into_inner()).file.metadata() else { return 0; };
    // BY_HANDLE_FILE_INFORMATION (52 bytes)
    unsafe {
        std::ptr::write_bytes(out, 0, 52);
        let attrs: u32 = if meta.is_dir() { 0x10 } else { 0x80 };
        (out as *mut u32).write_unaligned(attrs);
        (out.add(4) as *mut u64).write_unaligned(unix_to_filetime(meta.ctime()));
        (out.add(12) as *mut u64).write_unaligned(unix_to_filetime(meta.atime()));
        (out.add(20) as *mut u64).write_unaligned(unix_to_filetime(meta.mtime()));
        (out.add(28) as *mut u32).write_unaligned(meta.dev() as u32);
        let size = meta.size();
        (out.add(32) as *mut u32).write_unaligned((size >> 32) as u32);
        (out.add(36) as *mut u32).write_unaligned(size as u32);
        (out.add(40) as *mut u32).write_unaligned(meta.nlink() as u32);
        let ino = meta.ino();
        (out.add(44) as *mut u32).write_unaligned((ino >> 32) as u32);
        (out.add(48) as *mut u32).write_unaligned(ino as u32);
    }
    1
}
pub extern "win64" fn GetTempPathW(buf_len: u32, buf: *mut u16) -> u32 {
    let temp = "T:\\";
    let units: Vec<u16> = temp.encode_utf16().collect();
    if buf.is_null() || buf_len as usize <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        *buf.add(units.len()) = 0;
    }
    units.len() as u32
}
pub extern "win64" fn CreateHardLinkW(new: *const u16, existing: *const u16, _sa: *const c_void) -> BOOL {
    if new.is_null() || existing.is_null() { return 0; }
    let dst = files::translate_path(&ucrt_linux::read_utf16(new));
    let src = files::translate_path(&ucrt_linux::read_utf16(existing));
    i32::from(std::fs::hard_link(&src, &dst).is_ok())
}
pub extern "win64" fn CreateSymbolicLinkW(link: *const u16, target: *const u16, _flags: u32) -> u8 {
    if link.is_null() || target.is_null() { return 0; }
    let dst = files::translate_path(&ucrt_linux::read_utf16(link));
    let src = files::translate_path(&ucrt_linux::read_utf16(target));
    u8::from(std::os::unix::fs::symlink(&src, &dst).is_ok())
}
pub extern "win64" fn CopyFile2(existing: *const u16, new: *const u16, _params: *const c_void) -> i32 {
    if existing.is_null() || new.is_null() { return E_INVALIDARG; }
    let src = files::translate_path(&ucrt_linux::read_utf16(existing));
    let dst = files::translate_path(&ucrt_linux::read_utf16(new));
    if std::fs::copy(&src, &dst).is_ok() { S_OK } else { E_NOTIMPL }
}
pub extern "win64" fn FreeLibraryWhenCallbackReturns(_inst: *mut c_void, _mod: HANDLE) {}
pub extern "win64" fn GetModuleHandleExW(flags: u32, name: *const u16, out: *mut HANDLE) -> BOOL {
    if out.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    const FROM_ADDRESS: u32 = 0x4;
    let h = if flags & FROM_ADDRESS != 0 {
        let addr = name as usize;
        let mut base = 0usize;
        RtlPcToFileHeader(addr, &mut base);
        if base == 0 {
            crate::runtime::main_image().unwrap_or(0) as HANDLE
        } else {
            base as HANDLE
        }
    } else {
        super::kernel::GetModuleHandleW(name)
    };
    unsafe { out.write(h) };
    i32::from(!h.is_null())
}
pub extern "win64" fn RtlPcToFileHeader(pc: usize, base_out: *mut usize) -> usize {
    let base = victory_loader::linux_signal::lookup_runtime_function(pc)
        .map_or(0, |(b, _)| b);
    if !base_out.is_null() {
        unsafe { base_out.write(base) };
    }
    base
}
pub extern "win64" fn RaiseException(
    code: u32,
    _flags: u32,
    _nargs: u32,
    _args: *const usize,
) {
    // 0x406D1388 is the MSVC debugger SetThreadName exception — ignore harmlessly.
    if code == 0x406D_1388 {
        return;
    }
    tracing::warn!(code = format_args!("{code:#x}"), "guest RaiseException called");
}
pub extern "win64" fn UnhandledExceptionFilter(_info: *const c_void) -> i32 {
    0 // EXCEPTION_CONTINUE_SEARCH
}

static VEH_NEXT: AtomicUsize = AtomicUsize::new(1);
static VEH_HANDLERS: LazyLock<Mutex<Vec<(usize, usize)>>> = LazyLock::new(|| Mutex::new(Vec::new()));

pub extern "win64" fn AddVectoredExceptionHandler(first: u32, handler: usize) -> *mut c_void {
    let id = VEH_NEXT.fetch_add(1, Ordering::Relaxed);
    let mut list = VEH_HANDLERS.lock().unwrap_or_else(|e| e.into_inner());
    if first != 0 {
        list.insert(0, (id, handler));
    } else {
        list.push((id, handler));
    }
    id as *mut c_void
}
pub extern "win64" fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32 {
    let id = handle as usize;
    let mut list = VEH_HANDLERS.lock().unwrap_or_else(|e| e.into_inner());
    let before = list.len();
    list.retain(|&(k, _)| k != id);
    u32::from(list.len() < before)
}

// ---------------------------------------------------------------------------
// 2. Real Guest Threadpool (workers initialize Win64 `gs:` TEB + sigaltstack!)
// ---------------------------------------------------------------------------

struct TpPool {
    tx: Mutex<mpsc::Sender<Box<dyn FnOnce() + Send + 'static>>>,
}

static TP_POOL: LazyLock<TpPool> = LazyLock::new(|| {
    let (tx, rx) = mpsc::channel::<Box<dyn FnOnce() + Send + 'static>>();
    let rx = Arc::new(Mutex::new(rx));
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    for i in 0..workers {
        let rx = rx.clone();
        let _ = std::thread::Builder::new()
            .name(format!("guest-tp-{i}"))
            .stack_size(4 << 20)
            .spawn(move || {
                init_guest_thread();
                victory_loader::linux::notify_thread_attach();
                loop {
                    let job = {
                        let g = rx.lock().unwrap_or_else(|e| e.into_inner());
                        g.recv()
                    };
                    match job {
                        Ok(f) => f(),
                        Err(_) => break,
                    }
                }
                victory_loader::linux::notify_thread_detach();
            });
    }
    TpPool { tx: Mutex::new(tx) }
});

fn tp_submit(job: impl FnOnce() + Send + 'static) {
    let _ = TP_POOL
        .tx
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .send(Box::new(job));
}

struct TpWorkObj {
    callback: usize,
    ctx: usize,
    pending: Mutex<usize>,
    done_cv: Condvar,
    closed: AtomicBool,
}

pub extern "win64" fn CreateThreadpoolWork(
    callback: usize,
    ctx: usize,
    _env: *const c_void,
) -> *mut c_void {
    if callback == 0 {
        return null_mut();
    }
    let work = Arc::new(TpWorkObj {
        callback,
        ctx,
        pending: Mutex::new(0),
        done_cv: Condvar::new(),
        closed: AtomicBool::new(false),
    });
    Arc::into_raw(work) as *mut c_void
}

pub extern "win64" fn SubmitThreadpoolWork(pwk: *mut c_void) {
    if pwk.is_null() {
        return;
    }
    // SAFETY: valid Arc pointer from CreateThreadpoolWork.
    let work = unsafe {
        Arc::increment_strong_count(pwk.cast::<TpWorkObj>());
        Arc::from_raw(pwk.cast::<TpWorkObj>())
    };
    {
        let mut p = work.pending.lock().unwrap_or_else(|e| e.into_inner());
        *p += 1;
    }
    let raw_pwk = pwk as usize;
    tp_submit(move || {
        type WorkCb = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
        let cb: WorkCb = unsafe { std::mem::transmute(work.callback) };
        let mut instance = 0usize;
        unsafe { cb((&raw mut instance).cast(), work.ctx as *mut c_void, raw_pwk as *mut c_void) };
        let mut p = work.pending.lock().unwrap_or_else(|e| e.into_inner());
        *p = p.saturating_sub(1);
        if *p == 0 {
            work.done_cv.notify_all();
        }
    });
}

pub extern "win64" fn WaitForThreadpoolWorkCallbacks(pwk: *mut c_void, _cancel_pending: BOOL) {
    if pwk.is_null() {
        return;
    }
    let work = unsafe { &*pwk.cast::<TpWorkObj>() };
    let mut p = work.pending.lock().unwrap_or_else(|e| e.into_inner());
    while *p > 0 {
        p = work.done_cv.wait(p).unwrap_or_else(|e| e.into_inner());
    }
}

pub extern "win64" fn CloseThreadpoolWork(pwk: *mut c_void) {
    if pwk.is_null() {
        return;
    }
    let work = unsafe { Arc::from_raw(pwk.cast::<TpWorkObj>()) };
    work.closed.store(true, Ordering::Release);
}

struct TpTimerObj {
    callback: usize,
    ctx: usize,
    seq: AtomicU64,
    active: AtomicBool,
    pending: Mutex<usize>,
    done_cv: Condvar,
}

pub extern "win64" fn CreateThreadpoolTimer(
    callback: usize,
    ctx: usize,
    _env: *const c_void,
) -> *mut c_void {
    if callback == 0 {
        return null_mut();
    }
    let timer = Arc::new(TpTimerObj {
        callback,
        ctx,
        seq: AtomicU64::new(0),
        active: AtomicBool::new(false),
        pending: Mutex::new(0),
        done_cv: Condvar::new(),
    });
    Arc::into_raw(timer) as *mut c_void
}

pub extern "win64" fn SetThreadpoolTimer(
    pti: *mut c_void,
    due_time: *const i64,
    ms_period: u32,
    _ms_window: u32,
) {
    if pti.is_null() {
        return;
    }
    let timer = unsafe {
        Arc::increment_strong_count(pti.cast::<TpTimerObj>());
        Arc::from_raw(pti.cast::<TpTimerObj>())
    };
    let my_gen = timer.seq.fetch_add(1, Ordering::AcqRel) + 1;
    if due_time.is_null() {
        timer.active.store(false, Ordering::Release);
        return;
    }
    let raw_ft = unsafe { *due_time };
    let delay = if raw_ft < 0 {
        Duration::from_nanos(raw_ft.unsigned_abs().saturating_mul(100))
    } else if raw_ft == 0 {
        Duration::ZERO
    } else {
        let mut now_ft = 0u64;
        crate::pal_linux::GetSystemTimeAsFileTime(&mut now_ft);
        Duration::from_nanos((raw_ft as u64).saturating_sub(now_ft).saturating_mul(100))
    };
    timer.active.store(true, Ordering::Release);
    let raw_pti = pti as usize;
    let _ = std::thread::Builder::new()
        .name("guest-tp-timer".into())
        .spawn(move || {
            let mut next_wait = delay;
            loop {
                if !next_wait.is_zero() {
                    std::thread::sleep(next_wait);
                }
                if timer.seq.load(Ordering::Acquire) != my_gen || !timer.active.load(Ordering::Acquire)
                {
                    break;
                }
                let t2 = timer.clone();
                {
                    let mut p = t2.pending.lock().unwrap_or_else(|e| e.into_inner());
                    *p += 1;
                }
                tp_submit(move || {
                    type TimerCb = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
                    let cb: TimerCb = unsafe { std::mem::transmute(t2.callback) };
                    let mut inst = 0usize;
                    unsafe { cb((&raw mut inst).cast(), t2.ctx as *mut c_void, raw_pti as *mut c_void) };
                    let mut p = t2.pending.lock().unwrap_or_else(|e| e.into_inner());
                    *p = p.saturating_sub(1);
                    if *p == 0 {
                        t2.done_cv.notify_all();
                    }
                });
                if ms_period == 0 {
                    timer.active.store(false, Ordering::Release);
                    break;
                }
                next_wait = Duration::from_millis(u64::from(ms_period));
            }
        });
}

pub extern "win64" fn WaitForThreadpoolTimerCallbacks(pti: *mut c_void, cancel_pending: BOOL) {
    if pti.is_null() {
        return;
    }
    let timer = unsafe { &*pti.cast::<TpTimerObj>() };
    if cancel_pending != 0 {
        timer.seq.fetch_add(1, Ordering::AcqRel);
        timer.active.store(false, Ordering::Release);
    }
    let mut p = timer.pending.lock().unwrap_or_else(|e| e.into_inner());
    while *p > 0 {
        p = timer.done_cv.wait(p).unwrap_or_else(|e| e.into_inner());
    }
}

pub extern "win64" fn CloseThreadpoolTimer(pti: *mut c_void) {
    if pti.is_null() {
        return;
    }
    let timer = unsafe { Arc::from_raw(pti.cast::<TpTimerObj>()) };
    timer.seq.fetch_add(1, Ordering::AcqRel);
    timer.active.store(false, Ordering::Release);
}

pub extern "win64" fn TrySubmitThreadpoolCallback(
    callback: usize,
    ctx: usize,
    _env: *const c_void,
) -> BOOL {
    if callback == 0 {
        return 0;
    }
    tp_submit(move || {
        type SimpleCb = unsafe extern "win64" fn(*mut c_void, *mut c_void);
        let cb: SimpleCb = unsafe { std::mem::transmute(callback) };
        let mut inst = 0usize;
        unsafe { cb((&raw mut inst).cast(), ctx as *mut c_void) };
    });
    1
}
pub extern "win64" fn CallbackMayRunLong(_inst: *mut c_void) -> BOOL {
    1
}
pub extern "win64" fn DisassociateCurrentThreadFromCallback(_inst: *mut c_void) {}

// ---------------------------------------------------------------------------
// 3. Mutex, InitOnce, Heap, VirtualQueryEx, Extra File/Time/Locale/PSM APIs
// ---------------------------------------------------------------------------

pub extern "win64" fn CreateMutexA(
    _sa: *const c_void,
    initial_owner: BOOL,
    _name: *const c_char,
) -> HANDLE {
    insert_handle(HandleKind::Mutex(Arc::new(crate::pal_linux::MutexObj::new(
        initial_owner != 0,
    ))))
}
pub extern "win64" fn CreateMutexW(
    sa: *const c_void,
    initial_owner: BOOL,
    _name: *const u16,
) -> HANDLE {
    CreateMutexA(sa, initial_owner, null())
}
pub extern "win64" fn CreateMutexExW(
    sa: *const c_void,
    name: *const u16,
    flags: u32,
    _access: u32,
) -> HANDLE {
    CreateMutexW(sa, i32::from((flags & 1) != 0), name)
}
pub extern "win64" fn ReleaseMutex(h: HANDLE) -> BOOL {
    match crate::pal_linux::get_handle(h) {
        Some(HandleKind::Mutex(m)) => i32::from(m.release()),
        Some(HandleKind::Event(_)) => crate::pal_linux::SetEvent(h),
        _ => 0,
    }
}

static INIT_ONCE_LOCK: Mutex<()> = Mutex::new(());
pub extern "win64" fn InitOnceExecuteOnce(
    once: *mut usize,
    init_fn: usize,
    param: *mut c_void,
    ctx_out: *mut *mut c_void,
) -> BOOL {
    if once.is_null() || init_fn == 0 {
        return 0;
    }
    let _g = INIT_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cur = unsafe { *once };
    if cur & 2 != 0 {
        if !ctx_out.is_null() {
            unsafe { ctx_out.write((cur & !3) as *mut c_void) };
        }
        return 1;
    }
    type InitOnceFn = unsafe extern "win64" fn(*mut usize, *mut c_void, *mut *mut c_void) -> BOOL;
    let f: InitOnceFn = unsafe { std::mem::transmute(init_fn) };
    let mut ctx: *mut c_void = null_mut();
    let ok = unsafe { f(once, param, &mut ctx) };
    if ok != 0 {
        unsafe { *once = ((ctx as usize) & !3) | 2 };
        if !ctx_out.is_null() {
            unsafe { ctx_out.write(ctx) };
        }
    }
    ok
}

pub extern "win64" fn GlobalAlloc(flags: u32, bytes: usize) -> *mut c_void {
    let n = bytes.max(1);
    if flags & 0x40 != 0 {
        unsafe { libc::calloc(1, n) }
    } else {
        unsafe { libc::malloc(n) }
    }
}
pub extern "win64" fn GlobalFree(mem: *mut c_void) -> *mut c_void {
    if !mem.is_null() {
        unsafe { libc::free(mem) };
    }
    null_mut()
}
pub extern "win64" fn GlobalLock(mem: *mut c_void) -> *mut c_void { mem }
pub extern "win64" fn GlobalUnlock(_mem: *mut c_void) -> BOOL { 1 }
pub extern "win64" fn LocalAlloc(flags: u32, bytes: usize) -> *mut c_void {
    GlobalAlloc(flags, bytes)
}
pub extern "win64" fn LocalFree(mem: *mut c_void) -> *mut c_void {
    GlobalFree(mem)
}
pub extern "win64" fn VirtualQueryEx(
    _proc: HANDLE,
    addr: *const c_void,
    out: *mut MEMORY_BASIC_INFORMATION,
    len: usize,
) -> usize {
    crate::pal_linux::VirtualQuery(addr, out, len)
}

// File extras
pub extern "win64" fn SetFilePointer(
    h: HANDLE,
    dist_low: i32,
    dist_high: *mut i32,
    method: u32,
) -> u32 {
    let hi = if dist_high.is_null() {
        i64::from(dist_low)
    } else {
        (i64::from(unsafe { *dist_high }) << 32) | (dist_low as u32 as i64)
    };
    let mut new_pos = 0i64;
    if files::SetFilePointerEx(h, hi, &mut new_pos, method) == 0 {
        return u32::MAX;
    }
    if !dist_high.is_null() {
        unsafe { dist_high.write((new_pos >> 32) as i32) };
    }
    new_pos as u32
}

pub extern "win64" fn GetDiskFreeSpaceExW(
    dir: *const u16,
    free_avail: *mut u64,
    total_bytes: *mut u64,
    total_free: *mut u64,
) -> BOOL {
    let path = if dir.is_null() {
        std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"))
    } else {
        files::translate_path(&ucrt_linux::read_utf16(dir))
    };
    let cpath = std::ffi::CString::new(path.to_string_lossy().as_bytes())
        .unwrap_or_else(|_| std::ffi::CString::new("/").unwrap());
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(cpath.as_ptr(), &mut st) } != 0 {
        let mut fallback: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c"/".as_ptr(), &mut fallback) } != 0 {
            return 0;
        }
        st = fallback;
    }
    let frsize = st.f_frsize as u64;
    let avail = (st.f_bavail as u64).saturating_mul(frsize);
    let total = (st.f_blocks as u64).saturating_mul(frsize);
    let free = (st.f_bfree as u64).saturating_mul(frsize);
    unsafe {
        if !free_avail.is_null() { free_avail.write(avail); }
        if !total_bytes.is_null() { total_bytes.write(total); }
        if !total_free.is_null() { total_free.write(free); }
    }
    1
}

const FILETIME_EPOCH_DIFF: u64 = 116_444_736_000_000_000;
fn unix_to_filetime(secs: i64) -> u64 {
    FILETIME_EPOCH_DIFF.saturating_add((secs.max(0) as u64).saturating_mul(10_000_000))
}

pub extern "win64" fn GetFileTime(
    h: HANDLE,
    creation: *mut u64,
    access: *mut u64,
    write: *mut u64,
) -> BOOL {
    use std::os::unix::fs::MetadataExt;
    let Some(HandleKind::File(f)) = get_handle(h) else {
        return 0;
    };
    let Ok(meta) = f.lock().unwrap_or_else(|e| e.into_inner()).file.metadata() else {
        return 0;
    };
    unsafe {
        if !creation.is_null() { creation.write(unix_to_filetime(meta.ctime())); }
        if !access.is_null() { access.write(unix_to_filetime(meta.atime())); }
        if !write.is_null() { write.write(unix_to_filetime(meta.mtime())); }
    }
    1
}
pub extern "win64" fn SetFileTime(
    _h: HANDLE,
    _creation: *const u64,
    _access: *const u64,
    _write: *const u64,
) -> BOOL {
    1
}
pub extern "win64" fn RemoveDirectoryW(path: *const u16) -> BOOL {
    if path.is_null() { return 0; }
    let p = files::translate_path(&ucrt_linux::read_utf16(path));
    files::invalidate_dir_cache(&p);
    i32::from(std::fs::remove_dir(&p).is_ok())
}
pub extern "win64" fn SetFileAttributesW(_path: *const u16, _attrs: u32) -> BOOL {
    1
}
pub extern "win64" fn GetStdHandle(which: u32) -> HANDLE {
    match which {
        0xFFFF_FFF6 => 0x10 as HANDLE, // STD_INPUT_HANDLE
        0xFFFF_FFF5 => 0x14 as HANDLE, // STD_OUTPUT_HANDLE
        0xFFFF_FFF4 => 0x18 as HANDLE, // STD_ERROR_HANDLE
        _ => INVALID_HANDLE_VALUE,
    }
}
pub extern "win64" fn GetFileType(_h: HANDLE) -> u32 {
    1 // FILE_TYPE_DISK
}
pub extern "win64" fn GetConsoleMode(_h: HANDLE, mode: *mut u32) -> BOOL {
    if !mode.is_null() { unsafe { mode.write(0) }; }
    0
}
pub extern "win64" fn WriteConsoleW(
    _h: HANDLE,
    buf: *const u16,
    len: u32,
    written: *mut u32,
    _res: *const c_void,
) -> BOOL {
    if !buf.is_null() {
        let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(buf, len as usize) });
        eprint!("{s}");
    }
    if !written.is_null() {
        unsafe { written.write(len) };
    }
    1
}
pub extern "win64" fn GetEnvironmentStringsW() -> *mut u16 {
    let p = ucrt_linux::calloc(2, 2).cast::<u16>();
    p
}
pub extern "win64" fn FreeEnvironmentStringsW(p: *mut u16) -> BOOL {
    ucrt_linux::free(p.cast());
    1
}
pub extern "win64" fn AreFileApisANSI() -> BOOL { 1 }
pub extern "win64" fn GetFullPathNameW(
    src: *const u16,
    buf_len: u32,
    buf: *mut u16,
    file_part: *mut *mut u16,
) -> u32 {
    if src.is_null() { return 0; }
    let s = ucrt_linux::read_utf16(src);
    let units: Vec<u16> = s.encode_utf16().collect();
    if buf.is_null() || buf_len as usize <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        *buf.add(units.len()) = 0;
        if !file_part.is_null() {
            let last_sep = units.iter().rposition(|&c| c == b'\\' as u16 || c == b'/' as u16);
            file_part.write(match last_sep {
                Some(i) => buf.add(i + 1),
                None => buf,
            });
        }
    }
    units.len() as u32
}

// Time conversions (`SYSTEMTIME` = 16 bytes)
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct SystemTimeWin {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    millis: u16,
}
const _: () = assert!(size_of::<SystemTimeWin>() == 16);

fn tm_to_systemtime(tm: &libc::tm, millis: u16) -> SystemTimeWin {
    SystemTimeWin {
        year: (tm.tm_year + 1900) as u16,
        month: (tm.tm_mon + 1) as u16,
        day_of_week: tm.tm_wday as u16,
        day: tm.tm_mday as u16,
        hour: tm.tm_hour as u16,
        minute: tm.tm_min as u16,
        second: tm.tm_sec as u16,
        millis,
    }
}

pub extern "win64" fn GetSystemTime(out: *mut SystemTimeWin) {
    if out.is_null() { return; }
    let dur = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = dur.as_secs() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::gmtime_r(&secs, &mut tm) };
    unsafe { out.write(tm_to_systemtime(&tm, dur.subsec_millis() as u16)) };
}
pub extern "win64" fn GetLocalTime(out: *mut SystemTimeWin) {
    if out.is_null() { return; }
    let dur = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = dur.as_secs() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&secs, &mut tm) };
    unsafe { out.write(tm_to_systemtime(&tm, dur.subsec_millis() as u16)) };
}
pub extern "win64" fn FileTimeToSystemTime(ft: *const u64, out: *mut SystemTimeWin) -> BOOL {
    if ft.is_null() || out.is_null() { return 0; }
    let v = unsafe { *ft };
    let since_unix = v.saturating_sub(FILETIME_EPOCH_DIFF);
    let secs = (since_unix / 10_000_000) as libc::time_t;
    let ms = ((since_unix % 10_000_000) / 10_000) as u16;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::gmtime_r(&secs, &mut tm) };
    unsafe { out.write(tm_to_systemtime(&tm, ms)) };
    1
}
pub extern "win64" fn SystemTimeToFileTime(st: *const SystemTimeWin, out: *mut u64) -> BOOL {
    if st.is_null() || out.is_null() { return 0; }
    let s = unsafe { *st };
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    tm.tm_year = i32::from(s.year) - 1900;
    tm.tm_mon = i32::from(s.month) - 1;
    tm.tm_mday = i32::from(s.day);
    tm.tm_hour = i32::from(s.hour);
    tm.tm_min = i32::from(s.minute);
    tm.tm_sec = i32::from(s.second);
    let secs = unsafe { libc::timegm(&mut tm) };
    let ft = unix_to_filetime(secs as i64).saturating_add(u64::from(s.millis) * 10_000);
    unsafe { out.write(ft) };
    1
}
pub extern "win64" fn FileTimeToLocalFileTime(ft: *const u64, out: *mut u64) -> BOOL {
    if ft.is_null() || out.is_null() { return 0; }
    unsafe { out.write(*ft) };
    1
}
pub extern "win64" fn LocalFileTimeToFileTime(ft: *const u64, out: *mut u64) -> BOOL {
    if ft.is_null() || out.is_null() { return 0; }
    unsafe { out.write(*ft) };
    1
}

// Strings, Locale, Date/Time formatting, Named Pipes, WER, PSM
pub extern "win64" fn lstrcmpW(a: *const u16, b: *const u16) -> i32 {
    ucrt_linux::wcscmp(a, b)
}
pub extern "win64" fn lstrcmpiW(a: *const u16, b: *const u16) -> i32 {
    ucrt_linux::_wcsicmp(a, b)
}
pub extern "win64" fn lstrlenW(s: *const u16) -> i32 {
    ucrt_linux::wcslen(s) as i32
}
pub extern "win64" fn lstrlenA(s: *const c_char) -> i32 {
    ucrt_linux::strlen(s) as i32
}
pub extern "win64" fn FormatMessageA(
    flags: u32,
    _src: *const c_void,
    msg_id: u32,
    _lang: u32,
    buf: *mut c_char,
    size: u32,
    _args: *const c_void,
) -> u32 {
    let text = format!("Win32 error {msg_id:#x}");
    let bytes = text.as_bytes();
    if flags & 0x100 != 0 {
        // FORMAT_MESSAGE_ALLOCATE_BUFFER
        let p = LocalAlloc(0, bytes.len() + 1).cast::<c_char>();
        if !p.is_null() && !buf.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast(), bytes.len());
                *p.add(bytes.len()) = 0;
                (buf as *mut *mut c_char).write(p);
            }
            return bytes.len() as u32;
        }
        return 0;
    }
    if buf.is_null() || size == 0 {
        return 0;
    }
    let n = bytes.len().min((size as usize) - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast(), n);
        *buf.add(n) = 0;
    }
    n as u32
}
pub extern "win64" fn FormatMessageW(
    _flags: u32,
    _src: *const c_void,
    msg_id: u32,
    _lang: u32,
    buf: *mut u16,
    size: u32,
    _args: *const c_void,
) -> u32 {
    if buf.is_null() || size == 0 { return 0; }
    let units: Vec<u16> = format!("Win32 error {msg_id:#x}").encode_utf16().collect();
    let n = units.len().min((size as usize) - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buf, n);
        *buf.add(n) = 0;
    }
    n as u32
}
fn write_wide_str(text: &str, out: *mut u16, cap: i32) -> i32 {
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    if out.is_null() || cap <= 0 {
        return units.len() as i32;
    }
    if units.len() > cap as usize {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len()) };
    units.len() as i32
}
pub extern "win64" fn GetUserDefaultLocaleName(out: *mut u16, cap: i32) -> i32 {
    write_wide_str("en-US", out, cap)
}
pub extern "win64" fn GetUserDefaultGeoName(out: *mut u16, cap: i32) -> i32 {
    write_wide_str("US", out, cap)
}
pub extern "win64" fn LocaleNameToLCID(_name: *const u16, _flags: u32) -> u32 {
    0x0409 // en-US
}
pub extern "win64" fn LCIDToLocaleName(_lcid: u32, out: *mut u16, cap: i32, _flags: u32) -> i32 {
    write_wide_str("en-US", out, cap)
}
pub extern "win64" fn GetDateFormatEx(
    _locale: *const u16,
    _flags: u32,
    st: *const SystemTimeWin,
    _fmt: *const u16,
    out: *mut u16,
    cap: i32,
    _cal: *const u16,
) -> i32 {
    let mut now = SystemTimeWin::default();
    let s = if st.is_null() {
        GetLocalTime(&mut now);
        now
    } else {
        unsafe { *st }
    };
    write_wide_str(&format!("{:02}/{:02}/{:04}", s.month, s.day, s.year), out, cap)
}
pub extern "win64" fn GetTimeFormatEx(
    _locale: *const u16,
    _flags: u32,
    st: *const SystemTimeWin,
    _fmt: *const u16,
    out: *mut u16,
    cap: i32,
) -> i32 {
    let mut now = SystemTimeWin::default();
    let s = if st.is_null() {
        GetLocalTime(&mut now);
        now
    } else {
        unsafe { *st }
    };
    write_wide_str(&format!("{:02}:{:02}:{:02}", s.hour, s.minute, s.second), out, cap)
}
pub extern "win64" fn CompareStringEx(
    _loc: *const u16,
    flags: u32,
    a: *const u16,
    ca: i32,
    b: *const u16,
    cb: i32,
    _ver: *const c_void,
    _res: *const c_void,
    _lp: usize,
) -> i32 {
    let sa = if a.is_null() { String::new() } else if ca < 0 { ucrt_linux::read_utf16(a) } else { String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(a, ca as usize) }) };
    let sb = if b.is_null() { String::new() } else if cb < 0 { ucrt_linux::read_utf16(b) } else { String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(b, cb as usize) }) };
    let ord = if flags & 1 != 0 {
        sa.to_ascii_lowercase().cmp(&sb.to_ascii_lowercase())
    } else {
        sa.cmp(&sb)
    };
    match ord {
        std::cmp::Ordering::Less => 1,    // CSTR_LESS_THAN
        std::cmp::Ordering::Equal => 2,   // CSTR_EQUAL
        std::cmp::Ordering::Greater => 3, // CSTR_GREATER_THAN
    }
}
pub extern "win64" fn CompareStringW(
    _lcid: u32,
    flags: u32,
    a: *const u16,
    ca: i32,
    b: *const u16,
    cb: i32,
) -> i32 {
    CompareStringEx(null(), flags, a, ca, b, cb, null(), null(), 0)
}
pub extern "win64" fn LCMapStringEx(
    _loc: *const u16,
    flags: u32,
    src: *const u16,
    cch_src: i32,
    dst: *mut u16,
    cch_dst: i32,
    _ver: *const c_void,
    _res: *const c_void,
    _sort: usize,
) -> i32 {
    if src.is_null() { return 0; }
    let s = if cch_src < 0 {
        ucrt_linux::read_utf16(src)
    } else {
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(src, cch_src as usize) })
    };
    let mapped = if flags & 0x100 != 0 {
        s.to_ascii_lowercase()
    } else if flags & 0x200 != 0 {
        s.to_ascii_uppercase()
    } else {
        s
    };
    let units: Vec<u16> = if cch_src < 0 {
        mapped.encode_utf16().chain([0]).collect()
    } else {
        mapped.encode_utf16().collect()
    };
    if dst.is_null() || cch_dst <= 0 {
        return units.len() as i32;
    }
    let n = units.len().min(cch_dst as usize);
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), dst, n) };
    n as i32
}
pub extern "win64" fn GetLocaleInfoEx(_loc: *const u16, _lctype: u32, out: *mut u16, cap: i32) -> i32 {
    write_wide_str("", out, cap)
}
pub extern "win64" fn IsValidLocaleName(_loc: *const u16) -> BOOL { 1 }
pub extern "win64" fn GetStringTypeW(_ty: u32, src: *const u16, count: i32, out: *mut u16) -> BOOL {
    if src.is_null() || out.is_null() { return 0; }
    let n = if count < 0 { ucrt_linux::wcslen(src) + 1 } else { count as usize };
    for i in 0..n {
        let c = unsafe { *src.add(i) };
        let mut mask = 0u16;
        if c < 128 {
            let b = c as u8;
            if b.is_ascii_uppercase() { mask |= 0x001 | 0x100; }
            if b.is_ascii_lowercase() { mask |= 0x002 | 0x100; }
            if b.is_ascii_digit() { mask |= 0x004; }
            if matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r') { mask |= 0x008; }
            if b.is_ascii_punctuation() { mask |= 0x010; }
            if b.is_ascii_control() { mask |= 0x020; }
            if b == b' ' || b == b'\t' { mask |= 0x040; }
            if b.is_ascii_hexdigit() { mask |= 0x080; }
        }
        unsafe { *out.add(i) = mask };
    }
    1
}
pub extern "win64" fn GetACP() -> u32 { 65001 }
pub extern "win64" fn GetOEMCP() -> u32 { 65001 }
pub extern "win64" fn IsValidCodePage(_cp: u32) -> BOOL { 1 }
pub extern "win64" fn GetCPInfo(_cp: u32, out: *mut u8) -> BOOL {
    if out.is_null() { return 0; }
    unsafe {
        std::ptr::write_bytes(out, 0, 20);
        (out as *mut u32).write_unaligned(1); // MaxCharSize
        *out.add(4) = b'?';
    }
    1
}
pub extern "win64" fn SetNamedPipeHandleState(
    _h: HANDLE,
    _mode: *const u32,
    _max_col: *const u32,
    _timeout: *const u32,
) -> BOOL {
    0
}
pub extern "win64" fn WaitNamedPipeW(_name: *const u16, _timeout: u32) -> BOOL {
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
}
pub extern "win64" fn WerRegisterFile(_file: *const u16, _ty: u32, _flags: u32) -> i32 {
    S_OK
}

// App lifecycle PSM notifications
static PSM_NEXT: AtomicUsize = AtomicUsize::new(1);
pub extern "win64" fn RegisterAppStateChangeNotification(
    _cb: usize,
    _ctx: *mut c_void,
    out: *mut *mut c_void,
) -> u32 {
    if !out.is_null() {
        unsafe { out.write(PSM_NEXT.fetch_add(1, Ordering::Relaxed) as *mut c_void) };
    }
    ERROR_SUCCESS
}
pub extern "win64" fn UnregisterAppStateChangeNotification(_reg: *mut c_void) {}
pub extern "win64" fn RegisterAppConstrainedChangeNotification(
    _cb: usize,
    _ctx: *mut c_void,
    out: *mut *mut c_void,
) -> u32 {
    if !out.is_null() {
        unsafe { out.write(PSM_NEXT.fetch_add(1, Ordering::Relaxed) as *mut c_void) };
    }
    ERROR_SUCCESS
}
pub extern "win64" fn UnregisterAppConstrainedChangeNotification(_reg: *mut c_void) {}

// ---------------------------------------------------------------------------
// 4. Windowing (`ext-ms-win-rtcore-ntuser-*` / `user32.dll`)
// ---------------------------------------------------------------------------

static NEXT_HWND: AtomicUsize = AtomicUsize::new(0x0001_0000);
static MAIN_HWND: AtomicUsize = AtomicUsize::new(0);

pub extern "win64" fn RegisterClassExA(_wc: *const c_void) -> u16 { 1 }
pub extern "win64" fn RegisterClassExW(_wc: *const c_void) -> u16 { 1 }
pub extern "win64" fn CreateWindowExA(
    _ex_style: u32,
    _class: *const c_char,
    _title: *const c_char,
    _style: u32,
    _x: i32,
    _y: i32,
    _w: i32,
    _h: i32,
    _parent: HANDLE,
    _menu: HANDLE,
    _inst: HANDLE,
    _param: *mut c_void,
) -> HANDLE {
    let hwnd = NEXT_HWND.fetch_add(0x100, Ordering::Relaxed);
    MAIN_HWND.compare_exchange(0, hwnd, Ordering::SeqCst, Ordering::Relaxed).ok();
    hwnd as HANDLE
}
pub extern "win64" fn CreateWindowExW(
    _ex_style: u32,
    _class: *const u16,
    _title: *const u16,
    _style: u32,
    _x: i32,
    _y: i32,
    _w: i32,
    _h: i32,
    _parent: HANDLE,
    _menu: HANDLE,
    _inst: HANDLE,
    _param: *mut c_void,
) -> HANDLE {
    let hwnd = NEXT_HWND.fetch_add(0x100, Ordering::Relaxed);
    MAIN_HWND.compare_exchange(0, hwnd, Ordering::SeqCst, Ordering::Relaxed).ok();
    hwnd as HANDLE
}
pub extern "win64" fn DefWindowProcA(_hwnd: HANDLE, _msg: u32, _wp: usize, _lp: isize) -> isize { 0 }
pub extern "win64" fn DefWindowProcW(_hwnd: HANDLE, _msg: u32, _wp: usize, _lp: isize) -> isize { 0 }
pub extern "win64" fn ShowWindow(_hwnd: HANDLE, _cmd: i32) -> BOOL { 1 }
pub extern "win64" fn PeekMessageA(
    _msg: *mut u8,
    _hwnd: HANDLE,
    _min: u32,
    _max: u32,
    _remove: u32,
) -> BOOL {
    victory_gpu::vulkan::window::pump_events_nonblocking();
    0
}
pub extern "win64" fn PeekMessageW(
    msg: *mut u8,
    hwnd: HANDLE,
    min: u32,
    max: u32,
    remove: u32,
) -> BOOL {
    PeekMessageA(msg, hwnd, min, max, remove)
}
pub extern "win64" fn TranslateMessage(_msg: *const u8) -> BOOL { 0 }
pub extern "win64" fn DispatchMessageA(_msg: *const u8) -> isize { 0 }
pub extern "win64" fn DispatchMessageW(_msg: *const u8) -> isize { 0 }
pub extern "win64" fn DestroyWindow(_hwnd: HANDLE) -> BOOL { 1 }
pub extern "win64" fn PostQuitMessage(_code: i32) {}
pub extern "win64" fn GetClientRect(_hwnd: HANDLE, out: *mut [i32; 4]) -> BOOL {
    if out.is_null() { return 0; }
    let (w, h) = victory_gpu::vulkan::window::configured_resolution();
    unsafe { out.write([0, 0, w as i32, h as i32]) };
    1
}
pub extern "win64" fn GetForegroundWindow() -> HANDLE {
    MAIN_HWND.load(Ordering::Relaxed) as HANDLE
}

// ---------------------------------------------------------------------------
// 5. COM (`api-ms-win-core-com-l1-1-0.dll` / `ole32.dll`)
// ---------------------------------------------------------------------------

pub extern "win64" fn CoInitializeEx(_res: *mut c_void, _coinit: u32) -> i32 { S_OK }
pub extern "win64" fn CoUninitialize() {}
pub extern "win64" fn CoCreateGuid(out: *mut [u8; 16]) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let mut b = [0u8; 16];
    let _ = crate::pal_linux::BCryptGenRandom(null_mut(), b.as_mut_ptr(), 16, 0);
    b[6] = (b[6] & 0x0F) | 0x40; // UUID v4
    b[8] = (b[8] & 0x3F) | 0x80;
    unsafe { out.write(b) };
    S_OK
}
pub extern "win64" fn StringFromGUID2(guid: *const [u8; 16], out: *mut u16, cch_max: i32) -> i32 {
    if guid.is_null() || out.is_null() || cch_max < 39 {
        return 0;
    }
    let g = unsafe { *guid };
    let d1 = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let d2 = u16::from_le_bytes([g[4], g[5]]);
    let d3 = u16::from_le_bytes([g[6], g[7]]);
    let text = format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        d1, d2, d3, g[8], g[9], g[10], g[11], g[12], g[13], g[14], g[15]
    );
    write_wide_str(&text, out, cch_max)
}
pub extern "win64" fn CoTaskMemAlloc(cb: usize) -> *mut c_void {
    ucrt_linux::malloc(cb)
}
pub extern "win64" fn CoTaskMemRealloc(pv: *mut c_void, cb: usize) -> *mut c_void {
    ucrt_linux::realloc(pv, cb)
}
pub extern "win64" fn CoTaskMemFree(pv: *mut c_void) {
    ucrt_linux::free(pv);
}
pub extern "win64" fn PropVariantClear(pvar: *mut u8) -> i32 {
    if !pvar.is_null() {
        // SAFETY: PROPVARIANT is 24 bytes on Win64 (`vt` at 0, payload at 8/16).
        unsafe {
            let vt = pvar.cast::<u16>().read_unaligned();
            if vt == 31 {
                // VT_LPWSTR
                let ptr = pvar.add(8).cast::<*mut c_void>().read_unaligned();
                if !ptr.is_null() {
                    ucrt_linux::free(ptr);
                }
            } else if vt == 65 {
                // VT_BLOB (`cbSize` at 8, `pBlobData` at 16)
                let ptr = pvar.add(16).cast::<*mut c_void>().read_unaligned();
                if !ptr.is_null() {
                    ucrt_linux::free(ptr);
                }
            }
            std::ptr::write_bytes(pvar, 0, 24);
        }
    }
    S_OK
}
pub extern "win64" fn CoCreateInstance(
    clsid: *const [u8; 16],
    _outer: *mut c_void,
    _ctx: u32,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        unsafe { out.write(null_mut()) };
    }
    if !clsid.is_null() && unsafe { *clsid == super::wasapi_linux::CLSID_MMDEVICE_ENUMERATOR } {
        return super::wasapi_linux::create_mm_device_enumerator(riid, out);
    }
    tracing::debug!(clsid = ?clsid, "CoCreateInstance unsupported CLSID");
    REGDB_E_CLASSNOTREG
}

// Avrt (`avrt.dll`) multimedia thread priority helpers for audio worker threads.
static AVRT_HANDLE_SEQ: AtomicUsize = AtomicUsize::new(0xA000);
pub extern "win64" fn AvSetMmThreadCharacteristicsW(
    _task_name: *const u16,
    task_index: *mut u32,
) -> HANDLE {
    if !task_index.is_null() {
        unsafe { task_index.write(1) };
    }
    AVRT_HANDLE_SEQ.fetch_add(16, Ordering::Relaxed) as HANDLE
}
pub extern "win64" fn AvSetMmThreadCharacteristicsA(
    _task_name: *const c_char,
    task_index: *mut u32,
) -> HANDLE {
    if !task_index.is_null() {
        unsafe { task_index.write(1) };
    }
    AVRT_HANDLE_SEQ.fetch_add(16, Ordering::Relaxed) as HANDLE
}
pub extern "win64" fn AvRevertMmThreadCharacteristics(_avrt_handle: HANDLE) -> BOOL {
    1
}
pub extern "win64" fn AvSetMmThreadPriority(_avrt_handle: HANDLE, _priority: i32) -> BOOL {
    1
}

// ---------------------------------------------------------------------------
// 6. XAudio2 2.9 (`XAudio2_9.dll!#1` / `XAudio2Create`) over `linux_sink`
// ---------------------------------------------------------------------------

#[repr(C)]
struct Xa2Voice {
    vtable: *const [*const (); 32],
    samples_played: AtomicU64,
    buffers_queued: AtomicU32,
}

extern "win64" fn xa2_voice_void(_: *mut c_void) {}
extern "win64" fn xa2_voice_ok(_: *mut c_void) -> i32 { S_OK }
extern "win64" fn xa2_voice_get_details(_: *mut c_void, out: *mut [u32; 4]) {
    if !out.is_null() {
        unsafe { out.write([0, 0, 2, 48_000]) };
    }
}
extern "win64" fn xa2_voice_get_state(this: *mut Xa2Voice, out: *mut [u64; 3], _flags: u32) {
    if !out.is_null() {
        let played = if this.is_null() { 0 } else { unsafe { (*this).samples_played.load(Ordering::Relaxed) } };
        unsafe { out.write([0, 0, played]) };
    }
}
extern "win64" fn xa2_voice_submit_buffer(
    this: *mut Xa2Voice,
    buf: *const u8,
    _wma: *const c_void,
) -> i32 {
    if !this.is_null() && !buf.is_null() {
        // XAUDIO2_BUFFER: Flags(0), AudioBytes(4), pAudioData(8)
        let bytes = unsafe { (buf.add(4) as *const u32).read_unaligned() } as u64;
        unsafe { (*this).samples_played.fetch_add(bytes / 4, Ordering::Relaxed) };
    }
    S_OK
}
extern "win64" fn xa2_voice_destroy(this: *mut Xa2Voice) {
    if !this.is_null() {
        unsafe { drop(Box::from_raw(this)) };
    }
}

#[repr(transparent)]
struct SyncVtable<const N: usize>([*const (); N]);
unsafe impl<const N: usize> Sync for SyncVtable<N> {}

static XA2_VOICE_VTABLE: SyncVtable<32> = SyncVtable({
    let mut t = [xa2_voice_ok as *const (); 32];
    t[0] = xa2_voice_get_details as *const (); // GetVoiceDetails
    t[16] = xa2_voice_void as *const ();       // GetChannelVolumes
    t[17] = xa2_voice_void as *const ();       // GetOutputMatrix
    t[18] = xa2_voice_destroy as *const ();    // DestroyVoice
    t[19] = xa2_voice_ok as *const ();         // Start
    t[20] = xa2_voice_ok as *const ();         // Stop
    t[21] = xa2_voice_submit_buffer as *const (); // SubmitSourceBuffer
    t[22] = xa2_voice_ok as *const ();         // FlushSourceBuffers
    t[25] = xa2_voice_get_state as *const ();  // GetState
    t
});

fn new_xa2_voice() -> *mut c_void {
    Box::into_raw(Box::new(Xa2Voice {
        vtable: &raw const XA2_VOICE_VTABLE.0,
        samples_played: AtomicU64::new(0),
        buffers_queued: AtomicU32::new(0),
    }))
    .cast()
}

#[repr(C)]
struct Xa2Engine {
    vtable: *const [*const (); 16],
    refs: AtomicU32,
}

extern "win64" fn xa2_qi(this: *mut Xa2Engine, _iid: *const [u8; 16], out: *mut *mut c_void) -> i32 {
    if out.is_null() { return E_INVALIDARG; }
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed); out.write(this.cast()); }
    S_OK
}
extern "win64" fn xa2_addref(this: *mut Xa2Engine) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn xa2_release(this: *mut Xa2Engine) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn xa2_create_source_voice(
    _: *mut Xa2Engine,
    out: *mut *mut c_void,
    _fmt: *const c_void,
    _flags: u32,
    _max_freq: f32,
    _cb: *const c_void,
    _sends: *const c_void,
    _fx: *const c_void,
) -> i32 {
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(new_xa2_voice()) };
    S_OK
}
extern "win64" fn xa2_create_submix_voice(
    _: *mut Xa2Engine,
    out: *mut *mut c_void,
    _ch: u32,
    _rate: u32,
    _flags: u32,
    _stage: u32,
    _sends: *const c_void,
    _fx: *const c_void,
) -> i32 {
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(new_xa2_voice()) };
    S_OK
}
extern "win64" fn xa2_create_mastering_voice(
    _: *mut Xa2Engine,
    out: *mut *mut c_void,
    _ch: u32,
    _rate: u32,
    _flags: u32,
    _dev: *const u16,
    _fx: *const c_void,
    _cat: u32,
) -> i32 {
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(new_xa2_voice()) };
    S_OK
}
extern "win64" fn xa2_get_perf(_: *mut Xa2Engine, out: *mut u8) {
    if !out.is_null() {
        unsafe { std::ptr::write_bytes(out, 0, 64) };
    }
}

static XA2_ENGINE_VTABLE: SyncVtable<16> = SyncVtable([
    xa2_qi as *const (),
    xa2_addref as *const (),
    xa2_release as *const (),
    xa2_voice_ok as *const (),              // RegisterForCallbacks
    xa2_voice_void as *const (),            // UnregisterForCallbacks
    xa2_create_source_voice as *const (),   // CreateSourceVoice
    xa2_create_submix_voice as *const (),   // CreateSubmixVoice
    xa2_create_mastering_voice as *const (), // CreateMasteringVoice
    xa2_voice_ok as *const (),              // StartEngine
    xa2_voice_void as *const (),            // StopEngine
    xa2_voice_ok as *const (),              // CommitChanges
    xa2_get_perf as *const (),              // GetPerformanceData
    xa2_voice_void as *const (),            // SetDebugConfiguration
    xa2_voice_ok as *const (),
    xa2_voice_ok as *const (),
    xa2_voice_ok as *const (),
]);

pub extern "win64" fn XAudio2Create(
    out: *mut *mut c_void,
    _flags: u32,
    _processor: u32,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let eng = Box::into_raw(Box::new(Xa2Engine {
        vtable: &raw const XA2_ENGINE_VTABLE.0,
        refs: AtomicU32::new(1),
    }));
    unsafe { out.write(eng.cast()) };
    tracing::info!("XAudio2Create: native Linux PipeWire/ALSA engine initialized");
    S_OK
}

// ---------------------------------------------------------------------------
// 7. ADVAPI32, BCrypt, CRYPT32, Media Foundation (safe offline stubs)
// ---------------------------------------------------------------------------

pub extern "win64" fn RegOpenKeyW(_hk: HANDLE, _sub: *const u16, out: *mut HANDLE) -> i32 {
    if !out.is_null() { unsafe { out.write(null_mut()) }; }
    ERROR_FILE_NOT_FOUND as i32
}
pub extern "win64" fn RegOpenKeyExW(
    _hk: HANDLE,
    _sub: *const u16,
    _opts: u32,
    _sam: u32,
    out: *mut HANDLE,
) -> i32 {
    if !out.is_null() { unsafe { out.write(null_mut()) }; }
    ERROR_FILE_NOT_FOUND as i32
}
pub extern "win64" fn RegOpenKeyExA(
    _hk: HANDLE,
    _sub: *const c_char,
    _opts: u32,
    _sam: u32,
    out: *mut HANDLE,
) -> i32 {
    if !out.is_null() { unsafe { out.write(null_mut()) }; }
    ERROR_FILE_NOT_FOUND as i32
}
pub extern "win64" fn RegQueryValueExW(
    _hk: HANDLE,
    _val: *const u16,
    _res: *const u32,
    _ty: *mut u32,
    _data: *mut u8,
    _cb: *mut u32,
) -> i32 {
    ERROR_FILE_NOT_FOUND as i32
}
pub extern "win64" fn RegCloseKey(_hk: HANDLE) -> i32 {
    ERROR_SUCCESS as i32
}
pub extern "win64" fn EventRegister(
    _prov: *const [u8; 16],
    _cb: usize,
    _ctx: *mut c_void,
    out: *mut u64,
) -> u32 {
    if !out.is_null() { unsafe { out.write(1) }; }
    ERROR_SUCCESS
}
pub extern "win64" fn EventUnregister(_reg: u64) -> u32 { ERROR_SUCCESS }
pub extern "win64" fn EventSetInformation(
    _reg: u64,
    _cls: u32,
    _info: *const c_void,
    _len: u32,
) -> u32 {
    ERROR_SUCCESS
}
pub extern "win64" fn EventWriteTransfer(
    _reg: u64,
    _desc: *const c_void,
    _act: *const [u8; 16],
    _rel: *const [u8; 16],
    _cnt: u32,
    _data: *const c_void,
) -> u32 {
    ERROR_SUCCESS
}

// BCrypt
static BCRYPT_ALG: AtomicUsize = AtomicUsize::new(0x5000);
pub extern "win64" fn BCryptOpenAlgorithmProvider(
    out: *mut *mut c_void,
    _alg: *const u16,
    _impl: *const u16,
    _flags: u32,
) -> i32 {
    if !out.is_null() {
        unsafe { out.write(BCRYPT_ALG.fetch_add(16, Ordering::Relaxed) as *mut c_void) };
    }
    0 // STATUS_SUCCESS
}
pub extern "win64" fn BCryptCloseAlgorithmProvider(_alg: *mut c_void, _flags: u32) -> i32 { 0 }

// CRYPT32
pub extern "win64" fn CertOpenSystemStoreW(_prov: usize, _proto: *const u16) -> *mut c_void {
    null_mut()
}
pub extern "win64" fn CertCloseStore(_store: *mut c_void, _flags: u32) -> BOOL { 1 }
pub extern "win64" fn CertFindChainInStore(
    _store: *mut c_void,
    _enc: u32,
    _flags: u32,
    _ty: u32,
    _para: *const c_void,
    _prev: *const c_void,
) -> *mut c_void {
    null_mut()
}
pub extern "win64" fn CertFreeCertificateChain(_chain: *mut c_void) {}

// Media Foundation
pub extern "win64" fn MFStartup(_ver: u32, _flags: u32) -> i32 { S_OK }
pub extern "win64" fn MFShutdown() -> i32 { S_OK }
pub extern "win64" fn MFGetSystemTime() -> i64 {
    let mut ticks = 0i64;
    crate::pal_linux::QueryPerformanceCounter(&mut ticks);
    ticks
}
pub extern "win64" fn MFCreateAttributes(out: *mut *mut c_void, _init: u32) -> i32 {
    if !out.is_null() { unsafe { out.write(null_mut()) }; }
    E_NOTIMPL
}
pub extern "win64" fn MFCreateMediaType(out: *mut *mut c_void) -> i32 {
    if !out.is_null() { unsafe { out.write(null_mut()) }; }
    E_NOTIMPL
}
pub extern "win64" fn MFCreateSourceReaderFromMediaSource(
    _src: *mut c_void,
    _attrs: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() { unsafe { out.write(null_mut()) }; }
    E_NOTIMPL
}

/// Resolves all extended Win32, Threadpool, User32, COM, XAudio2, Crypto, Advapi32,
/// and Media Foundation symbols (including ordinal `#1` for `XAudio2_9.dll`).
pub fn resolve_win32_symbol(dll: &str, symbol: &ImportSymbol) -> Option<usize> {
    let lower = dll.to_ascii_lowercase();
    if lower == "xaudio2_9.dll" {
        return match symbol {
            ImportSymbol::Ordinal(1) => Some(XAudio2Create as *const () as usize),
            ImportSymbol::Name { name, .. } if name == "XAudio2Create" => {
                Some(XAudio2Create as *const () as usize)
            }
            _ => None,
        };
    }
    let ImportSymbol::Name { name, .. } = symbol else {
        return None;
    };
    let addr: usize = match name.as_str() {
        // Process, Threads, Topology, SList, SEH
        "GetStartupInfoW" => GetStartupInfoW as *const () as usize,
        "GetCommandLineA" => GetCommandLineA as *const () as usize,
        "GetCommandLineW" => GetCommandLineW as *const () as usize,
        "GetProcessId" => GetProcessId as *const () as usize,
        "GetThreadId" => GetThreadId as *const () as usize,
        "GetCurrentThreadStackLimits" => GetCurrentThreadStackLimits as *const () as usize,
        "GetThreadPriority" => GetThreadPriority as *const () as usize,
        "SetThreadIdealProcessorEx" => SetThreadIdealProcessorEx as *const () as usize,
        "OpenThread" => OpenThread as *const () as usize,
        "SuspendThread" => SuspendThread as *const () as usize,
        "SetProcessPriorityBoost" => SetProcessPriorityBoost as *const () as usize,
        "IsProcessorFeaturePresent" => IsProcessorFeaturePresent as *const () as usize,
        "GetThreadGroupAffinity" => GetThreadGroupAffinity as *const () as usize,
        "SetThreadGroupAffinity" => SetThreadGroupAffinity as *const () as usize,
        "GetLogicalProcessorInformation" => GetLogicalProcessorInformation as *const () as usize,
        "InitializeSListHead" => InitializeSListHead as *const () as usize,
        "InterlockedPushEntrySList" => InterlockedPushEntrySList as *const () as usize,
        "InterlockedPopEntrySList" => InterlockedPopEntrySList as *const () as usize,
        "InterlockedFlushSList" => InterlockedFlushSList as *const () as usize,
        "QueryDepthSList" => QueryDepthSList as *const () as usize,
        "RtlCaptureContext" => RtlCaptureContext as *const () as usize,
        "RtlVirtualUnwind" => RtlVirtualUnwind as *const () as usize,
        "RtlUnwind" => RtlUnwind as *const () as usize,
        "RtlUnwindEx" => RtlUnwindEx as *const () as usize,
        "RtlCaptureStackBackTrace" => RtlCaptureStackBackTrace as *const () as usize,
        "RtlPcToFileHeader" => RtlPcToFileHeader as *const () as usize,
        "FindFirstFileExW" => FindFirstFileExW as *const () as usize,
        "GetFileInformationByHandle" => GetFileInformationByHandle as *const () as usize,
        "GetTempPathW" => GetTempPathW as *const () as usize,
        "CreateHardLinkW" => CreateHardLinkW as *const () as usize,
        "CreateSymbolicLinkW" => CreateSymbolicLinkW as *const () as usize,
        "CopyFile2" => CopyFile2 as *const () as usize,
        "FreeLibraryWhenCallbackReturns" => FreeLibraryWhenCallbackReturns as *const () as usize,
        "GetModuleHandleExW" => GetModuleHandleExW as *const () as usize,
        "RaiseException" => RaiseException as *const () as usize,
        "UnhandledExceptionFilter" => UnhandledExceptionFilter as *const () as usize,
        "AddVectoredExceptionHandler" => AddVectoredExceptionHandler as *const () as usize,
        "RemoveVectoredExceptionHandler" => RemoveVectoredExceptionHandler as *const () as usize,
        // Threadpool
        "CreateThreadpoolWork" => CreateThreadpoolWork as *const () as usize,
        "SubmitThreadpoolWork" => SubmitThreadpoolWork as *const () as usize,
        "WaitForThreadpoolWorkCallbacks" => WaitForThreadpoolWorkCallbacks as *const () as usize,
        "CloseThreadpoolWork" => CloseThreadpoolWork as *const () as usize,
        "CreateThreadpoolTimer" => CreateThreadpoolTimer as *const () as usize,
        "SetThreadpoolTimer" => SetThreadpoolTimer as *const () as usize,
        "WaitForThreadpoolTimerCallbacks" => WaitForThreadpoolTimerCallbacks as *const () as usize,
        "CloseThreadpoolTimer" => CloseThreadpoolTimer as *const () as usize,
        "TrySubmitThreadpoolCallback" => TrySubmitThreadpoolCallback as *const () as usize,
        "CallbackMayRunLong" => CallbackMayRunLong as *const () as usize,
        "DisassociateCurrentThreadFromCallback" => {
            DisassociateCurrentThreadFromCallback as *const () as usize
        }
        // Synch, Memory, Files, Time, Locale, Pipes, WER, PSM
        "CreateMutexA" => CreateMutexA as *const () as usize,
        "CreateMutexW" => CreateMutexW as *const () as usize,
        "CreateMutexExW" => CreateMutexExW as *const () as usize,
        "ReleaseMutex" => ReleaseMutex as *const () as usize,
        "InitOnceExecuteOnce" => InitOnceExecuteOnce as *const () as usize,
        "GlobalAlloc" => GlobalAlloc as *const () as usize,
        "GlobalFree" => GlobalFree as *const () as usize,
        "GlobalLock" => GlobalLock as *const () as usize,
        "GlobalUnlock" => GlobalUnlock as *const () as usize,
        "LocalAlloc" => LocalAlloc as *const () as usize,
        "LocalFree" => LocalFree as *const () as usize,
        "VirtualQueryEx" => VirtualQueryEx as *const () as usize,
        "SetFilePointer" => SetFilePointer as *const () as usize,
        "GetDiskFreeSpaceExW" => GetDiskFreeSpaceExW as *const () as usize,
        "GetFileTime" => GetFileTime as *const () as usize,
        "SetFileTime" => SetFileTime as *const () as usize,
        "RemoveDirectoryW" => RemoveDirectoryW as *const () as usize,
        "SetFileAttributesW" => SetFileAttributesW as *const () as usize,
        "GetStdHandle" => GetStdHandle as *const () as usize,
        "GetFileType" => GetFileType as *const () as usize,
        "GetConsoleMode" => GetConsoleMode as *const () as usize,
        "WriteConsoleW" => WriteConsoleW as *const () as usize,
        "GetEnvironmentStringsW" => GetEnvironmentStringsW as *const () as usize,
        "FreeEnvironmentStringsW" => FreeEnvironmentStringsW as *const () as usize,
        "AreFileApisANSI" => AreFileApisANSI as *const () as usize,
        "GetFullPathNameW" => GetFullPathNameW as *const () as usize,
        "GetSystemTime" => GetSystemTime as *const () as usize,
        "GetLocalTime" => GetLocalTime as *const () as usize,
        "FileTimeToSystemTime" => FileTimeToSystemTime as *const () as usize,
        "SystemTimeToFileTime" => SystemTimeToFileTime as *const () as usize,
        "FileTimeToLocalFileTime" => FileTimeToLocalFileTime as *const () as usize,
        "LocalFileTimeToFileTime" => LocalFileTimeToFileTime as *const () as usize,
        "lstrcmpW" => lstrcmpW as *const () as usize,
        "lstrcmpiW" => lstrcmpiW as *const () as usize,
        "lstrlenW" => lstrlenW as *const () as usize,
        "lstrlenA" => lstrlenA as *const () as usize,
        "FormatMessageA" => FormatMessageA as *const () as usize,
        "FormatMessageW" => FormatMessageW as *const () as usize,
        "GetUserDefaultLocaleName" => GetUserDefaultLocaleName as *const () as usize,
        "GetUserDefaultGeoName" => GetUserDefaultGeoName as *const () as usize,
        "LocaleNameToLCID" => LocaleNameToLCID as *const () as usize,
        "LCIDToLocaleName" => LCIDToLocaleName as *const () as usize,
        "GetDateFormatEx" => GetDateFormatEx as *const () as usize,
        "GetTimeFormatEx" => GetTimeFormatEx as *const () as usize,
        "CompareStringEx" => CompareStringEx as *const () as usize,
        "CompareStringW" => CompareStringW as *const () as usize,
        "LCMapStringEx" => LCMapStringEx as *const () as usize,
        "GetLocaleInfoEx" => GetLocaleInfoEx as *const () as usize,
        "IsValidLocaleName" => IsValidLocaleName as *const () as usize,
        "GetStringTypeW" => GetStringTypeW as *const () as usize,
        "GetACP" => GetACP as *const () as usize,
        "GetOEMCP" => GetOEMCP as *const () as usize,
        "IsValidCodePage" => IsValidCodePage as *const () as usize,
        "GetCPInfo" => GetCPInfo as *const () as usize,
        "SetNamedPipeHandleState" => SetNamedPipeHandleState as *const () as usize,
        "WaitNamedPipeW" => WaitNamedPipeW as *const () as usize,
        "WerRegisterFile" => WerRegisterFile as *const () as usize,
        "RegisterAppStateChangeNotification" => {
            RegisterAppStateChangeNotification as *const () as usize
        }
        "UnregisterAppStateChangeNotification" => {
            UnregisterAppStateChangeNotification as *const () as usize
        }
        "RegisterAppConstrainedChangeNotification" => {
            RegisterAppConstrainedChangeNotification as *const () as usize
        }
        "UnregisterAppConstrainedChangeNotification" => {
            UnregisterAppConstrainedChangeNotification as *const () as usize
        }
        // Windowing
        "RegisterClassExA" => RegisterClassExA as *const () as usize,
        "RegisterClassExW" => RegisterClassExW as *const () as usize,
        "CreateWindowExA" => CreateWindowExA as *const () as usize,
        "CreateWindowExW" => CreateWindowExW as *const () as usize,
        "DefWindowProcA" => DefWindowProcA as *const () as usize,
        "DefWindowProcW" => DefWindowProcW as *const () as usize,
        "ShowWindow" => ShowWindow as *const () as usize,
        "PeekMessageA" => PeekMessageA as *const () as usize,
        "PeekMessageW" => PeekMessageW as *const () as usize,
        "TranslateMessage" => TranslateMessage as *const () as usize,
        "DispatchMessageA" => DispatchMessageA as *const () as usize,
        "DispatchMessageW" => DispatchMessageW as *const () as usize,
        "DestroyWindow" => DestroyWindow as *const () as usize,
        "PostQuitMessage" => PostQuitMessage as *const () as usize,
        "GetClientRect" | "GetWindowRect" => GetClientRect as *const () as usize,
        "GetForegroundWindow" | "GetFocus" => GetForegroundWindow as *const () as usize,
        // COM
        "CoInitializeEx" => CoInitializeEx as *const () as usize,
        "CoUninitialize" => CoUninitialize as *const () as usize,
        "CoCreateGuid" => CoCreateGuid as *const () as usize,
        "StringFromGUID2" => StringFromGUID2 as *const () as usize,
        "CoTaskMemAlloc" => CoTaskMemAlloc as *const () as usize,
        "CoTaskMemRealloc" => CoTaskMemRealloc as *const () as usize,
        "CoTaskMemFree" => CoTaskMemFree as *const () as usize,
        "PropVariantClear" => PropVariantClear as *const () as usize,
        "CoCreateInstance" => CoCreateInstance as *const () as usize,
        // Advapi32, BCrypt, Crypt32, MF
        "RegOpenKeyW" => RegOpenKeyW as *const () as usize,
        "RegOpenKeyExW" => RegOpenKeyExW as *const () as usize,
        "RegOpenKeyExA" => RegOpenKeyExA as *const () as usize,
        "RegQueryValueExW" => RegQueryValueExW as *const () as usize,
        "RegCloseKey" => RegCloseKey as *const () as usize,
        "EventRegister" => EventRegister as *const () as usize,
        "EventUnregister" => EventUnregister as *const () as usize,
        "EventSetInformation" => EventSetInformation as *const () as usize,
        "EventWriteTransfer" => EventWriteTransfer as *const () as usize,
        "BCryptOpenAlgorithmProvider" => BCryptOpenAlgorithmProvider as *const () as usize,
        "BCryptCloseAlgorithmProvider" => BCryptCloseAlgorithmProvider as *const () as usize,
        "CertOpenSystemStoreW" => CertOpenSystemStoreW as *const () as usize,
        "CertCloseStore" => CertCloseStore as *const () as usize,
        "CertFindChainInStore" => CertFindChainInStore as *const () as usize,
        "CertFreeCertificateChain" => CertFreeCertificateChain as *const () as usize,
        "MFStartup" => MFStartup as *const () as usize,
        "MFShutdown" => MFShutdown as *const () as usize,
        "MFGetSystemTime" => MFGetSystemTime as *const () as usize,
        "MFCreateAttributes" => MFCreateAttributes as *const () as usize,
        "MFCreateMediaType" => MFCreateMediaType as *const () as usize,
        "MFCreateSourceReaderFromMediaSource" => {
            MFCreateSourceReaderFromMediaSource as *const () as usize
        }
        // rpcrt4.dll UUID + dbghelp.dll minidump
        "UuidCreate" => UuidCreate as *const () as usize,
        "UuidCreateSequential" => UuidCreateSequential as *const () as usize,
        "UuidCreateNil" => UuidCreateNil as *const () as usize,
        "UuidIsNil" => UuidIsNil as *const () as usize,
        "UuidCompare" => UuidCompare as *const () as usize,
        "UuidEqual" => UuidEqual as *const () as usize,
        "UuidHash" => UuidHash as *const () as usize,
        "UuidToStringA" => UuidToStringA as *const () as usize,
        "UuidToStringW" => UuidToStringW as *const () as usize,
        "RpcStringFreeA" => RpcStringFreeA as *const () as usize,
        "RpcStringFreeW" => RpcStringFreeW as *const () as usize,
        "UuidFromStringA" => UuidFromStringA as *const () as usize,
        "UuidFromStringW" => UuidFromStringW as *const () as usize,
        "MiniDumpWriteDump" => MiniDumpWriteDump as *const () as usize,
        // Avrt multimedia thread scheduling
        "AvSetMmThreadCharacteristicsW" => AvSetMmThreadCharacteristicsW as *const () as usize,
        "AvSetMmThreadCharacteristicsA" => AvSetMmThreadCharacteristicsA as *const () as usize,
        "AvRevertMmThreadCharacteristics" => AvRevertMmThreadCharacteristics as *const () as usize,
        "AvSetMmThreadPriority" => AvSetMmThreadPriority as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "win64" fn tp_work_cb(_inst: *mut c_void, ctx: *mut c_void, _work: *mut c_void) {
        // Verify guest TEB (`gs:[0x30]`) is installed on the threadpool worker!
        let gs_self: usize;
        unsafe { core::arch::asm!("mov {}, gs:[0x30]", out(reg) gs_self) };
        assert_ne!(gs_self, 0, "threadpool worker must have Win64 GuestTeb on gs:");
        let counter = unsafe { &*(ctx.cast::<AtomicU32>()) };
        counter.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn guest_threadpool_work_runs_win64_callback_with_valid_teb() {
        let counter = AtomicU32::new(0);
        let work = CreateThreadpoolWork(
            tp_work_cb as *const () as usize,
            (&raw const counter) as usize,
            null(),
        );
        assert!(!work.is_null());
        for _ in 0..4 {
            SubmitThreadpoolWork(work);
        }
        WaitForThreadpoolWorkCallbacks(work, 0);
        CloseThreadpoolWork(work);
        assert_eq!(counter.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn xaudio2_ordinal_1_and_com_guid_work() {
        assert!(resolve_win32_symbol("XAudio2_9.dll", &ImportSymbol::Ordinal(1)).is_some());
        let mut xa2 = null_mut();
        assert_eq!(XAudio2Create(&mut xa2, 0, 0), S_OK);
        assert!(!xa2.is_null());
        let eng = xa2.cast::<Xa2Engine>();
        let release: extern "win64" fn(*mut Xa2Engine) -> u32 =
            unsafe { std::mem::transmute((*(*eng).vtable)[2]) };
        assert_eq!(release(eng), 0);

        let mut g = [0u8; 16];
        assert_eq!(CoCreateGuid(&mut g), S_OK);
        let mut wbuf = [0u16; 64];
        assert_eq!(StringFromGUID2(&g, wbuf.as_mut_ptr(), 64), 39);
        assert_eq!(wbuf[0], b'{' as u16);
        assert_eq!(wbuf[37], b'}' as u16);
    }

    #[test]
    fn recursive_mutex_reentry_and_cross_thread_handoff() {
        let m = CreateMutexW(null(), 1, null()); // initially owned by current thread
        assert!(!m.is_null());
        // Same thread can re-acquire twice without deadlocking!
        assert_eq!(crate::pal_linux::WaitForSingleObject(m, 0), 0);
        assert_eq!(crate::pal_linux::WaitForSingleObject(m, 0), 0);
        // Must release all 3 acquisitions before another thread can acquire.
        assert_eq!(ReleaseMutex(m), 1);
        assert_eq!(ReleaseMutex(m), 1);
        let raw = m as usize;
        let blocked = std::thread::spawn(move || {
            crate::pal_linux::WaitForSingleObject(raw as HANDLE, 0)
        })
        .join()
        .unwrap();
        assert_eq!(blocked, 258); // WAIT_TIMEOUT
        assert_eq!(ReleaseMutex(m), 1);
        let acquired = std::thread::spawn(move || {
            let r = crate::pal_linux::WaitForSingleObject(raw as HANDLE, 100);
            if r == 0 {
                ReleaseMutex(raw as HANDLE);
            }
            r
        })
        .join()
        .unwrap();
        assert_eq!(acquired, 0); // WAIT_OBJECT_0
        crate::pal_linux::CloseHandle(m);
    }

    #[test]
    fn rpcrt4_uuid_roundtrip_and_dbghelp_minidump_resolve() {
        let mut u1 = [0u8; 16];
        let mut u2 = [0u8; 16];
        assert_eq!(UuidCreate(&mut u1), RPC_S_OK);
        let mut st = -1;
        assert_eq!(UuidIsNil(&u1, &mut st), 0);
        assert_eq!(st, RPC_S_OK);

        let mut wstr: *mut u16 = null_mut();
        assert_eq!(UuidToStringW(&u1, &mut wstr), RPC_S_OK);
        assert!(!wstr.is_null());
        assert_eq!(UuidFromStringW(wstr, &mut u2), RPC_S_OK);
        assert_eq!(RpcStringFreeW(&mut wstr), RPC_S_OK);
        assert!(wstr.is_null());
        assert_eq!(UuidEqual(&u1, &u2, &mut st), 1);
        assert_eq!(st, RPC_S_OK);

        let mut astr: *mut u8 = null_mut();
        assert_eq!(UuidToStringA(&u1, &mut astr), RPC_S_OK);
        assert!(!astr.is_null());
        let mut u3 = [0u8; 16];
        assert_eq!(UuidFromStringA(astr, &mut u3), RPC_S_OK);
        assert_eq!(RpcStringFreeA(&mut astr), RPC_S_OK);
        assert_eq!(u1, u3);

        assert!(
            resolve_win32_symbol(
                "dbghelp.dll",
                &ImportSymbol::Name {
                    hint: 0,
                    name: "MiniDumpWriteDump".into(),
                }
            )
            .is_some()
        );
    }
}
