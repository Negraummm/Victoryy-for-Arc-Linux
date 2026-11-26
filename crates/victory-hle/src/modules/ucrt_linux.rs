//! Native Linux Universal C Runtime (`api-ms-win-crt-*` / `ucrtbase.dll`) +
//! `vcruntime140` fallback shims using strict Microsoft x64 ABI (`extern "win64"`).
//!
//! ABI invariants strictly enforced here:
//! - Every guest-callable function uses `extern "win64"`.
//! - `wchar_t` on Windows/Xbox is 16-bit UTF-16 (`u16`), NEVER Linux glibc's
//!   32-bit `wchar_t`: every `wcs*`, `isw*`, `tow*`, `_wfopen`, `_wstat64`,
//!   and wide printf/scanf operates directly on `*const u16`/`*mut u16`.
//! - Guest callbacks (`_initterm`, `_initterm_e`, `qsort`, `bsearch`, `onexit`)
//!   are ALWAYS invoked as `extern "win64" fn(...)`.
//! - Win64 `va_list` is a contiguous array of 8-byte slots (`*const u64`), NOT
//!   System V's register-save `va_list`.

#![allow(non_snake_case, non_camel_case_types)]
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use super::files;

// ---------------------------------------------------------------------------
// Thread-local CRT errno
// ---------------------------------------------------------------------------

thread_local! {
    static CRT_ERRNO: UnsafeCell<i32> = const { UnsafeCell::new(0) };
    static CRT_DOSERRNO: UnsafeCell<u32> = const { UnsafeCell::new(0) };
    static STRTOK_CTX: UnsafeCell<*mut c_char> = const { UnsafeCell::new(null_mut()) };
    static WCSTOK_CTX: UnsafeCell<*mut u16> = const { UnsafeCell::new(null_mut()) };
    static GMTIME_BUF: UnsafeCell<MsvcTm> = const { UnsafeCell::new(MsvcTm::ZERO) };
    static LOCALTIME_BUF: UnsafeCell<MsvcTm> = const { UnsafeCell::new(MsvcTm::ZERO) };
}

#[inline]
fn set_crt_errno(e: i32) {
    CRT_ERRNO.with(|c| unsafe { *c.get() = e });
}

#[inline]
fn get_crt_errno() -> i32 {
    CRT_ERRNO.with(|c| unsafe { *c.get() })
}

pub extern "win64" fn _errno() -> *mut i32 {
    CRT_ERRNO.with(|c| c.get())
}
pub extern "win64" fn __doserrno() -> *mut u32 {
    CRT_DOSERRNO.with(|c| c.get())
}
pub extern "win64" fn _set_errno(val: i32) -> i32 {
    set_crt_errno(val);
    0
}
pub extern "win64" fn _get_errno(out: *mut i32) -> i32 {
    if out.is_null() {
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    unsafe { out.write(get_crt_errno()) };
    0
}

// ---------------------------------------------------------------------------
// 1. Runtime & Startup (argv, env, _initterm, onexit, atexit, SEH filters)
// ---------------------------------------------------------------------------

struct ArgvState {
    argc: i32,
    argv_ptr: *mut *mut c_char,
    wargv_ptr: *mut *mut u16,
    cmdline_a: *mut c_char,
    cmdline_w: *mut u16,
    env_a: *mut *mut c_char,
    env_w: *mut *mut u16,
    _keep: Vec<Vec<u8>>,
}
unsafe impl Send for ArgvState {}
unsafe impl Sync for ArgvState {}

static ARGV_STATE: OnceLock<Mutex<ArgvState>> = OnceLock::new();

fn argv_state() -> &'static Mutex<ArgvState> {
    ARGV_STATE.get_or_init(|| {
        let exe = crate::runtime::main_image()
            .and_then(crate::runtime::image_path)
            .and_then(|p| p.file_name().map(|n| format!("G:\\{}", n.to_string_lossy())))
            .unwrap_or_else(|| "G:\\game.exe".to_owned());
        let cmdline_str = format!("\"{exe}\"");

        let mut arg0_a: Vec<u8> = exe.as_bytes().to_vec();
        arg0_a.push(0);
        let arg0_a_ptr = arg0_a.as_mut_ptr().cast::<c_char>();

        let mut arg0_w: Vec<u16> = exe.encode_utf16().chain([0]).collect();
        let arg0_w_ptr = arg0_w.as_mut_ptr();

        let mut cmd_a: Vec<u8> = cmdline_str.as_bytes().to_vec();
        cmd_a.push(0);
        let cmd_a_ptr = cmd_a.as_mut_ptr().cast::<c_char>();

        let mut cmd_w: Vec<u16> = cmdline_str.encode_utf16().chain([0]).collect();
        let cmd_w_ptr = cmd_w.as_mut_ptr();

        let argv_arr: Box<[*mut c_char; 2]> = Box::new([arg0_a_ptr, null_mut()]);
        let argv_ptr = Box::into_raw(argv_arr).cast::<*mut c_char>();

        let wargv_arr: Box<[*mut u16; 2]> = Box::new([arg0_w_ptr, null_mut()]);
        let wargv_ptr = Box::into_raw(wargv_arr).cast::<*mut u16>();

        let env_a_arr: Box<[*mut c_char; 1]> = Box::new([null_mut()]);
        let env_a = Box::into_raw(env_a_arr).cast::<*mut c_char>();

        let env_w_arr: Box<[*mut u16; 1]> = Box::new([null_mut()]);
        let env_w = Box::into_raw(env_w_arr).cast::<*mut u16>();

        let arg0_w_bytes: Vec<u8> = unsafe {
            let cap = arg0_w.capacity() * 2;
            let len = arg0_w.len() * 2;
            let ptr = arg0_w.as_mut_ptr().cast::<u8>();
            std::mem::forget(arg0_w);
            Vec::from_raw_parts(ptr, len, cap)
        };
        let cmd_w_bytes: Vec<u8> = unsafe {
            let cap = cmd_w.capacity() * 2;
            let len = cmd_w.len() * 2;
            let ptr = cmd_w.as_mut_ptr().cast::<u8>();
            std::mem::forget(cmd_w);
            Vec::from_raw_parts(ptr, len, cap)
        };

        Mutex::new(ArgvState {
            argc: 1,
            argv_ptr,
            wargv_ptr,
            cmdline_a: cmd_a_ptr,
            cmdline_w: cmd_w_ptr,
            env_a,
            env_w,
            _keep: vec![arg0_a, cmd_a, arg0_w_bytes, cmd_w_bytes],
        })
    })
}

pub fn command_line_a_ptr() -> *const c_char {
    argv_state().lock().unwrap_or_else(|e| e.into_inner()).cmdline_a
}

pub fn command_line_w_ptr() -> *const u16 {
    argv_state().lock().unwrap_or_else(|e| e.into_inner()).cmdline_w
}

pub extern "win64" fn __p___argc() -> *mut i32 {
    let mut g = argv_state().lock().unwrap_or_else(|e| e.into_inner());
    &raw mut g.argc
}
pub extern "win64" fn __p___argv() -> *mut *mut *mut c_char {
    let mut g = argv_state().lock().unwrap_or_else(|e| e.into_inner());
    &raw mut g.argv_ptr
}
pub extern "win64" fn __p___wargv() -> *mut *mut *mut u16 {
    let mut g = argv_state().lock().unwrap_or_else(|e| e.into_inner());
    &raw mut g.wargv_ptr
}
pub extern "win64" fn _get_narrow_winmain_command_line() -> *mut c_char {
    argv_state().lock().unwrap_or_else(|e| e.into_inner()).cmdline_a
}
pub extern "win64" fn _get_wide_winmain_command_line() -> *mut u16 {
    argv_state().lock().unwrap_or_else(|e| e.into_inner()).cmdline_w
}
pub extern "win64" fn _configure_narrow_argv(_mode: i32) -> i32 {
    let _ = argv_state();
    0
}
pub extern "win64" fn _configure_wide_argv(_mode: i32) -> i32 {
    let _ = argv_state();
    0
}
pub extern "win64" fn _initialize_narrow_environment() -> i32 {
    let _ = argv_state();
    0
}
pub extern "win64" fn _initialize_wide_environment() -> i32 {
    let _ = argv_state();
    0
}
pub extern "win64" fn _get_initial_narrow_environment() -> *mut *mut c_char {
    argv_state().lock().unwrap_or_else(|e| e.into_inner()).env_a
}
pub extern "win64" fn _get_initial_wide_environment() -> *mut *mut u16 {
    argv_state().lock().unwrap_or_else(|e| e.into_inner()).env_w
}
pub extern "win64" fn __p__environ() -> *mut *mut *mut c_char {
    let mut g = argv_state().lock().unwrap_or_else(|e| e.into_inner());
    &raw mut g.env_a
}
pub extern "win64" fn __p__wenviron() -> *mut *mut *mut u16 {
    let mut g = argv_state().lock().unwrap_or_else(|e| e.into_inner());
    &raw mut g.env_w
}

/// Calls every non-null `void (*)(void)` initializer in `[first, last)` using Microsoft x64 ABI.
pub extern "win64" fn _initterm(first: *const usize, last: *const usize) {
    if first.is_null() || last.is_null() || first >= last {
        return;
    }
    let mut cur = first;
    while cur < last {
        let addr = unsafe { cur.read() };
        if addr != 0 {
            type InitFn = unsafe extern "win64" fn();
            let f: InitFn = unsafe { std::mem::transmute(addr) };
            unsafe { f() };
        }
        cur = unsafe { cur.add(1) };
    }
}

/// Calls every non-null `int (*)(void)` initializer in `[first, last)` until one returns non-zero.
pub extern "win64" fn _initterm_e(first: *const usize, last: *const usize) -> i32 {
    if first.is_null() || last.is_null() || first >= last {
        return 0;
    }
    let mut cur = first;
    while cur < last {
        let addr = unsafe { cur.read() };
        if addr != 0 {
            type InitFnE = unsafe extern "win64" fn() -> i32;
            let f: InitFnE = unsafe { std::mem::transmute(addr) };
            let rc = unsafe { f() };
            if rc != 0 {
                return rc;
            }
        }
        cur = unsafe { cur.add(1) };
    }
    0
}

#[repr(C)]
pub struct OnexitTable {
    first: *mut usize,
    last: *mut usize,
    end: *mut usize,
}

static ONEXIT_TABLES: LazyLock<Mutex<HashMap<usize, Vec<usize>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static GLOBAL_ATEXIT: LazyLock<Mutex<Vec<usize>>> = LazyLock::new(|| Mutex::new(Vec::new()));

pub extern "win64" fn _initialize_onexit_table(table: *mut OnexitTable) -> i32 {
    if table.is_null() {
        return -1;
    }
    unsafe {
        (*table).first = null_mut();
        (*table).last = null_mut();
        (*table).end = null_mut();
    }
    ONEXIT_TABLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(table as usize, Vec::new());
    0
}

pub extern "win64" fn _register_onexit_function(table: *mut OnexitTable, func: usize) -> i32 {
    if table.is_null() {
        return -1;
    }
    if func != 0 {
        ONEXIT_TABLES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(table as usize)
            .or_default()
            .push(func);
    }
    0
}

pub extern "win64" fn _execute_onexit_table(table: *mut OnexitTable) -> i32 {
    if table.is_null() {
        return -1;
    }
    let funcs = ONEXIT_TABLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(table as usize))
        .unwrap_or_default();
    for addr in funcs.into_iter().rev() {
        if addr != 0 {
            type OnexitFn = unsafe extern "win64" fn() -> i32;
            let f: OnexitFn = unsafe { std::mem::transmute(addr) };
            unsafe {
                let _ = f();
            }
        }
    }
    0
}

pub extern "win64" fn _crt_atexit(func: usize) -> i32 {
    if func != 0 {
        GLOBAL_ATEXIT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(func);
    }
    0
}
pub extern "win64" fn _crt_at_quick_exit(func: usize) -> i32 {
    _crt_atexit(func)
}
pub extern "win64" fn _register_thread_local_exe_atexit_callback(_cb: usize) {}
pub extern "win64" fn _seh_filter_exe(_code: u32, _info: *const c_void) -> i32 {
    0 // EXCEPTION_CONTINUE_SEARCH
}
pub extern "win64" fn _seh_filter_dll(_code: u32, _info: *const c_void) -> i32 {
    0
}
pub extern "win64" fn _set_app_type(_ty: i32) {}
pub extern "win64" fn _set_invalid_parameter_handler(handler: usize) -> usize {
    static HANDLER: AtomicUsize = AtomicUsize::new(0);
    HANDLER.swap(handler, Ordering::SeqCst)
}
pub extern "win64" fn _set_thread_local_invalid_parameter_handler(handler: usize) -> usize {
    _set_invalid_parameter_handler(handler)
}
pub extern "win64" fn _invalid_parameter_noinfo() {}
pub extern "win64" fn _invalid_parameter_noinfo_noreturn() -> ! {
    tracing::error!("UCRT _invalid_parameter_noinfo_noreturn called");
    std::process::abort()
}
pub extern "win64" fn _cexit() {
    let funcs: Vec<usize> = GLOBAL_ATEXIT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .drain(..)
        .collect();
    for addr in funcs.into_iter().rev() {
        type AtexitFn = unsafe extern "win64" fn();
        let f: AtexitFn = unsafe { std::mem::transmute(addr) };
        unsafe { f() };
    }
}
pub extern "win64" fn _c_exit() {}
pub extern "win64" fn _exit(code: i32) -> ! {
    victory_gpu::pipeline::save_pipeline_cache();
    std::process::exit(code)
}
pub extern "win64" fn quick_exit(code: i32) -> ! {
    _exit(code)
}
pub extern "win64" fn _Exit(code: i32) -> ! {
    _exit(code)
}
pub extern "win64" fn terminate() -> ! {
    tracing::error!("UCRT terminate() called");
    std::process::abort()
}
pub extern "win64" fn set_terminate(h: usize) -> usize {
    static TERM: AtomicUsize = AtomicUsize::new(0);
    TERM.swap(h, Ordering::SeqCst)
}
pub extern "win64" fn _invoke_watson(
    _expr: *const u16,
    _func: *const u16,
    _file: *const u16,
    _line: u32,
    _res: usize,
) -> ! {
    tracing::error!("UCRT _invoke_watson called");
    std::process::abort()
}
pub extern "win64" fn _wassert(msg: *const u16, file: *const u16, line: u32) {
    let m = read_utf16(msg);
    let f = read_utf16(file);
    tracing::error!(file = %f, line, message = %m, "guest _wassert failed");
}
pub extern "win64" fn _assert(msg: *const c_char, file: *const c_char, line: u32) {
    let m = read_cstr(msg);
    let f = read_cstr(file);
    tracing::error!(file = %f, line, message = %m, "guest _assert failed");
}
pub extern "win64" fn strerror(err: i32) -> *const c_char {
    unsafe { libc::strerror(err) }
}
pub extern "win64" fn strerror_s(buf: *mut c_char, size: usize, err: i32) -> i32 {
    if buf.is_null() || size == 0 {
        return libc::EINVAL;
    }
    let s = unsafe { CStr::from_ptr(libc::strerror(err)) }.to_bytes();
    let n = s.len().min(size - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf.cast(), n);
        *buf.add(n) = 0;
    }
    0
}
pub extern "win64" fn signal(_sig: i32, _handler: usize) -> usize {
    0
}
pub extern "win64" fn raise(_sig: i32) -> i32 {
    0
}
pub extern "win64" fn _beginthreadex(
    sa: *const c_void,
    stack_size: u32,
    start: usize,
    arg: usize,
    initflag: u32,
    thrdaddr: *mut u32,
) -> *mut c_void {
    crate::pal_linux::CreateThread(sa, stack_size as usize, start, arg, initflag, thrdaddr)
}
pub extern "win64" fn _endthreadex(_retval: u32) {}

// ---------------------------------------------------------------------------
// 2. Heap (`api-ms-win-crt-heap-l1-1-0.dll`)
// ---------------------------------------------------------------------------

static NEW_MODE: AtomicI32 = AtomicI32::new(0);

pub extern "win64" fn malloc(size: usize) -> *mut c_void {
    unsafe { libc::malloc(size.max(1)) }
}
pub extern "win64" fn calloc(count: usize, size: usize) -> *mut c_void {
    unsafe { libc::calloc(count.max(1), size.max(1)) }
}
pub extern "win64" fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    unsafe { libc::realloc(ptr, size.max(1)) }
}
pub extern "win64" fn _recalloc(ptr: *mut c_void, count: usize, size: usize) -> *mut c_void {
    let total = count.saturating_mul(size);
    if ptr.is_null() {
        return calloc(count, size);
    }
    let old = unsafe { libc::malloc_usable_size(ptr) };
    let new_p = unsafe { libc::realloc(ptr, total.max(1)) };
    if !new_p.is_null() && total > old {
        unsafe { std::ptr::write_bytes(new_p.cast::<u8>().add(old), 0, total - old) };
    }
    new_p
}
pub extern "win64" fn free(ptr: *mut c_void) {
    if !ptr.is_null() {
        unsafe { libc::free(ptr) };
    }
}
pub extern "win64" fn _msize(ptr: *mut c_void) -> usize {
    if ptr.is_null() {
        0
    } else {
        unsafe { libc::malloc_usable_size(ptr) }
    }
}
pub extern "win64" fn _callnewh(_size: usize) -> i32 {
    0
}
pub extern "win64" fn _set_new_mode(mode: i32) -> i32 {
    NEW_MODE.swap(mode, Ordering::SeqCst)
}
pub extern "win64" fn _query_new_mode() -> i32 {
    NEW_MODE.load(Ordering::SeqCst)
}
pub extern "win64" fn _set_new_handler(handler: usize) -> usize {
    static HANDLER: AtomicUsize = AtomicUsize::new(0);
    HANDLER.swap(handler, Ordering::SeqCst)
}
pub extern "win64" fn __strncnt(s: *const c_char, count: usize) -> usize {
    strnlen(s, count)
}
pub extern "win64" fn fgetwc(stream: *mut c_void) -> u16 {
    let c = fgetc(stream);
    if c < 0 { 0xFFFF } else { c as u16 }
}
pub extern "win64" fn fputwc(c: u16, stream: *mut c_void) -> u16 {
    if fputc((c & 0xFF) as i32, stream) < 0 { 0xFFFF } else { c }
}
pub extern "win64" fn ungetwc(c: u16, stream: *mut c_void) -> u16 {
    if c == 0xFFFF { return 0xFFFF; }
    if ungetc((c & 0xFF) as i32, stream) < 0 { 0xFFFF } else { c }
}
pub extern "win64" fn _wrename(old: *const u16, new: *const u16) -> i32 {
    if old.is_null() || new.is_null() { return -1; }
    let a = resolve_crt_path(&read_utf16(old));
    let b = resolve_crt_path(&read_utf16(new));
    files::invalidate_dir_cache(&a);
    files::invalidate_dir_cache(&b);
    if std::fs::rename(&a, &b).is_ok() { 0 } else { -1 }
}
pub extern "win64" fn _wchdir(path: *const u16) -> i32 {
    if path.is_null() { return -1; }
    let p = resolve_crt_path(&read_utf16(path));
    if std::env::set_current_dir(&p).is_ok() { 0 } else { -1 }
}
pub extern "win64" fn _wrmdir(path: *const u16) -> i32 {
    if path.is_null() { return -1; }
    let p = resolve_crt_path(&read_utf16(path));
    files::invalidate_dir_cache(&p);
    if std::fs::remove_dir(&p).is_ok() { 0 } else { -1 }
}
pub extern "win64" fn _wgetcwd(buf: *mut u16, maxlen: i32) -> *mut u16 {
    let cwd = std::env::current_dir()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "G:\\".into());
    let units: Vec<u16> = cwd.encode_utf16().chain([0]).collect();
    if buf.is_null() {
        let alloc_len = (maxlen.max(0) as usize).max(units.len());
        let p = malloc(alloc_len * 2).cast::<u16>();
        if !p.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), p, units.len()) };
        }
        return p;
    }
    if maxlen <= 0 || units.len() > maxlen as usize {
        set_crt_errno(libc::ERANGE);
        return null_mut();
    }
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len()) };
    buf
}
pub extern "win64" fn _Gettnames() -> *mut c_void { calloc(1, 64) }
pub extern "win64" fn _W_Gettnames() -> *mut c_void { calloc(1, 64) }
pub extern "win64" fn _Wcsftime(
    buf: *mut u16,
    max: usize,
    fmt: *const u16,
    tm: *const MsvcTm,
    _loc: *mut c_void,
) -> usize {
    if buf.is_null() || max == 0 || fmt.is_null() || tm.is_null() {
        return 0;
    }
    let fmt_c = CString::new(read_utf16(fmt)).unwrap_or_default();
    let mut tmp = vec![0i8; max * 4 + 16];
    let n = strftime(tmp.as_mut_ptr(), tmp.len(), fmt_c.as_ptr(), tm);
    if n == 0 {
        return 0;
    }
    let text = read_cstr(tmp.as_ptr());
    let units: Vec<u16> = text.encode_utf16().collect();
    if units.len() >= max {
        return 0;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        *buf.add(units.len()) = 0;
    }
    units.len()
}
pub extern "win64" fn ___lc_locale_name_func() -> *const *const u16 {
    static EN_US: [u16; 6] = [b'e' as u16, b'n' as u16, b'-' as u16, b'U' as u16, b'S' as u16, 0];
    #[repr(transparent)]
    struct SyncPtrs([*const u16; 6]);
    unsafe impl Sync for SyncPtrs {}
    static NAMES: SyncPtrs = SyncPtrs([EN_US.as_ptr(); 6]);
    NAMES.0.as_ptr()
}
pub extern "win64" fn _aligned_malloc(size: usize, align: usize) -> *mut c_void {
    let a = align.max(size_of::<*mut c_void>()).next_power_of_two();
    let mut ptr: *mut c_void = null_mut();
    if unsafe { libc::posix_memalign(&mut ptr, a, size.max(1)) } == 0 {
        ptr
    } else {
        null_mut()
    }
}
pub extern "win64" fn _aligned_realloc(
    mem: *mut c_void,
    size: usize,
    align: usize,
) -> *mut c_void {
    let new_p = _aligned_malloc(size, align);
    if !new_p.is_null() && !mem.is_null() {
        let old = unsafe { libc::malloc_usable_size(mem) };
        unsafe { std::ptr::copy_nonoverlapping(mem.cast::<u8>(), new_p.cast::<u8>(), old.min(size)) };
        unsafe { libc::free(mem) };
    }
    new_p
}
pub extern "win64" fn _aligned_free(ptr: *mut c_void) {
    free(ptr);
}

// ---------------------------------------------------------------------------
// 3. Memory, Narrow String & UTF-16 Wide String (`u16`!) + Ctype
// ---------------------------------------------------------------------------

fn read_cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

pub fn read_utf16(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe {
        let len = (0..).take_while(|&i| *p.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(p, len))
    }
}

pub extern "win64" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    if n > 0 && !dst.is_null() && !src.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst.cast::<u8>(), n) };
    }
    dst
}
pub extern "win64" fn memcpy_s(
    dst: *mut c_void,
    dst_sz: usize,
    src: *const c_void,
    count: usize,
) -> i32 {
    if count == 0 {
        return 0;
    }
    if dst.is_null() || src.is_null() || count > dst_sz {
        if !dst.is_null() && dst_sz > 0 {
            unsafe { std::ptr::write_bytes(dst.cast::<u8>(), 0, dst_sz) };
        }
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    memcpy(dst, src, count);
    0
}
pub extern "win64" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    if n > 0 && !dst.is_null() && !src.is_null() {
        unsafe { std::ptr::copy(src.cast::<u8>(), dst.cast::<u8>(), n) };
    }
    dst
}
pub extern "win64" fn memmove_s(
    dst: *mut c_void,
    dst_sz: usize,
    src: *const c_void,
    count: usize,
) -> i32 {
    if count == 0 {
        return 0;
    }
    if dst.is_null() || src.is_null() || count > dst_sz {
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    memmove(dst, src, count);
    0
}
pub extern "win64" fn memset(dst: *mut c_void, c: i32, n: usize) -> *mut c_void {
    if n > 0 && !dst.is_null() {
        unsafe { std::ptr::write_bytes(dst.cast::<u8>(), c as u8, n) };
    }
    dst
}
pub extern "win64" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
    if n == 0 || a == b {
        return 0;
    }
    unsafe { libc::memcmp(a, b, n) }
}
pub extern "win64" fn memchr(s: *const c_void, c: i32, n: usize) -> *const c_void {
    if s.is_null() || n == 0 {
        return null();
    }
    unsafe { libc::memchr(s, c, n) }
}
pub extern "win64" fn _memicmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    if a.is_null() || b.is_null() {
        return 0;
    }
    for i in 0..n {
        let ca = unsafe { *a.add(i) }.to_ascii_lowercase();
        let cb = unsafe { *b.add(i) }.to_ascii_lowercase();
        if ca != cb {
            return (ca as i32) - (cb as i32);
        }
    }
    0
}

// Narrow strings
pub extern "win64" fn strlen(s: *const c_char) -> usize {
    if s.is_null() { 0 } else { unsafe { libc::strlen(s) } }
}
pub extern "win64" fn strnlen(s: *const c_char, max: usize) -> usize {
    if s.is_null() { 0 } else { unsafe { libc::strnlen(s, max) } }
}
pub extern "win64" fn strcmp(a: *const c_char, b: *const c_char) -> i32 {
    unsafe { libc::strcmp(a, b) }
}
pub extern "win64" fn strncmp(a: *const c_char, b: *const c_char, n: usize) -> i32 {
    unsafe { libc::strncmp(a, b, n) }
}
pub extern "win64" fn _stricmp(a: *const c_char, b: *const c_char) -> i32 {
    unsafe { libc::strcasecmp(a, b) }
}
pub extern "win64" fn _strnicmp(a: *const c_char, b: *const c_char, n: usize) -> i32 {
    unsafe { libc::strncasecmp(a, b, n) }
}
pub extern "win64" fn _stricmp_l(a: *const c_char, b: *const c_char, _loc: *mut c_void) -> i32 {
    _stricmp(a, b)
}
pub extern "win64" fn _strnicmp_l(
    a: *const c_char,
    b: *const c_char,
    n: usize,
    _loc: *mut c_void,
) -> i32 {
    _strnicmp(a, b, n)
}
pub extern "win64" fn strcoll(a: *const c_char, b: *const c_char) -> i32 {
    strcmp(a, b)
}
pub extern "win64" fn _strcoll_l(a: *const c_char, b: *const c_char, _loc: *mut c_void) -> i32 {
    strcmp(a, b)
}
pub extern "win64" fn _stricoll(a: *const c_char, b: *const c_char) -> i32 {
    _stricmp(a, b)
}
pub extern "win64" fn strcpy(dst: *mut c_char, src: *const c_char) -> *mut c_char {
    unsafe { libc::strcpy(dst, src) }
}
pub extern "win64" fn strcpy_s(dst: *mut c_char, dst_sz: usize, src: *const c_char) -> i32 {
    if dst.is_null() || dst_sz == 0 {
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    let len = strlen(src);
    if len + 1 > dst_sz {
        unsafe { *dst = 0 };
        set_crt_errno(libc::ERANGE);
        return libc::ERANGE;
    }
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len + 1) };
    0
}
pub extern "win64" fn strncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char {
    unsafe { libc::strncpy(dst, src, n) }
}
pub extern "win64" fn strncpy_s(
    dst: *mut c_char,
    dst_sz: usize,
    src: *const c_char,
    count: usize,
) -> i32 {
    const TRUNCATE: usize = usize::MAX;
    if dst.is_null() || dst_sz == 0 {
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    if count == 0 {
        unsafe { *dst = 0 };
        return 0;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    let src_len = strnlen(src, if count == TRUNCATE { dst_sz } else { count });
    if count == TRUNCATE {
        let copy = src_len.min(dst_sz - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, copy);
            *dst.add(copy) = 0;
        }
        return if src_len >= dst_sz { 80 /* STRUNCATE */ } else { 0 };
    }
    if src_len + 1 > dst_sz {
        unsafe { *dst = 0 };
        set_crt_errno(libc::ERANGE);
        return libc::ERANGE;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, src_len);
        *dst.add(src_len) = 0;
    }
    0
}
pub extern "win64" fn strcat(dst: *mut c_char, src: *const c_char) -> *mut c_char {
    unsafe { libc::strcat(dst, src) }
}
pub extern "win64" fn strcat_s(dst: *mut c_char, dst_sz: usize, src: *const c_char) -> i32 {
    if dst.is_null() || src.is_null() || dst_sz == 0 {
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    let dlen = strnlen(dst, dst_sz);
    let slen = strlen(src);
    if dlen + slen + 1 > dst_sz {
        unsafe { *dst = 0 };
        set_crt_errno(libc::ERANGE);
        return libc::ERANGE;
    }
    unsafe { std::ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}
pub extern "win64" fn strncat(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char {
    unsafe { libc::strncat(dst, src, n) }
}
pub extern "win64" fn strncat_s(
    dst: *mut c_char,
    dst_sz: usize,
    src: *const c_char,
    count: usize,
) -> i32 {
    if dst.is_null() || src.is_null() || dst_sz == 0 {
        return libc::EINVAL;
    }
    let dlen = strnlen(dst, dst_sz);
    let avail = dst_sz.saturating_sub(dlen + 1);
    let slen = strnlen(src, count.min(avail));
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    0
}
pub extern "win64" fn strchr(s: *const c_char, c: i32) -> *const c_char {
    if s.is_null() { null() } else { unsafe { libc::strchr(s, c) } }
}
pub extern "win64" fn strrchr(s: *const c_char, c: i32) -> *const c_char {
    if s.is_null() { null() } else { unsafe { libc::strrchr(s, c) } }
}
pub extern "win64" fn strstr(h: *const c_char, n: *const c_char) -> *const c_char {
    if h.is_null() || n.is_null() { null() } else { unsafe { libc::strstr(h, n) } }
}
pub extern "win64" fn strpbrk(s: *const c_char, accept: *const c_char) -> *const c_char {
    if s.is_null() || accept.is_null() { null() } else { unsafe { libc::strpbrk(s, accept) } }
}
pub extern "win64" fn strspn(s: *const c_char, accept: *const c_char) -> usize {
    if s.is_null() || accept.is_null() { 0 } else { unsafe { libc::strspn(s, accept) } }
}
pub extern "win64" fn strcspn(s: *const c_char, reject: *const c_char) -> usize {
    if s.is_null() || reject.is_null() { 0 } else { unsafe { libc::strcspn(s, reject) } }
}
pub extern "win64" fn strtok_s(
    str_in: *mut c_char,
    delim: *const c_char,
    ctx: *mut *mut c_char,
) -> *mut c_char {
    if delim.is_null() || ctx.is_null() {
        return null_mut();
    }
    let mut p = if !str_in.is_null() {
        str_in
    } else {
        unsafe { *ctx }
    };
    if p.is_null() {
        return null_mut();
    }
    unsafe {
        p = p.add(libc::strspn(p, delim));
        if *p == 0 {
            *ctx = null_mut();
            return null_mut();
        }
        let end = p.add(libc::strcspn(p, delim));
        if *end == 0 {
            *ctx = null_mut();
        } else {
            *end = 0;
            *ctx = end.add(1);
        }
    }
    p
}
pub extern "win64" fn strtok(s: *mut c_char, delim: *const c_char) -> *mut c_char {
    STRTOK_CTX.with(|c| strtok_s(s, delim, c.get()))
}
pub extern "win64" fn _strdup(s: *const c_char) -> *mut c_char {
    if s.is_null() {
        return null_mut();
    }
    let len = strlen(s) + 1;
    let out = malloc(len).cast::<c_char>();
    if !out.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(s, out, len) };
    }
    out
}
pub extern "win64" fn strxfrm(dst: *mut c_char, src: *const c_char, n: usize) -> usize {
    let len = strlen(src);
    if !dst.is_null() && n > 0 {
        let copy = len.min(n - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, copy);
            *dst.add(copy) = 0;
        }
    }
    len
}
pub extern "win64" fn _strxfrm_l(
    dst: *mut c_char,
    src: *const c_char,
    n: usize,
    _loc: *mut c_void,
) -> usize {
    strxfrm(dst, src, n)
}

// Wide strings — strictly UTF-16 (`u16`), NEVER glibc 32-bit `wchar_t`!
pub extern "win64" fn wcslen(s: *const u16) -> usize {
    if s.is_null() {
        return 0;
    }
    unsafe { (0..).take_while(|&i| *s.add(i) != 0).count() }
}
pub extern "win64" fn wcsnlen(s: *const u16, max: usize) -> usize {
    if s.is_null() {
        return 0;
    }
    unsafe { (0..max).take_while(|&i| *s.add(i) != 0).count() }
}
pub extern "win64" fn wcscmp(mut a: *const u16, mut b: *const u16) -> i32 {
    unsafe {
        loop {
            let ca = *a;
            let cb = *b;
            if ca != cb || ca == 0 {
                return (ca as i32) - (cb as i32);
            }
            a = a.add(1);
            b = b.add(1);
        }
    }
}
pub extern "win64" fn wcsncmp(a: *const u16, b: *const u16, n: usize) -> i32 {
    unsafe {
        for i in 0..n {
            let ca = *a.add(i);
            let cb = *b.add(i);
            if ca != cb || ca == 0 {
                return (ca as i32) - (cb as i32);
            }
        }
    }
    0
}
#[inline]
fn utf16_lower(c: u16) -> u16 {
    if (b'A' as u16..=b'Z' as u16).contains(&c) {
        c + 32
    } else {
        c
    }
}
pub extern "win64" fn _wcsicmp(mut a: *const u16, mut b: *const u16) -> i32 {
    unsafe {
        loop {
            let ca = utf16_lower(*a);
            let cb = utf16_lower(*b);
            if ca != cb || ca == 0 {
                return (ca as i32) - (cb as i32);
            }
            a = a.add(1);
            b = b.add(1);
        }
    }
}
pub extern "win64" fn _wcsnicmp(a: *const u16, b: *const u16, n: usize) -> i32 {
    unsafe {
        for i in 0..n {
            let ca = utf16_lower(*a.add(i));
            let cb = utf16_lower(*b.add(i));
            if ca != cb || ca == 0 {
                return (ca as i32) - (cb as i32);
            }
        }
    }
    0
}
pub extern "win64" fn wcscoll(a: *const u16, b: *const u16) -> i32 {
    wcscmp(a, b)
}
pub extern "win64" fn _wcsicoll(a: *const u16, b: *const u16) -> i32 {
    _wcsicmp(a, b)
}
pub extern "win64" fn wcscpy(dst: *mut u16, src: *const u16) -> *mut u16 {
    let n = wcslen(src) + 1;
    unsafe { std::ptr::copy_nonoverlapping(src, dst, n) };
    dst
}
pub extern "win64" fn wcscpy_s(dst: *mut u16, dst_sz: usize, src: *const u16) -> i32 {
    if dst.is_null() || src.is_null() || dst_sz == 0 {
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    let len = wcslen(src);
    if len + 1 > dst_sz {
        unsafe { *dst = 0 };
        set_crt_errno(libc::ERANGE);
        return libc::ERANGE;
    }
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len + 1) };
    0
}
pub extern "win64" fn wcsncpy(dst: *mut u16, src: *const u16, n: usize) -> *mut u16 {
    unsafe {
        let mut ended = false;
        for i in 0..n {
            if !ended {
                let c = *src.add(i);
                *dst.add(i) = c;
                if c == 0 {
                    ended = true;
                }
            } else {
                *dst.add(i) = 0;
            }
        }
    }
    dst
}
pub extern "win64" fn wcsncpy_s(
    dst: *mut u16,
    dst_sz: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    const TRUNCATE: usize = usize::MAX;
    if dst.is_null() || dst_sz == 0 {
        return libc::EINVAL;
    }
    if count == 0 {
        unsafe { *dst = 0 };
        return 0;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        return libc::EINVAL;
    }
    let slen = wcsnlen(src, if count == TRUNCATE { dst_sz } else { count });
    if count == TRUNCATE {
        let copy = slen.min(dst_sz - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, copy);
            *dst.add(copy) = 0;
        }
        return if slen >= dst_sz { 80 } else { 0 };
    }
    if slen + 1 > dst_sz {
        unsafe { *dst = 0 };
        return libc::ERANGE;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, slen);
        *dst.add(slen) = 0;
    }
    0
}
pub extern "win64" fn wcscat(dst: *mut u16, src: *const u16) -> *mut u16 {
    let dlen = wcslen(dst);
    let slen = wcslen(src);
    unsafe { std::ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    dst
}
pub extern "win64" fn wcscat_s(dst: *mut u16, dst_sz: usize, src: *const u16) -> i32 {
    if dst.is_null() || src.is_null() || dst_sz == 0 {
        set_crt_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    let dlen = wcsnlen(dst, dst_sz);
    let slen = wcslen(src);
    if dlen + slen + 1 > dst_sz {
        unsafe { *dst = 0 };
        set_crt_errno(libc::ERANGE);
        return libc::ERANGE;
    }
    unsafe { std::ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}
pub extern "win64" fn wcsncat(dst: *mut u16, src: *const u16, n: usize) -> *mut u16 {
    let dlen = wcslen(dst);
    let slen = wcsnlen(src, n);
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    dst
}
pub extern "win64" fn wcsncat_s(
    dst: *mut u16,
    dst_sz: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if dst.is_null() || src.is_null() || dst_sz == 0 {
        return libc::EINVAL;
    }
    let dlen = wcsnlen(dst, dst_sz);
    let avail = dst_sz.saturating_sub(dlen + 1);
    let slen = wcsnlen(src, count.min(avail));
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    0
}
pub extern "win64" fn wcschr(s: *const u16, c: u16) -> *const u16 {
    if s.is_null() {
        return null();
    }
    unsafe {
        let mut p = s;
        loop {
            if *p == c {
                return p;
            }
            if *p == 0 {
                return null();
            }
            p = p.add(1);
        }
    }
}
pub extern "win64" fn wcsrchr(s: *const u16, c: u16) -> *const u16 {
    if s.is_null() {
        return null();
    }
    unsafe {
        let mut last = null();
        let mut p = s;
        loop {
            if *p == c {
                last = p;
            }
            if *p == 0 {
                return last;
            }
            p = p.add(1);
        }
    }
}
pub extern "win64" fn wcsstr(h: *const u16, n: *const u16) -> *const u16 {
    if h.is_null() || n.is_null() {
        return null();
    }
    let nlen = wcslen(n);
    if nlen == 0 {
        return h;
    }
    let hlen = wcslen(h);
    if nlen > hlen {
        return null();
    }
    unsafe {
        let hs = std::slice::from_raw_parts(h, hlen);
        let ns = std::slice::from_raw_parts(n, nlen);
        hs.windows(nlen)
            .position(|w| w == ns)
            .map_or(null(), |pos| h.add(pos))
    }
}
pub extern "win64" fn wcspbrk(s: *const u16, accept: *const u16) -> *const u16 {
    if s.is_null() || accept.is_null() {
        return null();
    }
    let alen = wcslen(accept);
    let aslice = unsafe { std::slice::from_raw_parts(accept, alen) };
    unsafe {
        let mut p = s;
        while *p != 0 {
            if aslice.contains(&*p) {
                return p;
            }
            p = p.add(1);
        }
    }
    null()
}
pub extern "win64" fn wcstok_s(
    str_in: *mut u16,
    delim: *const u16,
    ctx: *mut *mut u16,
) -> *mut u16 {
    if delim.is_null() || ctx.is_null() {
        return null_mut();
    }
    let dlen = wcslen(delim);
    let dslice = unsafe { std::slice::from_raw_parts(delim, dlen) };
    let mut p = if !str_in.is_null() {
        str_in
    } else {
        unsafe { *ctx }
    };
    if p.is_null() {
        return null_mut();
    }
    unsafe {
        while *p != 0 && dslice.contains(&*p) {
            p = p.add(1);
        }
        if *p == 0 {
            *ctx = null_mut();
            return null_mut();
        }
        let start = p;
        while *p != 0 && !dslice.contains(&*p) {
            p = p.add(1);
        }
        if *p == 0 {
            *ctx = null_mut();
        } else {
            *p = 0;
            *ctx = p.add(1);
        }
        start
    }
}
pub extern "win64" fn wcstok(s: *mut u16, delim: *const u16, ctx: *mut *mut u16) -> *mut u16 {
    if !ctx.is_null() {
        wcstok_s(s, delim, ctx)
    } else {
        WCSTOK_CTX.with(|c| wcstok_s(s, delim, c.get()))
    }
}
pub extern "win64" fn _wcsdup(s: *const u16) -> *mut u16 {
    if s.is_null() {
        return null_mut();
    }
    let n = wcslen(s) + 1;
    let out = malloc(n * 2).cast::<u16>();
    if !out.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(s, out, n) };
    }
    out
}
pub extern "win64" fn wmemcpy(dst: *mut u16, src: *const u16, n: usize) -> *mut u16 {
    if n > 0 {
        unsafe { std::ptr::copy_nonoverlapping(src, dst, n) };
    }
    dst
}
pub extern "win64" fn wmemmove(dst: *mut u16, src: *const u16, n: usize) -> *mut u16 {
    if n > 0 {
        unsafe { std::ptr::copy(src, dst, n) };
    }
    dst
}
pub extern "win64" fn wmemset(dst: *mut u16, c: u16, n: usize) -> *mut u16 {
    for i in 0..n {
        unsafe { *dst.add(i) = c };
    }
    dst
}
pub extern "win64" fn wmemcmp(a: *const u16, b: *const u16, n: usize) -> i32 {
    for i in 0..n {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb {
            return (ca as i32) - (cb as i32);
        }
    }
    0
}
pub extern "win64" fn wmemchr(s: *const u16, c: u16, n: usize) -> *const u16 {
    for i in 0..n {
        if unsafe { *s.add(i) } == c {
            return unsafe { s.add(i) };
        }
    }
    null()
}

// Ctype (ASCII C-locale)
pub extern "win64" fn isalnum(c: i32) -> i32 { i32::from((c as u8).is_ascii_alphanumeric() && (0..=255).contains(&c)) }
pub extern "win64" fn isalpha(c: i32) -> i32 { i32::from((c as u8).is_ascii_alphabetic() && (0..=255).contains(&c)) }
pub extern "win64" fn isblank(c: i32) -> i32 { i32::from(c == b' ' as i32 || c == b'\t' as i32) }
pub extern "win64" fn iscntrl(c: i32) -> i32 { i32::from((c as u8).is_ascii_control() && (0..=255).contains(&c)) }
pub extern "win64" fn isdigit(c: i32) -> i32 { i32::from((c as u8).is_ascii_digit() && (0..=255).contains(&c)) }
pub extern "win64" fn isgraph(c: i32) -> i32 { i32::from((c as u8).is_ascii_graphic() && (0..=255).contains(&c)) }
pub extern "win64" fn islower(c: i32) -> i32 { i32::from((c as u8).is_ascii_lowercase() && (0..=255).contains(&c)) }
pub extern "win64" fn isprint(c: i32) -> i32 { i32::from((0x20..=0x7E).contains(&c)) }
pub extern "win64" fn ispunct(c: i32) -> i32 { i32::from((c as u8).is_ascii_punctuation() && (0..=255).contains(&c)) }
pub extern "win64" fn isspace(c: i32) -> i32 { i32::from(matches!(c, 0x20 | 0x09..=0x0D)) }
pub extern "win64" fn isupper(c: i32) -> i32 { i32::from((c as u8).is_ascii_uppercase() && (0..=255).contains(&c)) }
pub extern "win64" fn isxdigit(c: i32) -> i32 { i32::from((c as u8).is_ascii_hexdigit() && (0..=255).contains(&c)) }
pub extern "win64" fn tolower(c: i32) -> i32 { if (b'A' as i32..=b'Z' as i32).contains(&c) { c + 32 } else { c } }
pub extern "win64" fn toupper(c: i32) -> i32 { if (b'a' as i32..=b'z' as i32).contains(&c) { c - 32 } else { c } }
pub extern "win64" fn _tolower_l(c: i32, _loc: *mut c_void) -> i32 { tolower(c) }
pub extern "win64" fn _toupper_l(c: i32, _loc: *mut c_void) -> i32 { toupper(c) }
pub extern "win64" fn iswalnum(c: u16) -> i32 { isalnum(c as i32) }
pub extern "win64" fn iswalpha(c: u16) -> i32 { isalpha(c as i32) }
pub extern "win64" fn iswcntrl(c: u16) -> i32 { iscntrl(c as i32) }
pub extern "win64" fn iswdigit(c: u16) -> i32 { isdigit(c as i32) }
pub extern "win64" fn iswgraph(c: u16) -> i32 { isgraph(c as i32) }
pub extern "win64" fn iswlower(c: u16) -> i32 { islower(c as i32) }
pub extern "win64" fn iswprint(c: u16) -> i32 { isprint(c as i32) }
pub extern "win64" fn iswpunct(c: u16) -> i32 { ispunct(c as i32) }
pub extern "win64" fn iswspace(c: u16) -> i32 { isspace(c as i32) }
pub extern "win64" fn iswupper(c: u16) -> i32 { isupper(c as i32) }
pub extern "win64" fn iswxdigit(c: u16) -> i32 { isxdigit(c as i32) }
pub extern "win64" fn towlower(c: u16) -> u16 { tolower(c as i32) as u16 }
pub extern "win64" fn towupper(c: u16) -> u16 { toupper(c as i32) as u16 }

static PCTYPE_TABLE: LazyLock<[u16; 257]> = LazyLock::new(|| {
    let mut t = [0u16; 257];
    // MSVC ctype masks: _UPPER=1, _LOWER=2, _DIGIT=4, _SPACE=8, _PUNCT=0x10,
    // _CONTROL=0x20, _BLANK=0x40, _HEX=0x80, _ALPHA=0x103.
    for i in 0..256usize {
        let mut m = 0u16;
        let b = i as u8;
        if b.is_ascii_uppercase() { m |= 0x01 | 0x100; }
        if b.is_ascii_lowercase() { m |= 0x02 | 0x100; }
        if b.is_ascii_digit() { m |= 0x04; }
        if matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r') { m |= 0x08; }
        if b.is_ascii_punctuation() { m |= 0x10; }
        if b.is_ascii_control() { m |= 0x20; }
        if b == b' ' || b == b'\t' { m |= 0x40; }
        if b.is_ascii_hexdigit() { m |= 0x80; }
        t[i + 1] = m;
    }
    t
});
pub extern "win64" fn __pctype_func() -> *const u16 {
    unsafe { PCTYPE_TABLE.as_ptr().add(1) }
}
pub extern "win64" fn _isctype(c: i32, mask: i32) -> i32 {
    if (-1..256).contains(&c) {
        i32::from((PCTYPE_TABLE[(c + 1) as usize] & (mask as u16)) != 0)
    } else {
        0
    }
}
pub extern "win64" fn _isctype_l(c: i32, mask: i32, _loc: *mut c_void) -> i32 {
    _isctype(c, mask)
}
pub extern "win64" fn ___mb_cur_max_func() -> i32 {
    1
}
pub extern "win64" fn ___mb_cur_max_l_func(_loc: *mut c_void) -> i32 {
    1
}

// ---------------------------------------------------------------------------
// 4. Stdio, Filesystem & Win64 `va_list` Formatter / Scanner
// ---------------------------------------------------------------------------

/// Layout matching MSVC `_iobuf` header (`__acrt_iob_func` returns `FILE*`).
#[repr(C)]
pub struct GuestFile {
    _ptr: *mut u8,
    _cnt: i32,
    _pad0: u32,
    _base: *mut u8,
    _flag: i32,
    _file: i32,
    _charbuf: i32,
    _bufsiz: i32,
    _tmpfname: *mut u8,
}

enum StreamBacking {
    Stdin,
    Stdout,
    Stderr,
    Host(File),
}

struct StreamEntry {
    backing: StreamBacking,
    eof: bool,
    err: bool,
    unget: Option<u8>,
}

static STD_STREAMS: LazyLock<[usize; 3]> = LazyLock::new(|| {
    let make = |fd: i32| {
        Box::into_raw(Box::new(GuestFile {
            _ptr: null_mut(),
            _cnt: 0,
            _pad0: 0,
            _base: null_mut(),
            _flag: 0,
            _file: fd,
            _charbuf: 0,
            _bufsiz: 0,
            _tmpfname: null_mut(),
        })) as usize
    };
    let arr = [make(0), make(1), make(2)];
    let mut map = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    map.insert(arr[0], StreamEntry { backing: StreamBacking::Stdin, eof: false, err: false, unget: None });
    map.insert(arr[1], StreamEntry { backing: StreamBacking::Stdout, eof: false, err: false, unget: None });
    map.insert(arr[2], StreamEntry { backing: StreamBacking::Stderr, eof: false, err: false, unget: None });
    arr
});

static STREAMS: LazyLock<Mutex<HashMap<usize, StreamEntry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static CRT_FDS: LazyLock<Mutex<HashMap<i32, File>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_CRT_FD: AtomicI32 = AtomicI32::new(3);
static COMMODE: AtomicI32 = AtomicI32::new(0);
static FMODE: AtomicI32 = AtomicI32::new(0x4000); // _O_TEXT

pub extern "win64" fn __acrt_iob_func(idx: u32) -> *mut c_void {
    let arr = &*STD_STREAMS;
    arr.get(idx as usize).copied().unwrap_or(arr[1]) as *mut c_void
}
pub extern "win64" fn __p__commode() -> *mut i32 {
    (&raw const COMMODE).cast::<i32>().cast_mut()
}
pub extern "win64" fn _set_fmode(mode: i32) -> i32 {
    FMODE.store(mode, Ordering::SeqCst);
    0
}
pub extern "win64" fn _get_fmode(out: *mut i32) -> i32 {
    if !out.is_null() {
        unsafe { out.write(FMODE.load(Ordering::SeqCst)) };
    }
    0
}
pub extern "win64" fn _get_stream_buffer_pointers(
    _stream: *mut c_void,
    _base: *mut *mut *mut c_char,
    _ptr: *mut *mut *mut c_char,
    _cnt: *mut *mut i32,
) -> i32 {
    libc::EINVAL
}

fn open_mode_options(mode: &str) -> OpenOptions {
    let mut o = OpenOptions::new();
    let plus = mode.contains('+');
    if mode.starts_with('r') {
        o.read(true);
        if plus {
            o.write(true);
        }
    } else if mode.starts_with('w') {
        o.write(true).create(true).truncate(true);
        if plus {
            o.read(true);
        }
    } else if mode.starts_with('a') {
        o.append(true).create(true);
        if plus {
            o.read(true);
        }
    } else {
        o.read(true);
    }
    o
}

fn resolve_crt_path(raw: &str) -> PathBuf {
    let direct = files::translate_path(raw);
    if direct.exists() || (raw.len() >= 2 && raw.as_bytes()[1] == b':') || raw.starts_with('/') {
        return direct;
    }
    // Relative path fallback against G:\ (the console's title working drive).
    let on_g = files::translate_path(&format!("G:\\{raw}"));
    if on_g.exists() {
        on_g
    } else {
        direct
    }
}

fn fopen_impl(path_str: &str, mode_str: &str) -> *mut c_void {
    let resolved = resolve_crt_path(path_str);
    let opts = open_mode_options(mode_str);
    if (mode_str.starts_with('w') || mode_str.starts_with('a'))
        && let Some(parent) = resolved.parent()
    {
        let _ = std::fs::create_dir_all(parent);
        files::invalidate_dir_cache(&resolved);
    }
    match opts.open(&resolved) {
        Ok(file) => {
            let ptr = Box::into_raw(Box::new(GuestFile {
                _ptr: null_mut(),
                _cnt: 0,
                _pad0: 0,
                _base: null_mut(),
                _flag: 0,
                _file: -1,
                _charbuf: 0,
                _bufsiz: 0,
                _tmpfname: null_mut(),
            })) as usize;
            STREAMS.lock().unwrap_or_else(|e| e.into_inner()).insert(
                ptr,
                StreamEntry {
                    backing: StreamBacking::Host(file),
                    eof: false,
                    err: false,
                    unget: None,
                },
            );
            ptr as *mut c_void
        }
        Err(_) => {
            set_crt_errno(libc::ENOENT);
            null_mut()
        }
    }
}

pub extern "win64" fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void {
    if path.is_null() || mode.is_null() {
        set_crt_errno(libc::EINVAL);
        return null_mut();
    }
    fopen_impl(&read_cstr(path), &read_cstr(mode))
}
pub extern "win64" fn fopen_s(
    out: *mut *mut c_void,
    path: *const c_char,
    mode: *const c_char,
) -> i32 {
    if out.is_null() {
        return libc::EINVAL;
    }
    let f = fopen(path, mode);
    unsafe { out.write(f) };
    if f.is_null() { get_crt_errno() } else { 0 }
}
pub extern "win64" fn _wfopen(path: *const u16, mode: *const u16) -> *mut c_void {
    if path.is_null() || mode.is_null() {
        set_crt_errno(libc::EINVAL);
        return null_mut();
    }
    fopen_impl(&read_utf16(path), &read_utf16(mode))
}
pub extern "win64" fn _wfopen_s(
    out: *mut *mut c_void,
    path: *const u16,
    mode: *const u16,
) -> i32 {
    if out.is_null() {
        return libc::EINVAL;
    }
    let f = _wfopen(path, mode);
    unsafe { out.write(f) };
    if f.is_null() { get_crt_errno() } else { 0 }
}
pub extern "win64" fn _fsopen(path: *const c_char, mode: *const c_char, _shflag: i32) -> *mut c_void {
    fopen(path, mode)
}
pub extern "win64" fn _wfsopen(path: *const u16, mode: *const u16, _shflag: i32) -> *mut c_void {
    _wfopen(path, mode)
}
pub extern "win64" fn fclose(stream: *mut c_void) -> i32 {
    if stream.is_null() {
        return -1;
    }
    let _ = &*STD_STREAMS;
    if STD_STREAMS.contains(&(stream as usize)) {
        return 0;
    }
    let removed = STREAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(stream as usize));
    if removed.is_some() {
        // SAFETY: allocated by Box::into_raw in fopen_impl.
        unsafe { drop(Box::from_raw(stream.cast::<GuestFile>())) };
        0
    } else {
        -1
    }
}
pub extern "win64" fn fread(
    buf: *mut u8,
    size: usize,
    count: usize,
    stream: *mut c_void,
) -> usize {
    if buf.is_null() || size == 0 || count == 0 || stream.is_null() {
        return 0;
    }
    let total = size.saturating_mul(count);
    let mut map = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = map.get_mut(&(stream as usize)) else {
        return 0;
    };
    let slice = unsafe { std::slice::from_raw_parts_mut(buf, total) };
    let mut read = 0usize;
    if let Some(b) = entry.unget.take() {
        slice[0] = b;
        read = 1;
    }
    match &mut entry.backing {
        StreamBacking::Host(f) => {
            while read < total {
                match f.read(&mut slice[read..]) {
                    Ok(0) => {
                        entry.eof = true;
                        break;
                    }
                    Ok(n) => read += n,
                    Err(_) => {
                        entry.err = true;
                        break;
                    }
                }
            }
        }
        _ => entry.eof = true,
    }
    read / size
}
pub extern "win64" fn fread_s(
    buf: *mut u8,
    buf_sz: usize,
    size: usize,
    count: usize,
    stream: *mut c_void,
) -> usize {
    if size == 0 || count.saturating_mul(size) > buf_sz {
        return 0;
    }
    fread(buf, size, count, stream)
}
pub extern "win64" fn fwrite(
    buf: *const u8,
    size: usize,
    count: usize,
    stream: *mut c_void,
) -> usize {
    if buf.is_null() || size == 0 || count == 0 || stream.is_null() {
        return 0;
    }
    let _ = &*STD_STREAMS;
    let total = size.saturating_mul(count);
    let slice = unsafe { std::slice::from_raw_parts(buf, total) };
    let mut map = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = map.get_mut(&(stream as usize)) else {
        return 0;
    };
    let res = match &mut entry.backing {
        StreamBacking::Stdout => std::io::stdout().write_all(slice),
        StreamBacking::Stderr => std::io::stderr().write_all(slice),
        StreamBacking::Host(f) => f.write_all(slice),
        StreamBacking::Stdin => Err(std::io::Error::from_raw_os_error(libc::EBADF)),
    };
    if res.is_ok() {
        count
    } else {
        entry.err = true;
        0
    }
}
pub extern "win64" fn _fseeki64(stream: *mut c_void, offset: i64, origin: i32) -> i32 {
    let mut map = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = map.get_mut(&(stream as usize)) else {
        return -1;
    };
    entry.unget = None;
    entry.eof = false;
    let pos = match origin {
        0 => SeekFrom::Start(offset as u64),
        1 => SeekFrom::Current(offset),
        2 => SeekFrom::End(offset),
        _ => return -1,
    };
    match &mut entry.backing {
        StreamBacking::Host(f) => if f.seek(pos).is_ok() { 0 } else { -1 },
        _ => -1,
    }
}
pub extern "win64" fn fseek(stream: *mut c_void, offset: i32, origin: i32) -> i32 {
    _fseeki64(stream, i64::from(offset), origin)
}
pub extern "win64" fn _ftelli64(stream: *mut c_void) -> i64 {
    let mut map = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = map.get_mut(&(stream as usize)) else {
        return -1;
    };
    let adj = i64::from(entry.unget.is_some());
    match &mut entry.backing {
        StreamBacking::Host(f) => f.stream_position().map_or(-1, |p| (p as i64).saturating_sub(adj)),
        _ => -1,
    }
}
pub extern "win64" fn ftell(stream: *mut c_void) -> i32 {
    _ftelli64(stream) as i32
}
pub extern "win64" fn fgetpos(stream: *mut c_void, pos: *mut i64) -> i32 {
    if pos.is_null() {
        return -1;
    }
    let p = _ftelli64(stream);
    if p < 0 {
        return -1;
    }
    unsafe { pos.write(p) };
    0
}
pub extern "win64" fn fsetpos(stream: *mut c_void, pos: *const i64) -> i32 {
    if pos.is_null() {
        return -1;
    }
    _fseeki64(stream, unsafe { *pos }, 0)
}
pub extern "win64" fn rewind(stream: *mut c_void) {
    let _ = _fseeki64(stream, 0, 0);
    clearerr(stream);
}
pub extern "win64" fn fflush(stream: *mut c_void) -> i32 {
    if stream.is_null() {
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        return 0;
    }
    let mut map = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get_mut(&(stream as usize)) {
        match &mut entry.backing {
            StreamBacking::Stdout => { let _ = std::io::stdout().flush(); }
            StreamBacking::Stderr => { let _ = std::io::stderr().flush(); }
            StreamBacking::Host(f) => { let _ = f.flush(); }
            StreamBacking::Stdin => {}
        }
    }
    0
}
pub extern "win64" fn fgetc(stream: *mut c_void) -> i32 {
    let mut b = 0u8;
    if fread(&mut b, 1, 1, stream) == 1 {
        i32::from(b)
    } else {
        -1
    }
}
pub extern "win64" fn fputc(c: i32, stream: *mut c_void) -> i32 {
    let b = c as u8;
    if fwrite(&b, 1, 1, stream) == 1 {
        i32::from(b)
    } else {
        -1
    }
}
pub extern "win64" fn ungetc(c: i32, stream: *mut c_void) -> i32 {
    if c == -1 || stream.is_null() {
        return -1;
    }
    let mut map = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get_mut(&(stream as usize)) {
        entry.unget = Some(c as u8);
        entry.eof = false;
        c & 0xFF
    } else {
        -1
    }
}
pub extern "win64" fn fgets(buf: *mut c_char, n: i32, stream: *mut c_void) -> *mut c_char {
    if buf.is_null() || n <= 0 {
        return null_mut();
    }
    let mut i = 0usize;
    let max = (n as usize) - 1;
    while i < max {
        let ch = fgetc(stream);
        if ch < 0 {
            if i == 0 {
                return null_mut();
            }
            break;
        }
        unsafe { *buf.add(i) = ch as c_char };
        i += 1;
        if ch == b'\n' as i32 {
            break;
        }
    }
    unsafe { *buf.add(i) = 0 };
    buf
}
pub extern "win64" fn fputs(s: *const c_char, stream: *mut c_void) -> i32 {
    let len = strlen(s);
    if fwrite(s.cast(), 1, len, stream) == len { 0 } else { -1 }
}
pub extern "win64" fn puts(s: *const c_char) -> i32 {
    let out = __acrt_iob_func(1);
    let _ = fputs(s, out);
    fputc(b'\n' as i32, out)
}
pub extern "win64" fn putchar(c: i32) -> i32 {
    fputc(c, __acrt_iob_func(1))
}
pub extern "win64" fn ferror(stream: *mut c_void) -> i32 {
    STREAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(stream as usize))
        .map_or(0, |e| i32::from(e.err))
}
pub extern "win64" fn feof(stream: *mut c_void) -> i32 {
    STREAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(stream as usize))
        .map_or(1, |e| i32::from(e.eof))
}
pub extern "win64" fn clearerr(stream: *mut c_void) {
    if let Some(e) = STREAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(&(stream as usize))
    {
        e.err = false;
        e.eof = false;
    }
}
pub extern "win64" fn setvbuf(
    _stream: *mut c_void,
    _buf: *mut c_char,
    _mode: i32,
    _size: usize,
) -> i32 {
    0
}
pub extern "win64" fn _lock_file(_stream: *mut c_void) {}
pub extern "win64" fn _unlock_file(_stream: *mut c_void) {}
pub extern "win64" fn _fileno(stream: *mut c_void) -> i32 {
    if stream.is_null() {
        return -1;
    }
    unsafe { (*stream.cast::<GuestFile>())._file }
}
pub extern "win64" fn _isatty(fd: i32) -> i32 {
    i32::from((0..=2).contains(&fd))
}
pub extern "win64" fn _setmode(_fd: i32, mode: i32) -> i32 {
    mode
}

// Low-level POSIX-like CRT file descriptors (`_open`/`_wopen`/`_read`/`_write`/`_close`/`_lseeki64`)
fn open_fd_impl(path_str: &str, oflag: i32) -> i32 {
    const O_WRONLY: i32 = 0x0001;
    const O_RDWR: i32 = 0x0002;
    const O_APPEND: i32 = 0x0008;
    const O_CREAT: i32 = 0x0100;
    const O_TRUNC: i32 = 0x0200;
    const O_EXCL: i32 = 0x0400;

    let resolved = resolve_crt_path(path_str);
    let mut opts = OpenOptions::new();
    let rw = oflag & 3;
    opts.read(rw == 0 || rw == O_RDWR);
    opts.write(rw == O_WRONLY || rw == O_RDWR);
    if oflag & O_APPEND != 0 {
        opts.append(true);
    }
    if oflag & O_CREAT != 0 {
        if oflag & O_EXCL != 0 {
            opts.create_new(true);
        } else {
            opts.create(true);
        }
        if let Some(p) = resolved.parent() {
            let _ = std::fs::create_dir_all(p);
            files::invalidate_dir_cache(&resolved);
        }
    }
    if oflag & O_TRUNC != 0 {
        opts.truncate(true);
    }
    match opts.open(&resolved) {
        Ok(f) => {
            let fd = NEXT_CRT_FD.fetch_add(1, Ordering::Relaxed);
            CRT_FDS.lock().unwrap_or_else(|e| e.into_inner()).insert(fd, f);
            fd
        }
        Err(_) => {
            set_crt_errno(libc::ENOENT);
            -1
        }
    }
}
pub extern "win64" fn _open(path: *const c_char, oflag: i32, _pmode: i32) -> i32 {
    if path.is_null() {
        set_crt_errno(libc::EINVAL);
        return -1;
    }
    open_fd_impl(&read_cstr(path), oflag)
}
pub extern "win64" fn _wopen(path: *const u16, oflag: i32, _pmode: i32) -> i32 {
    if path.is_null() {
        set_crt_errno(libc::EINVAL);
        return -1;
    }
    open_fd_impl(&read_utf16(path), oflag)
}
pub extern "win64" fn _sopen_s(
    pfd: *mut i32,
    path: *const c_char,
    oflag: i32,
    _shflag: i32,
    pmode: i32,
) -> i32 {
    let fd = _open(path, oflag, pmode);
    if !pfd.is_null() {
        unsafe { pfd.write(fd) };
    }
    if fd < 0 { get_crt_errno() } else { 0 }
}
pub extern "win64" fn _wsopen_s(
    pfd: *mut i32,
    path: *const u16,
    oflag: i32,
    _shflag: i32,
    pmode: i32,
) -> i32 {
    let fd = _wopen(path, oflag, pmode);
    if !pfd.is_null() {
        unsafe { pfd.write(fd) };
    }
    if fd < 0 { get_crt_errno() } else { 0 }
}
pub extern "win64" fn _close(fd: i32) -> i32 {
    if CRT_FDS.lock().unwrap_or_else(|e| e.into_inner()).remove(&fd).is_some() {
        0
    } else {
        set_crt_errno(libc::EBADF);
        -1
    }
}
pub extern "win64" fn _read(fd: i32, buf: *mut u8, count: u32) -> i32 {
    if buf.is_null() {
        return -1;
    }
    let mut map = CRT_FDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = map.get_mut(&fd) else {
        set_crt_errno(libc::EBADF);
        return -1;
    };
    let slice = unsafe { std::slice::from_raw_parts_mut(buf, count as usize) };
    match f.read(slice) {
        Ok(n) => n as i32,
        Err(_) => {
            set_crt_errno(libc::EIO);
            -1
        }
    }
}
pub extern "win64" fn _write(fd: i32, buf: *const u8, count: u32) -> i32 {
    if buf.is_null() {
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts(buf, count as usize) };
    if fd == 1 {
        return if std::io::stdout().write_all(slice).is_ok() { count as i32 } else { -1 };
    }
    if fd == 2 {
        return if std::io::stderr().write_all(slice).is_ok() { count as i32 } else { -1 };
    }
    let mut map = CRT_FDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = map.get_mut(&fd) else {
        set_crt_errno(libc::EBADF);
        return -1;
    };
    match f.write(slice) {
        Ok(n) => n as i32,
        Err(_) => {
            set_crt_errno(libc::EIO);
            -1
        }
    }
}
pub extern "win64" fn _lseeki64(fd: i32, offset: i64, origin: i32) -> i64 {
    let mut map = CRT_FDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = map.get_mut(&fd) else {
        set_crt_errno(libc::EBADF);
        return -1;
    };
    let pos = match origin {
        0 => SeekFrom::Start(offset as u64),
        1 => SeekFrom::Current(offset),
        2 => SeekFrom::End(offset),
        _ => return -1,
    };
    f.seek(pos).map_or(-1, |p| p as i64)
}
pub extern "win64" fn _lseek(fd: i32, offset: i32, origin: i32) -> i32 {
    _lseeki64(fd, i64::from(offset), origin) as i32
}

/// Exact MSVC `struct __stat64` layout (56 bytes on x64).
#[repr(C)]
pub struct MsvcStat64 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub _pad0: u16,
    pub st_rdev: u32,
    pub _pad1: u32,
    pub st_size: i64,
    pub st_atime: i64,
    pub st_mtime: i64,
    pub st_ctime: i64,
}
const _: () = assert!(size_of::<MsvcStat64>() == 56);

fn stat64_impl(path_str: &str, out: *mut MsvcStat64) -> i32 {
    if out.is_null() {
        set_crt_errno(libc::EINVAL);
        return -1;
    }
    let resolved = resolve_crt_path(path_str);
    let Ok(meta) = std::fs::metadata(&resolved) else {
        set_crt_errno(libc::ENOENT);
        return -1;
    };
    let mode: u16 = if meta.is_dir() { 0x4000 | 0o777 } else { 0x8000 | 0o666 };
    let st = MsvcStat64 {
        st_dev: meta.dev() as u32,
        st_ino: meta.ino() as u16,
        st_mode: mode,
        st_nlink: meta.nlink() as i16,
        st_uid: 0,
        st_gid: 0,
        _pad0: 0,
        st_rdev: meta.rdev() as u32,
        _pad1: 0,
        st_size: meta.size() as i64,
        st_atime: meta.atime(),
        st_mtime: meta.mtime(),
        st_ctime: meta.ctime(),
    };
    unsafe { out.write(st) };
    0
}
pub extern "win64" fn _wstat64(path: *const u16, out: *mut MsvcStat64) -> i32 {
    if path.is_null() {
        set_crt_errno(libc::EINVAL);
        return -1;
    }
    stat64_impl(&read_utf16(path), out)
}
pub extern "win64" fn _stat64(path: *const c_char, out: *mut MsvcStat64) -> i32 {
    if path.is_null() {
        set_crt_errno(libc::EINVAL);
        return -1;
    }
    stat64_impl(&read_cstr(path), out)
}
pub extern "win64" fn _fstat64(fd: i32, out: *mut MsvcStat64) -> i32 {
    if out.is_null() {
        return -1;
    }
    let map = CRT_FDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = map.get(&fd) else {
        set_crt_errno(libc::EBADF);
        return -1;
    };
    let Ok(meta) = f.metadata() else {
        return -1;
    };
    let st = MsvcStat64 {
        st_dev: meta.dev() as u32,
        st_ino: meta.ino() as u16,
        st_mode: if meta.is_dir() { 0x41FF } else { 0x81B6 },
        st_nlink: meta.nlink() as i16,
        st_uid: 0,
        st_gid: 0,
        _pad0: 0,
        st_rdev: 0,
        _pad1: 0,
        st_size: meta.size() as i64,
        st_atime: meta.atime(),
        st_mtime: meta.mtime(),
        st_ctime: meta.ctime(),
    };
    unsafe { out.write(st) };
    0
}
pub extern "win64" fn remove(path: *const c_char) -> i32 {
    if path.is_null() {
        return -1;
    }
    let p = resolve_crt_path(&read_cstr(path));
    files::invalidate_dir_cache(&p);
    if std::fs::remove_file(&p).or_else(|_| std::fs::remove_dir(&p)).is_ok() {
        0
    } else {
        set_crt_errno(libc::ENOENT);
        -1
    }
}
pub extern "win64" fn _wremove(path: *const u16) -> i32 {
    if path.is_null() {
        return -1;
    }
    let p = resolve_crt_path(&read_utf16(path));
    files::invalidate_dir_cache(&p);
    if std::fs::remove_file(&p).or_else(|_| std::fs::remove_dir(&p)).is_ok() {
        0
    } else {
        set_crt_errno(libc::ENOENT);
        -1
    }
}
pub extern "win64" fn _access(path: *const c_char, _mode: i32) -> i32 {
    if !path.is_null() && resolve_crt_path(&read_cstr(path)).exists() { 0 } else { -1 }
}
pub extern "win64" fn _waccess(path: *const u16, _mode: i32) -> i32 {
    if !path.is_null() && resolve_crt_path(&read_utf16(path)).exists() { 0 } else { -1 }
}
pub extern "win64" fn _mkdir(path: *const c_char) -> i32 {
    if path.is_null() { return -1; }
    let p = resolve_crt_path(&read_cstr(path));
    if std::fs::create_dir_all(&p).is_ok() { 0 } else { -1 }
}
pub extern "win64" fn _wmkdir(path: *const u16) -> i32 {
    if path.is_null() { return -1; }
    let p = resolve_crt_path(&read_utf16(path));
    if std::fs::create_dir_all(&p).is_ok() { 0 } else { -1 }
}

// ---------------------------------------------------------------------------
// Win64 `va_list` (`*const u64`) MSVC-compatible printf & scanf
// ---------------------------------------------------------------------------

struct Win64VaList {
    ptr: *const u64,
}

impl Win64VaList {
    fn new(ptr: *const u64) -> Self {
        Self { ptr }
    }
    fn next_u64(&mut self) -> u64 {
        if self.ptr.is_null() {
            return 0;
        }
        // SAFETY: Win64 va_list is a linear array of 8-byte slots on the caller stack.
        let v = unsafe { self.ptr.read_unaligned() };
        self.ptr = unsafe { self.ptr.add(1) };
        v
    }
    fn next_f64(&mut self) -> f64 {
        f64::from_bits(self.next_u64())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LenMod {
    None,
    Hh,
    H,
    L,
    Ll,
    W,
}

/// Core MSVC printf formatter operating on a Win64 `*const u64` `va_list`.
pub fn format_win64(fmt: &str, va_ptr: *const u64, wide_fmt: bool) -> String {
    let mut out = String::with_capacity(fmt.len() + 32);
    let mut va = Win64VaList::new(va_ptr);
    let bytes = fmt.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            out.push_str(&fmt[start..i]);
            continue;
        }
        i += 1; // skip '%'
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        // Flags
        let (mut left, mut plus, mut space, mut alt, mut zero) = (false, false, false, false, false);
        while i < bytes.len() {
            match bytes[i] {
                b'-' => left = true,
                b'+' => plus = true,
                b' ' => space = true,
                b'#' => alt = true,
                b'0' => zero = true,
                _ => break,
            }
            i += 1;
        }

        // Width
        let mut width: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
            let w = va.next_u64() as i32;
            if w < 0 {
                left = true;
                width = Some(w.unsigned_abs() as usize);
            } else {
                width = Some(w as usize);
            }
        } else {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i > start {
                width = fmt[start..i].parse().ok();
            }
        }

        // Precision
        let mut prec: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                let p = va.next_u64() as i32;
                if p >= 0 {
                    prec = Some(p as usize);
                }
            } else {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                prec = Some(if i > start {
                    fmt[start..i].parse().unwrap_or(0)
                } else {
                    0
                });
            }
        }

        // Length modifier
        let mut len = LenMod::None;
        if i < bytes.len() {
            match bytes[i] {
                b'h' => {
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'h' {
                        i += 1;
                        len = LenMod::Hh;
                    } else {
                        len = LenMod::H;
                    }
                }
                b'l' => {
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'l' {
                        i += 1;
                        len = LenMod::Ll;
                    } else {
                        len = LenMod::L;
                    }
                }
                b'I' => {
                    if bytes[i..].starts_with(b"I64") {
                        i += 3;
                        len = LenMod::Ll;
                    } else if bytes[i..].starts_with(b"I32") {
                        i += 3;
                        len = LenMod::None;
                    } else {
                        i += 1;
                        len = LenMod::Ll; // 64-bit pointer-sized on x64
                    }
                }
                b'z' | b't' | b'j' => {
                    i += 1;
                    len = LenMod::Ll;
                }
                b'w' => {
                    i += 1;
                    len = LenMod::W;
                }
                b'L' => {
                    i += 1;
                    len = LenMod::None;
                }
                _ => {}
            }
        }

        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;

        match spec {
            b'd' | b'i' => {
                let raw = va.next_u64();
                let v: i64 = match len {
                    LenMod::Hh => (raw as i8) as i64,
                    LenMod::H => (raw as i16) as i64,
                    LenMod::Ll => raw as i64,
                    _ => (raw as i32) as i64,
                };
                let sign = if v < 0 {
                    "-"
                } else if plus {
                    "+"
                } else if space {
                    " "
                } else {
                    ""
                };
                let abs = v.unsigned_abs();
                let mut digits = if prec == Some(0) && abs == 0 {
                    String::new()
                } else {
                    abs.to_string()
                };
                if let Some(p) = prec
                    && digits.len() < p
                {
                    digits = format!("{}{digits}", "0".repeat(p - digits.len()));
                }
                push_padded(&mut out, sign, &digits, width, left, zero && prec.is_none());
            }
            b'u' | b'o' | b'x' | b'X' => {
                let raw = va.next_u64();
                let v: u64 = match len {
                    LenMod::Hh => raw & 0xFF,
                    LenMod::H => raw & 0xFFFF,
                    LenMod::Ll => raw,
                    _ => raw & 0xFFFF_FFFF,
                };
                let prefix = if alt && v != 0 {
                    match spec {
                        b'o' => "0",
                        b'x' => "0x",
                        b'X' => "0X",
                        _ => "",
                    }
                } else {
                    ""
                };
                let mut digits = if prec == Some(0) && v == 0 {
                    if alt && spec == b'o' { "0".into() } else { String::new() }
                } else {
                    match spec {
                        b'u' => format!("{v}"),
                        b'o' => format!("{v:o}"),
                        b'x' => format!("{v:x}"),
                        _ => format!("{v:X}"),
                    }
                };
                if let Some(p) = prec
                    && digits.len() < p
                {
                    digits = format!("{}{digits}", "0".repeat(p - digits.len()));
                }
                push_padded(&mut out, prefix, &digits, width, left, zero && prec.is_none());
            }
            b'p' => {
                let v = va.next_u64();
                let body = format!("{v:016X}");
                push_padded(&mut out, "", &body, width, left, false);
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                let v = va.next_f64();
                let p = prec.unwrap_or(6);
                let sign = if v.is_sign_negative() && !v.is_nan() {
                    "-"
                } else if plus {
                    "+"
                } else if space {
                    " "
                } else {
                    ""
                };
                let a = v.abs();
                let body = if a.is_nan() {
                    if spec.is_ascii_uppercase() { "NAN".into() } else { "nan".into() }
                } else if a.is_infinite() {
                    if spec.is_ascii_uppercase() { "INF".into() } else { "inf".into() }
                } else {
                    match spec {
                        b'f' | b'F' => format!("{a:.p$}"),
                        b'e' => format!("{a:.p$e}"),
                        b'E' => format!("{a:.p$E}"),
                        b'g' | b'G' => format_g(a, p.max(1), spec == b'G', alt),
                        _ => format!("{a:.p$e}"),
                    }
                };
                push_padded(&mut out, sign, &body, width, left, zero);
            }
            b'c' | b'C' => {
                let raw = va.next_u64();
                let is_wide = match (wide_fmt, spec, len) {
                    (_, _, LenMod::L | LenMod::W) => true,
                    (_, _, LenMod::H) => false,
                    (false, b'C', _) => true,
                    (true, b'c', _) => true,
                    _ => false,
                };
                let ch = if is_wide {
                    char::from_u32((raw as u16) as u32).unwrap_or('?')
                } else {
                    (raw as u8) as char
                };
                let s = ch.to_string();
                push_padded(&mut out, "", &s, width, left, false);
            }
            b's' | b'S' => {
                let ptr = va.next_u64() as usize;
                let is_wide = match (wide_fmt, spec, len) {
                    (_, _, LenMod::L | LenMod::W) => true,
                    (_, _, LenMod::H) => false,
                    (false, b'S', _) => true,
                    (true, b's', _) => true,
                    _ => false,
                };
                let mut s = if ptr == 0 {
                    "(null)".to_owned()
                } else if is_wide {
                    let p = ptr as *const u16;
                    let max = prec.unwrap_or(usize::MAX);
                    let n = wcsnlen(p, max);
                    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, n) })
                } else {
                    let p = ptr as *const c_char;
                    let max = prec.unwrap_or(usize::MAX);
                    let n = strnlen(p, max);
                    String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n) })
                        .into_owned()
                };
                if let Some(p) = prec
                    && s.chars().count() > p
                {
                    s = s.chars().take(p).collect();
                }
                push_padded(&mut out, "", &s, width, left, false);
            }
            b'n' => {
                let ptr = va.next_u64() as usize;
                if ptr != 0 {
                    let count = out.len();
                    unsafe {
                        match len {
                            LenMod::Ll => (ptr as *mut i64).write_unaligned(count as i64),
                            LenMod::H => (ptr as *mut i16).write_unaligned(count as i16),
                            LenMod::Hh => (ptr as *mut i8).write_unaligned(count as i8),
                            _ => (ptr as *mut i32).write_unaligned(count as i32),
                        }
                    }
                }
            }
            other => {
                out.push('%');
                out.push(other as char);
            }
        }
    }
    out
}

fn format_g(a: f64, sig: usize, upper: bool, alt: bool) -> String {
    if a == 0.0 {
        return if alt && sig > 1 {
            format!("0.{}", "0".repeat(sig - 1))
        } else {
            "0".into()
        };
    }
    let exp = a.log10().floor() as i32;
    let mut s = if exp < -4 || exp >= sig as i32 {
        let p = sig.saturating_sub(1);
        if upper { format!("{a:.p$E}") } else { format!("{a:.p$e}") }
    } else {
        let frac = (sig as i32 - 1 - exp).max(0) as usize;
        format!("{a:.frac$}")
    };
    if !alt && s.contains('.') {
        if let Some(pos) = s.find(['e', 'E']) {
            let (mant, rest) = s.split_at(pos);
            let trimmed = mant.trim_end_matches('0').trim_end_matches('.');
            s = format!("{trimmed}{rest}");
        } else {
            s = s.trim_end_matches('0').trim_end_matches('.').to_owned();
        }
    }
    s
}

fn push_padded(out: &mut String, prefix: &str, body: &str, width: Option<usize>, left: bool, zero: bool) {
    let total = prefix.len() + body.len();
    let pad = width.unwrap_or(0).saturating_sub(total);
    if left {
        out.push_str(prefix);
        out.push_str(body);
        for _ in 0..pad {
            out.push(' ');
        }
    } else if zero {
        out.push_str(prefix);
        for _ in 0..pad {
            out.push('0');
        }
        out.push_str(body);
    } else {
        for _ in 0..pad {
            out.push(' ');
        }
        out.push_str(prefix);
        out.push_str(body);
    }
}

fn write_narrow_printf(
    options: u64,
    buf: *mut c_char,
    buf_count: usize,
    max_count: Option<usize>,
    formatted: &str,
) -> i32 {
    const STANDARD_SNPRINTF: u64 = 0x2;
    const LEGACY_VSPRINTF_NULL: u64 = 0x1;
    let bytes = formatted.as_bytes();
    if buf.is_null() || buf_count == 0 {
        return bytes.len() as i32;
    }
    let limit = match max_count {
        Some(usize::MAX) | None => buf_count - 1,
        Some(m) => m.min(buf_count - 1),
    };
    let copy = bytes.len().min(limit);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), copy);
        *buf.add(copy) = 0;
    }
    if bytes.len() <= limit {
        bytes.len() as i32
    } else if (options & STANDARD_SNPRINTF) != 0 {
        bytes.len() as i32
    } else if (options & LEGACY_VSPRINTF_NULL) != 0 || max_count == Some(usize::MAX) {
        -1
    } else {
        -1
    }
}

fn write_wide_printf(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    max_count: Option<usize>,
    formatted: &str,
) -> i32 {
    const STANDARD_SNPRINTF: u64 = 0x2;
    let units: Vec<u16> = formatted.encode_utf16().collect();
    if buf.is_null() || buf_count == 0 {
        return units.len() as i32;
    }
    let limit = match max_count {
        Some(usize::MAX) | None => buf_count - 1,
        Some(m) => m.min(buf_count - 1),
    };
    let copy = units.len().min(limit);
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buf, copy);
        *buf.add(copy) = 0;
    }
    if units.len() <= limit {
        units.len() as i32
    } else if (options & STANDARD_SNPRINTF) != 0 {
        units.len() as i32
    } else {
        -1
    }
}

pub extern "win64" fn __stdio_common_vsprintf(
    options: u64,
    buf: *mut c_char,
    buf_count: usize,
    fmt: *const c_char,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        return -1;
    }
    let s = format_win64(&read_cstr(fmt), arglist, false);
    write_narrow_printf(options, buf, buf_count, None, &s)
}
pub extern "win64" fn __stdio_common_vsprintf_s(
    options: u64,
    buf: *mut c_char,
    buf_count: usize,
    fmt: *const c_char,
    locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    __stdio_common_vsprintf(options, buf, buf_count, fmt, locale, arglist)
}
pub extern "win64" fn __stdio_common_vsnprintf_s(
    options: u64,
    buf: *mut c_char,
    buf_count: usize,
    max_count: usize,
    fmt: *const c_char,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        return -1;
    }
    let s = format_win64(&read_cstr(fmt), arglist, false);
    write_narrow_printf(options, buf, buf_count, Some(max_count), &s)
}
pub extern "win64" fn __stdio_common_vswprintf(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        return -1;
    }
    let s = format_win64(&read_utf16(fmt), arglist, true);
    write_wide_printf(options, buf, buf_count, None, &s)
}
pub extern "win64" fn __stdio_common_vswprintf_s(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    fmt: *const u16,
    locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    __stdio_common_vswprintf(options, buf, buf_count, fmt, locale, arglist)
}
pub extern "win64" fn __stdio_common_vsnwprintf_s(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    max_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        return -1;
    }
    let s = format_win64(&read_utf16(fmt), arglist, true);
    write_wide_printf(options, buf, buf_count, Some(max_count), &s)
}
pub extern "win64" fn __stdio_common_vfprintf(
    _options: u64,
    stream: *mut c_void,
    fmt: *const c_char,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        return -1;
    }
    let s = format_win64(&read_cstr(fmt), arglist, false);
    let b = s.as_bytes();
    if fwrite(b.as_ptr(), 1, b.len(), stream) == b.len() {
        b.len() as i32
    } else {
        -1
    }
}
pub extern "win64" fn __stdio_common_vfwprintf(
    _options: u64,
    stream: *mut c_void,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        return -1;
    }
    let s = format_win64(&read_utf16(fmt), arglist, true);
    let b = s.as_bytes();
    let _ = fwrite(b.as_ptr(), 1, b.len(), stream);
    s.encode_utf16().count() as i32
}

/// Core MSVC sscanf implementation over Win64 `va_list` (`*const u64`).
pub fn scan_win64(input: &str, fmt: &str, va_ptr: *const u64, wide_fmt: bool) -> i32 {
    let mut va = Win64VaList::new(va_ptr);
    let in_bytes = input.as_bytes();
    let fmt_bytes = fmt.as_bytes();
    let (mut si, mut fi) = (0usize, 0usize);
    let mut assigned = 0i32;

    while fi < fmt_bytes.len() {
        if fmt_bytes[fi].is_ascii_whitespace() {
            while fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_whitespace() {
                fi += 1;
            }
            while si < in_bytes.len() && in_bytes[si].is_ascii_whitespace() {
                si += 1;
            }
            continue;
        }
        if fmt_bytes[fi] != b'%' {
            if si >= in_bytes.len() || in_bytes[si] != fmt_bytes[fi] {
                break;
            }
            si += 1;
            fi += 1;
            continue;
        }
        fi += 1;
        if fi >= fmt_bytes.len() {
            break;
        }
        if fmt_bytes[fi] == b'%' {
            if si >= in_bytes.len() || in_bytes[si] != b'%' {
                break;
            }
            si += 1;
            fi += 1;
            continue;
        }

        let suppress = if fmt_bytes[fi] == b'*' {
            fi += 1;
            true
        } else {
            false
        };
        let wstart = fi;
        while fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_digit() {
            fi += 1;
        }
        let max_w: usize = if fi > wstart {
            fmt[wstart..fi].parse().unwrap_or(usize::MAX)
        } else {
            usize::MAX
        };

        let mut len = LenMod::None;
        if fi < fmt_bytes.len() {
            match fmt_bytes[fi] {
                b'h' => {
                    fi += 1;
                    if fi < fmt_bytes.len() && fmt_bytes[fi] == b'h' { fi += 1; len = LenMod::Hh; } else { len = LenMod::H; }
                }
                b'l' => {
                    fi += 1;
                    if fi < fmt_bytes.len() && fmt_bytes[fi] == b'l' { fi += 1; len = LenMod::Ll; } else { len = LenMod::L; }
                }
                b'I' if fmt_bytes[fi..].starts_with(b"I64") => { fi += 3; len = LenMod::Ll; }
                b'z' | b't' | b'j' => { fi += 1; len = LenMod::Ll; }
                _ => {}
            }
        }
        if fi >= fmt_bytes.len() {
            break;
        }
        let spec = fmt_bytes[fi];
        fi += 1;

        if spec == b'n' {
            if !suppress {
                let dst = va.next_u64() as usize;
                if dst != 0 {
                    unsafe { (dst as *mut i32).write_unaligned(si as i32) };
                }
            }
            continue;
        }

        if spec != b'c' && spec != b'[' {
            while si < in_bytes.len() && in_bytes[si].is_ascii_whitespace() {
                si += 1;
            }
        }
        if si >= in_bytes.len() {
            return if assigned == 0 { -1 } else { assigned };
        }

        match spec {
            b'd' | b'i' | b'u' | b'x' | b'X' | b'o' | b'p' => {
                let start = si;
                let end_lim = si.saturating_add(max_w).min(in_bytes.len());
                if si < end_lim && (in_bytes[si] == b'+' || in_bytes[si] == b'-') {
                    si += 1;
                }
                let mut radix = match spec {
                    b'o' => 8u32,
                    b'x' | b'X' | b'p' => 16u32,
                    b'i' => 0u32,
                    _ => 10u32,
                };
                if (radix == 0 || radix == 16)
                    && si + 1 < end_lim
                    && in_bytes[si] == b'0'
                    && matches!(in_bytes[si + 1], b'x' | b'X')
                {
                    radix = 16;
                    si += 2;
                } else if radix == 0 {
                    radix = if si < end_lim && in_bytes[si] == b'0' { 8 } else { 10 };
                }
                let digits_start = si;
                while si < end_lim && (in_bytes[si] as char).is_digit(radix) {
                    si += 1;
                }
                if si == digits_start {
                    break;
                }
                let neg = in_bytes[start] == b'-';
                let abs = u64::from_str_radix(&input[digits_start..si], radix).unwrap_or(0);
                let val = if neg { abs.wrapping_neg() } else { abs };
                if !suppress {
                    let dst = va.next_u64() as usize;
                    if dst != 0 {
                        unsafe {
                            if spec == b'p' || len == LenMod::Ll {
                                (dst as *mut u64).write_unaligned(val);
                            } else if len == LenMod::H {
                                (dst as *mut u16).write_unaligned(val as u16);
                            } else if len == LenMod::Hh {
                                (dst as *mut u8).write_unaligned(val as u8);
                            } else {
                                (dst as *mut u32).write_unaligned(val as u32);
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b'f' | b'g' | b'e' | b'E' | b'G' => {
                let start = si;
                let end_lim = si.saturating_add(max_w).min(in_bytes.len());
                if si < end_lim && matches!(in_bytes[si], b'+' | b'-') { si += 1; }
                while si < end_lim && in_bytes[si].is_ascii_digit() { si += 1; }
                if si < end_lim && in_bytes[si] == b'.' {
                    si += 1;
                    while si < end_lim && in_bytes[si].is_ascii_digit() { si += 1; }
                }
                if si < end_lim && matches!(in_bytes[si], b'e' | b'E') {
                    let save = si;
                    si += 1;
                    if si < end_lim && matches!(in_bytes[si], b'+' | b'-') { si += 1; }
                    let exp_d = si;
                    while si < end_lim && in_bytes[si].is_ascii_digit() { si += 1; }
                    if si == exp_d { si = save; }
                }
                let Ok(v) = input[start..si].parse::<f64>() else {
                    break;
                };
                if !suppress {
                    let dst = va.next_u64() as usize;
                    if dst != 0 {
                        unsafe {
                            if matches!(len, LenMod::L | LenMod::Ll) {
                                (dst as *mut f64).write_unaligned(v);
                            } else {
                                (dst as *mut f32).write_unaligned(v as f32);
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b's' => {
                let start = si;
                let end_lim = si.saturating_add(max_w).min(in_bytes.len());
                while si < end_lim && !in_bytes[si].is_ascii_whitespace() {
                    si += 1;
                }
                if si == start {
                    break;
                }
                if !suppress {
                    let dst = va.next_u64() as usize;
                    let is_wide = (wide_fmt && len != LenMod::H) || len == LenMod::L;
                    if dst != 0 {
                        if is_wide {
                            let units: Vec<u16> = input[start..si].encode_utf16().chain([0]).collect();
                            unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), dst as *mut u16, units.len()) };
                        } else {
                            let b = &in_bytes[start..si];
                            unsafe {
                                std::ptr::copy_nonoverlapping(b.as_ptr(), dst as *mut u8, b.len());
                                *(dst as *mut u8).add(b.len()) = 0;
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b'c' => {
                let count = if max_w == usize::MAX { 1 } else { max_w };
                if si + count > in_bytes.len() {
                    break;
                }
                if !suppress {
                    let dst = va.next_u64() as usize;
                    let is_wide = (wide_fmt && len != LenMod::H) || len == LenMod::L;
                    if dst != 0 {
                        for k in 0..count {
                            let ch = in_bytes[si + k];
                            unsafe {
                                if is_wide {
                                    *(dst as *mut u16).add(k) = ch as u16;
                                } else {
                                    *(dst as *mut u8).add(k) = ch;
                                }
                            }
                        }
                    }
                    assigned += 1;
                }
                si += count;
            }
            _ => break,
        }
    }
    assigned
}

pub extern "win64" fn __stdio_common_vsscanf(
    _options: u64,
    buf: *const c_char,
    buf_count: usize,
    fmt: *const c_char,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() {
        return -1;
    }
    let len = strnlen(buf, buf_count);
    let input = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(buf.cast(), len) });
    scan_win64(&input, &read_cstr(fmt), arglist, false)
}
pub extern "win64" fn __stdio_common_vswscanf(
    _options: u64,
    buf: *const u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() {
        return -1;
    }
    let len = wcsnlen(buf, buf_count);
    let input = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(buf, len) });
    scan_win64(&input, &read_utf16(fmt), arglist, true)
}

// ---------------------------------------------------------------------------
// 5. Convert (`api-ms-win-crt-convert-l1-1-0.dll`)
// ---------------------------------------------------------------------------

pub extern "win64" fn atoi(s: *const c_char) -> i32 {
    if s.is_null() { 0 } else { unsafe { libc::atoi(s) } }
}
pub extern "win64" fn atol(s: *const c_char) -> i32 {
    atoi(s)
}
pub extern "win64" fn atoll(s: *const c_char) -> i64 {
    if s.is_null() { 0 } else { unsafe { libc::atoll(s) } }
}
pub extern "win64" fn atof(s: *const c_char) -> f64 {
    if s.is_null() { 0.0 } else { unsafe { libc::atof(s) } }
}
pub extern "win64" fn strtol(s: *const c_char, end: *mut *mut c_char, base: i32) -> i32 {
    if s.is_null() { 0 } else { unsafe { libc::strtol(s, end, base) as i32 } }
}
pub extern "win64" fn strtoul(s: *const c_char, end: *mut *mut c_char, base: i32) -> u32 {
    if s.is_null() { 0 } else { unsafe { libc::strtoul(s, end, base) as u32 } }
}
pub extern "win64" fn strtoll(s: *const c_char, end: *mut *mut c_char, base: i32) -> i64 {
    if s.is_null() { 0 } else { unsafe { libc::strtoll(s, end, base) } }
}
pub extern "win64" fn strtoull(s: *const c_char, end: *mut *mut c_char, base: i32) -> u64 {
    if s.is_null() { 0 } else { unsafe { libc::strtoull(s, end, base) } }
}
pub extern "win64" fn strtod(s: *const c_char, end: *mut *mut c_char) -> f64 {
    if s.is_null() { 0.0 } else { unsafe { libc::strtod(s, end) } }
}
pub extern "win64" fn strtof(s: *const c_char, end: *mut *mut c_char) -> f32 {
    if s.is_null() { 0.0 } else { unsafe { libc::strtof(s, end) } }
}
pub extern "win64" fn _wtoi(s: *const u16) -> i32 {
    if s.is_null() {
        return 0;
    }
    let t = read_utf16(s);
    let trimmed = t.trim_start();
    let end = trimmed
        .char_indices()
        .skip_while(|&(i, c)| (i == 0 && (c == '+' || c == '-')) || c.is_ascii_digit())
        .next()
        .map_or(trimmed.len(), |(i, _)| i);
    trimmed[..end].parse::<i32>().unwrap_or(0)
}
pub extern "win64" fn wcstoull(s: *const u16, endptr: *mut *mut u16, base: i32) -> u64 {
    if s.is_null() {
        return 0;
    }
    let mut i = 0usize;
    unsafe {
        while *s.add(i) != 0 && (*s.add(i) <= 0x20) {
            i += 1;
        }
        let mut neg = false;
        if *s.add(i) == b'-' as u16 {
            neg = true;
            i += 1;
        } else if *s.add(i) == b'+' as u16 {
            i += 1;
        }
        let mut r = base as u32;
        if (r == 0 || r == 16)
            && *s.add(i) == b'0' as u16
            && (*s.add(i + 1) == b'x' as u16 || *s.add(i + 1) == b'X' as u16)
        {
            r = 16;
            i += 2;
        } else if r == 0 {
            r = if *s.add(i) == b'0' as u16 { 8 } else { 10 };
        }
        let start = i;
        let mut acc = 0u64;
        while *s.add(i) != 0 {
            let ch = char::from_u32(*s.add(i) as u32).unwrap_or('\0');
            let Some(d) = ch.to_digit(r) else { break };
            acc = acc.saturating_mul(r as u64).saturating_add(d as u64);
            i += 1;
        }
        if !endptr.is_null() {
            endptr.write(if i == start { s.cast_mut() } else { s.add(i).cast_mut() });
        }
        if neg { acc.wrapping_neg() } else { acc }
    }
}
pub extern "win64" fn wcstol(s: *const u16, end: *mut *mut u16, base: i32) -> i32 {
    wcstoull(s, end, base) as i32
}
pub extern "win64" fn wcstoul(s: *const u16, end: *mut *mut u16, base: i32) -> u32 {
    wcstoull(s, end, base) as u32
}
pub extern "win64" fn wcstoll(s: *const u16, end: *mut *mut u16, base: i32) -> i64 {
    wcstoull(s, end, base) as i64
}
pub extern "win64" fn wcstombs(dst: *mut c_char, src: *const u16, max: usize) -> usize {
    if src.is_null() {
        return 0;
    }
    let text = read_utf16(src);
    let b = text.as_bytes();
    if dst.is_null() {
        return b.len();
    }
    let n = b.len().min(max);
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), dst.cast(), n);
        if n < max {
            *dst.add(n) = 0;
        }
    }
    n
}
pub extern "win64" fn wcstombs_s(
    ret: *mut usize,
    dst: *mut c_char,
    dst_sz: usize,
    src: *const u16,
    max: usize,
) -> i32 {
    let text = read_utf16(src);
    let b = text.as_bytes();
    if dst.is_null() && dst_sz == 0 {
        if !ret.is_null() {
            unsafe { ret.write(b.len() + 1) };
        }
        return 0;
    }
    let lim = if max == usize::MAX { dst_sz.saturating_sub(1) } else { max.min(dst_sz.saturating_sub(1)) };
    let n = b.len().min(lim);
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), dst.cast(), n);
        *dst.add(n) = 0;
    }
    if !ret.is_null() {
        unsafe { ret.write(n + 1) };
    }
    0
}
pub extern "win64" fn mbstowcs(dst: *mut u16, src: *const c_char, max: usize) -> usize {
    if src.is_null() {
        return 0;
    }
    let text = read_cstr(src);
    let u: Vec<u16> = text.encode_utf16().collect();
    if dst.is_null() {
        return u.len();
    }
    let n = u.len().min(max);
    unsafe {
        std::ptr::copy_nonoverlapping(u.as_ptr(), dst, n);
        if n < max {
            *dst.add(n) = 0;
        }
    }
    n
}
pub extern "win64" fn mbstowcs_s(
    ret: *mut usize,
    dst: *mut u16,
    dst_sz: usize,
    src: *const c_char,
    max: usize,
) -> i32 {
    let text = read_cstr(src);
    let u: Vec<u16> = text.encode_utf16().collect();
    if dst.is_null() && dst_sz == 0 {
        if !ret.is_null() {
            unsafe { ret.write(u.len() + 1) };
        }
        return 0;
    }
    let lim = if max == usize::MAX { dst_sz.saturating_sub(1) } else { max.min(dst_sz.saturating_sub(1)) };
    let n = u.len().min(lim);
    unsafe {
        std::ptr::copy_nonoverlapping(u.as_ptr(), dst, n);
        *dst.add(n) = 0;
    }
    if !ret.is_null() {
        unsafe { ret.write(n + 1) };
    }
    0
}
pub extern "win64" fn _itoa(val: i32, buf: *mut c_char, radix: i32) -> *mut c_char {
    if buf.is_null() || !(2..=36).contains(&radix) {
        return buf;
    }
    let s = if radix == 10 {
        val.to_string()
    } else {
        format_radix_u64((val as u32) as u64, radix as u32)
    };
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf.cast(), s.len());
        *buf.add(s.len()) = 0;
    }
    buf
}
pub extern "win64" fn _itoa_s(val: i32, buf: *mut c_char, sz: usize, radix: i32) -> i32 {
    if buf.is_null() || sz == 0 {
        return libc::EINVAL;
    }
    let s = if radix == 10 {
        val.to_string()
    } else {
        format_radix_u64((val as u32) as u64, (radix as u32).clamp(2, 36))
    };
    if s.len() + 1 > sz {
        return libc::ERANGE;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf.cast(), s.len());
        *buf.add(s.len()) = 0;
    }
    0
}
fn format_radix_u64(mut v: u64, radix: u32) -> String {
    if v == 0 {
        return "0".into();
    }
    const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut buf = Vec::new();
    while v > 0 {
        buf.push(DIGITS[(v % radix as u64) as usize]);
        v /= radix as u64;
    }
    buf.reverse();
    String::from_utf8(buf).unwrap_or_default()
}
pub extern "win64" fn btowc(c: i32) -> u16 {
    if (0..=127).contains(&c) { c as u16 } else { 0xFFFF }
}
pub extern "win64" fn wctob(c: u16) -> i32 {
    if c <= 127 { c as i32 } else { -1 }
}

// ---------------------------------------------------------------------------
// 6. Math (`api-ms-win-crt-math-l1-1-0.dll`)
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn cbrtf(x: f32) -> f32;
    fn erff(x: f32) -> f32;
    fn erf(x: f64) -> f64;
    fn remainderf(x: f32, y: f32) -> f32;
    fn remainder(x: f64, y: f64) -> f64;
    fn nextafterf(x: f32, y: f32) -> f32;
    fn nextafter(x: f64, y: f64) -> f64;
    fn lroundf(x: f32) -> libc::c_long;
    fn lround(x: f64) -> libc::c_long;
}

pub extern "win64" fn __setusermatherr(_f: usize) {}
pub extern "win64" fn _isnan(x: f64) -> i32 { i32::from(x.is_nan()) }
pub extern "win64" fn _isnanf(x: f32) -> i32 { i32::from(x.is_nan()) }
pub extern "win64" fn _finite(x: f64) -> i32 { i32::from(x.is_finite()) }
pub extern "win64" fn _finitef(x: f32) -> i32 { i32::from(x.is_finite()) }
pub extern "win64" fn _dtest(px: *const f64) -> i16 {
    if px.is_null() { return 0; }
    let x = unsafe { *px };
    if x.is_nan() { 2 } else if x.is_infinite() { 1 } else if x == 0.0 { 0 } else if x.is_subnormal() { -2 } else { -1 }
}
pub extern "win64" fn _fdtest(px: *const f32) -> i16 {
    if px.is_null() { return 0; }
    let x = unsafe { *px };
    if x.is_nan() { 2 } else if x.is_infinite() { 1 } else if x == 0.0 { 0 } else if x.is_subnormal() { -2 } else { -1 }
}
pub extern "win64" fn _fdsign(x: f32) -> i32 { i32::from(x.is_sign_negative()) << 15 }
pub extern "win64" fn _dsign(x: f64) -> i32 { i32::from(x.is_sign_negative()) << 15 }
pub extern "win64" fn _copysign(x: f64, y: f64) -> f64 { x.copysign(y) }
pub extern "win64" fn _copysignf(x: f32, y: f32) -> f32 { x.copysign(y) }
pub extern "win64" fn _chgsign(x: f64) -> f64 { -x }
pub extern "win64" fn _chgsignf(x: f32) -> f32 { -x }

pub extern "win64" fn acos(x: f64) -> f64 { x.acos() }
pub extern "win64" fn acosf(x: f32) -> f32 { x.acos() }
pub extern "win64" fn asin(x: f64) -> f64 { x.asin() }
pub extern "win64" fn asinf(x: f32) -> f32 { x.asin() }
pub extern "win64" fn atan(x: f64) -> f64 { x.atan() }
pub extern "win64" fn atanf(x: f32) -> f32 { x.atan() }
pub extern "win64" fn atan2(y: f64, x: f64) -> f64 { y.atan2(x) }
pub extern "win64" fn atan2f(y: f32, x: f32) -> f32 { y.atan2(x) }
pub extern "win64" fn cos(x: f64) -> f64 { x.cos() }
pub extern "win64" fn cosf(x: f32) -> f32 { x.cos() }
pub extern "win64" fn sin(x: f64) -> f64 { x.sin() }
pub extern "win64" fn sinf(x: f32) -> f32 { x.sin() }
pub extern "win64" fn tan(x: f64) -> f64 { x.tan() }
pub extern "win64" fn tanf(x: f32) -> f32 { x.tan() }
pub extern "win64" fn cosh(x: f64) -> f64 { x.cosh() }
pub extern "win64" fn coshf(x: f32) -> f32 { x.cosh() }
pub extern "win64" fn sinh(x: f64) -> f64 { x.sinh() }
pub extern "win64" fn sinhf(x: f32) -> f32 { x.sinh() }
pub extern "win64" fn tanh(x: f64) -> f64 { x.tanh() }
pub extern "win64" fn tanhf(x: f32) -> f32 { x.tanh() }
pub extern "win64" fn exp(x: f64) -> f64 { x.exp() }
pub extern "win64" fn expf(x: f32) -> f32 { x.exp() }
pub extern "win64" fn exp2(x: f64) -> f64 { x.exp2() }
pub extern "win64" fn exp2f(x: f32) -> f32 { x.exp2() }
pub extern "win64" fn log(x: f64) -> f64 { x.ln() }
pub extern "win64" fn logf(x: f32) -> f32 { x.ln() }
pub extern "win64" fn log10(x: f64) -> f64 { x.log10() }
pub extern "win64" fn log10f(x: f32) -> f32 { x.log10() }
pub extern "win64" fn log2(x: f64) -> f64 { x.log2() }
pub extern "win64" fn log2f(x: f32) -> f32 { x.log2() }
pub extern "win64" fn pow(x: f64, y: f64) -> f64 { x.powf(y) }
pub extern "win64" fn powf(x: f32, y: f32) -> f32 { x.powf(y) }
pub extern "win64" fn sqrt(x: f64) -> f64 { x.sqrt() }
pub extern "win64" fn sqrtf(x: f32) -> f32 { x.sqrt() }
pub extern "win64" fn cbrt(x: f64) -> f64 { x.cbrt() }
pub extern "win64" fn cbrtf_w(x: f32) -> f32 { unsafe { cbrtf(x) } }
pub extern "win64" fn erf_w(x: f64) -> f64 { unsafe { erf(x) } }
pub extern "win64" fn erff_w(x: f32) -> f32 { unsafe { erff(x) } }
pub extern "win64" fn ceil(x: f64) -> f64 { x.ceil() }
pub extern "win64" fn ceilf(x: f32) -> f32 { x.ceil() }
pub extern "win64" fn floor(x: f64) -> f64 { x.floor() }
pub extern "win64" fn floorf(x: f32) -> f32 { x.floor() }
pub extern "win64" fn trunc(x: f64) -> f64 { x.trunc() }
pub extern "win64" fn truncf(x: f32) -> f32 { x.trunc() }
pub extern "win64" fn round(x: f64) -> f64 { x.round() }
pub extern "win64" fn roundf(x: f32) -> f32 { x.round() }
pub extern "win64" fn lround_w(x: f64) -> i32 { unsafe { lround(x) as i32 } }
pub extern "win64" fn lroundf_w(x: f32) -> i32 { unsafe { lroundf(x) as i32 } }
pub extern "win64" fn fmod(x: f64, y: f64) -> f64 { x % y }
pub extern "win64" fn fmodf(x: f32, y: f32) -> f32 { x % y }
pub extern "win64" fn modf(x: f64, iptr: *mut f64) -> f64 {
    let i = x.trunc();
    if !iptr.is_null() {
        unsafe { iptr.write(i) };
    }
    x - i
}
pub extern "win64" fn modff(x: f32, iptr: *mut f32) -> f32 {
    let i = x.trunc();
    if !iptr.is_null() {
        unsafe { iptr.write(i) };
    }
    x - i
}
pub extern "win64" fn remainder_w(x: f64, y: f64) -> f64 { unsafe { remainder(x, y) } }
pub extern "win64" fn remainderf_w(x: f32, y: f32) -> f32 { unsafe { remainderf(x, y) } }
pub extern "win64" fn nextafter_w(x: f64, y: f64) -> f64 { unsafe { nextafter(x, y) } }
pub extern "win64" fn nextafterf_w(x: f32, y: f32) -> f32 { unsafe { nextafterf(x, y) } }
pub extern "win64" fn nexttowardf_w(x: f32, y: f64) -> f32 {
    // MSVC `long double` == `double` (`f64`).
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    let xd = x as f64;
    if xd == y {
        return y as f32;
    }
    let dir = if y > xd { f32::INFINITY } else { f32::NEG_INFINITY };
    unsafe { nextafterf(x, dir) }
}
pub extern "win64" fn fabs(x: f64) -> f64 { x.abs() }
pub extern "win64" fn fabsf(x: f32) -> f32 { x.abs() }
pub extern "win64" fn hypot(x: f64, y: f64) -> f64 { x.hypot(y) }
pub extern "win64" fn hypotf(x: f32, y: f32) -> f32 { x.hypot(y) }
pub extern "win64" fn ldexp(x: f64, exp: i32) -> f64 { x * (2.0f64).powi(exp) }
pub extern "win64" fn ldexpf(x: f32, exp: i32) -> f32 { x * (2.0f32).powi(exp) }
pub extern "win64" fn frexp(x: f64, exp: *mut i32) -> f64 {
    let mut e = 0i32;
    let r = unsafe { libc_frexp(x, &mut e) };
    if !exp.is_null() {
        unsafe { exp.write(e) };
    }
    r
}
unsafe extern "C" {
    #[link_name = "frexp"]
    fn libc_frexp(x: f64, exp: *mut i32) -> f64;
}

// ---------------------------------------------------------------------------
// 7. Time (`api-ms-win-crt-time-l1-1-0.dll`) & Locale
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MsvcTm {
    pub tm_sec: i32,
    pub tm_min: i32,
    pub tm_hour: i32,
    pub tm_mday: i32,
    pub tm_mon: i32,
    pub tm_year: i32,
    pub tm_wday: i32,
    pub tm_yday: i32,
    pub tm_isdst: i32,
}
impl MsvcTm {
    const ZERO: Self = Self {
        tm_sec: 0, tm_min: 0, tm_hour: 0, tm_mday: 1, tm_mon: 0, tm_year: 70, tm_wday: 4, tm_yday: 0, tm_isdst: 0,
    };
}
const _: () = assert!(size_of::<MsvcTm>() == 36);

#[repr(C)]
pub struct MsvcTimeb64 {
    pub time: i64,
    pub millitm: u16,
    pub timezone: i16,
    pub dstflag: i16,
    pub _pad: u16,
}
const _: () = assert!(size_of::<MsvcTimeb64>() == 16);

fn from_libc_tm(t: &libc::tm) -> MsvcTm {
    MsvcTm {
        tm_sec: t.tm_sec,
        tm_min: t.tm_min,
        tm_hour: t.tm_hour,
        tm_mday: t.tm_mday,
        tm_mon: t.tm_mon,
        tm_year: t.tm_year,
        tm_wday: t.tm_wday,
        tm_yday: t.tm_yday,
        tm_isdst: t.tm_isdst,
    }
}
fn to_libc_tm(t: &MsvcTm) -> libc::tm {
    let mut out: libc::tm = unsafe { std::mem::zeroed() };
    out.tm_sec = t.tm_sec;
    out.tm_min = t.tm_min;
    out.tm_hour = t.tm_hour;
    out.tm_mday = t.tm_mday;
    out.tm_mon = t.tm_mon;
    out.tm_year = t.tm_year;
    out.tm_wday = t.tm_wday;
    out.tm_yday = t.tm_yday;
    out.tm_isdst = t.tm_isdst;
    out
}

pub extern "win64" fn _time64(out: *mut i64) -> i64 {
    let t = unsafe { libc::time(null_mut()) } as i64;
    if !out.is_null() {
        unsafe { out.write(t) };
    }
    t
}
pub extern "win64" fn _time32(out: *mut i32) -> i32 {
    let t = _time64(null_mut()) as i32;
    if !out.is_null() {
        unsafe { out.write(t) };
    }
    t
}
pub extern "win64" fn _difftime64(t1: i64, t0: i64) -> f64 {
    (t1 - t0) as f64
}
pub extern "win64" fn _ftime64(tb: *mut MsvcTimeb64) {
    if tb.is_null() {
        return;
    }
    let mut tv = libc::timeval { tv_sec: 0, tv_usec: 0 };
    unsafe { libc::gettimeofday(&mut tv, null_mut()) };
    unsafe {
        tb.write(MsvcTimeb64 {
            time: tv.tv_sec as i64,
            millitm: (tv.tv_usec / 1000) as u16,
            timezone: 0,
            dstflag: 0,
            _pad: 0,
        });
    }
}
pub extern "win64" fn _ftime64_s(tb: *mut MsvcTimeb64) -> i32 {
    if tb.is_null() { return libc::EINVAL; }
    _ftime64(tb);
    0
}
pub extern "win64" fn _gmtime64_s(out: *mut MsvcTm, timer: *const i64) -> i32 {
    if out.is_null() || timer.is_null() {
        return libc::EINVAL;
    }
    let t = unsafe { *timer } as libc::time_t;
    let mut ltm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::gmtime_r(&t, &mut ltm) }.is_null() {
        return libc::EINVAL;
    }
    unsafe { out.write(from_libc_tm(&ltm)) };
    0
}
pub extern "win64" fn _gmtime64(timer: *const i64) -> *mut MsvcTm {
    GMTIME_BUF.with(|b| {
        if _gmtime64_s(b.get(), timer) == 0 { b.get() } else { null_mut() }
    })
}
pub extern "win64" fn _localtime64_s(out: *mut MsvcTm, timer: *const i64) -> i32 {
    if out.is_null() || timer.is_null() {
        return libc::EINVAL;
    }
    let t = unsafe { *timer } as libc::time_t;
    let mut ltm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&t, &mut ltm) }.is_null() {
        return libc::EINVAL;
    }
    unsafe { out.write(from_libc_tm(&ltm)) };
    0
}
pub extern "win64" fn _localtime64(timer: *const i64) -> *mut MsvcTm {
    LOCALTIME_BUF.with(|b| {
        if _localtime64_s(b.get(), timer) == 0 { b.get() } else { null_mut() }
    })
}
pub extern "win64" fn _mktime64(tm: *mut MsvcTm) -> i64 {
    if tm.is_null() { return -1; }
    let mut ltm = to_libc_tm(unsafe { &*tm });
    let r = unsafe { libc::mktime(&mut ltm) } as i64;
    unsafe { tm.write(from_libc_tm(&ltm)) };
    r
}
pub extern "win64" fn _mkgmtime64(tm: *mut MsvcTm) -> i64 {
    if tm.is_null() { return -1; }
    let mut ltm = to_libc_tm(unsafe { &*tm });
    let r = unsafe { libc::timegm(&mut ltm) } as i64;
    unsafe { tm.write(from_libc_tm(&ltm)) };
    r
}
pub extern "win64" fn strftime(
    buf: *mut c_char,
    max: usize,
    fmt: *const c_char,
    tm: *const MsvcTm,
) -> usize {
    if buf.is_null() || max == 0 || fmt.is_null() || tm.is_null() {
        return 0;
    }
    let ltm = to_libc_tm(unsafe { &*tm });
    unsafe { libc::strftime(buf, max, fmt, &ltm) }
}
pub extern "win64" fn _strftime_l(
    buf: *mut c_char,
    max: usize,
    fmt: *const c_char,
    tm: *const MsvcTm,
    _loc: *mut c_void,
) -> usize {
    strftime(buf, max, fmt, tm)
}
pub extern "win64" fn _Strftime(
    buf: *mut c_char,
    max: usize,
    fmt: *const c_char,
    tm: *const MsvcTm,
    _loc: *mut c_void,
) -> usize {
    strftime(buf, max, fmt, tm)
}
pub extern "win64" fn clock() -> i32 {
    crate::pal_linux::GetTickCount() as i32
}
pub extern "win64" fn _tzset() {}
pub extern "win64" fn _Getdays() -> *mut c_char {
    _strdup(c":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday".as_ptr())
}
pub extern "win64" fn _Getmonths() -> *mut c_char {
    _strdup(c":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December".as_ptr())
}
pub extern "win64" fn _W_Getdays() -> *mut u16 {
    let u: Vec<u16> = ":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday\0"
        .encode_utf16()
        .collect();
    _wcsdup(u.as_ptr())
}
pub extern "win64" fn _W_Getmonths() -> *mut u16 {
    let u: Vec<u16> = ":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December\0"
        .encode_utf16()
        .collect();
    _wcsdup(u.as_ptr())
}

// Locale (`struct lconv` exact MSVC layout)
#[repr(C)]
pub struct MsvcLconv {
    decimal_point: *const c_char,
    thousands_sep: *const c_char,
    grouping: *const c_char,
    int_curr_symbol: *const c_char,
    currency_symbol: *const c_char,
    mon_decimal_point: *const c_char,
    mon_thousands_sep: *const c_char,
    mon_grouping: *const c_char,
    positive_sign: *const c_char,
    negative_sign: *const c_char,
    int_frac_digits: c_char,
    frac_digits: c_char,
    p_cs_precedes: c_char,
    p_sep_by_space: c_char,
    n_cs_precedes: c_char,
    n_sep_by_space: c_char,
    p_sign_posn: c_char,
    n_sign_posn: c_char,
    _w_decimal_point: *const u16,
    _w_thousands_sep: *const u16,
    _w_int_curr_symbol: *const u16,
    _w_currency_symbol: *const u16,
    _w_mon_decimal_point: *const u16,
    _w_mon_thousands_sep: *const u16,
    _w_positive_sign: *const u16,
    _w_negative_sign: *const u16,
}
unsafe impl Sync for MsvcLconv {}

static W_DOT: [u16; 2] = [b'.' as u16, 0];
static W_EMPTY: [u16; 1] = [0];
static C_LCONV: MsvcLconv = MsvcLconv {
    decimal_point: c".".as_ptr(),
    thousands_sep: c"".as_ptr(),
    grouping: c"".as_ptr(),
    int_curr_symbol: c"".as_ptr(),
    currency_symbol: c"".as_ptr(),
    mon_decimal_point: c"".as_ptr(),
    mon_thousands_sep: c"".as_ptr(),
    mon_grouping: c"".as_ptr(),
    positive_sign: c"".as_ptr(),
    negative_sign: c"".as_ptr(),
    int_frac_digits: 127,
    frac_digits: 127,
    p_cs_precedes: 127,
    p_sep_by_space: 127,
    n_cs_precedes: 127,
    n_sep_by_space: 127,
    p_sign_posn: 127,
    n_sign_posn: 127,
    _w_decimal_point: W_DOT.as_ptr(),
    _w_thousands_sep: W_EMPTY.as_ptr(),
    _w_int_curr_symbol: W_EMPTY.as_ptr(),
    _w_currency_symbol: W_EMPTY.as_ptr(),
    _w_mon_decimal_point: W_EMPTY.as_ptr(),
    _w_mon_thousands_sep: W_EMPTY.as_ptr(),
    _w_positive_sign: W_EMPTY.as_ptr(),
    _w_negative_sign: W_EMPTY.as_ptr(),
};

pub extern "win64" fn localeconv() -> *const MsvcLconv {
    &raw const C_LCONV
}
pub extern "win64" fn _configthreadlocale(_flag: i32) -> i32 {
    2 // _DISABLE_PER_THREAD_LOCALE
}
pub extern "win64" fn setlocale(_cat: i32, _loc: *const c_char) -> *const c_char {
    c"C".as_ptr()
}
pub extern "win64" fn _wsetlocale(_cat: i32, _loc: *const u16) -> *const u16 {
    static WC: [u16; 2] = [b'C' as u16, 0];
    WC.as_ptr()
}
pub extern "win64" fn ___lc_codepage_func() -> u32 { 65001 }
pub extern "win64" fn ___lc_collate_cp_func() -> u32 { 0 }
pub extern "win64" fn _lock_locales() {}
pub extern "win64" fn _unlock_locales() {}

// ---------------------------------------------------------------------------
// 8. Utility (`qsort`/`bsearch` with `extern "win64"` comparator, `rand`/`srand`)
// ---------------------------------------------------------------------------

static RAND_SEED: AtomicU32 = AtomicU32::new(1);

pub extern "win64" fn srand(seed: u32) {
    RAND_SEED.store(seed, Ordering::Relaxed);
}
pub extern "win64" fn rand() -> i32 {
    let mut cur = RAND_SEED.load(Ordering::Relaxed);
    loop {
        let next = cur.wrapping_mul(214013).wrapping_add(2531011);
        if RAND_SEED
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return ((next >> 16) & 0x7FFF) as i32;
        }
        cur = RAND_SEED.load(Ordering::Relaxed);
    }
}
pub extern "win64" fn rand_s(out: *mut u32) -> i32 {
    if out.is_null() {
        return libc::EINVAL;
    }
    let mut v = 0u32;
    let _ = crate::pal_linux::BCryptGenRandom(null_mut(), (&raw mut v).cast(), 4, 0);
    unsafe { out.write(v) };
    0
}

/// Guest-ABI-safe `qsort` invoking comparator as `extern "win64"`.
pub extern "win64" fn qsort(
    base: *mut u8,
    num: usize,
    size: usize,
    cmp: unsafe extern "win64" fn(*const c_void, *const c_void) -> i32,
) {
    if base.is_null() || num <= 1 || size == 0 {
        return;
    }
    let mut indices: Vec<usize> = (0..num).collect();
    indices.sort_by(|&a, &b| {
        let pa = unsafe { base.add(a * size) }.cast::<c_void>();
        let pb = unsafe { base.add(b * size) }.cast::<c_void>();
        let r = unsafe { cmp(pa, pb) };
        r.cmp(&0)
    });
    let mut tmp = vec![0u8; num * size];
    for (dst_i, &src_i) in indices.iter().enumerate() {
        unsafe {
            std::ptr::copy_nonoverlapping(base.add(src_i * size), tmp.as_mut_ptr().add(dst_i * size), size);
        }
    }
    unsafe { std::ptr::copy_nonoverlapping(tmp.as_ptr(), base, num * size) };
}

pub extern "win64" fn qsort_s(
    base: *mut u8,
    num: usize,
    size: usize,
    cmp: unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32,
    ctx: *mut c_void,
) {
    if base.is_null() || num <= 1 || size == 0 {
        return;
    }
    let mut indices: Vec<usize> = (0..num).collect();
    indices.sort_by(|&a, &b| {
        let pa = unsafe { base.add(a * size) }.cast::<c_void>();
        let pb = unsafe { base.add(b * size) }.cast::<c_void>();
        let r = unsafe { cmp(ctx, pa, pb) };
        r.cmp(&0)
    });
    let mut tmp = vec![0u8; num * size];
    for (dst_i, &src_i) in indices.iter().enumerate() {
        unsafe {
            std::ptr::copy_nonoverlapping(base.add(src_i * size), tmp.as_mut_ptr().add(dst_i * size), size);
        }
    }
    unsafe { std::ptr::copy_nonoverlapping(tmp.as_ptr(), base, num * size) };
}

/// Guest-ABI-safe `bsearch` invoking comparator as `extern "win64"`.
pub extern "win64" fn bsearch(
    key: *const c_void,
    base: *const u8,
    num: usize,
    size: usize,
    cmp: unsafe extern "win64" fn(*const c_void, *const c_void) -> i32,
) -> *const c_void {
    if base.is_null() || num == 0 || size == 0 {
        return null();
    }
    let (mut lo, mut hi) = (0usize, num);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let elem = unsafe { base.add(mid * size) }.cast::<c_void>();
        let c = unsafe { cmp(key, elem) };
        if c == 0 {
            return elem;
        } else if c < 0 {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    null()
}

pub extern "win64" fn bsearch_s(
    key: *const c_void,
    base: *const u8,
    num: usize,
    size: usize,
    cmp: unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32,
    ctx: *mut c_void,
) -> *const c_void {
    if base.is_null() || num == 0 || size == 0 {
        return null();
    }
    let (mut lo, mut hi) = (0usize, num);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let elem = unsafe { base.add(mid * size) }.cast::<c_void>();
        let c = unsafe { cmp(ctx, key, elem) };
        if c == 0 {
            return elem;
        } else if c < 0 {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    null()
}

pub extern "win64" fn abs(x: i32) -> i32 { x.wrapping_abs() }
pub extern "win64" fn labs(x: i32) -> i32 { x.wrapping_abs() }
pub extern "win64" fn llabs(x: i64) -> i64 { x.wrapping_abs() }
pub extern "win64" fn getenv(name: *const c_char) -> *const c_char {
    if name.is_null() {
        return null();
    }
    static ENV_CACHE: LazyLock<Mutex<HashMap<String, CString>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let key = read_cstr(name);
    let Ok(val) = std::env::var(&key) else {
        return null();
    };
    let mut cache = ENV_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let entry = cache
        .entry(key)
        .or_insert_with(|| CString::new(val).unwrap_or_default());
    entry.as_ptr()
}
pub extern "win64" fn getenv_s(
    req: *mut usize,
    buf: *mut c_char,
    buf_sz: usize,
    name: *const c_char,
) -> i32 {
    let p = getenv(name);
    if p.is_null() {
        if !req.is_null() { unsafe { req.write(0) }; }
        if !buf.is_null() && buf_sz > 0 { unsafe { *buf = 0 }; }
        return 0;
    }
    let len = strlen(p) + 1;
    if !req.is_null() { unsafe { req.write(len) }; }
    if buf.is_null() || buf_sz < len {
        return libc::ERANGE;
    }
    unsafe { std::ptr::copy_nonoverlapping(p, buf, len) };
    0
}

// ---------------------------------------------------------------------------
// 9. Fallback VCRUNTIME140 helpers (used only if disk VCRUNTIME140.dll absent)
// ---------------------------------------------------------------------------

pub extern "win64" fn __C_specific_handler(
    _rec: *const c_void,
    _frame: *const c_void,
    _ctx: *mut c_void,
    _disp: *mut c_void,
) -> i32 {
    1 // ExceptionContinueSearch
}
pub extern "win64" fn _purecall() -> i32 {
    tracing::error!("pure virtual function call (_purecall)");
    std::process::abort()
}
pub extern "win64" fn _set_purecall_handler(h: usize) -> usize {
    static H: AtomicUsize = AtomicUsize::new(0);
    H.swap(h, Ordering::SeqCst)
}

/// Resolves any `api-ms-win-crt-*` / `ucrtbase.dll` symbol (plus vcruntime fallback).
pub fn resolve_ucrt_symbol(name: &str) -> Option<usize> {
    let addr: usize = match name {
        // Runtime
        "_errno" => _errno as *const () as usize,
        "__doserrno" => __doserrno as *const () as usize,
        "_set_errno" => _set_errno as *const () as usize,
        "_get_errno" => _get_errno as *const () as usize,
        "__p___argc" => __p___argc as *const () as usize,
        "__p___argv" => __p___argv as *const () as usize,
        "__p___wargv" => __p___wargv as *const () as usize,
        "_get_narrow_winmain_command_line" => _get_narrow_winmain_command_line as *const () as usize,
        "_get_wide_winmain_command_line" => _get_wide_winmain_command_line as *const () as usize,
        "_configure_narrow_argv" => _configure_narrow_argv as *const () as usize,
        "_configure_wide_argv" => _configure_wide_argv as *const () as usize,
        "_initialize_narrow_environment" => _initialize_narrow_environment as *const () as usize,
        "_initialize_wide_environment" => _initialize_wide_environment as *const () as usize,
        "_get_initial_narrow_environment" => _get_initial_narrow_environment as *const () as usize,
        "_get_initial_wide_environment" => _get_initial_wide_environment as *const () as usize,
        "__p__environ" => __p__environ as *const () as usize,
        "__p__wenviron" => __p__wenviron as *const () as usize,
        "_initterm" => _initterm as *const () as usize,
        "_initterm_e" => _initterm_e as *const () as usize,
        "_initialize_onexit_table" => _initialize_onexit_table as *const () as usize,
        "_register_onexit_function" => _register_onexit_function as *const () as usize,
        "_execute_onexit_table" => _execute_onexit_table as *const () as usize,
        "_crt_atexit" | "atexit" => _crt_atexit as *const () as usize,
        "_crt_at_quick_exit" => _crt_at_quick_exit as *const () as usize,
        "_register_thread_local_exe_atexit_callback" => {
            _register_thread_local_exe_atexit_callback as *const () as usize
        }
        "_seh_filter_exe" => _seh_filter_exe as *const () as usize,
        "_seh_filter_dll" => _seh_filter_dll as *const () as usize,
        "_set_app_type" => _set_app_type as *const () as usize,
        "_set_invalid_parameter_handler" => _set_invalid_parameter_handler as *const () as usize,
        "_set_thread_local_invalid_parameter_handler" => {
            _set_thread_local_invalid_parameter_handler as *const () as usize
        }
        "_invalid_parameter_noinfo" => _invalid_parameter_noinfo as *const () as usize,
        "_invalid_parameter_noinfo_noreturn" => _invalid_parameter_noinfo_noreturn as *const () as usize,
        "_cexit" => _cexit as *const () as usize,
        "_c_exit" => _c_exit as *const () as usize,
        "_exit" => _exit as *const () as usize,
        "quick_exit" => quick_exit as *const () as usize,
        "_Exit" => _Exit as *const () as usize,
        "terminate" => terminate as *const () as usize,
        "set_terminate" => set_terminate as *const () as usize,
        "_invoke_watson" => _invoke_watson as *const () as usize,
        "_wassert" => _wassert as *const () as usize,
        "_assert" => _assert as *const () as usize,
        "strerror" | "_strerror" => strerror as *const () as usize,
        "strerror_s" => strerror_s as *const () as usize,
        "signal" => signal as *const () as usize,
        "raise" => raise as *const () as usize,
        "_beginthreadex" => _beginthreadex as *const () as usize,
        "_endthreadex" => _endthreadex as *const () as usize,
        // Heap
        "malloc" => malloc as *const () as usize,
        "calloc" => calloc as *const () as usize,
        "realloc" => realloc as *const () as usize,
        "_recalloc" => _recalloc as *const () as usize,
        "free" => free as *const () as usize,
        "_msize" => _msize as *const () as usize,
        "_callnewh" => _callnewh as *const () as usize,
        "_set_new_mode" => _set_new_mode as *const () as usize,
        "_query_new_mode" => _query_new_mode as *const () as usize,
        "_set_new_handler" => _set_new_handler as *const () as usize,
        "__strncnt" => __strncnt as *const () as usize,
        "fgetwc" => fgetwc as *const () as usize,
        "fputwc" => fputwc as *const () as usize,
        "ungetwc" => ungetwc as *const () as usize,
        "_wrename" => _wrename as *const () as usize,
        "_wchdir" => _wchdir as *const () as usize,
        "_wrmdir" => _wrmdir as *const () as usize,
        "_wgetcwd" => _wgetcwd as *const () as usize,
        "_Gettnames" => _Gettnames as *const () as usize,
        "_W_Gettnames" => _W_Gettnames as *const () as usize,
        "_Wcsftime" => _Wcsftime as *const () as usize,
        "___lc_locale_name_func" => ___lc_locale_name_func as *const () as usize,
        "_aligned_malloc" => _aligned_malloc as *const () as usize,
        "_aligned_realloc" => _aligned_realloc as *const () as usize,
        "_aligned_free" => _aligned_free as *const () as usize,
        // Memory & String (narrow + UTF-16 wide)
        "memcpy" => memcpy as *const () as usize,
        "memcpy_s" => memcpy_s as *const () as usize,
        "memmove" => memmove as *const () as usize,
        "memmove_s" => memmove_s as *const () as usize,
        "memset" => memset as *const () as usize,
        "memcmp" => memcmp as *const () as usize,
        "memchr" => memchr as *const () as usize,
        "_memicmp" => _memicmp as *const () as usize,
        "strlen" => strlen as *const () as usize,
        "strnlen" => strnlen as *const () as usize,
        "strcmp" => strcmp as *const () as usize,
        "strncmp" => strncmp as *const () as usize,
        "_stricmp" => _stricmp as *const () as usize,
        "_strnicmp" => _strnicmp as *const () as usize,
        "_stricmp_l" => _stricmp_l as *const () as usize,
        "_strnicmp_l" => _strnicmp_l as *const () as usize,
        "strcoll" => strcoll as *const () as usize,
        "_strcoll_l" => _strcoll_l as *const () as usize,
        "_stricoll" => _stricoll as *const () as usize,
        "strcpy" => strcpy as *const () as usize,
        "strcpy_s" => strcpy_s as *const () as usize,
        "strncpy" => strncpy as *const () as usize,
        "strncpy_s" => strncpy_s as *const () as usize,
        "strcat" => strcat as *const () as usize,
        "strcat_s" => strcat_s as *const () as usize,
        "strncat" => strncat as *const () as usize,
        "strncat_s" => strncat_s as *const () as usize,
        "strchr" => strchr as *const () as usize,
        "strrchr" => strrchr as *const () as usize,
        "strstr" => strstr as *const () as usize,
        "strpbrk" => strpbrk as *const () as usize,
        "strspn" => strspn as *const () as usize,
        "strcspn" => strcspn as *const () as usize,
        "strtok" => strtok as *const () as usize,
        "strtok_s" => strtok_s as *const () as usize,
        "_strdup" => _strdup as *const () as usize,
        "strxfrm" => strxfrm as *const () as usize,
        "_strxfrm_l" => _strxfrm_l as *const () as usize,
        "wcslen" => wcslen as *const () as usize,
        "wcsnlen" => wcsnlen as *const () as usize,
        "wcscmp" => wcscmp as *const () as usize,
        "wcsncmp" => wcsncmp as *const () as usize,
        "_wcsicmp" => _wcsicmp as *const () as usize,
        "_wcsnicmp" => _wcsnicmp as *const () as usize,
        "wcscoll" => wcscoll as *const () as usize,
        "_wcsicoll" => _wcsicoll as *const () as usize,
        "wcscpy" => wcscpy as *const () as usize,
        "wcscpy_s" => wcscpy_s as *const () as usize,
        "wcsncpy" => wcsncpy as *const () as usize,
        "wcsncpy_s" => wcsncpy_s as *const () as usize,
        "wcscat" => wcscat as *const () as usize,
        "wcscat_s" => wcscat_s as *const () as usize,
        "wcsncat" => wcsncat as *const () as usize,
        "wcsncat_s" => wcsncat_s as *const () as usize,
        "wcschr" => wcschr as *const () as usize,
        "wcsrchr" => wcsrchr as *const () as usize,
        "wcsstr" => wcsstr as *const () as usize,
        "wcspbrk" => wcspbrk as *const () as usize,
        "wcstok" => wcstok as *const () as usize,
        "wcstok_s" => wcstok_s as *const () as usize,
        "_wcsdup" => _wcsdup as *const () as usize,
        "wmemcpy" => wmemcpy as *const () as usize,
        "wmemmove" => wmemmove as *const () as usize,
        "wmemset" => wmemset as *const () as usize,
        "wmemcmp" => wmemcmp as *const () as usize,
        "wmemchr" => wmemchr as *const () as usize,
        // Ctype
        "isalnum" => isalnum as *const () as usize,
        "isalpha" => isalpha as *const () as usize,
        "isblank" => isblank as *const () as usize,
        "iscntrl" => iscntrl as *const () as usize,
        "isdigit" => isdigit as *const () as usize,
        "isgraph" => isgraph as *const () as usize,
        "islower" => islower as *const () as usize,
        "isprint" => isprint as *const () as usize,
        "ispunct" => ispunct as *const () as usize,
        "isspace" => isspace as *const () as usize,
        "isupper" => isupper as *const () as usize,
        "isxdigit" => isxdigit as *const () as usize,
        "tolower" => tolower as *const () as usize,
        "toupper" => toupper as *const () as usize,
        "_tolower_l" => _tolower_l as *const () as usize,
        "_toupper_l" => _toupper_l as *const () as usize,
        "iswalnum" => iswalnum as *const () as usize,
        "iswalpha" => iswalpha as *const () as usize,
        "iswcntrl" => iswcntrl as *const () as usize,
        "iswdigit" => iswdigit as *const () as usize,
        "iswgraph" => iswgraph as *const () as usize,
        "iswlower" => iswlower as *const () as usize,
        "iswprint" => iswprint as *const () as usize,
        "iswpunct" => iswpunct as *const () as usize,
        "iswspace" => iswspace as *const () as usize,
        "iswupper" => iswupper as *const () as usize,
        "iswxdigit" => iswxdigit as *const () as usize,
        "towlower" => towlower as *const () as usize,
        "towupper" => towupper as *const () as usize,
        "__pctype_func" => __pctype_func as *const () as usize,
        "_isctype" => _isctype as *const () as usize,
        "_isctype_l" => _isctype_l as *const () as usize,
        "___mb_cur_max_func" => ___mb_cur_max_func as *const () as usize,
        "___mb_cur_max_l_func" => ___mb_cur_max_l_func as *const () as usize,
        // Stdio & Filesystem
        "__acrt_iob_func" => __acrt_iob_func as *const () as usize,
        "__p__commode" => __p__commode as *const () as usize,
        "_set_fmode" => _set_fmode as *const () as usize,
        "_get_fmode" => _get_fmode as *const () as usize,
        "_get_stream_buffer_pointers" => _get_stream_buffer_pointers as *const () as usize,
        "fopen" => fopen as *const () as usize,
        "fopen_s" => fopen_s as *const () as usize,
        "_wfopen" => _wfopen as *const () as usize,
        "_wfopen_s" => _wfopen_s as *const () as usize,
        "_fsopen" => _fsopen as *const () as usize,
        "_wfsopen" => _wfsopen as *const () as usize,
        "fclose" => fclose as *const () as usize,
        "fread" => fread as *const () as usize,
        "fread_s" => fread_s as *const () as usize,
        "fwrite" => fwrite as *const () as usize,
        "fseek" => fseek as *const () as usize,
        "_fseeki64" => _fseeki64 as *const () as usize,
        "ftell" => ftell as *const () as usize,
        "_ftelli64" => _ftelli64 as *const () as usize,
        "fgetpos" => fgetpos as *const () as usize,
        "fsetpos" => fsetpos as *const () as usize,
        "rewind" => rewind as *const () as usize,
        "fflush" => fflush as *const () as usize,
        "fgetc" | "getc" => fgetc as *const () as usize,
        "fputc" | "putc" => fputc as *const () as usize,
        "ungetc" => ungetc as *const () as usize,
        "fgets" => fgets as *const () as usize,
        "fputs" => fputs as *const () as usize,
        "puts" => puts as *const () as usize,
        "putchar" => putchar as *const () as usize,
        "ferror" => ferror as *const () as usize,
        "feof" => feof as *const () as usize,
        "clearerr" => clearerr as *const () as usize,
        "setvbuf" => setvbuf as *const () as usize,
        "_lock_file" => _lock_file as *const () as usize,
        "_unlock_file" => _unlock_file as *const () as usize,
        "_fileno" => _fileno as *const () as usize,
        "_isatty" => _isatty as *const () as usize,
        "_setmode" => _setmode as *const () as usize,
        "_open" => _open as *const () as usize,
        "_wopen" => _wopen as *const () as usize,
        "_sopen_s" => _sopen_s as *const () as usize,
        "_wsopen_s" => _wsopen_s as *const () as usize,
        "_close" => _close as *const () as usize,
        "_read" => _read as *const () as usize,
        "_write" => _write as *const () as usize,
        "_lseek" => _lseek as *const () as usize,
        "_lseeki64" => _lseeki64 as *const () as usize,
        "_wstat64" | "_wstat64i32" => _wstat64 as *const () as usize,
        "_stat64" | "_stat64i32" => _stat64 as *const () as usize,
        "_fstat64" | "_fstat64i32" => _fstat64 as *const () as usize,
        "remove" | "_unlink" => remove as *const () as usize,
        "_wremove" | "_wunlink" => _wremove as *const () as usize,
        "_access" => _access as *const () as usize,
        "_waccess" => _waccess as *const () as usize,
        "_mkdir" => _mkdir as *const () as usize,
        "_wmkdir" => _wmkdir as *const () as usize,
        "__stdio_common_vsprintf" | "__stdio_common_vsprintf_p" => {
            __stdio_common_vsprintf as *const () as usize
        }
        "__stdio_common_vsprintf_s" => __stdio_common_vsprintf_s as *const () as usize,
        "__stdio_common_vsnprintf_s" => __stdio_common_vsnprintf_s as *const () as usize,
        "__stdio_common_vswprintf" | "__stdio_common_vswprintf_p" => {
            __stdio_common_vswprintf as *const () as usize
        }
        "__stdio_common_vswprintf_s" => __stdio_common_vswprintf_s as *const () as usize,
        "__stdio_common_vsnwprintf_s" => __stdio_common_vsnwprintf_s as *const () as usize,
        "__stdio_common_vfprintf" | "__stdio_common_vfprintf_s" => {
            __stdio_common_vfprintf as *const () as usize
        }
        "__stdio_common_vfwprintf" | "__stdio_common_vfwprintf_s" => {
            __stdio_common_vfwprintf as *const () as usize
        }
        "__stdio_common_vsscanf" => __stdio_common_vsscanf as *const () as usize,
        "__stdio_common_vswscanf" => __stdio_common_vswscanf as *const () as usize,
        // Convert
        "atoi" => atoi as *const () as usize,
        "atol" => atol as *const () as usize,
        "atoll" => atoll as *const () as usize,
        "atof" => atof as *const () as usize,
        "_wtoi" | "_wtol" => _wtoi as *const () as usize,
        "strtol" => strtol as *const () as usize,
        "strtoul" => strtoul as *const () as usize,
        "strtoll" | "_strtoi64" => strtoll as *const () as usize,
        "strtoull" | "_strtoui64" => strtoull as *const () as usize,
        "strtod" | "strtold" => strtod as *const () as usize,
        "strtof" => strtof as *const () as usize,
        "wcstol" => wcstol as *const () as usize,
        "wcstoul" => wcstoul as *const () as usize,
        "wcstoll" | "_wcstoi64" => wcstoll as *const () as usize,
        "wcstoull" | "_wcstoui64" => wcstoull as *const () as usize,
        "wcstombs" => wcstombs as *const () as usize,
        "wcstombs_s" => wcstombs_s as *const () as usize,
        "mbstowcs" => mbstowcs as *const () as usize,
        "mbstowcs_s" => mbstowcs_s as *const () as usize,
        "_itoa" | "_ltoa" => _itoa as *const () as usize,
        "_itoa_s" => _itoa_s as *const () as usize,
        "btowc" => btowc as *const () as usize,
        "wctob" => wctob as *const () as usize,
        // Math
        "__setusermatherr" => __setusermatherr as *const () as usize,
        "_isnan" => _isnan as *const () as usize,
        "_isnanf" => _isnanf as *const () as usize,
        "_finite" => _finite as *const () as usize,
        "_finitef" => _finitef as *const () as usize,
        "_dtest" | "_ldtest" => _dtest as *const () as usize,
        "_fdtest" => _fdtest as *const () as usize,
        "_fdsign" => _fdsign as *const () as usize,
        "_dsign" => _dsign as *const () as usize,
        "_copysign" | "copysign" => _copysign as *const () as usize,
        "_copysignf" | "copysignf" => _copysignf as *const () as usize,
        "_chgsign" => _chgsign as *const () as usize,
        "_chgsignf" => _chgsignf as *const () as usize,
        "acos" => acos as *const () as usize,
        "acosf" => acosf as *const () as usize,
        "asin" => asin as *const () as usize,
        "asinf" => asinf as *const () as usize,
        "atan" => atan as *const () as usize,
        "atanf" => atanf as *const () as usize,
        "atan2" => atan2 as *const () as usize,
        "atan2f" => atan2f as *const () as usize,
        "cos" => cos as *const () as usize,
        "cosf" => cosf as *const () as usize,
        "sin" => sin as *const () as usize,
        "sinf" => sinf as *const () as usize,
        "tan" => tan as *const () as usize,
        "tanf" => tanf as *const () as usize,
        "cosh" => cosh as *const () as usize,
        "coshf" => coshf as *const () as usize,
        "sinh" => sinh as *const () as usize,
        "sinhf" => sinhf as *const () as usize,
        "tanh" => tanh as *const () as usize,
        "tanhf" => tanhf as *const () as usize,
        "exp" => exp as *const () as usize,
        "expf" => expf as *const () as usize,
        "exp2" => exp2 as *const () as usize,
        "exp2f" => exp2f as *const () as usize,
        "log" => log as *const () as usize,
        "logf" => logf as *const () as usize,
        "log10" => log10 as *const () as usize,
        "log10f" => log10f as *const () as usize,
        "log2" => log2 as *const () as usize,
        "log2f" => log2f as *const () as usize,
        "pow" => pow as *const () as usize,
        "powf" => powf as *const () as usize,
        "sqrt" => sqrt as *const () as usize,
        "sqrtf" => sqrtf as *const () as usize,
        "cbrt" => cbrt as *const () as usize,
        "cbrtf" => cbrtf_w as *const () as usize,
        "erf" => erf_w as *const () as usize,
        "erff" => erff_w as *const () as usize,
        "ceil" => ceil as *const () as usize,
        "ceilf" => ceilf as *const () as usize,
        "floor" => floor as *const () as usize,
        "floorf" => floorf as *const () as usize,
        "trunc" => trunc as *const () as usize,
        "truncf" => truncf as *const () as usize,
        "round" => round as *const () as usize,
        "roundf" => roundf as *const () as usize,
        "lround" => lround_w as *const () as usize,
        "lroundf" => lroundf_w as *const () as usize,
        "fmod" => fmod as *const () as usize,
        "fmodf" => fmodf as *const () as usize,
        "modf" => modf as *const () as usize,
        "modff" => modff as *const () as usize,
        "remainder" => remainder_w as *const () as usize,
        "remainderf" => remainderf_w as *const () as usize,
        "nextafter" => nextafter_w as *const () as usize,
        "nextafterf" => nextafterf_w as *const () as usize,
        "nexttowardf" => nexttowardf_w as *const () as usize,
        "fabs" => fabs as *const () as usize,
        "fabsf" => fabsf as *const () as usize,
        "hypot" | "_hypot" => hypot as *const () as usize,
        "hypotf" | "_hypotf" => hypotf as *const () as usize,
        "ldexp" => ldexp as *const () as usize,
        "ldexpf" => ldexpf as *const () as usize,
        "frexp" => frexp as *const () as usize,
        // Time & Locale
        "_time64" => _time64 as *const () as usize,
        "_time32" => _time32 as *const () as usize,
        "_difftime64" => _difftime64 as *const () as usize,
        "_ftime64" => _ftime64 as *const () as usize,
        "_ftime64_s" => _ftime64_s as *const () as usize,
        "_gmtime64" => _gmtime64 as *const () as usize,
        "_gmtime64_s" => _gmtime64_s as *const () as usize,
        "_localtime64" => _localtime64 as *const () as usize,
        "_localtime64_s" => _localtime64_s as *const () as usize,
        "_mktime64" => _mktime64 as *const () as usize,
        "_mkgmtime64" => _mkgmtime64 as *const () as usize,
        "strftime" => strftime as *const () as usize,
        "_strftime_l" => _strftime_l as *const () as usize,
        "_Strftime" => _Strftime as *const () as usize,
        "clock" => clock as *const () as usize,
        "_tzset" => _tzset as *const () as usize,
        "_Getdays" => _Getdays as *const () as usize,
        "_Getmonths" => _Getmonths as *const () as usize,
        "_W_Getdays" => _W_Getdays as *const () as usize,
        "_W_Getmonths" => _W_Getmonths as *const () as usize,
        "localeconv" => localeconv as *const () as usize,
        "_configthreadlocale" => _configthreadlocale as *const () as usize,
        "setlocale" => setlocale as *const () as usize,
        "_wsetlocale" => _wsetlocale as *const () as usize,
        "___lc_codepage_func" => ___lc_codepage_func as *const () as usize,
        "___lc_collate_cp_func" => ___lc_collate_cp_func as *const () as usize,
        "_lock_locales" => _lock_locales as *const () as usize,
        "_unlock_locales" => _unlock_locales as *const () as usize,
        // Utility & Env
        "qsort" => qsort as *const () as usize,
        "qsort_s" => qsort_s as *const () as usize,
        "bsearch" => bsearch as *const () as usize,
        "bsearch_s" => bsearch_s as *const () as usize,
        "rand" => rand as *const () as usize,
        "rand_s" => rand_s as *const () as usize,
        "srand" => srand as *const () as usize,
        "abs" => abs as *const () as usize,
        "labs" => labs as *const () as usize,
        "llabs" => llabs as *const () as usize,
        "getenv" => getenv as *const () as usize,
        "getenv_s" => getenv_s as *const () as usize,
        // VCRUNTIME fallback
        "__C_specific_handler" => __C_specific_handler as *const () as usize,
        "_purecall" => _purecall as *const () as usize,
        "_set_purecall_handler" => _set_purecall_handler as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    static INIT_CALLS: AtomicU32 = AtomicU32::new(0);
    extern "win64" fn init_a() { INIT_CALLS.fetch_add(1, Ordering::SeqCst); }
    extern "win64" fn init_b() { INIT_CALLS.fetch_add(10, Ordering::SeqCst); }
    extern "win64" fn init_e_ok() -> i32 { INIT_CALLS.fetch_add(100, Ordering::SeqCst); 0 }
    extern "win64" fn init_e_fail() -> i32 { 42 }

    #[test]
    fn initterm_and_argv_work_in_win64_abi() {
        INIT_CALLS.store(0, Ordering::SeqCst);
        let tbl = [0usize, init_a as *const () as usize, 0, init_b as *const () as usize];
        _initterm(tbl.as_ptr(), unsafe { tbl.as_ptr().add(tbl.len()) });
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 11);

        let tbl_e = [init_e_ok as *const () as usize, init_e_fail as *const () as usize, init_a as *const () as usize];
        let rc = _initterm_e(tbl_e.as_ptr(), unsafe { tbl_e.as_ptr().add(tbl_e.len()) });
        assert_eq!(rc, 42);
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 111);

        let argc = unsafe { *__p___argc() };
        let argv = unsafe { *__p___argv() };
        assert_eq!(argc, 1);
        assert!(!argv.is_null());
        let arg0 = unsafe { *argv };
        assert!(!arg0.is_null());
        assert!(read_cstr(arg0).contains("G:\\"));
    }

    #[test]
    fn win64_va_list_vsprintf_and_vsscanf_roundtrip() {
        let wide_hi: Vec<u16> = "ArcB580\0".encode_utf16().collect();
        let narrow = c"Xe2";
        let args: [u64; 5] = [
            narrow.as_ptr() as u64,
            wide_hi.as_ptr() as u64,
            (-42i64) as u64,
            0xBEEFu64,
            (3.25f64).to_bits(),
        ];
        let mut out = [0i8; 128];
        let n = __stdio_common_vsprintf(
            2,
            out.as_mut_ptr(),
            out.len(),
            c"%s %ls %d 0x%X %.2f".as_ptr(),
            null_mut(),
            args.as_ptr(),
        );
        assert!(n > 0);
        let text = read_cstr(out.as_ptr());
        assert_eq!(text, "Xe2 ArcB580 -42 0xBEEF 3.25");

        // Now scan back with __stdio_common_vsscanf!
        let mut s_out = [0u8; 32];
        let mut d_out = 0i32;
        let mut x_out = 0u32;
        let mut f_out = 0.0f32;
        let scan_args: [u64; 4] = [
            s_out.as_mut_ptr() as u64,
            (&raw mut d_out) as u64,
            (&raw mut x_out) as u64,
            (&raw mut f_out) as u64,
        ];
        let c_text = CString::new(text).unwrap();
        let matched = __stdio_common_vsscanf(
            0,
            c_text.as_ptr(),
            c_text.as_bytes().len(),
            c"%s %*s %d 0x%X %f".as_ptr(),
            null_mut(),
            scan_args.as_ptr(),
        );
        assert_eq!(matched, 4);
        assert_eq!(read_cstr(s_out.as_ptr().cast()), "Xe2");
        assert_eq!(d_out, -42);
        assert_eq!(x_out, 0xBEEF);
        assert!((f_out - 3.25).abs() < 1e-5);
    }

    #[test]
    fn utf16_wcs_functions_operate_on_16bit_units() {
        let mut buf = [0u16; 32];
        let a: Vec<u16> = "Hello\0".encode_utf16().collect();
        let b: Vec<u16> = " World\0".encode_utf16().collect();
        assert_eq!(wcslen(a.as_ptr()), 5);
        assert_eq!(wcscpy_s(buf.as_mut_ptr(), buf.len(), a.as_ptr()), 0);
        assert_eq!(wcscat_s(buf.as_mut_ptr(), buf.len(), b.as_ptr()), 0);
        assert_eq!(read_utf16(buf.as_ptr()), "Hello World");
        assert_eq!(_wcsnicmp(buf.as_ptr(), "hElLo\0".encode_utf16().collect::<Vec<_>>().as_ptr(), 5), 0);
        let tok_delim: Vec<u16> = " \0".encode_utf16().collect();
        let mut ctx = null_mut();
        let t1 = wcstok_s(buf.as_mut_ptr(), tok_delim.as_ptr(), &mut ctx);
        let t2 = wcstok_s(null_mut(), tok_delim.as_ptr(), &mut ctx);
        assert_eq!(read_utf16(t1), "Hello");
        assert_eq!(read_utf16(t2), "World");
    }

    extern "win64" fn cmp_i32(a: *const c_void, b: *const c_void) -> i32 {
        unsafe { (*(a.cast::<i32>())).cmp(&*(b.cast::<i32>())) as i32 }
    }

    #[test]
    fn qsort_and_bsearch_invoke_win64_comparator() {
        let mut vals = [9i32, -3, 42, 7, 0, -10];
        qsort(vals.as_mut_ptr().cast(), vals.len(), size_of::<i32>(), cmp_i32);
        assert_eq!(vals, [-10, -3, 0, 7, 9, 42]);
        let key = 7i32;
        let found = bsearch((&raw const key).cast(), vals.as_ptr().cast(), vals.len(), size_of::<i32>(), cmp_i32);
        assert!(!found.is_null());
        assert_eq!(unsafe { *found.cast::<i32>() }, 7);
    }
}
