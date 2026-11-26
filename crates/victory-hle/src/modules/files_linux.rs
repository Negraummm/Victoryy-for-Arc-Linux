//! Native Linux Case-Insensitive Virtual File System (VFS) for Xbox drives
//! (`G:\`, `T:\`, `C:\`, `D:\`, `\\?\`).
//!
//! Translates Windows/Xbox paths to host Linux directories with a cached
//! case-insensitive component resolver so repeated `.rpf` / streaming lookups
//! incur zero directory scan overhead.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use crate::pal_linux::{
    BOOL, ERROR_FILE_NOT_FOUND, ERROR_NO_MORE_FILES, FileObj, FindObj, HANDLE, HandleKind,
    INVALID_HANDLE_VALUE, get_handle, insert_handle,
};
use crate::{HleModule, hle_export};
use victory_loader::linux_teb::set_last_error;

static DRIVES: LazyLock<Mutex<HashMap<char, PathBuf>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Cache `(parent_dir_path, lowercase_child_name) -> actual_child_name`.
static DIR_CACHE: LazyLock<Mutex<HashMap<PathBuf, HashMap<String, String>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn mount(root: &Path) -> Option<char> {
    let abs = std::path::absolute(root).unwrap_or_else(|_| root.to_owned());
    let mut map = DRIVES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((&ch, _)) = map.iter().find(|(_, p)| **p == abs) {
        return Some(ch);
    }
    let letter = ('D'..='Z').rev().find(|c| !map.contains_key(c))?;
    tracing::info!(drive = %letter, root = %abs.display(), "Linux VFS virtual drive");
    map.insert(letter, abs);
    Some(letter)
}

pub fn mount_at(letter: char, root: &Path) {
    let ch = letter.to_ascii_uppercase();
    let abs = std::path::absolute(root).unwrap_or_else(|_| root.to_owned());
    tracing::info!(drive = %ch, root = %abs.display(), "Linux VFS virtual drive");
    DRIVES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ch, abs);
    DIR_CACHE.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Translates a Windows/Xbox path (`G:\Foo\Bar.rpf`, `\\?\T:\temp.bin`, `/foo/bar`)
/// into a resolved Linux host `PathBuf` using cached case-insensitive lookup.
pub fn translate_path(win_path: &str) -> PathBuf {
    let s = win_path
        .strip_prefix(r"\\?\")
        .or_else(|| win_path.strip_prefix(r"\??\"))
        .unwrap_or(win_path);

    let (root, rest) = if s.len() >= 2 && s.as_bytes()[1] == b':' {
        let drive = (s.as_bytes()[0] as char).to_ascii_uppercase();
        let rest = s[2..].trim_start_matches(['\\', '/']);
        let base = DRIVES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&drive)
            .cloned()
            .unwrap_or_else(|| PathBuf::from(format!("/tmp/victory-drive-{drive}")));
        (base, rest)
    } else if s.starts_with('/') {
        return PathBuf::from(s);
    } else {
        (std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")), s)
    };

    let mut cur = root;
    for part in rest.split(['\\', '/']).filter(|p| !p.is_empty() && *p != ".") {
        if part == ".." {
            cur.pop();
            continue;
        }
        let exact = cur.join(part);
        if exact.exists() {
            cur = exact;
            continue;
        }
        let lower = part.to_ascii_lowercase();
        let resolved = lookup_child_ci(&cur, &lower);
        cur = match resolved {
            Some(real) => cur.join(real),
            None => exact,
        };
    }
    cur
}

fn lookup_child_ci(dir: &Path, lower: &str) -> Option<String> {
    let mut cache = DIR_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entries) = cache.get(dir)
        && let Some(found) = entries.get(lower)
    {
        return Some(found.clone());
    }
    let rd = std::fs::read_dir(dir).ok()?;
    let mut entries = HashMap::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        entries.insert(name.to_ascii_lowercase(), name);
    }
    let hit = entries.get(lower).cloned();
    cache.insert(dir.to_path_buf(), entries);
    hit
}

pub fn invalidate_dir_cache(path: &Path) {
    if let Some(parent) = path.parent() {
        DIR_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(parent);
    }
}

fn read_wide(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe {
        let len = (0..).take_while(|&i| *p.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(p, len))
    }
}

fn read_narrow(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Helper used directly by `dstorage.rs` on Linux to open a virtual-drive path.
pub fn open_host_file_w(path: *const u16) -> std::io::Result<File> {
    let resolved = translate_path(&read_wide(path));
    File::open(&resolved)
}

/// Translates a UTF-16 virtual-drive path to a NUL-terminated UTF-16 host path (`media.rs`).
/// Returns `None` if the drive letter is not mounted in our virtual drive table.
pub(crate) fn translate(wide: &[u16]) -> Option<Vec<u16>> {
    let text = String::from_utf16_lossy(wide);
    let s = text
        .strip_prefix(r"\\?\")
        .or_else(|| text.strip_prefix(r"\??\"))
        .unwrap_or(&text);
    if s.len() < 2 || s.as_bytes()[1] != b':' {
        return None;
    }
    let drive = (s.as_bytes()[0] as char).to_ascii_uppercase();
    if !DRIVES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&drive)
    {
        return None;
    }
    let resolved = translate_path(&text);
    Some(
        resolved
            .to_string_lossy()
            .encode_utf16()
            .chain([0])
            .collect(),
    )
}

pub extern "win64" fn GetFileAttributesExW(
    path: *const u16,
    _info_level: i32,
    out: *mut u8,
) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let resolved = translate_path(&read_wide(path));
    let Ok(meta) = std::fs::metadata(&resolved) else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    // WIN32_FILE_ATTRIBUTE_DATA (36 bytes): dwFileAttributes(+0), nFileSizeHigh(+28), nFileSizeLow(+32)
    unsafe {
        std::ptr::write_bytes(out, 0, 36);
        let attrs: u32 = if meta.is_dir() { 0x10 } else { 0x80 };
        (out as *mut u32).write_unaligned(attrs);
        let len = meta.size();
        (out.add(28) as *mut u32).write_unaligned((len >> 32) as u32);
        (out.add(32) as *mut u32).write_unaligned(len as u32);
    }
    1
}

fn open_file_impl(win_path: &str, access: u32, disp: u32) -> HANDLE {
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const CREATE_NEW: u32 = 1;
    const CREATE_ALWAYS: u32 = 2;
    const OPEN_EXISTING: u32 = 3;
    const OPEN_ALWAYS: u32 = 4;
    const TRUNCATE_EXISTING: u32 = 5;

    let path = translate_path(win_path);
    let write = (access & GENERIC_WRITE) != 0 || matches!(disp, CREATE_NEW | CREATE_ALWAYS | TRUNCATE_EXISTING);
    let mut opts = OpenOptions::new();
    opts.read(true);
    if write {
        opts.write(true);
    }
    match disp {
        CREATE_NEW => {
            opts.create_new(true);
        }
        CREATE_ALWAYS => {
            opts.create(true).truncate(true);
        }
        OPEN_ALWAYS => {
            opts.create(true);
        }
        TRUNCATE_EXISTING => {
            opts.truncate(true);
        }
        OPEN_EXISTING | _ => {}
    }
    if write && let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
        invalidate_dir_cache(&path);
    }
    match opts.open(&path) {
        Ok(file) => {
            let h = insert_handle(HandleKind::File(Arc::new(Mutex::new(FileObj {
                file,
                path: path.clone(),
            }))));
            victory_loader::linux_signal::record_trace_event(&format!(
                "CreateFile({win_path}) -> ok"
            ));
            h
        }
        Err(_) => {
            victory_loader::linux_signal::record_trace_event(&format!(
                "CreateFile({win_path}) -> NOT_FOUND"
            ));
            set_last_error(ERROR_FILE_NOT_FOUND);
            INVALID_HANDLE_VALUE
        }
    }
}

pub extern "win64" fn CreateFileW(
    path: *const u16,
    access: u32,
    _share: u32,
    _sa: *const c_void,
    disp: u32,
    _flags: u32,
    _template: HANDLE,
) -> HANDLE {
    open_file_impl(&read_wide(path), access, disp)
}

pub extern "win64" fn CreateFileA(
    path: *const c_char,
    access: u32,
    _share: u32,
    _sa: *const c_void,
    disp: u32,
    _flags: u32,
    _template: HANDLE,
) -> HANDLE {
    open_file_impl(&read_narrow(path), access, disp)
}

pub extern "win64" fn CreateFile2(
    path: *const u16,
    access: u32,
    share: u32,
    disp: u32,
    _ext: *const c_void,
) -> HANDLE {
    CreateFileW(path, access, share, std::ptr::null(), disp, 0, std::ptr::null_mut())
}

#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    event: HANDLE,
}

pub extern "win64" fn ReadFile(
    h: HANDLE,
    buf: *mut u8,
    len: u32,
    read_out: *mut u32,
    overlapped: *mut c_void,
) -> BOOL {
    use std::os::unix::fs::FileExt;
    let Some(HandleKind::File(f)) = get_handle(h) else {
        return 0;
    };
    if !buf.is_null() && len > 0 {
        victory_gpu::kernel_will_write(buf as usize, len as usize);
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(buf, len as usize) };
    let mut obj = f.lock().unwrap_or_else(|e| e.into_inner());
    let res = if !overlapped.is_null() {
        let ov = unsafe { &mut *(overlapped as *mut Overlapped) };
        let off = u64::from(ov.offset) | (u64::from(ov.offset_high) << 32);
        let mut done = 0usize;
        let mut err = None;
        while done < slice.len() {
            match obj.file.read_at(&mut slice[done..], off + done as u64) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        match err {
            None => {
                ov.internal = 0;
                ov.internal_high = done;
                if !ov.event.is_null() {
                    crate::pal_linux::SetEvent(ov.event);
                }
                Ok(done)
            }
            Some(e) => Err(e),
        }
    } else {
        obj.file.read(slice)
    };
    match res {
        Ok(n) => {
            if !read_out.is_null() {
                unsafe { read_out.write(n as u32) };
            }
            1
        }
        Err(_) => 0,
    }
}

pub extern "win64" fn WriteFile(
    h: HANDLE,
    buf: *const u8,
    len: u32,
    written_out: *mut u32,
    overlapped: *mut c_void,
) -> BOOL {
    use std::os::unix::fs::FileExt;
    let Some(HandleKind::File(f)) = get_handle(h) else {
        return 0;
    };
    let slice = unsafe { std::slice::from_raw_parts(buf, len as usize) };
    let mut obj = f.lock().unwrap_or_else(|e| e.into_inner());
    let res = if !overlapped.is_null() {
        let ov = unsafe { &mut *(overlapped as *mut Overlapped) };
        let off = u64::from(ov.offset) | (u64::from(ov.offset_high) << 32);
        match obj.file.write_at(slice, off) {
            Ok(n) => {
                ov.internal = 0;
                ov.internal_high = n;
                if !ov.event.is_null() {
                    crate::pal_linux::SetEvent(ov.event);
                }
                Ok(n)
            }
            Err(e) => Err(e),
        }
    } else {
        obj.file.write(slice)
    };
    match res {
        Ok(n) => {
            if !written_out.is_null() {
                unsafe { written_out.write(n as u32) };
            }
            1
        }
        Err(_) => 0,
    }
}

pub extern "win64" fn SetFilePointerEx(
    h: HANDLE,
    distance: i64,
    new_pos: *mut i64,
    method: u32,
) -> BOOL {
    let Some(HandleKind::File(f)) = get_handle(h) else {
        return 0;
    };
    let from = match method {
        0 => SeekFrom::Start(distance as u64),
        1 => SeekFrom::Current(distance),
        2 => SeekFrom::End(distance),
        _ => return 0,
    };
    let mut obj = f.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.seek(from) {
        Ok(pos) => {
            if !new_pos.is_null() {
                unsafe { new_pos.write(pos as i64) };
            }
            1
        }
        Err(_) => 0,
    }
}

pub extern "win64" fn GetFileSizeEx(h: HANDLE, size_out: *mut i64) -> BOOL {
    let Some(HandleKind::File(f)) = get_handle(h) else {
        return 0;
    };
    let obj = f.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.metadata() {
        Ok(m) => {
            if !size_out.is_null() {
                unsafe { size_out.write(m.len() as i64) };
            }
            1
        }
        Err(_) => 0,
    }
}

pub extern "win64" fn GetFileAttributesW(path: *const u16) -> u32 {
    attrs_for(&translate_path(&read_wide(path)))
}

pub extern "win64" fn GetFileAttributesA(path: *const c_char) -> u32 {
    attrs_for(&translate_path(&read_narrow(path)))
}

fn attrs_for(path: &Path) -> u32 {
    match std::fs::metadata(path) {
        Ok(m) if m.is_dir() => 0x10, // FILE_ATTRIBUTE_DIRECTORY
        Ok(_) => 0x80,               // FILE_ATTRIBUTE_NORMAL
        Err(_) => {
            set_last_error(ERROR_FILE_NOT_FOUND);
            u32::MAX
        }
    }
}

pub extern "win64" fn CreateDirectoryW(path: *const u16, _sa: *const c_void) -> BOOL {
    let p = translate_path(&read_wide(path));
    invalidate_dir_cache(&p);
    i32::from(std::fs::create_dir_all(&p).is_ok())
}

pub extern "win64" fn CreateDirectoryA(path: *const c_char, _sa: *const c_void) -> BOOL {
    let p = translate_path(&read_narrow(path));
    invalidate_dir_cache(&p);
    i32::from(std::fs::create_dir_all(&p).is_ok())
}

pub extern "win64" fn DeleteFileW(path: *const u16) -> BOOL {
    let p = translate_path(&read_wide(path));
    invalidate_dir_cache(&p);
    i32::from(std::fs::remove_file(&p).is_ok())
}

pub extern "win64" fn DeleteFileA(path: *const c_char) -> BOOL {
    let p = translate_path(&read_narrow(path));
    invalidate_dir_cache(&p);
    i32::from(std::fs::remove_file(&p).is_ok())
}

pub extern "win64" fn MoveFileExW(src: *const u16, dst: *const u16, _flags: u32) -> BOOL {
    let s = translate_path(&read_wide(src));
    let d = translate_path(&read_wide(dst));
    invalidate_dir_cache(&s);
    invalidate_dir_cache(&d);
    i32::from(std::fs::rename(&s, &d).is_ok())
}

pub extern "win64" fn FlushFileBuffers(h: HANDLE) -> BOOL {
    let Some(HandleKind::File(f)) = get_handle(h) else {
        return 0;
    };
    let obj = f.lock().unwrap_or_else(|e| e.into_inner());
    i32::from(obj.file.sync_data().is_ok())
}

pub extern "win64" fn SetEndOfFile(h: HANDLE) -> BOOL {
    let Some(HandleKind::File(f)) = get_handle(h) else {
        return 0;
    };
    let mut obj = f.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.stream_position().and_then(|pos| obj.file.set_len(pos)) {
        Ok(()) => 1,
        Err(_) => 0,
    }
}

pub extern "win64" fn FindFirstFileW(pattern: *const u16, out: *mut u8) -> HANDLE {
    let pat = read_wide(pattern);
    let p = translate_path(&pat);
    let (dir, mask) = match (p.parent(), p.file_name()) {
        (Some(d), Some(m)) => (d.to_path_buf(), m.to_string_lossy().to_ascii_lowercase()),
        _ => {
            set_last_error(ERROR_FILE_NOT_FOUND);
            return INVALID_HANDLE_VALUE;
        }
    };
    let Ok(rd) = std::fs::read_dir(&dir) else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VALUE;
    };
    let mut entries = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if wildcard_match(&mask, &name.to_ascii_lowercase())
            && let Ok(meta) = e.metadata()
        {
            entries.push((name, meta));
        }
    }
    if entries.is_empty() {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VALUE;
    }
    write_find_data_w(out, &entries[0].0, &entries[0].1);
    insert_handle(HandleKind::Find(Arc::new(Mutex::new(FindObj {
        entries,
        index: 1,
    }))))
}

pub extern "win64" fn FindNextFileW(h: HANDLE, out: *mut u8) -> BOOL {
    let Some(HandleKind::Find(f)) = get_handle(h) else {
        return 0;
    };
    let mut obj = f.lock().unwrap_or_else(|e| e.into_inner());
    if obj.index >= obj.entries.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let idx = obj.index;
    obj.index += 1;
    write_find_data_w(out, &obj.entries[idx].0, &obj.entries[idx].1);
    1
}

pub extern "win64" fn FindClose(h: HANDLE) -> BOOL {
    crate::pal_linux::close_handle(h)
}

fn write_find_data_w(out: *mut u8, name: &str, meta: &std::fs::Metadata) {
    if out.is_null() {
        return;
    }
    // WIN32_FIND_DATAW (592 bytes): dwFileAttributes(+0), nFileSizeHigh(+28),
    // nFileSizeLow(+32), cFileName[260] (+44).
    unsafe {
        std::ptr::write_bytes(out, 0, 592);
        let attrs: u32 = if meta.is_dir() { 0x10 } else { 0x80 };
        (out as *mut u32).write_unaligned(attrs);
        let size = meta.size();
        (out.add(28) as *mut u32).write_unaligned((size >> 32) as u32);
        (out.add(32) as *mut u32).write_unaligned(size as u32);
        let dst = out.add(44) as *mut u16;
        for (i, u) in name.encode_utf16().take(259).enumerate() {
            dst.add(i).write_unaligned(u);
        }
    }
}

fn wildcard_match(pat: &str, text: &str) -> bool {
    if pat == "*" || pat == "*.*" {
        return true;
    }
    let (p, t) = (pat.as_bytes(), text.as_bytes());
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut match_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star = Some(pi);
            pi += 1;
            match_ti = ti;
        } else if let Some(sp) = star {
            pi = sp + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "files",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-file-*",
            "api-ms-win-core-handle-*",
        ],
        exports: vec![
            hle_export!(CreateFileW),
            hle_export!(CreateFileA),
            hle_export!(CreateFile2),
            hle_export!(ReadFile),
            hle_export!(WriteFile),
            hle_export!(SetFilePointerEx),
            hle_export!(GetFileSizeEx),
            hle_export!(GetFileAttributesW),
            hle_export!(GetFileAttributesA),
            hle_export!(GetFileAttributesExW),
            hle_export!(CreateDirectoryW),
            hle_export!(CreateDirectoryA),
            hle_export!(DeleteFileW),
            hle_export!(DeleteFileA),
            hle_export!(MoveFileExW),
            hle_export!(FlushFileBuffers),
            hle_export!(SetEndOfFile),
            hle_export!(FindFirstFileW),
            hle_export!(FindNextFileW),
            hle_export!(FindClose),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn case_insensitive_virtual_drive_resolves_nested_paths() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("Data/Models")).unwrap();
        let file = dir.path().join("Data/Models/Hero.BIN");
        std::fs::write(&file, b"ok").unwrap();

        mount_at('G', dir.path());
        let got = translate_path(r"\\?\g:\DATA\models\hero.bin");
        assert_eq!(got, file);
    }

    #[test]
    fn overlapped_read_write_uses_offset_and_signals_event() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("overlapped.bin");
        std::fs::write(&file_path, b"0123456789ABCDEF").unwrap();
        mount_at('T', dir.path());

        let wpath: Vec<u16> = "T:\\overlapped.bin\0".encode_utf16().collect();
        let h = CreateFileW(
            wpath.as_ptr(),
            0xC000_0000, // GENERIC_READ | GENERIC_WRITE
            3,
            std::ptr::null(),
            3, // OPEN_EXISTING
            0,
            std::ptr::null_mut(),
        );
        assert_ne!(h, INVALID_HANDLE_VALUE);

        let ev = crate::pal_linux::CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
        assert!(!ev.is_null());

        let mut ov = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 10,
            offset_high: 0,
            event: ev,
        };
        let mut buf = [0u8; 6];
        let mut read = 0u32;
        assert_eq!(
            ReadFile(h, buf.as_mut_ptr(), 6, &mut read, (&raw mut ov).cast()),
            1
        );
        assert_eq!(read, 6);
        assert_eq!(&buf, b"ABCDEF");
        assert_eq!(ov.internal_high, 6);
        assert_eq!(crate::pal_linux::WaitForSingleObject(ev, 0), 0);

        // OVERLAPPED WriteFile at offset 4 must overwrite bytes 4..8 without moving cursor 0.
        ov.offset = 4;
        let mut written = 0u32;
        assert_eq!(
            WriteFile(h, b"WXYZ".as_ptr(), 4, &mut written, (&raw mut ov).cast()),
            1
        );
        assert_eq!(written, 4);
        assert_eq!(std::fs::read(&file_path).unwrap(), b"0123WXYZ89ABCDEF");

        crate::pal_linux::CloseHandle(ev);
        crate::pal_linux::CloseHandle(h);
    }
}
