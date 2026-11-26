//! Native Linux PE32+ image mapper, import binder, executable Win64 thunks,
//! static TLS manager, and thread lifecycle dispatcher.
//!
//! Runs Xbox Series X|S PE64 images natively in this Linux x86-64 process
//! without Wine or Proton:
//! - Maps PE headers and sections via `mmap`/`mprotect` (honoring preferred
//!   `image_base` via `MAP_FIXED_NOREPLACE` and applying `DIR64`/`HIGHLOW`
//!   base relocations when moved);
//! - Resolves PE exports directly from `ImageInfo.exports` (name, ordinal,
//!   and forwarded exports);
//! - Binds IAT and delay-load IAT slots to `extern "win64"` HLE/title functions
//!   or generated `ThunkBlock` stubs;
//! - Installs Win64 TEB/PEB on `gs:` (`ARCH_SET_GS`), static TLS blocks, and a
//!   2 MiB `sigaltstack` on every guest thread.

use std::collections::HashSet;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use victory_pe::layout::{self, dir};
use victory_pe::{ImageInfo, ImportSymbol};

use crate::linux_signal::{
    install_signal_handlers, log_crash, register_mapped_image, unregister_mapped_image,
};
use crate::linux_teb::{init_guest_thread, register_static_tls, set_peb_image_base};
use crate::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportResolver, PreparedImage, Provenance, Resolution,
    prepare,
};

const DLL_THREAD_ATTACH: u32 = 2;
const DLL_THREAD_DETACH: u32 = 3;

const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const SCN_MEM_READ: u32 = 0x4000_0000;
const SCN_MEM_WRITE: u32 = 0x8000_0000;

/// What an unimplemented import does when called.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnimplementedPolicy {
    #[default]
    Trap,
    ReturnZero,
}

#[derive(Debug)]
pub struct ImportSite {
    pub dll: String,
    pub symbol: String,
    pub policy: UnimplementedPolicy,
    pub calls: AtomicU64,
}

static UNIMPLEMENTED_CALLS: AtomicU64 = AtomicU64::new(0);

pub fn unimplemented_call_count() -> u64 {
    UNIMPLEMENTED_CALLS.load(Ordering::Relaxed)
}

extern "win64" fn unimplemented_import(site: &'static ImportSite) -> u64 {
    UNIMPLEMENTED_CALLS.fetch_add(1, Ordering::Relaxed);
    let previous = site.calls.fetch_add(1, Ordering::Relaxed);
    crate::linux_signal::record_trace_event(&format!(
        "unimplemented {}!{} (call #{})",
        site.dll,
        site.symbol,
        previous + 1
    ));
    match site.policy {
        UnimplementedPolicy::ReturnZero => {
            if previous == 0 {
                tracing::warn!(
                    dll = %site.dll,
                    symbol = %site.symbol,
                    "unimplemented import called, returning 0"
                );
            }
            0
        }
        UnimplementedPolicy::Trap => {
            tracing::error!(
                dll = %site.dll,
                symbol = %site.symbol,
                "unimplemented import called"
            );
            let text = format!(
                "VIctory: unimplemented import {}!{} called",
                site.dll, site.symbol
            );
            log_crash(&text);
            std::process::abort();
        }
    }
}

const THUNK_SIZE: usize = 32;

/// Executable `mmap` block holding one Microsoft x64 ABI stub per unresolved import.
pub(crate) struct ThunkBlock {
    base: *mut u8,
    len: usize,
    used: usize,
}

impl ThunkBlock {
    pub(crate) fn new(count: usize) -> Result<Self> {
        let len = (count.max(1) * THUNK_SIZE).next_multiple_of(4096);
        // SAFETY: fresh anonymous RW mapping for code generation.
        let base = unsafe {
            libc::mmap(
                null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            bail!(
                "mmap(ThunkBlock) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(Self {
            base: base.cast(),
            len,
            used: 0,
        })
    }

    pub(crate) fn emit(&mut self, site: &'static ImportSite) -> Result<usize> {
        if self.used + THUNK_SIZE > self.len {
            bail!("import stub block is full");
        }
        let mut code = [0xCC_u8; THUNK_SIZE];
        // Microsoft x64 ABI: 1st arg in rcx, tail-jump to `unimplemented_import`.
        code[0..2].copy_from_slice(&[0x48, 0xB9]); // mov rcx, imm64
        code[2..10].copy_from_slice(&(site as *const ImportSite as u64).to_le_bytes());
        code[10..12].copy_from_slice(&[0x48, 0xB8]); // mov rax, imm64
        let handler = unimplemented_import as extern "win64" fn(&'static ImportSite) -> u64;
        code[12..20].copy_from_slice(&(handler as *const () as u64).to_le_bytes());
        code[20..22].copy_from_slice(&[0xFF, 0xE0]); // jmp rax
        // SAFETY: `used + THUNK_SIZE <= len`, mapping is RW.
        let at = unsafe {
            let at = self.base.add(self.used);
            std::ptr::copy_nonoverlapping(code.as_ptr(), at, THUNK_SIZE);
            at
        };
        self.used += THUNK_SIZE;
        Ok(at as usize)
    }

    pub(crate) fn seal(self) -> Result<()> {
        // SAFETY: transitions our own thunk page from RW to RX.
        if unsafe { libc::mprotect(self.base.cast(), self.len, libc::PROT_READ | libc::PROT_EXEC) }
            != 0
        {
            bail!(
                "mprotect(ThunkBlock) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(())
    }
}

/// A PE32+ title image mapped into this Linux process via `mmap`.
#[derive(Debug, Clone)]
pub struct LoadedImage {
    base: usize,
    mapped_len: usize,
    _path: PathBuf,
    info: ImageInfo,
}

unsafe impl Send for LoadedImage {}
unsafe impl Sync for LoadedImage {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingImport {
    pub dll: String,
    pub symbol: String,
}

#[derive(Debug, Default, Clone)]
pub struct BindReport {
    pub hle: usize,
    pub host: usize,
    pub title: usize,
    pub missing: Vec<MissingImport>,
}

struct MappedEntry {
    image: Arc<LoadedImage>,
    attached: bool,
    quiet: bool,
}

static IMAGES: Mutex<Vec<MappedEntry>> = Mutex::new(Vec::new());
static EXITING: AtomicBool = AtomicBool::new(false);

fn images() -> std::sync::MutexGuard<'static, Vec<MappedEntry>> {
    IMAGES.lock().unwrap_or_else(|e| e.into_inner())
}

fn register_image_lifecycle(image: &LoadedImage) {
    let mut list = images();
    list.retain(|m| m.image.base() != image.base());
    list.push(MappedEntry {
        image: Arc::new(image.clone()),
        attached: false,
        quiet: false,
    });
}

fn mark_attached(base: usize) {
    let mut list = images();
    if let Some(i) = list.iter().position(|m| m.image.base() == base) {
        let mut m = list.remove(i);
        m.attached = true;
        list.push(m);
    }
    static AT_EXIT: std::sync::Once = std::sync::Once::new();
    AT_EXIT.call_once(|| unsafe {
        libc::atexit(detach_all_on_exit);
    });
}

extern "C" fn detach_all_on_exit() {
    EXITING.store(true, Ordering::SeqCst);
    let attached: Vec<_> = images()
        .iter_mut()
        .filter(|m| m.attached)
        .map(|m| {
            m.attached = false;
            m.image.clone()
        })
        .collect();
    let (dlls, exes): (Vec<_>, Vec<_>) =
        attached.into_iter().rev().partition(|i| i.info().is_dll());
    for img in dlls.iter().chain(&exes) {
        // SAFETY: attached images are bound; non-null reserved signals process exit.
        unsafe {
            img.notify(
                DLL_PROCESS_DETACH,
                true,
                std::ptr::without_provenance_mut(1),
            )
        };
    }
}

/// Notifies all attached PE images of a new guest thread (`DLL_THREAD_ATTACH`).
pub fn notify_thread_attach() {
    if EXITING.load(Ordering::SeqCst) {
        return;
    }
    init_guest_thread();
    let list: Vec<_> = images()
        .iter()
        .filter(|m| m.attached)
        .map(|m| (m.image.clone(), !m.quiet))
        .collect();
    for (img, dll_main) in list {
        // SAFETY: attached image with bound imports.
        unsafe { img.notify(DLL_THREAD_ATTACH, dll_main, null_mut()) };
    }
}

/// Notifies all attached PE images of a thread exit (`DLL_THREAD_DETACH`).
pub fn notify_thread_detach() {
    if EXITING.load(Ordering::SeqCst) {
        return;
    }
    let list: Vec<_> = images()
        .iter()
        .filter(|m| m.attached)
        .map(|m| (m.image.clone(), !m.quiet))
        .collect();
    for (img, dll_main) in list.into_iter().rev() {
        // SAFETY: attached image with bound imports.
        unsafe { img.notify(DLL_THREAD_DETACH, dll_main, null_mut()) };
    }
}

pub fn disable_thread_calls(base: usize) -> Option<bool> {
    let mut list = images();
    let m = list.iter_mut().find(|m| m.image.base() == base)?;
    if m.image.info().tls.is_some() {
        return Some(false);
    }
    m.quiet = true;
    Some(true)
}

/// Maps a prepared PE32+ image directly into Linux virtual memory via `mmap`,
/// copies headers & sections, applies base relocations, registers `.pdata` and
/// `.tls`, and enforces section memory protections via `mprotect`.
pub fn load(prepared: &PreparedImage, dir: &Path) -> Result<LoadedImage> {
    victory_core::ensure_outside_repo(dir)?;
    let info = &prepared.info;
    let bytes = &prepared.bytes;
    let mapped_len = (info.size_of_image as usize).next_multiple_of(0x1_0000);
    if mapped_len == 0 {
        bail!("PE image has SizeOfImage == 0");
    }

    // Try mapping at the exact preferred ImageBase first (`MAP_FIXED_NOREPLACE`),
    // falling back to a kernel-chosen address if occupied.
    let base_ptr = map_image_region(info.image_base as usize, mapped_len, info.has_relocations)?;
    let base = base_ptr as usize;

    // Copy PE headers up to SizeOfHeaders (or first section raw offset).
    let opt = layout::optional_header_offset(bytes)
        .ok_or_else(|| anyhow::anyhow!("missing PE optional header"))?;
    let size_of_headers = layout::read_u32(bytes, opt + 60)
        .unwrap_or(0x1000)
        .min(bytes.len() as u32)
        .min(mapped_len as u32) as usize;
    // SAFETY: `base_ptr` is RW for `mapped_len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), base_ptr, size_of_headers);
    }

    // Copy each section into `[base + s.rva ..]`.
    for s in &info.sections {
        let dst_off = s.rva as usize;
        let raw_off = s.file_offset as usize;
        let raw_len = (s.file_size as usize).min(bytes.len().saturating_sub(raw_off));
        let copy_len = raw_len.min(mapped_len.saturating_sub(dst_off));
        if copy_len > 0 {
            // SAFETY: destination lies within `[base .. base + mapped_len)`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(raw_off),
                    base_ptr.add(dst_off),
                    copy_len,
                );
            }
        }
    }

    // Apply base relocations if mapped away from preferred `image_base`.
    let delta = (base as i128) - (info.image_base as i128);
    if delta != 0 {
        if !info.has_relocations {
            // SAFETY: unmap failed mapping before returning error.
            unsafe { libc::munmap(base_ptr.cast(), mapped_len) };
            bail!(
                "image has no relocations and preferred base {:#x} was unavailable",
                info.image_base
            );
        }
        apply_relocations(base, mapped_len, bytes, delta)?;
    }

    // Register `.pdata` exception directory for SEH/stack lookup.
    let (pdata_rva, pdata_size) = layout::data_directory_offset(bytes, dir::EXCEPTION)
        .and_then(|d| Some((layout::read_u32(bytes, d)?, layout::read_u32(bytes, d + 4)?)))
        .unwrap_or((0, 0));

    // Register static `.tls` template and populate `_tls_index` in image memory.
    if let Some(tls) = &info.tls {
        let dir_ptr = (base + tls.directory_rva as usize) as *const u64;
        // IMAGE_TLS_DIRECTORY64: StartAddressOfRawData (+0), EndAddressOfRawData (+8),
        // AddressOfIndex (+16), AddressOfCallBacks (+24), SizeOfZeroFill (+32).
        // SAFETY: TLS directory lies inside the mapped image.
        let (start_va, end_va, index_va, zero_fill) = unsafe {
            (
                dir_ptr.read_unaligned() as usize,
                dir_ptr.add(1).read_unaligned() as usize,
                dir_ptr.add(2).read_unaligned() as usize,
                (dir_ptr.add(4) as *const u32).read_unaligned() as usize,
            )
        };
        let raw_data = if end_va > start_va && start_va >= base && end_va <= base + mapped_len {
            // SAFETY: validated range inside the mapped image.
            unsafe { std::slice::from_raw_parts(start_va as *const u8, end_va - start_va) }.to_vec()
        } else {
            Vec::new()
        };
        let index_ptr = if index_va >= base && index_va + 4 <= base + mapped_len {
            index_va as *mut u32
        } else {
            null_mut()
        };
        if let Some(slot) = register_static_tls(info.is_dll(), raw_data, zero_fill, index_ptr) {
            tracing::info!(
                slot,
                is_dll = info.is_dll(),
                zero_fill,
                "registered PE64 static TLS slot"
            );
        }
    }

    // Apply per-section memory permissions (`PROT_READ`/`PROT_WRITE`/`PROT_EXEC`).
    // Headers become read-only.
    let hdr_pages = size_of_headers.next_multiple_of(4096).min(mapped_len);
    // SAFETY: mapped region owned by us.
    unsafe { libc::mprotect(base_ptr.cast(), hdr_pages, libc::PROT_READ) };

    for s in &info.sections {
        let start = (base + s.rva as usize) & !4095;
        let span = s.virtual_size.max(s.file_size) as usize;
        if span == 0 {
            continue;
        }
        let end = (base + s.rva as usize + span)
            .next_multiple_of(4096)
            .min(base + mapped_len);
        if end <= start {
            continue;
        }
        let mut prot = 0;
        if s.characteristics & SCN_MEM_READ != 0 {
            prot |= libc::PROT_READ;
        }
        if s.characteristics & SCN_MEM_WRITE != 0 {
            prot |= libc::PROT_WRITE;
        }
        if s.characteristics & SCN_MEM_EXECUTE != 0 {
            prot |= libc::PROT_EXEC;
        }
        if prot == 0 {
            prot = libc::PROT_READ;
        }
        // SAFETY: page-aligned slice inside `[base .. base + mapped_len)`.
        unsafe { libc::mprotect(start as *mut c_void, end - start, prot) };
    }

    if !info.is_dll() {
        set_peb_image_base(base);
    }

    let path = dir.join(prepared.file_name());
    register_mapped_image(prepared.file_name(), base, mapped_len, pdata_rva, pdata_size);

    let loaded = LoadedImage {
        base,
        mapped_len,
        _path: path,
        info: info.clone(),
    };
    register_image_lifecycle(&loaded);

    tracing::info!(
        base = format_args!("{base:#x}"),
        preferred = format_args!("{:#x}", info.image_base),
        size = mapped_len,
        relocated = delta != 0,
        "PE64 image mapped natively via Linux mmap"
    );
    Ok(loaded)
}

fn map_image_region(preferred: usize, len: usize, can_relocate: bool) -> Result<*mut u8> {
    if preferred != 0 && preferred >= 0x1_0000 {
        // SAFETY: `MAP_FIXED_NOREPLACE` fails cleanly with EEXIST instead of clobbering.
        let at = unsafe {
            libc::mmap(
                preferred as *mut c_void,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if at != libc::MAP_FAILED && at as usize == preferred {
            return Ok(at.cast());
        }
    }
    if !can_relocate {
        bail!("cannot reserve preferred non-relocatable PE base {preferred:#x}");
    }
    // SAFETY: kernel-chosen anonymous RW mapping.
    let at = unsafe {
        libc::mmap(
            null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if at == libc::MAP_FAILED {
        bail!("mmap(PE64 image, {len} bytes) failed: {}", std::io::Error::last_os_error());
    }
    Ok(at.cast())
}

fn apply_relocations(base: usize, mapped_len: usize, bytes: &[u8], delta: i128) -> Result<()> {
    const ABS: u16 = 0;
    const HIGHLOW: u16 = 3;
    const DIR64: u16 = 10;

    let Some(d) = layout::data_directory_offset(bytes, dir::BASERELOC) else {
        return Ok(());
    };
    let (Some(rva), Some(size)) = (layout::read_u32(bytes, d), layout::read_u32(bytes, d + 4))
    else {
        return Ok(());
    };
    if rva == 0 || size == 0 {
        return Ok(());
    }
    let start = rva as usize;
    let end = (start + size as usize).min(mapped_len);
    let mut at = start;
    while at + 8 <= end {
        // SAFETY: inside mapped image (currently RW).
        let (page_rva, block_size) = unsafe {
            let p = (base + at) as *const u32;
            (p.read_unaligned() as usize, p.add(1).read_unaligned() as usize)
        };
        if block_size < 8 || at + block_size > end {
            break;
        }
        let entries = (block_size - 8) / 2;
        for i in 0..entries {
            // SAFETY: within relocation block.
            let entry = unsafe { ((base + at + 8 + i * 2) as *const u16).read_unaligned() };
            let kind = entry >> 12;
            let off = (entry & 0x0FFF) as usize;
            let target = page_rva + off;
            match kind {
                ABS => {}
                DIR64 if target + 8 <= mapped_len => {
                    let slot = (base + target) as *mut u64;
                    // SAFETY: within mapped RW image.
                    unsafe {
                        let old = slot.read_unaligned();
                        slot.write_unaligned((old as i128).wrapping_add(delta) as u64);
                    }
                }
                HIGHLOW if target + 4 <= mapped_len => {
                    let slot = (base + target) as *mut u32;
                    // SAFETY: within mapped RW image.
                    unsafe {
                        let old = slot.read_unaligned();
                        slot.write_unaligned((old as i128).wrapping_add(delta) as u32);
                    }
                }
                _ => {}
            }
        }
        at += block_size;
    }
    Ok(())
}

pub fn load_title_dlls(
    main: &ImageInfo,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    map_imports(main, (title_dir, cache_dir), wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

pub fn load_title_dll(
    name: &str,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    map_dll(name, (title_dir, cache_dir), wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

fn map_imports(
    info: &ImageInfo,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    for module in info.imports.iter().chain(&info.delay_imports) {
        map_dll(&module.dll, dirs, wanted, seen, loaded)?;
    }
    // Also follow target DLLs referenced by forwarded exports (e.g., MSVCP140 -> VCRUNTIME140 / MSVCP140_1).
    for export in &info.exports {
        if let Some(fwd) = export.forward.as_deref()
            && let Some((target_dll, _)) = parse_forwarder(fwd)
        {
            map_dll(&target_dll, dirs, wanted, seen, loaded)?;
        }
    }
    Ok(())
}

fn find_case_insensitive(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        if entry.file_name().to_string_lossy().eq_ignore_ascii_case(name)
            && entry.path().is_file()
        {
            return Some(entry.path());
        }
    }
    None
}

fn map_dll(
    name: &str,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    let lower = name.to_ascii_lowercase();
    if !seen.insert(lower.clone()) || !wanted(&lower) {
        return Ok(());
    }
    let Some(path) = find_case_insensitive(dirs.0, name) else {
        return Ok(());
    };
    let original = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let prepared = prepare(&original).with_context(|| format!("preparing {}", path.display()))?;
    let image = load(&prepared, dirs.1).with_context(|| format!("loading {}", path.display()))?;
    map_imports(&image.info, dirs, wanted, seen, loaded)?;
    loaded.push((lower, image));
    Ok(())
}

/// Outcome of looking up an export in a mapped PE32+ image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportLookup {
    /// Direct export RVA resolved to a live virtual address in the image.
    Address(usize),
    /// Forwarded export string (e.g. `"API-MS-WIN-CRT-RUNTIME-L1-1-0._errno"` or `"WS2_32.#4"`).
    Forward(String),
}

/// Parses a PE forwarder string (`"DLL.Symbol"` or `"DLL.#Ordinal"`) into a
/// normalized DLL filename (`"dll.dll"`) and [`ImportSymbol`].
pub fn parse_forwarder(fwd: &str) -> Option<(String, ImportSymbol)> {
    let lower = fwd.to_ascii_lowercase();
    let (dll_part, sym_part) = if let Some(idx) = lower.find(".dll.") {
        (&fwd[..idx + 4], &fwd[idx + 5..])
    } else {
        fwd.rsplit_once('.')?
    };
    if dll_part.is_empty() || sym_part.is_empty() {
        return None;
    }
    let dll = if dll_part.to_ascii_lowercase().ends_with(".dll") {
        dll_part.to_ascii_lowercase()
    } else {
        format!("{}.dll", dll_part.to_ascii_lowercase())
    };
    let sym = if let Some(ord_str) = sym_part.strip_prefix('#') {
        ImportSymbol::Ordinal(ord_str.parse::<u16>().ok()?)
    } else {
        ImportSymbol::Name {
            hint: 0,
            name: sym_part.to_owned(),
        }
    };
    Some((dll, sym))
}

fn dll_names_match(a: &str, b: &str) -> bool {
    if a.eq_ignore_ascii_case(b) {
        return true;
    }
    fn strip(s: &str) -> &str {
        s.strip_suffix(".dll")
            .or_else(|| s.strip_suffix(".DLL"))
            .unwrap_or(s)
    }
    strip(a).eq_ignore_ascii_case(strip(b))
}

pub struct WithTitleDlls<'a> {
    pub inner: &'a dyn ImportResolver,
    pub dlls: &'a [(String, LoadedImage)],
}

impl WithTitleDlls<'_> {
    fn resolve_depth(&self, dll: &str, symbol: &ImportSymbol, depth: usize) -> Resolution {
        if depth > 16 {
            return Resolution::Missing;
        }
        // Loaded title / redist DLLs (e.g. vcruntime140.dll, msvcp140.dll, title DLLs)
        // never overlap HLE-owned DLLs (filtered out by `wanted`), and on Linux take
        // precedence over host fallback shims while resolving forwarders recursively.
        if let Some((_, image)) = self.dlls.iter().find(|(name, _)| dll_names_match(name, dll)) {
            match image.lookup_export(symbol) {
                Some(ExportLookup::Address(address)) => {
                    return Resolution::Found {
                        address,
                        provenance: Provenance::Title,
                    };
                }
                Some(ExportLookup::Forward(fwd)) => {
                    if let Some((next_dll, next_sym)) = parse_forwarder(&fwd) {
                        return self.resolve_depth(&next_dll, &next_sym, depth + 1);
                    }
                }
                None => {}
            }
        }
        self.inner.resolve(dll, symbol)
    }
}

impl ImportResolver for WithTitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        self.resolve_depth(dll, symbol, 0)
    }
}

/// Looks up an export from any mapped PE image by base address and name/ordinal.
pub fn find_export_in_mapped(base: usize, symbol: &ImportSymbol) -> Option<usize> {
    match lookup_export_in_mapped(base, symbol)? {
        ExportLookup::Address(addr) => Some(addr),
        ExportLookup::Forward(fwd) => resolve_forward_in_mapped(&fwd, 0),
    }
}

/// Looks up an export or forwarder string in a mapped PE image by base address.
pub fn lookup_export_in_mapped(base: usize, symbol: &ImportSymbol) -> Option<ExportLookup> {
    let list = images();
    list.iter()
        .find(|m| m.image.base() == base)
        .and_then(|m| m.image.lookup_export(symbol))
}

/// Follows a forwarded export chain across currently mapped PE images.
pub fn resolve_forward_in_mapped(fwd: &str, depth: usize) -> Option<usize> {
    if depth > 16 {
        return None;
    }
    let (dll, sym) = parse_forwarder(fwd)?;
    let next = {
        let list = images();
        list.iter()
            .find(|m| {
                m.image
                    ._path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| dll_names_match(n, &dll))
            })
            .and_then(|m| m.image.lookup_export(&sym))
    };
    match next? {
        ExportLookup::Address(addr) => Some(addr),
        ExportLookup::Forward(next_fwd) => resolve_forward_in_mapped(&next_fwd, depth + 1),
    }
}

/// Looks up a mapped PE image base by filename (case-insensitive, `.dll` optional).
pub fn find_mapped_by_name(dll: &str) -> Option<usize> {
    let list = images();
    list.iter()
        .find(|m| {
            m.image
                ._path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| dll_names_match(n, dll))
        })
        .map(|m| m.image.base())
}

impl LoadedImage {
    pub fn base(&self) -> usize {
        self.base
    }

    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    pub fn lookup_export(&self, symbol: &ImportSymbol) -> Option<ExportLookup> {
        let entry = match symbol {
            ImportSymbol::Name { name, .. } => self
                .info
                .exports
                .iter()
                .find(|e| e.name.as_deref() == Some(name.as_str()))?,
            ImportSymbol::Ordinal(ord) => self
                .info
                .exports
                .iter()
                .find(|e| e.ordinal == *ord)?,
        };
        if let Some(rva) = entry.rva {
            Some(ExportLookup::Address(self.base + rva as usize))
        } else {
            entry.forward.clone().map(ExportLookup::Forward)
        }
    }

    pub fn export(&self, name: &str) -> Option<usize> {
        self.info
            .exports
            .iter()
            .find(|e| e.name.as_deref() == Some(name))
            .and_then(|e| e.rva)
            .map(|rva| self.base + rva as usize)
    }

    pub fn export_symbol(&self, symbol: &ImportSymbol) -> Option<usize> {
        match self.lookup_export(symbol) {
            Some(ExportLookup::Address(addr)) => Some(addr),
            _ => None,
        }
    }

    pub fn bind_imports(
        &self,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        let mut report = BindReport::default();
        let mut slots: Vec<(u32, usize)> = Vec::with_capacity(self.info.import_count());
        let mut unresolved: Vec<(u32, &str, &ImportSymbol)> = Vec::new();

        for module in self.info.imports.iter().chain(&self.info.delay_imports) {
            for entry in &module.entries {
                match resolver.resolve(&module.dll, &entry.symbol) {
                    Resolution::Found {
                        address,
                        provenance,
                    } => {
                        match provenance {
                            Provenance::Hle => report.hle += 1,
                            Provenance::Host => report.host += 1,
                            Provenance::Title => report.title += 1,
                        }
                        slots.push((entry.iat_slot_rva, address));
                    }
                    Resolution::Missing => {
                        unresolved.push((entry.iat_slot_rva, &module.dll, &entry.symbol));
                    }
                }
            }
        }

        if !unresolved.is_empty() {
            let mut block = ThunkBlock::new(unresolved.len())?;
            for (slot, dll, symbol) in unresolved {
                let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
                    dll: dll.to_owned(),
                    symbol: symbol.to_string(),
                    policy,
                    calls: AtomicU64::new(0),
                }));
                slots.push((slot, block.emit(site)?));
                report.missing.push(MissingImport {
                    dll: site.dll.clone(),
                    symbol: site.symbol.clone(),
                });
            }
            block.seal()?;
        }

        self.write_slots(&slots)?;
        tracing::info!(
            hle = report.hle,
            host = report.host,
            title = report.title,
            missing = report.missing.len(),
            "PE64 imports bound natively on Linux"
        );
        Ok(report)
    }

    fn section_prot_for_rva(&self, rva: u32) -> i32 {
        for s in &self.info.sections {
            let end = s.rva.saturating_add(s.virtual_size.max(s.file_size));
            if rva >= s.rva && rva < end {
                let mut prot = 0;
                if s.characteristics & SCN_MEM_READ != 0 {
                    prot |= libc::PROT_READ;
                }
                if s.characteristics & SCN_MEM_WRITE != 0 {
                    prot |= libc::PROT_WRITE;
                }
                if s.characteristics & SCN_MEM_EXECUTE != 0 {
                    prot |= libc::PROT_EXEC;
                }
                return if prot == 0 { libc::PROT_READ } else { prot };
            }
        }
        libc::PROT_READ
    }

    fn write_slots(&self, slots: &[(u32, usize)]) -> Result<()> {
        for &(rva, address) in slots {
            let addr = self.base + rva as usize;
            let page = addr & !4095;
            let span = ((addr + 8).next_multiple_of(4096)) - page;
            let orig_prot = self.section_prot_for_rva(rva);
            // SAFETY: slot lies inside our mapped PE image.
            if unsafe { libc::mprotect(page as *mut c_void, span, libc::PROT_READ | libc::PROT_WRITE) }
                != 0
            {
                bail!(
                    "mprotect(IAT slot {rva:#x}) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            // SAFETY: now writable, 8-byte slot inside mapped image.
            unsafe { (addr as *mut u64).write_unaligned(address as u64) };
            // SAFETY: restore original section protection.
            unsafe { libc::mprotect(page as *mut c_void, span, orig_prot) };
        }
        Ok(())
    }

    pub unsafe fn run_tls_callbacks(&self, reason: u32) {
        // SAFETY: forwarded from caller.
        unsafe { self.tls_callbacks(reason, null_mut()) }
    }

    unsafe fn tls_callbacks(&self, reason: u32, reserved: *mut c_void) {
        let Some(tls) = &self.info.tls else { return };
        for &rva in &tls.callback_rvas {
            type TlsCallback = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void);
            // SAFETY: RVA from PE TLS directory; guest uses Microsoft x64 ABI.
            let cb: TlsCallback = unsafe { std::mem::transmute(self.base + rva as usize) };
            unsafe { cb(self.base as *mut c_void, reason, reserved) };
        }
    }

    pub unsafe fn attach(&self) -> Result<()> {
        init_guest_thread();
        // SAFETY: forwarded from caller.
        if unsafe { self.notify(DLL_PROCESS_ATTACH, true, null_mut()) } == Some(0) {
            bail!("DllMain returned FALSE");
        }
        mark_attached(self.base);
        Ok(())
    }

    pub unsafe fn detach(&self) {
        if let Some(m) = images().iter_mut().find(|m| m.image.base() == self.base) {
            m.attached = false;
        }
        // SAFETY: forwarded from caller.
        unsafe { self.notify(DLL_PROCESS_DETACH, true, null_mut()) };
    }

    pub(crate) unsafe fn notify(
        &self,
        reason: u32,
        dll_main: bool,
        reserved: *mut c_void,
    ) -> Option<i32> {
        // SAFETY: forwarded from caller.
        unsafe { self.tls_callbacks(reason, reserved) };
        if !dll_main || !self.info.is_dll() || self.info.entry_rva == 0 {
            return None;
        }
        type DllMain = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32;
        // SAFETY: entry RVA from original PE header; guest expects Win64 ABI.
        let main: DllMain = unsafe { std::mem::transmute(self.base + self.info.entry_rva as usize) };
        Some(unsafe { main(self.base as *mut c_void, reason, reserved) })
    }

    pub unsafe fn spawn_main(
        self: Arc<Self>,
        dlls: Vec<(String, LoadedImage)>,
    ) -> Result<std::thread::JoinHandle<Result<u32>>> {
        if self.info.entry_rva == 0 {
            bail!("image has no entry point");
        }
        install_signal_handlers();
        let stack = usize::try_from(self.info.stack_reserve)
            .unwrap_or(8 << 20)
            .max(8 << 20);
        std::thread::Builder::new()
            .name("title-main".into())
            .stack_size(stack)
            .spawn(move || {
                init_guest_thread();
                for (name, dll) in &dlls {
                    // SAFETY: forwarded from caller of `spawn_main`.
                    unsafe { dll.attach() }.with_context(|| format!("attaching {name}"))?;
                }
                // SAFETY: forwarded from caller of `spawn_main`.
                unsafe { self.run_tls_callbacks(DLL_PROCESS_ATTACH) };
                mark_attached(self.base);
                type Entry = unsafe extern "win64" fn(*mut c_void) -> u32;
                // SAFETY: entry RVA from original PE header; Win64 ABI.
                let entry: Entry =
                    unsafe { std::mem::transmute(self.base + self.info.entry_rva as usize) };
                Ok(unsafe { entry(null_mut()) })
            })
            .context("spawning native Linux title main thread")
    }

    pub unsafe fn unload(self) {
        images().retain(|m| m.image.base() != self.base);
        unregister_mapped_image(self.base);
        // SAFETY: caller guarantees no title code references this image anymore.
        unsafe { libc::munmap(self.base as *mut c_void, self.mapped_len) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux_signal::emulated_console_insns;
    use crate::linux_teb::{get_last_error, init_guest_thread, set_last_error};

    #[test]
    fn guest_teb_gs_and_last_error_work_without_touching_glibc_fs() {
        let teb = init_guest_thread();
        assert!(!teb.is_null());
        set_last_error(0x1234_5678);

        let gs_self: usize;
        let gs_tls: usize;
        let gs_peb: usize;
        let gs_err: u32;
        // SAFETY: `ARCH_SET_GS` installed `GuestTeb` on this thread.
        unsafe {
            core::arch::asm!(
                "mov {s}, gs:[0x30]",
                "mov {t}, gs:[0x58]",
                "mov {p}, gs:[0x60]",
                "mov {e:e}, gs:[0x68]",
                s = out(reg) gs_self,
                t = out(reg) gs_tls,
                p = out(reg) gs_peb,
                e = out(reg) gs_err,
            );
        }
        assert_eq!(gs_self, teb as usize);
        assert_ne!(gs_tls, 0);
        assert_ne!(gs_peb, 0);
        assert_eq!(gs_err, 0x1234_5678);
        assert_eq!(get_last_error(), 0x1234_5678);
        // Verify Rust/glibc TLS (`fs:`) still works cleanly afterwards.
        assert!(!std::thread::current().name().unwrap_or("x").is_empty());
    }

    #[test]
    fn win64_thunk_block_executes_return_zero_cleanly() {
        let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
            dll: "test.dll".into(),
            symbol: "FakeExport".into(),
            policy: UnimplementedPolicy::ReturnZero,
            calls: AtomicU64::new(0),
        }));
        let mut block = ThunkBlock::new(1).unwrap();
        let addr = block.emit(site).unwrap();
        block.seal().unwrap();
        type Stub = extern "win64" fn(u64, u64) -> u64;
        // SAFETY: sealed RX thunk calling `extern "win64" fn unimplemented_import`.
        let f: Stub = unsafe { std::mem::transmute(addr) };
        assert_eq!(f(11, 22), 0);
        assert_eq!(site.calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn sigill_emulates_zen2_clzero_on_intel_or_runs_natively_on_amd() {
        install_signal_handlers();
        init_guest_thread();
        // Allocate an RX page containing: `mov rax, rcx; clzero (0f 01 fc); ret`.
        let page = unsafe {
            libc::mmap(
                null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(page, libc::MAP_FAILED);
        let code: [u8; 7] = [0x48, 0x89, 0xC8, 0x0F, 0x01, 0xFC, 0xC3];
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
            assert_eq!(libc::mprotect(page, 4096, libc::PROT_READ | libc::PROT_EXEC), 0);
        }

        #[repr(align(64))]
        struct Line([u8; 64]);
        let mut line = Line([0xAA; 64]);
        type ClzeroFn = extern "win64" fn(*mut u8);
        let f: ClzeroFn = unsafe { std::mem::transmute(page) };
        let before = emulated_console_insns();
        f(line.0.as_mut_ptr());
        assert_eq!(line.0, [0u8; 64], "clzero must zero all 64 bytes");
        // On Intel CPUs without CLZERO, our SIGILL handler must have emulated it;
        // on AMD Zen CPUs it runs natively in hardware — both zero the line!
        let _ = before;
        unsafe { libc::munmap(page, 4096) };
    }

    #[test]
    fn forwarder_parser_handles_named_ordinal_and_dll_suffix() {
        assert_eq!(
            parse_forwarder("API-MS-WIN-CRT-RUNTIME-L1-1-0._errno"),
            Some((
                "api-ms-win-crt-runtime-l1-1-0.dll".into(),
                ImportSymbol::Name {
                    hint: 0,
                    name: "_errno".into(),
                }
            ))
        );
        assert_eq!(
            parse_forwarder("WS2_32.#4"),
            Some(("ws2_32.dll".into(), ImportSymbol::Ordinal(4)))
        );
        assert_eq!(
            parse_forwarder("vcruntime140.dll.memcpy"),
            Some((
                "vcruntime140.dll".into(),
                ImportSymbol::Name {
                    hint: 0,
                    name: "memcpy".into(),
                }
            ))
        );
        assert!(dll_names_match("VCRUNTIME140.dll", "vcruntime140"));
        assert!(dll_names_match("msvcp140.dll", "MSVCP140.DLL"));
    }
}
