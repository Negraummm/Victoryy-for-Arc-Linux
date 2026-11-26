//! Native Linux WASAPI COM stack (`IMMDeviceEnumerator` -> `IMMDevice` ->
//! `IAudioClient`/`2`/`3` -> `IAudioRenderClient` / `IAudioClock`) backed by
//! `crate::modules::audio::linux_sink::sink()`.
//!
//! Uses Microsoft x64 ABI (`extern "win64"`) and exact Windows COM vtable layouts
//! so title audio mixer threads drain PCM rings at real-time 48 kHz cadence.

#![allow(non_snake_case, non_camel_case_types)]
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::modules::{audio, ucrt_linux};
use crate::pal_linux::HANDLE;

const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
const E_POINTER: i32 = 0x8000_4003_u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
const E_NOTFOUND: i32 = 0x8007_0490_u32 as i32;
const AUDCLNT_E_BUFFER_SIZE_ERROR: i32 = 0x8889_0016_u32 as i32;
const AUDCLNT_E_BUFFER_TOO_LARGE: i32 = 0x8889_0006_u32 as i32;
const AUDCLNT_E_ALREADY_INITIALIZED: i32 = 0x8889_0002_u32 as i32;
const AUDCLNT_E_UNSUPPORTED_FORMAT: i32 = 0x8889_0008_u32 as i32;
const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 2;

const DEVICE_STATE_ACTIVE: u32 = 1;
const VT_EMPTY: u16 = 0;
const VT_LPWSTR: u16 = 31;
const VT_BLOB: u16 = 65;

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

// GUID constants (Data1 LE, Data2 LE, Data3 LE, Data4[8])
pub const CLSID_MMDEVICE_ENUMERATOR: [u8; 16] = [
    0x95, 0x03, 0xde, 0xbc, 0x2f, 0xe5, 0x7c, 0x46, 0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e,
];
const IID_IUNKNOWN: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
const IID_IMMDEVICE_ENUMERATOR: [u8; 16] = [
    0xd2, 0x64, 0x56, 0xa9, 0x14, 0x96, 0x35, 0x4f, 0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6,
];
const IID_IMMDEVICE_COLLECTION: [u8; 16] = [
    0xbe, 0xa1, 0xd7, 0x0b, 0x1a, 0x7a, 0xdb, 0x44, 0x83, 0x97, 0xcc, 0x53, 0x92, 0x38, 0x7b, 0x5e,
];
const IID_IMMDEVICE: [u8; 16] = [
    0x3f, 0x06, 0x66, 0xd6, 0x87, 0x15, 0x43, 0x4e, 0x81, 0xf1, 0xb9, 0x48, 0xe8, 0x07, 0x36, 0x3f,
];
const IID_IPROPERTY_STORE: [u8; 16] = [
    0xeb, 0x8e, 0x6d, 0x88, 0xf2, 0x8c, 0x46, 0x44, 0x8d, 0x02, 0xcd, 0xba, 0x1d, 0xbd, 0xcf, 0x99,
];
const IID_IAUDIO_CLIENT: [u8; 16] = [
    0x4c, 0xad, 0xb9, 0x1c, 0xfa, 0xdb, 0x32, 0x4c, 0xb1, 0x78, 0xc2, 0xf5, 0x68, 0xa7, 0x03, 0xb2,
];
const IID_IAUDIO_CLIENT2: [u8; 16] = [
    0xcd, 0x78, 0x67, 0x72, 0x0a, 0xf6, 0xda, 0x4e, 0x82, 0xde, 0xe4, 0x76, 0x10, 0xcd, 0x78, 0xaa,
];
const IID_IAUDIO_CLIENT3: [u8; 16] = [
    0x07, 0xee, 0xd4, 0x7e, 0x67, 0x8e, 0xd4, 0x4c, 0x8c, 0x1a, 0x2b, 0x7a, 0x59, 0x87, 0xad, 0x42,
];
const IID_IAUDIO_RENDER_CLIENT: [u8; 16] = [
    0xfc, 0xac, 0x94, 0xf2, 0x46, 0x31, 0x83, 0x44, 0xa7, 0xbf, 0xad, 0xdc, 0xa7, 0xc2, 0x60, 0xe2,
];
const IID_IAUDIO_CLOCK: [u8; 16] = [
    0x4f, 0x31, 0x63, 0xcd, 0xba, 0x3f, 0x1b, 0x4a, 0x81, 0x2c, 0xef, 0x96, 0x35, 0x87, 0x28, 0xe7,
];
const IID_ISIMPLE_AUDIO_VOLUME: [u8; 16] = [
    0x98, 0x54, 0xce, 0x87, 0xd6, 0x68, 0xe5, 0x44, 0x92, 0x15, 0x6d, 0xa4, 0x7e, 0xf8, 0x83, 0xd8,
];
const IID_IAUDIO_STREAM_VOLUME: [u8; 16] = [
    0x87, 0x48, 0x01, 0x93, 0x2d, 0x24, 0x68, 0x40, 0x8a, 0x15, 0xcf, 0x5e, 0x93, 0xb9, 0x0f, 0xe3,
];
const IID_IAUDIO_SESSION_CONTROL: [u8; 16] = [
    0x99, 0xa5, 0xb1, 0xf4, 0x66, 0x72, 0x19, 0x43, 0xa8, 0xca, 0xe7, 0x0a, 0xcb, 0x11, 0xe8, 0xcd,
];
const IID_ISPATIAL_AUDIO_CLIENT: [u8; 16] = [
    0x66, 0xe0, 0xf8, 0xbb, 0xaa, 0xaa, 0xbe, 0x49, 0x9a, 0x4d, 0xfd, 0x2a, 0x85, 0x8e, 0xa2, 0x7f,
];
const IID_ISPATIAL_AUDIO_CLIENT2: [u8; 16] = [
    0x52, 0xe4, 0xab, 0xca, 0x6a, 0xa6, 0xee, 0x4b, 0xa9, 0x3e, 0xe3, 0x20, 0x46, 0x3f, 0x6a, 0x53,
];
const IID_IAUDIO_FORMAT_ENUMERATOR: [u8; 16] = [
    0x58, 0xa8, 0xda, 0xdc, 0x5a, 0x89, 0x22, 0x4a, 0xa5, 0xeb, 0x67, 0xbd, 0xa5, 0x06, 0x09, 0x6d,
];
const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE: [u8; 16] = [
    0x03, 0xf4, 0xaa, 0xfe, 0xd8, 0xc1, 0x0d, 0x45, 0xaa, 0x05, 0xe0, 0xcc, 0xee, 0x75, 0x02, 0xa8,
];
const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM: [u8; 16] = [
    0x73, 0xf4, 0xb5, 0xba, 0x23, 0xb4, 0x7b, 0x47, 0x85, 0xf5, 0xb5, 0xa3, 0x32, 0xa0, 0x41, 0x53,
];
const IID_ISPATIAL_AUDIO_OBJECT_BASE: [u8; 16] = [
    0xf2, 0xb8, 0xe0, 0xcc, 0x4d, 0x8d, 0xfb, 0x4e, 0xa8, 0xcf, 0x3d, 0x6e, 0xcf, 0x1c, 0x30, 0xe0,
];
const IID_ISPATIAL_AUDIO_OBJECT: [u8; 16] = [
    0x67, 0x89, 0xe2, 0xdd, 0x1b, 0x52, 0xe5, 0x46, 0x8f, 0x00, 0xbd, 0x6f, 0x2b, 0xc8, 0xab, 0x1d,
];

const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];

const PKEY_DEVICE_FRIENDLY_NAME_FMTID: [u8; 16] = [
    0x4e, 0x25, 0x5c, 0xa4, 0x1c, 0xdf, 0xfd, 0x4e, 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0,
];
const PKEY_DEVICE_FRIENDLY_NAME_PID: u32 = 14;

const PKEY_AUDIOENGINE_DEVICEFORMAT_FMTID: [u8; 16] = [
    0x4d, 0x06, 0x9f, 0xf1, 0x2c, 0x08, 0x27, 0x4e, 0xbc, 0x73, 0x68, 0x82, 0xa1, 0xbb, 0x8e, 0x4c,
];
const PKEY_AUDIOENGINE_DEVICEFORMAT_PID: u32 = 0;

#[repr(transparent)]
struct SyncVtable<const N: usize>([*const (); N]);
unsafe impl<const N: usize> Sync for SyncVtable<N> {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct WaveFormatEx {
    pub wFormatTag: u16,
    pub nChannels: u16,
    pub nSamplesPerSec: u32,
    pub nAvgBytesPerSec: u32,
    pub nBlockAlign: u16,
    pub wBitsPerSample: u16,
    pub cbSize: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct WaveFormatExtensible {
    pub format: WaveFormatEx,
    pub wValidBitsPerSample: u16,
    pub dwChannelMask: u32,
    pub subFormat: [u8; 16],
}
const _: () = assert!(size_of::<WaveFormatExtensible>() == 40);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PropertyKey {
    pub fmtid: [u8; 16],
    pub pid: u32,
}

fn guid_eq(ptr: *const [u8; 16], expected: &[u8; 16]) -> bool {
    if ptr.is_null() {
        return false;
    }
    // SAFETY: caller checked non-null 16-byte GUID pointer.
    unsafe { &*ptr == expected }
}

fn format_guid(ptr: *const [u8; 16]) -> String {
    if ptr.is_null() {
        return "{null}".to_owned();
    }
    let g = unsafe { *ptr };
    let d1 = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let d2 = u16::from_le_bytes([g[4], g[5]]);
    let d3 = u16::from_le_bytes([g[6], g[7]]);
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        d1, d2, d3, g[8], g[9], g[10], g[11], g[12], g[13], g[14], g[15]
    )
}

fn alloc_cotask_utf16(text: &str) -> *mut u16 {
    let utf16: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let bytes = utf16.len() * 2;
    let mem = ucrt_linux::malloc(bytes).cast::<u16>();
    if !mem.is_null() {
        // SAFETY: freshly allocated `bytes` buffer.
        unsafe { std::ptr::copy_nonoverlapping(utf16.as_ptr(), mem, utf16.len()) };
    }
    mem
}

fn default_waveformat_extensible(channels: u16, sample_rate: u32) -> WaveFormatExtensible {
    let ch = channels.clamp(1, 8);
    let block_align = ch * 4;
    let channel_mask = match ch {
        1 => 0x4,
        2 => 0x3,
        4 => 0x33,
        6 => 0x3F,
        8 => 0x63F,
        _ => (1u32 << ch).saturating_sub(1),
    };
    WaveFormatExtensible {
        format: WaveFormatEx {
            wFormatTag: WAVE_FORMAT_EXTENSIBLE,
            nChannels: ch,
            nSamplesPerSec: sample_rate,
            nAvgBytesPerSec: sample_rate * u32::from(block_align),
            nBlockAlign: block_align,
            wBitsPerSample: 32,
            cbSize: 22,
        },
        wValidBitsPerSample: 32,
        dwChannelMask: channel_mask,
        subFormat: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    }
}

fn alloc_mix_format(channels: u16, sample_rate: u32) -> *mut c_void {
    let mem = ucrt_linux::malloc(size_of::<WaveFormatExtensible>()).cast::<WaveFormatExtensible>();
    if !mem.is_null() {
        unsafe { mem.write_unaligned(default_waveformat_extensible(channels, sample_rate)) };
    }
    mem.cast()
}

#[derive(Clone, Copy)]
enum SampleFmt {
    Float32,
    Pcm16,
}

fn inspect_format(fmt: *const WaveFormatEx) -> Option<(SampleFmt, u16, u32, usize)> {
    if fmt.is_null() {
        return None;
    }
    // SAFETY: non-null WAVEFORMATEX header.
    let wf = unsafe { fmt.read_unaligned() };
    let kind = if wf.wFormatTag == WAVE_FORMAT_IEEE_FLOAT && wf.wBitsPerSample == 32 {
        Some(SampleFmt::Float32)
    } else if wf.wFormatTag == WAVE_FORMAT_PCM && wf.wBitsPerSample == 16 {
        Some(SampleFmt::Pcm16)
    } else if wf.wFormatTag == WAVE_FORMAT_EXTENSIBLE && wf.cbSize >= 22 {
        // SAFETY: `cbSize >= 22` implies full WAVEFORMATEXTENSIBLE follows.
        let ext = unsafe { fmt.cast::<WaveFormatExtensible>().read_unaligned() };
        if ext.subFormat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && wf.wBitsPerSample == 32 {
            Some(SampleFmt::Float32)
        } else if ext.subFormat == KSDATAFORMAT_SUBTYPE_PCM && wf.wBitsPerSample == 16 {
            Some(SampleFmt::Pcm16)
        } else {
            None
        }
    } else {
        None
    }?;
    let bytes_per_sample = if matches!(kind, SampleFmt::Float32) {
        4usize
    } else {
        2usize
    };
    let expected_align = usize::from(wf.nChannels) * bytes_per_sample;
    if wf.nChannels == 0 || wf.nChannels > 8 || usize::from(wf.nBlockAlign) < expected_align {
        return None;
    }
    Some((
        kind,
        wf.nChannels,
        wf.nSamplesPerSec,
        usize::from(wf.nBlockAlign),
    ))
}

// ---------------------------------------------------------------------------
// IMMDeviceEnumerator
// ---------------------------------------------------------------------------

#[repr(C)]
struct MmDeviceEnumerator {
    vtable: *const [*const (); 8],
    refs: AtomicU32,
}

extern "win64" fn enum_qi(
    this: *mut MmDeviceEnumerator,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN) || guid_eq(riid, &IID_IMMDEVICE_ENUMERATOR) {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn enum_addref(this: *mut MmDeviceEnumerator) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn enum_release(this: *mut MmDeviceEnumerator) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn enum_audio_endpoints(
    _this: *mut MmDeviceEnumerator,
    data_flow: i32,
    _state_mask: u32,
    pp_devices: *mut *mut c_void,
) -> i32 {
    if pp_devices.is_null() {
        return E_POINTER;
    }
    // eRender(0) or eAll(2) -> 1 device; eCapture(1) -> 0 devices.
    let count = if data_flow == 1 { 0 } else { 1 };
    let col = Box::into_raw(Box::new(MmDeviceCollection {
        vtable: &raw const DEVICE_COLLECTION_VTABLE.0,
        refs: AtomicU32::new(1),
        count,
    }));
    unsafe { pp_devices.write(col.cast()) };
    S_OK
}
extern "win64" fn enum_get_default_endpoint(
    _this: *mut MmDeviceEnumerator,
    data_flow: i32,
    _role: i32,
    pp_endpoint: *mut *mut c_void,
) -> i32 {
    if pp_endpoint.is_null() {
        return E_POINTER;
    }
    if data_flow == 1 {
        unsafe { pp_endpoint.write(null_mut()) };
        return E_NOTFOUND;
    }
    let dev = new_mm_device();
    unsafe { pp_endpoint.write(dev) };
    S_OK
}
extern "win64" fn enum_get_device(
    _this: *mut MmDeviceEnumerator,
    _pwstr_id: *const u16,
    pp_device: *mut *mut c_void,
) -> i32 {
    if pp_device.is_null() {
        return E_POINTER;
    }
    unsafe { pp_device.write(new_mm_device()) };
    S_OK
}
extern "win64" fn enum_reg_cb(_this: *mut MmDeviceEnumerator, _client: *mut c_void) -> i32 {
    S_OK
}
extern "win64" fn enum_unreg_cb(_this: *mut MmDeviceEnumerator, _client: *mut c_void) -> i32 {
    S_OK
}

static MM_ENUMERATOR_VTABLE: SyncVtable<8> = SyncVtable([
    enum_qi as *const (),
    enum_addref as *const (),
    enum_release as *const (),
    enum_audio_endpoints as *const (),
    enum_get_default_endpoint as *const (),
    enum_get_device as *const (),
    enum_reg_cb as *const (),
    enum_unreg_cb as *const (),
]);

pub fn create_mm_device_enumerator(riid: *const [u8; 16], out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() && !guid_eq(riid, &IID_IUNKNOWN) && !guid_eq(riid, &IID_IMMDEVICE_ENUMERATOR)
    {
        unsafe { out.write(null_mut()) };
        return E_NOINTERFACE;
    }
    let obj = Box::into_raw(Box::new(MmDeviceEnumerator {
        vtable: &raw const MM_ENUMERATOR_VTABLE.0,
        refs: AtomicU32::new(1),
    }));
    unsafe { out.write(obj.cast()) };
    tracing::info!("WASAPI: CoCreateInstance(CLSID_MMDeviceEnumerator) -> native Linux PipeWire/ALSA sink");
    S_OK
}

// ---------------------------------------------------------------------------
// IMMDeviceCollection
// ---------------------------------------------------------------------------

#[repr(C)]
struct MmDeviceCollection {
    vtable: *const [*const (); 5],
    refs: AtomicU32,
    count: u32,
}

extern "win64" fn col_qi(
    this: *mut MmDeviceCollection,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN) || guid_eq(riid, &IID_IMMDEVICE_COLLECTION) {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn col_addref(this: *mut MmDeviceCollection) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn col_release(this: *mut MmDeviceCollection) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn col_get_count(this: *mut MmDeviceCollection, pc_devices: *mut u32) -> i32 {
    if pc_devices.is_null() {
        return E_POINTER;
    }
    unsafe { pc_devices.write((*this).count) };
    S_OK
}
extern "win64" fn col_item(
    this: *mut MmDeviceCollection,
    n_device: u32,
    pp_device: *mut *mut c_void,
) -> i32 {
    if pp_device.is_null() {
        return E_POINTER;
    }
    if n_device >= unsafe { (*this).count } {
        unsafe { pp_device.write(null_mut()) };
        return E_INVALIDARG;
    }
    unsafe { pp_device.write(new_mm_device()) };
    S_OK
}

static DEVICE_COLLECTION_VTABLE: SyncVtable<5> = SyncVtable([
    col_qi as *const (),
    col_addref as *const (),
    col_release as *const (),
    col_get_count as *const (),
    col_item as *const (),
]);

// ---------------------------------------------------------------------------
// IMMDevice
// ---------------------------------------------------------------------------

#[repr(C)]
struct MmDevice {
    vtable: *const [*const (); 7],
    refs: AtomicU32,
}

fn new_mm_device() -> *mut c_void {
    Box::into_raw(Box::new(MmDevice {
        vtable: &raw const MM_DEVICE_VTABLE.0,
        refs: AtomicU32::new(1),
    }))
    .cast()
}

extern "win64" fn dev_qi(this: *mut MmDevice, riid: *const [u8; 16], out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN) || guid_eq(riid, &IID_IMMDEVICE) {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn dev_addref(this: *mut MmDevice) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn dev_release(this: *mut MmDevice) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn dev_activate(
    _this: *mut MmDevice,
    iid: *const [u8; 16],
    _cls_ctx: u32,
    _activation_params: *mut c_void,
    pp_interface: *mut *mut c_void,
) -> i32 {
    if pp_interface.is_null() {
        return E_POINTER;
    }
    if guid_eq(iid, &IID_IAUDIO_CLIENT)
        || guid_eq(iid, &IID_IAUDIO_CLIENT2)
        || guid_eq(iid, &IID_IAUDIO_CLIENT3)
    {
        unsafe { pp_interface.write(new_audio_client()) };
        return S_OK;
    }
    if guid_eq(iid, &IID_ISPATIAL_AUDIO_CLIENT) || guid_eq(iid, &IID_ISPATIAL_AUDIO_CLIENT2) {
        unsafe { pp_interface.write(new_spatial_audio_client()) };
        return S_OK;
    }
    tracing::warn!(iid = %format_guid(iid), "WASAPI IMMDevice::Activate unsupported IID");
    unsafe { pp_interface.write(null_mut()) };
    E_NOINTERFACE
}
extern "win64" fn dev_open_property_store(
    _this: *mut MmDevice,
    _stgm_access: u32,
    pp_properties: *mut *mut c_void,
) -> i32 {
    if pp_properties.is_null() {
        return E_POINTER;
    }
    let store = Box::into_raw(Box::new(PropStore {
        vtable: &raw const PROP_STORE_VTABLE.0,
        refs: AtomicU32::new(1),
    }));
    unsafe { pp_properties.write(store.cast()) };
    S_OK
}
extern "win64" fn dev_get_id(_this: *mut MmDevice, ppstr_id: *mut *mut u16) -> i32 {
    if ppstr_id.is_null() {
        return E_POINTER;
    }
    unsafe { ppstr_id.write(alloc_cotask_utf16("{0.0.0.00000000}.{victory-linux-default}")) };
    S_OK
}
extern "win64" fn dev_get_state(_this: *mut MmDevice, pdw_state: *mut u32) -> i32 {
    if pdw_state.is_null() {
        return E_POINTER;
    }
    unsafe { pdw_state.write(DEVICE_STATE_ACTIVE) };
    S_OK
}

static MM_DEVICE_VTABLE: SyncVtable<7> = SyncVtable([
    dev_qi as *const (),
    dev_addref as *const (),
    dev_release as *const (),
    dev_activate as *const (),
    dev_open_property_store as *const (),
    dev_get_id as *const (),
    dev_get_state as *const (),
]);

// ---------------------------------------------------------------------------
// IPropertyStore
// ---------------------------------------------------------------------------

#[repr(C)]
struct PropStore {
    vtable: *const [*const (); 8],
    refs: AtomicU32,
}

extern "win64" fn prop_qi(this: *mut PropStore, riid: *const [u8; 16], out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN) || guid_eq(riid, &IID_IPROPERTY_STORE) {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn prop_addref(this: *mut PropStore) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn prop_release(this: *mut PropStore) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn prop_get_count(_this: *mut PropStore, c_props: *mut u32) -> i32 {
    if c_props.is_null() {
        return E_POINTER;
    }
    unsafe { c_props.write(1) };
    S_OK
}
extern "win64" fn prop_get_at(
    _this: *mut PropStore,
    i_prop: u32,
    pkey: *mut PropertyKey,
) -> i32 {
    if pkey.is_null() {
        return E_POINTER;
    }
    if i_prop != 0 {
        return E_INVALIDARG;
    }
    unsafe {
        pkey.write(PropertyKey {
            fmtid: PKEY_DEVICE_FRIENDLY_NAME_FMTID,
            pid: PKEY_DEVICE_FRIENDLY_NAME_PID,
        });
    }
    S_OK
}
extern "win64" fn prop_get_value(
    _this: *mut PropStore,
    key: *const PropertyKey,
    pv: *mut u8,
) -> i32 {
    if key.is_null() || pv.is_null() {
        return E_POINTER;
    }
    unsafe { std::ptr::write_bytes(pv, 0, 24) };
    let k = unsafe { &*key };
    if k.fmtid == PKEY_DEVICE_FRIENDLY_NAME_FMTID && k.pid == PKEY_DEVICE_FRIENDLY_NAME_PID {
        let name = alloc_cotask_utf16("PipeWire / ALSA Audio (Victory Native Linux)");
        unsafe {
            pv.cast::<u16>().write_unaligned(VT_LPWSTR);
            pv.add(8).cast::<*mut u16>().write_unaligned(name);
        }
    } else if k.fmtid == PKEY_AUDIOENGINE_DEVICEFORMAT_FMTID
        && k.pid == PKEY_AUDIOENGINE_DEVICEFORMAT_PID
    {
        let blob_sz = size_of::<WaveFormatExtensible>();
        let blob = alloc_mix_format(2, 48_000).cast::<u8>();
        unsafe {
            pv.cast::<u16>().write_unaligned(VT_BLOB);
            pv.add(8).cast::<u32>().write_unaligned(blob_sz as u32);
            pv.add(16).cast::<*mut u8>().write_unaligned(blob);
        }
    } else {
        unsafe { pv.cast::<u16>().write_unaligned(VT_EMPTY) };
    }
    S_OK
}
extern "win64" fn prop_set_value(
    _this: *mut PropStore,
    _key: *const PropertyKey,
    _pv: *const u8,
) -> i32 {
    S_OK
}
extern "win64" fn prop_commit(_this: *mut PropStore) -> i32 {
    S_OK
}

static PROP_STORE_VTABLE: SyncVtable<8> = SyncVtable([
    prop_qi as *const (),
    prop_addref as *const (),
    prop_release as *const (),
    prop_get_count as *const (),
    prop_get_at as *const (),
    prop_get_value as *const (),
    prop_set_value as *const (),
    prop_commit as *const (),
]);

// ---------------------------------------------------------------------------
// IAudioClient / IAudioClient2 / IAudioClient3 + IAudioRenderClient + IAudioClock
// ---------------------------------------------------------------------------

struct ClientInner {
    initialized: bool,
    sample_rate: u32,
    channels: u16,
    block_align: usize,
    sample_fmt: SampleFmt,
    buffer_frames: u32,
    period_frames: u32,
    padding_frames: f64,
    last_drain: Instant,
    total_frames_written: u64,
    staging_buf: Vec<u8>,
}

struct AudioClientState {
    inner: Mutex<ClientInner>,
    running: AtomicBool,
    clock_gen: AtomicU64,
    event_handle: AtomicUsize,
}

impl AudioClientState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(ClientInner {
                initialized: false,
                sample_rate: 48_000,
                channels: 2,
                block_align: 8,
                sample_fmt: SampleFmt::Float32,
                buffer_frames: 1920,
                period_frames: 480,
                padding_frames: 0.0,
                last_drain: Instant::now(),
                total_frames_written: 0,
                staging_buf: Vec::new(),
            }),
            running: AtomicBool::new(false),
            clock_gen: AtomicU64::new(0),
            event_handle: AtomicUsize::new(0),
        })
    }

    fn drain_locked(&self, inner: &mut ClientInner) {
        let now = Instant::now();
        if self.running.load(Ordering::Acquire) {
            let elapsed = now.saturating_duration_since(inner.last_drain).as_secs_f64();
            let drained = elapsed * f64::from(inner.sample_rate);
            inner.padding_frames = (inner.padding_frames - drained).max(0.0);
        }
        inner.last_drain = now;
    }
}

#[repr(C)]
struct AudioClient {
    vtable: *const [*const (); 21],
    refs: AtomicU32,
    state: Arc<AudioClientState>,
}

fn new_audio_client() -> *mut c_void {
    Box::into_raw(Box::new(AudioClient {
        vtable: &raw const AUDIO_CLIENT_VTABLE.0,
        refs: AtomicU32::new(1),
        state: AudioClientState::new(),
    }))
    .cast()
}

extern "win64" fn ac_qi(this: *mut AudioClient, riid: *const [u8; 16], out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN)
        || guid_eq(riid, &IID_IAUDIO_CLIENT)
        || guid_eq(riid, &IID_IAUDIO_CLIENT2)
        || guid_eq(riid, &IID_IAUDIO_CLIENT3)
    {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn ac_addref(this: *mut AudioClient) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn ac_release(this: *mut AudioClient) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        let obj = unsafe { Box::from_raw(this) };
        obj.state.running.store(false, Ordering::Release);
    }
    left
}

extern "win64" fn ac_initialize(
    this: *mut AudioClient,
    share_mode: i32,
    stream_flags: u32,
    hns_buffer_duration: i64,
    hns_periodicity: i64,
    p_format: *const WaveFormatEx,
    _session_guid: *const [u8; 16],
) -> i32 {
    let Some((sample_fmt, channels, sample_rate, block_align)) = inspect_format(p_format) else {
        return E_INVALIDARG;
    };
    if sample_rate == 0 {
        return AUDCLNT_E_BUFFER_SIZE_ERROR;
    }
    let state = unsafe { &(*this).state };
    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    if inner.initialized {
        return AUDCLNT_E_ALREADY_INITIALIZED;
    }
    let req_frames = if hns_buffer_duration > 0 {
        ((hns_buffer_duration as u128 * u128::from(sample_rate)) / 10_000_000) as u32
    } else {
        1920
    };
    let buffer_frames = req_frames.clamp(960, 48_000);
    let period_frames = if hns_periodicity > 0 {
        (((hns_periodicity as u128 * u128::from(sample_rate)) / 10_000_000) as u32)
            .clamp(128, buffer_frames / 2)
    } else {
        (buffer_frames / 4).clamp(240, 960)
    };
    inner.initialized = true;
    inner.sample_fmt = sample_fmt;
    inner.channels = channels;
    inner.sample_rate = sample_rate;
    inner.block_align = block_align;
    inner.buffer_frames = buffer_frames;
    inner.period_frames = period_frames;
    inner.padding_frames = 0.0;
    inner.last_drain = Instant::now();
    inner.staging_buf = vec![0u8; buffer_frames as usize * block_align];
    // Touch the shared PipeWire/ALSA sink early so device opens before playback begins.
    let _ = audio::linux_sink::sink();
    tracing::info!(
        share_mode,
        stream_flags = format_args!("{stream_flags:#x}"),
        sample_rate,
        channels,
        block_align,
        buffer_frames,
        period_frames,
        "WASAPI IAudioClient::Initialize"
    );
    S_OK
}

extern "win64" fn ac_get_buffer_size(this: *mut AudioClient, out_frames: *mut u32) -> i32 {
    if out_frames.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).state };
    let inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { out_frames.write(inner.buffer_frames) };
    S_OK
}

extern "win64" fn ac_get_stream_latency(_this: *mut AudioClient, out_hns: *mut i64) -> i32 {
    if out_hns.is_null() {
        return E_POINTER;
    }
    unsafe { out_hns.write(100_000) }; // 10 ms
    S_OK
}

extern "win64" fn ac_get_current_padding(this: *mut AudioClient, out_padding: *mut u32) -> i32 {
    if out_padding.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).state };
    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    state.drain_locked(&mut inner);
    let pad = (inner.padding_frames.round() as u32).min(inner.buffer_frames);
    unsafe { out_padding.write(pad) };
    S_OK
}

extern "win64" fn ac_is_format_supported(
    _this: *mut AudioClient,
    _share_mode: i32,
    p_format: *const WaveFormatEx,
    pp_closest_match: *mut *mut c_void,
) -> i32 {
    if !pp_closest_match.is_null() {
        unsafe { pp_closest_match.write(null_mut()) };
    }
    let Some((_, channels, sample_rate, _)) = inspect_format(p_format) else {
        if !pp_closest_match.is_null() {
            unsafe { pp_closest_match.write(alloc_mix_format(2, 48_000)) };
        }
        return S_FALSE;
    };
    if sample_rate == 48_000 && (1..=8).contains(&channels) {
        S_OK
    } else {
        if !pp_closest_match.is_null() {
            unsafe { pp_closest_match.write(alloc_mix_format(channels.clamp(1, 2), 48_000)) };
        }
        S_FALSE
    }
}

extern "win64" fn ac_get_mix_format(_this: *mut AudioClient, pp_format: *mut *mut c_void) -> i32 {
    if pp_format.is_null() {
        return E_POINTER;
    }
    unsafe { pp_format.write(alloc_mix_format(2, 48_000)) };
    S_OK
}

extern "win64" fn ac_get_device_period(
    _this: *mut AudioClient,
    default_period: *mut i64,
    min_period: *mut i64,
) -> i32 {
    if !default_period.is_null() {
        unsafe { default_period.write(100_000) }; // 10 ms
    }
    if !min_period.is_null() {
        unsafe { min_period.write(30_000) }; // 3 ms
    }
    S_OK
}

extern "win64" fn ac_start(this: *mut AudioClient) -> i32 {
    let state = unsafe { (*this).state.clone() };
    let period_ms = {
        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.last_drain = Instant::now();
        let ms = (u64::from(inner.period_frames) * 1000) / u64::from(inner.sample_rate.max(1));
        ms.clamp(3, 10)
    };
    state.running.store(true, Ordering::Release);
    let my_gen = state.clock_gen.fetch_add(1, Ordering::AcqRel) + 1;
    let ev = state.event_handle.load(Ordering::Acquire);
    if ev != 0 {
        crate::pal_linux::SetEvent(ev as HANDLE);
    }
    let _ = std::thread::Builder::new()
        .name("wasapi-clock".into())
        .spawn(move || {
            while state.running.load(Ordering::Acquire)
                && state.clock_gen.load(Ordering::Acquire) == my_gen
            {
                std::thread::sleep(Duration::from_millis(period_ms));
                if !state.running.load(Ordering::Acquire)
                    || state.clock_gen.load(Ordering::Acquire) != my_gen
                {
                    break;
                }
                {
                    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                    state.drain_locked(&mut inner);
                }
                let ev = state.event_handle.load(Ordering::Acquire);
                if ev != 0 {
                    crate::pal_linux::SetEvent(ev as HANDLE);
                }
            }
        });
    S_OK
}

extern "win64" fn ac_stop(this: *mut AudioClient) -> i32 {
    let state = unsafe { &(*this).state };
    state.running.store(false, Ordering::Release);
    state.clock_gen.fetch_add(1, Ordering::AcqRel);
    S_OK
}

extern "win64" fn ac_reset(this: *mut AudioClient) -> i32 {
    let state = unsafe { &(*this).state };
    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    inner.padding_frames = 0.0;
    inner.last_drain = Instant::now();
    S_OK
}

extern "win64" fn ac_set_event_handle(this: *mut AudioClient, event: HANDLE) -> i32 {
    let state = unsafe { &(*this).state };
    state.event_handle.store(event as usize, Ordering::Release);
    S_OK
}

extern "win64" fn ac_get_service(
    this: *mut AudioClient,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    let state = unsafe { (*this).state.clone() };
    if guid_eq(riid, &IID_IAUDIO_RENDER_CLIENT) {
        let rc = Box::into_raw(Box::new(AudioRenderClient {
            vtable: &raw const RENDER_CLIENT_VTABLE.0,
            refs: AtomicU32::new(1),
            state,
        }));
        unsafe { ppv.write(rc.cast()) };
        return S_OK;
    }
    if guid_eq(riid, &IID_IAUDIO_CLOCK) {
        let clk = Box::into_raw(Box::new(AudioClock {
            vtable: &raw const AUDIO_CLOCK_VTABLE.0,
            refs: AtomicU32::new(1),
            state,
        }));
        unsafe { ppv.write(clk.cast()) };
        return S_OK;
    }
    if guid_eq(riid, &IID_ISIMPLE_AUDIO_VOLUME)
        || guid_eq(riid, &IID_IAUDIO_STREAM_VOLUME)
        || guid_eq(riid, &IID_IAUDIO_SESSION_CONTROL)
    {
        let stub = Box::into_raw(Box::new(AudioServiceStub {
            vtable: &raw const SERVICE_STUB_VTABLE.0,
            refs: AtomicU32::new(1),
            iid: unsafe { *riid },
        }));
        unsafe { ppv.write(stub.cast()) };
        return S_OK;
    }
    tracing::warn!(iid = %format_guid(riid), "WASAPI IAudioClient::GetService unsupported IID");
    unsafe { ppv.write(null_mut()) };
    E_NOINTERFACE
}

extern "win64" fn ac2_is_offload_capable(
    _this: *mut AudioClient,
    _category: u32,
    pb_offload: *mut i32,
) -> i32 {
    if !pb_offload.is_null() {
        unsafe { pb_offload.write(0) };
    }
    S_OK
}
extern "win64" fn ac2_set_client_properties(_this: *mut AudioClient, _props: *const c_void) -> i32 {
    S_OK
}
extern "win64" fn ac2_get_buffer_size_limits(
    _this: *mut AudioClient,
    _fmt: *const WaveFormatEx,
    _event_driven: i32,
    min_dur: *mut i64,
    max_dur: *mut i64,
) -> i32 {
    if !min_dur.is_null() {
        unsafe { min_dur.write(100_000) }; // 10 ms
    }
    if !max_dur.is_null() {
        unsafe { max_dur.write(1_000_000) }; // 100 ms
    }
    S_OK
}
extern "win64" fn ac3_get_shared_mode_engine_period(
    _this: *mut AudioClient,
    _fmt: *const WaveFormatEx,
    def_period: *mut u32,
    fund_period: *mut u32,
    min_period: *mut u32,
    max_period: *mut u32,
) -> i32 {
    if !def_period.is_null() {
        unsafe { def_period.write(480) };
    }
    if !fund_period.is_null() {
        unsafe { fund_period.write(480) };
    }
    if !min_period.is_null() {
        unsafe { min_period.write(480) };
    }
    if !max_period.is_null() {
        unsafe { max_period.write(1920) };
    }
    S_OK
}
extern "win64" fn ac3_get_current_shared_mode_engine_period(
    _this: *mut AudioClient,
    pp_fmt: *mut *mut c_void,
    cur_period: *mut u32,
) -> i32 {
    if !pp_fmt.is_null() {
        unsafe { pp_fmt.write(alloc_mix_format(2, 48_000)) };
    }
    if !cur_period.is_null() {
        unsafe { cur_period.write(480) };
    }
    S_OK
}
extern "win64" fn ac3_initialize_shared_audio_stream(
    this: *mut AudioClient,
    flags: u32,
    period_frames: u32,
    p_fmt: *const WaveFormatEx,
    session_guid: *const [u8; 16],
) -> i32 {
    let hns = i64::from(period_frames.max(480)) * 10_000_000 / 48_000;
    ac_initialize(this, 0, flags, hns * 2, hns, p_fmt, session_guid)
}

static AUDIO_CLIENT_VTABLE: SyncVtable<21> = SyncVtable([
    ac_qi as *const (),
    ac_addref as *const (),
    ac_release as *const (),
    ac_initialize as *const (),
    ac_get_buffer_size as *const (),
    ac_get_stream_latency as *const (),
    ac_get_current_padding as *const (),
    ac_is_format_supported as *const (),
    ac_get_mix_format as *const (),
    ac_get_device_period as *const (),
    ac_start as *const (),
    ac_stop as *const (),
    ac_reset as *const (),
    ac_set_event_handle as *const (),
    ac_get_service as *const (),
    ac2_is_offload_capable as *const (),
    ac2_set_client_properties as *const (),
    ac2_get_buffer_size_limits as *const (),
    ac3_get_shared_mode_engine_period as *const (),
    ac3_get_current_shared_mode_engine_period as *const (),
    ac3_initialize_shared_audio_stream as *const (),
]);

// ---------------------------------------------------------------------------
// IAudioRenderClient
// ---------------------------------------------------------------------------

#[repr(C)]
struct AudioRenderClient {
    vtable: *const [*const (); 5],
    refs: AtomicU32,
    state: Arc<AudioClientState>,
}

extern "win64" fn rc_qi(
    this: *mut AudioRenderClient,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN) || guid_eq(riid, &IID_IAUDIO_RENDER_CLIENT) {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn rc_addref(this: *mut AudioRenderClient) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn rc_release(this: *mut AudioRenderClient) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn rc_get_buffer(
    this: *mut AudioRenderClient,
    num_frames_requested: u32,
    pp_data: *mut *mut u8,
) -> i32 {
    if pp_data.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).state };
    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    state.drain_locked(&mut inner);
    if num_frames_requested > inner.buffer_frames {
        unsafe { pp_data.write(null_mut()) };
        return AUDCLNT_E_BUFFER_TOO_LARGE;
    }
    let bytes = num_frames_requested as usize * inner.block_align;
    if bytes > inner.staging_buf.len() {
        inner.staging_buf.resize(bytes, 0);
    }
    inner.staging_buf[..bytes].fill(0);
    let ptr = inner.staging_buf.as_mut_ptr();
    unsafe { pp_data.write(ptr) };
    S_OK
}
extern "win64" fn rc_release_buffer(
    this: *mut AudioRenderClient,
    num_frames_written: u32,
    dw_flags: u32,
) -> i32 {
    let state = unsafe { &(*this).state };
    let mut stereo_out: Option<Vec<f32>> = None;
    {
        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
        state.drain_locked(&mut inner);
        inner.padding_frames =
            (inner.padding_frames + f64::from(num_frames_written)).min(f64::from(inner.buffer_frames));
        inner.total_frames_written = inner
            .total_frames_written
            .saturating_add(u64::from(num_frames_written));
        if (dw_flags & AUDCLNT_BUFFERFLAGS_SILENT) == 0 && num_frames_written > 0 {
            let frames = num_frames_written as usize;
            let bytes = frames * inner.block_align;
            if bytes <= inner.staging_buf.len() {
                let ch = usize::from(inner.channels.max(1));
                let mut stereo = Vec::with_capacity(frames * 2);
                for f in 0..frames {
                    let base = f * inner.block_align;
                    let sample = |c: usize| -> f32 {
                        let c = c.min(ch - 1);
                        match inner.sample_fmt {
                            SampleFmt::Float32 => {
                                let off = base + c * 4;
                                f32::from_le_bytes([
                                    inner.staging_buf[off],
                                    inner.staging_buf[off + 1],
                                    inner.staging_buf[off + 2],
                                    inner.staging_buf[off + 3],
                                ])
                            }
                            SampleFmt::Pcm16 => {
                                let off = base + c * 2;
                                f32::from(i16::from_le_bytes([
                                    inner.staging_buf[off],
                                    inner.staging_buf[off + 1],
                                ])) / 32768.0
                            }
                        }
                    };
                    let l = sample(0);
                    let r = if ch == 1 { l } else { sample(1) };
                    stereo.push(l);
                    stereo.push(r);
                }
                stereo_out = Some(stereo);
            }
        }
    }
    if let Some(samples) = stereo_out {
        audio::linux_sink::sink().push_pcm_f32(&samples);
    }
    S_OK
}

static RENDER_CLIENT_VTABLE: SyncVtable<5> = SyncVtable([
    rc_qi as *const (),
    rc_addref as *const (),
    rc_release as *const (),
    rc_get_buffer as *const (),
    rc_release_buffer as *const (),
]);

// ---------------------------------------------------------------------------
// IAudioClock
// ---------------------------------------------------------------------------

#[repr(C)]
struct AudioClock {
    vtable: *const [*const (); 6],
    refs: AtomicU32,
    state: Arc<AudioClientState>,
}

extern "win64" fn clk_qi(this: *mut AudioClock, riid: *const [u8; 16], out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN) || guid_eq(riid, &IID_IAUDIO_CLOCK) {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn clk_addref(this: *mut AudioClock) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn clk_release(this: *mut AudioClock) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn clk_get_frequency(this: *mut AudioClock, freq: *mut u64) -> i32 {
    if freq.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).state };
    let inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { freq.write(u64::from(inner.sample_rate) * inner.block_align as u64) };
    S_OK
}
extern "win64" fn clk_get_position(
    this: *mut AudioClock,
    pos: *mut u64,
    qpc_pos: *mut u64,
) -> i32 {
    if pos.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).state };
    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    state.drain_locked(&mut inner);
    let played = inner
        .total_frames_written
        .saturating_sub(inner.padding_frames.round() as u64);
    unsafe { pos.write(played * inner.block_align as u64) };
    if !qpc_pos.is_null() {
        let mut qpc = 0i64;
        crate::pal_linux::QueryPerformanceCounter(&mut qpc);
        unsafe { qpc_pos.write(qpc.max(0) as u64) };
    }
    S_OK
}
extern "win64" fn clk_get_characteristics(_this: *mut AudioClock, chars: *mut u32) -> i32 {
    if !chars.is_null() {
        unsafe { chars.write(0) };
    }
    S_OK
}

static AUDIO_CLOCK_VTABLE: SyncVtable<6> = SyncVtable([
    clk_qi as *const (),
    clk_addref as *const (),
    clk_release as *const (),
    clk_get_frequency as *const (),
    clk_get_position as *const (),
    clk_get_characteristics as *const (),
]);

// ---------------------------------------------------------------------------
// Safe COM stubs for ISimpleAudioVolume / IAudioStreamVolume / IAudioSessionControl
// ---------------------------------------------------------------------------

#[repr(C)]
struct AudioServiceStub {
    vtable: *const [*const (); 16],
    refs: AtomicU32,
    iid: [u8; 16],
}

extern "win64" fn stub_qi(
    this: *mut AudioServiceStub,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN) || unsafe { guid_eq(riid, &(*this).iid) } {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn stub_addref(this: *mut AudioServiceStub) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn stub_release(this: *mut AudioServiceStub) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn stub_ok(_this: *mut AudioServiceStub) -> i32 {
    S_OK
}

static SERVICE_STUB_VTABLE: SyncVtable<16> = SyncVtable({
    let mut t = [stub_ok as *const (); 16];
    t[0] = stub_qi as *const ();
    t[1] = stub_addref as *const ();
    t[2] = stub_release as *const ();
    t
});

// ---------------------------------------------------------------------------
// ISpatialAudioClient / ISpatialAudioClient2 / IAudioFormatEnumerator /
// ISpatialAudioObjectRenderStream / ISpatialAudioObject (Windows Sonic)
// ---------------------------------------------------------------------------

const SPATIAL_FRAME_COUNT: u32 = 480; // 10 ms at 48 kHz
const SPATIAL_MAX_DYNAMIC: u32 = 128;
const SPATIAL_NATIVE_MASK: u32 = 0x1FE; // 7.1 bed (FL|FR|FC|LFE|SL|SR|BL|BR)

#[repr(C, packed(1))]
#[derive(Clone, Copy)]
struct SpatialActivationParams {
    object_format: *const WaveFormatEx,
    static_mask: u32,
    min_dynamic: u32,
    max_dynamic: u32,
    category: u32,
    event_handle: HANDLE,
    notify_object: *mut c_void,
}

#[repr(C)]
struct AudioFormatEnumerator {
    vtable: *const [*const (); 5],
    refs: AtomicU32,
    fmt: WaveFormatEx,
}

fn new_audio_format_enumerator() -> *mut c_void {
    Box::into_raw(Box::new(AudioFormatEnumerator {
        vtable: &raw const AUDIO_FMT_ENUM_VTABLE.0,
        refs: AtomicU32::new(1),
        fmt: WaveFormatEx {
            wFormatTag: WAVE_FORMAT_IEEE_FLOAT,
            nChannels: 1,
            nSamplesPerSec: 48_000,
            nAvgBytesPerSec: 192_000,
            nBlockAlign: 4,
            wBitsPerSample: 32,
            cbSize: 0,
        },
    }))
    .cast()
}

extern "win64" fn fmt_enum_qi(
    this: *mut AudioFormatEnumerator,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN) || guid_eq(riid, &IID_IAUDIO_FORMAT_ENUMERATOR) {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn fmt_enum_addref(this: *mut AudioFormatEnumerator) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn fmt_enum_release(this: *mut AudioFormatEnumerator) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn fmt_enum_get_count(_this: *mut AudioFormatEnumerator, out: *mut u32) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { out.write(1) };
    S_OK
}
extern "win64" fn fmt_enum_get_format(
    this: *mut AudioFormatEnumerator,
    idx: u32,
    out: *mut *mut WaveFormatEx,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if idx != 0 {
        unsafe { out.write(null_mut()) };
        return E_INVALIDARG;
    }
    let ptr = unsafe { &raw mut (*this).fmt };
    unsafe { out.write(ptr) };
    S_OK
}

static AUDIO_FMT_ENUM_VTABLE: SyncVtable<5> = SyncVtable([
    fmt_enum_qi as *const (),
    fmt_enum_addref as *const (),
    fmt_enum_release as *const (),
    fmt_enum_get_count as *const (),
    fmt_enum_get_format as *const (),
]);

#[repr(C)]
struct SpatialAudioClient {
    vtable: *const [*const (); 13],
    refs: AtomicU32,
}

fn new_spatial_audio_client() -> *mut c_void {
    tracing::info!("WASAPI: IMMDevice::Activate(IID_ISpatialAudioClient) -> Linux Spatial Audio sink");
    Box::into_raw(Box::new(SpatialAudioClient {
        vtable: &raw const SPATIAL_CLIENT_VTABLE.0,
        refs: AtomicU32::new(1),
    }))
    .cast()
}

extern "win64" fn sac_qi(
    this: *mut SpatialAudioClient,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN)
        || guid_eq(riid, &IID_ISPATIAL_AUDIO_CLIENT)
        || guid_eq(riid, &IID_ISPATIAL_AUDIO_CLIENT2)
    {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn sac_addref(this: *mut SpatialAudioClient) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn sac_release(this: *mut SpatialAudioClient) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn sac_get_static_pos(
    _this: *mut SpatialAudioClient,
    obj_type: u32,
    x: *mut f32,
    y: *mut f32,
    z: *mut f32,
) -> i32 {
    if obj_type <= 1 || x.is_null() || y.is_null() || z.is_null() {
        return E_INVALIDARG;
    }
    let (px, py, pz) = match obj_type {
        2 => (-0.707f32, 0.0f32, -0.707f32),    // FrontLeft
        4 => (0.707, 0.0, -0.707),              // FrontRight
        8 => (0.0, 0.0, -1.0),                  // FrontCenter
        16 => (0.0, -0.5, -1.0),                // LowFrequency
        32 => (-1.0, 0.0, 0.0),                 // SideLeft
        64 => (1.0, 0.0, 0.0),                  // SideRight
        128 => (-0.707, 0.0, 0.707),            // BackLeft
        256 => (0.707, 0.0, 0.707),             // BackRight
        512 => (-0.707, 0.7, -0.707),           // TopFrontLeft
        1024 => (0.707, 0.7, -0.707),           // TopFrontRight
        2048 => (-0.707, 0.7, 0.707),           // TopBackLeft
        4096 => (0.707, 0.7, 0.707),            // TopBackRight
        8192 => (-0.707, -0.7, -0.707),         // BottomFrontLeft
        16384 => (0.707, -0.7, -0.707),         // BottomFrontRight
        32768 => (-0.707, -0.7, 0.707),         // BottomBackLeft
        65536 => (0.707, -0.7, 0.707),          // BottomBackRight
        131072 => (0.0, 0.0, 1.0),              // BackCenter
        _ => return E_INVALIDARG,
    };
    unsafe {
        x.write(px);
        y.write(py);
        z.write(pz);
    }
    S_OK
}
extern "win64" fn sac_get_native_mask(_this: *mut SpatialAudioClient, mask: *mut u32) -> i32 {
    if mask.is_null() {
        return E_POINTER;
    }
    unsafe { mask.write(SPATIAL_NATIVE_MASK) };
    S_OK
}
extern "win64" fn sac_get_max_dynamic(_this: *mut SpatialAudioClient, count: *mut u32) -> i32 {
    if count.is_null() {
        return E_POINTER;
    }
    unsafe { count.write(SPATIAL_MAX_DYNAMIC) };
    S_OK
}
extern "win64" fn sac_get_supported_formats(
    _this: *mut SpatialAudioClient,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { out.write(new_audio_format_enumerator()) };
    S_OK
}
extern "win64" fn sac_get_max_frame_count(
    _this: *mut SpatialAudioClient,
    _fmt: *const WaveFormatEx,
    out_frames: *mut u32,
) -> i32 {
    if out_frames.is_null() {
        return E_POINTER;
    }
    unsafe { out_frames.write(SPATIAL_FRAME_COUNT) };
    S_OK
}
extern "win64" fn sac_is_format_supported(
    _this: *mut SpatialAudioClient,
    fmt: *const WaveFormatEx,
) -> i32 {
    match inspect_format(fmt) {
        Some((SampleFmt::Float32, 1, 48_000, _)) => S_OK,
        _ => AUDCLNT_E_UNSUPPORTED_FORMAT,
    }
}
extern "win64" fn sac_is_stream_available(
    _this: *mut SpatialAudioClient,
    stream_uuid: *const [u8; 16],
    _aux: *const u8,
) -> i32 {
    if !stream_uuid.is_null() && !guid_eq(stream_uuid, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM) {
        tracing::warn!(
            riid = %format_guid(stream_uuid),
            "WASAPI IsSpatialAudioStreamAvailable unexpected stream IID"
        );
    }
    S_OK
}
extern "win64" fn sac_activate_stream(
    _this: *mut SpatialAudioClient,
    activation_params: *const u8,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if activation_params.is_null() {
        unsafe { out.write(null_mut()) };
        return E_INVALIDARG;
    }
    if !riid.is_null()
        && !guid_eq(riid, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM)
        && !guid_eq(riid, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE)
    {
        tracing::warn!(
            riid = %format_guid(riid),
            "WASAPI ActivateSpatialAudioStream unsupported IID"
        );
        unsafe { out.write(null_mut()) };
        return E_NOINTERFACE;
    }
    let (vt, cb_size, blob_ptr) = unsafe {
        (
            activation_params.cast::<u16>().read_unaligned(),
            activation_params.add(8).cast::<u32>().read_unaligned(),
            activation_params.add(16).cast::<*const u8>().read_unaligned(),
        )
    };
    if vt != VT_BLOB || cb_size < size_of::<SpatialActivationParams>() as u32 || blob_ptr.is_null() {
        unsafe { out.write(null_mut()) };
        return E_INVALIDARG;
    }
    let params = unsafe { blob_ptr.cast::<SpatialActivationParams>().read_unaligned() };
    let max_dynamic = if params.max_dynamic == 0 {
        SPATIAL_MAX_DYNAMIC
    } else {
        params.max_dynamic.min(SPATIAL_MAX_DYNAMIC)
    };
    let _ = audio::linux_sink::sink();
    let stream_state = Arc::new(SpatialStreamState {
        inner: Mutex::new(SpatialStreamInner {
            objects: Vec::new(),
            updating: false,
        }),
        running: AtomicBool::new(false),
        clock_gen: AtomicU64::new(0),
        max_dynamic,
        event_handle: params.event_handle as usize,
        clock_link: AudioClientState::new(),
    });
    let stream = Box::into_raw(Box::new(SpatialRenderStream {
        vtable: &raw const SPATIAL_STREAM_VTABLE.0,
        refs: AtomicU32::new(1),
        state: stream_state,
    }));
    unsafe { out.write(stream.cast()) };
    let static_mask = params.static_mask;
    let min_dynamic = params.min_dynamic;
    let event_handle = params.event_handle as usize;
    tracing::info!(
        static_mask = format_args!("{static_mask:#x}"),
        min_dynamic,
        max_dynamic,
        event_handle,
        riid = %format_guid(riid),
        "WASAPI ISpatialAudioClient::ActivateSpatialAudioStream"
    );
    S_OK
}
extern "win64" fn sac2_is_offload_capable(
    _this: *mut SpatialAudioClient,
    _cat: u32,
    out: *mut i32,
) -> i32 {
    if !out.is_null() {
        unsafe { out.write(0) };
    }
    S_OK
}
extern "win64" fn sac2_get_max_frame_count_for_category(
    _this: *mut SpatialAudioClient,
    _cat: u32,
    _offload: i32,
    _fmt: *const WaveFormatEx,
    out_frames: *mut u32,
) -> i32 {
    if out_frames.is_null() {
        return E_POINTER;
    }
    unsafe { out_frames.write(SPATIAL_FRAME_COUNT) };
    S_OK
}

static SPATIAL_CLIENT_VTABLE: SyncVtable<13> = SyncVtable([
    sac_qi as *const (),
    sac_addref as *const (),
    sac_release as *const (),
    sac_get_static_pos as *const (),
    sac_get_native_mask as *const (),
    sac_get_max_dynamic as *const (),
    sac_get_supported_formats as *const (),
    sac_get_max_frame_count as *const (),
    sac_is_format_supported as *const (),
    sac_is_stream_available as *const (),
    sac_activate_stream as *const (),
    sac2_is_offload_capable as *const (),
    sac2_get_max_frame_count_for_category as *const (),
]);

struct SpatialObjInner {
    obj_type: u32,
    active: bool,
    end_of_stream: bool,
    volume: f32,
    pos: [f32; 3],
    buf: Vec<f32>,
}

struct SpatialStreamInner {
    objects: Vec<Arc<Mutex<SpatialObjInner>>>,
    updating: bool,
}

struct SpatialStreamState {
    inner: Mutex<SpatialStreamInner>,
    running: AtomicBool,
    clock_gen: AtomicU64,
    max_dynamic: u32,
    event_handle: usize,
    clock_link: Arc<AudioClientState>,
}

#[repr(C)]
struct SpatialRenderStream {
    vtable: *const [*const (); 11],
    refs: AtomicU32,
    state: Arc<SpatialStreamState>,
}

extern "win64" fn srs_qi(
    this: *mut SpatialRenderStream,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN)
        || guid_eq(riid, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE)
        || guid_eq(riid, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM)
    {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn srs_addref(this: *mut SpatialRenderStream) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn srs_release(this: *mut SpatialRenderStream) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        let obj = unsafe { Box::from_raw(this) };
        obj.state.running.store(false, Ordering::Release);
        obj.state.clock_gen.fetch_add(1, Ordering::AcqRel);
    }
    left
}
extern "win64" fn srs_get_avail_dynamic(this: *mut SpatialRenderStream, out: *mut u32) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).state };
    let inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    let active_dyn = inner
        .objects
        .iter()
        .filter(|o| {
            let g = o.lock().unwrap_or_else(|e| e.into_inner());
            g.active && g.obj_type == 1
        })
        .count() as u32;
    unsafe { out.write(state.max_dynamic.saturating_sub(active_dyn)) };
    S_OK
}
extern "win64" fn srs_get_service(
    this: *mut SpatialRenderStream,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).state };
    if guid_eq(riid, &IID_IAUDIO_CLOCK) {
        let clk = Box::into_raw(Box::new(AudioClock {
            vtable: &raw const AUDIO_CLOCK_VTABLE.0,
            refs: AtomicU32::new(1),
            state: state.clock_link.clone(),
        }));
        unsafe { ppv.write(clk.cast()) };
        return S_OK;
    }
    if guid_eq(riid, &IID_ISIMPLE_AUDIO_VOLUME) || guid_eq(riid, &IID_IAUDIO_SESSION_CONTROL) {
        let stub = Box::into_raw(Box::new(AudioServiceStub {
            vtable: &raw const SERVICE_STUB_VTABLE.0,
            refs: AtomicU32::new(1),
            iid: unsafe { *riid },
        }));
        unsafe { ppv.write(stub.cast()) };
        return S_OK;
    }
    tracing::warn!(
        iid = %format_guid(riid),
        "WASAPI ISpatialAudioObjectRenderStream::GetService unsupported IID"
    );
    unsafe { ppv.write(null_mut()) };
    E_NOINTERFACE
}
extern "win64" fn srs_start(this: *mut SpatialRenderStream) -> i32 {
    let state = unsafe { (*this).state.clone() };
    state.running.store(true, Ordering::Release);
    state.clock_link.running.store(true, Ordering::Release);
    let my_gen = state.clock_gen.fetch_add(1, Ordering::AcqRel) + 1;
    if state.event_handle != 0 {
        crate::pal_linux::SetEvent(state.event_handle as HANDLE);
    }
    let _ = std::thread::Builder::new()
        .name("spatial-clock".into())
        .spawn(move || {
            while state.running.load(Ordering::Acquire)
                && state.clock_gen.load(Ordering::Acquire) == my_gen
            {
                std::thread::sleep(Duration::from_millis(10));
                if !state.running.load(Ordering::Acquire)
                    || state.clock_gen.load(Ordering::Acquire) != my_gen
                {
                    break;
                }
                if state.event_handle != 0 {
                    crate::pal_linux::SetEvent(state.event_handle as HANDLE);
                }
            }
        });
    S_OK
}
extern "win64" fn srs_stop(this: *mut SpatialRenderStream) -> i32 {
    let state = unsafe { &(*this).state };
    state.running.store(false, Ordering::Release);
    state.clock_link.running.store(false, Ordering::Release);
    state.clock_gen.fetch_add(1, Ordering::AcqRel);
    S_OK
}
extern "win64" fn srs_reset(this: *mut SpatialRenderStream) -> i32 {
    let state = unsafe { &(*this).state };
    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    for obj in inner.objects.drain(..) {
        obj.lock().unwrap_or_else(|e| e.into_inner()).active = false;
    }
    inner.updating = false;
    S_OK
}
extern "win64" fn srs_begin_updating(
    this: *mut SpatialRenderStream,
    avail_dyn: *mut u32,
    frame_count: *mut u32,
) -> i32 {
    if avail_dyn.is_null() || frame_count.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).state };
    let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
    let active_dyn = inner
        .objects
        .iter()
        .filter(|o| {
            let g = o.lock().unwrap_or_else(|e| e.into_inner());
            g.active && g.obj_type == 1
        })
        .count() as u32;
    inner.updating = true;
    unsafe {
        avail_dyn.write(state.max_dynamic.saturating_sub(active_dyn));
        frame_count.write(SPATIAL_FRAME_COUNT);
    }
    S_OK
}
extern "win64" fn srs_end_updating(this: *mut SpatialRenderStream) -> i32 {
    let state = unsafe { &(*this).state };
    let mut stereo = vec![0.0f32; SPATIAL_FRAME_COUNT as usize * 2];
    {
        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.objects.retain(|obj_arc| {
            let mut obj = obj_arc.lock().unwrap_or_else(|e| e.into_inner());
            if !obj.active {
                return false;
            }
            let (gl, gr) = match obj.obj_type {
                1 => {
                    let pan = obj.pos[0].clamp(-1.0, 1.0);
                    let angle = (pan + 1.0) * 0.25 * std::f32::consts::PI;
                    (angle.cos() * obj.volume, angle.sin() * obj.volume)
                }
                2 | 32 | 128 | 512 | 8192 | 2048 | 32768 => (obj.volume, 0.0), // Left speakers
                4 | 64 | 256 | 1024 | 16384 | 4096 | 65536 => (0.0, obj.volume), // Right speakers
                _ => (0.707 * obj.volume, 0.707 * obj.volume), // Center / LFE / BackCenter
            };
            for (i, &s) in obj.buf.iter().take(SPATIAL_FRAME_COUNT as usize).enumerate() {
                stereo[i * 2] += s * gl;
                stereo[i * 2 + 1] += s * gr;
            }
            obj.buf.fill(0.0);
            if obj.end_of_stream {
                obj.active = false;
                false
            } else {
                true
            }
        });
        inner.updating = false;
    }
    audio::linux_sink::sink().push_pcm_f32(&stereo);
    let mut clk = state.clock_link.inner.lock().unwrap_or_else(|e| e.into_inner());
    clk.total_frames_written = clk
        .total_frames_written
        .saturating_add(u64::from(SPATIAL_FRAME_COUNT));
    S_OK
}
extern "win64" fn srs_activate_object(
    this: *mut SpatialRenderStream,
    obj_type: u32,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).state };
    let obj_inner = Arc::new(Mutex::new(SpatialObjInner {
        obj_type,
        active: true,
        end_of_stream: false,
        volume: 1.0,
        pos: [0.0; 3],
        buf: vec![0.0f32; SPATIAL_FRAME_COUNT as usize],
    }));
    {
        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.objects.push(obj_inner.clone());
    }
    let com = Box::into_raw(Box::new(SpatialAudioObject {
        vtable: &raw const SPATIAL_OBJECT_VTABLE.0,
        refs: AtomicU32::new(1),
        inner: obj_inner,
    }));
    unsafe { out.write(com.cast()) };
    S_OK
}

static SPATIAL_STREAM_VTABLE: SyncVtable<11> = SyncVtable([
    srs_qi as *const (),
    srs_addref as *const (),
    srs_release as *const (),
    srs_get_avail_dynamic as *const (),
    srs_get_service as *const (),
    srs_start as *const (),
    srs_stop as *const (),
    srs_reset as *const (),
    srs_begin_updating as *const (),
    srs_end_updating as *const (),
    srs_activate_object as *const (),
]);

#[repr(C)]
struct SpatialAudioObject {
    vtable: *const [*const (); 9],
    refs: AtomicU32,
    inner: Arc<Mutex<SpatialObjInner>>,
}

extern "win64" fn sao_qi(
    this: *mut SpatialAudioObject,
    riid: *const [u8; 16],
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if guid_eq(riid, &IID_IUNKNOWN)
        || guid_eq(riid, &IID_ISPATIAL_AUDIO_OBJECT_BASE)
        || guid_eq(riid, &IID_ISPATIAL_AUDIO_OBJECT)
    {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            out.write(this.cast());
        }
        S_OK
    } else {
        unsafe { out.write(null_mut()) };
        E_NOINTERFACE
    }
}
extern "win64" fn sao_addref(this: *mut SpatialAudioObject) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
extern "win64" fn sao_release(this: *mut SpatialAudioObject) -> u32 {
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1 };
    if left == 0 {
        unsafe { drop(Box::from_raw(this)) };
    }
    left
}
extern "win64" fn sao_get_buffer(
    this: *mut SpatialAudioObject,
    pp_buf: *mut *mut u8,
    p_bytes: *mut u32,
) -> i32 {
    if pp_buf.is_null() || p_bytes.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).inner };
    let mut inner = state.lock().unwrap_or_else(|e| e.into_inner());
    inner.buf.fill(0.0);
    let ptr = inner.buf.as_mut_ptr().cast::<u8>();
    let bytes = (inner.buf.len() * 4) as u32;
    unsafe {
        pp_buf.write(ptr);
        p_bytes.write(bytes);
    }
    S_OK
}
extern "win64" fn sao_set_end_of_stream(this: *mut SpatialAudioObject, _frame_count: u32) -> i32 {
    let state = unsafe { &(*this).inner };
    state.lock().unwrap_or_else(|e| e.into_inner()).end_of_stream = true;
    S_OK
}
extern "win64" fn sao_is_active(this: *mut SpatialAudioObject, out: *mut i32) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).inner };
    let active = state.lock().unwrap_or_else(|e| e.into_inner()).active;
    unsafe { out.write(i32::from(active)) };
    S_OK
}
extern "win64" fn sao_get_type(this: *mut SpatialAudioObject, out: *mut u32) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let state = unsafe { &(*this).inner };
    let ty = state.lock().unwrap_or_else(|e| e.into_inner()).obj_type;
    unsafe { out.write(ty) };
    S_OK
}
extern "win64" fn sao_set_position(this: *mut SpatialAudioObject, x: f32, y: f32, z: f32) -> i32 {
    let state = unsafe { &(*this).inner };
    state.lock().unwrap_or_else(|e| e.into_inner()).pos = [x, y, z];
    S_OK
}
extern "win64" fn sao_set_volume(this: *mut SpatialAudioObject, volume: f32) -> i32 {
    let state = unsafe { &(*this).inner };
    state.lock().unwrap_or_else(|e| e.into_inner()).volume = volume.clamp(0.0, 2.0);
    S_OK
}

static SPATIAL_OBJECT_VTABLE: SyncVtable<9> = SyncVtable([
    sao_qi as *const (),
    sao_addref as *const (),
    sao_release as *const (),
    sao_get_buffer as *const (),
    sao_set_end_of_stream as *const (),
    sao_is_active as *const (),
    sao_get_type as *const (),
    sao_set_position as *const (),
    sao_set_volume as *const (),
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pal_linux::{CloseHandle, CreateEventW, WAIT_OBJECT_0, WaitForSingleObject};

    #[test]
    fn wasapi_full_lifecycle_renders_and_drains_with_event_wakeup() {
        let mut enum_ptr: *mut c_void = null_mut();
        assert_eq!(
            create_mm_device_enumerator(&IID_IMMDEVICE_ENUMERATOR, &mut enum_ptr),
            S_OK
        );
        assert!(!enum_ptr.is_null());

        let enumerator = enum_ptr.cast::<MmDeviceEnumerator>();
        let get_default: extern "win64" fn(*mut MmDeviceEnumerator, i32, i32, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute((*(*enumerator).vtable)[4]) };
        let mut dev_ptr: *mut c_void = null_mut();
        assert_eq!(get_default(enumerator, 0, 0, &mut dev_ptr), S_OK);
        assert!(!dev_ptr.is_null());

        let dev = dev_ptr.cast::<MmDevice>();
        let activate: extern "win64" fn(
            *mut MmDevice,
            *const [u8; 16],
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32 = unsafe { std::mem::transmute((*(*dev).vtable)[3]) };
        let mut ac_ptr: *mut c_void = null_mut();
        assert_eq!(
            activate(dev, &IID_IAUDIO_CLIENT, 1, null_mut(), &mut ac_ptr),
            S_OK
        );
        assert!(!ac_ptr.is_null());

        let ac = ac_ptr.cast::<AudioClient>();
        let vtbl = unsafe { &*(*ac).vtable };
        let get_mix: extern "win64" fn(*mut AudioClient, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(vtbl[8]) };
        let mut fmt_ptr: *mut c_void = null_mut();
        assert_eq!(get_mix(ac, &mut fmt_ptr), S_OK);
        assert!(!fmt_ptr.is_null());

        let initialize: extern "win64" fn(
            *mut AudioClient,
            i32,
            u32,
            i64,
            i64,
            *const WaveFormatEx,
            *const [u8; 16],
        ) -> i32 = unsafe { std::mem::transmute(vtbl[3]) };
        assert_eq!(
            initialize(
                ac,
                0,
                0x0004_0000, // AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                400_000,
                0,
                fmt_ptr.cast(),
                null()
            ),
            S_OK
        );
        ucrt_linux::free(fmt_ptr);

        let ev = CreateEventW(null(), 0, 0, null());
        assert!(!ev.is_null());
        let set_ev: extern "win64" fn(*mut AudioClient, HANDLE) -> i32 =
            unsafe { std::mem::transmute(vtbl[13]) };
        assert_eq!(set_ev(ac, ev), S_OK);

        let get_service: extern "win64" fn(*mut AudioClient, *const [u8; 16], *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(vtbl[14]) };
        let mut rc_ptr: *mut c_void = null_mut();
        assert_eq!(get_service(ac, &IID_IAUDIO_RENDER_CLIENT, &mut rc_ptr), S_OK);
        assert!(!rc_ptr.is_null());

        let start: extern "win64" fn(*mut AudioClient) -> i32 =
            unsafe { std::mem::transmute(vtbl[10]) };
        assert_eq!(start(ac), S_OK);
        assert_eq!(WaitForSingleObject(ev, 200), WAIT_OBJECT_0);

        let rc = rc_ptr.cast::<AudioRenderClient>();
        let rc_vtbl = unsafe { &*(*rc).vtable };
        let get_buf: extern "win64" fn(*mut AudioRenderClient, u32, *mut *mut u8) -> i32 =
            unsafe { std::mem::transmute(rc_vtbl[3]) };
        let rel_buf: extern "win64" fn(*mut AudioRenderClient, u32, u32) -> i32 =
            unsafe { std::mem::transmute(rc_vtbl[4]) };

        let mut data: *mut u8 = null_mut();
        assert_eq!(get_buf(rc, 480, &mut data), S_OK);
        assert!(!data.is_null());
        assert_eq!(rel_buf(rc, 480, 0), S_OK);

        let get_pad: extern "win64" fn(*mut AudioClient, *mut u32) -> i32 =
            unsafe { std::mem::transmute(vtbl[6]) };
        let mut pad_before = 0u32;
        assert_eq!(get_pad(ac, &mut pad_before), S_OK);
        assert!(pad_before > 0);
        std::thread::sleep(Duration::from_millis(25));
        let mut pad_after = 0u32;
        assert_eq!(get_pad(ac, &mut pad_after), S_OK);
        assert!(pad_after < pad_before, "padding must drain in real time");

        let stop: extern "win64" fn(*mut AudioClient) -> i32 =
            unsafe { std::mem::transmute(vtbl[11]) };
        assert_eq!(stop(ac), S_OK);

        let rc_rel: extern "win64" fn(*mut AudioRenderClient) -> u32 =
            unsafe { std::mem::transmute(rc_vtbl[2]) };
        let ac_rel: extern "win64" fn(*mut AudioClient) -> u32 =
            unsafe { std::mem::transmute(vtbl[2]) };
        let dev_rel: extern "win64" fn(*mut MmDevice) -> u32 =
            unsafe { std::mem::transmute((*(*dev).vtable)[2]) };
        let enum_rel: extern "win64" fn(*mut MmDeviceEnumerator) -> u32 =
            unsafe { std::mem::transmute((*(*enumerator).vtable)[2]) };

        assert_eq!(rc_rel(rc), 0);
        assert_eq!(ac_rel(ac), 0);
        assert_eq!(dev_rel(dev), 0);
        assert_eq!(enum_rel(enumerator), 0);
        CloseHandle(ev);
    }

    #[test]
    fn spatial_audio_client_lifecycle_mixes_and_ticks_with_event_wakeup() {
        let mut enum_ptr: *mut c_void = null_mut();
        assert_eq!(
            create_mm_device_enumerator(&IID_IMMDEVICE_ENUMERATOR, &mut enum_ptr),
            S_OK
        );
        let enumerator = enum_ptr.cast::<MmDeviceEnumerator>();
        let get_default: extern "win64" fn(*mut MmDeviceEnumerator, i32, i32, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute((*(*enumerator).vtable)[4]) };
        let mut dev_ptr: *mut c_void = null_mut();
        assert_eq!(get_default(enumerator, 0, 0, &mut dev_ptr), S_OK);
        let dev = dev_ptr.cast::<MmDevice>();
        let activate: extern "win64" fn(
            *mut MmDevice,
            *const [u8; 16],
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32 = unsafe { std::mem::transmute((*(*dev).vtable)[3]) };

        let mut sac_ptr: *mut c_void = null_mut();
        assert_eq!(
            activate(dev, &IID_ISPATIAL_AUDIO_CLIENT, 1, null_mut(), &mut sac_ptr),
            S_OK
        );
        assert!(!sac_ptr.is_null());

        let sac = sac_ptr.cast::<SpatialAudioClient>();
        let sac_vtbl = unsafe { &*(*sac).vtable };
        let get_enum: extern "win64" fn(*mut SpatialAudioClient, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(sac_vtbl[6]) };
        let mut fmt_enum_ptr: *mut c_void = null_mut();
        assert_eq!(get_enum(sac, &mut fmt_enum_ptr), S_OK);
        let fmt_enum = fmt_enum_ptr.cast::<AudioFormatEnumerator>();
        let fmt_get: extern "win64" fn(*mut AudioFormatEnumerator, u32, *mut *mut WaveFormatEx) -> i32 =
            unsafe { std::mem::transmute((*(*fmt_enum).vtable)[4]) };
        let mut fmt_ptr: *mut WaveFormatEx = null_mut();
        assert_eq!(fmt_get(fmt_enum, 0, &mut fmt_ptr), S_OK);
        assert!(!fmt_ptr.is_null());

        let get_max_frames: extern "win64" fn(
            *mut SpatialAudioClient,
            *const WaveFormatEx,
            *mut u32,
        ) -> i32 = unsafe { std::mem::transmute(sac_vtbl[7]) };
        let mut max_frames = 0u32;
        assert_eq!(get_max_frames(sac, fmt_ptr, &mut max_frames), S_OK);
        assert_eq!(max_frames, SPATIAL_FRAME_COUNT);

        let ev = CreateEventW(null(), 0, 0, null());
        assert!(!ev.is_null());

        let act_params = SpatialActivationParams {
            object_format: fmt_ptr,
            static_mask: 2 | 4, // FL | FR
            min_dynamic: 0,
            max_dynamic: 16,
            category: 6, // AudioCategory_GameEffects
            event_handle: ev,
            notify_object: null_mut(),
        };
        let mut propvar = [0u8; 24];
        unsafe {
            propvar.as_mut_ptr().cast::<u16>().write_unaligned(VT_BLOB);
            propvar
                .as_mut_ptr()
                .add(8)
                .cast::<u32>()
                .write_unaligned(size_of::<SpatialActivationParams>() as u32);
            propvar
                .as_mut_ptr()
                .add(16)
                .cast::<*const u8>()
                .write_unaligned((&raw const act_params).cast());
        }

        let activate_stream: extern "win64" fn(
            *mut SpatialAudioClient,
            *const u8,
            *const [u8; 16],
            *mut *mut c_void,
        ) -> i32 = unsafe { std::mem::transmute(sac_vtbl[10]) };
        let mut stream_ptr: *mut c_void = null_mut();
        assert_eq!(
            activate_stream(
                sac,
                propvar.as_ptr(),
                &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                &mut stream_ptr
            ),
            S_OK
        );
        assert!(!stream_ptr.is_null());

        let stream = stream_ptr.cast::<SpatialRenderStream>();
        let st_vtbl = unsafe { &*(*stream).vtable };
        let start: extern "win64" fn(*mut SpatialRenderStream) -> i32 =
            unsafe { std::mem::transmute(st_vtbl[5]) };
        let begin_upd: extern "win64" fn(*mut SpatialRenderStream, *mut u32, *mut u32) -> i32 =
            unsafe { std::mem::transmute(st_vtbl[8]) };
        let end_upd: extern "win64" fn(*mut SpatialRenderStream) -> i32 =
            unsafe { std::mem::transmute(st_vtbl[9]) };
        let act_obj: extern "win64" fn(*mut SpatialRenderStream, u32, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(st_vtbl[10]) };
        let stop: extern "win64" fn(*mut SpatialRenderStream) -> i32 =
            unsafe { std::mem::transmute(st_vtbl[6]) };

        assert_eq!(start(stream), S_OK);
        assert_eq!(WaitForSingleObject(ev, 200), WAIT_OBJECT_0);

        let (mut avail_dyn, mut frames) = (0u32, 0u32);
        assert_eq!(begin_upd(stream, &mut avail_dyn, &mut frames), S_OK);
        assert_eq!(frames, SPATIAL_FRAME_COUNT);
        assert_eq!(avail_dyn, 16);

        let mut obj_ptr: *mut c_void = null_mut();
        assert_eq!(act_obj(stream, 1 /* Dynamic */, &mut obj_ptr), S_OK);
        let obj = obj_ptr.cast::<SpatialAudioObject>();
        let obj_vtbl = unsafe { &*(*obj).vtable };
        let get_buf: extern "win64" fn(*mut SpatialAudioObject, *mut *mut u8, *mut u32) -> i32 =
            unsafe { std::mem::transmute(obj_vtbl[3]) };
        let set_eos: extern "win64" fn(*mut SpatialAudioObject, u32) -> i32 =
            unsafe { std::mem::transmute(obj_vtbl[4]) };
        let set_pos: extern "win64" fn(*mut SpatialAudioObject, f32, f32, f32) -> i32 =
            unsafe { std::mem::transmute(obj_vtbl[7]) };
        let set_vol: extern "win64" fn(*mut SpatialAudioObject, f32) -> i32 =
            unsafe { std::mem::transmute(obj_vtbl[8]) };

        let (mut buf, mut bytes) = (null_mut(), 0u32);
        assert_eq!(get_buf(obj, &mut buf, &mut bytes), S_OK);
        assert!(!buf.is_null() && bytes == SPATIAL_FRAME_COUNT * 4);
        assert_eq!(set_pos(obj, -0.5, 0.0, -0.5), S_OK);
        assert_eq!(set_vol(obj, 0.8), S_OK);
        assert_eq!(set_eos(obj, SPATIAL_FRAME_COUNT), S_OK);
        assert_eq!(end_upd(stream), S_OK);
        assert_eq!(stop(stream), S_OK);

        let obj_rel: extern "win64" fn(*mut SpatialAudioObject) -> u32 =
            unsafe { std::mem::transmute(obj_vtbl[2]) };
        let st_rel: extern "win64" fn(*mut SpatialRenderStream) -> u32 =
            unsafe { std::mem::transmute(st_vtbl[2]) };
        let sac_rel: extern "win64" fn(*mut SpatialAudioClient) -> u32 =
            unsafe { std::mem::transmute(sac_vtbl[2]) };
        let fmt_rel: extern "win64" fn(*mut AudioFormatEnumerator) -> u32 =
            unsafe { std::mem::transmute((*(*fmt_enum).vtable)[2]) };
        let dev_rel: extern "win64" fn(*mut MmDevice) -> u32 =
            unsafe { std::mem::transmute((*(*dev).vtable)[2]) };
        let enum_rel: extern "win64" fn(*mut MmDeviceEnumerator) -> u32 =
            unsafe { std::mem::transmute((*(*enumerator).vtable)[2]) };

        assert_eq!(obj_rel(obj), 0);
        assert_eq!(st_rel(stream), 0);
        assert_eq!(sac_rel(sac), 0);
        assert_eq!(fmt_rel(fmt_enum), 0);
        assert_eq!(dev_rel(dev), 0);
        assert_eq!(enum_rel(enumerator), 0);
        CloseHandle(ev);
    }
}
