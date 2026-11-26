//! Root signatures.
//!
//! Serializing goes to the host's `D3D12SerializeRootSignature` (or its
//! versioned form): the description is laid out as on PC, and the blob it
//! returns works as the console's, whose two methods sit in the same slots.
//! The console's own flags (bit 24 and up) are dropped first.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

use crate::object::{
    self, E_INVALIDARG, HRESULT, Iid, Object, ROOT_SIGNATURE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const CONSOLE_FLAGS: u32 = 0xff00_0000;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    parameter_count: u32,
    parameters: *const c_void,
    sampler_count: u32,
    samplers: *const c_void,
    flags: u32,
}

/// Every version's description starts with the fields of [`Desc`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VersionedDesc {
    version: u32,
    desc: Desc,
}

type Serialize =
    unsafe extern "win64" fn(*const Desc, u32, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
type SerializeVersioned =
    unsafe extern "win64" fn(*const VersionedDesc, *mut *mut c_void, *mut *mut c_void) -> HRESULT;

/// An export of the host's `d3d12.dll` in System32, looked up once.
fn host_export(cache: &OnceLock<Option<usize>>, name: &CStr) -> Option<usize> {
    *cache.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::{
                GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
            };
            let dll: Vec<u16> = "d3d12.dll".encode_utf16().chain([0]).collect();
            // SAFETY: a NUL-terminated name; System32 only.
            let module = unsafe {
                LoadLibraryExW(
                    dll.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if module.is_null() {
                return None;
            }
            // SAFETY: a loaded module and a NUL-terminated name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }.map(|f| f as usize)
        }
        #[cfg(not(windows))]
        None
    })
}

fn without_console_flags(desc: Desc) -> Desc {
    if desc.flags & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{:#x}", desc.flags),
            "console root signature flags dropped"
        );
    }
    Desc {
        flags: desc.flags & !CONSOLE_FLAGS,
        ..desc
    }
}

/// `d3d12_xs!D3D12SerializeRootSignature`.
pub extern "win64" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    #[cfg(target_os = "linux")]
    {
        return native_linux::serialize_versioned_impl(
            &VersionedDesc {
                version,
                desc: without_console_flags(desc),
            },
            blob,
            error,
        );
    }
    #[cfg(not(target_os = "linux"))]
    {
        static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
        let Some(address) = host_export(&FUNCTION, c"D3D12SerializeRootSignature") else {
            tracing::warn!("no host d3d12.dll to serialize root signatures");
            return E_NOTIMPL;
        };
        // SAFETY: the export has this signature; it takes what the title passed.
        unsafe {
            std::mem::transmute::<usize, Serialize>(address)(
                &without_console_flags(desc),
                version,
                blob,
                error,
            )
        }
    }
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
pub extern "win64" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let desc = VersionedDesc {
        desc: without_console_flags(desc.desc),
        ..desc
    };
    #[cfg(target_os = "linux")]
    {
        return native_linux::serialize_versioned_impl(&desc, blob, error);
    }
    #[cfg(not(target_os = "linux"))]
    {
        static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
        let Some(address) = host_export(&FUNCTION, c"D3D12SerializeVersionedRootSignature") else {
            tracing::warn!("no host d3d12.dll to serialize root signatures");
            return E_NOTIMPL;
        };
        // SAFETY: the export has this signature; it takes what the title passed.
        unsafe { std::mem::transmute::<usize, SerializeVersioned>(address)(&desc, blob, error) }
    }
}

type Deserialize =
    unsafe extern "win64" fn(*const u8, usize, *const Iid, *mut *mut c_void) -> HRESULT;

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`: our blobs are the
/// host's serialization, so the host's deserializer reads them, and its
/// object (IUnknown, then the description getter) is laid out as the
/// console's. The title's upscaler asks with the PC interface id.
pub extern "win64" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    if blob.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(target_os = "linux")]
    {
        return native_linux::create_deserializer_impl(blob, size, iid, out);
    }
    #[cfg(not(target_os = "linux"))]
    {
        static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
        let Some(address) = host_export(&FUNCTION, c"D3D12CreateRootSignatureDeserializer") else {
            tracing::warn!("no host d3d12.dll to deserialize root signatures");
            return E_NOTIMPL;
        };
        // SAFETY: the export has this signature; it takes what the title passed.
        unsafe { std::mem::transmute::<usize, Deserialize>(address)(blob, size, iid, out) }
    }
}

#[repr(C)]
struct RootSignature {
    object: Object,
    /// The serialized form, kept for translating pipelines later.
    blob: Vec<u8>,
}

/// Device method.
pub(crate) extern "win64" fn create(
    _: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) }.to_vec();
    tracing::debug!(size, "root signature");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        blob,
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

/// Native Linux pure-Rust DXBC `RTS0` serializer, `ID3DBlob`, and
/// `ID3D12RootSignatureDeserializer` / `ID3D12VersionedRootSignatureDeserializer`.
#[cfg(target_os = "linux")]
mod native_linux {
    use std::ffi::c_void;

    use crate::object::{E_INVALIDARG, HRESULT, Iid, Object, ROOT_SIGNATURE, S_OK, Table, This, guid};

    use super::{Desc, VersionedDesc};

    // ID3D10Blob / ID3DBlob: 8BA5FB08-5195-40E2-AC58-0D989C3A0102
    const BLOB_IIDS: [Iid; 2] = [
        guid(
            0x8ba5fb08,
            0x5195,
            0x40e2,
            [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
        ),
        guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]), // IUnknown
    ];

    // ID3D12RootSignatureDeserializer: 34AB647B-3CC8-46AC-841B-C0965645C046
    // ID3D12VersionedRootSignatureDeserializer: 7F91CE67-090C-4BB7-B78E-ED8FF2E31DA0
    const DESER_IIDS: [Iid; 3] = [
        guid(
            0x34ab647b,
            0x3cc8,
            0x46ac,
            [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46],
        ),
        guid(
            0x7f91ce67,
            0x090c,
            0x4bb7,
            [0xb7, 0x8e, 0xed, 0x8f, 0xf2, 0xe3, 0x1d, 0xa0],
        ),
        guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]), // IUnknown
    ];

    #[repr(C)]
    struct D3DBlob {
        object: Object,
        data: Vec<u8>,
    }

    extern "win64" fn blob_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
        let found = crate::object::is(iid, &BLOB_IIDS).then_some(this);
        crate::object::answer(ROOT_SIGNATURE, iid, found, out)
    }

    extern "win64" fn blob_release(this: This) -> u32 {
        crate::object::release_boxed::<D3DBlob>(this)
    }

    extern "win64" fn blob_get_ptr(this: This) -> *const u8 {
        if this.is_null() {
            return std::ptr::null();
        }
        // SAFETY: `this` is a `D3DBlob` we allocated.
        unsafe { &*this.cast::<D3DBlob>() }.data.as_ptr()
    }

    extern "win64" fn blob_get_size(this: This) -> usize {
        if this.is_null() {
            return 0;
        }
        // SAFETY: `this` is a `D3DBlob` we allocated.
        unsafe { &*this.cast::<D3DBlob>() }.data.len()
    }

    static BLOB_VTBL: Table<6> = {
        let mut f = crate::object::missing_table::<ROOT_SIGNATURE, 6>();
        f[0] = blob_query as *const ();
        f[1] = crate::object::add_ref as *const ();
        f[2] = blob_release as *const ();
        f[3] = blob_get_ptr as *const (); // 0x18
        f[4] = blob_get_size as *const (); // 0x20
        Table(f)
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RootParamRaw {
        parameter_type: u32,
        _pad0: u32,
        a: u64,
        b: u64,
        shader_visibility: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Range10 {
        range_type: u32,
        num_descriptors: u32,
        base_shader_register: u32,
        register_space: u32,
        offset_in_descriptors: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Range11 {
        range_type: u32,
        num_descriptors: u32,
        base_shader_register: u32,
        register_space: u32,
        flags: u32,
        offset_in_descriptors: u32,
    }

    fn push_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    fn patch_u32(v: &mut [u8], off: usize, x: u32) {
        v[off..off + 4].copy_from_slice(&x.to_le_bytes());
    }

    fn read_u32(s: &[u8], off: usize) -> Option<u32> {
        let b: [u8; 4] = s.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }

    /// Serializes a D3D12 root signature (v1.0, v1.1, or v1.2) into a standard
    /// DXBC container carrying an `RTS0` chunk.
    pub(super) fn serialize_versioned_impl(
        vdesc: &VersionedDesc,
        blob_out: *mut *mut c_void,
        error_out: *mut *mut c_void,
    ) -> HRESULT {
        if !error_out.is_null() {
            unsafe { error_out.write(std::ptr::null_mut()) };
        }
        if blob_out.is_null() {
            return E_INVALIDARG;
        }
        let version = match vdesc.version {
            1 | 2 | 3 => vdesc.version,
            _ => return E_INVALIDARG,
        };
        let d = vdesc.desc;
        if (d.parameter_count > 0 && d.parameters.is_null())
            || (d.sampler_count > 0 && d.samplers.is_null())
        {
            return E_INVALIDARG;
        }

        let mut rts = Vec::with_capacity(256);
        push_u32(&mut rts, version);
        push_u32(&mut rts, d.parameter_count);
        push_u32(&mut rts, 24); // parameters_offset
        push_u32(&mut rts, d.sampler_count);
        push_u32(&mut rts, 0); // static_samplers_offset (patched below)
        push_u32(&mut rts, d.flags);

        let params: &[RootParamRaw] = if d.parameter_count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(d.parameters.cast(), d.parameter_count as usize) }
        };

        // Reserve parameter header table (12 bytes per parameter).
        let param_hdr_start = rts.len();
        for p in params {
            push_u32(&mut rts, p.parameter_type);
            push_u32(&mut rts, p.shader_visibility);
            push_u32(&mut rts, 0); // payload offset
        }

        // Write parameter payloads.
        for (i, p) in params.iter().enumerate() {
            let payload_off = rts.len() as u32;
            patch_u32(&mut rts, param_hdr_start + i * 12 + 8, payload_off);
            match p.parameter_type {
                0 => {
                    // Descriptor table: (u32 num_ranges, ptr ranges)
                    let num_ranges = p.a as u32;
                    let ranges_ptr = p.b as *const u8;
                    let ranges_off = (rts.len() + 8) as u32;
                    push_u32(&mut rts, num_ranges);
                    push_u32(&mut rts, ranges_off);
                    if num_ranges > 0 && !ranges_ptr.is_null() {
                        if version == 1 {
                            let rs = unsafe {
                                std::slice::from_raw_parts(
                                    ranges_ptr.cast::<Range10>(),
                                    num_ranges as usize,
                                )
                            };
                            for r in rs {
                                push_u32(&mut rts, r.range_type);
                                push_u32(&mut rts, r.num_descriptors);
                                push_u32(&mut rts, r.base_shader_register);
                                push_u32(&mut rts, r.register_space);
                                push_u32(&mut rts, r.offset_in_descriptors);
                            }
                        } else {
                            let rs = unsafe {
                                std::slice::from_raw_parts(
                                    ranges_ptr.cast::<Range11>(),
                                    num_ranges as usize,
                                )
                            };
                            for r in rs {
                                push_u32(&mut rts, r.range_type);
                                push_u32(&mut rts, r.num_descriptors);
                                push_u32(&mut rts, r.base_shader_register);
                                push_u32(&mut rts, r.register_space);
                                push_u32(&mut rts, r.flags);
                                push_u32(&mut rts, r.offset_in_descriptors);
                            }
                        }
                    }
                }
                1 => {
                    // 32-bit constants: (shader_reg, space, num_values)
                    let shader_reg = p.a as u32;
                    let reg_space = (p.a >> 32) as u32;
                    let num_values = p.b as u32;
                    push_u32(&mut rts, shader_reg);
                    push_u32(&mut rts, reg_space);
                    push_u32(&mut rts, num_values);
                }
                2..=4 => {
                    // Root descriptor (CBV/SRV/UAV)
                    let shader_reg = p.a as u32;
                    let reg_space = (p.a >> 32) as u32;
                    push_u32(&mut rts, shader_reg);
                    push_u32(&mut rts, reg_space);
                    if version >= 2 {
                        let flags = p.b as u32;
                        push_u32(&mut rts, flags);
                    }
                }
                _ => return E_INVALIDARG,
            }
        }

        // Write static samplers (52 bytes in v1.0/v1.1, 56 bytes in v1.2).
        let samplers_off = rts.len() as u32;
        patch_u32(&mut rts, 16, samplers_off);
        if d.sampler_count > 0 {
            let stride = if version >= 3 { 56usize } else { 52usize };
            let total = (d.sampler_count as usize).saturating_mul(stride);
            let raw = unsafe { std::slice::from_raw_parts(d.samplers.cast::<u8>(), total) };
            rts.extend_from_slice(raw);
        }

        // Wrap in a valid DXBC container with one `RTS0` chunk.
        let total_size = (36 + 8 + rts.len()) as u32;
        let mut dxbc = Vec::with_capacity(total_size as usize);
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]); // checksum placeholder
        push_u32(&mut dxbc, 1); // version
        push_u32(&mut dxbc, total_size);
        push_u32(&mut dxbc, 1); // chunk count
        push_u32(&mut dxbc, 36); // chunk 0 offset
        dxbc.extend_from_slice(b"RTS0");
        push_u32(&mut dxbc, rts.len() as u32);
        dxbc.extend_from_slice(&rts);

        let obj = Box::into_raw(Box::new(D3DBlob {
            object: Object::new(&BLOB_VTBL),
            data: dxbc,
        }));
        crate::object::add_ref(obj.cast());
        unsafe { blob_out.write(obj.cast()) };
        S_OK
    }

    #[repr(C)]
    struct Deserializer {
        object: Object,
        desc10: Desc,
        vdesc: VersionedDesc,
        _params10: Vec<RootParamRaw>,
        _params_raw: Vec<RootParamRaw>,
        _ranges10: Vec<Vec<Range10>>,
        _ranges11: Vec<Vec<Range11>>,
        _samplers10: Vec<u8>,
        _samplers_raw: Vec<u8>,
    }

    extern "win64" fn deser_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
        let found = crate::object::is(iid, &DESER_IIDS).then_some(this);
        crate::object::answer(ROOT_SIGNATURE, iid, found, out)
    }

    extern "win64" fn deser_release(this: This) -> u32 {
        crate::object::release_boxed::<Deserializer>(this)
    }

    extern "win64" fn deser_get_desc(this: This) -> *const Desc {
        if this.is_null() {
            return std::ptr::null();
        }
        // SAFETY: `this` is a `Deserializer` we allocated.
        &unsafe { &*this.cast::<Deserializer>() }.desc10
    }

    extern "win64" fn deser_get_unconverted(this: This) -> *const VersionedDesc {
        if this.is_null() {
            return std::ptr::null();
        }
        &unsafe { &*this.cast::<Deserializer>() }.vdesc
    }

    extern "win64" fn deser_get_at_version(
        this: This,
        _version: u32,
        out: *mut *const VersionedDesc,
    ) -> HRESULT {
        if this.is_null() || out.is_null() {
            return E_INVALIDARG;
        }
        unsafe { out.write(&(*this.cast::<Deserializer>()).vdesc) };
        S_OK
    }

    static DESER_VTBL: Table<6> = {
        let mut f = crate::object::missing_table::<ROOT_SIGNATURE, 6>();
        f[0] = deser_query as *const ();
        f[1] = crate::object::add_ref as *const ();
        f[2] = deser_release as *const ();
        f[3] = deser_get_desc as *const (); // 0x18 (ID3D12RootSignatureDeserializer::GetRootSignatureDesc)
        f[4] = deser_get_unconverted as *const (); // 0x20
        Table(f)
    };

    static VDESER_VTBL: Table<6> = {
        let mut f = crate::object::missing_table::<ROOT_SIGNATURE, 6>();
        f[0] = deser_query as *const ();
        f[1] = crate::object::add_ref as *const ();
        f[2] = deser_release as *const ();
        f[3] = deser_get_at_version as *const (); // 0x18
        f[4] = deser_get_unconverted as *const (); // 0x20
        Table(f)
    };

    fn find_rts0_chunk(bytes: &[u8]) -> Option<&[u8]> {
        if bytes.len() < 36 || &bytes[0..4] != b"DXBC" {
            return None;
        }
        let chunk_count = read_u32(bytes, 28)? as usize;
        for i in 0..chunk_count {
            let off = read_u32(bytes, 32 + i * 4)? as usize;
            let tag = bytes.get(off..off + 4)?;
            let sz = read_u32(bytes, off + 4)? as usize;
            if tag == b"RTS0" {
                return bytes.get(off + 8..off + 8 + sz);
            }
        }
        None
    }

    pub(super) fn create_deserializer_impl(
        blob: *const u8,
        size: usize,
        iid: *const Iid,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if blob.is_null() || size < 36 || out.is_null() {
            return E_INVALIDARG;
        }
        let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
        let Some(rts) = find_rts0_chunk(bytes) else {
            return E_INVALIDARG;
        };
        let Some(version) = read_u32(rts, 0) else {
            return E_INVALIDARG;
        };
        let Some(param_count) = read_u32(rts, 4) else {
            return E_INVALIDARG;
        };
        let Some(param_off) = read_u32(rts, 8) else {
            return E_INVALIDARG;
        };
        let Some(sampler_count) = read_u32(rts, 12) else {
            return E_INVALIDARG;
        };
        let Some(sampler_off) = read_u32(rts, 16) else {
            return E_INVALIDARG;
        };
        let Some(flags) = read_u32(rts, 20) else {
            return E_INVALIDARG;
        };

        let mut ranges10: Vec<Vec<Range10>> = Vec::new();
        let mut ranges11: Vec<Vec<Range11>> = Vec::new();
        let mut params10: Vec<RootParamRaw> = Vec::with_capacity(param_count as usize);
        let mut params_raw: Vec<RootParamRaw> = Vec::with_capacity(param_count as usize);

        for i in 0..param_count as usize {
            let hdr = param_off as usize + i * 12;
            let (Some(ptype), Some(vis), Some(poff)) = (
                read_u32(rts, hdr),
                read_u32(rts, hdr + 4),
                read_u32(rts, hdr + 8),
            ) else {
                return E_INVALIDARG;
            };
            let poff = poff as usize;
            match ptype {
                0 => {
                    let (Some(n), Some(roff)) = (read_u32(rts, poff), read_u32(rts, poff + 4))
                    else {
                        return E_INVALIDARG;
                    };
                    let mut r10 = Vec::with_capacity(n as usize);
                    let mut r11 = Vec::with_capacity(n as usize);
                    let stride = if version == 1 { 20usize } else { 24usize };
                    for j in 0..n as usize {
                        let o = roff as usize + j * stride;
                        let (Some(rt), Some(cnt), Some(reg), Some(spc)) = (
                            read_u32(rts, o),
                            read_u32(rts, o + 4),
                            read_u32(rts, o + 8),
                            read_u32(rts, o + 12),
                        ) else {
                            return E_INVALIDARG;
                        };
                        let (rflags, off_tbl) = if version == 1 {
                            (0, read_u32(rts, o + 16).unwrap_or(0))
                        } else {
                            (
                                read_u32(rts, o + 16).unwrap_or(0),
                                read_u32(rts, o + 20).unwrap_or(0),
                            )
                        };
                        r10.push(Range10 {
                            range_type: rt,
                            num_descriptors: cnt,
                            base_shader_register: reg,
                            register_space: spc,
                            offset_in_descriptors: off_tbl,
                        });
                        r11.push(Range11 {
                            range_type: rt,
                            num_descriptors: cnt,
                            base_shader_register: reg,
                            register_space: spc,
                            flags: rflags,
                            offset_in_descriptors: off_tbl,
                        });
                    }
                    let p10_ptr = if r10.is_empty() {
                        0
                    } else {
                        r10.as_ptr() as u64
                    };
                    let p11_ptr = if r11.is_empty() {
                        0
                    } else {
                        r11.as_ptr() as u64
                    };
                    ranges10.push(r10);
                    ranges11.push(r11);
                    params10.push(RootParamRaw {
                        parameter_type: 0,
                        _pad0: 0,
                        a: u64::from(n),
                        b: p10_ptr,
                        shader_visibility: vis,
                        _pad1: 0,
                    });
                    params_raw.push(RootParamRaw {
                        parameter_type: 0,
                        _pad0: 0,
                        a: u64::from(n),
                        b: if version == 1 { p10_ptr } else { p11_ptr },
                        shader_visibility: vis,
                        _pad1: 0,
                    });
                }
                1 => {
                    let (Some(reg), Some(spc), Some(cnt)) = (
                        read_u32(rts, poff),
                        read_u32(rts, poff + 4),
                        read_u32(rts, poff + 8),
                    ) else {
                        return E_INVALIDARG;
                    };
                    let rp = RootParamRaw {
                        parameter_type: 1,
                        _pad0: 0,
                        a: u64::from(reg) | (u64::from(spc) << 32),
                        b: u64::from(cnt),
                        shader_visibility: vis,
                        _pad1: 0,
                    };
                    params10.push(rp);
                    params_raw.push(rp);
                }
                2..=4 => {
                    let (Some(reg), Some(spc)) = (read_u32(rts, poff), read_u32(rts, poff + 4))
                    else {
                        return E_INVALIDARG;
                    };
                    let dflags = if version >= 2 {
                        read_u32(rts, poff + 8).unwrap_or(0)
                    } else {
                        0
                    };
                    params10.push(RootParamRaw {
                        parameter_type: ptype,
                        _pad0: 0,
                        a: u64::from(reg) | (u64::from(spc) << 32),
                        b: 0,
                        shader_visibility: vis,
                        _pad1: 0,
                    });
                    params_raw.push(RootParamRaw {
                        parameter_type: ptype,
                        _pad0: 0,
                        a: u64::from(reg) | (u64::from(spc) << 32),
                        b: u64::from(dflags),
                        shader_visibility: vis,
                        _pad1: 0,
                    });
                }
                _ => return E_INVALIDARG,
            }
        }

        let stride = if version >= 3 { 56usize } else { 52usize };
        let s_total = (sampler_count as usize).saturating_mul(stride);
        let samplers_raw = rts
            .get(sampler_off as usize..sampler_off as usize + s_total)
            .unwrap_or(&[])
            .to_vec();
        let mut samplers10 = Vec::with_capacity((sampler_count as usize) * 52);
        for chunk in samplers_raw.chunks(stride) {
            if chunk.len() >= 52 {
                samplers10.extend_from_slice(&chunk[..52]);
            }
        }

        let desc10 = Desc {
            parameter_count: param_count,
            parameters: if params10.is_empty() {
                std::ptr::null()
            } else {
                params10.as_ptr().cast()
            },
            sampler_count,
            samplers: if samplers10.is_empty() {
                std::ptr::null()
            } else {
                samplers10.as_ptr().cast()
            },
            flags,
        };
        let vdesc = VersionedDesc {
            version,
            desc: Desc {
                parameter_count: param_count,
                parameters: if params_raw.is_empty() {
                    std::ptr::null()
                } else {
                    params_raw.as_ptr().cast()
                },
                sampler_count,
                samplers: if samplers_raw.is_empty() {
                    std::ptr::null()
                } else {
                    samplers_raw.as_ptr().cast()
                },
                flags,
            },
        };

        let is_versioned = !iid.is_null() && unsafe { *iid == DESER_IIDS[1] };
        let vtbl = if is_versioned {
            &VDESER_VTBL
        } else {
            &DESER_VTBL
        };
        let deser = Box::new(Deserializer {
            object: Object::new(vtbl),
            desc10,
            vdesc,
            _params10: params10,
            _params_raw: params_raw,
            _ranges10: ranges10,
            _ranges11: ranges11,
            _samplers10: samplers10,
            _samplers_raw: samplers_raw,
        });
        let raw = Box::into_raw(deser);
        crate::object::add_ref(raw.cast());
        unsafe { out.write(raw.cast()) };
        S_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// One 32-bit constant at b0, serialized by the host, then created.
    #[cfg(windows)]
    #[test]
    fn host_serialized_blobs_create_root_signatures() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_ROOT_CONSTANTS, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_SHADER_VISIBILITY_ALL,
        };
        let parameter = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 1,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = Desc {
            parameter_count: 1,
            parameters: (&raw const parameter).cast(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 0x0100_0001,
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize(&desc, 1, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "win64" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "win64" fn(This) -> usize>(blob, 0x20)(blob);
        assert!(size > 0);
        let null = std::ptr::null();
        let mut root = null;
        assert_eq!(
            create(null, 0, data, size, &ROOT_SIGNATURE_IIDS[0], &mut root),
            S_OK
        );
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(root, 0x10)(root), 0);
        slot::<extern "win64" fn(This) -> u32>(blob, 0x10)(blob);
    }

    /// The host's deserializer reads our blobs back (the upscaler's call).
    #[cfg(windows)]
    #[test]
    fn our_blobs_deserialize_on_the_host() {
        use windows::Win32::Graphics::Direct3D12::ID3D12RootSignatureDeserializer;
        use windows::core::Interface;
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 1,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "win64" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "win64" fn(This) -> usize>(blob, 0x20)(blob);
        let iid: Iid = ID3D12RootSignatureDeserializer::IID.to_u128().to_be_bytes();
        let iid = guid(
            u32::from_be_bytes(iid[0..4].try_into().unwrap()),
            u16::from_be_bytes(iid[4..6].try_into().unwrap()),
            u16::from_be_bytes(iid[6..8].try_into().unwrap()),
            iid[8..16].try_into().unwrap(),
        );
        let mut out = std::ptr::null_mut();
        assert_eq!(create_deserializer(data, size, &iid, &mut out), S_OK);
        // SAFETY: the host handed out this interface.
        let deserializer = unsafe { ID3D12RootSignatureDeserializer::from_raw(out) };
        // SAFETY: valid while the deserializer lives.
        let read = unsafe { &*deserializer.GetRootSignatureDesc() };
        assert_eq!((read.NumParameters, read.Flags.0), (0, 1));
        slot::<extern "win64" fn(This) -> u32>(blob, 0x10)(blob);
    }

    /// Version 1.0 through the versioned entry point, with a console flag.
    #[cfg(windows)]
    #[test]
    fn versioned_descriptions_serialize_on_the_host() {
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 0x0200_0001,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        assert!(slot::<extern "win64" fn(This) -> usize>(blob, 0x20)(blob) > 0);
        slot::<extern "win64" fn(This) -> u32>(blob, 0x10)(blob);
        assert_eq!(
            serialize_versioned(std::ptr::null(), &mut blob.cast_mut().cast(), &mut error),
            E_INVALIDARG
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_native_root_signature_serialize_and_deserialize_roundtrip() {
        #[repr(C)]
        struct Param11 {
            ty: u32,
            _pad0: u32,
            a: u64,
            b: u64,
            vis: u32,
            _pad1: u32,
        }
        let param = Param11 {
            ty: 1, // 32BIT_CONSTANTS
            _pad0: 0,
            a: 2 | (1u64 << 32), // b2, space1
            b: 4,                // 4 dwords
            vis: 0,              // ALL
            _pad1: 0,
        };
        let vdesc = VersionedDesc {
            version: 2, // v1.1
            desc: Desc {
                parameter_count: 1,
                parameters: (&raw const param).cast(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 0x0200_0001, // includes console flag bit 25 -> must be stripped
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&vdesc, &mut blob, &mut error), S_OK);
        assert!(!blob.is_null());
        assert!(error.is_null());

        let blob_obj = blob.cast_const().cast::<Object>();
        let data = slot::<extern "win64" fn(This) -> *const u8>(blob_obj, 0x18)(blob_obj);
        let size = slot::<extern "win64" fn(This) -> usize>(blob_obj, 0x20)(blob_obj);
        assert!(size > 44);
        assert_eq!(unsafe { std::slice::from_raw_parts(data, 4) }, b"DXBC");

        // Create ID3D12RootSignature from serialized blob.
        let mut root = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, data, size, &ROOT_SIGNATURE_IIDS[0], &mut root),
            S_OK
        );
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(root, 0x10)(root), 0);

        // Deserialize back via ID3D12RootSignatureDeserializer.
        let deser_iid = guid(
            0x34ab647b,
            0x3cc8,
            0x46ac,
            [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46],
        );
        let mut deser = std::ptr::null_mut();
        assert_eq!(create_deserializer(data, size, &deser_iid, &mut deser), S_OK);
        let deser_obj = deser.cast_const().cast::<Object>();
        let parsed = slot::<extern "win64" fn(This) -> *const Desc>(deser_obj, 0x18)(deser_obj);
        let parsed = unsafe { &*parsed };
        assert_eq!(parsed.parameter_count, 1);
        assert_eq!(parsed.flags, 1);
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(deser_obj, 0x10)(deser_obj), 0);
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(blob_obj, 0x10)(blob_obj), 0);
    }
}
