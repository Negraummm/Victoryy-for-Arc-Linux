//! Native Linux offline network shim (`ws2_32.dll` ordinals #1..#151 + named
//! exports and full `winhttp.dll` surface): blocks external telemetry/Breakpad
//! traffic cleanly without crashing the title.
#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::ffi::{CStr, c_char, c_void};
use std::ptr::null_mut;

use crate::{HleExport, HleModule, hle_export};
use victory_loader::linux_teb::set_last_error;

const WSAECONNREFUSED: u32 = 10061;
const WSAHOST_NOT_FOUND: i32 = 11001;
const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;
const INVALID_SOCKET: usize = usize::MAX;

// ---------------------------------------------------------------------------
// WS2_32.dll (ordinals + named)
// ---------------------------------------------------------------------------

pub extern "win64" fn WSAStartup(_ver: u16, data: *mut u8) -> i32 {
    if !data.is_null() {
        unsafe { std::ptr::write_bytes(data, 0, 408) };
    }
    0
}
pub extern "win64" fn WSACleanup() -> i32 { 0 }
pub extern "win64" fn WSAGetLastError() -> i32 {
    victory_loader::linux_teb::get_last_error() as i32
}
pub extern "win64" fn WSASetLastError(err: i32) {
    set_last_error(err as u32);
}
pub extern "win64" fn accept(_s: usize, _addr: *mut c_void, _len: *mut i32) -> usize {
    set_last_error(WSAECONNREFUSED);
    INVALID_SOCKET
}
pub extern "win64" fn bind(_s: usize, _addr: *const c_void, _len: i32) -> i32 {
    set_last_error(WSAECONNREFUSED);
    -1
}
pub extern "win64" fn closesocket(_s: usize) -> i32 { 0 }
pub extern "win64" fn connect(_sock: usize, _addr: *const c_void, _len: i32) -> i32 {
    set_last_error(WSAECONNREFUSED);
    -1
}
pub extern "win64" fn getsockname(_s: usize, _addr: *mut c_void, _len: *mut i32) -> i32 { -1 }
pub extern "win64" fn getsockopt(_s: usize, _lvl: i32, _opt: i32, _val: *mut c_void, _len: *mut i32) -> i32 { -1 }
pub extern "win64" fn htonl(v: u32) -> u32 { v.to_be() }
pub extern "win64" fn htons(v: u16) -> u16 { v.to_be() }
pub extern "win64" fn ntohl(v: u32) -> u32 { u32::from_be(v) }
pub extern "win64" fn ntohs(v: u16) -> u16 { u16::from_be(v) }
pub extern "win64" fn ioctlsocket(_s: usize, _cmd: i32, _argp: *mut u32) -> i32 { 0 }
pub extern "win64" fn inet_addr(cp: *const c_char) -> u32 {
    if cp.is_null() { return u32::MAX; }
    let s = unsafe { CStr::from_ptr(cp) }.to_string_lossy();
    s.parse::<std::net::Ipv4Addr>()
        .map_or(u32::MAX, |ip| u32::from_ne_bytes(ip.octets()))
}
pub extern "win64" fn inet_ntoa(_in_addr: u32) -> *const c_char { c"0.0.0.0".as_ptr() }
pub extern "win64" fn listen(_s: usize, _backlog: i32) -> i32 { -1 }
pub extern "win64" fn recv(_s: usize, _buf: *mut u8, _len: i32, _flags: i32) -> i32 {
    set_last_error(WSAECONNREFUSED);
    -1
}
pub extern "win64" fn recvfrom(
    _s: usize,
    _buf: *mut u8,
    _len: i32,
    _flags: i32,
    _from: *mut c_void,
    _fromlen: *mut i32,
) -> i32 {
    set_last_error(WSAECONNREFUSED);
    -1
}
pub extern "win64" fn select(
    _nfds: i32,
    _read: *mut c_void,
    _write: *mut c_void,
    _except: *mut c_void,
    _timeout: *const c_void,
) -> i32 {
    0
}
pub extern "win64" fn send(_s: usize, _buf: *const u8, _len: i32, _flags: i32) -> i32 {
    set_last_error(WSAECONNREFUSED);
    -1
}
pub extern "win64" fn sendto(
    _s: usize,
    _buf: *const u8,
    _len: i32,
    _flags: i32,
    _to: *const c_void,
    _tolen: i32,
) -> i32 {
    set_last_error(WSAECONNREFUSED);
    -1
}
pub extern "win64" fn setsockopt(
    _s: usize,
    _lvl: i32,
    _opt: i32,
    _val: *const c_void,
    _len: i32,
) -> i32 {
    0
}
pub extern "win64" fn shutdown(_s: usize, _how: i32) -> i32 { 0 }
pub extern "win64" fn socket(_af: i32, _ty: i32, _proto: i32) -> usize {
    set_last_error(WSAECONNREFUSED);
    INVALID_SOCKET
}
pub extern "win64" fn gethostbyname(_name: *const c_char) -> *mut c_void {
    set_last_error(WSAHOST_NOT_FOUND as u32);
    null_mut()
}
pub extern "win64" fn gethostname(name: *mut c_char, len: i32) -> i32 {
    if name.is_null() || len <= 0 { return -1; }
    let host = b"xbox-scarlett";
    let n = host.len().min((len as usize) - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(host.as_ptr(), name.cast(), n);
        *name.add(n) = 0;
    }
    0
}
pub extern "win64" fn __WSAFDIsSet(_fd: usize, _set: *mut c_void) -> i32 { 0 }
pub extern "win64" fn getaddrinfo(
    _node: *const c_char,
    _svc: *const c_char,
    _hints: *const c_void,
    res: *mut *mut c_void,
) -> i32 {
    if !res.is_null() { unsafe { res.write(null_mut()) }; }
    set_last_error(WSAHOST_NOT_FOUND as u32);
    WSAHOST_NOT_FOUND
}
pub extern "win64" fn freeaddrinfo(_res: *mut c_void) {}

// ---------------------------------------------------------------------------
// WINHTTP.dll (safe offline blocking)
// ---------------------------------------------------------------------------

pub extern "win64" fn WinHttpOpen(
    _ua: *const u16,
    _access: u32,
    _proxy: *const u16,
    _bypass: *const u16,
    _flags: u32,
) -> *mut c_void {
    set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    null_mut()
}
pub extern "win64" fn WinHttpConnect(
    _session: *mut c_void,
    _server: *const u16,
    _port: u16,
    _res: u32,
) -> *mut c_void {
    set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    null_mut()
}
pub extern "win64" fn WinHttpCloseHandle(_h: *mut c_void) -> i32 { 1 }
pub extern "win64" fn WinHttpOpenRequest(
    _conn: *mut c_void,
    _verb: *const u16,
    _obj: *const u16,
    _ver: *const u16,
    _ref: *const u16,
    _accept: *const *const u16,
    _flags: u32,
) -> *mut c_void {
    set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    null_mut()
}
pub extern "win64" fn WinHttpSendRequest(
    _req: *mut c_void,
    _hdrs: *const u16,
    _hdrs_len: u32,
    _opt: *mut c_void,
    _opt_len: u32,
    _total_len: u32,
    _ctx: usize,
) -> i32 {
    set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    0
}
pub extern "win64" fn WinHttpReceiveResponse(_req: *mut c_void, _res: *mut c_void) -> i32 {
    set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    0
}
pub extern "win64" fn WinHttpReadData(
    _req: *mut c_void,
    _buf: *mut c_void,
    _to_read: u32,
    read_out: *mut u32,
) -> i32 {
    if !read_out.is_null() { unsafe { read_out.write(0) }; }
    0
}
pub extern "win64" fn WinHttpWriteData(
    _req: *mut c_void,
    _buf: *const c_void,
    _to_write: u32,
    written_out: *mut u32,
) -> i32 {
    if !written_out.is_null() { unsafe { written_out.write(0) }; }
    0
}
pub extern "win64" fn WinHttpQueryDataAvailable(_req: *mut c_void, avail: *mut u32) -> i32 {
    if !avail.is_null() { unsafe { avail.write(0) }; }
    0
}
pub extern "win64" fn WinHttpQueryHeaders(
    _req: *mut c_void,
    _info: u32,
    _name: *const u16,
    _buf: *mut c_void,
    _len: *mut u32,
    _idx: *mut u32,
) -> i32 {
    0
}
pub extern "win64" fn WinHttpQueryOption(
    _h: *mut c_void,
    _opt: u32,
    _buf: *mut c_void,
    _len: *mut u32,
) -> i32 {
    0
}
pub extern "win64" fn WinHttpSetOption(
    _h: *mut c_void,
    _opt: u32,
    _buf: *const c_void,
    _len: u32,
) -> i32 {
    1
}
pub extern "win64" fn WinHttpAddRequestHeaders(
    _req: *mut c_void,
    _hdrs: *const u16,
    _len: u32,
    _mods: u32,
) -> i32 {
    1
}
pub extern "win64" fn WinHttpSetTimeouts(
    _h: *mut c_void,
    _res: i32,
    _conn: i32,
    _send: i32,
    _recv: i32,
) -> i32 {
    1
}
pub extern "win64" fn WinHttpSetStatusCallback(
    _h: *mut c_void,
    _cb: usize,
    _flags: u32,
    _res: usize,
) -> usize {
    0
}
pub extern "win64" fn WinHttpCrackUrl(
    url: *const u16,
    _len: u32,
    _flags: u32,
    comp: *mut u8,
) -> i32 {
    if url.is_null() || comp.is_null() {
        return 0;
    }
    0
}

fn ord(name: &'static str, f: usize) -> HleExport {
    HleExport { name, address: f }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "net",
        dlls: &["ws2_32.dll", "winhttp.dll"],
        exports: vec![
            // WS2_32 named
            hle_export!(WSAStartup),
            hle_export!(WSACleanup),
            hle_export!(WSAGetLastError),
            hle_export!(WSASetLastError),
            hle_export!(accept),
            hle_export!(bind),
            hle_export!(closesocket),
            hle_export!(connect),
            hle_export!(getsockname),
            hle_export!(getsockopt),
            hle_export!(htonl),
            hle_export!(htons),
            hle_export!(ntohl),
            hle_export!(ntohs),
            hle_export!(ioctlsocket),
            hle_export!(inet_addr),
            hle_export!(inet_ntoa),
            hle_export!(listen),
            hle_export!(recv),
            hle_export!(recvfrom),
            hle_export!(select),
            hle_export!(send),
            hle_export!(sendto),
            hle_export!(setsockopt),
            hle_export!(shutdown),
            hle_export!(socket),
            hle_export!(gethostbyname),
            hle_export!(gethostname),
            hle_export!(__WSAFDIsSet),
            hle_export!(getaddrinfo),
            hle_export!(freeaddrinfo),
            // WS2_32 standard ordinals (#1..#151)
            ord("#1", accept as *const () as usize),
            ord("#2", bind as *const () as usize),
            ord("#3", closesocket as *const () as usize),
            ord("#4", connect as *const () as usize),
            ord("#6", getsockname as *const () as usize),
            ord("#7", getsockopt as *const () as usize),
            ord("#8", htonl as *const () as usize),
            ord("#9", htons as *const () as usize),
            ord("#10", ioctlsocket as *const () as usize),
            ord("#11", inet_addr as *const () as usize),
            ord("#12", inet_ntoa as *const () as usize),
            ord("#13", listen as *const () as usize),
            ord("#14", ntohl as *const () as usize),
            ord("#15", ntohs as *const () as usize),
            ord("#16", recv as *const () as usize),
            ord("#17", recvfrom as *const () as usize),
            ord("#18", select as *const () as usize),
            ord("#19", send as *const () as usize),
            ord("#20", sendto as *const () as usize),
            ord("#21", setsockopt as *const () as usize),
            ord("#22", shutdown as *const () as usize),
            ord("#23", socket as *const () as usize),
            ord("#52", gethostbyname as *const () as usize),
            ord("#57", gethostname as *const () as usize),
            ord("#111", WSAGetLastError as *const () as usize),
            ord("#112", WSASetLastError as *const () as usize),
            ord("#115", WSAStartup as *const () as usize),
            ord("#116", WSACleanup as *const () as usize),
            ord("#151", __WSAFDIsSet as *const () as usize),
            // WINHTTP
            hle_export!(WinHttpOpen),
            hle_export!(WinHttpConnect),
            hle_export!(WinHttpCloseHandle),
            hle_export!(WinHttpOpenRequest),
            hle_export!(WinHttpSendRequest),
            hle_export!(WinHttpReceiveResponse),
            hle_export!(WinHttpReadData),
            hle_export!(WinHttpWriteData),
            hle_export!(WinHttpQueryDataAvailable),
            hle_export!(WinHttpQueryHeaders),
            hle_export!(WinHttpQueryOption),
            hle_export!(WinHttpSetOption),
            hle_export!(WinHttpAddRequestHeaders),
            hle_export!(WinHttpSetTimeouts),
            hle_export!(WinHttpSetStatusCallback),
            hle_export!(WinHttpCrackUrl),
        ],
    }
}
