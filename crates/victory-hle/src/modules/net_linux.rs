//! Native Linux offline network shim (`ws2_32.dll` / `winhttp.dll`):
//! keeps off-machine telemetry / Breakpad blocked cleanly (matching `net.rs`).
#![allow(non_snake_case)]

use std::ffi::c_void;

use crate::{HleModule, hle_export};
use victory_loader::linux_teb::set_last_error;

const WSAECONNREFUSED: i32 = 10061;
const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;

pub extern "win64" fn WSAStartup(_ver: u16, data: *mut u8) -> i32 {
    if !data.is_null() {
        unsafe { std::ptr::write_bytes(data, 0, 408) };
    }
    0
}
pub extern "win64" fn WSACleanup() -> i32 {
    0
}
pub extern "win64" fn WSAGetLastError() -> i32 {
    victory_loader::linux_teb::get_last_error() as i32
}
pub extern "win64" fn WSASetLastError(err: i32) {
    set_last_error(err as u32);
}
pub extern "win64" fn connect(_sock: usize, _addr: *const c_void, _len: i32) -> i32 {
    set_last_error(WSAECONNREFUSED as u32);
    -1
}
pub extern "win64" fn WinHttpOpen(
    _ua: *const u16,
    _access: u32,
    _proxy: *const u16,
    _bypass: *const u16,
    _flags: u32,
) -> *mut c_void {
    set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    std::ptr::null_mut()
}
pub extern "win64" fn WinHttpConnect(
    _session: *mut c_void,
    _server: *const u16,
    _port: u16,
    _res: u32,
) -> *mut c_void {
    set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    std::ptr::null_mut()
}
pub extern "win64" fn WinHttpCloseHandle(_h: *mut c_void) -> i32 {
    1
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "net",
        dlls: &["ws2_32.dll", "winhttp.dll"],
        exports: vec![
            hle_export!(WSAStartup),
            hle_export!(WSACleanup),
            hle_export!(WSAGetLastError),
            hle_export!(WSASetLastError),
            hle_export!(connect),
            hle_export!(WinHttpOpen),
            hle_export!(WinHttpConnect),
            hle_export!(WinHttpCloseHandle),
        ],
    }
}
