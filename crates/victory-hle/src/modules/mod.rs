//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `victory census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

#[cfg(any(windows, target_os = "linux"))]
pub mod apu;
pub mod audio;
pub mod d3d12x;
pub mod display;
pub mod dsp;
#[cfg(any(windows, target_os = "linux"))]
pub mod dstorage;
#[cfg(windows)]
pub mod files;
#[cfg(target_os = "linux")]
#[path = "files_linux.rs"]
pub mod files;
pub mod gameinput;
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(target_os = "linux")]
#[path = "lifecycle_linux.rs"]
pub mod lifecycle;
#[cfg(any(windows, target_os = "linux"))]
pub mod media;
#[cfg(windows)]
pub mod net;
#[cfg(target_os = "linux")]
#[path = "net_linux.rs"]
pub mod net;
pub mod speech;
pub mod storage;
#[cfg(target_os = "linux")]
pub mod ucrt_linux;
#[cfg(target_os = "linux")]
pub mod wasapi_linux;
#[cfg(target_os = "linux")]
pub mod win32_linux;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(windows)]
pub mod xmem;
#[cfg(target_os = "linux")]
#[path = "xmem_linux.rs"]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

pub(crate) fn all() -> Vec<HleModule> {
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
    ];
    #[cfg(any(windows, target_os = "linux"))]
    all.push(apu::module());
    #[cfg(any(windows, target_os = "linux"))]
    all.push(media::module());
    #[cfg(any(windows, target_os = "linux"))]
    all.push(dstorage::module());
    #[cfg(any(windows, target_os = "linux"))]
    all.push(files::module());
    #[cfg(any(windows, target_os = "linux"))]
    all.push(lifecycle::module());
    #[cfg(any(windows, target_os = "linux"))]
    all.push(net::module());
    #[cfg(any(windows, target_os = "linux"))]
    all.push(xmem::module());
    #[cfg(windows)]
    all.push(xsystem::module());
    all
}
