//! Native Linux process lifecycle & relaunch support (replaces Win32 window/handle relaunch).
#![allow(non_snake_case)]

use std::ffi::c_void;

use crate::{HleModule, hle_export};

/// On native Linux, waits briefly if a relaunched predecessor PID was passed in
/// `VICTORY_PREVIOUS_PID`.
pub fn wait_for_previous() {
    if let Ok(pid_str) = std::env::var("VICTORY_PREVIOUS_PID")
        && let Ok(pid) = pid_str.trim().parse::<libc::pid_t>()
        && pid > 0
    {
        for _ in 0..300 {
            // SAFETY: kill(pid, 0) checks process existence without sending a signal.
            if unsafe { libc::kill(pid, 0) } != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
}

pub(crate) fn end_title(reason: &str, after: Box<dyn FnOnce() + Send>) {
    victory_gpu::pipeline::save_pipeline_cache();
    tracing::info!(reason, "ending title on native Linux");
    after();
    std::process::exit(0);
}

pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    if let Ok(exe) = std::env::current_exe() {
        let _ = std::process::Command::new(exe)
            .args(args)
            .env("VICTORY_PREVIOUS_PID", std::process::id().to_string())
            .spawn();
    }
}

pub extern "win64" fn XLaunchNewGame(
    _exe_path: *const i8,
    _args: *const i8,
    _user: *mut c_void,
) -> i32 {
    victory_gpu::pipeline::save_pipeline_cache();
    tracing::info!("XLaunchNewGame called on native Linux; saving Vulkan pipeline cache and exiting");
    std::process::exit(0);
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &["xgameruntime.dll"],
        exports: vec![hle_export!(XLaunchNewGame)],
    }
}
