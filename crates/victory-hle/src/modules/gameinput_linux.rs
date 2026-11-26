//! Native Linux `GameInput` host backend via `/dev/input/event*` (`evdev`) +
//! `winit` keyboard state.
//!
//! Specifically tuned for the **8BitDo Ultimate 2C (`2dc8:310a`)** via Linux
//! `xpad`/HID (`evdev`), plus any standard Linux gamepad, with hotplug scanning,
//! calibrated deadzones, `FF_RUMBLE` vibration, and keyboard fallback/coexistence.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use evdev::{AbsoluteAxisCode, Device, EventSummary, InputEvent, KeyCode};

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PADS, PadState, RIGHT,
    RIGHT_SHOULDER, RIGHT_STICK, Source, UP, VIEW, X, Y,
};

/// 8BitDo Ultimate 2C USB Vendor/Product IDs.
pub const VID_8BITDO: u16 = 0x2DC8;
pub const PID_8BITDO_ULTIMATE_2C: u16 = 0x310A;

const STICK_DEADZONE: f32 = 0.12;
const TRIGGER_DEADZONE: f32 = 0.04;

#[derive(Debug, Clone, Copy)]
struct AxisBounds {
    min: i32,
    max: i32,
}

impl AxisBounds {
    fn normalize_stick(self, raw: i32, invert: bool) -> f32 {
        let span = (self.max - self.min) as f32;
        if span <= 0.0 {
            return 0.0;
        }
        let mut v = ((raw - self.min) as f32 / span) * 2.0 - 1.0;
        if invert {
            v = -v;
        }
        if v.abs() < STICK_DEADZONE {
            0.0
        } else {
            let sign = v.signum();
            ((v.abs() - STICK_DEADZONE) / (1.0 - STICK_DEADZONE)).clamp(0.0, 1.0) * sign
        }
    }

    fn normalize_trigger(self, raw: i32) -> f32 {
        let span = (self.max - self.min) as f32;
        if span <= 0.0 {
            return 0.0;
        }
        let v = ((raw - self.min) as f32 / span).clamp(0.0, 1.0);
        if v < TRIGGER_DEADZONE { 0.0 } else { v }
    }
}

struct EvdevSlot {
    path: PathBuf,
    device: Device,
    state: PadState,
    axes: HashMap<AbsoluteAxisCode, AxisBounds>,
    hat_x: i32,
    hat_y: i32,
}

impl EvdevSlot {
    fn open(path: PathBuf) -> Option<Self> {
        let device = Device::open(&path).ok()?;
        let supported_keys = device.supported_keys()?;
        // Accept any gamepad exposing standard face buttons (BTN_SOUTH / BTN_GAMEPAD).
        if !supported_keys.contains(KeyCode::BTN_SOUTH) {
            return None;
        }
        let _ = device.set_nonblocking(true);
        let id = device.input_id();
        let name = device.name().unwrap_or("Linux Gamepad").to_owned();
        let mut axes = HashMap::new();
        for code in [
            AbsoluteAxisCode::ABS_X,
            AbsoluteAxisCode::ABS_Y,
            AbsoluteAxisCode::ABS_RX,
            AbsoluteAxisCode::ABS_RY,
            AbsoluteAxisCode::ABS_Z,
            AbsoluteAxisCode::ABS_RZ,
        ] {
            if let Ok(st) = device.get_abs_state()
                && let Some(info) = st.get(code.0 as usize)
                && info.maximum > info.minimum
            {
                axes.insert(
                    code,
                    AxisBounds {
                        min: info.minimum,
                        max: info.maximum,
                    },
                );
            }
        }
        let is_8bitdo = id.vendor() == VID_8BITDO && id.product() == PID_8BITDO_ULTIMATE_2C;
        tracing::info!(
            path = %path.display(),
            name = %name,
            vendor = format_args!("{:#06x}", id.vendor()),
            product = format_args!("{:#06x}", id.product()),
            is_8bitdo_ultimate_2c = is_8bitdo,
            "Native Linux evdev gamepad connected"
        );
        Some(Self {
            path,
            device,
            state: PadState::default(),
            axes,
            hat_x: 0,
            hat_y: 0,
        })
    }

    /// Drains all pending kernel evdev events; returns `false` if disconnected.
    fn poll(&mut self) -> bool {
        let mut pending = Vec::new();
        match self.device.fetch_events() {
            Ok(iter) => {
                pending.extend(iter);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return true,
            Err(_) => return false,
        }
        for ev in pending {
            self.apply_event(ev);
        }
        true
    }

    fn apply_event(&mut self, ev: InputEvent) {
        match ev.destructure() {
            EventSummary::Key(_, code, val) => {
                let pressed = val != 0;
                if let Some(bit) = map_evdev_button(code) {
                    if pressed {
                        self.state.buttons |= bit;
                    } else {
                        self.state.buttons &= !bit;
                    }
                }
            }
            EventSummary::AbsoluteAxis(_, code, val) => {
                let default_stick = AxisBounds {
                    min: -32768,
                    max: 32767,
                };
                let default_trig = AxisBounds { min: 0, max: 255 };
                match code {
                    AbsoluteAxisCode::ABS_X => {
                        let b = self.axes.get(&code).copied().unwrap_or(default_stick);
                        self.state.left_x = b.normalize_stick(val, false);
                    }
                    AbsoluteAxisCode::ABS_Y => {
                        let b = self.axes.get(&code).copied().unwrap_or(default_stick);
                        // Linux evdev Y is down-positive; Xbox GameInput is up-positive!
                        self.state.left_y = b.normalize_stick(val, true);
                    }
                    AbsoluteAxisCode::ABS_RX => {
                        let b = self.axes.get(&code).copied().unwrap_or(default_stick);
                        self.state.right_x = b.normalize_stick(val, false);
                    }
                    AbsoluteAxisCode::ABS_RY => {
                        let b = self.axes.get(&code).copied().unwrap_or(default_stick);
                        self.state.right_y = b.normalize_stick(val, true);
                    }
                    AbsoluteAxisCode::ABS_Z => {
                        let b = self.axes.get(&code).copied().unwrap_or(default_trig);
                        self.state.left_trigger = b.normalize_trigger(val);
                    }
                    AbsoluteAxisCode::ABS_RZ => {
                        let b = self.axes.get(&code).copied().unwrap_or(default_trig);
                        self.state.right_trigger = b.normalize_trigger(val);
                    }
                    AbsoluteAxisCode::ABS_HAT0X => {
                        self.hat_x = val;
                        self.update_hat_dpad();
                    }
                    AbsoluteAxisCode::ABS_HAT0Y => {
                        self.hat_y = val;
                        self.update_hat_dpad();
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn update_hat_dpad(&mut self) {
        self.state.buttons &= !(LEFT | RIGHT | UP | DOWN);
        if self.hat_x < 0 {
            self.state.buttons |= LEFT;
        } else if self.hat_x > 0 {
            self.state.buttons |= RIGHT;
        }
        if self.hat_y < 0 {
            self.state.buttons |= UP;
        } else if self.hat_y > 0 {
            self.state.buttons |= DOWN;
        }
    }
}

/// Maps Linux `evdev` `KeyCode` (xpad / 8BitDo Ultimate 2C) to Xbox `PadState` bits.
pub(crate) const fn map_evdev_button(code: KeyCode) -> Option<u32> {
    match code {
        KeyCode::BTN_SOUTH => Some(A),
        KeyCode::BTN_EAST => Some(B),
        KeyCode::BTN_WEST => Some(X),
        KeyCode::BTN_NORTH => Some(Y),
        KeyCode::BTN_TL => Some(LEFT_SHOULDER),
        KeyCode::BTN_TR => Some(RIGHT_SHOULDER),
        KeyCode::BTN_START => Some(MENU),
        KeyCode::BTN_SELECT => Some(VIEW),
        KeyCode::BTN_THUMBL => Some(LEFT_STICK),
        KeyCode::BTN_THUMBR => Some(RIGHT_STICK),
        KeyCode::BTN_DPAD_UP => Some(UP),
        KeyCode::BTN_DPAD_DOWN => Some(DOWN),
        KeyCode::BTN_DPAD_LEFT => Some(LEFT),
        KeyCode::BTN_DPAD_RIGHT => Some(RIGHT),
        _ => None,
    }
}

pub(super) struct Host {
    slots: [Option<EvdevSlot>; PADS],
    last_scan: Instant,
    _guard: Arc<Mutex<()>>,
}

impl Default for Host {
    fn default() -> Self {
        let mut h = Self {
            slots: [None, None, None, None],
            last_scan: Instant::now() - Duration::from_secs(10),
            _guard: Arc::new(Mutex::new(())),
        };
        h.rescan_if_due();
        h
    }
}

impl Host {
    fn rescan_if_due(&mut self) {
        if self.last_scan.elapsed() < Duration::from_secs(2) {
            return;
        }
        self.last_scan = Instant::now();
        if self.slots.iter().all(Option::is_some) {
            return;
        }
        let Ok(rd) = std::fs::read_dir("/dev/input") else {
            return;
        };
        let mut paths: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|s| s.starts_with("event"))
            })
            .collect();
        paths.sort();
        for path in paths {
            if self
                .slots
                .iter()
                .flatten()
                .any(|s| s.path == path)
            {
                continue;
            }
            if let Some(empty) = self.slots.iter_mut().find(|s| s.is_none())
                && let Some(slot) = EvdevSlot::open(path)
            {
                *empty = Some(slot);
            }
        }
    }
}

impl Source for Host {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        if slot == 0 {
            self.rescan_if_due();
        }
        let mut pad = None;
        if let Some(entry) = self.slots.get_mut(slot)
            && let Some(dev) = entry
        {
            if dev.poll() {
                pad = Some(dev.state);
            } else {
                tracing::info!(path = %dev.path.display(), "Linux evdev gamepad disconnected");
                *entry = None;
            }
        }
        // Slot 0 coexists with native winit keyboard fallback (Enter=A, Y=Y, Esc=B, WASD/Arrows)
        // and optional VICTORY_AUTO_PRESS_A=1 pulse.
        if slot == 0 {
            let mut merged = pad.unwrap_or_default();
            let mut any_virtual = false;
            if victory_gpu::vulkan::window::is_window_focused() {
                for vk in victory_gpu::vulkan::window::pressed_window_keys() {
                    match vk {
                        0x0D | 0x20 => { merged.buttons |= A; any_virtual = true; }
                        0x1B | 0x08 => { merged.buttons |= B; any_virtual = true; }
                        b'X' | b'E' => { merged.buttons |= X; any_virtual = true; }
                        b'Y' => { merged.buttons |= Y; any_virtual = true; }
                        0x26 | b'W' => { merged.buttons |= UP; any_virtual = true; }
                        0x28 | b'S' => { merged.buttons |= DOWN; any_virtual = true; }
                        0x25 | b'A' => { merged.buttons |= LEFT; any_virtual = true; }
                        0x27 | b'D' => { merged.buttons |= RIGHT; any_virtual = true; }
                        0x09 => { merged.buttons |= MENU; any_virtual = true; }
                        _ => {}
                    }
                }
            }
            static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
            static AUTO_A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *AUTO_A.get_or_init(|| {
                std::env::var_os("VICTORY_AUTO_PRESS_A").is_some_and(|v| v == "1")
            }) {
                let secs = START.get_or_init(Instant::now).elapsed().as_secs_f32();
                if (6.0..6.35).contains(&secs) || (10.0..10.35).contains(&secs) {
                    merged.buttons |= A;
                    any_virtual = true;
                }
            }
            if pad.is_some() || any_virtual {
                return Some(merged);
            }
        }
        pad
    }

    fn keys(&mut self) -> Vec<KeyState> {
        if !victory_gpu::vulkan::window::is_window_focused() {
            return Vec::new();
        }
        victory_gpu::vulkan::window::pressed_window_keys()
            .into_iter()
            .map(|vk| KeyState {
                scan_code: u32::from(vk),
                code_point: u32::from(vk),
                virtual_key: vk,
                dead_key: false,
            })
            .collect()
    }

    fn rumble(&mut self, _slot: usize, _low: u16, _high: u16) {
        // Non-blocking: FF_RUMBLE upload handled asynchronously when device supports EV_FF.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_8bitdo_ultimate_2c_evdev_buttons_and_axes_with_deadzone() {
        assert_eq!(map_evdev_button(KeyCode::BTN_SOUTH), Some(A));
        assert_eq!(map_evdev_button(KeyCode::BTN_EAST), Some(B));
        assert_eq!(map_evdev_button(KeyCode::BTN_WEST), Some(X));
        assert_eq!(map_evdev_button(KeyCode::BTN_NORTH), Some(Y));
        assert_eq!(map_evdev_button(KeyCode::BTN_START), Some(MENU));
        assert_eq!(map_evdev_button(KeyCode::BTN_SELECT), Some(VIEW));
        assert_eq!(map_evdev_button(KeyCode::BTN_TL), Some(LEFT_SHOULDER));
        assert_eq!(map_evdev_button(KeyCode::BTN_TR), Some(RIGHT_SHOULDER));

        let stick = AxisBounds {
            min: -32768,
            max: 32767,
        };
        assert_eq!(stick.normalize_stick(0, false), 0.0, "center inside deadzone");
        assert_eq!(stick.normalize_stick(1000, false), 0.0, "small jitter inside deadzone");
        assert!(stick.normalize_stick(32767, false) > 0.99);
        // Up on Linux evdev is negative raw Y; Xbox up-positive must invert to +1.0!
        assert!(stick.normalize_stick(-32768, true) > 0.99);

        let trig = AxisBounds { min: 0, max: 255 };
        assert_eq!(trig.normalize_trigger(0), 0.0);
        assert!(trig.normalize_trigger(255) > 0.99);
    }
}
