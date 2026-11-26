//! Native Linux PipeWire / PulseAudio / ALSA audio sink (`cpal`) with real-time
//! non-blocking silent clock fallback so audio-driven cutscenes never stall even headless.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

pub struct LinuxAudioSink {
    ring: Arc<Mutex<VecDeque<f32>>>,
    _stream: Option<cpal::Stream>,
    pub sample_rate: u32,
    pub channels: u16,
    pub backend_name: String,
}

// SAFETY: `cpal::Stream` is kept alive inside a process-wide OnceLock (never sent across threads after init).
unsafe impl Send for LinuxAudioSink {}
unsafe impl Sync for LinuxAudioSink {}

static SINK: OnceLock<LinuxAudioSink> = OnceLock::new();

fn device_label(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_owned())
        .unwrap_or_default()
}

fn select_linux_output_devices(host: &cpal::Host) -> Vec<(String, cpal::Device)> {
    let mut ranked: Vec<(u8, String, cpal::Device)> = Vec::new();
    if let Ok(devs) = host.output_devices() {
        for dev in devs {
            let name = device_label(&dev);
            let lower = name.to_ascii_lowercase();
            // Explicitly prefer PipeWire and PulseAudio virtual PCMs over raw ALSA/dmix
            // devices that conflict with PipeWire on Arch Linux (`pcm_dmix_open` errors).
            let prio = if lower == "pipewire" {
                0
            } else if lower == "pulse" {
                1
            } else if lower.contains("pipewire") {
                2
            } else if lower.contains("pulse") {
                3
            } else if lower == "default" {
                4
            } else {
                continue;
            };
            ranked.push((prio, name, dev));
        }
    }
    ranked.sort_by_key(|(p, _, _)| *p);
    let mut out: Vec<(String, cpal::Device)> = ranked
        .into_iter()
        .map(|(_, name, dev)| (name, dev))
        .collect();
    if out.is_empty()
        && let Some(def) = host.default_output_device()
    {
        let name = device_label(&def);
        out.push((if name.is_empty() { "default".into() } else { name }, def));
    }
    out
}

fn pick_f32_config(device: &cpal::Device) -> Option<cpal::StreamConfig> {
    if let Ok(ranges) = device.supported_output_configs() {
        let mut best: Option<(u8, cpal::StreamConfig)> = None;
        for range in ranges {
            if range.sample_format() != cpal::SampleFormat::F32 {
                continue;
            }
            let ch = range.channels();
            if ch < 2 {
                continue;
            }
            let min_r = range.min_sample_rate();
            let max_r = range.max_sample_rate();
            let rate = if (min_r..=max_r).contains(&48_000) {
                48_000
            } else {
                max_r.min(48_000).max(min_r)
            };
            let cfg: cpal::StreamConfig = range.with_sample_rate(rate).into();
            let score = if ch == 2 && rate == 48_000 {
                0
            } else if ch == 2 {
                1
            } else {
                2
            };
            if best.as_ref().is_none_or(|(s, _)| score < *s) {
                best = Some((score, cfg));
            }
        }
        if let Some((_, cfg)) = best {
            return Some(cfg);
        }
    }
    device.default_output_config().ok().map(Into::into)
}

impl LinuxAudioSink {
    pub fn open() -> Self {
        let ring = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(48_000 * 2)));
        let host = cpal::default_host();
        for (dev_name, device) in select_linux_output_devices(&host) {
            let Some(stream_cfg) = pick_f32_config(&device) else {
                continue;
            };
            let sample_rate = stream_cfg.sample_rate;
            let channels = stream_cfg.channels;
            let ch_usize = usize::from(channels.max(1));
            let ring_cb = ring.clone();
            let stream_res = device.build_output_stream(
                stream_cfg,
                move |data: &mut [f32], _| {
                    if let Ok(mut q) = ring_cb.try_lock() {
                        if ch_usize == 2 {
                            for sample in data.iter_mut() {
                                *sample = q.pop_front().unwrap_or(0.0);
                            }
                        } else {
                            for frame in data.chunks_mut(ch_usize) {
                                let l = q.pop_front().unwrap_or(0.0);
                                let r = q.pop_front().unwrap_or(l);
                                frame.fill(0.0);
                                frame[0] = l;
                                if ch_usize > 1 {
                                    frame[1] = r;
                                }
                            }
                        }
                    } else {
                        data.fill(0.0);
                    }
                },
                |err| tracing::debug!(%err, "cpal audio stream callback error"),
                None,
            );
            if let Ok(stream) = stream_res
                && stream.play().is_ok()
            {
                let name = format!("{dev_name} ({sample_rate}Hz {channels}ch)");
                tracing::info!(backend = %name, "native Linux audio sink active");
                return Self {
                    ring,
                    _stream: Some(stream),
                    sample_rate,
                    channels,
                    backend_name: name,
                };
            }
        }
        tracing::info!("native Linux audio sink using non-blocking silent clock fallback");
        Self {
            ring,
            _stream: None,
            sample_rate: 48_000,
            channels: 2,
            backend_name: "silent-clock-fallback".into(),
        }
    }

    pub fn push_pcm_f32(&self, samples: &[f32]) {
        let mut q = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        const MAX_BUFFERED: usize = 48_000 * 4;
        if q.len() + samples.len() > MAX_BUFFERED {
            let cur_len = q.len();
            let drop_n = (cur_len + samples.len() - MAX_BUFFERED).min(cur_len);
            q.drain(..drop_n);
        }
        q.extend(samples.iter().copied());
    }
}

pub fn sink() -> &'static LinuxAudioSink {
    SINK.get_or_init(LinuxAudioSink::open)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_audio_sink_opens_cleanly_without_panicking() {
        let s = sink();
        assert!(s.sample_rate >= 8_000);
        assert!(s.channels >= 1);
        s.push_pcm_f32(&[0.0; 960]);
    }
}
