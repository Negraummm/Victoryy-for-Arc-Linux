//! Native Linux PipeWire / ALSA audio sink (`cpal`) with real-time non-blocking
//! silent clock fallback so audio-driven cutscenes never stall even headless.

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

impl LinuxAudioSink {
    pub fn open() -> Self {
        let ring = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(48_000 * 2)));
        let host = cpal::default_host();
        if let Some(device) = host.default_output_device()
            && let Ok(config) = device.default_output_config()
        {
            let stream_cfg: cpal::StreamConfig = config.into();
            let sample_rate = stream_cfg.sample_rate;
            let channels = stream_cfg.channels;
            let ring_cb = ring.clone();
            let stream_res = device.build_output_stream(
                stream_cfg,
                move |data: &mut [f32], _| {
                    if let Ok(mut q) = ring_cb.try_lock() {
                        for sample in data.iter_mut() {
                            *sample = q.pop_front().unwrap_or(0.0);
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
                let name = format!("PipeWire/ALSA ({sample_rate}Hz {channels}ch)");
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
