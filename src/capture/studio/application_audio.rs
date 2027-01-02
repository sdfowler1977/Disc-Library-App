// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Process audio arrives in device-sized callbacks. The video presentation
//! clock defines the number of stereo frames on *every* bus for each tick.
//! Keep a callback remainder across ticks, and advance silent inputs too.
use crate::per_app_audio::AppStream;
use crate::screen_capture::analysis::AudioChunk;
use crate::screen_capture::frame::R;
use disc_library::studio_audio_mixer::{
    compute_group_sync_delays, ApplicationInput, Block, BusSettings, Mixer, Route,
    SourceBalanceSyncConfig, TrackSettings,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Default)]
struct ClockedInput {
    pending: VecDeque<f32>,
    room: Option<disc_library::audio_dereverberation::Processor>,
}

impl ClockedInput {
    fn block(&mut self, incoming: Vec<f32>, len: usize, channel: &Channel,
        control: &crate::dereverberation::Control) -> R<Block> {
        if incoming.len() % 2 != 0 || !incoming.iter().all(|s| s.is_finite()) {
            return Err("Application audio must be finite interleaved stereo".into());
        }
        // A faster device must never build a recording-length backlog. Keep
        // only the current interval and one callback's worth of carry.
        let keep = len.max(incoming.len());
        self.pending
            .try_reserve(incoming.len())
            .map_err(|e| e.to_string())?;
        self.pending.extend(incoming);
        self.pending
            .drain(..self.pending.len().saturating_sub(len.saturating_add(keep)));
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|e| e.to_string())?;
        out.extend(self.pending.drain(..len.min(self.pending.len())));
        out.resize(len, 0.0);
        // Process aligned callbacks before routing. The microphone also
        // travels through this desk whenever application capture is enabled.
        let track = format!("track:{}", channel.id);
        let source = if channel.id == 2 { "mic".to_owned() } else { format!("app_audio:{}",channel.label) };
        let settings = crate::dereverberation::source_settings(control, &[&source, &track]);
        if settings.is_some() {
            let mut samples: Vec<_> = out.iter().copied().map(f64::from).collect();
            crate::dereverberation::filter_source(&mut self.room, settings, 48_000, 2, &mut samples)?;
            for (sample, value) in out.iter_mut().zip(samples) {
                *sample = value as f32;
            }
        } else {
            self.room = None;
        }
        Block::new(2, out).map_err(|e| e.to_string())
    }
}

pub(crate) struct ApplicationSources {
    streams: Vec<AppStream>,
    alignment: Vec<ClockedInput>,
    last_ms: Option<u64>,
    pub desk: ApplicationDesk,
    pub dereverberation: crate::dereverberation::Control,
}

impl ApplicationSources {
    pub fn open(
        inputs: &[ApplicationInput],
        mic: bool,
        stream_track: u64,
        vod: Option<u64>,
    ) -> R<Self> {
        let desk = ApplicationDesk::new(inputs, mic, stream_track, vod)?;
        let mut streams = Vec::new();
        for input in inputs {
            let mut target = input.target();
            // Studio's ApplicationDesk mixes 48 kHz stereo blocks. Request that
            // exact stream format so multichannel or high-rate sources adapt cleanly.
            target["sample_rate"] = serde_json::json!(48_000);
            target["channels"] = serde_json::json!(2);
            streams.push(
                AppStream::open(&target).map_err(|e| format!("{}: {e}", input.label))?,
            );
        }
        Ok(Self {
            streams,
            alignment: (0..desk.channels.len())
                .map(|_| ClockedInput::default())
                .collect(),
            last_ms: None,
            desk,
            dereverberation: Default::default(),
        })
    }

    pub fn read(
        &mut self,
        pts_ms: u64,
        mic: Option<AudioChunk>,
        faders: &BTreeMap<u64, (bool, f64)>,
        solo: &BTreeSet<u64>,
        filter: impl FnMut(u64, &str, &mut Block) -> R<()>,
    ) -> R<Option<ApplicationFrame>> {
        self.read_with_balance(pts_ms, mic, faders, solo, &BTreeMap::new(), filter)
    }

    pub fn read_with_balance(
        &mut self,
        pts_ms: u64,
        mic: Option<AudioChunk>,
        faders: &BTreeMap<u64, (bool, f64)>,
        solo: &BTreeSet<u64>,
        balance: &BTreeMap<u64, SourceBalanceSyncConfig>,
        mut filter: impl FnMut(u64, &str, &mut Block) -> R<()>,
    ) -> R<Option<ApplicationFrame>> {
        let previous = self.last_ms.replace(pts_ms);
        let elapsed = pts_ms.saturating_sub(previous.unwrap_or(pts_ms));
        let len = usize::try_from(elapsed)
            .ok()
            .and_then(|n| n.checked_mul(96))
            .ok_or("Studio audio clock overflow")?;
        // Account for alignment, sources, planar f64 DSP buffers, all routed
        // outputs and the interleaved recording copies before allocating.
        let n = self.alignment.len() as u64;
        let bytes = (len as u64)
            .saturating_mul(n.saturating_add(3))
            .saturating_mul(48);
        let policy = disc_library::memory_budget::shared_policy();
        if !policy.mode.is_yolo() && bytes > policy.system_ceiling() {
            return Err("Studio audio block exceeds the available memory budget".into());
        }
        let mut blocks = Vec::with_capacity(self.alignment.len());
        if self.desk.mic && previous.is_some() {
            let samples = mic.map_or_else(Vec::new, |chunk| {
                chunk
                    .samples
                    .into_iter()
                    .map(|x| f32::from(x) / 32768.0)
                    .collect()
            });
            blocks.push(self.alignment[0].block(samples, len, &self.desk.channels[0], &self.dereverberation)?);
        }
        for (i, stream) in self.streams.iter_mut().enumerate() {
            let index = i + usize::from(self.desk.mic);
            let samples = stream
                .read()
                .map_err(|e| format!("{}: {e}", self.desk.channels[index].label))?;
            // Drop pre-roll while the recorder and network sinks were opening.
            if previous.is_some() {
                blocks.push(self.alignment[index].block(samples, len,
                    &self.desk.channels[index], &self.dereverberation)?);
            }
        }
        if len == 0 {
            return Ok(None);
        }
        for (channel, block) in self.desk.channels.iter().zip(&mut blocks) {
            filter(channel.id, &channel.label, block)?;
        }
        self.desk
            .mix_with_balance(&blocks, faders, solo, balance)
            .map(Some)
    }
}

struct Channel {
    id: u64,
    label: String,
    isolated: bool,
    stream: bool,
    default_balance: SourceBalanceSyncConfig,
}

pub(crate) struct ApplicationDesk {
    mixer: Mixer,
    channels: Vec<Channel>,
    pub mic: bool,
    pub app_count: usize,
    pub vod_enabled: bool,
}

pub(crate) struct ApplicationFrame {
    pub program: Block,
    pub stream: Block,
    pub vod: Option<Block>,
    /// Monitor each post-fader channel independently, including muted ones.
    pub channels: Vec<(u64, Block)>,
    pub app_count: usize,
    pub base_sync_offset_ms: f64,
}

impl ApplicationDesk {
    pub fn new(
        inputs: &[ApplicationInput],
        mic: bool,
        stream_track: u64,
        vod: Option<u64>,
    ) -> R<Self> {
        let mut mixer = Mixer::new(48_000);
        let mut add_bus = |name: &str| {
            mixer
                .add_bus(BusSettings {
                    name: name.to_owned(),
                    ..Default::default()
                })
                .map_err(|e| e.to_string())
        };
        let program_bus = add_bus("Program Mix")?;
        let stream_bus = add_bus("Stream")?;
        let vod_bus = add_bus("VOD Clean")?;
        let mut channels = Vec::new();
        let mut add = |id: u64,
                       name: &str,
                       program: bool,
                       stream: bool,
                       archive: bool,
                       isolated: bool,
                       default_balance: SourceBalanceSyncConfig|
         -> R<()> {
            let stream = stream && (stream_track == 1 || stream_track == id);
            let mut routes = Vec::new();
            for (bus, enabled) in [
                (program_bus, program),
                (stream_bus, stream),
                (vod_bus, archive && vod.is_some() && vod != Some(id)),
            ] {
                if enabled {
                    routes.push(Route::post_fader(bus, 0.0));
                }
            }
            let individual = mixer
                .add_bus(BusSettings {
                    name: name.to_owned(),
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            routes.push(Route::post_fader(individual, 0.0));
            mixer
                .add_track(TrackSettings {
                    name: name.to_owned(),
                    pan: default_balance.balance,
                    pan_law: default_balance.pan_law,
                    mono_downmix: default_balance.mono_downmix,
                    smoothing_ms: default_balance.smoothing_ms,
                    routes,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            channels.push(Channel {
                id,
                label: name.to_owned(),
                isolated,
                stream,
                default_balance,
            });
            Ok(())
        };
        if mic {
            add(2, "Microphone", true, true, true, true, SourceBalanceSyncConfig::default())?;
        }
        for (index, input) in inputs.iter().enumerate() {
            add(
                index as u64 + 3,
                &input.label,
                input.program,
                input.stream,
                input.vod,
                input.isolated,
                SourceBalanceSyncConfig {
                    balance: input.balance,
                    pan_law: input.pan_law,
                    mono_downmix: input.mono_downmix,
                    sync_offset_ms: input.sync_offset_ms,
                    smoothing_ms: 10.0,
                },
            )?;
        }
        Ok(Self {
            mixer,
            channels,
            mic,
            app_count: inputs.len(),
            vod_enabled: vod.is_some(),
        })
    }

    pub fn labels(&self) -> Vec<String> {
        let mut names: Vec<_> = self
            .channels
            .iter()
            .filter(|c| c.isolated)
            .map(|c| c.label.clone())
            .collect();
        if self.vod_enabled {
            names.push("VOD Clean".into());
        }
        names
    }

    pub fn stems<'a>(&self, frame: &'a ApplicationFrame) -> Vec<&'a [f32]> {
        self.channels
            .iter()
            .zip(&frame.channels)
            .filter(|(channel, _)| channel.isolated)
            .map(|(_, (_, signal))| signal.samples())
            .collect()
    }

    pub fn stream_channels(&self, frame: &ApplicationFrame) -> Vec<Vec<i16>> {
        self.channels
            .iter()
            .zip(&frame.channels)
            .map(|(channel, (_, signal))| {
                if channel.stream {
                    pcm(signal)
                } else {
                    Vec::new()
                }
            })
            .collect()
    }

    pub fn mix(
        &mut self,
        blocks: &[Block],
        faders: &BTreeMap<u64, (bool, f64)>,
        solo: &BTreeSet<u64>,
    ) -> R<ApplicationFrame> {
        self.mix_with_balance(blocks, faders, solo, &BTreeMap::new())
    }

    pub fn mix_with_balance(
        &mut self,
        blocks: &[Block],
        faders: &BTreeMap<u64, (bool, f64)>,
        solo: &BTreeSet<u64>,
        balance: &BTreeMap<u64, SourceBalanceSyncConfig>,
    ) -> R<ApplicationFrame> {
        let configs: Vec<SourceBalanceSyncConfig> = self
            .channels
            .iter()
            .map(|ch| {
                balance
                    .get(&ch.id)
                    .copied()
                    .unwrap_or(ch.default_balance)
            })
            .collect();
        let offsets: Vec<f64> = configs.iter().map(|c| c.sync_offset_ms).collect();
        let (base_sync_offset_ms, causal_delays) = compute_group_sync_delays(&offsets, 0.0);
        for (i, channel) in self.channels.iter().enumerate() {
            let (muted, gain_db) = faders.get(&channel.id).copied().unwrap_or_default();
            let cfg = configs[i];
            let mut settings = self
                .mixer
                .track_settings(i)
                .map_err(|e| e.to_string())?
                .clone();
            settings.mute = muted
                || !crate::screen_capture::studio::recorder::solo_allows_track(channel.id, solo);
            settings.gain_db = gain_db;
            settings.pan = cfg.balance;
            settings.pan_law = cfg.pan_law;
            settings.mono_downmix = cfg.mono_downmix;
            settings.sync_offset_ms = causal_delays[i];
            settings.smoothing_ms = cfg.smoothing_ms;
            self.mixer
                .set_track_settings(i, settings)
                .map_err(|e| e.to_string())?;
        }
        let mut outputs = self
            .mixer
            .mix_buses(blocks)
            .map_err(|e| e.to_string())?
            .into_iter();
        let program = outputs.next().ok_or("No program bus")?;
        let stream = outputs.next().ok_or("No stream bus")?;
        let vod = outputs.next().filter(|_| self.vod_enabled);
        let channels = self
            .channels
            .iter()
            .zip(outputs)
            .map(|(c, signal)| (c.id, signal))
            .collect();
        Ok(ApplicationFrame {
            program,
            stream,
            vod,
            channels,
            app_count: self.app_count,
            base_sync_offset_ms,
        })
    }
}

pub(crate) fn pcm(block: &Block) -> Vec<i16> {
    block
        .samples()
        .iter()
        .map(|s| (s * 32768.0).round() as i16)
        .collect()
}

#[cfg(test)]
mod room_tests {
    use super::*;

    #[test]
    fn audio_dereverberation_precedes_application_and_microphone_routing() {
        let inputs = disc_library::studio_audio_mixer::application_inputs(
            r#"[{"label":"Dialogue","window":"Dialogue:Audio:Player"}]"#,
        ).unwrap();
        let mut desk = ApplicationDesk::new(&inputs, true, 1, Some(3)).unwrap();
        let (_, control) = crate::dereverberation::split_filters(
            r#"{"app_audio:Dialogue":{"dereverberation":{"workers":2,"strength":1}}}"#,
        ).unwrap();
        let mut mic = ClockedInput::default();
        let mut app = ClockedInput::default();
        let dry: Vec<_> = (0..9600).flat_map(|i| {
            let t = i as f32 / 48_000.0;
            let x = 0.2 * (t * 500.0 * std::f32::consts::TAU).sin()
                * 10.0_f32.powf(-5.0 * (t - 0.06).max(0.0));
            [x, x]
        }).collect();
        let input = |source: &mut ClockedInput, channel: &Channel| {
            source.block(dry.clone(), dry.len(), channel, &control).unwrap()
        };
        let a = input(&mut mic, &desk.channels[0]);
        let b = input(&mut app, &desk.channels[1]);
        assert_eq!(a.samples(), dry);
        assert_eq!(b.samples()[..2048], dry[..2048]);
        let energy = |s: &[f32]| s[14400..].iter().map(|x|x*x).sum::<f32>();
        assert!(energy(b.samples()) < 0.3 * energy(&dry));
        let routed = desk.mix(&[a, b], &BTreeMap::new(), &BTreeSet::new()).unwrap();
        assert!(energy(routed.channels[1].1.samples()) < 0.3 * energy(routed.channels[0].1.samples()));
        let settings = control.lock().unwrap().remove("app_audio:Dialogue").unwrap();
        control.lock().unwrap().insert("mic".into(), settings);
        assert_eq!(input(&mut app, &desk.channels[1]).samples(), dry);
        assert!(energy(input(&mut mic, &desk.channels[0]).samples()) < 0.3 * energy(&dry));
    }
}
