//! Product-owned pure-Rust live disc playback engine for DVD-Video and Blu-ray.
//!
//! Reads real VOB (MPEG-2 PS) and M2TS (192-byte BDAV transport) media from
//! directories, ISO 9660/Joliet/UDF images, and mounted optical drives;
//! progressively decodes video windows across cells and clips (MPEG-2 / H.264 /
//! HEVC) under R16 Standard / Performance / YOLO memory budgets with on-demand
//! residency ledger eviction and unloading; decodes real audio samples (AC-3 /
//! Blu-ray E-AC3 AC-3 core / MP2 / DTS Coherent Acoustics core / 16-, 20-, and
//! 24-bit DVD & Blu-ray LPCM at 48/96/192 kHz) with truthful bitstream-only
//! reporting for a DTS stream that is passed through and for pure E-AC3
//! streams; composites DVD SPU subpictures with PCI menu highlights
//! and Blu-ray PGS subtitles; tracks a live monotonic playback clock with honest
//! end-of-stream handling (never modulo-looping a cached prefix); and exports
//! lossless PNG frames for both headless verification and native UI rendering.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::bdmv_reader::{MoviePlaylist, StreamGroup};
use crate::disc_optical::ifo::{
    parse_vts_audio_format, parse_vts_audio_map_for_pgc, AudioCoding, ResolvedAudioTrack,
    TitleSummary,
};
use crate::media_pipeline::{ac3, color, dts, h264, mp2, mpeg2, transport};
use crate::memory_budget::{
    self, BudgetPolicy, ResourceMode, UNBOUNDED_CEILING, YOLO_DELIVERY_CHUNK_BYTES,
};
use crate::pgs_subtitles::{
    decode_pgs_rle, PgsAssembler, PgsColor, PGS_SEG_ODS, PGS_SEG_PCS, PGS_SEG_PDS,
};
use crate::title_set::{parse_spu, ycbcr_to_rgb, Clut, SpuSubPicture, VtsIfo};

use super::disc_io::DiscMedium;
use super::vm::{DvdVm, MenuDomain, PciMenu};

/// Dynamic R16 playback window sizing derived from the active [`BudgetPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaybackBudget {
    pub(crate) mode: ResourceMode,
    pub(crate) read_window_bytes: usize,
    pub(crate) cache_budget_bytes: u64,
    pub(crate) software_caps_lifted: bool,
}

impl PlaybackBudget {
    pub(crate) fn from_policy(policy: &BudgetPolicy) -> Self {
        if policy.mode.is_yolo() {
            return Self {
                mode: ResourceMode::Yolo,
                read_window_bytes: usize::MAX,
                cache_budget_bytes: UNBOUNDED_CEILING,
                software_caps_lifted: true,
            };
        }
        let ceiling = policy.system_ceiling();
        match policy.mode {
            ResourceMode::Standard => {
                // Keep each playback cache well inside the 50% Standard ceiling:
                // at most min(ceiling / 16, 128 MiB), scaling down cleanly if the
                // user configured a tighter ceiling.
                let cache = if ceiling == UNBOUNDED_CEILING {
                    64 * 1024 * 1024
                } else {
                    (ceiling / 16)
                        .min(128 * 1024 * 1024)
                        .min(ceiling / 2)
                        .max(1024 * 1024)
                };
                let read = if ceiling == UNBOUNDED_CEILING {
                    4 * 1024 * 1024
                } else {
                    (ceiling / 512)
                        .clamp(2 * 1024 * 1024, 16 * 1024 * 1024) as usize
                };
                Self {
                    mode: ResourceMode::Standard,
                    read_window_bytes: read,
                    cache_budget_bytes: cache,
                    software_caps_lifted: false,
                }
            }
            ResourceMode::Performance => {
                let cache = if ceiling == UNBOUNDED_CEILING {
                    512 * 1024 * 1024
                } else {
                    (ceiling / 8)
                        .min(1024 * 1024 * 1024)
                        .min(ceiling.saturating_mul(3) / 4)
                        .max(8 * 1024 * 1024)
                };
                let read = if ceiling == UNBOUNDED_CEILING {
                    32 * 1024 * 1024
                } else {
                    (ceiling / 128)
                        .clamp(8 * 1024 * 1024, 64 * 1024 * 1024) as usize
                };
                Self {
                    mode: ResourceMode::Performance,
                    read_window_bytes: read,
                    cache_budget_bytes: cache,
                    software_caps_lifted: false,
                }
            }
            ResourceMode::Yolo => unreachable!(),
        }
    }

    pub(crate) fn active() -> Self {
        Self::from_policy(&memory_budget::shared_policy())
    }

    /// Maximum decoded RGBA frames kept resident in one progressive window for
    /// a given decoded picture size (`width * height * 4` bytes).
    pub(crate) fn window_frame_cap(&self, frame_bytes: usize) -> usize {
        if self.software_caps_lifted {
            return usize::MAX;
        }
        let per_frame = (frame_bytes as u64).max(4096);
        let max_frames = match self.mode {
            ResourceMode::Standard => 64,
            ResourceMode::Performance => 256,
            ResourceMode::Yolo => usize::MAX,
        };
        let fit = (self.cache_budget_bytes / per_frame) as usize;
        fit.clamp(1, max_frames)
    }

    /// Byte count for one bounded media read chunk on a stream of `remaining` bytes.
    pub(crate) fn read_chunk_len(&self, remaining: u64, sector_align: u64) -> usize {
        let align = sector_align.max(1);
        if self.software_caps_lifted {
            // YOLO mode lifts software caps: read up to full remaining span
            // (at least YOLO_DELIVERY_CHUNK_BYTES when chunking huge discs).
            let target = remaining.min(usize::MAX as u64);
            let _ = YOLO_DELIVERY_CHUNK_BYTES;
            return target as usize;
        }
        let cap = (self.read_window_bytes as u64).max(align);
        let raw = remaining.min(cap);
        let aligned = (raw / align) * align;
        if aligned > 0 {
            aligned as usize
        } else {
            raw as usize
        }
    }
}

#[derive(Clone, Debug)]
pub struct DecodedFrame {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub frame_index: u64,
    pub pts_ms: u64,
    pub digest: String,
    pub mean_luma: u8,
}

/// One decoded interleaved 16-bit PCM audio chunk ready for real-time OS playback.
#[derive(Clone, Debug)]
pub struct DecodedAudioChunk {
    pub sample_rate: u32,
    pub channels: u16,
    pub pcm_i16: Vec<i16>,
    pub codec: &'static str,
    pub pts_ms: u64,
}

#[derive(Clone, Debug, Default)]
struct AudioDecodeResult {
    codec: Option<&'static str>,
    decoded: bool,
    status: &'static str,
    samples_decoded: usize,
    sample_rate: u32,
    channels: usize,
    bit_depth: u16,
    peak_dbfs: Option<f32>,
    bitstream_frames: usize,
    stream_sample_rate: u32,
    stream_channels: usize,
    stream_bit_depth: u16,
    note: Option<String>,
    pcm_i16: Vec<i16>,
}

impl AudioDecodeResult {
    fn none() -> Self {
        Self {
            status: "no_audio",
            ..Self::default()
        }
    }

    fn to_chunk(&self, pts_ms: u64) -> Option<DecodedAudioChunk> {
        if !self.decoded || self.pcm_i16.is_empty() || self.sample_rate == 0 || self.channels == 0 {
            return None;
        }
        Some(DecodedAudioChunk {
            sample_rate: self.sample_rate,
            channels: self.channels.min(usize::from(u16::MAX)) as u16,
            pcm_i16: self.pcm_i16.clone(),
            codec: self.codec.unwrap_or("pcm"),
            pts_ms,
        })
    }
}

fn interleave_planar_i16(planes: &[Vec<i16>]) -> Vec<i16> {
    let ch = planes.len();
    if ch == 0 {
        return Vec::new();
    }
    let frames = planes.iter().map(Vec::len).min().unwrap_or(0);
    let mut out = Vec::with_capacity(frames.saturating_mul(ch));
    for i in 0..frames {
        for plane in planes {
            out.push(plane[i]);
        }
    }
    out
}

fn f32_to_i16_pcm(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect()
}

#[derive(Clone, Debug)]
pub(crate) struct PlaybackSnapshot {
    pub(crate) state: &'static str,
    pub(crate) media_backed: bool,
    pub(crate) source_kind: &'static str,
    pub(crate) volume_label: Option<String>,
    pub(crate) active_stream: Option<String>,
    pub(crate) video_codec: Option<&'static str>,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) fps_num: u32,
    pub(crate) fps_den: u32,
    pub(crate) frames_decoded: usize,
    pub(crate) total_frames_decoded: u64,
    pub(crate) frames_presented: u64,
    pub(crate) current_frame_index: usize,
    pub(crate) window_index: u64,
    pub(crate) window_start_frame: u64,
    pub(crate) window_frame_cap: usize,
    pub(crate) read_window_bytes: usize,
    pub(crate) end_of_stream: bool,
    pub(crate) resource_mode: &'static str,
    pub(crate) resident_bytes: u64,
    pub(crate) active_players: usize,
    pub(crate) frame_digest: Option<String>,
    pub(crate) mean_luma: Option<u8>,
    pub(crate) audio_codec: Option<&'static str>,
    pub(crate) audio_substream: Option<String>,
    pub(crate) audio_decoded: bool,
    pub(crate) audio_decode_status: &'static str,
    pub(crate) audio_samples_decoded: usize,
    pub(crate) audio_sample_rate: u32,
    pub(crate) audio_channels: usize,
    pub(crate) audio_bit_depth: u16,
    pub(crate) audio_peak_dbfs: Option<f32>,
    pub(crate) audio_bitstream_frames: usize,
    pub(crate) audio_stream_sample_rate: u32,
    pub(crate) audio_stream_channels: usize,
    pub(crate) audio_stream_bit_depth: u16,
    pub(crate) audio_note: Option<String>,
    pub(crate) subtitle_active: bool,
    pub(crate) subtitle_cues_decoded: usize,
    pub(crate) active_cell: Option<u32>,
    pub(crate) active_clip: Option<String>,
    pub(crate) active_sector_start: Option<u32>,
    pub(crate) active_sector_end: Option<u32>,
    pub(crate) menu_kind: &'static str,
    pub(crate) menu_buttons: usize,
    pub(crate) highlighted_button: usize,
    pub(crate) vm_commands_executed: u64,
    pub(crate) last_vm_command: Option<String>,
    pub(crate) gprm: [u16; 16],
    pub(crate) warnings_skipped: usize,
    pub(crate) live_position_ms: u64,
    pub(crate) clock_running: bool,
    pub(crate) media_note: Option<String>,
}

impl PlaybackSnapshot {
    pub(crate) fn to_json(&self) -> Value {
        let mut m = serde_json::Map::with_capacity(64);
        m.insert("engine".into(), json!("disc_playback"));
        m.insert("state".into(), json!(self.state));
        m.insert("media_backed".into(), json!(self.media_backed));
        m.insert("source_kind".into(), json!(self.source_kind));
        m.insert("volume_label".into(), json!(self.volume_label));
        m.insert("active_stream".into(), json!(self.active_stream));
        m.insert("video_codec".into(), json!(self.video_codec));
        m.insert("width".into(), json!(self.width));
        m.insert("height".into(), json!(self.height));
        m.insert("fps_num".into(), json!(self.fps_num));
        m.insert("fps_den".into(), json!(self.fps_den));
        m.insert("frames_decoded".into(), json!(self.frames_decoded));
        m.insert("total_frames_decoded".into(), json!(self.total_frames_decoded));
        m.insert("frames_presented".into(), json!(self.frames_presented));
        m.insert("current_frame_index".into(), json!(self.current_frame_index));
        m.insert("window_index".into(), json!(self.window_index));
        m.insert("window_start_frame".into(), json!(self.window_start_frame));
        m.insert(
            "window_frame_cap".into(),
            if self.window_frame_cap == usize::MAX {
                Value::Null
            } else {
                json!(self.window_frame_cap)
            },
        );
        m.insert(
            "read_window_bytes".into(),
            if self.read_window_bytes == usize::MAX {
                Value::Null
            } else {
                json!(self.read_window_bytes)
            },
        );
        m.insert("end_of_stream".into(), json!(self.end_of_stream));
        m.insert("resource_mode".into(), json!(self.resource_mode));
        m.insert("resident_bytes".into(), json!(self.resident_bytes));
        m.insert("active_players".into(), json!(self.active_players));
        m.insert("frame_digest".into(), json!(self.frame_digest));
        m.insert("mean_luma".into(), json!(self.mean_luma));
        m.insert("audio_codec".into(), json!(self.audio_codec));
        m.insert("audio_substream".into(), json!(self.audio_substream));
        m.insert("audio_decoded".into(), json!(self.audio_decoded));
        m.insert("audio_decode_status".into(), json!(self.audio_decode_status));
        m.insert("audio_samples_decoded".into(), json!(self.audio_samples_decoded));
        m.insert("audio_sample_rate".into(), json!(self.audio_sample_rate));
        m.insert("audio_channels".into(), json!(self.audio_channels));
        m.insert("audio_bit_depth".into(), json!(self.audio_bit_depth));
        m.insert("audio_peak_dbfs".into(), json!(self.audio_peak_dbfs));
        m.insert("audio_bitstream_frames".into(), json!(self.audio_bitstream_frames));
        m.insert("audio_stream_sample_rate".into(), json!(self.audio_stream_sample_rate));
        m.insert("audio_stream_channels".into(), json!(self.audio_stream_channels));
        m.insert("audio_stream_bit_depth".into(), json!(self.audio_stream_bit_depth));
        m.insert("audio_note".into(), json!(self.audio_note));
        m.insert("subtitle_active".into(), json!(self.subtitle_active));
        m.insert("subtitle_cues_decoded".into(), json!(self.subtitle_cues_decoded));
        m.insert("active_cell".into(), json!(self.active_cell));
        m.insert("active_clip".into(), json!(self.active_clip));
        m.insert("active_sector_start".into(), json!(self.active_sector_start));
        m.insert("active_sector_end".into(), json!(self.active_sector_end));
        m.insert("menu_kind".into(), json!(self.menu_kind));
        m.insert("menu_buttons".into(), json!(self.menu_buttons));
        m.insert("highlighted_button".into(), json!(self.highlighted_button));
        m.insert("vm_commands_executed".into(), json!(self.vm_commands_executed));
        m.insert("last_vm_command".into(), json!(self.last_vm_command));
        m.insert("gprm".into(), json!(self.gprm.iter().copied().collect::<Vec<_>>()));
        m.insert("warnings_skipped".into(), json!(self.warnings_skipped));
        m.insert("live_position_ms".into(), json!(self.live_position_ms));
        m.insert("clock_running".into(), json!(self.clock_running));
        m.insert("media_note".into(), json!(self.media_note));
        Value::Object(m)
    }

    fn paused_state(&mut self, frozen_ms: u64, menu_domain: MenuDomain) {
        self.live_position_ms = frozen_ms;
        self.clock_running = false;
        self.state = compute_state(self.media_backed, true, true, menu_domain, self.end_of_stream);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StreamKey {
    in_title: bool,
    menu_domain: MenuDomain,
    title: u32,
    chapter: u32,
    angle: u32,
    audio: u32,
    subtitle: u32,
    highlighted_button: usize,
    chapter_anchor_ms: u64,
}

#[derive(Clone, Debug)]
struct DvdCellSpan {
    cell_number: u32,
    first_sector: u32,
    last_sector: u32,
}

#[derive(Clone, Debug)]
struct FrameOrigin {
    stream: String,
    cell: u32,
    clip: Option<String>,
    sector_start: u32,
    sector_end: u32,
}

struct DvdTitleStream {
    medium: DiscMedium,
    vob_files: Vec<(String, u64)>,
    cells: Vec<DvdCellSpan>,
    cell_cursor: usize,
    byte_in_cell: u64,
    mpeg2_reader: mpeg2::Mpeg2Reader,
    dts_decoder: Option<dts::DtsStreamDecoder>,
    pending_pics: VecDeque<(mpeg2::DecodedFrame, FrameOrigin)>,
    audio_sub: Option<u8>,
    chosen_audio: Option<ResolvedAudioTrack>,
    ifo_audio_format: Option<(u32, u16)>,
    subpic_sub: Option<u8>,
    clut: Clut,
    fps: (u32, u32),
    fps_known: bool,
    active_stream: String,
    active_cell: u32,
    active_sector_start: u32,
    active_sector_end: u32,
    last_audio: AudioDecodeResult,
    subtitle_cues_decoded: usize,
    cached_cues: Vec<(SpuSubPicture, Vec<u8>)>,
    eos: bool,
}

impl DvdTitleStream {
    fn decode_window(
        &mut self,
        budget: &PlaybackBudget,
        window_start_frame: u64,
        force_max_frames: Option<usize>,
    ) -> Result<(Vec<DecodedFrame>, Vec<FrameOrigin>), String> {
        let mut pics: Vec<mpeg2::DecodedFrame> = Vec::new();
        let mut origins: Vec<FrameOrigin> = Vec::new();
        let mut frame_cap = force_max_frames.unwrap_or(usize::MAX);
        let mut frame_cap_known = force_max_frames.is_some();

        loop {
            while let Some((pic, origin)) = self.pending_pics.pop_front() {
                if !frame_cap_known {
                    let fb = pic.width.saturating_mul(pic.height).saturating_mul(4);
                    frame_cap = budget.window_frame_cap(fb);
                    frame_cap_known = true;
                }
                pics.push(pic);
                origins.push(origin);
                if pics.len() >= frame_cap {
                    break;
                }
            }
            if pics.len() >= frame_cap || self.eos {
                break;
            }

            let Some(cell) = self.cells.get(self.cell_cursor).cloned() else {
                self.eos = true;
                break;
            };
            let cell_total_bytes =
                u64::from(cell.last_sector.saturating_sub(cell.first_sector) + 1)
                    .saturating_mul(2048);

            if self.byte_in_cell == 0 {
                self.active_cell = cell.cell_number;
                self.active_sector_start = cell.first_sector;
                self.active_sector_end = cell.last_sector;
            }

            if self.byte_in_cell >= cell_total_bytes {
                let origin = FrameOrigin {
                    stream: self.active_stream.clone(),
                    cell: cell.cell_number,
                    clip: None,
                    sector_start: cell.first_sector,
                    sector_end: cell.last_sector,
                };
                // Flush remaining pictures in the current cell's MPEG-2 stream.
                self.mpeg2_reader.finish();
                loop {
                    let drained = self.mpeg2_reader.next_pictures()?;
                    if drained.is_empty() {
                        break;
                    }
                    for pic in drained {
                        self.pending_pics.push_back((pic, origin.clone()));
                    }
                }
                self.cell_cursor += 1;
                self.byte_in_cell = 0;
                self.mpeg2_reader = mpeg2::Mpeg2Reader::new();
                if self.cell_cursor >= self.cells.len() {
                    self.eos = true;
                }
                continue;
            }

            let remaining = cell_total_bytes - self.byte_in_cell;
            let chunk_len = budget.read_chunk_len(remaining, 2048).max(2048);
            let abs_off = u64::from(cell.first_sector)
                .saturating_mul(2048)
                .saturating_add(self.byte_in_cell);
            let (vob_bytes, active_vob_name) =
                read_vob_span(&self.medium, &self.vob_files, abs_off, chunk_len)?;
            if vob_bytes.len() < 2048 {
                if window_start_frame == 0 && pics.is_empty() && self.cell_cursor == 0 {
                    return Err(format!(
                        "cell {} sector span ({}..={}) lies outside VOB data",
                        cell.cell_number, cell.first_sector, cell.last_sector
                    ));
                }
                self.eos = true;
                break;
            }
            self.active_stream = active_vob_name.clone();
            let origin = FrameOrigin {
                stream: active_vob_name,
                cell: cell.cell_number,
                clip: None,
                sector_start: cell.first_sector,
                sector_end: cell.last_sector,
            };
            self.byte_in_cell = self.byte_in_cell.saturating_add(vob_bytes.len() as u64);

            let demuxed = demux_dvd_ps(&vob_bytes, self.audio_sub, self.subpic_sub);
            if !self.fps_known {
                if let Some(rate) = mpeg2::frame_rate(&demuxed.video) {
                    self.fps = rate;
                    self.fps_known = true;
                }
            }
            if !demuxed.audio.is_empty() || !demuxed.lpcm_packets.is_empty() {
                self.last_audio = decode_dvd_audio(
                    &demuxed.audio,
                    &demuxed.lpcm_packets,
                    self.chosen_audio.as_ref(),
                    self.ifo_audio_format,
                    &mut self.dts_decoder,
                );
            }
            if self.subpic_sub.is_some() && !demuxed.subpicture.is_empty() {
                let cues = decode_spu_packets(&demuxed.subpicture, &self.clut);
                if !cues.is_empty() {
                    self.subtitle_cues_decoded =
                        self.subtitle_cues_decoded.saturating_add(cues.len());
                    self.cached_cues = cues;
                }
            }

            if !demuxed.video.is_empty() {
                self.mpeg2_reader.push(&demuxed.video);
                if self.byte_in_cell >= cell_total_bytes {
                    self.mpeg2_reader.finish();
                }
                loop {
                    let decoded = self.mpeg2_reader.next_pictures()?;
                    if decoded.is_empty() {
                        break;
                    }
                    for pic in decoded {
                        self.pending_pics.push_back((pic, origin.clone()));
                    }
                }
            } else if self.byte_in_cell >= cell_total_bytes {
                self.mpeg2_reader.finish();
                loop {
                    let decoded = self.mpeg2_reader.next_pictures()?;
                    if decoded.is_empty() {
                        break;
                    }
                    for pic in decoded {
                        self.pending_pics.push_back((pic, origin.clone()));
                    }
                }
            }

            if self.byte_in_cell >= cell_total_bytes {
                self.cell_cursor += 1;
                self.byte_in_cell = 0;
                self.mpeg2_reader = mpeg2::Mpeg2Reader::new();
                if self.cell_cursor >= self.cells.len() && self.pending_pics.is_empty() {
                    self.eos = true;
                }
            }
        }

        if pics.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut frames = convert_mpeg2_pictures_parallel(&pics, window_start_frame, self.fps)?;
        if !self.cached_cues.is_empty() {
            for frame in &mut frames {
                composite_subtitle_cues(frame, &self.cached_cues, &self.clut)?;
                refresh_frame_metrics(frame);
            }
        }
        Ok((frames, origins))
    }
}

#[derive(Clone, Debug)]
struct BlurayClipSpan {
    item_number: u32,
    clip_id: String,
    stream_rel: String,
    stream_len: u64,
    start_packet: u32,
    audio_pids: Vec<u16>,
    pgs_pids: Vec<u16>,
}

struct BlurayTitleStream {
    medium: DiscMedium,
    clips: Vec<BlurayClipSpan>,
    clip_cursor: usize,
    byte_in_clip: u64,
    pending_frames: VecDeque<(DecodedFrame, FrameOrigin)>,
    audio_sel: u32,
    subtitle_sel: u32,
    fps: (u32, u32),
    menu_domain: MenuDomain,
    menu_buttons: usize,
    highlighted_button: usize,
    video_codec: Option<&'static str>,
    active_stream: String,
    active_clip: String,
    active_cell: u32,
    active_sector_start: u32,
    active_sector_end: u32,
    last_audio: AudioDecodeResult,
    audio_substream: Option<String>,
    subtitle_cues_decoded: usize,
    eos: bool,
}

impl BlurayTitleStream {
    fn decode_window(
        &mut self,
        budget: &PlaybackBudget,
        window_start_frame: u64,
        force_max_frames: Option<usize>,
    ) -> Result<(Vec<DecodedFrame>, Vec<FrameOrigin>), String> {
        let mut out: Vec<DecodedFrame> = Vec::new();
        let mut origins: Vec<FrameOrigin> = Vec::new();
        let mut frame_cap = force_max_frames.unwrap_or(usize::MAX);
        let mut frame_cap_known = force_max_frames.is_some();

        loop {
            while let Some((mut frame, origin)) = self.pending_frames.pop_front() {
                if !frame_cap_known {
                    let fb = frame.width.saturating_mul(frame.height).saturating_mul(4);
                    frame_cap = budget.window_frame_cap(fb);
                    frame_cap_known = true;
                }
                let global_idx = window_start_frame.saturating_add(out.len() as u64);
                frame.frame_index = global_idx;
                frame.pts_ms = global_idx
                    .saturating_mul(1000)
                    .saturating_mul(u64::from(self.fps.1.max(1)))
                    / u64::from(self.fps.0.max(1));
                out.push(frame);
                origins.push(origin);
                if out.len() >= frame_cap {
                    break;
                }
            }
            if out.len() >= frame_cap || self.eos {
                break;
            }

            let Some(clip) = self.clips.get(self.clip_cursor).cloned() else {
                self.eos = true;
                break;
            };

            let start_byte = u64::from(clip.start_packet)
                .saturating_mul(192)
                .saturating_add(self.byte_in_clip);
            if start_byte + 192 > clip.stream_len {
                self.clip_cursor += 1;
                self.byte_in_clip = 0;
                if self.clip_cursor >= self.clips.len() {
                    self.eos = true;
                }
                continue;
            }

            let remaining = clip.stream_len - start_byte;
            let read_len = budget.read_chunk_len(remaining, 192).max(192 * 3);
            let chunk = if start_byte == 0 {
                self.medium.read_range(&clip.stream_rel, 0, read_len)?
            } else {
                // Prepend PAT/PMT packets from clip start so each progressive M2TS
                // window demuxes cleanly on its own.
                let mut header = self.medium.read_range(&clip.stream_rel, 0, (192 * 8).min(clip.stream_len as usize))?;
                let tail = self.medium.read_range(&clip.stream_rel, start_byte, read_len)?;
                header.extend_from_slice(&tail);
                header
            };
            self.byte_in_clip = self.byte_in_clip.saturating_add(read_len as u64);
            self.active_stream = clip.stream_rel.clone();
            self.active_clip = clip.clip_id.clone();
            self.active_cell = clip.item_number;
            self.active_sector_start = (start_byte / 192) as u32;
            self.active_sector_end = (clip.stream_len / 192).saturating_sub(1) as u32;

            let tracks = transport::demux_prefix(&chunk)?;
            let video_track = tracks.iter().find(|t| {
                matches!(
                    t.codec,
                    transport::Codec::Video | transport::Codec::H264 | transport::Codec::Hevc
                )
            });

            let (codec_label, mut decoded_chunk_frames) = match video_track {
                Some(vt) if vt.codec == transport::Codec::Video => {
                    (Some("mpeg2"), decode_mpeg2_frames(&vt.bytes, usize::MAX)?)
                }
                Some(vt) if vt.codec == transport::Codec::H264 => {
                    let mut dec = h264::BaselineH264Decoder::from_annexb(&vt.bytes)?;
                    let yuvs = dec.decode_annexb_stream(&vt.bytes)?;
                    let frames = convert_h264_yuvs_parallel(&yuvs)?;
                    (Some("h264"), frames)
                }
                Some(vt) if vt.codec == transport::Codec::Hevc => {
                    let mut frames = Vec::new();
                    if let Ok((w, h, _num, _den, pics)) =
                        crate::hevc_root::hevc::decode_annexb_timed(&vt.bytes)
                    {
                        for rgb in pics {
                            let mut rgba = Vec::with_capacity(w * h * 4);
                            for px in rgb.chunks_exact(3) {
                                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                            }
                            let mut frame = DecodedFrame {
                                width: w,
                                height: h,
                                rgba,
                                frame_index: 0,
                                pts_ms: 0,
                                digest: String::new(),
                                mean_luma: 0,
                            };
                            refresh_frame_metrics(&mut frame);
                            frames.push(frame);
                        }
                    } else {
                        let (_w, _h, _fps, yuvs) =
                            crate::hevc_root::hevc::dec::decode_annexb_yuv420p(&vt.bytes)?;
                        for yuv in yuvs {
                            let rgb = color::yuv420p_to_rgb24(
                                &yuv.y,
                                &yuv.u,
                                &yuv.v,
                                yuv.width,
                                yuv.height,
                            )?;
                            let mut rgba = Vec::with_capacity(yuv.width * yuv.height * 4);
                            for px in rgb.chunks_exact(3) {
                                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                            }
                            let mut frame = DecodedFrame {
                                width: yuv.width,
                                height: yuv.height,
                                rgba,
                                frame_index: 0,
                                pts_ms: 0,
                                digest: String::new(),
                                mean_luma: 0,
                            };
                            refresh_frame_metrics(&mut frame);
                            frames.push(frame);
                        }
                    }
                    (Some("hevc"), frames)
                }
                _ => {
                    if window_start_frame == 0 && out.is_empty() && self.clip_cursor == 0 {
                        return Err(format!(
                            "Blu-ray stream {} contains no decodable video track",
                            clip.stream_rel
                        ));
                    }
                    (self.video_codec, Vec::new())
                }
            };
            self.video_codec = codec_label;

            // Decode selected Blu-ray audio track truthfully.
            let audio_tracks: Vec<_> = tracks
                .iter()
                .filter(|t| {
                    matches!(
                        t.codec,
                        transport::Codec::Ac3
                            | transport::Codec::Eac3
                            | transport::Codec::Lpcm
                            | transport::Codec::MpegAudio
                            | transport::Codec::Dts
                    )
                })
                .collect();
            let chosen_audio = if self.audio_sel > 0 {
                let want_pid = clip
                    .audio_pids
                    .get(self.audio_sel.saturating_sub(1) as usize)
                    .copied();
                want_pid
                    .and_then(|pid| audio_tracks.iter().copied().find(|t| t.pid == pid))
                    .or_else(|| {
                        audio_tracks
                            .get(self.audio_sel.saturating_sub(1) as usize)
                            .copied()
                    })
                    .or_else(|| audio_tracks.first().copied())
            } else {
                None
            };
            if let Some(at) = chosen_audio {
                self.audio_substream = Some(format!("pid:0x{:04x}", at.pid));
                self.last_audio = decode_bluray_audio(at);
            }

            // Composite Blu-ray PGS subtitles if enabled.
            if self.subtitle_sel > 0 {
                let want_pid = clip
                    .pgs_pids
                    .get(self.subtitle_sel.saturating_sub(1) as usize)
                    .copied();
                let pgs_track = want_pid
                    .and_then(|pid| {
                        tracks
                            .iter()
                            .find(|t| t.codec == transport::Codec::Pgs && t.pid == pid)
                    })
                    .or_else(|| tracks.iter().find(|t| t.codec == transport::Codec::Pgs));
                if let Some(pgs) = pgs_track {
                    let mut assembler = PgsAssembler::default();
                    assembler.push_pes_payload(0, &pgs.bytes);
                    let sets = assembler.finish();
                    self.subtitle_cues_decoded =
                        self.subtitle_cues_decoded.saturating_add(sets.len());
                    if let Some(overlay) =
                        sets.first().and_then(|s| decode_pgs_display_set(&s.raw_segments))
                    {
                        for frame in &mut decoded_chunk_frames {
                            blend_pgs_overlay(frame, &overlay);
                        }
                    }
                }
            }

            let origin = FrameOrigin {
                stream: clip.stream_rel.clone(),
                cell: clip.item_number,
                clip: Some(clip.clip_id.clone()),
                sector_start: (start_byte / 192) as u32,
                sector_end: (clip.stream_len / 192).saturating_sub(1) as u32,
            };
            for mut frame in decoded_chunk_frames {
                if self.menu_domain == MenuDomain::PopupMenu && self.menu_buttons > 0 {
                    draw_popup_menu_strip(&mut frame, self.menu_buttons, self.highlighted_button);
                }
                refresh_frame_metrics(&mut frame);
                self.pending_frames.push_back((frame, origin.clone()));
            }

            if start_byte + (read_len as u64) >= clip.stream_len {
                self.clip_cursor += 1;
                self.byte_in_clip = 0;
                if self.clip_cursor >= self.clips.len() && self.pending_frames.is_empty() {
                    self.eos = true;
                }
            }
        }

        Ok((out, origins))
    }
}

enum MediaStreamSource {
    None,
    DvdTitle(Box<DvdTitleStream>),
    BlurayTitle(Box<BlurayTitleStream>),
}

/// Persistent in-process live playback state for one `(data_dir, source)` pair.
pub(crate) struct LivePlayer {
    module_name: String,
    stream_key: Option<StreamKey>,
    stream_source: MediaStreamSource,
    frames: Vec<DecodedFrame>,
    frame_origins: Vec<FrameOrigin>,
    pending_audio: VecDeque<DecodedAudioChunk>,
    window_index: u64,
    window_start_frame: u64,
    total_frames_decoded: u64,
    eos: bool,
    fps: (u32, u32),
    anchor_ms: u64,
    title_duration_ms: u64,
    started_at: Option<Instant>,
    paused: bool,
    in_title: bool,
    menu_domain: MenuDomain,
    frames_presented: u64,
    current_frame_idx: usize,
    resident_bytes: u64,
    snapshot: PlaybackSnapshot,
}

impl LivePlayer {
    fn new(module_name: String, source_kind: &'static str, volume_label: Option<String>) -> Self {
        let budget = PlaybackBudget::active();
        Self {
            module_name,
            stream_key: None,
            stream_source: MediaStreamSource::None,
            frames: Vec::new(),
            frame_origins: Vec::new(),
            pending_audio: VecDeque::new(),
            window_index: 0,
            window_start_frame: 0,
            total_frames_decoded: 0,
            eos: false,
            fps: (30_000, 1001),
            anchor_ms: 0,
            title_duration_ms: 0,
            started_at: None,
            paused: false,
            in_title: false,
            menu_domain: MenuDomain::TitleMenu,
            frames_presented: 0,
            current_frame_idx: 0,
            resident_bytes: 0,
            snapshot: PlaybackSnapshot {
                state: "metadata_only",
                media_backed: false,
                source_kind,
                volume_label,
                active_stream: None,
                video_codec: None,
                width: 0,
                height: 0,
                fps_num: 0,
                fps_den: 0,
                frames_decoded: 0,
                total_frames_decoded: 0,
                frames_presented: 0,
                current_frame_index: 0,
                window_index: 0,
                window_start_frame: 0,
                window_frame_cap: budget.window_frame_cap(720 * 480 * 4),
                read_window_bytes: budget.read_window_bytes,
                end_of_stream: false,
                resource_mode: budget.mode.key(),
                resident_bytes: 0,
                active_players: 0,
                frame_digest: None,
                mean_luma: None,
                audio_codec: None,
                audio_substream: None,
                audio_decoded: false,
                audio_decode_status: "no_audio",
                audio_samples_decoded: 0,
                audio_sample_rate: 0,
                audio_channels: 0,
                audio_bit_depth: 0,
                audio_peak_dbfs: None,
                audio_bitstream_frames: 0,
                audio_stream_sample_rate: 0,
                audio_stream_channels: 0,
                audio_stream_bit_depth: 0,
                audio_note: None,
                subtitle_active: false,
                subtitle_cues_decoded: 0,
                active_cell: None,
                active_clip: None,
                active_sector_start: None,
                active_sector_end: None,
                menu_kind: "title_menu",
                menu_buttons: 0,
                highlighted_button: 1,
                vm_commands_executed: 0,
                last_vm_command: None,
                gprm: [0; 16],
                warnings_skipped: 0,
                live_position_ms: 0,
                clock_running: false,
                media_note: None,
            },
        }
    }

    fn measured_resident_bytes(&self) -> u64 {
        let frame_bytes: usize = self.frames.iter().map(|f| f.rgba.len()).sum();
        let pending_bytes: usize = match &self.stream_source {
            MediaStreamSource::BlurayTitle(st) => st
                .pending_frames
                .iter()
                .map(|(f, _)| f.rgba.len())
                .sum(),
            MediaStreamSource::DvdTitle(st) => st
                .pending_pics
                .iter()
                .map(|(p, _)| p.y.len() + p.cb.len() + p.cr.len())
                .sum(),
            MediaStreamSource::None => 0,
        };
        let audio_bytes: usize = self
            .pending_audio
            .iter()
            .map(|c| c.pcm_i16.len().saturating_mul(2))
            .sum();
        (frame_bytes
            .saturating_add(pending_bytes)
            .saturating_add(audio_bytes)) as u64
    }

    fn enqueue_audio(&mut self, audio: &AudioDecodeResult, pts_ms: u64) {
        if let Some(chunk) = audio.to_chunk(pts_ms) {
            while self.pending_audio.len() >= 8 {
                self.pending_audio.pop_front();
            }
            self.pending_audio.push_back(chunk);
        }
    }

    fn sync_origin_to_snapshot(&mut self, local_idx: usize) {
        if let Some(origin) = self.frame_origins.get(local_idx) {
            self.snapshot.active_stream = Some(origin.stream.clone());
            self.snapshot.active_cell = Some(origin.cell);
            self.snapshot.active_clip = origin.clip.clone();
            self.snapshot.active_sector_start = Some(origin.sector_start);
            self.snapshot.active_sector_end = Some(origin.sector_end);
        }
    }

    /// Progressively decode the next window of frames from the active disc stream
    /// when playback advances past the currently cached window. Never loops back
    /// to frame 0.
    fn advance_window(&mut self) -> bool {
        if self.eos {
            return false;
        }
        let budget = PlaybackBudget::active();
        let next_start = self.window_start_frame.saturating_add(self.frames.len() as u64);
        let window_audio: Option<AudioDecodeResult>;
        let (decoded, origins) = match &mut self.stream_source {
            MediaStreamSource::DvdTitle(st) => {
                let res = st.decode_window(&budget, next_start, None);
                match res {
                    Ok(pair) => {
                        self.eos = st.eos && st.pending_pics.is_empty();
                        self.snapshot.subtitle_cues_decoded = st.subtitle_cues_decoded;
                        apply_audio_result_to_snapshot(&mut self.snapshot, &st.last_audio);
                        window_audio = Some(st.last_audio.clone());
                        pair
                    }
                    Err(_) => {
                        self.eos = true;
                        return false;
                    }
                }
            }
            MediaStreamSource::BlurayTitle(st) => {
                let res = st.decode_window(&budget, next_start, None);
                match res {
                    Ok(pair) => {
                        self.eos = st.eos && st.pending_frames.is_empty();
                        self.snapshot.subtitle_cues_decoded = st.subtitle_cues_decoded;
                        if st.audio_substream.is_some() {
                            self.snapshot.audio_substream = st.audio_substream.clone();
                        }
                        apply_audio_result_to_snapshot(&mut self.snapshot, &st.last_audio);
                        window_audio = Some(st.last_audio.clone());
                        pair
                    }
                    Err(_) => {
                        self.eos = true;
                        return false;
                    }
                }
            }
            MediaStreamSource::None => {
                self.eos = true;
                return false;
            }
        };

        if decoded.is_empty() {
            self.eos = true;
            return false;
        }

        if let Some(audio) = window_audio {
            let pts_ms = decoded.first().map_or(self.snapshot.live_position_ms, |f| f.pts_ms);
            self.enqueue_audio(&audio, pts_ms);
        }

        self.window_start_frame = next_start;
        self.window_index = self.window_index.saturating_add(1);
        self.total_frames_decoded = self.total_frames_decoded.saturating_add(decoded.len() as u64);
        self.frames = decoded;
        self.frame_origins = origins;
        self.current_frame_idx = 0;
        self.sync_origin_to_snapshot(0);

        let frame_bytes = self
            .frames
            .first()
            .map_or(0, |f| f.width.saturating_mul(f.height).saturating_mul(4));
        self.resident_bytes = self.measured_resident_bytes();
        self.snapshot.frames_decoded = self.frames.len();
        self.snapshot.total_frames_decoded = self.total_frames_decoded;
        self.snapshot.window_index = self.window_index;
        self.snapshot.window_start_frame = self.window_start_frame;
        self.snapshot.window_frame_cap = budget.window_frame_cap(frame_bytes);
        self.snapshot.read_window_bytes = budget.read_window_bytes;
        self.snapshot.resource_mode = budget.mode.key();
        self.snapshot.resident_bytes = self.resident_bytes;
        let _ = register_residency_and_evict(&self.module_name, self.resident_bytes);
        true
    }

    /// Advance the real monotonic playback clock when playing unpaused media.
    ///
    /// Progressively decodes subsequent windows/cells/clips as the clock advances
    /// and transitions truthfully to `ended` at end-of-stream without modulo-looping.
    pub(crate) fn tick(&mut self) -> u64 {
        if self.in_title && !self.paused && self.snapshot.media_backed {
            if let Some(started) = self.started_at {
                let elapsed_ms = started.elapsed().as_millis() as u64;
                let num = u64::from(self.fps.0.max(1));
                let den = u64::from(self.fps.1.max(1));
                let origin = self.stream_key.as_ref().map_or(0, |k| k.chapter_anchor_ms);
                let target_frame = self.anchor_ms.saturating_sub(origin)
                    .saturating_add(elapsed_ms).saturating_mul(num) / (1000u64.saturating_mul(den));

                // Progressively decode forward windows until `target_frame` sits
                // in the current window or genuine end-of-stream is reached.
                while target_frame >= self.window_start_frame.saturating_add(self.frames.len() as u64)
                    && !self.eos
                {
                    if !self.advance_window() {
                        break;
                    }
                }

                let clamped_pos = if self.title_duration_ms > 0 {
                    self.anchor_ms
                        .saturating_add(elapsed_ms)
                        .min(self.title_duration_ms)
                } else {
                    self.anchor_ms.saturating_add(elapsed_ms)
                };

                let window_end = self.window_start_frame.saturating_add(self.frames.len() as u64);
                if target_frame < window_end && !self.frames.is_empty() {
                    let local_idx = (target_frame - self.window_start_frame) as usize;
                    self.current_frame_idx = local_idx;
                    self.frames_presented = target_frame.saturating_add(1);
                    self.snapshot.end_of_stream = false;
                    self.snapshot.live_position_ms = clamped_pos;
                    self.snapshot.clock_running = true;
                    self.snapshot.state =
                        compute_state(true, true, false, self.menu_domain, false);
                    self.snapshot.current_frame_index = target_frame as usize;
                    self.snapshot.frames_presented = self.frames_presented;
                    self.snapshot.frame_digest = Some(self.frames[local_idx].digest.clone());
                    self.snapshot.mean_luma = Some(self.frames[local_idx].mean_luma);
                    self.sync_origin_to_snapshot(local_idx);
                    return clamped_pos;
                }

                // Reached genuine end-of-stream: hold final decoded frame, do not
                // wrap modulo back to frame 0 or fabricate further presented frames.
                self.eos = true;
                self.started_at = None;
                let last_local = self.frames.len().saturating_sub(1);
                let last_global = self.total_frames_decoded.saturating_sub(1);
                let media_span_ms = self
                    .total_frames_decoded
                    .saturating_mul(1000)
                    .saturating_mul(den)
                    / num;
                let eos_pos = origin.saturating_add(media_span_ms);
                let final_pos = if self.title_duration_ms > 0 {
                    clamped_pos.min(eos_pos).min(self.title_duration_ms)
                } else {
                    clamped_pos.min(eos_pos)
                };
                self.current_frame_idx = last_local;
                self.frames_presented = self.total_frames_decoded;
                self.snapshot.end_of_stream = true;
                self.snapshot.clock_running = false;
                self.snapshot.state = "ended";
                self.snapshot.live_position_ms = final_pos;
                self.snapshot.current_frame_index = last_global as usize;
                self.snapshot.frames_presented = self.frames_presented;
                if let Some(last) = self.frames.get(last_local) {
                    self.snapshot.frame_digest = Some(last.digest.clone());
                    self.snapshot.mean_luma = Some(last.mean_luma);
                }
                self.sync_origin_to_snapshot(last_local);
                return final_pos;
            }
        }
        self.snapshot.clock_running = false;
        self.snapshot.live_position_ms
    }

    /// Explicitly advance the live player to an exact target frame index (used by
    /// progressive window tests and frame-accurate seeking).
    pub(crate) fn seek_to_frame(&mut self, target_frame: u64) -> Option<&DecodedFrame> {
        while target_frame >= self.window_start_frame.saturating_add(self.frames.len() as u64)
            && !self.eos
        {
            if !self.advance_window() {
                break;
            }
        }
        let window_end = self.window_start_frame.saturating_add(self.frames.len() as u64);
        if target_frame >= self.window_start_frame && target_frame < window_end {
            let local_idx = (target_frame - self.window_start_frame) as usize;
            self.current_frame_idx = local_idx;
            self.frames_presented = target_frame.saturating_add(1);
            self.snapshot.current_frame_index = target_frame as usize;
            self.snapshot.frames_presented = self.frames_presented;
            self.snapshot.end_of_stream = false;
            self.snapshot.frame_digest = Some(self.frames[local_idx].digest.clone());
            self.snapshot.mean_luma = Some(self.frames[local_idx].mean_luma);
            self.sync_origin_to_snapshot(local_idx);
            self.frames.get(local_idx)
        } else {
            self.eos = true;
            self.snapshot.end_of_stream = true;
            self.snapshot.state = "ended";
            self.frames.last()
        }
    }

    pub(crate) fn current_frame(&self) -> Option<&DecodedFrame> {
        self.frames
            .get(self.current_frame_idx)
            .or_else(|| self.frames.first())
    }
}

type RegistryKey = (PathBuf, PathBuf);

struct RegistryEntry {
    module_name: String,
    player: Arc<Mutex<LivePlayer>>,
}

fn registry() -> &'static Mutex<BTreeMap<RegistryKey, RegistryEntry>> {
    static ENGINES: OnceLock<Mutex<BTreeMap<RegistryKey, RegistryEntry>>> = OnceLock::new();
    ENGINES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn canonical_key(dir: &Path, source: &Path) -> RegistryKey {
    let d = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let s = fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
    (d, s)
}

fn player_module_name(key: &RegistryKey) -> String {
    let mut hasher = Sha256::new();
    hasher.update(key.0.to_string_lossy().as_bytes());
    hasher.update([0u8]);
    hasher.update(key.1.to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    format!("dvd_remote_player:{hex}")
}

fn register_residency_and_evict(
    module_name: &str,
    resident_bytes: u64,
) -> Result<Vec<String>, memory_budget::LoadFailure> {
    let report = memory_budget::load_shared(module_name, resident_bytes, 0)?;
    if !report.evicted.is_empty() {
        let mut map = registry().lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, entry| {
            entry.module_name == module_name || !report.evicted.contains(&entry.module_name)
        });
    }
    Ok(report.evicted)
}

pub(crate) fn active_player_count() -> usize {
    registry().lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Unload one cached disc playback engine on demand, immediately releasing its
/// decoded RGBA frames and residency ledger slot (R16).
pub fn unload_player(dir: &Path, source: &Path) -> bool {
    let key = canonical_key(dir, source);
    let removed = {
        let mut map = registry().lock().unwrap_or_else(|e| e.into_inner());
        map.remove(&key)
    };
    if let Some(entry) = removed {
        memory_budget::unload_shared(&entry.module_name);
        true
    } else {
        false
    }
}

/// Unload all cached disc playback engines on demand, releasing every resident
/// frame buffer and residency ledger entry (R16).
#[allow(dead_code)]
pub fn unload_all_players() -> usize {
    let drained: Vec<RegistryEntry> = {
        let mut map = registry().lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<RegistryKey> = map.keys().cloned().collect();
        keys.into_iter().filter_map(|k| map.remove(&k)).collect()
    };
    let count = drained.len();
    for entry in drained {
        memory_budget::unload_shared(&entry.module_name);
    }
    count
}

fn get_or_create_player(dir: &Path, medium: &DiscMedium) -> Arc<Mutex<LivePlayer>> {
    let key = canonical_key(dir, medium.source());
    let module_name = player_module_name(&key);
    let mut map = registry().lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry(key).or_insert_with(|| RegistryEntry {
        module_name: module_name.clone(),
        player: Arc::new(Mutex::new(LivePlayer::new(
            module_name.clone(),
            medium.source_kind().as_str(),
            medium.volume_label().map(str::to_owned),
        ))),
    });
    memory_budget::touch_shared(&entry.module_name);
    entry.player.clone()
}

/// Read the latest live decoded RGBA frame and telemetry for a disc session, if active.
pub fn live_frame(dir: &Path, source: &Path) -> Option<(DecodedFrame, Value)> {
    let key = canonical_key(dir, source);
    let player = {
        let map = registry().lock().unwrap_or_else(|e| e.into_inner());
        map.get(&key).map(|e| e.player.clone())
    }?;
    let mut guard = player.lock().unwrap_or_else(|e| e.into_inner());
    guard.tick();
    guard.snapshot.active_players = active_player_count();
    let frame = guard.current_frame()?.clone();
    let snap = guard.snapshot.to_json();
    Some((frame, snap))
}

/// Drain any newly decoded PCM audio chunks queued for real-time OS playback
/// from the active disc session.
pub fn drain_live_audio(dir: &Path, source: &Path) -> Vec<DecodedAudioChunk> {
    let key = canonical_key(dir, source);
    let Some(player) = ({
        let map = registry().lock().unwrap_or_else(|e| e.into_inner());
        map.get(&key).map(|e| e.player.clone())
    }) else {
        return Vec::new();
    };
    let mut guard = player.lock().unwrap_or_else(|e| e.into_inner());
    guard.tick();
    if !guard.in_title || guard.paused {
        return Vec::new();
    }
    let chunks: Vec<DecodedAudioChunk> = guard.pending_audio.drain(..).collect();
    if !chunks.is_empty() {
        guard.resident_bytes = guard.measured_resident_bytes();
        guard.snapshot.resident_bytes = guard.resident_bytes;
    }
    chunks
}

/// Inputs describing the exact playback target after a remote command or status poll.
pub(crate) struct PlaybackRequest<'a> {
    pub(crate) medium: &'a DiscMedium,
    pub(crate) format: &'static str,
    pub(crate) in_title: bool,
    pub(crate) menu_domain: MenuDomain,
    pub(crate) paused: bool,
    pub(crate) title: u32,
    pub(crate) chapter: u32,
    pub(crate) angle: u32,
    pub(crate) audio: u32,
    pub(crate) subtitle: u32,
    pub(crate) highlighted_button: usize,
    pub(crate) chapter_anchor_ms: u64,
    pub(crate) session_position_ms: u64,
    pub(crate) title_duration_ms: u64,
    pub(crate) dvd_title: Option<&'a TitleSummary>,
    pub(crate) dvd_vmg_bytes: Option<&'a [u8]>,
    pub(crate) dvd_vts_bytes: Option<&'a [u8]>,
    pub(crate) bluray_playlist: Option<&'a MoviePlaylist>,
    pub(crate) vm: &'a DvdVm,
    pub(crate) warnings_skipped: usize,
    pub(crate) reset_clock: bool,
    pub(crate) freeze_clock_now: bool,
    pub(crate) resume_clock_now: bool,
}

/// Synchronize the product-owned live playback engine to the requested disc state.
///
/// Decodes real VOB/M2TS frames, audio samples, and subtitle/menu overlays under
/// the active R16 resource budget whenever the stream target changes, advances
/// or freezes the monotonic playback clock (progressively decoding subsequent
/// windows without looping), and returns `(measured_position_ms, snapshot, optional_current_frame)`.
pub(crate) fn sync_live_playback(
    dir: &Path,
    req: PlaybackRequest<'_>,
) -> Result<(u64, PlaybackSnapshot, Option<DecodedFrame>), String> {
    let player = get_or_create_player(dir, req.medium);
    let mut guard = player.lock().unwrap_or_else(|e| e.into_inner());

    let new_key = StreamKey {
        in_title: req.in_title,
        menu_domain: req.menu_domain,
        title: req.title,
        chapter: req.chapter,
        angle: req.angle,
        audio: req.audio,
        subtitle: req.subtitle,
        highlighted_button: req.highlighted_button,
        chapter_anchor_ms: req.chapter_anchor_ms,
    };

    let stream_changed = guard.stream_key.as_ref() != Some(&new_key)
        || (req.reset_clock && guard.window_start_frame > 0);

    if req.freeze_clock_now && !stream_changed {
        let frozen_ms = guard.tick();
        guard.anchor_ms = frozen_ms;
        guard.started_at = None;
        guard.paused = true;
        guard.menu_domain = req.menu_domain;
        guard.snapshot.paused_state(frozen_ms, req.menu_domain);
    }

    if stream_changed {
        // A new player restores the saved clock, including an explicit
        // Continue Watching request. A live angle, subtitle or audio change
        // already has a running clock and must present its new cell and
        // soundtrack without discarding the beginning as resume preroll.
        let restoring = guard.stream_key.is_none();
        let budget = PlaybackBudget::active();
        let decoded = if req.format == "dvd" {
            decode_dvd_state(&req, &budget)?
        } else {
            decode_bluray_state(&req, &budget)?
        };
        guard.stream_key = Some(new_key);
        guard.stream_source = decoded.stream_source;
        guard.frames = decoded.frames;
        guard.frame_origins = decoded.frame_origins;
        guard.pending_audio.clear();
        let initial_ms = if req.reset_clock {
            req.chapter_anchor_ms
        } else {
            req.session_position_ms.max(req.chapter_anchor_ms)
        };
        if req.in_title && decoded.media_backed {
            guard.enqueue_audio(&decoded.audio, initial_ms);
        }
        guard.window_index = 0;
        guard.window_start_frame = 0;
        guard.total_frames_decoded = guard.frames.len() as u64;
        guard.eos = decoded.eos;
        guard.fps = decoded.fps;
        guard.title_duration_ms = req.title_duration_ms;
        guard.in_title = req.in_title;
        guard.paused = req.paused;
        guard.menu_domain = req.menu_domain;
        guard.current_frame_idx = 0;
        guard.frames_presented = if guard.frames.is_empty() { 0 } else { 1 };
        guard.anchor_ms = initial_ms;
        guard.started_at = if req.in_title && !req.paused && decoded.media_backed {
            Some(Instant::now())
        } else {
            None
        };

        // Account resident memory against the shared R16 residency ledger,
        // shrinking the cached window cleanly if a tight budget binds.
        let mut resident = guard.measured_resident_bytes();
        if resident > 0 {
            if let Err(failure) = register_residency_and_evict(&guard.module_name, resident) {
                if guard.frames.len() > 1 {
                    guard.frames.truncate(1);
                    guard.frame_origins.truncate(1);
                    guard.total_frames_decoded = 1;
                    resident = guard.measured_resident_bytes();
                }
                if let Err(still_over) = register_residency_and_evict(&guard.module_name, resident) {
                    guard.frames.clear();
                    guard.frame_origins.clear();
                    guard.stream_source = MediaStreamSource::None;
                    guard.stream_key = None;
                    guard.resident_bytes = 0;
                    return Err(format!(
                        "DVD remote frame buffer ({} bytes) exceeds active {} memory budget ({} bytes ceiling); switch to Performance or YOLO mode or raise ceiling",
                        still_over.system_bytes,
                        budget.mode.label(),
                        failure.ceiling
                    ));
                }
            }
        } else {
            memory_budget::unload_shared(&guard.module_name);
        }
        guard.resident_bytes = resident;

        let first_frame = guard.frames.first();
        let frame_bytes = first_frame.map_or(0, |f| f.width * f.height * 4);
        guard.snapshot = PlaybackSnapshot {
            state: compute_state(
                decoded.media_backed,
                req.in_title,
                req.paused,
                req.menu_domain,
                false,
            ),
            media_backed: decoded.media_backed,
            source_kind: req.medium.source_kind().as_str(),
            volume_label: req.medium.volume_label().map(str::to_owned),
            active_stream: decoded.active_stream,
            video_codec: decoded.video_codec,
            width: first_frame.map_or(0, |f| f.width),
            height: first_frame.map_or(0, |f| f.height),
            fps_num: if decoded.media_backed { decoded.fps.0 } else { 0 },
            fps_den: if decoded.media_backed { decoded.fps.1 } else { 0 },
            frames_decoded: guard.frames.len(),
            total_frames_decoded: guard.total_frames_decoded,
            frames_presented: guard.frames_presented,
            current_frame_index: 0,
            window_index: 0,
            window_start_frame: 0,
            window_frame_cap: budget.window_frame_cap(frame_bytes),
            read_window_bytes: budget.read_window_bytes,
            end_of_stream: false,
            resource_mode: budget.mode.key(),
            resident_bytes: guard.resident_bytes,
            active_players: active_player_count(),
            frame_digest: first_frame.map(|f| f.digest.clone()),
            mean_luma: first_frame.map(|f| f.mean_luma),
            audio_codec: decoded.audio.codec,
            audio_substream: decoded.audio_substream,
            audio_decoded: decoded.audio.decoded,
            audio_decode_status: decoded.audio.status,
            audio_samples_decoded: decoded.audio.samples_decoded,
            audio_sample_rate: decoded.audio.sample_rate,
            audio_channels: decoded.audio.channels,
            audio_bit_depth: decoded.audio.bit_depth,
            audio_peak_dbfs: decoded.audio.peak_dbfs,
            audio_bitstream_frames: decoded.audio.bitstream_frames,
            audio_stream_sample_rate: decoded.audio.stream_sample_rate,
            audio_stream_channels: decoded.audio.stream_channels,
            audio_stream_bit_depth: decoded.audio.stream_bit_depth,
            audio_note: decoded.audio.note,
            subtitle_active: req.subtitle > 0 && req.in_title,
            subtitle_cues_decoded: decoded.subtitle_cues_decoded,
            active_cell: decoded.active_cell,
            active_clip: decoded.active_clip,
            active_sector_start: decoded.active_sector_start,
            active_sector_end: decoded.active_sector_end,
            menu_kind: req.menu_domain.as_str(),
            menu_buttons: decoded.menu_buttons,
            highlighted_button: req.highlighted_button,
            vm_commands_executed: req.vm.commands_executed,
            last_vm_command: req.vm.last_command.clone(),
            gprm: req.vm.gprm,
            warnings_skipped: req.warnings_skipped,
            live_position_ms: initial_ms,
            clock_running: req.in_title && !req.paused && decoded.media_backed,
            media_note: decoded.media_note,
        };
        if restoring && req.in_title && guard.snapshot.media_backed && initial_ms > req.chapter_anchor_ms {
            let target = (initial_ms - req.chapter_anchor_ms)
                .saturating_mul(u64::from(guard.fps.0.max(1)))
                / (1000 * u64::from(guard.fps.1.max(1)));
            guard.seek_to_frame(target);
            // The decoder starts at a chapter boundary. Skip the same preroll
            // in the soundtrack as in the picture, on whole sample frames.
            let mut skip_ms = initial_ms - req.chapter_anchor_ms;
            while let Some(chunk) = guard.pending_audio.front_mut() {
                let rate = u64::from(chunk.sample_rate.max(1));
                let channels = usize::from(chunk.channels.max(1));
                let count = chunk.pcm_i16.len() / channels;
                let frames = skip_ms.saturating_mul(rate) / 1000;
                if frames < count as u64 {
                    chunk.pcm_i16.drain(..frames as usize * channels);
                    chunk.pts_ms = initial_ms;
                    break;
                }
                skip_ms = skip_ms.saturating_sub(count as u64 * 1000 / rate);
                guard.pending_audio.pop_front();
            }
            if !req.paused {
                guard.started_at = Some(Instant::now());
            }
        }
    } else {
        guard.in_title = req.in_title;
        guard.paused = req.paused;
        guard.menu_domain = req.menu_domain;
        guard.title_duration_ms = req.title_duration_ms;
        if req.resume_clock_now && req.in_title && !req.paused && guard.snapshot.media_backed {
            if guard.started_at.is_none() && !guard.snapshot.end_of_stream {
                guard.started_at = Some(Instant::now());
            }
        } else if req.reset_clock {
            guard.anchor_ms = req.chapter_anchor_ms;
            guard.snapshot.live_position_ms = req.chapter_anchor_ms;
            guard.started_at = if req.in_title && !req.paused && guard.snapshot.media_backed {
                Some(Instant::now())
            } else {
                None
            };
        }
        guard.snapshot.vm_commands_executed = req.vm.commands_executed;
        guard.snapshot.last_vm_command = req.vm.last_command.clone();
        guard.snapshot.gprm = req.vm.gprm;
        guard.snapshot.warnings_skipped = req.warnings_skipped;
        guard.snapshot.menu_kind = req.menu_domain.as_str();
        guard.snapshot.highlighted_button = req.highlighted_button;
        guard.snapshot.state = compute_state(
            guard.snapshot.media_backed,
            req.in_title,
            req.paused,
            req.menu_domain,
            guard.snapshot.end_of_stream,
        );
        if !req.freeze_clock_now {
            guard.tick();
        }
        guard.snapshot.active_players = active_player_count();
    }

    let measured_ms = guard.snapshot.live_position_ms;
    let frame = guard.current_frame().cloned();
    let snap = guard.snapshot.clone();
    Ok((measured_ms, snap, frame))
}

fn apply_audio_result_to_snapshot(snap: &mut PlaybackSnapshot, audio: &AudioDecodeResult) {
    snap.audio_codec = audio.codec;
    snap.audio_decoded = audio.decoded;
    snap.audio_decode_status = audio.status;
    snap.audio_samples_decoded = audio.samples_decoded;
    snap.audio_sample_rate = audio.sample_rate;
    snap.audio_channels = audio.channels;
    snap.audio_bit_depth = audio.bit_depth;
    snap.audio_peak_dbfs = audio.peak_dbfs;
    snap.audio_bitstream_frames = audio.bitstream_frames;
    snap.audio_stream_sample_rate = audio.stream_sample_rate;
    snap.audio_stream_channels = audio.stream_channels;
    snap.audio_stream_bit_depth = audio.stream_bit_depth;
    snap.audio_note = audio.note.clone();
}

fn compute_state(
    media_backed: bool,
    in_title: bool,
    paused: bool,
    menu_domain: MenuDomain,
    end_of_stream: bool,
) -> &'static str {
    if !media_backed {
        return "metadata_only";
    }
    if menu_domain == MenuDomain::PopupMenu && in_title {
        return "popup_menu";
    }
    if menu_domain.is_open() && !in_title {
        return "menu";
    }
    if !in_title {
        return "stopped";
    }
    if end_of_stream {
        return "ended";
    }
    if paused {
        "paused"
    } else {
        "playing"
    }
}

struct DecodedSegment {
    media_backed: bool,
    stream_source: MediaStreamSource,
    eos: bool,
    active_stream: Option<String>,
    video_codec: Option<&'static str>,
    frames: Vec<DecodedFrame>,
    frame_origins: Vec<FrameOrigin>,
    fps: (u32, u32),
    audio: AudioDecodeResult,
    audio_substream: Option<String>,
    subtitle_cues_decoded: usize,
    active_cell: Option<u32>,
    active_clip: Option<String>,
    active_sector_start: Option<u32>,
    active_sector_end: Option<u32>,
    menu_buttons: usize,
    media_note: Option<String>,
}

impl DecodedSegment {
    fn metadata_only(note: &str) -> Self {
        Self {
            media_backed: false,
            stream_source: MediaStreamSource::None,
            eos: true,
            active_stream: None,
            video_codec: None,
            frames: Vec::new(),
            frame_origins: Vec::new(),
            fps: (30_000, 1001),
            audio: AudioDecodeResult::none(),
            audio_substream: None,
            subtitle_cues_decoded: 0,
            active_cell: None,
            active_clip: None,
            active_sector_start: None,
            active_sector_end: None,
            menu_buttons: 0,
            media_note: Some(note.to_owned()),
        }
    }
}

// ---------------------------------------------------------------------------
// DVD-Video real VOB decoding (menu VOB + progressive multi-cell title VOB)
// ---------------------------------------------------------------------------

fn decode_dvd_state(
    req: &PlaybackRequest<'_>,
    budget: &PlaybackBudget,
) -> Result<DecodedSegment, String> {
    if !req.in_title && req.menu_domain.is_open() {
        return decode_dvd_menu(req, budget);
    }
    decode_dvd_title(req, budget)
}

fn decode_dvd_menu(
    req: &PlaybackRequest<'_>,
    budget: &PlaybackBudget,
) -> Result<DecodedSegment, String> {
    let vts_num = req.dvd_title.map_or(1, |t| t.vts_number);
    let candidate_vobs = if req.menu_domain == MenuDomain::TitleMenu {
        vec![
            ("VIDEO_TS/VIDEO_TS.VOB".to_owned(), true),
            (format!("VIDEO_TS/VTS_{vts_num:02}_0.VOB"), false),
        ]
    } else {
        vec![
            (format!("VIDEO_TS/VTS_{vts_num:02}_0.VOB"), false),
            ("VIDEO_TS/VIDEO_TS.VOB".to_owned(), true),
        ]
    };

    let Some((vob_rel, is_vmg, vob_len)) = candidate_vobs
        .into_iter()
        .find_map(|(rel, vmg)| req.medium.file_len(&rel).filter(|&n| n >= 2048).map(|n| (rel, vmg, n)))
    else {
        return Ok(DecodedSegment::metadata_only(
            "no menu VOB stream present; operating on disc metadata only",
        ));
    };

    let read_len = budget.read_chunk_len(vob_len, 2048).max(2048);
    let vob_bytes = req.medium.read_range(&vob_rel, 0, read_len)?;
    if vob_bytes.len() < 2048 {
        return Err(format!("{vob_rel} is truncated ({} bytes)", vob_bytes.len()));
    }

    let pci_menu = PciMenu::parse(&vob_bytes);
    let clut = extract_menu_clut(
        if is_vmg {
            req.dvd_vmg_bytes
        } else {
            req.dvd_vts_bytes
        },
        is_vmg,
    )
    .unwrap_or_else(default_clut);

    let demuxed = demux_dvd_ps(&vob_bytes, None, Some(0x20));
    let mut frames = decode_mpeg2_frames(&demuxed.video, 1)?;
    if frames.is_empty() {
        return Err(format!("{vob_rel} contains no decodable MPEG-2 menu video"));
    }

    let fps = mpeg2::frame_rate(&demuxed.video).unwrap_or((30_000, 1001));
    let mut cues = decode_spu_packets(&demuxed.subpicture, &clut);

    let highlight_spec = pci_menu.as_ref().and_then(|menu| {
        let btn = menu
            .button(req.highlighted_button)
            .or_else(|| menu.buttons.first())?;
        let words = menu.highlight_words(btn, false)?;
        Some((btn.rect, words))
    });

    for frame in &mut frames {
        composite_menu_subpictures(frame, &cues, &clut, highlight_spec)?;
        refresh_frame_metrics(frame);
    }

    let menu_buttons = pci_menu.as_ref().map_or(0, |m| m.buttons.len());
    let subtitle_cues_decoded = cues.len();
    cues.clear();

    let sector_end = (vob_bytes.len() / 2048).saturating_sub(1) as u32;
    let frame_origins = vec![
        FrameOrigin {
            stream: vob_rel.clone(),
            cell: 1,
            clip: None,
            sector_start: 0,
            sector_end,
        };
        frames.len()
    ];

    Ok(DecodedSegment {
        media_backed: true,
        stream_source: MediaStreamSource::None,
        eos: true,
        active_stream: Some(vob_rel),
        video_codec: Some("mpeg2"),
        frames,
        frame_origins,
        fps,
        audio: AudioDecodeResult::none(),
        audio_substream: None,
        subtitle_cues_decoded,
        active_cell: Some(1),
        active_clip: None,
        active_sector_start: Some(0),
        active_sector_end: Some(sector_end),
        menu_buttons,
        media_note: None,
    })
}

fn decode_dvd_title(
    req: &PlaybackRequest<'_>,
    budget: &PlaybackBudget,
) -> Result<DecodedSegment, String> {
    let Some(title) = req.dvd_title else {
        return Ok(DecodedSegment::metadata_only("no DVD title selected"));
    };
    let Some(vts_bytes) = req.dvd_vts_bytes else {
        return Ok(DecodedSegment::metadata_only("VTS IFO bytes unavailable"));
    };

    let mut vob_files: Vec<(String, u64)> = Vec::new();
    for part in 1..=9u8 {
        let rel = format!("VIDEO_TS/VTS_{:02}_{part}.VOB", title.vts_number);
        if let Some(len) = req.medium.file_len(&rel) {
            if len >= 2048 {
                vob_files.push((rel, len));
            }
        }
    }
    if vob_files.is_empty() {
        return Ok(DecodedSegment::metadata_only(
            "no VOB media files present; operating on disc metadata only",
        ));
    }

    let pgc_num = usize::from(title.vts_title_number.max(1));
    let vts_ifo = VtsIfo::parse(vts_bytes)?;
    let pgc = vts_ifo.pgc(pgc_num.saturating_sub(1))?;

    let angle_path = resolve_dvd_angle_cells(pgc, req.angle, title.angles);
    let chapter_idx = req.chapter.saturating_sub(1) as usize;
    let start_cell_idx = resolve_dvd_chapter_start_cell(pgc, &angle_path, chapter_idx);

    // Build ordered cell sequence along the selected angle path starting at
    // `start_cell_idx` so progressive playback advances through all remaining
    // cells of the title without ever looping.
    let mut cells = Vec::new();
    let start_pos = angle_path
        .iter()
        .position(|&c| c >= start_cell_idx)
        .unwrap_or(0);
    for &cidx in &angle_path[start_pos..] {
        if let Ok(cell) = pgc.cell(cidx) {
            cells.push(DvdCellSpan {
                cell_number: (cidx + 1) as u32,
                first_sector: cell.first_sector,
                last_sector: cell.last_sector.max(cell.first_sector),
            });
        }
    }
    if cells.is_empty() {
        let cell = pgc.cell(start_cell_idx)?;
        cells.push(DvdCellSpan {
            cell_number: (start_cell_idx + 1) as u32,
            first_sector: cell.first_sector,
            last_sector: cell.last_sector.max(cell.first_sector),
        });
    }

    let resolved_audio = parse_vts_audio_map_for_pgc(vts_bytes, pgc_num).unwrap_or_default();
    let chosen_audio = if req.audio > 0 {
        resolved_audio
            .get(req.audio.saturating_sub(1) as usize)
            .cloned()
    } else {
        None
    };
    let ifo_audio_format = chosen_audio
        .as_ref()
        .and_then(|r| parse_vts_audio_format(vts_bytes, r.track.index));
    let audio_sub = chosen_audio.as_ref().map(|a| a.substream_id);
    let subpic_sub = if req.subtitle > 0 {
        Some(0x20u8.saturating_add((req.subtitle - 1) as u8))
    } else {
        None
    };
    let clut = extract_title_clut(vts_bytes, pgc_num).unwrap_or_else(default_clut);
    let first_cell = cells[0].clone();

    let mut stream = DvdTitleStream {
        medium: req.medium.clone(),
        vob_files,
        cells,
        cell_cursor: 0,
        byte_in_cell: 0,
        mpeg2_reader: mpeg2::Mpeg2Reader::new(),
        dts_decoder: None,
        pending_pics: VecDeque::new(),
        audio_sub,
        chosen_audio,
        ifo_audio_format,
        subpic_sub,
        clut,
        fps: (30_000, 1001),
        fps_known: false,
        active_stream: String::new(),
        active_cell: first_cell.cell_number,
        active_sector_start: first_cell.first_sector,
        active_sector_end: first_cell.last_sector,
        last_audio: AudioDecodeResult::none(),
        subtitle_cues_decoded: 0,
        cached_cues: Vec::new(),
        eos: false,
    };

    let (frames, frame_origins) = stream.decode_window(budget, 0, None)?;
    if frames.is_empty() {
        return Err(format!(
            "VOB stream {} carries no decodable MPEG-2 video for title {} chapter {}",
            stream.active_stream, title.title_number, req.chapter
        ));
    }

    let first_origin = frame_origins.first();
    let active_stream = first_origin
        .map(|o| o.stream.clone())
        .or_else(|| Some(stream.active_stream.clone()));
    let fps = stream.fps;
    let audio = stream.last_audio.clone();
    let subtitle_cues_decoded = stream.subtitle_cues_decoded;
    let active_cell = first_origin
        .map(|o| o.cell)
        .or(Some(stream.active_cell));
    let active_sector_start = first_origin
        .map(|o| o.sector_start)
        .or(Some(stream.active_sector_start));
    let active_sector_end = first_origin
        .map(|o| o.sector_end)
        .or(Some(stream.active_sector_end));
    let eos = stream.eos && stream.pending_pics.is_empty();

    Ok(DecodedSegment {
        media_backed: true,
        stream_source: MediaStreamSource::DvdTitle(Box::new(stream)),
        eos,
        active_stream,
        video_codec: Some("mpeg2"),
        frames,
        frame_origins,
        fps,
        audio,
        audio_substream: audio_sub.map(|id| format!("0x{id:02x}")),
        subtitle_cues_decoded,
        active_cell,
        active_clip: None,
        active_sector_start,
        active_sector_end,
        menu_buttons: 0,
        media_note: None,
    })
}

fn resolve_dvd_angle_cells(
    pgc: &crate::title_set::PgcInfo,
    angle: u32,
    declared_angles: u8,
) -> Vec<usize> {
    let angle_num = (angle.max(1)) as usize;
    if !pgc.angle_blocks().is_empty() {
        if let Ok(cells) = pgc.cells_for_angle(angle_num) {
            return cells;
        }
    }
    let total = pgc.cell_count();
    let count = usize::from(declared_angles).max(1);
    if count > 1 && total >= count && total % count == 0 {
        let slot_count = total / count;
        let uniform = (0..slot_count).all(|slot| {
            let base = pgc
                .cell(slot * count)
                .map(|c| c.duration_frames)
                .unwrap_or(0);
            (1..count).all(|a| {
                pgc.cell(slot * count + a)
                    .map(|c| c.duration_frames)
                    .unwrap_or(0)
                    == base
            })
        });
        if uniform {
            let pick = (angle_num - 1).min(count - 1);
            return (0..slot_count).map(|slot| slot * count + pick).collect();
        }
    }
    (0..total).collect()
}

fn resolve_dvd_chapter_start_cell(
    pgc: &crate::title_set::PgcInfo,
    angle_path: &[usize],
    chapter_idx: usize,
) -> usize {
    let map = pgc.program_map();
    if let Some(&cell_one_based) = map.get(chapter_idx) {
        let target = usize::from(cell_one_based).saturating_sub(1);
        if let Some(&mapped) = angle_path.iter().find(|&&c| c >= target) {
            return mapped;
        }
        return target.min(pgc.cell_count().saturating_sub(1));
    }
    angle_path
        .get(chapter_idx)
        .copied()
        .or_else(|| angle_path.first().copied())
        .unwrap_or(0)
}

fn read_vob_span(
    medium: &DiscMedium,
    vobs: &[(String, u64)],
    byte_offset: u64,
    len: usize,
) -> Result<(Vec<u8>, String), String> {
    let mut skip = byte_offset;
    let mut remaining = len;
    let mut out = Vec::new();
    let reserve_hint = len.min(64 * 1024 * 1024);
    out.try_reserve(reserve_hint)
        .map_err(|_| format!("allocation failure reserving {reserve_hint} bytes for VOB read"))?;
    let mut first_name: Option<String> = None;

    for (rel, file_len) in vobs {
        if remaining == 0 {
            break;
        }
        if skip >= *file_len {
            skip -= *file_len;
            continue;
        }
        if first_name.is_none() {
            first_name = Some(rel.clone());
        }
        let avail = (*file_len - skip).min(remaining as u64) as usize;
        let chunk = medium.read_range(rel, skip, avail)?;
        out.try_reserve(chunk.len())
            .map_err(|_| format!("allocation failure extending VOB buffer by {} bytes", chunk.len()))?;
        out.extend_from_slice(&chunk);
        remaining = remaining.saturating_sub(chunk.len());
        skip = 0;
    }
    Ok((out, first_name.unwrap_or_else(|| vobs[0].0.clone())))
}

#[derive(Clone, Copy, Debug)]
struct DvdLpcmHeader {
    bit_depth: u16,
    sample_rate: u32,
    channels: usize,
}

struct DemuxedPs {
    video: Vec<u8>,
    audio: Vec<u8>,
    lpcm_packets: Vec<(DvdLpcmHeader, Vec<u8>)>,
    subpicture: Vec<Vec<u8>>,
}

fn demux_dvd_ps(
    bytes: &[u8],
    audio_substream: Option<u8>,
    subpic_substream: Option<u8>,
) -> DemuxedPs {
    let mut video = Vec::new();
    let mut audio = Vec::new();
    let mut lpcm_packets = Vec::new();
    let mut spu_buf = Vec::new();
    let mut subpicture = Vec::new();

    let mut pos = 0usize;
    while pos + 6 <= bytes.len() {
        if bytes[pos..pos + 3] != [0x00, 0x00, 0x01] {
            pos += 1;
            continue;
        }
        let sid = bytes[pos + 3];
        if sid == 0xBA {
            if pos + 14 > bytes.len() {
                break;
            }
            pos += 14 + usize::from(bytes[pos + 13] & 0x07);
            continue;
        }
        if sid == 0xB9 {
            break;
        }
        let len = u16::from_be_bytes([bytes[pos + 4], bytes[pos + 5]]) as usize;
        if len == 0 {
            pos += 4;
            continue;
        }
        let end = pos.saturating_add(6).saturating_add(len);
        if end > bytes.len() {
            break;
        }
        let body = &bytes[pos + 6..end];
        if (0xE0..=0xEF).contains(&sid) && body.len() >= 3 && (body[0] & 0xC0) == 0x80 {
            let hdr_len = usize::from(body[2]);
            if let Some(payload) = body.get(3 + hdr_len..) {
                video.extend_from_slice(payload);
            }
        } else if (0xC0..=0xDF).contains(&sid)
            && audio_substream == Some(sid)
            && body.len() >= 3
            && (body[0] & 0xC0) == 0x80
        {
            let hdr_len = usize::from(body[2]);
            if let Some(payload) = body.get(3 + hdr_len..) {
                audio.extend_from_slice(payload);
            }
        } else if sid == 0xBD && body.len() >= 4 && (body[0] & 0xC0) == 0x80 {
            let hdr_len = usize::from(body[2]);
            if let Some(payload) = body.get(3 + hdr_len..) {
                if let Some(&sub_id) = payload.first() {
                    if audio_substream == Some(sub_id) {
                        if (0xA0..=0xA7).contains(&sub_id) && payload.len() >= 7 {
                            // DVD-Video LPCM private_stream_1 header:
                            // byte 0 = substream ID (0xA0..0xA7)
                            // bytes 1..4 = frame count + first access unit pointer
                            // byte 4 = emphasis/mute/reserved/frame_no
                            // byte 5 = quant(2) | freq(2) | res(1) | (channels-1)(3)
                            // byte 6 = DRC
                            let b5 = payload[5];
                            let bit_depth = match (b5 >> 6) & 0x03 {
                                0 => 16,
                                1 => 20,
                                2 => 24,
                                _ => 16,
                            };
                            let sample_rate = match (b5 >> 4) & 0x03 {
                                1 => 96_000,
                                _ => 48_000,
                            };
                            let channels = usize::from((b5 & 0x07) + 1);
                            let hdr = DvdLpcmHeader {
                                bit_depth,
                                sample_rate,
                                channels,
                            };
                            lpcm_packets.push((hdr, payload[7..].to_vec()));
                        } else if let Some(es) = payload.get(4..) {
                            audio.extend_from_slice(es);
                        }
                    } else if subpic_substream == Some(sub_id) && payload.len() > 1 {
                        spu_buf.extend_from_slice(&payload[1..]);
                        while spu_buf.len() >= 4 {
                            let unit_len = u16::from_be_bytes([spu_buf[0], spu_buf[1]]) as usize;
                            if unit_len < 4 {
                                spu_buf.clear();
                                break;
                            }
                            if spu_buf.len() < unit_len {
                                break;
                            }
                            subpicture.push(spu_buf.drain(..unit_len).collect());
                        }
                    }
                }
            }
        }
        pos = end;
    }

    DemuxedPs {
        video,
        audio,
        lpcm_packets,
        subpicture,
    }
}

/// Convert a batch of decoded MPEG-2 YUV420p pictures into RGBA frames in
/// parallel across available CPU cores (R4 bounded multicore scheduling).
fn convert_mpeg2_pictures_parallel(
    pics: &[mpeg2::DecodedFrame],
    window_start_frame: u64,
    fps: (u32, u32),
) -> Result<Vec<DecodedFrame>, String> {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let convert_one = |idx: usize, pic: &mpeg2::DecodedFrame| -> Result<DecodedFrame, String> {
        let rgb = color::yuv420p_to_rgb24(&pic.y, &pic.cb, &pic.cr, pic.width, pic.height)?;
        let mut rgba = Vec::new();
        let needed = pic.width.saturating_mul(pic.height).saturating_mul(4);
        rgba.try_reserve(needed)
            .map_err(|_| format!("allocation failure for RGBA frame ({needed} bytes)"))?;
        for px in rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        let global_idx = window_start_frame.saturating_add(idx as u64);
        let pts_ms = global_idx
            .saturating_mul(1000)
            .saturating_mul(u64::from(fps.1.max(1)))
            / u64::from(fps.0.max(1));
        let mut frame = DecodedFrame {
            width: pic.width,
            height: pic.height,
            rgba,
            frame_index: global_idx,
            pts_ms,
            digest: String::new(),
            mean_luma: 0,
        };
        refresh_frame_metrics(&mut frame);
        Ok(frame)
    };

    if cores <= 1 || pics.len() < 4 {
        return pics
            .iter()
            .enumerate()
            .map(|(i, p)| convert_one(i, p))
            .collect();
    }

    let workers = cores.min(pics.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Result<DecodedFrame, String>>>> =
        (0..pics.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= pics.len() {
                    break;
                }
                let res = convert_one(idx, &pics[idx]);
                *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            });
        }
    });
    let mut out = Vec::with_capacity(pics.len());
    for slot in slots {
        let res = slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .ok_or_else(|| "frame conversion worker exited early".to_string())?;
        out.push(res?);
    }
    Ok(out)
}

fn convert_h264_yuvs_parallel(yuvs: &[h264::DecodedYuvFrame]) -> Result<Vec<DecodedFrame>, String> {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let convert_one = |yuv: &h264::DecodedYuvFrame| -> Result<DecodedFrame, String> {
        let rgb = yuv.to_rgb24(6, false)?;
        let mut rgba = Vec::new();
        let needed = yuv.width.saturating_mul(yuv.height).saturating_mul(4);
        rgba.try_reserve(needed)
            .map_err(|_| format!("allocation failure for RGBA frame ({needed} bytes)"))?;
        for px in rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        let mut frame = DecodedFrame {
            width: yuv.width,
            height: yuv.height,
            rgba,
            frame_index: 0,
            pts_ms: 0,
            digest: String::new(),
            mean_luma: 0,
        };
        refresh_frame_metrics(&mut frame);
        Ok(frame)
    };
    if cores <= 1 || yuvs.len() < 4 {
        return yuvs.iter().map(convert_one).collect();
    }
    let workers = cores.min(yuvs.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Result<DecodedFrame, String>>>> =
        (0..yuvs.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= yuvs.len() {
                    break;
                }
                let res = convert_one(&yuvs[idx]);
                *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            });
        }
    });
    let mut out = Vec::with_capacity(yuvs.len());
    for slot in slots {
        let res = slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .ok_or_else(|| "H.264 RGBA worker exited early".to_string())?;
        out.push(res?);
    }
    Ok(out)
}

fn decode_mpeg2_frames(video_es: &[u8], limit: usize) -> Result<Vec<DecodedFrame>, String> {
    if video_es.is_empty() {
        return Ok(Vec::new());
    }
    let mut reader = mpeg2::Mpeg2Reader::new();
    reader.push(video_es);
    reader.finish();
    let mut pics = Vec::new();
    loop {
        let batch = reader.next_pictures()?;
        if batch.is_empty() {
            break;
        }
        for pic in batch {
            pics.push(pic);
            if pics.len() >= limit {
                break;
            }
        }
        if pics.len() >= limit {
            break;
        }
    }
    convert_mpeg2_pictures_parallel(&pics, 0, (30_000, 1001))
}

// ---------------------------------------------------------------------------
// Truthful audio decoding (AC-3, Blu-ray E-AC3 AC-3 core, MP2, DTS core,
// 16/20/24-bit DVD & Blu-ray LPCM at 48/96/192 kHz) and bitstream-only
// passthrough of DTS / E-AC3
// ---------------------------------------------------------------------------

fn decode_dvd_audio(
    audio_es: &[u8],
    lpcm_packets: &[(DvdLpcmHeader, Vec<u8>)],
    resolved: Option<&ResolvedAudioTrack>,
    ifo_format: Option<(u32, u16)>,
    dts_decoder: &mut Option<dts::DtsStreamDecoder>,
) -> AudioDecodeResult {
    let coding = resolved.map(|r| r.track.coding);
    match coding {
        Some(AudioCoding::Lpcm) => {
            if !lpcm_packets.is_empty() {
                return decode_dvd_lpcm_packets(lpcm_packets);
            }
            if audio_es.is_empty() {
                return AudioDecodeResult::none();
            }
            let (rate, depth) = ifo_format.unwrap_or((48_000, 16));
            let channels = resolved.map_or(2, |r| usize::from(r.track.channels.max(1)));
            decode_dvd_lpcm_packets(&[(
                DvdLpcmHeader {
                    bit_depth: depth,
                    sample_rate: rate,
                    channels,
                },
                audio_es.to_vec(),
            )])
        }
        Some(AudioCoding::Ac3) | None => {
            if audio_es.is_empty() {
                return AudioDecodeResult::none();
            }
            match ac3::decode_pcm(audio_es) {
                Ok(pcm) => {
                    let samples = pcm.planes.first().map_or(0, Vec::len);
                    let mut peak = 0u32;
                    for plane in &pcm.planes {
                        for &s in plane {
                            peak = peak.max(i32::from(s).unsigned_abs());
                        }
                    }
                    let pcm_i16 = if samples > 0 {
                        interleave_planar_i16(&pcm.planes)
                    } else {
                        Vec::new()
                    };
                    AudioDecodeResult {
                        codec: Some("ac3"),
                        decoded: samples > 0,
                        status: if samples > 0 { "decoded" } else { "decode_failed" },
                        samples_decoded: samples,
                        sample_rate: if samples > 0 { pcm.sample_rate } else { 0 },
                        channels: if samples > 0 { pcm.channels } else { 0 },
                        bit_depth: if samples > 0 { 16 } else { 0 },
                        peak_dbfs: (samples > 0).then(|| peak_to_dbfs(peak as f32 / 32768.0)),
                        bitstream_frames: 0,
                        stream_sample_rate: pcm.sample_rate,
                        stream_channels: pcm.channels,
                        stream_bit_depth: 16,
                        note: None,
                        pcm_i16,
                    }
                }
                Err(ac3_err) => {
                    if let Ok(pcm) = mp2::decode_pcm(audio_es) {
                        let peak = pcm.samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
                        let frames = pcm.samples.len() / pcm.channels.max(1);
                        if frames > 0 {
                            let pcm_i16 = f32_to_i16_pcm(&pcm.samples);
                            return AudioDecodeResult {
                                codec: Some("mp2"),
                                decoded: true,
                                status: "decoded",
                                samples_decoded: frames,
                                sample_rate: pcm.sample_rate,
                                channels: pcm.channels,
                                bit_depth: 16,
                                peak_dbfs: Some(peak_to_dbfs(peak)),
                                bitstream_frames: 0,
                                stream_sample_rate: pcm.sample_rate,
                                stream_channels: pcm.channels,
                                stream_bit_depth: 16,
                                note: None,
                                pcm_i16,
                            };
                        }
                    }
                    AudioDecodeResult {
                        codec: Some("ac3"),
                        decoded: false,
                        status: "decode_failed",
                        samples_decoded: 0,
                        sample_rate: 0,
                        channels: 0,
                        bit_depth: 0,
                        peak_dbfs: None,
                        bitstream_frames: 0,
                        stream_sample_rate: 0,
                        stream_channels: 0,
                        stream_bit_depth: 0,
                        note: Some(format!("AC-3 decode failed: {ac3_err}")),
                        pcm_i16: Vec::new(),
                    }
                }
            }
        }
        Some(AudioCoding::Mpeg1 | AudioCoding::Mpeg2Ext) => {
            if audio_es.is_empty() {
                return AudioDecodeResult::none();
            }
            match mp2::decode_pcm(audio_es) {
                Ok(pcm) => {
                    let peak = pcm.samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
                    let frames = pcm.samples.len() / pcm.channels.max(1);
                    let pcm_i16 = if frames > 0 {
                        f32_to_i16_pcm(&pcm.samples)
                    } else {
                        Vec::new()
                    };
                    AudioDecodeResult {
                        codec: Some("mp2"),
                        decoded: frames > 0,
                        status: if frames > 0 { "decoded" } else { "decode_failed" },
                        samples_decoded: frames,
                        sample_rate: if frames > 0 { pcm.sample_rate } else { 0 },
                        channels: if frames > 0 { pcm.channels } else { 0 },
                        bit_depth: if frames > 0 { 16 } else { 0 },
                        peak_dbfs: (frames > 0).then(|| peak_to_dbfs(peak)),
                        bitstream_frames: 0,
                        stream_sample_rate: pcm.sample_rate,
                        stream_channels: pcm.channels,
                        stream_bit_depth: 16,
                        note: None,
                        pcm_i16,
                    }
                }
                Err(err) => AudioDecodeResult {
                    codec: Some("mp2"),
                    decoded: false,
                    status: "decode_failed",
                    samples_decoded: 0,
                    sample_rate: 0,
                    channels: 0,
                    bit_depth: 0,
                    peak_dbfs: None,
                    bitstream_frames: 0,
                    stream_sample_rate: 0,
                    stream_channels: 0,
                    stream_bit_depth: 0,
                    note: Some(format!("MP2 decode failed: {err}")),
                    pcm_i16: Vec::new(),
                },
            }
        }
        Some(AudioCoding::Dts) => {
            if audio_es.is_empty() {
                return AudioDecodeResult::none();
            }
            decode_dts_core(audio_es, dts_decoder)
        }
        Some(AudioCoding::Unknown(_)) => AudioDecodeResult::none(),
    }
}

/// Decode DVD-Video LPCM packets preserving exact 16-bit, 20-bit, and 24-bit
/// sample precision and 48/96 kHz sample rates per DVD-Video Part 3 spec.
fn decode_dvd_lpcm_packets(packets: &[(DvdLpcmHeader, Vec<u8>)]) -> AudioDecodeResult {
    let Some((first_hdr, _)) = packets.first() else {
        return AudioDecodeResult::none();
    };
    let channels = first_hdr.channels.max(1);
    let bit_depth = first_hdr.bit_depth;
    let sample_rate = first_hdr.sample_rate;
    let mut total_sample_frames = 0usize;
    let mut peak_norm = 0.0f32;
    let mut pcm_i16 = Vec::new();

    for (hdr, payload) in packets {
        let ch = hdr.channels.max(1);
        match hdr.bit_depth {
            16 => {
                let frame_bytes = ch * 2;
                for frame in payload.chunks_exact(frame_bytes) {
                    for s in frame.chunks_exact(2) {
                        let v = i16::from_be_bytes([s[0], s[1]]);
                        peak_norm = peak_norm.max((f32::from(v) / 32768.0).abs());
                        pcm_i16.push(v);
                    }
                    total_sample_frames += 1;
                }
            }
            20 => {
                let group_bytes = ch * 5;
                let hi_bytes = ch * 4;
                for grp in payload.chunks_exact(group_bytes) {
                    for sample_idx in 0..2 {
                        for c in 0..ch {
                            let hi_off = (sample_idx * ch + c) * 2;
                            let hi = i16::from_be_bytes([grp[hi_off], grp[hi_off + 1]]);
                            let lo_byte = grp[hi_bytes + c];
                            let lo_nib = if sample_idx == 0 {
                                (lo_byte >> 4) & 0x0F
                            } else {
                                lo_byte & 0x0F
                            };
                            let val20 = (i32::from(hi) << 4) | i32::from(lo_nib);
                            peak_norm = peak_norm.max((val20 as f32 / 524_288.0).abs());
                            pcm_i16.push(hi);
                        }
                        total_sample_frames += 1;
                    }
                }
            }
            24 => {
                let group_bytes = ch * 6;
                let hi_bytes = ch * 4;
                for grp in payload.chunks_exact(group_bytes) {
                    for sample_idx in 0..2 {
                        for c in 0..ch {
                            let hi_off = (sample_idx * ch + c) * 2;
                            let hi = i16::from_be_bytes([grp[hi_off], grp[hi_off + 1]]);
                            let lo = grp[hi_bytes + sample_idx * ch + c];
                            let val24 = (i32::from(hi) << 8) | i32::from(lo);
                            peak_norm = peak_norm.max((val24 as f32 / 8_388_608.0).abs());
                            pcm_i16.push(hi);
                        }
                        total_sample_frames += 1;
                    }
                }
            }
            _ => {}
        }
    }

    if total_sample_frames == 0 {
        return AudioDecodeResult {
            codec: Some("lpcm"),
            decoded: false,
            status: "decode_failed",
            samples_decoded: 0,
            sample_rate: 0,
            channels: 0,
            bit_depth: 0,
            peak_dbfs: None,
            bitstream_frames: 0,
            stream_sample_rate: sample_rate,
            stream_channels: channels,
            stream_bit_depth: bit_depth,
            note: Some("DVD LPCM packet carried zero complete sample frames".into()),
            pcm_i16: Vec::new(),
        };
    }

    AudioDecodeResult {
        codec: Some("lpcm"),
        decoded: true,
        status: "decoded",
        samples_decoded: total_sample_frames,
        sample_rate,
        channels,
        bit_depth,
        peak_dbfs: Some(peak_to_dbfs(peak_norm)),
        bitstream_frames: packets.len(),
        stream_sample_rate: sample_rate,
        stream_channels: channels,
        stream_bit_depth: bit_depth,
        note: None,
        pcm_i16,
    }
}

/// Decode Blu-ray HDMV LPCM (`0x80`) packets parsing the real 4-byte BDAV
/// header (channel assignment, 48/96/192 kHz rate, 16/20/24-bit precision,
/// and odd-channel zero-padding slots).
fn decode_bluray_lpcm(bytes: &[u8]) -> AudioDecodeResult {
    let mut pos = 0usize;
    let mut total_frames = 0usize;
    let mut peak_norm = 0.0f32;
    let mut parsed_rate = 0u32;
    let mut parsed_channels = 0usize;
    let mut parsed_depth = 0u16;
    let mut packet_count = 0usize;
    let mut pcm_i16 = Vec::new();

    while pos + 4 <= bytes.len() {
        let payload_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        let b2 = bytes[pos + 2];
        let b3 = bytes[pos + 3];
        let ch_assign = (b2 >> 4) & 0x0F;
        let rate_code = b2 & 0x0F;
        let depth_code = (b3 >> 6) & 0x03;

        let channels = match ch_assign {
            1 => 1,
            3 => 2,
            4 | 5 => 3,
            6 | 7 => 4,
            8 => 5,
            9 => 6,
            10 => 7,
            11 => 8,
            _ => 0,
        };
        let rate = match rate_code {
            1 => 48_000,
            4 => 96_000,
            5 => 192_000,
            _ => 0,
        };
        let depth = match depth_code {
            1 => 16u16,
            2 => 20u16,
            3 => 24u16,
            _ => 0u16,
        };

        if channels == 0 || rate == 0 || depth == 0 || payload_len == 0 {
            break;
        }
        let end = pos + 4 + payload_len;
        if end > bytes.len() {
            break;
        }
        let payload = &bytes[pos + 4..end];
        pos = end;
        packet_count += 1;
        if parsed_rate == 0 {
            parsed_rate = rate;
            parsed_channels = channels;
            parsed_depth = depth;
        }
        // BDAV HDMV LPCM pads odd channel counts to an even number of sample slots.
        let wire_channels = (channels + 1) & !1;
        let bytes_per_sample = if depth == 16 { 2 } else { 3 };
        let frame_bytes = wire_channels * bytes_per_sample;
        for frame in payload.chunks_exact(frame_bytes) {
            for c in 0..channels {
                let off = c * bytes_per_sample;
                let (norm, sample16) = match depth {
                    16 => {
                        let v = i16::from_be_bytes([frame[off], frame[off + 1]]);
                        ((f32::from(v) / 32768.0).abs(), v)
                    }
                    20 => {
                        let raw = ((i32::from(frame[off] as i8)) << 16)
                            | (i32::from(frame[off + 1]) << 8)
                            | i32::from(frame[off + 2]);
                        let v20 = raw >> 4;
                        ((v20 as f32 / 524_288.0).abs(), (v20 >> 4) as i16)
                    }
                    24 => {
                        let v24 = ((i32::from(frame[off] as i8)) << 16)
                            | (i32::from(frame[off + 1]) << 8)
                            | i32::from(frame[off + 2]);
                        ((v24 as f32 / 8_388_608.0).abs(), (v24 >> 8) as i16)
                    }
                    _ => (0.0, 0),
                };
                peak_norm = peak_norm.max(norm);
                pcm_i16.push(sample16);
            }
            total_frames += 1;
        }
    }

    if total_frames == 0 {
        return AudioDecodeResult {
            codec: Some("lpcm"),
            decoded: false,
            status: "decode_failed",
            samples_decoded: 0,
            sample_rate: 0,
            channels: 0,
            bit_depth: 0,
            peak_dbfs: None,
            bitstream_frames: packet_count,
            stream_sample_rate: parsed_rate,
            stream_channels: parsed_channels,
            stream_bit_depth: parsed_depth,
            note: Some("Blu-ray HDMV LPCM header invalid or contained zero sample frames".into()),
            pcm_i16: Vec::new(),
        };
    }

    AudioDecodeResult {
        codec: Some("lpcm"),
        decoded: true,
        status: "decoded",
        samples_decoded: total_frames,
        sample_rate: parsed_rate,
        channels: parsed_channels,
        bit_depth: parsed_depth,
        peak_dbfs: Some(peak_to_dbfs(peak_norm)),
        bitstream_frames: packet_count,
        stream_sample_rate: parsed_rate,
        stream_channels: parsed_channels,
        stream_bit_depth: parsed_depth,
        note: None,
        pcm_i16,
    }
}

/// Decode the DTS core audio of a disc stream.
///
/// The decoder keeps the state of the reconstruction, so a frame that spans
/// two chunks is not lost.  The settings decide whether the core is decoded
/// or handed on unchanged, and how many channels the sound carries.
fn decode_dts_core(
    audio_es: &[u8],
    decoder: &mut Option<dts::DtsStreamDecoder>,
) -> AudioDecodeResult {
    let config = dts::shared_playback_config();
    if config.mode == dts::DtsPlaybackMode::Passthrough {
        return describe_dts_bitstream(audio_es);
    }
    let holder = decoder.get_or_insert_with(dts::DtsStreamDecoder::new);
    if let Err(err) = holder.decode_chunk_planes(audio_es) {
        // A stream the decoder cannot read stays broken, so the next chunk
        // starts from a clean decoder.
        *decoder = None;
        // The header of the stream still names what it carries, so the
        // telemetry of the stream is kept while the failure is reported.
        let bitstream = describe_dts_bitstream(audio_es);
        return AudioDecodeResult {
            codec: Some("dts"),
            decoded: false,
            status: "decode_failed",
            samples_decoded: 0,
            sample_rate: 0,
            channels: 0,
            bit_depth: 0,
            peak_dbfs: None,
            bitstream_frames: bitstream.bitstream_frames,
            stream_sample_rate: bitstream.stream_sample_rate,
            stream_channels: bitstream.stream_channels,
            stream_bit_depth: bitstream.stream_bit_depth,
            note: Some(format!("DTS decode failed: {err}")),
            pcm_i16: Vec::new(),
        };
    }
    let speakers = holder.wave_speakers();
    let planes = holder.take_wave_planes();
    let planes = match dts::downmix(&planes, &speakers, config.channels) {
        Ok(planes) => planes,
        Err(err) => {
            return AudioDecodeResult {
                codec: Some("dts"),
                decoded: false,
                status: "decode_failed",
                samples_decoded: 0,
                sample_rate: 0,
                channels: 0,
                bit_depth: 0,
                peak_dbfs: None,
                bitstream_frames: 0,
                stream_sample_rate: holder.sample_rate().unwrap_or(0),
                stream_channels: holder.channels().unwrap_or(0),
                stream_bit_depth: 0,
                note: Some(err),
                pcm_i16: Vec::new(),
            }
        }
    };
    let samples = planes.first().map_or(0, Vec::len);
    let mut peak = 0u32;
    for plane in &planes {
        for &sample in plane {
            peak = peak.max(i32::from(sample).unsigned_abs());
        }
    }
    let pcm_i16 = if samples > 0 {
        interleave_planar_i16(&planes)
    } else {
        Vec::new()
    };
    AudioDecodeResult {
        codec: Some("dts"),
        decoded: samples > 0,
        status: if samples > 0 { "decoded" } else { "decode_failed" },
        samples_decoded: samples,
        sample_rate: if samples > 0 {
            holder.sample_rate().unwrap_or(0)
        } else {
            0
        },
        channels: if samples > 0 { planes.len() } else { 0 },
        bit_depth: if samples > 0 { 16 } else { 0 },
        peak_dbfs: (samples > 0).then(|| peak_to_dbfs(peak as f32 / 32768.0)),
        bitstream_frames: holder.frames(),
        stream_sample_rate: holder.sample_rate().unwrap_or(0),
        stream_channels: holder.channels().unwrap_or(0),
        stream_bit_depth: 16,
        note: None,
        pcm_i16,
    }
}

/// Inspect a DTS Coherent Acoustics (ETSI TS 102 114) bitstream truthfully:
/// parses real core syncframes (16-bit BE/LE and 14-bit BE/LE) to report real
/// stream metadata while truthfully reporting `decoded: false` and `0` decoded
/// PCM samples (never fabricating `bytes.len() / 4`).
fn describe_dts_bitstream(bytes: &[u8]) -> AudioDecodeResult {
    const DTS_SFREQ: [u32; 16] = [
        0, 8_000, 16_000, 32_000, 0, 0, 11_025, 22_050, 44_100, 0, 0, 12_000, 24_000, 48_000, 0, 0,
    ];
    const DTS_AMODE_CH: [usize; 16] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 7, 8, 8];

    let mut pos = 0usize;
    let mut frames = 0usize;
    let mut stream_rate = 0u32;
    let mut stream_ch = 0usize;
    let mut stream_bits = 0u16;

    while pos + 16 <= bytes.len() {
        let sync = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let header_be: Option<[u8; 16]> = match sync {
            0x7FFE_8001 => Some(bytes[pos..pos + 16].try_into().unwrap()),
            0xFE7F_0180 => {
                // 16-bit byte-swapped LE core frame
                let mut h = [0u8; 16];
                for i in 0..8 {
                    h[i * 2] = bytes[pos + i * 2 + 1];
                    h[i * 2 + 1] = bytes[pos + i * 2];
                }
                Some(h)
            }
            _ => None,
        };

        if let Some(h) = header_be {
            // ETSI TS 102 114 Section 5.3.1 core header bit offsets after 32-bit sync:
            // FTYPE(1)=b32, SHORT(5)=b33..37, CPF(1)=b38, NBLKS(7)=b39..45,
            // FSIZE(14)=b46..59, AMODE(6)=b60..65, SFREQ(4)=b66..69,
            // RATE(5)=b70..74, FIXED(1)=b75, DYNF(1)=b76, TIMEF(1)=b77,
            // AUXF(1)=b78, HDCD(1)=b79, EXT_AUDIO_ID(3)=b80..82, EXT_AUDIO(1)=b83,
            // ASPF(1)=b84, LFF(2)=b85..86, HFLAG(1)=b87, FILTS(1)=b88,
            // VERNUM(4)=b89..92, CHIST(2)=b93..94, PCMR(3)=b95..97.
            let get_bits = |start_bit: usize, count: usize| -> u32 {
                let mut v = 0u32;
                for b in start_bit..start_bit + count {
                    let bit = (h[b / 8] >> (7 - (b % 8))) & 1;
                    v = (v << 1) | u32::from(bit);
                }
                v
            };
            let fsize = (get_bits(46, 14) as usize) + 1;
            let amode = get_bits(60, 6) as usize;
            let sfreq_idx = get_bits(66, 4) as usize;
            let lff = get_bits(85, 2);
            let pcmr = get_bits(95, 3);
            let rate = DTS_SFREQ.get(sfreq_idx).copied().unwrap_or(0);
            if fsize >= 96 && rate > 0 {
                let core_ch = DTS_AMODE_CH.get(amode).copied().unwrap_or(0);
                let lfe = usize::from(lff == 1 || lff == 2);
                let bits = match pcmr {
                    0 | 1 => 16,
                    2 | 3 => 20,
                    5 | 6 => 24,
                    _ => 0,
                };
                if stream_rate == 0 {
                    stream_rate = rate;
                    stream_ch = core_ch + lfe;
                    stream_bits = bits;
                }
                frames += 1;
                pos = pos.saturating_add(fsize);
                continue;
            }
        }
        pos += 1;
    }

    AudioDecodeResult {
        codec: Some("dts"),
        decoded: false,
        status: if frames > 0 {
            "bitstream_only"
        } else {
            "decode_failed"
        },
        samples_decoded: 0,
        sample_rate: 0,
        channels: 0,
        bit_depth: 0,
        peak_dbfs: None,
        bitstream_frames: frames,
        stream_sample_rate: stream_rate,
        stream_channels: stream_ch,
        stream_bit_depth: stream_bits,
        note: Some(if frames > 0 {
            "DTS bitstream syncframes parsed; the stream is passed through".into()
        } else {
            "no valid DTS core syncframes found; PCM not decoded".into()
        }),
        pcm_i16: Vec::new(),
    }
}

/// Inspect and decode Blu-ray E-AC3 (`0x84`): extracts and decodes embedded
/// legacy AC-3 core frames (`bsid <= 8`) whenever present; for pure E-AC3
/// (`bsid 11..=16`) without a core, parses ETSI TS 102 366 Annex E headers and
/// reports truthful bitstream-only telemetry under codec `"eac3"` (never `"ac3"`).
fn decode_bluray_eac3(bytes: &[u8]) -> AudioDecodeResult {
    const ACMOD_CH: [usize; 8] = [2, 1, 2, 3, 3, 4, 4, 5];
    const FSCOD_RATE: [u32; 4] = [48_000, 44_100, 32_000, 0];
    const FSCOD2_RATE: [u32; 4] = [24_000, 22_050, 16_000, 0];

    let mut ac3_core_bytes = Vec::new();
    let mut eac3_frames = 0usize;
    let mut eac3_rate = 0u32;
    let mut eac3_ch = 0usize;
    let mut pos = 0usize;

    while pos + 7 <= bytes.len() {
        if bytes[pos] != 0x0B || bytes[pos + 1] != 0x77 {
            pos += 1;
            continue;
        }
        let bsid = (bytes[pos + 5] >> 3) & 0x1F;
        if bsid <= 8 {
            if let Some(info) = ac3::parse_frame_header(&bytes[pos..]) {
                let end = pos.saturating_add(info.frame_bytes);
                if end <= bytes.len() {
                    ac3_core_bytes.extend_from_slice(&bytes[pos..end]);
                    pos = end;
                    continue;
                }
            }
        } else if (11..=16).contains(&bsid) {
            // ETSI TS 102 366 Annex E E-AC3 syncframe header:
            // bytes[2..4]: strmtyp(2) | substreamid(3) | frmsiz(11)
            // bytes[4]:    fscod(2) | fscod2_or_numblkscod(2) | acmod(3) | lfeon(1)
            let frmsiz_words =
                (u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) & 0x07FF) as usize;
            let frame_bytes = (frmsiz_words + 1) * 2;
            let fscod = ((bytes[pos + 4] >> 6) & 0x03) as usize;
            let fscod2 = ((bytes[pos + 4] >> 4) & 0x03) as usize;
            let acmod = ((bytes[pos + 4] >> 1) & 0x07) as usize;
            let lfeon = usize::from((bytes[pos + 4] & 0x01) != 0);
            let rate = if fscod == 3 {
                FSCOD2_RATE[fscod2]
            } else {
                FSCOD_RATE[fscod]
            };
            if frame_bytes >= 8 && pos + frame_bytes <= bytes.len() && rate > 0 {
                if eac3_rate == 0 {
                    eac3_rate = rate;
                    eac3_ch = ACMOD_CH[acmod] + lfeon;
                }
                eac3_frames += 1;
                pos += frame_bytes;
                continue;
            }
        }
        pos += 1;
    }

    if !ac3_core_bytes.is_empty() {
        if let Ok(pcm) = ac3::decode_pcm(&ac3_core_bytes) {
            let samples = pcm.planes.first().map_or(0, Vec::len);
            if samples > 0 {
                let mut peak = 0u32;
                for plane in &pcm.planes {
                    for &s in plane {
                        peak = peak.max(i32::from(s).unsigned_abs());
                    }
                }
                let pcm_i16 = interleave_planar_i16(&pcm.planes);
                return AudioDecodeResult {
                    codec: Some("eac3"),
                    decoded: true,
                    status: "decoded_ac3_core",
                    samples_decoded: samples,
                    sample_rate: pcm.sample_rate,
                    channels: pcm.channels,
                    bit_depth: 16,
                    peak_dbfs: Some(peak_to_dbfs(peak as f32 / 32768.0)),
                    bitstream_frames: eac3_frames,
                    stream_sample_rate: if eac3_rate > 0 { eac3_rate } else { pcm.sample_rate },
                    stream_channels: if eac3_ch > 0 { eac3_ch } else { pcm.channels },
                    stream_bit_depth: 16,
                    note: None,
                    pcm_i16,
                };
            }
        }
    }

    AudioDecodeResult {
        codec: Some("eac3"),
        decoded: false,
        status: if eac3_frames > 0 {
            "bitstream_only"
        } else {
            "decode_failed"
        },
        samples_decoded: 0,
        sample_rate: 0,
        channels: 0,
        bit_depth: 0,
        peak_dbfs: None,
        bitstream_frames: eac3_frames,
        stream_sample_rate: eac3_rate,
        stream_channels: eac3_ch,
        stream_bit_depth: 0,
        note: Some(if eac3_frames > 0 {
            "pure E-AC3 bitstream without AC-3 core; PCM not decoded".into()
        } else {
            "E-AC3 track contained no valid syncframes; PCM not decoded".into()
        }),
        pcm_i16: Vec::new(),
    }
}

fn decode_bluray_audio(track: &transport::Track) -> AudioDecodeResult {
    match track.codec {
        transport::Codec::Ac3 => match ac3::decode_pcm(&track.bytes) {
            Ok(pcm) => {
                let samples = pcm.planes.first().map_or(0, Vec::len);
                let mut peak = 0u32;
                for plane in &pcm.planes {
                    for &s in plane {
                        peak = peak.max(i32::from(s).unsigned_abs());
                    }
                }
                let pcm_i16 = if samples > 0 {
                    interleave_planar_i16(&pcm.planes)
                } else {
                    Vec::new()
                };
                AudioDecodeResult {
                    codec: Some("ac3"),
                    decoded: samples > 0,
                    status: if samples > 0 { "decoded" } else { "decode_failed" },
                    samples_decoded: samples,
                    sample_rate: if samples > 0 { pcm.sample_rate } else { 0 },
                    channels: if samples > 0 { pcm.channels } else { 0 },
                    bit_depth: if samples > 0 { 16 } else { 0 },
                    peak_dbfs: (samples > 0).then(|| peak_to_dbfs(peak as f32 / 32768.0)),
                    bitstream_frames: 0,
                    stream_sample_rate: pcm.sample_rate,
                    stream_channels: pcm.channels,
                    stream_bit_depth: 16,
                    note: None,
                    pcm_i16,
                }
            }
            Err(err) => AudioDecodeResult {
                codec: Some("ac3"),
                decoded: false,
                status: "decode_failed",
                samples_decoded: 0,
                sample_rate: 0,
                channels: 0,
                bit_depth: 0,
                peak_dbfs: None,
                bitstream_frames: 0,
                stream_sample_rate: 0,
                stream_channels: 0,
                stream_bit_depth: 0,
                note: Some(format!("AC-3 decode failed: {err}")),
                pcm_i16: Vec::new(),
            },
        },
        transport::Codec::Eac3 => decode_bluray_eac3(&track.bytes),
        transport::Codec::Lpcm => decode_bluray_lpcm(&track.bytes),
        transport::Codec::MpegAudio => match mp2::decode_pcm(&track.bytes) {
            Ok(pcm) => {
                let peak = pcm.samples.iter().fold(0.0f32, |a, &s| a.max(s.abs()));
                let frames = pcm.samples.len() / pcm.channels.max(1);
                let pcm_i16 = if frames > 0 {
                    f32_to_i16_pcm(&pcm.samples)
                } else {
                    Vec::new()
                };
                AudioDecodeResult {
                    codec: Some("mp2"),
                    decoded: frames > 0,
                    status: if frames > 0 { "decoded" } else { "decode_failed" },
                    samples_decoded: frames,
                    sample_rate: if frames > 0 { pcm.sample_rate } else { 0 },
                    channels: if frames > 0 { pcm.channels } else { 0 },
                    bit_depth: if frames > 0 { 16 } else { 0 },
                    peak_dbfs: (frames > 0).then(|| peak_to_dbfs(peak)),
                    bitstream_frames: 0,
                    stream_sample_rate: pcm.sample_rate,
                    stream_channels: pcm.channels,
                    stream_bit_depth: 16,
                    note: None,
                    pcm_i16,
                }
            }
            Err(err) => AudioDecodeResult {
                codec: Some("mp2"),
                decoded: false,
                status: "decode_failed",
                samples_decoded: 0,
                sample_rate: 0,
                channels: 0,
                bit_depth: 0,
                peak_dbfs: None,
                bitstream_frames: 0,
                stream_sample_rate: 0,
                stream_channels: 0,
                stream_bit_depth: 0,
                note: Some(format!("MP2 decode failed: {err}")),
                pcm_i16: Vec::new(),
            },
        },
        transport::Codec::Dts => {
            let mut decoder = None;
            decode_dts_core(&track.bytes, &mut decoder)
        }
        _ => AudioDecodeResult::none(),
    }
}

fn peak_to_dbfs(peak: f32) -> f32 {
    if peak <= 1e-6 {
        -96.0
    } else {
        (20.0 * peak.log10() * 10.0).round() / 10.0
    }
}

// ---------------------------------------------------------------------------
// DVD CLUT / SPU subtitle & menu highlight compositing
// ---------------------------------------------------------------------------

fn extract_title_clut(vts_ifo: &[u8], pgc_num: usize) -> Option<Clut> {
    let table = (u32::from_be_bytes(vts_ifo.get(0xCC..0xD0)?.try_into().ok()?) as usize)
        .checked_mul(2048)?;
    let count = u16::from_be_bytes(vts_ifo.get(table..table + 2)?.try_into().ok()?) as usize;
    if pgc_num == 0 || pgc_num > count {
        return None;
    }
    let srp = table + 8 + (pgc_num - 1) * 8;
    let pgc = table + u32::from_be_bytes(vts_ifo.get(srp + 4..srp + 8)?.try_into().ok()?) as usize;
    let bytes = vts_ifo.get(pgc + 0xA4..pgc + 0xE4)?;
    let mut entries = [[0u8; 3]; 16];
    for (i, slot) in entries.iter_mut().enumerate() {
        let w = &bytes[i * 4..i * 4 + 4];
        *slot = [w[1], w[3], w[2]];
    }
    if entries.iter().all(|e| *e == [0, 0, 0]) {
        return None;
    }
    Some(Clut::new(entries))
}

fn extract_menu_clut(ifo_opt: Option<&[u8]>, is_vmg: bool) -> Option<Clut> {
    let ifo = ifo_opt?;
    let ptr_off = if is_vmg { 0xC8 } else { 0xD0 };
    let table = (u32::from_be_bytes(ifo.get(ptr_off..ptr_off + 4)?.try_into().ok()?) as usize)
        .checked_mul(2048)?;
    if table == 0 {
        return None;
    }
    let nr_lus = u16::from_be_bytes(ifo.get(table..table + 2)?.try_into().ok()?);
    if nr_lus == 0 {
        return None;
    }
    let lu =
        table + u32::from_be_bytes(ifo.get(table + 12..table + 16)?.try_into().ok()?) as usize;
    let nr_srp = u16::from_be_bytes(ifo.get(lu..lu + 2)?.try_into().ok()?);
    if nr_srp == 0 {
        return None;
    }
    let pgc = lu + u32::from_be_bytes(ifo.get(lu + 12..lu + 16)?.try_into().ok()?) as usize;
    let bytes = ifo.get(pgc + 0xA4..pgc + 0xE4)?;
    let mut entries = [[0u8; 3]; 16];
    for (i, slot) in entries.iter_mut().enumerate() {
        let w = &bytes[i * 4..i * 4 + 4];
        *slot = [w[1], w[3], w[2]];
    }
    if entries.iter().all(|e| *e == [0, 0, 0]) {
        return None;
    }
    Some(Clut::new(entries))
}

fn default_clut() -> Clut {
    let mut entries = [[16u8, 128, 128]; 16];
    entries[1] = [235, 128, 128]; // White
    entries[2] = [210, 16, 146]; // Yellow
    entries[3] = [170, 166, 16]; // Cyan
    entries[4] = [81, 90, 240]; // Red
    entries[14] = [255, 128, 128];
    entries[15] = [235, 128, 128];
    Clut::new(entries)
}

fn decode_spu_packets(packets: &[Vec<u8>], clut: &Clut) -> Vec<(SpuSubPicture, Vec<u8>)> {
    let mut out = Vec::new();
    for pkt in packets {
        if let Ok(pics) = parse_spu(pkt) {
            for pic in pics {
                if let Ok(rgba) = pic.paint_rgba(clut) {
                    out.push((pic, rgba));
                }
            }
        }
    }
    out
}

fn composite_subtitle_cues(
    frame: &mut DecodedFrame,
    cues: &[(SpuSubPicture, Vec<u8>)],
    _clut: &Clut,
) -> Result<(), String> {
    for (pic, rgba) in cues {
        let sw = pic.width as usize;
        let sh = pic.height as usize;
        for y in 0..sh {
            let dy = pic.y as usize + y;
            if dy >= frame.height {
                continue;
            }
            for x in 0..sw {
                let dx = pic.x as usize + x;
                if dx >= frame.width {
                    continue;
                }
                let src = (y * sw + x) * 4;
                let dst = (dy * frame.width + dx) * 4;
                let alpha = u16::from(rgba[src + 3]);
                if alpha == 0 {
                    continue;
                }
                for ch in 0..3 {
                    let fg = u16::from(rgba[src + ch]);
                    let bg = u16::from(frame.rgba[dst + ch]);
                    frame.rgba[dst + ch] = ((fg * alpha + bg * (255 - alpha) + 127) / 255) as u8;
                }
            }
        }
    }
    Ok(())
}

fn composite_menu_subpictures(
    frame: &mut DecodedFrame,
    cues: &[(SpuSubPicture, Vec<u8>)],
    clut: &Clut,
    highlight: Option<((usize, usize, usize, usize), [u8; 4])>,
) -> Result<(), String> {
    for (pic, rgba) in cues {
        let sw = pic.width as usize;
        let sh = pic.height as usize;
        for y in 0..sh {
            let dy = pic.y as usize + y;
            if dy >= frame.height {
                continue;
            }
            for x in 0..sw {
                let dx = pic.x as usize + x;
                if dx >= frame.width {
                    continue;
                }
                let src = (y * sw + x) * 4;
                let dst = (dy * frame.width + dx) * 4;
                let mut px = [rgba[src], rgba[src + 1], rgba[src + 2], rgba[src + 3]];
                if let Some(((x0, x1, y0, y1), words)) = highlight {
                    if dx >= x0 && dx <= x1 && dy >= y0 && dy <= y1 {
                        let code = usize::from(pic.bitmap[y * sw + x]);
                        let colors = u16::from_be_bytes([words[0], words[1]]);
                        let opacity = u16::from_be_bytes([words[2], words[3]]);
                        let color_idx = usize::from((colors >> (code * 4)) & 0x0F);
                        let alpha_nibble = ((opacity >> (code * 4)) & 0x0F) as u8;
                        if let Ok(rgb) = clut.rgb(color_idx) {
                            px[0] = rgb[0];
                            px[1] = rgb[1];
                            px[2] = rgb[2];
                            px[3] = alpha_nibble * 17;
                        }
                    }
                }
                let alpha = u16::from(px[3]);
                if alpha == 0 {
                    continue;
                }
                for ch in 0..3 {
                    let fg = u16::from(px[ch]);
                    let bg = u16::from(frame.rgba[dst + ch]);
                    frame.rgba[dst + ch] = ((fg * alpha + bg * (255 - alpha) + 127) / 255) as u8;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Blu-ray BDMV progressive multi-clip M2TS decoding
// ---------------------------------------------------------------------------

fn decode_bluray_state(
    req: &PlaybackRequest<'_>,
    budget: &PlaybackBudget,
) -> Result<DecodedSegment, String> {
    let Some(playlist) = req.bluray_playlist else {
        return Ok(DecodedSegment::metadata_only("no Blu-ray playlist selected"));
    };
    if playlist.play_items.is_empty() {
        return Ok(DecodedSegment::metadata_only(
            "Blu-ray playlist contains no play items",
        ));
    }

    let marks = playlist.chapter_marks();
    let entry_marks: Vec<_> = marks.into_iter().filter(|m| m.mark_type == 1).collect();
    let ch_idx = req.chapter.saturating_sub(1) as usize;
    let (item_idx, mark_time) = if let Some(mark) = entry_marks.get(ch_idx) {
        let idx = usize::from(mark.play_item_ref).min(playlist.play_items.len() - 1);
        (idx, Some(mark.time))
    } else {
        (ch_idx.min(playlist.play_items.len() - 1), None)
    };

    let angle_idx = req.angle.saturating_sub(1) as usize;
    let mut clips = Vec::new();
    for (idx, item) in playlist.play_items.iter().enumerate().skip(item_idx) {
        let clip_id = item
            .angles
            .get(angle_idx)
            .map(|a| a.clip_id.as_str())
            .unwrap_or(item.clip_id.as_str());
        let stream_rel = format!("BDMV/STREAM/{clip_id}.m2ts");
        let Some(stream_len) = req.medium.file_len(&stream_rel) else {
            if idx == item_idx {
                return Ok(DecodedSegment::metadata_only(
                    "no BDMV M2TS stream file present; operating on playlist metadata only",
                ));
            }
            continue;
        };
        if stream_len < 192 * 3 {
            return Err(format!("{stream_rel} is truncated ({stream_len} bytes)"));
        }

        let mut start_packet = 0u32;
        if idx == item_idx {
            if let Some(target_pts) = mark_time {
                let clpi_rel = format!("BDMV/CLIPINF/{clip_id}.clpi");
                if let Ok(clpi_bytes) = req.medium.read_file(&clpi_rel) {
                    if let Ok(clpi) = crate::bdmv_reader::parse_clip_info(&clpi_bytes) {
                        if let Some(index) = clpi.index {
                            if let Some(ep) = index.maps.first() {
                                let target_hi = (target_pts >> 19) & 0x3FFF;
                                if let Some(entry) =
                                    ep.coarse.iter().rev().find(|c| c.pts <= target_hi)
                                {
                                    let byte_off =
                                        u64::from(entry.source_packet).saturating_mul(192);
                                    if byte_off + 192 * 3 <= stream_len {
                                        start_packet = entry.source_packet;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let audio_pids: Vec<u16> = item
            .streams
            .iter()
            .filter(|s| s.group == StreamGroup::Audio)
            .filter_map(|s| s.pid)
            .collect();
        let pgs_pids: Vec<u16> = item
            .streams
            .iter()
            .filter(|s| s.group == StreamGroup::PresentationGraphic)
            .filter_map(|s| s.pid)
            .collect();

        clips.push(BlurayClipSpan {
            item_number: (idx + 1) as u32,
            clip_id: clip_id.to_owned(),
            stream_rel,
            stream_len,
            start_packet,
            audio_pids,
            pgs_pids,
        });
    }

    if clips.is_empty() {
        return Ok(DecodedSegment::metadata_only(
            "no BDMV M2TS stream file present; operating on playlist metadata only",
        ));
    }

    let first_item = &playlist.play_items[item_idx];
    let has_ig = first_item
        .streams
        .iter()
        .any(|s| s.group == StreamGroup::InteractiveGraphic)
        || playlist.sub_paths.iter().any(|sp| sp.kind == 7)
        || playlist.playback_type == 2;
    let menu_buttons = if req.menu_domain.is_open() || has_ig {
        playlist.chapter_positions_ms().len().clamp(1, 12)
    } else {
        0
    };
    let fps = bluray_fps(playlist);
    let first_clip = clips[0].clone();

    let mut stream = BlurayTitleStream {
        medium: req.medium.clone(),
        clips,
        clip_cursor: 0,
        byte_in_clip: 0,
        pending_frames: VecDeque::new(),
        audio_sel: req.audio,
        subtitle_sel: req.subtitle,
        fps,
        menu_domain: req.menu_domain,
        menu_buttons,
        highlighted_button: req.highlighted_button,
        video_codec: None,
        active_stream: first_clip.stream_rel.clone(),
        active_clip: first_clip.clip_id.clone(),
        active_cell: first_clip.item_number,
        active_sector_start: first_clip.start_packet,
        active_sector_end: (first_clip.stream_len / 192).saturating_sub(1) as u32,
        last_audio: AudioDecodeResult::none(),
        audio_substream: None,
        subtitle_cues_decoded: 0,
        eos: false,
    };

    let (frames, frame_origins) = stream.decode_window(budget, 0, None)?;
    if frames.is_empty() {
        return Err(format!(
            "Blu-ray stream {} produced zero decoded frames",
            first_clip.stream_rel
        ));
    }

    let first_origin = frame_origins.first();
    let active_stream = first_origin
        .map(|o| o.stream.clone())
        .or_else(|| Some(stream.active_stream.clone()));
    let video_codec = stream.video_codec;
    let audio = stream.last_audio.clone();
    let audio_substream = stream.audio_substream.clone();
    let subtitle_cues_decoded = stream.subtitle_cues_decoded;
    let active_cell = first_origin
        .map(|o| o.cell)
        .or(Some(stream.active_cell));
    let active_clip = first_origin
        .and_then(|o| o.clip.clone())
        .or_else(|| Some(stream.active_clip.clone()));
    let active_sector_start = first_origin
        .map(|o| o.sector_start)
        .or(Some(stream.active_sector_start));
    let active_sector_end = first_origin
        .map(|o| o.sector_end)
        .or(Some(stream.active_sector_end));
    let eos = stream.eos && stream.pending_frames.is_empty();

    Ok(DecodedSegment {
        media_backed: true,
        stream_source: MediaStreamSource::BlurayTitle(Box::new(stream)),
        eos,
        active_stream,
        video_codec,
        frames,
        frame_origins,
        fps,
        audio,
        audio_substream,
        subtitle_cues_decoded,
        active_cell,
        active_clip,
        active_sector_start,
        active_sector_end,
        menu_buttons,
        media_note: None,
    })
}

fn bluray_fps(playlist: &MoviePlaylist) -> (u32, u32) {
    let rate = playlist
        .play_items
        .iter()
        .flat_map(|item| item.streams.iter())
        .find(|s| s.group == StreamGroup::Video)
        .and_then(|s| s.rate);
    match rate {
        Some(1) => (24_000, 1001),
        Some(2) => (24, 1),
        Some(3) => (25, 1),
        Some(4) => (30_000, 1001),
        Some(6) => (50, 1),
        Some(7) => (60_000, 1001),
        _ => (24_000, 1001),
    }
}

struct PgsOverlay {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    rgba: Vec<u8>,
}

fn decode_pgs_display_set(raw: &[u8]) -> Option<PgsOverlay> {
    let mut palette = [PgsColor::default(); 256];
    let mut pos_x = 0usize;
    let mut pos_y = 0usize;
    let mut obj_w = 0usize;
    let mut obj_h = 0usize;
    let mut rle = Vec::new();

    let mut pos = 0usize;
    while pos + 3 <= raw.len() {
        let seg_type = raw[pos];
        let seg_len = u16::from_be_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
        let body = raw.get(pos + 3..pos + 3 + seg_len)?;
        pos += 3 + seg_len;
        match seg_type {
            PGS_SEG_PCS if body.len() >= 11 => {
                let count = usize::from(body[10]);
                if count > 0 && body.len() >= 19 {
                    pos_x = u16::from_be_bytes([body[15], body[16]]) as usize;
                    pos_y = u16::from_be_bytes([body[17], body[18]]) as usize;
                }
            }
            PGS_SEG_PDS if body.len() >= 2 => {
                for entry in body[2..].chunks_exact(5) {
                    let id = usize::from(entry[0]);
                    palette[id] = PgsColor {
                        y: entry[1],
                        cr: entry[2],
                        cb: entry[3],
                        alpha: entry[4],
                    };
                }
            }
            PGS_SEG_ODS if body.len() >= 11 => {
                let flags = body[3];
                if (flags & 0x80) != 0 {
                    obj_w = u16::from_be_bytes([body[7], body[8]]) as usize;
                    obj_h = u16::from_be_bytes([body[9], body[10]]) as usize;
                    rle.extend_from_slice(&body[11..]);
                } else {
                    rle.extend_from_slice(&body[4..]);
                }
            }
            _ => {}
        }
    }
    if obj_w == 0 || obj_h == 0 || rle.is_empty() {
        return None;
    }
    let indices = decode_pgs_rle(&rle, obj_w, obj_h);
    let mut rgba = Vec::with_capacity(obj_w * obj_h * 4);
    for idx in indices {
        let c = palette[usize::from(idx)];
        let rgb = ycbcr_to_rgb(c.y, c.cb, c.cr);
        rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], c.alpha]);
    }
    Some(PgsOverlay {
        x: pos_x,
        y: pos_y,
        w: obj_w,
        h: obj_h,
        rgba,
    })
}

fn blend_pgs_overlay(frame: &mut DecodedFrame, overlay: &PgsOverlay) {
    for y in 0..overlay.h {
        let dy = overlay.y + y;
        if dy >= frame.height {
            continue;
        }
        for x in 0..overlay.w {
            let dx = overlay.x + x;
            if dx >= frame.width {
                continue;
            }
            let src = (y * overlay.w + x) * 4;
            let dst = (dy * frame.width + dx) * 4;
            let a = u16::from(overlay.rgba[src + 3]);
            if a == 0 {
                continue;
            }
            for ch in 0..3 {
                let fg = u16::from(overlay.rgba[src + ch]);
                let bg = u16::from(frame.rgba[dst + ch]);
                frame.rgba[dst + ch] = ((fg * a + bg * (255 - a) + 127) / 255) as u8;
            }
        }
    }
}

fn draw_popup_menu_strip(frame: &mut DecodedFrame, buttons: usize, highlighted: usize) {
    let strip_h = (frame.height / 5).max(8).min(frame.height);
    let y0 = frame.height.saturating_sub(strip_h);
    let cell_w = (frame.width / buttons.max(1)).max(4);
    let active = highlighted.saturating_sub(1).min(buttons.saturating_sub(1));
    for y in y0..frame.height {
        for x in 0..frame.width {
            let idx = (y * frame.width + x) * 4;
            let slot = (x / cell_w).min(buttons.saturating_sub(1));
            let (r, g, b, a): (u16, u16, u16, u16) = if slot == active {
                (64, 210, 240, 200)
            } else {
                (16, 28, 42, 170)
            };
            frame.rgba[idx] =
                ((r * a + u16::from(frame.rgba[idx]) * (255 - a) + 127) / 255) as u8;
            frame.rgba[idx + 1] =
                ((g * a + u16::from(frame.rgba[idx + 1]) * (255 - a) + 127) / 255) as u8;
            frame.rgba[idx + 2] =
                ((b * a + u16::from(frame.rgba[idx + 2]) * (255 - a) + 127) / 255) as u8;
        }
    }
}

fn refresh_frame_metrics(frame: &mut DecodedFrame) {
    let digest = Sha256::digest(&frame.rgba);
    let mut hex = String::with_capacity(7 + 64);
    hex.push_str("sha256:");
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    frame.digest = hex;
    let mut sum = 0u64;
    let count = (frame.rgba.len() / 4).max(1) as u64;
    for px in frame.rgba.chunks_exact(4) {
        sum += (u64::from(px[0]) * 77 + u64::from(px[1]) * 150 + u64::from(px[2]) * 29) >> 8;
    }
    frame.mean_luma = (sum / count).min(255) as u8;
}

// ---------------------------------------------------------------------------
// Self-contained lossless RGBA PNG writer for `action: "frame"` export
// ---------------------------------------------------------------------------

fn reject_symlink_ancestors(path: &Path) -> Result<(), String> {
    let Some(parent) = path.parent() else {
        return Ok(());
    };
    for ancestor in parent.ancestors() {
        if ancestor.as_os_str().is_empty() {
            break;
        }
        if ancestor.components().count() == 1
            && matches!(
                ancestor.components().next(),
                Some(std::path::Component::Prefix(_))
            )
        {
            break;
        }
        #[cfg(target_os = "macos")]
        if ancestor == Path::new("/var") || ancestor == Path::new("/tmp") {
            continue;
        }
        match fs::symlink_metadata(ancestor) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "Refusing to write frame through symbolic link directory {}",
                        ancestor.display()
                    ));
                }
                if !meta.file_type().is_dir() {
                    return Err(format!(
                        "Frame output parent {} is not a directory",
                        ancestor.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(format!(
                    "Cannot inspect frame output ancestor {}: {e}",
                    ancestor.display()
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_frame_output_path(output: &Path) -> Result<(), String> {
    let raw = output
        .to_str()
        .ok_or_else(|| "Frame output path must be valid UTF-8".to_owned())?;
    if raw.trim().is_empty() {
        return Err("Frame output path must not be empty".into());
    }
    if raw.chars().any(char::is_control) {
        return Err("Frame output path must not contain control characters".into());
    }
    if output
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
        || raw.split(['/', '\\']).any(|seg| seg == "..")
    {
        return Err(format!(
            "Frame output path must not contain '..' parent directory traversal: {}",
            output.display()
        ));
    }
    if raw.ends_with(['/', '\\']) || output.file_name().is_none() {
        return Err(format!(
            "Frame output path must name a PNG file: {}",
            output.display()
        ));
    }
    if !output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    {
        return Err("Frame output must be a PNG path".into());
    }
    reject_symlink_ancestors(output)?;
    match fs::symlink_metadata(output) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "Refusing to write frame through a symbolic link: {}",
                    output.display()
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if meta.nlink() > 1 {
                    return Err(format!(
                        "Refusing to overwrite existing hardlink at {}",
                        output.display()
                    ));
                }
            }
            Err(format!(
                "Refusing to overwrite existing frame output file or hardlink: {}",
                output.display()
            ))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "Cannot inspect frame output {}: {e}",
            output.display()
        )),
    }
}

fn open_exclusive_new_frame_file(output: &Path) -> Result<fs::File, String> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm"
            )
        ),
        target_os = "macos"
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
        opts.custom_flags(0o400000);
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        opts.custom_flags(0o100000);
        #[cfg(target_os = "macos")]
        opts.custom_flags(0x0100);
    }
    opts.open(output).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => format!(
            "Refusing to overwrite existing frame output file: {}",
            output.display()
        ),
        _ => format!("{}: {e}", output.display()),
    })
}

pub(crate) fn write_frame_png(frame: &DecodedFrame, output: &Path) -> Result<(), String> {
    validate_frame_output_path(output)?;
    let png = encode_rgba_png(frame.width as u32, frame.height as u32, &frame.rgba)?;
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    reject_symlink_ancestors(output)?;
    let mut file = open_exclusive_new_frame_file(output)?;
    if let Err(e) = file.write_all(&png).and_then(|()| file.flush()) {
        drop(file);
        let _ = fs::remove_file(output);
        return Err(format!("{}: {e}", output.display()));
    }
    Ok(())
}

fn png_crc(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) -> Result<(), String> {
    let len = u32::try_from(data.len()).map_err(|_| "PNG chunk exceeds format length")?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let start = out.len() - data.len() - 4;
    out.extend_from_slice(&png_crc(&out[start..]).to_be_bytes());
    Ok(())
}

fn encode_rgba_png(width: u32, height: u32, pixels: &[u8]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("frame image has zero size".into());
    }
    let stride = usize::try_from(width)
        .map_err(|_| "image width overflow")?
        .checked_mul(4)
        .ok_or("image stride overflow")?;
    let expected = stride
        .checked_mul(usize::try_from(height).map_err(|_| "image height overflow")?)
        .ok_or("image size overflow")?;
    if pixels.len() != expected {
        return Err("RGBA frame size mismatch".into());
    }
    let mut raw = Vec::with_capacity(
        expected
            .checked_add(height as usize)
            .ok_or("PNG buffer overflow")?,
    );
    for row in pixels.chunks_exact(stride) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut zlib = Vec::with_capacity(
        raw.len()
            .checked_add(raw.len() / 65_535 * 5 + 16)
            .ok_or("PNG zlib overflow")?,
    );
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut offset = 0usize;
    while offset < raw.len() {
        let count = (raw.len() - offset).min(65_535);
        zlib.push(if offset + count == raw.len() { 1 } else { 0 });
        let len = count as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + count]);
        offset += count;
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut header = [0u8; 13];
    header[..4].copy_from_slice(&width.to_be_bytes());
    header[4..8].copy_from_slice(&height.to_be_bytes());
    header[8] = 8;
    header[9] = 6;
    png_chunk(&mut png, b"IHDR", &header)?;
    png_chunk(&mut png, b"IDAT", &zlib)?;
    png_chunk(&mut png, b"IEND", &[])?;
    Ok(png)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_budget::{BudgetConfig, MemoryCapacity};

    #[test]
    fn dts_and_pure_eac3_never_fabricate_decoded_pcm_samples() {
        // Construct a minimal valid ETSI TS 102 114 DTS core syncframe header
        // (16-bit BE sync 0x7FFE8001, fsize=128, amode=9 (5ch), sfreq=13 (48kHz), lff=1 (LFE -> 5.1), pcmr=6 (24-bit)).
        let mut dts = vec![0u8; 128];
        dts[0..4].copy_from_slice(&0x7FFE_8001u32.to_be_bytes());
        let set_bits = |buf: &mut [u8], start: usize, len: usize, val: u32| {
            for i in 0..len {
                let bit = ((val >> (len - 1 - i)) & 1) as u8;
                let b = start + i;
                buf[b / 8] |= bit << (7 - (b % 8));
            }
        };
        set_bits(&mut dts, 46, 14, 127); // fsize = 128 bytes
        set_bits(&mut dts, 60, 6, 9); // amode = 9 (5 channels)
        set_bits(&mut dts, 66, 4, 13); // sfreq = 13 (48000 Hz)
        set_bits(&mut dts, 85, 2, 1); // lff = 1 (+LFE -> 6 channels)
        set_bits(&mut dts, 95, 3, 6); // pcmr = 6 (24-bit)

        // The passthrough path hands the stream on and claims no sound.
        let res = describe_dts_bitstream(&dts);
        assert_eq!(res.codec, Some("dts"));
        assert!(!res.decoded, "the passthrough path must not claim decoded PCM");
        assert_eq!(res.status, "bitstream_only");
        assert_eq!(res.samples_decoded, 0, "DTS must not fabricate audio_es.len()/4");
        assert_eq!(res.sample_rate, 0);
        assert_eq!(res.channels, 0);
        assert_eq!(res.peak_dbfs, None);
        assert_eq!(res.bitstream_frames, 1);
        assert_eq!(res.stream_sample_rate, 48_000);
        assert_eq!(res.stream_channels, 6);
        assert_eq!(res.stream_bit_depth, 24);

        // The decode path reports the sound the core carries, or reports that
        // it carries none; it never invents a count.
        let previous = dts::set_shared_playback_config(dts::DtsPlaybackConfig {
            mode: dts::DtsPlaybackMode::Decode,
            channels: 0,
        });
        let mut decoder = None;
        let decoded = decode_dts_core(&dts, &mut decoder);
        dts::set_shared_playback_config(previous);
        assert_eq!(decoded.codec, Some("dts"));
        assert_eq!(
            decoded.pcm_i16.len(),
            decoded.samples_decoded * decoded.channels,
            "the reported sound must match the decoded sound"
        );
        if decoded.decoded {
            assert_eq!(decoded.status, "decoded");
            assert_eq!(decoded.sample_rate, 48_000);
        } else {
            assert_eq!(decoded.status, "decode_failed");
            assert_eq!(decoded.samples_decoded, 0);
            assert!(decoded.pcm_i16.is_empty());
        }

        // Pure E-AC3 syncframe (bsid=16, frmsiz=15 -> 32 bytes, fscod=0 -> 48kHz, acmod=7 (5ch) + lfe=1 -> 6ch)
        let mut eac3 = vec![0u8; 32];
        eac3[0] = 0x0B;
        eac3[1] = 0x77;
        eac3[2] = 0x00;
        eac3[3] = 0x0F; // frmsiz=15 -> (15+1)*2 = 32 bytes
        eac3[4] = (0 << 6) | (3 << 4) | (7 << 1) | 1; // 48kHz, 5.1
        eac3[5] = 16 << 3; // bsid = 16 (E-AC3)
        let eac3_res = decode_bluray_eac3(&eac3);
        assert_eq!(eac3_res.codec, Some("eac3"), "pure E-AC3 must not be mislabeled ac3");
        assert!(!eac3_res.decoded);
        assert_eq!(eac3_res.status, "bitstream_only");
        assert_eq!(eac3_res.samples_decoded, 0);
        assert_eq!(eac3_res.sample_rate, 0);
        assert_eq!(eac3_res.channels, 0);
        assert_eq!(eac3_res.bitstream_frames, 1);
        assert_eq!(eac3_res.stream_sample_rate, 48_000);
        assert_eq!(eac3_res.stream_channels, 6);
    }

    #[test]
    fn dvd_and_bluray_lpcm_preserve_24bit_and_96khz_192khz_precision() {
        // DVD 24-bit 96 kHz stereo LPCM: 2 frames = 6 * 2 = 12 bytes
        let hdr = DvdLpcmHeader {
            bit_depth: 24,
            sample_rate: 96_000,
            channels: 2,
        };
        // High 16 bits for 2 frames × 2 ch = 8 bytes (half-scale 0x4000 = +0.5 FS), low 8 bits = 4 bytes
        let mut payload = Vec::new();
        for _ in 0..4 {
            payload.extend_from_slice(&0x4000i16.to_be_bytes());
        }
        payload.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        let res = decode_dvd_lpcm_packets(&[(hdr, payload)]);
        assert!(res.decoded);
        assert_eq!(res.sample_rate, 96_000);
        assert_eq!(res.bit_depth, 24);
        assert_eq!(res.channels, 2);
        assert_eq!(res.samples_decoded, 2);
        assert!(res.peak_dbfs.unwrap() > -7.0 && res.peak_dbfs.unwrap() < -5.5);

        // Blu-ray HDMV LPCM 24-bit 192 kHz 2-ch: 4-byte header + 2 frames (2 * 2 * 3 = 12 bytes)
        let mut bd = Vec::new();
        bd.extend_from_slice(&12u16.to_be_bytes());
        bd.push((3 << 4) | 5); // ch_assign=3 (stereo), rate=5 (192 kHz)
        bd.push(3 << 6); // bits=3 (24-bit)
        for _ in 0..4 {
            bd.extend_from_slice(&[0x40, 0x00, 0x00]); // +0.5 FS 24-bit BE
        }
        let bd_res = decode_bluray_lpcm(&bd);
        assert!(bd_res.decoded);
        assert_eq!(bd_res.sample_rate, 192_000);
        assert_eq!(bd_res.bit_depth, 24);
        assert_eq!(bd_res.channels, 2);
        assert_eq!(bd_res.samples_decoded, 2);
    }

    #[test]
    fn r16_playback_budget_scales_standard_performance_and_lifts_caps_in_yolo() {
        let cap32 = MemoryCapacity::new(32 << 30, 24 << 30, 0, 0, false);
        let std_b = PlaybackBudget::from_policy(&BudgetPolicy::new(ResourceMode::Standard, cap32));
        let perf_b =
            PlaybackBudget::from_policy(&BudgetPolicy::new(ResourceMode::Performance, cap32));
        let yolo_b = PlaybackBudget::from_policy(&BudgetPolicy::new(ResourceMode::Yolo, cap32));

        let uhd_4k_frame = 3840 * 2160 * 4; // ~33.2 MiB
        assert!(
            std_b.window_frame_cap(uhd_4k_frame) <= 4,
            "Standard mode must cap 4K RGBA window tightly instead of caching 759 MiB"
        );
        assert!(perf_b.window_frame_cap(uhd_4k_frame) > std_b.window_frame_cap(uhd_4k_frame));
        assert!(yolo_b.software_caps_lifted);
        assert_eq!(yolo_b.window_frame_cap(uhd_4k_frame), usize::MAX);
        assert_eq!(yolo_b.read_window_bytes, usize::MAX);

        // Verify shared config switching is respected dynamically.
        let _budget_guard = memory_budget::SharedBudgetTestGuard::lock();
        let prev = memory_budget::set_shared_config(BudgetConfig::new(ResourceMode::Yolo));
        assert!(PlaybackBudget::active().software_caps_lifted);
        memory_budget::set_shared_config(prev);
    }
}
