//! Streaming faststart ISO/IEC 14496-12 MP4 writer with playback-only metadata.
//!
//! Samples are written to a scratch file as they are produced, so a feature
//! length rip never has to fit in memory. On finish the writer lays the file
//! out as `ftyp` -> `moov` -> `mdat`, which is the faststart arrangement that
//! lets a player start reading before the whole file has arrived.
//!
//! The writer carries H.264 video in `avc1`/`avcC`, AAC-LC audio in
//! `mp4a`/`esds` and bit-exact AC-3 audio in `ac-3`/`dac3`. It writes no
//! creation date, no tool name and no geodata, and it places chapters in the
//! Nero `chpl` box that players understand.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use super::h264::{strip_non_playback_sei, verify_avcc_sample_clean};
use super::metadata::verify_clean_metadata;
use super::types::{MarkerKind, MarkerSpan, MediaTags};

#[path = "fragments.rs"]
mod fragments;

type R<T> = Result<T, String>;

/// The audio codec carried by one output track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioCodec {
    /// AAC with the complete ISO 14496-3 AudioSpecificConfig.
    Aac { audio_specific_config: Vec<u8> },
    /// Raw AC-3 syncframes passed through without re-encoding.
    Ac3,
    /// A clear self-contained MP4 sample entry carried byte for byte.
    Passthrough { sample_entry: Vec<u8> },
}

/// Everything the writer needs to know about one audio track.
#[derive(Debug, Clone)]
pub struct AudioTrackSpec {
    pub name: String,
    pub language_iso639_2: [u8; 3],
    pub sample_rate: u32,
    pub channels: u16,
    pub codec: AudioCodec,
}

impl AudioTrackSpec {
    pub fn aac(
        name: impl Into<String>,
        language_iso639_2: [u8; 3],
        sample_rate: u32,
        channels: u16,
        audio_specific_config: [u8; 2],
    ) -> Self {
        Self {
            name: name.into(),
            language_iso639_2,
            sample_rate,
            channels,
            codec: AudioCodec::Aac {
                audio_specific_config: audio_specific_config.to_vec(),
            },
        }
    }

    pub fn aac_full(
        name: impl Into<String>,
        language_iso639_2: [u8; 3],
        sample_rate: u32,
        channels: u16,
        audio_specific_config: Vec<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            language_iso639_2,
            sample_rate,
            channels,
            codec: AudioCodec::Aac { audio_specific_config },
        }
    }

    pub fn ac3(
        name: impl Into<String>,
        language_iso639_2: [u8; 3],
        sample_rate: u32,
        channels: u16,
    ) -> Self {
        Self {
            name: name.into(),
            language_iso639_2,
            sample_rate,
            channels,
            codec: AudioCodec::Ac3,
        }
    }

    pub fn passthrough(
        name: impl Into<String>,
        language_iso639_2: [u8; 3],
        sample_rate: u32,
        channels: u16,
        sample_entry: Vec<u8>,
    ) -> R<Self> {
        validate_clear_audio_entry(&sample_entry)?;
        Ok(Self {
            name: name.into(),
            language_iso639_2,
            sample_rate,
            channels,
            codec: AudioCodec::Passthrough { sample_entry },
        })
    }

    fn is_ac3(&self) -> bool {
        matches!(self.codec, AudioCodec::Ac3)
    }
}

struct AudioState {
    spec: AudioTrackSpec,
    sizes: Vec<u32>,
    durations: Vec<u32>,
    media_start: u64,
    samples_per_channel: u32,
    header: Vec<u8>,
    len_rel: u64,
    /// The silence the track holds before its first sample, in samples of one
    /// channel. A track that starts later than the picture holds this much
    /// silence so the two stay together.
    lead: u32,
    edit: Option<AudioEdit>,
}

struct AudioEdit {
    media_start_ticks: u64,
    presented_duration_ms: u64,
    lead_ms: u64,
}

/// Preserve the rational picture rate while making an edit-list start
/// exactly representable on the track clock.
pub fn delayed_rate(numerator: u32, denominator: u32, delay_ms: u64) -> R<(u32, u32)> {
    let mut a = 1000u32;
    let mut b = ((delay_ms % 1000) * u64::from(numerator) % 1000) as u32;
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let factor = 1000 / a;
    Ok((
        numerator.checked_mul(factor).ok_or("Delayed picture clock overflow")?,
        denominator.checked_mul(factor).ok_or("Delayed picture interval overflow")?,
    ))
}

struct VideoState {
    delay_ms: u32,
    sizes: Vec<u32>,
    keyframes: Vec<u32>,
    /// The time each picture lasts, in the units of the media clock.
    ///
    /// An empty list means every picture lasts the same time, which is the
    /// usual case. A title whose clock changes while it runs carries the
    /// time of every picture here, so the file plays at the speed the disc
    /// was recorded at.
    durations: Vec<u32>,
    /// The composition offset of every sample, in frames, in decode order.
    ///
    /// A negative offset means the picture is shown before the sample that
    /// carries it is decoded, which is what a B picture does.
    composition_offsets: Vec<i32>,
}

/// The length of one video sample in the media timescale.
///
/// The timescale of the video track is the frame rate times a thousand, so
/// every sample lasts exactly this many ticks.
const VIDEO_SAMPLE_DELTA: u32 = 1000;

/// Writes an MP4 file sample by sample.
///
/// Every track collects its samples in a scratch file of its own, so the
/// finished file can place the tracks in a fixed order no matter in which
/// order the samples arrive.
pub struct Mp4Writer {
    audio_only: bool,
    target: PathBuf,
    scratches: Vec<PathBuf>,
    video_scratch: PathBuf,
    video_file: Option<BufWriter<File>>,
    audio_scratch: Vec<PathBuf>,
    audio_files: Vec<Option<BufWriter<File>>>,
    width: u32,
    height: u32,
    fps: u32,
    picture_rate: Option<(u32, u32)>,
    avcc_record: Vec<u8>,
    video: VideoState,
    audio: Vec<AudioState>,
    tags: MediaTags,
    chapters: Vec<MarkerSpan>,
}

impl Mp4Writer {
    /// Start an audio-only MP4 file using the same sample writer.
    pub fn create_audio_only(target: &Path, tags: &MediaTags) -> R<Self> {
        let mut writer = Self::create(target, 0, 0, 1, tags, &[])?;
        writer.audio_only = true;
        Ok(writer)
    }
    /// Start a new MP4 file. The scratch files beside the target collect the
    /// sample payload until the header is known.
    pub fn create(
        target: &Path,
        width: u32,
        height: u32,
        fps: u32,
        tags: &MediaTags,
        chapters: &[MarkerSpan],
    ) -> R<Self> {
        let video_scratch = scratch_path(target, "video");
        let scratch_file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&video_scratch)
            .map_err(|e| format!("Cannot open the scratch file: {e}"))?;
        Ok(Self {
            audio_only: false,
            target: target.to_path_buf(),
            scratches: vec![video_scratch.clone()],
            video_scratch,
            video_file: Some(BufWriter::new(scratch_file)),
            audio_scratch: Vec::new(),
            audio_files: Vec::new(),
            width,
            height,
            fps: fps.max(1),
            picture_rate: None,
            avcc_record: Vec::new(),
            video: VideoState {
                delay_ms: 0,
                sizes: Vec::new(),
                keyframes: Vec::new(),
                durations: Vec::new(),
                composition_offsets: Vec::new(),
            },
            audio: Vec::new(),
            tags: tags.clone(),
            chapters: chapters.to_vec(),
        })
    }

    /// Supply the `avcC` decoder configuration record for the H.264 track.
    pub fn set_video_config(&mut self, avcc_record: Vec<u8>) {
        self.avcc_record = avcc_record;
    }

    /// Preserve a rational source picture rate in the MP4 media clock.
    pub fn set_picture_rate(&mut self, numerator: u32, denominator: u32) -> R<()> {
        if numerator == 0 || denominator == 0 {
            return Err("The picture rate is invalid".into());
        }
        self.picture_rate = Some((numerator, denominator));
        Ok(())
    }

    /// Declare an audio track. Every track must be declared before the first
    /// sample is written.
    pub fn add_audio(&mut self, spec: AudioTrackSpec) -> usize {
        let index = self.audio.len();
        let scratch = scratch_path(&self.target, &format!("audio{index}"));
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&scratch)
            .map_err(|e| format!("Cannot open the scratch file: {e}"));
        match file {
            Ok(file) => {
                self.audio_files.push(Some(BufWriter::new(file)));
                self.audio_scratch.push(scratch.clone());
                self.scratches.push(scratch);
            }
            Err(_) => {
                // The track cannot be written, so it is left empty and the
                // write of its samples reports the failure.
                self.audio_files.push(None);
                self.audio_scratch.push(scratch.clone());
                self.scratches.push(scratch);
            }
        }
        self.audio.push(AudioState {
            spec,
            sizes: Vec::new(),
            durations: Vec::new(),
            media_start: 0,
            samples_per_channel: 0,
            header: Vec::new(),
            len_rel: 0,
            lead: 0,
            edit: None,
        });
        index
    }

    /// Hold the track back by the given number of milliseconds.
    ///
    /// A disc can start with pictures that have no sound, so the sound track
    /// starts later than the picture. The track is held back by that much so
    /// the sound stays with the picture it belongs to.
    pub fn set_audio_lead_ms(&mut self, track: usize, milliseconds: u64) {
        if let Some(state) = self.audio.get_mut(track) {
            let rate = u64::from(state.spec.sample_rate.max(1));
            state.lead = ((milliseconds.saturating_mul(rate)) / 1000) as u32;
        }
    }

    /// Apply one presentation edit to a track. The media start is in the
    /// track sample clock; presented duration and initial empty edit are in
    /// movie milliseconds.
    pub fn set_audio_edit(&mut self, track: usize, media_start_ticks: u64, presented_duration_ms: u64, lead_ms: u64) -> R<()> {
        let state = self.audio.get_mut(track).ok_or_else(|| "Unknown audio track".to_string())?;
        let media_ticks: u64 = if state.durations.is_empty() {
            state.sizes.len() as u64 * u64::from(state.samples_per_channel.max(1))
        } else {
            state.durations.iter().map(|&duration| u64::from(duration)).sum()
        };
        if media_start_ticks > media_ticks || presented_duration_ms == 0 {
            return Err("The audio presentation edit is outside the media".to_string());
        }
        let available_ms = (media_ticks - media_start_ticks).saturating_mul(1000)
            .div_ceil(u64::from(state.spec.sample_rate.max(1)));
        if presented_duration_ms > available_ms {
            return Err("The audio presentation edit exceeds the media".to_string());
        }
        state.edit = Some(AudioEdit { media_start_ticks, presented_duration_ms, lead_ms });
        Ok(())
    }

    /// Append one encoded video sample.
    ///
    /// The sample is stripped of the metadata a player does not need and is
    /// then held against the playback-only rule, so an encoder signature that
    /// arrived from elsewhere cannot reach the finished file.
    pub fn write_video_sample(&mut self, sample: &[u8], keyframe: bool) -> R<()> {
        self.write_video_sample_at(sample, keyframe, 0)
    }

    /// Append one encoded video sample that is shown a number of frames away
    /// from the moment it is decoded.
    ///
    /// The offset is in frames: a positive value means the picture is shown
    /// later than it is decoded, which is what a picture that waits for a
    /// future reference does. The file records the offsets in the `ctts` box,
    /// so a player shows the pictures in the order they were meant to be seen.
    pub fn write_video_sample_at(
        &mut self,
        sample: &[u8],
        keyframe: bool,
        composition_offset_frames: i32,
    ) -> R<()> {
        if composition_offset_frames < i32::MIN / VIDEO_SAMPLE_DELTA as i32
            || composition_offset_frames > i32::MAX / VIDEO_SAMPLE_DELTA as i32
        {
            return Err("The composition offset exceeds the movie clock range".into());
        }
        let sample = strip_non_playback_sei(sample);
        verify_avcc_sample_clean(&sample)?;
        self.video_file
            .as_mut()
            .ok_or_else(|| "The writer is already closed".to_string())?
            .write_all(&sample)
            .map_err(|e| format!("Cannot write the video sample: {e}"))?;
        if keyframe {
            self.video.keyframes.push(self.video.sizes.len() as u32 + 1);
        }
        self.video.sizes.push(sample.len() as u32);
        self.video.composition_offsets.push(composition_offset_frames);
        Ok(())
    }

    pub fn set_video_delay_ms(&mut self, delay: u64) -> R<()> {
        if let Some((n, d)) = self.picture_rate {
            self.picture_rate = Some(delayed_rate(n, d, delay)?);
        }
        self.video.delay_ms = u32::try_from(delay).map_err(|_| "Video offset exceeds movie clock")?;
        Ok(())
    }

    pub fn set_audio_media_start(&mut self, track: usize, ticks: u64) -> R<()> {
        let state = self.audio.get_mut(track).ok_or("Unknown audio track")?;
        if ticks > i64::MAX as u64 {
            return Err("Audio start exceeds the media clock".into());
        }
        state.media_start = ticks;
        Ok(())
    }

    /// Append one encoded audio sample to the given track.
    pub fn write_audio_sample(&mut self, track: usize, sample: &[u8]) -> R<()> {
        self.append_audio(track, sample, None)
    }

    /// Preserve access-unit timing when a picture edit retains encoded sound.
    pub fn write_audio_sample_with_duration(
        &mut self, track: usize, sample: &[u8], duration: u32,
    ) -> R<()> {
        if duration == 0 {
            return Err("Audio sample has no duration".into());
        }
        self.append_audio(track, sample, Some(duration))
    }

    fn append_audio(&mut self, track: usize, sample: &[u8], duration: Option<u32>) -> R<()> {
        let state = self
            .audio
            .get_mut(track)
            .ok_or_else(|| "Unknown audio track".to_string())?;
        if !state.sizes.is_empty() && duration.is_some() != !state.durations.is_empty() {
            return Err("Inconsistent audio sample timing".into());
        }
        if let Some(delta) = duration {
            state.durations.push(delta);
        }
        if state.header.len() < 8 {
            let take = 8.min(sample.len());
            state.header.extend_from_slice(&sample[..take]);
        }
        state.len_rel += sample.len() as u64;
        state.sizes.push(sample.len() as u32);
        self.audio_files
            .get_mut(track)
            .and_then(|file| file.as_mut())
            .ok_or_else(|| "The writer is already closed".to_string())?
            .write_all(sample)
            .map_err(|e| format!("Cannot write the audio sample: {e}"))
    }

    /// Record how many samples of one channel an audio frame carries.
    pub fn set_audio_frame_samples(&mut self, track: usize, samples_per_channel: u32) {
        if let Some(state) = self.audio.get_mut(track) {
            state.samples_per_channel = samples_per_channel;
        }
    }

    /// Set one duration per encoded sample in units of the audio media clock.
    pub fn set_audio_durations(&mut self, track: usize, durations: &[u32]) -> R<()> {
        let state = self.audio.get_mut(track).ok_or_else(|| "Unknown audio track".to_string())?;
        if durations.len() != state.sizes.len() || durations.iter().any(|&duration| duration == 0) {
            return Err("The audio times do not match the audio samples".to_string());
        }
        state.durations = durations.to_vec();
        Ok(())
    }

    /// Set the time each picture lasts.
    ///
    /// The list holds one time for every picture that was written, in the
    /// units of the media clock. A title whose clock changes while it runs
    /// needs this, so the file plays at the speed the disc was recorded at.
    pub fn set_video_durations(&mut self, durations: &[u32]) -> R<()> {
        if durations.len() != self.video.sizes.len() {
            return Err("The picture times do not match the pictures".into());
        }
        self.video.durations = durations.to_vec();
        Ok(())
    }

    /// The length of the picture track, in milliseconds.
    fn picture_duration_ms(&self) -> u32 {
        if let Some((numerator, denominator)) = self.picture_rate {
            let ticks: u64 = if self.video.durations.is_empty() {
                self.video.sizes.len() as u64 * u64::from(denominator)
            } else {
                self.video.durations.iter().map(|&d| u64::from(d)).sum()
            };
            return (ticks.saturating_mul(1000) / u64::from(numerator)) as u32;
        }
        let fps = u64::from(self.fps.max(1));
        if self.video.durations.is_empty() {
            ((self.video.sizes.len() as u64 * 1000) / fps) as u32
        } else {
            let ticks: u64 = self.video.durations.iter().map(|&d| u64::from(d)).sum();
            ((ticks * 1000) / (fps * 1000)) as u32
        }
    }

    /// Finish the file: build the header, lay the file out faststart and prove
    /// the result obeys the playback-only metadata rule.
    pub fn finish(mut self) -> R<()> {
        let mut video_file = self
            .video_file
            .take()
            .ok_or_else(|| "The writer is already closed".to_string())?;
        video_file
            .flush()
            .map_err(|e| format!("Cannot flush the scratch file: {e}"))?;
        let video_file = video_file
            .into_inner()
            .map_err(|e| format!("Cannot close the scratch file: {e}"))?;
        drop(video_file);
        for index in 0..self.audio_files.len() {
            if let Some(mut file) = self.audio_files[index].take() {
                file.flush()
                    .map_err(|e| format!("Cannot flush the scratch file: {e}"))?;
                let file = file
                    .into_inner()
                    .map_err(|e| format!("Cannot close the scratch file: {e}"))?;
                drop(file);
            }
        }

        if self.audio_only && self.audio.is_empty() {
            return Err("The file has no media tracks".into());
        }
        let has_video = !self.audio_only;
        let ftyp = build_ftyp(has_video, &self.target);
        let order = self.ordered_audio();

        // Relative layout inside the mdat payload: video first, then each audio
        // track in the order it was declared.
        let mut cursor: u64 = self.video.sizes.iter().map(|s| u64::from(*s)).sum();
        let mut audio_rel = Vec::with_capacity(self.audio.len());
        for state in &self.audio {
            audio_rel.push(cursor);
            cursor = cursor.checked_add(state.len_rel).ok_or_else(|| "Media payload is too large".to_string())?;
        }
        let payload_len = cursor;

        let large_mdat = payload_len.checked_add(8).is_none_or(|size| size > u64::from(u32::MAX));
        let mdat_header_len: u64 = if large_mdat { 16 } else { 8 };
        let zero_audio = vec![0u64; self.audio.len()];
        let moov32 = self.build_moov(&order, &zero_audio, 0, false);
        let start32 = ftyp.len() as u64 + moov32.len() as u64 + mdat_header_len;
        let max_relative_chunk = audio_rel.iter().copied().max().unwrap_or(0);
        let use_co64 = start32.checked_add(max_relative_chunk).is_none_or(|offset| offset > u64::from(u32::MAX));
        let moov_pass1 = self.build_moov(&order, &zero_audio, 0, use_co64);
        let mdat_data_start = ftyp.len() as u64 + moov_pass1.len() as u64 + mdat_header_len;
        let audio_abs: Vec<u64> = audio_rel.iter().map(|r| mdat_data_start + r).collect();
        let moov = self.build_moov(&order, &audio_abs, mdat_data_start, use_co64);
        if moov.len() != moov_pass1.len() {
            return Err("The movie header changed size between passes".into());
        }

        let final_file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&self.target)
            .map_err(|e| format!("Cannot create the output file: {e}"))?;
        let mut out = BufWriter::new(final_file);
        out.write_all(&ftyp)
            .map_err(|e| format!("Cannot write the file header: {e}"))?;
        out.write_all(&moov)
            .map_err(|e| format!("Cannot write the movie header: {e}"))?;
        if large_mdat {
            out.write_all(&1u32.to_be_bytes())
                .and_then(|_| out.write_all(b"mdat"))
                .and_then(|_| out.write_all(&(payload_len + 16).to_be_bytes()))
        } else {
            out.write_all(&((payload_len + 8) as u32).to_be_bytes())
                .and_then(|_| out.write_all(b"mdat"))
        }
        .map_err(|e| format!("Cannot write the media header: {e}"))?;

        // The picture track first, then the sound tracks in the order they
        // were declared. Each track comes from its own scratch file, so the
        // order the samples arrived in does not matter.
        let mut buffer = vec![0u8; 1 << 20];
        let mut copy = |path: &Path, out: &mut BufWriter<File>| -> R<()> {
            let mut payload = File::open(path)
                .map_err(|e| format!("Cannot read the scratch file: {e}"))?;
            loop {
                let read = payload
                    .read(&mut buffer)
                    .map_err(|e| format!("Cannot read the scratch file: {e}"))?;
                if read == 0 {
                    break;
                }
                out.write_all(&buffer[..read])
                    .map_err(|e| format!("Cannot write the media payload: {e}"))?;
            }
            Ok(())
        };
        copy(&self.video_scratch, &mut out)?;
        for scratch in &self.audio_scratch {
            copy(scratch, &mut out)?;
        }
        out.flush()
            .map_err(|e| format!("Cannot flush the output file: {e}"))?;
        drop(out);
        for scratch in &self.scratches {
            let _ = std::fs::remove_file(scratch);
        }

        let written =
            std::fs::read(&self.target).map_err(|e| format!("Cannot read the finished file: {e}"))?;
        verify_clean_metadata(&written)?;
        Ok(())
    }

    /// Put a main English track first, followed by the other English tracks
    /// and then the other languages. Preserve source order within each group.
    fn ordered_audio(&self) -> Vec<usize> {
        if self.audio.len() <= 1 {
            return (0..self.audio.len()).collect();
        }
        let is_english = |code: &[u8; 3]| {
            let lower = [
                code[0].to_ascii_lowercase(),
                code[1].to_ascii_lowercase(),
                code[2].to_ascii_lowercase(),
            ];
            lower == *b"eng"
        };
        let is_secondary = |name: &str| {
            let lower = name.to_ascii_lowercase();
            lower.contains("commentary")
                || lower.contains("description")
                || lower.contains("visually impaired")
                || lower.contains("director")
        };
        let pick = |want_ac3: bool, stereo_only: bool| {
            self.audio.iter().position(|t| {
                is_english(&t.spec.language_iso639_2)
                    && (!stereo_only || t.spec.channels == 2)
                    && t.spec.is_ac3() == want_ac3
                    && !is_secondary(&t.spec.name)
            })
        };
        let best = pick(false, true)
            .or_else(|| pick(true, true))
            .or_else(|| pick(false, false))
            .or_else(|| pick(true, false))
            .or_else(|| {
                self.audio
                    .iter()
                    .position(|t| is_english(&t.spec.language_iso639_2))
            })
            .unwrap_or(0);
        let mut order = vec![best];
        for idx in 0..self.audio.len() {
            if idx != best && is_english(&self.audio[idx].spec.language_iso639_2) {
                order.push(idx);
            }
        }
        for idx in 0..self.audio.len() {
            if idx != best && !is_english(&self.audio[idx].spec.language_iso639_2) {
                order.push(idx);
            }
        }
        order
    }

    fn build_moov(&self, order: &[usize], audio_offsets: &[u64], video_offset: u64, use_co64: bool) -> Vec<u8> {
        let has_video = !self.audio_only;
        let audio_dur_ms = self.audio.iter().map(|state| {
            if let Some(edit) = &state.edit {
                return edit.lead_ms.saturating_add(edit.presented_duration_ms);
            }
            let ticks = if state.durations.is_empty() {
                state.sizes.len() as u64 * u64::from(state.samples_per_channel.max(1))
            } else {
                state.durations.iter().map(|&d| u64::from(d)).sum()
            };
            (ticks + u64::from(state.lead)) * 1000 / u64::from(state.spec.sample_rate.max(1))
        }).max().unwrap_or(0);
        let movie_dur_ms = self.picture_duration_ms()
            .saturating_add(self.video.delay_ms)
            .max(audio_dur_ms.min(u64::from(u32::MAX)) as u32);
        let next_track_id = (1 + usize::from(has_video) + order.len()) as u32;

        let mut mvhd_body = Vec::with_capacity(96);
        mvhd_body.extend_from_slice(&0u32.to_be_bytes()); // creation time
        mvhd_body.extend_from_slice(&0u32.to_be_bytes()); // modification time
        mvhd_body.extend_from_slice(&1000u32.to_be_bytes());
        mvhd_body.extend_from_slice(&movie_dur_ms.to_be_bytes());
        mvhd_body.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        mvhd_body.extend_from_slice(&0x0100u16.to_be_bytes());
        mvhd_body.extend_from_slice(&[0u8; 10]);
        mvhd_body.extend_from_slice(&identity_matrix());
        mvhd_body.extend_from_slice(&[0u8; 24]);
        mvhd_body.extend_from_slice(&next_track_id.to_be_bytes());
        let mvhd = full_box(b"mvhd", 0, 0, &mvhd_body);

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&mvhd);
        if has_video {
            moov_body.extend_from_slice(&self.build_video_trak(movie_dur_ms, video_offset, use_co64));
        }
        for (idx, &track) in order.iter().enumerate() {
            let track_id = (idx + 1 + usize::from(has_video)) as u32;
            let is_default = idx == 0;
            moov_body.extend_from_slice(&self.build_audio_trak(
                track,
                track_id,
                is_default,
                movie_dur_ms,
                // The offsets are held in the order the tracks were declared,
                // which is not the order they are played in.
                audio_offsets[track],
                use_co64,
            ));
        }
        if let Some(udta) = self.build_udta() {
            moov_body.extend_from_slice(&udta);
        }
        box_wrap(b"moov", &moov_body)
    }

    /// Build the composition offset box that tells a player when each sample
    /// is shown.
    ///
    /// Negative offsets use version 1's signed representation so the movie
    /// keeps the source presentation timestamps without an invented shift.
    fn build_ctts(&self) -> Option<Vec<u8>> {
        let offsets = &self.video.composition_offsets;
        let delay = self.video_delay_ticks().unwrap_or(0);
        if offsets.is_empty() || (delay == 0 && offsets.iter().all(|o| *o == 0)) {
            return None;
        }
        let signed = offsets.iter().any(|&offset| offset < 0);
        let delta = self.picture_rate.map_or(VIDEO_SAMPLE_DELTA, |(_, d)| d) as i32;
        let mut runs: Vec<(u32, i32)> = Vec::new();
        for offset in offsets {
            let ticks = offset.saturating_mul(delta).saturating_add(delay as i32);
            match runs.last_mut() {
                Some(last) if last.1 == ticks => last.0 += 1,
                _ => runs.push((1, ticks)),
            }
        }
        let mut body = Vec::with_capacity(4 + runs.len() * 8);
        body.extend_from_slice(&(runs.len() as u32).to_be_bytes());
        for (count, offset) in runs {
            body.extend_from_slice(&count.to_be_bytes());
            body.extend_from_slice(&offset.to_be_bytes());
        }
        Some(full_box(b"ctts", u8::from(signed), 0, &body))
    }

    // Delaying presentation instead of decode keeps the last sample's
    // entire interval on the media clock, even for a sub-frame start.
    fn video_delay_ticks(&self) -> Option<u32> {
        let (scale, delta) = self.picture_rate.unwrap_or((self.fps.checked_mul(1000)?, VIDEO_SAMPLE_DELTA));
        let delay = u64::from(self.video.delay_ms) * u64::from(scale);
        if delay % 1000 != 0 { return None; }
        let ticks = u32::try_from(delay / 1000).ok()?;
        let low = self.video.composition_offsets.iter().copied().min().unwrap_or(0).min(0);
        let high = self.video.composition_offsets.iter().copied().max().unwrap_or(0);
        high.abs_diff(low).checked_mul(delta)?.checked_add(ticks)?;
        Some(ticks)
    }

    fn build_video_trak(&self, movie_dur_ms: u32, chunk_offset: u64, use_co64: bool) -> Vec<u8> {
        let fps = self.fps.max(1);
        let timescale = self.picture_rate.map_or(fps.saturating_mul(1000), |(n, _)| n);
        let sample_delta = self.picture_rate.map_or(VIDEO_SAMPLE_DELTA, |(_, d)| d);
        let sample_count = self.video.sizes.len() as u32;
        // The time each picture lasts is written as runs, so a title whose
        // clock changes a few times does not need a table per picture.
        let (stts, media_dur) = match self.video.durations.as_slice() {
            [] => {
                let mut body = Vec::with_capacity(12);
                body.extend_from_slice(&1u32.to_be_bytes());
                body.extend_from_slice(&sample_count.to_be_bytes());
                body.extend_from_slice(&sample_delta.to_be_bytes());
                (
                    full_box(b"stts", 0, 0, &body),
                    sample_count.saturating_mul(sample_delta),
                )
            }
            durations => {
                let mut runs: Vec<(u32, u32)> = Vec::new();
                for &time in durations {
                    match runs.last_mut() {
                        Some((count, value)) if *value == time => *count += 1,
                        _ => runs.push((1, time)),
                    }
                }
                let mut body = Vec::with_capacity(8 + runs.len() * 8);
                body.extend_from_slice(&(runs.len() as u32).to_be_bytes());
                for (count, value) in &runs {
                    body.extend_from_slice(&count.to_be_bytes());
                    body.extend_from_slice(&value.to_be_bytes());
                }
                let total: u64 = durations.iter().map(|&time| u64::from(time)).sum();
                (
                    full_box(b"stts", 0, 0, &body),
                    total.min(u64::from(u32::MAX)) as u32,
                )
            }
        };

        let mut tkhd_body = Vec::with_capacity(80);
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&1u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&movie_dur_ms.to_be_bytes());
        tkhd_body.extend_from_slice(&[0u8; 8]);
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&identity_matrix());
        tkhd_body.extend_from_slice(&(self.width << 16).to_be_bytes());
        tkhd_body.extend_from_slice(&(self.height << 16).to_be_bytes());
        let tkhd = full_box(b"tkhd", 0, 0x000003, &tkhd_body);

        let mut mdhd_body = Vec::with_capacity(20);
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&timescale.to_be_bytes());
        mdhd_body.extend_from_slice(&media_dur.to_be_bytes());
        mdhd_body.extend_from_slice(&pack_iso639_2(b"und").to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        let mdhd = full_box(b"mdhd", 0, 0, &mdhd_body);

        let hdlr = write_hdlr(b"vide", "");
        let vmhd = full_box(b"vmhd", 0, 1, &[0u8; 8]);
        let dinf = write_dinf();

        let avcc = box_wrap(b"avcC", &self.avcc_record);
        let mut avc1_body = Vec::with_capacity(78 + avcc.len());
        avc1_body.extend_from_slice(&[0u8; 6]);
        avc1_body.extend_from_slice(&1u16.to_be_bytes());
        avc1_body.extend_from_slice(&[0u8; 16]);
        avc1_body.extend_from_slice(&(self.width as u16).to_be_bytes());
        avc1_body.extend_from_slice(&(self.height as u16).to_be_bytes());
        avc1_body.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        avc1_body.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        avc1_body.extend_from_slice(&0u32.to_be_bytes());
        avc1_body.extend_from_slice(&1u16.to_be_bytes());
        avc1_body.extend_from_slice(&[0u8; 32]);
        avc1_body.extend_from_slice(&0x0018u16.to_be_bytes());
        avc1_body.extend_from_slice(&(-1i16).to_be_bytes());
        avc1_body.extend_from_slice(&avcc);
        let avc1 = box_wrap(b"avc1", &avc1_body);

        let mut stsd_body = Vec::with_capacity(4 + avc1.len());
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&avc1);
        let stsd = full_box(b"stsd", 0, 0, &stsd_body);

        let ctts = self.build_ctts();

        let mut stss_body = Vec::with_capacity(4 + self.video.keyframes.len() * 4);
        stss_body.extend_from_slice(&(self.video.keyframes.len() as u32).to_be_bytes());
        for kf in &self.video.keyframes {
            stss_body.extend_from_slice(&kf.to_be_bytes());
        }
        let stss = full_box(b"stss", 0, 0, &stss_body);

        let stsc = write_stsc_single_chunk(sample_count);
        let stsz = write_stsz(&self.video.sizes);
        let stco = write_stco_or_co64(chunk_offset, use_co64);

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        if let Some(ctts) = &ctts {
            stbl_body.extend_from_slice(ctts);
        }
        if !self.video.keyframes.is_empty() {
            stbl_body.extend_from_slice(&stss);
        }
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&stco);
        let stbl = box_wrap(b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&vmhd);
        minf_body.extend_from_slice(&dinf);
        minf_body.extend_from_slice(&stbl);
        let minf = box_wrap(b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = box_wrap(b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        if self.video.delay_ms != 0 && self.video_delay_ticks().is_none() {
            let mut edit = Vec::new();
            edit.extend_from_slice(&2u32.to_be_bytes());
            edit.extend_from_slice(&u64::from(self.video.delay_ms).to_be_bytes());
            edit.extend_from_slice(&(-1i64).to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            edit.extend_from_slice(&u64::from(self.picture_duration_ms()).to_be_bytes());
            edit.extend_from_slice(&0i64.to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            trak_body.extend_from_slice(&box_wrap(b"edts", &full_box(b"elst", 1, 0, &edit)));
        }
        trak_body.extend_from_slice(&mdia);
        box_wrap(b"trak", &trak_body)
    }

    fn build_audio_trak(
        &self,
        track: usize,
        track_id: u32,
        is_default: bool,
        movie_dur_ms: u32,
        chunk_offset: u64,
        use_co64: bool,
    ) -> Vec<u8> {
        let state = &self.audio[track];
        let spec = &state.spec;
        let sr = spec.sample_rate.max(1);
        let sample_count = state.sizes.len() as u32;
        let spf = state.samples_per_channel.max(1);
        let media_dur = if state.durations.is_empty() {
            u64::from(state.lead).saturating_add(u64::from(sample_count).saturating_mul(u64::from(spf)))
        } else {
            state.durations.iter().map(|&duration| u64::from(duration)).sum::<u64>()
        };

        let tkhd_flags = if is_default { 0x000003 } else { 0x000002 };
        let mut tkhd_body = Vec::with_capacity(80);
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&track_id.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        let track_dur_ms = if let Some(edit) = &state.edit {
            edit.lead_ms.saturating_add(edit.presented_duration_ms)
        } else {
            media_dur.saturating_mul(1000) / u64::from(sr)
        }.min(u64::from(movie_dur_ms)).min(u64::from(u32::MAX)) as u32;
        tkhd_body.extend_from_slice(&track_dur_ms.to_be_bytes());
        tkhd_body.extend_from_slice(&[0u8; 8]);
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&1u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0x0100u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&identity_matrix());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        let tkhd = full_box(b"tkhd", 0, tkhd_flags, &tkhd_body);

        let mut mdhd_body = Vec::with_capacity(20);
        if media_dur > u64::from(u32::MAX) {
            mdhd_body.extend_from_slice(&0u64.to_be_bytes());
            mdhd_body.extend_from_slice(&0u64.to_be_bytes());
            mdhd_body.extend_from_slice(&sr.to_be_bytes());
            mdhd_body.extend_from_slice(&media_dur.to_be_bytes());
        } else {
            mdhd_body.extend_from_slice(&0u32.to_be_bytes());
            mdhd_body.extend_from_slice(&0u32.to_be_bytes());
            mdhd_body.extend_from_slice(&sr.to_be_bytes());
            mdhd_body.extend_from_slice(&(media_dur as u32).to_be_bytes());
        }
        mdhd_body.extend_from_slice(&pack_iso639_2(&spec.language_iso639_2).to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        let mdhd = full_box(b"mdhd", u8::from(media_dur > u64::from(u32::MAX)), 0, &mdhd_body);

        let hdlr = write_hdlr(b"soun", &spec.name);
        let smhd = full_box(b"smhd", 0, 0, &[0u8; 4]);
        let dinf = write_dinf();

        let total_audio_bytes: u64 = state.sizes.iter().map(|s| u64::from(*s)).sum();
        let avg_bps = if media_dur == 0 { 0 } else {
            (u128::from(total_audio_bytes) * 8 * u128::from(sr) / u128::from(media_dur))
                .min(u128::from(u32::MAX)) as u32
        };

        let sample_entry = match &spec.codec {
            AudioCodec::Aac {
                audio_specific_config,
            } => audio_sample_entry(b"mp4a", spec.channels, sr, &write_esds_aac(audio_specific_config, avg_bps)),
            AudioCodec::Ac3 => audio_sample_entry(b"ac-3", spec.channels, sr, &write_dac3(&state.header)),
            AudioCodec::Passthrough { sample_entry } => sample_entry.clone(),
        };

        let mut stsd_body = Vec::with_capacity(4 + sample_entry.len());
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&sample_entry);
        let stsd = full_box(b"stsd", 0, 0, &stsd_body);

        let mut stts_body = Vec::with_capacity(20);
        if !state.durations.is_empty() {
            let mut runs = 0u32;
            stts_body.extend_from_slice(&runs.to_be_bytes());
            for run in state.durations.chunk_by(|a, b| a == b) {
                runs += 1;
                stts_body.extend_from_slice(&(run.len() as u32).to_be_bytes());
                stts_body.extend_from_slice(&run[0].to_be_bytes());
            }
            stts_body[..4].copy_from_slice(&runs.to_be_bytes());
        } else if state.lead > 0 {
            // The track starts later than the picture, so its first sample
            // is held back by the lead and the rest follow at their own rate.
            stts_body.extend_from_slice(&2u32.to_be_bytes());
            stts_body.extend_from_slice(&1u32.to_be_bytes());
            stts_body.extend_from_slice(&state.lead.to_be_bytes());
            stts_body.extend_from_slice(&sample_count.saturating_sub(1).to_be_bytes());
            stts_body.extend_from_slice(&spf.to_be_bytes());
        } else {
            stts_body.extend_from_slice(&1u32.to_be_bytes());
            stts_body.extend_from_slice(&sample_count.to_be_bytes());
            stts_body.extend_from_slice(&spf.to_be_bytes());
        }
        let stts = full_box(b"stts", 0, 0, &stts_body);

        let stsc = write_stsc_single_chunk(sample_count);
        let stsz = write_stsz(&state.sizes);
        let stco = write_stco_or_co64(chunk_offset, use_co64);

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&stco);
        let stbl = box_wrap(b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&smhd);
        minf_body.extend_from_slice(&dinf);
        minf_body.extend_from_slice(&stbl);
        let minf = box_wrap(b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = box_wrap(b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        if state.media_start > 0 || state.lead > 0 || state.edit.is_some() {
            // A later start is an empty movie edit, never extra time assigned
            // to the first encoded audio sample.
            let lead_ms = state.edit.as_ref().map(|edit| edit.lead_ms)
                .unwrap_or(u64::from(state.lead) * 1000 / u64::from(sr));
            let played_ms = state.edit.as_ref().map(|edit| edit.presented_duration_ms)
                .unwrap_or(media_dur * 1000 / u64::from(sr));
            let media_start = state.edit.as_ref()
                .map(|edit| edit.media_start_ticks)
                .unwrap_or(state.media_start);
            let wide = lead_ms > u64::from(u32::MAX) || played_ms > u64::from(u32::MAX)
                || media_start > i32::MAX as u64;
            let mut edits = Vec::with_capacity(if wide { 44 } else { 28 });
            edits.extend_from_slice(&(1u32 + u32::from(lead_ms > 0)).to_be_bytes());
            if lead_ms > 0 {
                if wide {
                    edits.extend_from_slice(&lead_ms.to_be_bytes());
                    edits.extend_from_slice(&(-1i64).to_be_bytes());
                } else {
                    edits.extend_from_slice(&(lead_ms as u32).to_be_bytes());
                    edits.extend_from_slice(&(-1i32).to_be_bytes());
                }
                edits.extend_from_slice(&1u16.to_be_bytes());
                edits.extend_from_slice(&0u16.to_be_bytes());
            }
            if wide {
                edits.extend_from_slice(&played_ms.to_be_bytes());
                edits.extend_from_slice(&(media_start as i64).to_be_bytes());
            } else {
                edits.extend_from_slice(&(played_ms as u32).to_be_bytes());
                edits.extend_from_slice(&(media_start as i32).to_be_bytes());
            }
            edits.extend_from_slice(&1u16.to_be_bytes());
            edits.extend_from_slice(&0u16.to_be_bytes());
            trak_body.extend_from_slice(&box_wrap(b"edts", &full_box(b"elst", u8::from(wide), 0, &edits)));
        }
        trak_body.extend_from_slice(&mdia);
        box_wrap(b"trak", &trak_body)
    }

    /// Build the user data box: chapters first, then the playback-only tags.
    fn build_udta(&self) -> Option<Vec<u8>> {
        let mut children: Vec<Vec<u8>> = Vec::new();
        if let Some(chpl) = self.build_chapters() {
            children.push(chpl);
        }
        if let Some(ilst) = self.build_item_list() {
            children.push(ilst);
        }
        if children.is_empty() {
            return None;
        }
        let mut body = Vec::new();
        for child in children {
            body.extend_from_slice(&child);
        }
        Some(box_wrap(b"udta", &body))
    }

    /// Nero chapter list, which players read for chapter navigation.
    fn build_chapters(&self) -> Option<Vec<u8>> {
        let chapters: Vec<&MarkerSpan> = self
            .chapters
            .iter()
            .filter(|m| m.kind == MarkerKind::Chapter)
            .take(255)
            .collect();
        if chapters.is_empty() {
            return None;
        }
        let mut body = Vec::new();
        body.extend_from_slice(&0u32.to_be_bytes());
        body.push(chapters.len() as u8);
        for chapter in chapters {
            let start_100ns = chapter.start_ms.saturating_mul(10_000);
            body.extend_from_slice(&start_100ns.to_be_bytes());
            let label = chapter.label.as_bytes();
            let len = label.len().min(255);
            body.push(len as u8);
            body.extend_from_slice(&label[..len]);
        }
        Some(full_box(b"chpl", 1, 0, &body))
    }

    /// The item list, holding only the tags a player shows.
    fn build_item_list(&self) -> Option<Vec<u8>> {
        let mut items: Vec<Vec<u8>> = Vec::new();
        let title = super::metadata::sanitize_text(&self.tags.title);
        if !title.is_empty() {
            items.push(ilst_text(b"\xa9nam", &title));
        }
        if let Some(show) = self.tags.show.as_deref() {
            let show = super::metadata::sanitize_text(show);
            if !show.is_empty() {
                items.push(ilst_text(b"\xa9alb", &show));
            }
        }
        if let Some(genre) = self.tags.genre.as_deref() {
            let genre = super::metadata::sanitize_text(genre);
            if !genre.is_empty() {
                items.push(ilst_text(b"\xa9gen", &genre));
            }
        }
        if items.is_empty() {
            return None;
        }
        let mut ilst_body = Vec::new();
        for item in items {
            ilst_body.extend_from_slice(&item);
        }
        let ilst = box_wrap(b"ilst", &ilst_body);

        let mut hdlr_body = Vec::with_capacity(24);
        hdlr_body.extend_from_slice(&0u32.to_be_bytes());
        hdlr_body.extend_from_slice(b"mdir");
        hdlr_body.extend_from_slice(&[0u8; 12]);
        hdlr_body.push(0);
        let hdlr = full_box(b"hdlr", 0, 0, &hdlr_body);

        let mut meta_body = Vec::new();
        meta_body.extend_from_slice(&hdlr);
        meta_body.extend_from_slice(&ilst);
        Some(full_box(b"meta", 0, 0, &meta_body))
    }
}

impl Drop for Mp4Writer {
    fn drop(&mut self) {
        for scratch in &self.scratches {
            let _ = std::fs::remove_file(scratch);
        }
    }
}

fn scratch_path(target: &Path, part: &str) -> PathBuf {
    let mut name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output.mp4".to_string());
    name.push_str(".part.");
    name.push_str(part);
    target.with_file_name(name)
}

fn ilst_text(fourcc: &[u8; 4], text: &str) -> Vec<u8> {
    let mut data_body = Vec::with_capacity(4 + text.len());
    data_body.extend_from_slice(&0u32.to_be_bytes());
    data_body.extend_from_slice(text.as_bytes());
    let data = full_box(b"data", 0, 1, &data_body);
    box_wrap(fourcc, &data)
}

fn box_wrap(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let total = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut fb = Vec::with_capacity(4 + body.len());
    fb.push(version);
    fb.push(((flags >> 16) & 0xFF) as u8);
    fb.push(((flags >> 8) & 0xFF) as u8);
    fb.push((flags & 0xFF) as u8);
    fb.extend_from_slice(body);
    box_wrap(fourcc, &fb)
}

fn build_ftyp(has_video: bool, target: &Path) -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    let brand = if !has_video && target.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("m4r")) {
        b"M4R "
    } else if !has_video && !target.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")) {
        b"M4A "
    } else {
        b"isom"
    };
    body.extend_from_slice(brand);
    body.extend_from_slice(&0x0000_0200u32.to_be_bytes());
    if !has_video {
        body.extend_from_slice(brand);
    }
    body.extend_from_slice(b"isom");
    body.extend_from_slice(b"iso2");
    if has_video {
        body.extend_from_slice(b"avc1");
    }
    body.extend_from_slice(b"mp41");
    box_wrap(b"ftyp", &body)
}

/// Pack a 3-letter lowercase ASCII ISO 639-2 code into the 15-bit MP4 language field.
fn pack_iso639_2(code: &[u8; 3]) -> u16 {
    let code = &normalize_iso639_2t(*code);
    let norm = |b: u8| -> u16 {
        let lo = b.to_ascii_lowercase();
        if (b'a'..=b'z').contains(&lo) {
            u16::from(lo - 0x60)
        } else {
            u16::from(b'u' - 0x60)
        }
    };
    ((norm(code[0]) & 0x1F) << 10) | ((norm(code[1]) & 0x1F) << 5) | (norm(code[2]) & 0x1F)
}

/// Normalize ISO 639-2/B bibliographic codes to the terminologic codes that
/// ISO/IEC 14496-12 requires in the movie header.
fn normalize_iso639_2t(code: [u8; 3]) -> [u8; 3] {
    let lower = [
        code[0].to_ascii_lowercase(),
        code[1].to_ascii_lowercase(),
        code[2].to_ascii_lowercase(),
    ];
    match &lower {
        b"fre" => *b"fra",
        b"ger" => *b"deu",
        b"dut" => *b"nld",
        b"chi" => *b"zho",
        b"cze" => *b"ces",
        b"gre" => *b"ell",
        b"rum" => *b"ron",
        b"slo" => *b"slk",
        b"per" => *b"fas",
        b"alb" => *b"sqi",
        b"arm" => *b"hye",
        b"baq" => *b"eus",
        b"bur" => *b"mya",
        b"geo" => *b"kat",
        b"ice" => *b"isl",
        b"mac" => *b"mkd",
        b"mao" => *b"mri",
        b"may" => *b"msa",
        b"tib" => *b"bod",
        b"wel" => *b"cym",
        _ => lower,
    }
}

fn descriptor_length(length: usize) -> [u8; 4] {
    [
        0x80 | ((length >> 21) as u8 & 0x7f),
        0x80 | ((length >> 14) as u8 & 0x7f),
        0x80 | ((length >> 7) as u8 & 0x7f),
        (length as u8) & 0x7f,
    ]
}

fn write_esds_aac(asc: &[u8], bitrate_bps: u32) -> Vec<u8> {
    let mut specific = Vec::with_capacity(5 + asc.len());
    specific.push(0x05);
    specific.extend_from_slice(&descriptor_length(asc.len()));
    specific.extend_from_slice(asc);

    let mut decoder = Vec::with_capacity(18 + specific.len());
    decoder.push(0x04);
    decoder.extend_from_slice(&descriptor_length(13 + specific.len()));
    decoder.push(0x40);
    decoder.push(0x15);
    decoder.extend_from_slice(&[0x00, 0x06, 0x00]);
    decoder.extend_from_slice(&bitrate_bps.to_be_bytes());
    decoder.extend_from_slice(&bitrate_bps.to_be_bytes());
    decoder.extend_from_slice(&specific);

    let mut body = Vec::with_capacity(12 + decoder.len());
    body.push(0x03);
    body.extend_from_slice(&descriptor_length(3 + decoder.len() + 3));
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0);
    body.extend_from_slice(&decoder);
    body.extend_from_slice(&[0x06, 0x01, 0x02]);
    full_box(b"esds", 0, 0, &body)
}

fn audio_sample_entry(code: &[u8; 4], channels: u16, rate: u32, codec_cfg: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(28 + codec_cfg.len());
    body.extend_from_slice(&[0u8; 6]);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.extend_from_slice(&[0u8; 8]);
    body.extend_from_slice(&channels.to_be_bytes());
    body.extend_from_slice(&16u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    // The version-zero entry has only a 16.16 rate field. mdhd and codec
    // configuration carry higher rates without wrapping this legacy field.
    let entry_rate = if rate > u16::MAX as u32 { 0 } else { rate };
    body.extend_from_slice(&(entry_rate << 16).to_be_bytes());
    body.extend_from_slice(codec_cfg);
    box_wrap(code, &body)
}

/// Build the 3-byte ETSI TS 102 366 `dac3` box from the first AC-3 syncframe header.
fn write_dac3(header: &[u8]) -> Vec<u8> {
    let mut fscod = 0u8;
    let mut bsid = 8u8;
    let mut bsmod = 0u8;
    let mut acmod = 2u8;
    let mut lfeon = 0u8;
    let mut bit_rate_code = 15u8;

    if header.len() >= 7 && header[0] == 0x0B && header[1] == 0x77 {
        fscod = (header[4] >> 6) & 0x03;
        let frmsizecod = header[4] & 0x3F;
        bit_rate_code = (frmsizecod >> 1).min(18);
        bsid = (header[5] >> 3) & 0x1F;
        bsmod = header[5] & 0x07;
        acmod = (header[6] >> 5) & 0x07;
        let mut bit_pos = 3usize;
        if (acmod & 1) != 0 && acmod != 1 {
            bit_pos += 2;
        }
        if (acmod & 4) != 0 {
            bit_pos += 2;
        }
        if acmod == 2 {
            bit_pos += 2;
        }
        let byte_idx = 6 + (bit_pos / 8);
        let bit_in_byte = 7 - (bit_pos % 8);
        if byte_idx < header.len() {
            lfeon = (header[byte_idx] >> bit_in_byte) & 1;
        }
    }

    let word: u32 = (u32::from(fscod & 0x03) << 22)
        | (u32::from(bsid & 0x1F) << 17)
        | (u32::from(bsmod & 0x07) << 14)
        | (u32::from(acmod & 0x07) << 11)
        | (u32::from(lfeon & 0x01) << 10)
        | (u32::from(bit_rate_code & 0x1F) << 5);
    let payload = [
        ((word >> 16) & 0xFF) as u8,
        ((word >> 8) & 0xFF) as u8,
        (word & 0xFF) as u8,
    ];
    box_wrap(b"dac3", &payload)
}

fn write_dinf() -> Vec<u8> {
    let url = full_box(b"url ", 0, 1, &[]);
    let mut dref_body = Vec::with_capacity(4 + url.len());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url);
    let dref = full_box(b"dref", 0, 0, &dref_body);
    box_wrap(b"dinf", &dref)
}

fn write_hdlr(handler_type: &[u8; 4], name: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(24 + name.len());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(handler_type);
    body.extend_from_slice(&[0u8; 12]);
    body.extend_from_slice(name.as_bytes());
    body.push(0);
    full_box(b"hdlr", 0, 0, &body)
}

fn write_stco_or_co64(offset: u64, force_co64: bool) -> Vec<u8> {
    if force_co64 || offset > u64::from(u32::MAX) {
        let mut body = Vec::with_capacity(12);
        body.extend_from_slice(&1u32.to_be_bytes());
        body.extend_from_slice(&offset.to_be_bytes());
        full_box(b"co64", 0, 0, &body)
    } else {
        let mut body = Vec::with_capacity(8);
        body.extend_from_slice(&1u32.to_be_bytes());
        body.extend_from_slice(&(offset as u32).to_be_bytes());
        full_box(b"stco", 0, 0, &body)
    }
}

fn write_stsc_single_chunk(sample_count: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(16);
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&sample_count.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    full_box(b"stsc", 0, 0, &body)
}

fn write_stsz(sizes: &[u32]) -> Vec<u8> {
    let mut body = Vec::with_capacity(8 + sizes.len() * 4);
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&(sizes.len() as u32).to_be_bytes());
    for &sz in sizes {
        body.extend_from_slice(&sz.to_be_bytes());
    }
    full_box(b"stsz", 0, 0, &body)
}

fn identity_matrix() -> [u8; 36] {
    let mut m = [0u8; 36];
    m[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    m
}

/// One track of an existing MP4 file, read back from its sample tables.
#[derive(Debug, Clone)]
pub struct Mp4Track {
    pub handler: [u8; 4],
    pub language: [u8; 3],
    pub name: String,
    pub enabled: bool,
    pub alternate_group: u16,
    pub handler_name: String,
    pub language_iso639_2: [u8; 3],
    pub default: bool,
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub sample_rate: u32,
    pub channels: u16,
    pub avcc_record: Vec<u8>,
    pub audio_specific_config: [u8; 2],
    pub audio_specific_config_full: Vec<u8>,
    pub sample_entry: Vec<u8>,
    pub is_aac: bool,
    pub is_ac3: bool,
    pub timescale: u32,
    pub movie_timescale: u32,
    pub edit_media_start_ticks: u64,
    pub edit_lead_movie_ticks: u64,
    pub presented_duration_movie_ticks: u64,
    pub sample_delta: u32,
    /// Decode duration of each sample, expanded from the `stts` runs.
    pub sample_durations: Vec<u32>,
    /// The length of the track in the units of its clock.
    ///
    /// A track whose pictures do not all last the same time is longer than
    /// the sample count alone says, so the whole table is added up here.
    pub duration_ticks: u64,
    /// First presented decode tick after encoder delay.
    pub media_start: u64,
    pub start_delay_ms: u64,
    pub sizes: Vec<u32>,
    pub offsets: Vec<u64>,
    pub sync_samples: Vec<u32>,
    /// The composition offset of every sample, in frames, in decode order.
    ///
    /// The list is empty when the track shows its samples in the order they
    /// are decoded.
    pub composition_offsets: Vec<i32>,
}

impl Mp4Track {
    /// Total presented track duration, including an initial empty edit.
    pub fn presented_duration_ms(&self) -> u64 {
        self.edit_lead_movie_ticks.saturating_add(self.presented_duration_movie_ticks)
            .saturating_mul(1000) / u64::from(self.movie_timescale.max(1))
    }
    /// True when the track holds an H.264 video stream.
    pub fn is_video(&self) -> bool {
        &self.handler == b"vide"
    }

    /// The composition offset of one sample in frames.
    ///
    /// The file holds the offset in the ticks of the media timescale, the same
    /// unit as the length of a sample, so the offset in frames is the offset
    /// in ticks over the length of one sample.
    pub fn composition_offset_frames(&self, index: usize) -> i32 {
        let delta = self.sample_delta.max(1) as i32;
        self.composition_offsets.get(index).copied().unwrap_or(0) / delta
    }
}

/// The boxes inside a byte range, as a four character code and a payload range.
fn boxes(data: &[u8]) -> Vec<([u8; 4], (usize, usize))> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let mut fourcc = [0u8; 4];
        fourcc.copy_from_slice(&data[pos + 4..pos + 8]);
        let (start, end) = if size == 1 {
            if data.len() - pos < 16 { return Vec::new(); }
            let large = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            let Ok(large) = usize::try_from(large) else { return Vec::new(); };
            if large < 16 { return Vec::new(); }
            let Some(end) = pos.checked_add(large) else { return Vec::new(); };
            (pos + 16, end)
        } else if size == 0 {
            (pos + 8, data.len())
        } else {
            if size < 8 { return Vec::new(); }
            let Some(end) = pos.checked_add(size) else { return Vec::new(); };
            (pos + 8, end)
        };
        // An empty padding box is valid, including between ftyp and mdat.
        if end < start || end > data.len() { return Vec::new(); }
        out.push((fourcc, (start, end)));
        if size == 0 {
            pos = data.len();
            break;
        }
        pos = end;
    }
    if pos != data.len() { return Vec::new(); }
    out
}

fn validate_clear_audio_entry(entry: &[u8]) -> R<()> {
    if entry.len() < 36 || be_u32(entry, 0) != Some(entry.len() as u32) {
        return Err("Malformed audio sample entry".into());
    }
    let code = &entry[4..8];
    if code == b"enca" || code == b"drms" || code == b"drmi" {
        return Err("Protected audio cannot be copied as clear media".into());
    }
    if entry[14..16] != [0, 1] {
        return Err("External audio data reference is unsupported".into());
    }
    let children = &entry[36..];
    let parsed = boxes(children);
    if !children.is_empty() && parsed.is_empty() {
        return Err("Malformed audio codec configuration".into());
    }
    for (tag, _) in parsed {
        if [*b"sinf", *b"schm", *b"schi", *b"pssh", *b"uuid", *b"meta", *b"udta", *b"ilst"]
            .contains(&tag)
        {
            return Err("Protected or non-playback audio configuration is unsupported".into());
        }
    }
    Ok(())
}

fn validate_local_dref(minf: &[u8]) -> Option<()> {
    let dinf = find_box(minf, b"dinf")?;
    let dref = find_box(dinf, b"dref")?;
    if be_u32(dref, 4)? != 1 { return None; }
    let entries = boxes(dref.get(8..)?);
    if entries.len() != 1 || entries[0].0 != *b"url " { return None; }
    let (start, end) = entries[0].1;
    let body = &dref[8 + start..8 + end];
    if body.len() != 4 || body[3] & 1 == 0 { return None; }
    Some(())
}

fn find_box<'a>(data: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data)
        .into_iter()
        .find(|(code, _)| code == fourcc)
        .map(|(_, (start, end))| &data[start..end])
}

/// Find a box among the children of a sample entry.
///
/// A visual sample entry carries seventy-eight bytes of its own before its
/// children begin and an audio sample entry carries twenty-eight, so the
/// children are read from that point rather than from the start of the
/// entry.
fn find_child_box<'a>(body: &'a [u8], offset: usize, fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let rest = body.get(offset..)?;
    boxes(rest)
        .into_iter()
        .find(|(code, _)| code == fourcc)
        .map(|(_, (start, end))| &rest[start..end])
}

/// Read the track tables of an existing MP4 file.
pub fn read_tracks(path: &Path) -> R<Vec<Mp4Track>> {
    use std::io::{Seek, SeekFrom};
    let mut file = File::open(path).map_err(|e| format!("Cannot read the source: {e}"))?;
    let length = file.metadata().map_err(|e| format!("Cannot read the source: {e}"))?.len();
    let mut position = 0u64;
    let moov = loop {
        if length.saturating_sub(position) < 8 {
            return Err("Not an MP4 file".to_string());
        }
        file.seek(SeekFrom::Start(position)).map_err(|e| format!("Cannot seek in the source: {e}"))?;
        let mut header = [0u8; 16];
        file.read_exact(&mut header[..8]).map_err(|e| format!("Cannot read the source: {e}"))?;
        let short_size = u32::from_be_bytes(header[..4].try_into().unwrap());
        let (box_size, header_len) = if short_size == 1 {
            file.read_exact(&mut header[8..]).map_err(|e| format!("Cannot read the source: {e}"))?;
            (u64::from_be_bytes(header[8..].try_into().unwrap()), 16u64)
        } else if short_size == 0 {
            (length - position, 8u64)
        } else {
            (u64::from(short_size), 8u64)
        };
        if box_size < header_len || box_size > length - position {
            return Err("Malformed MP4 box size".to_string());
        }
        if &header[4..8] == b"moov" {
            let payload_len = usize::try_from(box_size - header_len).map_err(|_| "Movie header exceeds address space".to_string())?;
            let mut payload = vec![0u8; payload_len];
            file.read_exact(&mut payload).map_err(|e| format!("Cannot read the movie header: {e}"))?;
            break payload;
        }
        position += box_size;
    };
    let mut tracks = Vec::new();
    let mvhd = find_box(&moov, b"mvhd").ok_or_else(|| "The movie header is missing".to_string())?;
    let movie_timescale = if mvhd.first() == Some(&1) { be_u32(mvhd, 20) } else { be_u32(mvhd, 12) }
        .filter(|&scale| scale > 0).ok_or_else(|| "The movie clock is invalid".to_string())?;
    let mut track_ids = Vec::new();
    for (code, (start, end)) in boxes(&moov) {
        if &code != b"trak" {
            continue;
        }
        let trak = &moov[start..end];
        if let Some(mut track) = read_track(trak, length, movie_timescale) {
            let tkhd = find_box(trak, b"tkhd").ok_or_else(|| "The track header is missing".to_string())?;
            let id_at = if tkhd.first() == Some(&1) { 20 } else { 12 };
            track_ids.push(be_u32(tkhd, id_at).ok_or_else(|| "The track ID is missing".to_string())?);
            if track.is_video() && track.media_start == 0 {
                let offset = track.composition_offsets.iter().copied().min().unwrap_or(0);
                if offset > 0 {
                    let scale = u64::from(track.timescale);
                    track.start_delay_ms = (offset as u64 * 1000 + scale / 2) / scale;
                }
            }
            if let Some((_, delay)) = edit_start(trak) {
                track.start_delay_ms = u64::try_from(
                    (u128::from(delay) * 1000 + u128::from(movie_timescale / 2)) / u128::from(movie_timescale)
                ).map_err(|_| "Movie start delay overflow")?;
            }
            tracks.push(track);
        } else {
            let handler = find_box(trak, b"mdia")
                .and_then(|mdia| find_box(mdia, b"hdlr"))
                .and_then(|hdlr| hdlr.get(8..12));
            if handler.is_none() || handler == Some(b"soun".as_slice()) || handler == Some(b"vide".as_slice()) {
                return Err("Malformed MP4 media track".to_string());
            }
        }
    }
    if tracks.is_empty() {
        return Err("The MP4 file has no tracks".into());
    }
    fragments::index_fragments(path, &moov, &track_ids, &mut tracks)?;
    for track in &mut tracks {
        if track.presented_duration_movie_ticks == 0 && track.duration_ticks > 0 {
            track.presented_duration_movie_ticks = (u128::from(track.duration_ticks)
                * u128::from(track.movie_timescale) / u128::from(track.timescale.max(1)))
                .min(u128::from(u64::MAX)) as u64;
        }
    }
    Ok(tracks)
}

fn edit_start(trak: &[u8]) -> Option<(u64, u64)> {
    let list = find_box(find_box(trak, b"edts")?, b"elst")?;
    let count = u32::from_be_bytes(list.get(4..8)?.try_into().ok()?) as usize;
    let width = match list[0] { 0 => 12, 1 => 20, _ => return None };
    let mut delay = 0u64;
    for entry in list[8..].chunks_exact(width).take(count) {
        let start = if width == 12 {
            i64::from(i32::from_be_bytes(entry[4..8].try_into().ok()?))
        } else {
            i64::from_be_bytes(entry[8..16].try_into().ok()?)
        };
        if start >= 0 {
            return Some((start as u64, delay));
        }
        delay = delay.checked_add(if width == 12 {
            u64::from(u32::from_be_bytes(entry[..4].try_into().ok()?))
        } else {
            u64::from_be_bytes(entry[..8].try_into().ok()?)
        })?;
    }
    None
}

fn be_u32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

fn be_u64(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(bytes.get(at..at.checked_add(8)?)?.try_into().ok()?))
}

fn table_count(bytes: &[u8], header: usize, stride: usize) -> Option<usize> {
    let count = usize::try_from(be_u32(bytes, 4)?).ok()?;
    if count > bytes.len().checked_sub(header)? / stride {
        return None;
    }
    Some(count)
}

fn read_track_edit(trak: &[u8], movie_scale: u32, media_scale: u32, media_duration: u64) -> Option<(u64, u64, u64)> {
    let Some(edts) = find_box(trak, b"edts") else {
        let presented = u128::from(media_duration) * u128::from(movie_scale) / u128::from(media_scale);
        return Some((0, 0, u64::try_from(presented).ok()?));
    };
    let elst = find_box(edts, b"elst")?;
    let version = *elst.first()?;
    let stride = match version { 0 => 12, 1 => 20, _ => return None };
    let count = table_count(elst, 8, stride)?;
    if count == 0 || count > 2 { return None; }
    let mut lead = 0u64;
    let mut active = None;
    for index in 0..count {
        let at = 8 + index * stride;
        let (duration, media_time, rate_at) = if version == 1 {
            (be_u64(elst, at)?, i64::from_be_bytes(elst.get(at + 8..at + 16)?.try_into().ok()?), at + 16)
        } else {
            (u64::from(be_u32(elst, at)?), i64::from(i32::from_be_bytes(elst.get(at + 4..at + 8)?.try_into().ok()?)), at + 8)
        };
        if be_u32(elst, rate_at)? != 0x0001_0000 { return None; }
        if media_time == -1 && index == 0 && count == 2 {
            lead = duration;
        } else if media_time >= 0 && active.is_none() {
            active = Some((media_time as u64, duration));
        } else {
            return None;
        }
    }
    let (start, duration) = active?;
    Some((lead, start, duration))
}

fn track_title(trak: &[u8]) -> Option<String> {
    let udta = find_box(trak, b"udta")?;
    let meta = find_box(udta, b"meta")?;
    let ilst = find_box(meta.get(4..)?, b"ilst")?;
    let name = find_box(ilst, b"\xa9nam")?;
    let data = find_box(name, b"data")?;
    let text = data.get(8..)?;
    Some(String::from_utf8_lossy(text).trim_end_matches('\0').to_string())
}

fn read_track(trak: &[u8], file_len: u64, movie_timescale: u32) -> Option<Mp4Track> {
    let tkhd = find_box(trak, b"tkhd")?;
    let default = (*tkhd.get(3)? & 1) != 0;
    let mdia = find_box(trak, b"mdia")?;
    let mut handler = [0u8; 4];
    let hdlr = find_box(mdia, b"hdlr")?;
    handler.copy_from_slice(hdlr.get(8..12)?);
    let name = String::from_utf8_lossy(hdlr.get(24..).unwrap_or_default())
        .trim_end_matches('\0').to_string();
    let handler_name = String::from_utf8_lossy(hdlr.get(24..).unwrap_or_default())
        .split('\0').next().unwrap_or("").to_string();
    let handler_name = track_title(trak).filter(|title| !title.is_empty()).unwrap_or(handler_name);
    let mdhd = find_box(mdia, b"mdhd")?;
    let mdhd_version = *mdhd.first()?;
    if mdhd.len() < if mdhd_version == 1 { 34 } else { 22 } {
        return None;
    }
    let (timescale, media_header_duration) = if mdhd_version == 1 {
        (
            u32::from_be_bytes([mdhd[20], mdhd[21], mdhd[22], mdhd[23]]),
            u64::from_be_bytes([
                mdhd[24], mdhd[25], mdhd[26], mdhd[27], mdhd[28], mdhd[29], mdhd[30], mdhd[31],
            ]),
        )
    } else {
        (
            u32::from_be_bytes([mdhd[12], mdhd[13], mdhd[14], mdhd[15]]),
            u32::from_be_bytes([mdhd[16], mdhd[17], mdhd[18], mdhd[19]]) as u64,
        )
    };
    if timescale == 0 { return None; }
    let (edit_lead_movie_ticks, edit_media_start_ticks, presented_duration_movie_ticks) =
        read_track_edit(trak, movie_timescale, timescale, media_header_duration)?;
    let language_at = if mdhd_version == 1 { 32 } else { 20 };
    let packed = u16::from_be_bytes([*mdhd.get(language_at)?, *mdhd.get(language_at + 1)?]);
    let language_iso639_2 = [
        ((packed >> 10) as u8 & 31) + 0x60,
        ((packed >> 5) as u8 & 31) + 0x60,
        ((packed as u8) & 31) + 0x60,
    ];
    let language = language_iso639_2;
    let enabled = default;
    let alternate_at = if tkhd[0] == 1 { 46 } else { 34 };
    let alternate_group = u16::from_be_bytes([*tkhd.get(alternate_at)?, *tkhd.get(alternate_at + 1)?]);
    let minf = find_box(mdia, b"minf")?;
    if &handler == b"soun" || &handler == b"vide" {
        validate_local_dref(minf)?;
    }
    let stbl = find_box(minf, b"stbl")?;
    let stsd = find_box(stbl, b"stsd")?;
    let (codec, width, height, avcc_record, audio_specific_config_full, sample_entry, is_aac, is_ac3, channels, entry_rate) =
        read_stsd(stsd, handler)?;
    if &handler == b"soun" { validate_clear_audio_entry(&sample_entry).ok()?; }
    let audio_specific_config = audio_specific_config_full.get(..2).map(|bytes| [bytes[0], bytes[1]]).unwrap_or([0, 0]);
    let sample_rate = if &handler == b"soun" {
        if is_aac {
            asc_sample_rate(&audio_specific_config_full).unwrap_or_else(|| if entry_rate == 0 { timescale } else { entry_rate })
        } else if entry_rate == 0 {
            timescale
        } else {
            entry_rate
        }
    } else {
        entry_rate
    };
    if &handler == b"soun" && sample_rate == 0 { return None; }

    let stsz = find_box(stbl, b"stsz")?;
    let uniform = be_u32(stsz, 4)?;
    let sample_count = usize::try_from(be_u32(stsz, 8)?).ok()?;
    if sample_count as u64 > file_len {
        return None;
    }
    if uniform > 0 && (sample_count as u64).checked_mul(u64::from(uniform))? > file_len {
        return None;
    }
    if uniform == 0 && sample_count > (stsz.len().checked_sub(12)? / 4) {
        return None;
    }
    let sizes: Vec<u32> = if uniform > 0 {
        vec![uniform; sample_count]
    } else {
        (0..sample_count).map(|index| be_u32(stsz, 12 + index * 4)).collect::<Option<Vec<_>>>()?
    };

    let mut sample_delta = 0u32;
    let mut duration_ticks = 0u64;
    let mut sample_durations = Vec::new();
    if let Some(stts) = find_box(stbl, b"stts") {
        let count = table_count(stts, 8, 8)?;
        for entry in 0..count {
            let at = 8 + entry * 8;
            let samples = be_u32(stts, at)?;
            let delta = be_u32(stts, at + 4)?;
            if samples > 0 && delta == 0 { return None; }
            if entry == 0 {
                sample_delta = delta;
            }
            let next_count = sample_durations.len().checked_add(samples as usize)?;
            if next_count > sizes.len() { return None; }
            duration_ticks = duration_ticks.checked_add(u64::from(samples) * u64::from(delta))?;
            sample_durations.extend(std::iter::repeat_n(delta, samples as usize));
        }
    } else {
        return None;
    }
    if sample_durations.len() != sizes.len() {
        return None;
    }
    let mut chunk_offsets = Vec::new();
    if let Some(stco) = find_box(stbl, b"stco") {
        let count = table_count(stco, 8, 4)?;
        for i in 0..count {
            let at = 8 + i * 4;
            chunk_offsets.push(u64::from(be_u32(stco, at)?));
        }
    } else if let Some(co64) = find_box(stbl, b"co64") {
        let count = table_count(co64, 8, 8)?;
        for i in 0..count {
            let at = 8 + i * 8;
            chunk_offsets.push(be_u64(co64, at)?);
        }
    } else { return None; }
    // Sample-to-chunk mapping.
    let mut entries: Vec<(u32, u32)> = Vec::new();
    if let Some(stsc) = find_box(stbl, b"stsc") {
        let count = table_count(stsc, 8, 12)?;
        for i in 0..count {
            let at = 8 + i * 12;
            let first = be_u32(stsc, at)?;
            let per_chunk = be_u32(stsc, at + 4)?;
            let description = be_u32(stsc, at + 8)?;
            if first == 0 || (per_chunk == 0 && !sizes.is_empty()) || description != 1
                || entries.last().is_some_and(|(previous, _)| *previous >= first)
            { return None; }
            entries.push((first, per_chunk));
        }
    } else { return None; }
    let offsets = sample_offsets(&entries, &chunk_offsets, &sizes, file_len)?;
    let mut sync_samples = Vec::new();
    if let Some(stss) = find_box(stbl, b"stss") {
        let count = table_count(stss, 8, 4)?;
        for i in 0..count {
            let at = 8 + i * 4;
            let sample = be_u32(stss, at)?;
            if sample == 0 || sample as usize > sizes.len() { return None; }
            sync_samples.push(sample);
        }
    }
    let mut composition_offsets = Vec::new();
    if let Some(ctts) = find_box(stbl, b"ctts") {
        let version = *ctts.first()?;
        if version > 1 { return None; }
        let count = table_count(ctts, 8, 8)?;
        for i in 0..count {
            let at = 8 + i * 8;
            let samples = be_u32(ctts, at)?;
            let offset = if version == 1 {
                i32::from_be_bytes(ctts.get(at + 4..at + 8)?.try_into().ok()?)
            } else {
                i32::try_from(be_u32(ctts, at + 4)?).ok()?
            };
            if composition_offsets.len().checked_add(samples as usize)? > sizes.len() { return None; }
            composition_offsets.extend(std::iter::repeat_n(offset, samples as usize));
        }
        if composition_offsets.len() != sizes.len() { return None; }
    }
    Some(Mp4Track {
        handler,
        language,
        name,
        enabled,
        alternate_group,
        handler_name,
        language_iso639_2,
        default,
        codec,
        width,
        height,
        sample_rate,
        channels,
        avcc_record,
        audio_specific_config,
        audio_specific_config_full,
        sample_entry,
        is_aac,
        is_ac3,
        timescale,
        movie_timescale,
        edit_media_start_ticks,
        edit_lead_movie_ticks,
        presented_duration_movie_ticks,
        sample_delta,
        sample_durations,
        duration_ticks,
        media_start: edit_start(trak).map_or(0, |edit| edit.0),
        start_delay_ms: 0,
        sizes,
        offsets,
        sync_samples,
        composition_offsets,
    })
}

/// Work out where each sample starts, following the sample-to-chunk table.
fn sample_offsets(
    entries: &[(u32, u32)],
    chunk_offsets: &[u64],
    sizes: &[u32],
    file_len: u64,
) -> Option<Vec<u64>> {
    let mut offsets = Vec::with_capacity(sizes.len());
    if entries.is_empty() || chunk_offsets.is_empty() {
        return if sizes.is_empty() { Some(offsets) } else { None };
    }
    let mut sample_index = 0usize;
    for (entry_index, (first_chunk, samples_per_chunk)) in entries.iter().enumerate() {
        let last_chunk = entries
            .get(entry_index + 1)
            .map(|(next, _)| next.saturating_sub(1))
            .unwrap_or(chunk_offsets.len() as u32);
        let mut chunk = (*first_chunk).max(1);
        while chunk <= last_chunk && (chunk as usize) <= chunk_offsets.len() {
            let mut offset = chunk_offsets[chunk as usize - 1];
            for _ in 0..*samples_per_chunk {
                if sample_index >= sizes.len() {
                    break;
                }
                let end = offset.checked_add(u64::from(sizes[sample_index]))?;
                if end > file_len { return None; }
                offsets.push(offset);
                offset = end;
                sample_index += 1;
            }
            chunk += 1;
        }
    }
    if sample_index == sizes.len() { Some(offsets) } else { None }
}

/// Read the sample description of a track.
type StsdInfo = (
    String,
    u32,
    u32,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    bool,
    bool,
    u16,
    u32,
);

fn read_stsd(stsd: &[u8], handler: [u8; 4]) -> Option<StsdInfo> {
    if be_u32(stsd, 4)? != 1 { return None; }
    let entry = boxes(stsd.get(8..)?).into_iter().next()?;
    let (code, (start, end)) = entry;
    // The entry sits behind the version, the flags and the entry count, so
    // its own range is offset by those eight bytes.
    let body = stsd.get(8 + start..8 + end)?;
    let sample_entry = stsd.get(start..8 + end)?.to_vec();
    let codec = String::from_utf8_lossy(&code).into_owned();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut avcc_record = Vec::new();
    let mut audio_specific_config = Vec::new();
    let mut is_aac = false;
    let mut is_ac3 = false;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    if matches!(&code, b"avc1" | b"avc3" | b"hvc1" | b"hev1") {
        if body.len() < 78 { return None; }
        width = u32::from(u16::from_be_bytes([body[24], body[25]]));
        height = u32::from(u16::from_be_bytes([body[26], body[27]]));
        let config_box = if matches!(&code, b"hvc1" | b"hev1") { b"hvcC" } else { b"avcC" };
        if let Some(config) = find_child_box(body, 78, config_box) {
            avcc_record = config.to_vec();
        }
    } else if &handler == b"soun" {
        if body.len() < 28 { return None; }
        is_ac3 = &code == b"ac-3";
        channels = u16::from_be_bytes([body[16], body[17]]);
        sample_rate = u32::from(u16::from_be_bytes([body[24], body[25]]));
        if let Some(esds) = find_child_box(body, 28, b"esds") {
            let object_type = find_esds_object_type(esds);
            is_aac = &code == b"mp4a" && object_type == Some(0x40);
            if is_aac {
                audio_specific_config = find_audio_specific_config(esds)?;
                // MP4 sample entries often say stereo even for a mono AAC stream.
                if audio_specific_config[0] >> 3 == 2 {
                    channels = match (audio_specific_config[1] >> 3) & 15 {
                        n @ 1..=6 => u16::from(n),
                        7 => 8,
                        _ => channels,
                    };
                }
            }
        }
        if is_aac && audio_specific_config.len() < 2 { return None; }
    }
    Some((
        codec,
        width,
        height,
        avcc_record,
        audio_specific_config,
        sample_entry,
        is_aac,
        is_ac3,
        channels,
        sample_rate,
    ))
}

/// Pull the two byte AudioSpecificConfig out of an `esds` box.
fn find_audio_specific_config(esds: &[u8]) -> Option<Vec<u8>> {
    let body = esds.get(4..)?;
    // MPEG descriptor lengths use up to four seven-bit groups. Common
    // encoders write the full four-byte form even for a short ASC.
    for start in 0..body.len() {
        if body[start] != 0x05 {
            continue;
        }
        let mut length = 0usize;
        let mut position = start + 1;
        let mut complete = false;
        for _ in 0..4 {
            let byte = *body.get(position)?;
            position += 1;
            length = (length << 7) | usize::from(byte & 0x7f);
            if byte & 0x80 == 0 {
                complete = true;
                break;
            }
        }
        if complete && length >= 2 && position.checked_add(length)? <= body.len() {
            return Some(body[position..position + length].to_vec());
        }
    }
    None
}

fn find_esds_object_type(esds: &[u8]) -> Option<u8> {
    let body = esds.get(4..)?;
    for start in 0..body.len() {
        if body[start] != 0x04 { continue; }
        let mut length = 0usize;
        let mut position = start + 1;
        for _ in 0..4 {
            let byte = *body.get(position)?;
            position += 1;
            length = (length << 7) | usize::from(byte & 0x7f);
            if byte & 0x80 == 0 {
                if length >= 13 && position.checked_add(length)? <= body.len() {
                    return body.get(position).copied();
                }
                break;
            }
        }
    }
    None
}

fn asc_sample_rate(asc: &[u8]) -> Option<u32> {
    const RATES: [u32; 13] = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000,
        22_050, 16_000, 12_000, 11_025, 8_000, 7_350,
    ];
    let first = *asc.first()?;
    let second = *asc.get(1)?;
    let index = usize::from(((first & 0x07) << 1) | (second >> 7));
    if index == 15 {
        let third = u32::from(*asc.get(2)?);
        let fourth = u32::from(*asc.get(3)?);
        let fifth = u32::from(*asc.get(4)?);
        Some((u32::from(second & 0x7f) << 17) | (third << 9) | (fourth << 1) | (fifth >> 7))
    } else {
        RATES.get(index).copied()
    }
}

/// Blank ancillary padding in leading AAC fill elements without shifting any
/// coded audio bits. Other extension types can contain actual signal data.
pub fn clean_aac_sample(sample: &mut [u8]) -> R<()> {
    fn bits(sample: &[u8], at: usize, count: usize) -> R<usize> {
        let mut value = 0;
        for bit in at..at + count {
            let byte = sample.get(bit / 8).ok_or("Truncated AAC fill element")?;
            value = (value << 1) | usize::from((byte >> (7 - bit % 8)) & 1);
        }
        Ok(value)
    }
    let mut at = 0;
    while bits(sample, at, 3)? == 6 {
        let mut count = bits(sample, at + 3, 4)?;
        at += 7;
        if count == 15 {
            count = 14 + bits(sample, at, 8)?;
            at += 8;
        }
        let end = at + count * 8;
        if end > sample.len().saturating_mul(8) {
            return Err("Truncated AAC fill payload".into());
        }
        if count > 0 && bits(sample, at, 4)? == 0 {
            for bit in at..end {
                sample[bit / 8] &= !(1 << (7 - bit % 8));
            }
        }
        at = end;
    }
    Ok(())
}

/// Read one sample of a track out of an open file.
pub fn read_sample(file: &mut File, track: &Mp4Track, index: usize) -> R<Vec<u8>> {
    let size = *track
        .sizes
        .get(index)
        .ok_or_else(|| "Sample index out of range".to_string())?;
    let offset = *track
        .offsets
        .get(index)
        .ok_or_else(|| "Sample offset out of range".to_string())?;
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Cannot seek to the sample: {e}"))?;
    let mut buffer = vec![0u8; size as usize];
    file.read_exact(&mut buffer)
        .map_err(|e| format!("Cannot read the sample: {e}"))?;
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
    use crate::media_pipeline::types::MemoryPolicy;

    #[test]
    fn a_partial_frame_start_retains_both_clocks() {
        assert_eq!(delayed_rate(25, 1, 21).unwrap(), (1000, 40));
        assert_eq!(delayed_rate(25, 1, 40).unwrap(), (25, 1));
        assert_eq!(delayed_rate(30_000, 1001, 21).unwrap(), (30_000, 1001));
    }

    #[test]
    fn aac_padding_does_not_change_the_next_element() {
        let mut sample = [0xc4, 0x01, 0x55, 0xe3];
        clean_aac_sample(&mut sample).unwrap();
        assert_eq!(sample, [0xc4, 0, 1, 0xe3]);
        let mut extension = [0xc4, 0xd0, 0x55, 0xe3];
        clean_aac_sample(&mut extension).unwrap();
        assert_eq!(extension, [0xc4, 0xd0, 0x55, 0xe3]);
        assert!(clean_aac_sample(&mut [0xde, 0x02]).is_err());
    }

    #[test]
    fn aac_descriptors_accept_expandable_lengths_and_reject_truncation() {
        let short = write_esds_aac(&[0x11, 0x88], 96000);
        assert_eq!(find_audio_specific_config(&short[8..]), Some(vec![0x11, 0x88]));
        let mut nested = vec![0, 0, 0, 0, 3, 0x80, 0x80, 0x80, 25];
        nested.extend_from_slice(&short[14..]);
        assert_eq!(find_audio_specific_config(&nested), Some(vec![0x11, 0x88]));
        assert_eq!(find_audio_specific_config(&nested[..nested.len() - 4]), None);
    }

    #[test]
    fn empty_padding_and_extended_media_do_not_hide_track_tables() {
        let mut bytes = box_wrap(b"free", &[]);
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(b"mdat");
        bytes.extend_from_slice(&20u64.to_be_bytes());
        bytes.extend_from_slice(&[1, 2, 3, 4]);
        bytes.extend_from_slice(&box_wrap(b"moov", b"tracks"));
        assert_eq!(find_box(&bytes, b"moov"), Some(b"tracks".as_slice()));
        bytes[16..24].copy_from_slice(&u64::MAX.to_be_bytes());
        assert!(find_box(&bytes, b"moov").is_none());
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("disc-mp4-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    #[test]
    fn a_written_file_is_faststart_and_carries_no_provenance() {
        let dir = scratch_dir("faststart");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));

        let mut writer = Mp4Writer::create(
            &target,
            w as u32,
            h as u32,
            25,
            &MediaTags {
                title: "Dune".into(),
                ..MediaTags::default()
            },
            &[MarkerSpan {
                start_ms: 0,
                end_ms: 1000,
                kind: MarkerKind::Chapter,
                label: "Opening".into(),
            }],
        )
        .expect("writer");

        let track = writer.add_audio(AudioTrackSpec::aac(
            "English",
            *b"eng",
            48_000,
            2,
            [0x11, 0x90],
        ));
        writer.set_video_config(encoder.avcc_record());

        for f in 0..4usize {
            let y = vec![100u8; w * h];
            let u = vec![120u8; (w / 2) * (h / 2)];
            let v = vec![140u8; (w / 2) * (h / 2)];
            let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, f as u64 * 40_000, f == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .expect("video");
            writer.set_audio_frame_samples(track, 1024);
            writer.write_audio_sample(track, &[0u8; 32]).expect("audio");
        }
        writer.finish().expect("finish");

        let bytes = std::fs::read(&target).expect("read");
        assert_eq!(&bytes[4..8], b"ftyp");
        let moov = bytes.windows(4).position(|w| w == b"moov").expect("moov");
        let mdat = bytes.windows(4).position(|w| w == b"mdat").expect("mdat");
        assert!(moov < mdat, "moov must come before mdat for faststart");
        assert!(bytes.windows(4).any(|w| w == b"chpl"), "chapters must be present");
        verify_clean_metadata(&bytes).expect("clean metadata");
        let movie = find_box(&bytes, b"moov").expect("movie");
        let mvhd = find_box(movie, b"mvhd").expect("movie header");
        let movie_timescale = if mvhd.first() == Some(&1) { be_u32(mvhd, 20) } else { be_u32(mvhd, 12) }
            .expect("the movie clock");
        let picture = find_box(movie, b"trak").expect("picture track");
        let header = find_box(picture, b"tkhd").expect("picture header");
        assert_eq!(header.len(), 84, "picture header has every fixed field");
        let mut old_header = header.to_vec();
        old_header.drain(38..40);
        let old_header = box_wrap(b"tkhd", &old_header);
        let mut old_picture = old_header;
        old_picture.extend_from_slice(&picture[8 + header.len()..]);
        let old_track = read_track(&old_picture, bytes.len() as u64, movie_timescale)
            .expect("older short picture header remains readable");
        assert!(old_track.is_video());
        assert_eq!((old_track.width, old_track.height), (64, 48));
        let tracks = read_tracks(&target).expect("readback tracks");
        assert_eq!(tracks.len(), 2);
        assert!(tracks[0].enabled);
        assert!(tracks[1].enabled);
        assert_eq!(tracks[1].alternate_group, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_scratch_file_does_not_survive_the_write() {
        let dir = scratch_dir("scratch");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(64, 48, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, 64, 32, 25, &MediaTags::default(), &[]).expect("writer");
        writer.set_video_config(encoder.avcc_record());
        let y = vec![80u8; 64 * 48];
        let u = vec![100u8; 32 * 24];
        let v = vec![120u8; 32 * 24];
        let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, 0, true);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video");
        writer.finish().expect("finish");
        assert!(
            !scratch_path(&target, "video").exists(),
            "the scratch file must be removed"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_reordered_track_records_when_each_picture_is_shown() {
        let dir = scratch_dir("ctts");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                .expect("writer");
        writer.set_video_config(encoder.avcc_record());

        // The pictures are coded in the order 0, 3, 2, 1 and shown in the
        // order 0, 1, 2, 3, which is what a B picture does to a track.
        let coded_order = [0usize, 3, 2, 1];
        let offsets = [0i32, 2, 0, -2];
        for (index, frame) in coded_order.iter().enumerate() {
            let y = vec![100u8 + *frame as u8; w * h];
            let u = vec![120u8; (w / 2) * (h / 2)];
            let v = vec![140u8; (w / 2) * (h / 2)];
            let (sample, _) =
                encoder.encode_yuv420p(&topo, &y, &u, &v, *frame as u64 * 40_000, *frame == 0);
            writer
                .write_video_sample_at(&sample.avcc_sample, sample.keyframe, offsets[index])
                .expect("video");
        }
        writer.finish().expect("finish");

        let bytes = std::fs::read(&target).expect("read");
        assert!(
            bytes.windows(4).any(|w| w == b"ctts"),
            "a reordered track must carry a composition offset box"
        );
        assert_eq!(find_box(&bytes, b"moov").and_then(|moov| find_box(moov, b"trak"))
            .and_then(|trak| find_box(trak, b"mdia"))
            .and_then(|mdia| find_box(mdia, b"minf"))
            .and_then(|minf| find_box(minf, b"stbl"))
            .and_then(|stbl| find_box(stbl, b"ctts"))
            .and_then(|ctts| ctts.first().copied()), Some(1));
        verify_clean_metadata(&bytes).expect("clean metadata");

        let tracks = read_tracks(&target).expect("tracks");
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .expect("a video track");
        assert_eq!(video.composition_offsets.len(), 4);
        assert_eq!(video.composition_offsets, vec![0, 2000, 0, -2000]);
        assert_eq!(
            (0..4)
                .map(|i| video.composition_offset_frames(i))
                .collect::<Vec<i32>>(),
            vec![0, 2, 0, -2]
        );
        // The picture that is shown two frames after it is decoded is the
        // second one, and the picture that is shown before it is decoded is
        // the last one.
        assert_eq!(video.composition_offset_frames(1), 2);
        assert_eq!(video.composition_offset_frames(3), -2);
        let mut shown: Vec<usize> = (0..4).collect();
        shown.sort_by_key(|i| {
            *i as i64 * video.sample_delta as i64 + video.composition_offsets[*i] as i64
        });
        assert_eq!(shown, vec![0, 3, 2, 1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_track_that_is_not_reordered_carries_no_composition_offset_box() {
        let dir = scratch_dir("no-ctts");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        for frame in 0..3usize {
            let y = vec![100u8; w * h];
            let u = vec![120u8; (w / 2) * (h / 2)];
            let v = vec![140u8; (w / 2) * (h / 2)];
            let (sample, _) =
                encoder.encode_yuv420p(&topo, &y, &u, &v, frame as u64 * 40_000, frame == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .expect("video");
        }
        writer.finish().expect("finish");
        let bytes = std::fs::read(&target).expect("read");
        assert!(
            !bytes.windows(4).any(|w| w == b"ctts"),
            "a track shown in decode order must carry no composition offset box"
        );
        let tracks = read_tracks(&target).expect("tracks");
        let video = tracks.iter().find(|t| t.is_video()).expect("a video track");
        assert!(video.composition_offsets.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
