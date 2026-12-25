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
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use super::h264::{strip_non_playback_sei, verify_avcc_sample_clean};
use super::metadata::verify_clean_metadata;
use super::types::{MarkerKind, MarkerSpan, MediaTags};

type R<T> = Result<T, String>;

/// Container brand written into the leading `ftyp` box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mp4Brand {
    /// Standard ISO Base Media (`isom` / `mp41`).
    Isom,
    /// Apple audio container (`M4A ` / `mp42`).
    M4a,
    /// QuickTime movie container (`qt  `).
    QuickTime,
}

/// The audio codec carried by one output track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioCodec {
    /// AAC-LC with the given 2-byte ISO 14496-3 AudioSpecificConfig.
    Aac { audio_specific_config: [u8; 2] },
    /// Raw AC-3 syncframes passed through without re-encoding.
    Ac3,
    /// Apple Lossless (ALAC) with the 24-byte `ALACSpecificConfig` magic cookie.
    Alac { magic_cookie: Vec<u8> },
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
                audio_specific_config,
            },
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

    pub fn alac(
        name: impl Into<String>,
        language_iso639_2: [u8; 3],
        sample_rate: u32,
        channels: u16,
        magic_cookie: Vec<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            language_iso639_2,
            sample_rate,
            channels,
            codec: AudioCodec::Alac { magic_cookie },
        }
    }

    fn is_ac3(&self) -> bool {
        matches!(self.codec, AudioCodec::Ac3)
    }
}

/// Subtitle track encoding inside MP4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleFormat {
    /// DVD VobSub (`subp` / `mp4s`).
    VobSub,
    /// 3GPP / QuickTime timed text (`sbtl` / `tx3g`).
    Tx3g,
}

/// Everything the writer needs to know about one selectable subtitle track.
#[derive(Debug, Clone)]
pub struct SubtitleTrackSpec {
    pub name: String,
    pub language_iso639_2: [u8; 3],
    pub width: u32,
    pub height: u32,
    /// 16-color YUV CLUT palette (16 × 4 bytes `00 Y Cr Cb`) from the DVD PGC.
    pub palette_yuv: [u8; 64],
    /// Whether this subtitle track is enabled by default in players.
    pub enabled: bool,
}

struct SubtitleState {
    spec: SubtitleTrackSpec,
    format: SubtitleFormat,
    sizes: Vec<u32>,
    durations: Vec<u32>,
    cursor_ms: u64,
    len_rel: u64,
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
    /// Offset in milliseconds to hold this audio track back via ISO BMFF `edts`/`elst`.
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
    target: PathBuf,
    output_file: Option<File>,
    scratches: Vec<PathBuf>,
    video_scratch: PathBuf,
    video_file: Option<BufWriter<File>>,
    audio_scratch: Vec<PathBuf>,
    audio_files: Vec<Option<BufWriter<File>>>,
    subtitle_scratch: Vec<PathBuf>,
    subtitle_files: Vec<Option<BufWriter<File>>>,
    width: u32,
    height: u32,
    fps: u32,
    picture_rate: Option<(u32, u32)>,
    brand: Mp4Brand,
    video_fourcc: [u8; 4],
    video_config_fourcc: [u8; 4],
    color_nclx: Option<(u16, u16, u16, bool)>,
    avcc_record: Vec<u8>,
    video: VideoState,
    audio: Vec<AudioState>,
    subtitles: Vec<SubtitleState>,
    tags: MediaTags,
    chapters: Vec<MarkerSpan>,
    quicktime_brand: bool,
    exclusive: bool,
}

impl Mp4Writer {
    /// Start a new MP4 or QuickTime `.mov` file. The scratch files beside the
    /// target collect the sample payload until the header is known.
    pub fn create(
        target: &Path,
        width: u32,
        height: u32,
        fps: u32,
        tags: &MediaTags,
        chapters: &[MarkerSpan],
    ) -> R<Self> {
        Self::create_with_policy(target, None, width, height, fps, tags, chapters, false)
    }

    /// Start a new MP4 file using an already exclusively-opened output file
    /// descriptor so finalization writes directly into it without reopening
    /// `target` by path (preventing TOCTOU overwrites and symlink clobbers).
    pub fn create_with_file(
        target: &Path,
        output_file: File,
        width: u32,
        height: u32,
        fps: u32,
        tags: &MediaTags,
        chapters: &[MarkerSpan],
    ) -> R<Self> {
        Self::create_with_policy(
            target,
            Some(output_file),
            width,
            height,
            fps,
            tags,
            chapters,
            true,
        )
    }

    /// Start a new MP4 or QuickTime `.mov` file that refuses any pre-existing
    /// target path or symlink (`create_new`) and preserves exact source audio
    /// track order.
    pub fn create_exclusive(
        target: &Path,
        width: u32,
        height: u32,
        fps: u32,
        tags: &MediaTags,
        chapters: &[MarkerSpan],
    ) -> R<Self> {
        match std::fs::symlink_metadata(target) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "Refusing to write through symbolic link output path: {}",
                        target.display()
                    ));
                }
                return Err(format!(
                    "Refusing to overwrite existing output path: {}",
                    target.display()
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!(
                    "Cannot inspect output path {}: {e}",
                    target.display()
                ))
            }
        }
        Self::create_with_policy(target, None, width, height, fps, tags, chapters, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_with_policy(
        target: &Path,
        mut output_file: Option<File>,
        width: u32,
        height: u32,
        fps: u32,
        tags: &MediaTags,
        chapters: &[MarkerSpan],
        exclusive: bool,
    ) -> R<Self> {
        let (video_scratch, scratch_file) = open_unique_scratch_file(target, "video")?;
        let quicktime_brand = target
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mov"));
        if let Some(ref mut file) = output_file {
            let initial_brand = if quicktime_brand { Mp4Brand::QuickTime } else { Mp4Brand::Isom };
            let ftyp = build_ftyp(initial_brand);
            file.write_all(&ftyp)
                .and_then(|_| file.flush())
                .map_err(|e| format!("Cannot write the initial file header: {e}"))?;
        }
        Ok(Self {
            target: target.to_path_buf(),
            output_file,
            scratches: vec![video_scratch.clone()],
            video_scratch,
            video_file: Some(BufWriter::new(scratch_file)),
            audio_scratch: Vec::new(),
            audio_files: Vec::new(),
            subtitle_scratch: Vec::new(),
            subtitle_files: Vec::new(),
            width,
            height,
            fps: fps.max(1),
            picture_rate: None,
            brand: if quicktime_brand { Mp4Brand::QuickTime } else { Mp4Brand::Isom },
            video_fourcc: *b"avc1",
            video_config_fourcc: *b"avcC",
            color_nclx: None,
            avcc_record: Vec::new(),
            video: VideoState {
                delay_ms: 0,
                sizes: Vec::new(),
                keyframes: Vec::new(),
                durations: Vec::new(),
                composition_offsets: Vec::new(),
            },
            audio: Vec::new(),
            subtitles: Vec::new(),
            tags: tags.clone(),
            chapters: chapters.to_vec(),
            quicktime_brand,
            exclusive,
        })
    }

    /// Supply the `avcC` decoder configuration record for the H.264 track.
    pub fn set_video_config(&mut self, avcc_record: Vec<u8>) {
        self.video_fourcc = *b"avc1";
        self.video_config_fourcc = *b"avcC";
        self.avcc_record = avcc_record;
    }

    /// Supply a custom visual sample entry fourcc (`avc1` / `hvc1`), its
    /// configuration box fourcc (`avcC` / `hvcC`), and raw configuration bytes.
    pub fn set_video_codec(
        &mut self,
        sample_fourcc: [u8; 4],
        config_fourcc: [u8; 4],
        config_record: Vec<u8>,
    ) {
        self.video_fourcc = sample_fourcc;
        self.video_config_fourcc = config_fourcc;
        self.avcc_record = config_record;
    }

    /// Select the container brand written into the leading `ftyp` box (`isom`, `M4A `, or `qt  `).
    pub fn set_brand(&mut self, brand: Mp4Brand) {
        self.brand = brand;
    }

    /// Supply ISO BMFF `colr` (`nclx`) colourimetry metadata for the video track.
    pub fn set_color_info(
        &mut self,
        primaries: u16,
        transfer: u16,
        matrix: u16,
        full_range: bool,
    ) {
        self.color_nclx = Some((primaries, transfer, matrix, full_range));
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
        match open_unique_scratch_file(&self.target, &format!("audio{index}")) {
            Ok((scratch, file)) => {
                self.audio_files.push(Some(BufWriter::new(file)));
                self.audio_scratch.push(scratch.clone());
                self.scratches.push(scratch);
            }
            Err(_) => {
                // The track cannot be written, so it is left empty and the
                // write of its samples reports the failure.
                self.audio_files.push(None);
                self.audio_scratch.push(PathBuf::new());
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
            lead_ms: 0,
        });
        index
    }

    /// Hold the track back by the given number of milliseconds.
    ///
    /// A disc can start with pictures that have no sound, so the sound track
    /// starts later than the picture. An ISO/IEC 14496-12 `edts`/`elst` empty
    /// edit holds the track back cleanly while keeping every sample's `stts`
    /// duration intact.
    pub fn set_audio_lead_ms(&mut self, track: usize, milliseconds: u64) {
        if let Some(state) = self.audio.get_mut(track) {
            state.lead_ms = milliseconds;
        }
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
        let cleaned;
        let payload = if matches!(&self.video_fourcc, b"avc1" | b"avc3") {
            cleaned = strip_non_playback_sei(sample);
            verify_avcc_sample_clean(&cleaned)?;
            cleaned.as_slice()
        } else {
            sample
        };
        self.video_file
            .as_mut()
            .ok_or_else(|| "The writer is already closed".to_string())?
            .write_all(payload)
            .map_err(|e| format!("Cannot write the video sample: {e}"))?;
        if keyframe {
            self.video.keyframes.push(self.video.sizes.len() as u32 + 1);
        }
        self.video.sizes.push(payload.len() as u32);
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

    /// Declare a selectable DVD VobSub (`subp` / `mp4s`) subtitle track.
    pub fn add_subtitle(&mut self, spec: SubtitleTrackSpec) -> usize {
        self.add_subtitle_with_format(spec, SubtitleFormat::VobSub)
    }

    /// Declare a selectable timed-text (`sbtl` / `tx3g`) subtitle track.
    pub fn add_text_subtitle(&mut self, spec: SubtitleTrackSpec) -> usize {
        self.add_subtitle_with_format(spec, SubtitleFormat::Tx3g)
    }

    fn add_subtitle_with_format(&mut self, spec: SubtitleTrackSpec, format: SubtitleFormat) -> usize {
        let index = self.subtitles.len();
        match open_unique_scratch_file(&self.target, &format!("sub{index}")) {
            Ok((scratch, file)) => {
                self.subtitle_files.push(Some(BufWriter::new(file)));
                self.subtitle_scratch.push(scratch.clone());
                self.scratches.push(scratch);
            }
            Err(_) => {
                // The track cannot be written, so it is left empty and the
                // write of its samples reports the failure.
                self.subtitle_files.push(None);
                self.subtitle_scratch.push(PathBuf::new());
            }
        }
        self.subtitles.push(SubtitleState {
            spec,
            format,
            sizes: Vec::new(),
            durations: Vec::new(),
            cursor_ms: 0,
            len_rel: 0,
        });
        index
    }

    /// Append one timed DVD SPU subtitle packet at `pts_ms` lasting `duration_ms`.
    /// Any leading or inter-cue silence gap is bridged with a 2-byte empty
    /// VobSub clear packet (`[0x00, 0x00]`) so every player shows and clears
    /// cues at the exact millisecond.
    pub fn write_subtitle_sample(
        &mut self,
        track: usize,
        pts_ms: u64,
        duration_ms: u64,
        spu: &[u8],
    ) -> R<()> {
        if spu.is_empty() {
            return Ok(());
        }
        let state = self
            .subtitles
            .get_mut(track)
            .ok_or_else(|| "Unknown subtitle track".to_string())?;
        let file = self
            .subtitle_files
            .get_mut(track)
            .and_then(|f| f.as_mut())
            .ok_or_else(|| "The subtitle writer is already closed".to_string())?;

        if pts_ms > state.cursor_ms {
            let gap = (pts_ms - state.cursor_ms).min(u64::from(u32::MAX)) as u32;
            const EMPTY_SPU: [u8; 2] = [0x00, 0x00];
            file.write_all(&EMPTY_SPU)
                .map_err(|e| format!("Cannot write subtitle gap sample: {e}"))?;
            state.sizes.push(EMPTY_SPU.len() as u32);
            state.durations.push(gap.max(1));
            state.len_rel += EMPTY_SPU.len() as u64;
            state.cursor_ms = pts_ms;
        }
        let dur = duration_ms.clamp(1, u64::from(u32::MAX)) as u32;
        file.write_all(spu)
            .map_err(|e| format!("Cannot write subtitle sample: {e}"))?;
        state.sizes.push(spu.len() as u32);
        state.durations.push(dur);
        state.len_rel += spu.len() as u64;
        state.cursor_ms = state.cursor_ms.saturating_add(u64::from(dur));
        Ok(())
    }

    /// Record how many samples of one channel an audio frame carries.
    pub fn set_audio_frame_samples(&mut self, track: usize, samples_per_channel: u32) {
        if let Some(state) = self.audio.get_mut(track) {
            state.samples_per_channel = samples_per_channel;
        }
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
        for index in 0..self.subtitle_files.len() {
            if let Some(mut file) = self.subtitle_files[index].take() {
                file.flush()
                    .map_err(|e| format!("Cannot flush the subtitle scratch file: {e}"))?;
                let file = file
                    .into_inner()
                    .map_err(|e| format!("Cannot close the subtitle scratch file: {e}"))?;
                drop(file);
            }
        }

        // An explicitly selected brand wins; otherwise a `.mov` target keeps
        // the automatic QuickTime branding.
        let brand = match self.brand {
            Mp4Brand::Isom if self.quicktime_brand => Mp4Brand::QuickTime,
            explicit => explicit,
        };
        let ftyp = build_ftyp(brand);
        let order = self.ordered_audio();

        // Relative layout inside the mdat payload: video first, then each audio
        // track, then each subtitle track.
        let mut cursor: u64 = self.video.sizes.iter().map(|s| u64::from(*s)).sum();
        let mut audio_rel = Vec::with_capacity(self.audio.len());
        for state in &self.audio {
            audio_rel.push(cursor);
            cursor += state.len_rel;
        }
        let mut sub_rel = Vec::with_capacity(self.subtitles.len());
        for state in &self.subtitles {
            sub_rel.push(cursor);
            cursor += state.len_rel;
        }
        let payload_len = cursor;

        let large_mdat = payload_len + 16 > u64::from(u32::MAX);
        let mdat_header_len: u64 = if large_mdat { 16 } else { 8 };
        let use_co64 = payload_len + 1_048_576 > u64::from(u32::MAX);

        let zero_audio = vec![0u64; self.audio.len()];
        let zero_subs = vec![0u64; self.subtitles.len()];
        let moov_pass1 = self.build_moov(&order, &zero_audio, &zero_subs, 0, use_co64);
        let mdat_data_start = ftyp.len() as u64 + moov_pass1.len() as u64 + mdat_header_len;
        let audio_abs: Vec<u64> = audio_rel.iter().map(|r| mdat_data_start + r).collect();
        let sub_abs: Vec<u64> = sub_rel.iter().map(|r| mdat_data_start + r).collect();
        let moov = self.build_moov(&order, &audio_abs, &sub_abs, mdat_data_start, use_co64);
        if moov.len() != moov_pass1.len() {
            return Err("The movie header changed size between passes".into());
        }

        let final_file = match self.output_file.take() {
            Some(mut file) => {
                file.seek(SeekFrom::Start(0))
                    .and_then(|_| file.set_len(0))
                    .map_err(|e| format!("Cannot rewind the output file: {e}"))?;
                file
            }
            None if self.exclusive => OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&self.target)
                .map_err(|e| format!("Cannot create the output file: {e}"))?,
            None => OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&self.target)
                .map_err(|e| format!("Cannot create the output file: {e}"))?,
        };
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
            let meta = std::fs::symlink_metadata(path)
                .map_err(|e| format!("Cannot inspect the scratch file: {e}"))?;
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err("Refusing non-regular scratch file".into());
            }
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
        for scratch in &self.subtitle_scratch {
            copy(scratch, &mut out)?;
        }
        out.flush()
            .map_err(|e| format!("Cannot flush the output file: {e}"))?;
        drop(out);
        for scratch in &self.scratches {
            let _ = std::fs::remove_file(scratch);
        }

        // A movie's metadata is its file type and movie header. The media
        // data box is picture and sound, where any four-byte sequence can
        // occur by chance, so the header is proved and the payload is not
        // mistaken for metadata.
        let mut header = ftyp;
        header.extend_from_slice(&moov);
        verify_clean_metadata(&header)?;
        Ok(())
    }

    /// Keep every sound track in the order it was declared.
    ///
    /// The callers put the selected main track first, followed by the alternate
    /// tracks. Reordering here moved an alternate ahead of the selected track,
    /// changed which language a player opened by default, and made verification
    /// compare the digests in a different order from the one they were built in.
    fn ordered_audio(&self) -> Vec<usize> {
        (0..self.audio.len()).collect()
    }

    fn audio_duration_ms(&self) -> u32 {
        self.audio
            .iter()
            .map(|state| {
                let sr = u64::from(state.spec.sample_rate.max(1));
                let ticks: u64 = if state.durations.is_empty() {
                    (state.sizes.len() as u64) * u64::from(state.samples_per_channel.max(1))
                } else {
                    state.durations.iter().map(|&d| u64::from(d)).sum()
                };
                let play_ticks = ticks.saturating_sub(state.media_start);
                let audio_play_ms = ((play_ticks.saturating_mul(1000) + sr / 2) / sr).max(1);
                state
                    .lead_ms
                    .saturating_add(audio_play_ms)
                    .min(u64::from(u32::MAX)) as u32
            })
            .max()
            .unwrap_or(0)
    }

    fn build_moov(
        &self,
        order: &[usize],
        audio_offsets: &[u64],
        subtitle_offsets: &[u64],
        video_offset: u64,
        use_co64: bool,
    ) -> Vec<u8> {
        let has_video = !self.video.sizes.is_empty() || (self.width > 0 && self.height > 0);
        let movie_dur_ms = if has_video {
            let pic_ms = self.picture_duration_ms().saturating_add(self.video.delay_ms);
            if pic_ms > 0 {
                pic_ms
            } else {
                self.audio_duration_ms()
            }
        } else {
            self.audio_duration_ms()
        };
        let first_audio_id: u32 = if has_video { 2 } else { 1 };
        let active_subs = self.subtitles.iter().filter(|s| !s.sizes.is_empty()).count();
        let next_track_id = (2 + order.len() + active_subs) as u32;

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
            let track_id = first_audio_id + idx as u32;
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
        let mut sub_track_id = (2 + order.len()) as u32;
        for (idx, state) in self.subtitles.iter().enumerate() {
            if state.sizes.is_empty() {
                continue;
            }
            moov_body.extend_from_slice(&self.build_subtitle_trak(
                idx,
                sub_track_id,
                movie_dur_ms,
                subtitle_offsets[idx],
                use_co64,
            ));
            sub_track_id += 1;
        }
        if let Some(udta) = self.build_udta() {
            moov_body.extend_from_slice(&udta);
        }
        box_wrap(b"moov", &moov_body)
    }

    /// Build the composition offset box that tells a player when each sample
    /// is shown.
    ///
    /// The offsets are stored as they are, except that the whole set is moved
    /// forward until the earliest offset is zero. A box of the unsigned kind
    /// cannot hold a negative offset, and moving every picture by the same
    /// amount keeps the order they are shown in.
    fn build_ctts(&self) -> Option<Vec<u8>> {
        let offsets = &self.video.composition_offsets;
        let delay = self.video_delay_ticks().unwrap_or(0);
        if offsets.is_empty() || (delay == 0 && offsets.iter().all(|o| *o == 0)) {
            return None;
        }
        let earliest = offsets.iter().copied().min().unwrap_or(0);
        let shift = if earliest < 0 { -earliest } else { 0 };
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for offset in offsets {
            let ticks = (offset + shift) as u32 * self.picture_rate.map_or(VIDEO_SAMPLE_DELTA, |(_, d)| d) + delay;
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
        Some(full_box(b"ctts", 0, 0, &body))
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

        let cfg_box = box_wrap(&self.video_config_fourcc, &self.avcc_record);
        let mut vis_body = Vec::with_capacity(78 + cfg_box.len());
        vis_body.extend_from_slice(&[0u8; 6]);
        vis_body.extend_from_slice(&1u16.to_be_bytes());
        vis_body.extend_from_slice(&[0u8; 16]);
        vis_body.extend_from_slice(&(self.width as u16).to_be_bytes());
        vis_body.extend_from_slice(&(self.height as u16).to_be_bytes());
        vis_body.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        vis_body.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        vis_body.extend_from_slice(&0u32.to_be_bytes());
        vis_body.extend_from_slice(&1u16.to_be_bytes());
        vis_body.extend_from_slice(&[0u8; 32]);
        vis_body.extend_from_slice(&0x0018u16.to_be_bytes());
        vis_body.extend_from_slice(&(-1i16).to_be_bytes());
        vis_body.extend_from_slice(&cfg_box);
        if let Some((primaries, transfer, matrix, full_range)) = self.color_nclx {
            let mut colr_body = Vec::with_capacity(11);
            colr_body.extend_from_slice(b"nclx");
            colr_body.extend_from_slice(&primaries.to_be_bytes());
            colr_body.extend_from_slice(&transfer.to_be_bytes());
            colr_body.extend_from_slice(&matrix.to_be_bytes());
            colr_body.push(if full_range { 0x80 } else { 0x00 });
            vis_body.extend_from_slice(&box_wrap(b"colr", &colr_body));
        }
        let avc1 = box_wrap(&self.video_fourcc, &vis_body);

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
            sample_count.saturating_mul(spf)
        } else {
            state.durations.iter().copied().fold(0u32, u32::saturating_add)
        };
        let play_ticks = u64::from(media_dur).saturating_sub(state.media_start);
        let audio_play_ms = ((u128::from(play_ticks) * 1000 + u128::from(sr) / 2)
            / u128::from(sr))
        .max(1) as u64;
        let track_dur_ms = if state.lead_ms > 0 {
            state
                .lead_ms
                .saturating_add(audio_play_ms)
                .min(u64::from(movie_dur_ms.max(1))) as u32
        } else {
            movie_dur_ms
        };

        let tkhd_flags = if is_default { 0x000003 } else { 0x000002 };
        let mut tkhd_body = Vec::with_capacity(80);
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&track_id.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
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
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&sr.to_be_bytes());
        mdhd_body.extend_from_slice(&media_dur.to_be_bytes());
        mdhd_body.extend_from_slice(&pack_iso639_2(&spec.language_iso639_2).to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        let mdhd = full_box(b"mdhd", 0, 0, &mdhd_body);

        let hdlr = write_hdlr(b"soun", &spec.name);
        let smhd = full_box(b"smhd", 0, 0, &[0u8; 4]);
        let dinf = write_dinf();

        let total_audio_bytes: u64 = state.sizes.iter().map(|s| u64::from(*s)).sum();
        let dur_secs = (f64::from(media_dur) / f64::from(sr)).max(0.1);
        let avg_bps = ((total_audio_bytes as f64 * 8.0) / dur_secs).clamp(64_000.0, 1_536_000.0) as u32;

        let (fourcc, sample_bits, codec_cfg) = match &spec.codec {
            AudioCodec::Aac {
                audio_specific_config,
            } => (b"mp4a", 16u16, write_esds_aac(audio_specific_config, avg_bps)),
            AudioCodec::Ac3 => (b"ac-3", 16u16, write_dac3(&state.header)),
            AudioCodec::Alac { magic_cookie } => {
                let bits = magic_cookie.get(5).copied().map(u16::from).unwrap_or(24);
                (b"alac", bits, full_box(b"alac", 0, 0, magic_cookie))
            }
        };

        let mut entry_body = Vec::with_capacity(28 + codec_cfg.len());
        entry_body.extend_from_slice(&[0u8; 6]);
        entry_body.extend_from_slice(&1u16.to_be_bytes());
        entry_body.extend_from_slice(&[0u8; 8]);
        entry_body.extend_from_slice(&spec.channels.to_be_bytes());
        entry_body.extend_from_slice(&sample_bits.to_be_bytes());
        entry_body.extend_from_slice(&0u16.to_be_bytes());
        entry_body.extend_from_slice(&0u16.to_be_bytes());
        entry_body.extend_from_slice(&(sr.min(0xFFFF) << 16).to_be_bytes());
        entry_body.extend_from_slice(&codec_cfg);
        let sample_entry = box_wrap(fourcc, &entry_body);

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
        if state.lead_ms > 0 {
            // ISO/IEC 14496-12 empty edit followed by normal playback edit so
            // sample 0 is truly delayed by `lead_ms` without corrupting `stts`.
            let mut edit = Vec::new();
            edit.extend_from_slice(&2u32.to_be_bytes());
            edit.extend_from_slice(&state.lead_ms.to_be_bytes());
            edit.extend_from_slice(&(-1i64).to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            edit.extend_from_slice(&audio_play_ms.to_be_bytes());
            edit.extend_from_slice(&(state.media_start as i64).to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            trak_body.extend_from_slice(&box_wrap(b"edts", &full_box(b"elst", 1, 0, &edit)));
        } else if state.media_start > 0 {
            let mut edit = Vec::new();
            edit.extend_from_slice(&1u32.to_be_bytes());
            edit.extend_from_slice(&u64::from(movie_dur_ms).to_be_bytes());
            edit.extend_from_slice(&state.media_start.to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            trak_body.extend_from_slice(&box_wrap(b"edts", &full_box(b"elst", 1, 0, &edit)));
        }
        trak_body.extend_from_slice(&mdia);
        box_wrap(b"trak", &trak_body)
    }

    fn build_subtitle_trak(
        &self,
        track: usize,
        track_id: u32,
        movie_dur_ms: u32,
        chunk_offset: u64,
        use_co64: bool,
    ) -> Vec<u8> {
        let state = &self.subtitles[track];
        let spec = &state.spec;
        let sample_count = state.sizes.len() as u32;
        let media_dur = state
            .durations
            .iter()
            .copied()
            .fold(0u32, u32::saturating_add)
            .max(1);

        let tkhd_flags = if spec.enabled { 0x000003 } else { 0x000002 };
        let mut tkhd_body = Vec::with_capacity(80);
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&track_id.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&movie_dur_ms.to_be_bytes());
        tkhd_body.extend_from_slice(&[0u8; 8]);
        tkhd_body.extend_from_slice(&0u16.to_be_bytes()); // layer
        tkhd_body.extend_from_slice(&2u16.to_be_bytes()); // alternate_group = 2 (subtitles)
        tkhd_body.extend_from_slice(&0u16.to_be_bytes()); // volume = 0
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&identity_matrix());
        tkhd_body.extend_from_slice(&(spec.width.max(1) << 16).to_be_bytes());
        tkhd_body.extend_from_slice(&(spec.height.max(1) << 16).to_be_bytes());
        let tkhd = full_box(b"tkhd", 0, tkhd_flags, &tkhd_body);

        let mut mdhd_body = Vec::with_capacity(20);
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&1000u32.to_be_bytes()); // 1000 Hz millisecond clock
        mdhd_body.extend_from_slice(&media_dur.to_be_bytes());
        mdhd_body.extend_from_slice(&pack_iso639_2(&spec.language_iso639_2).to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        let mdhd = full_box(b"mdhd", 0, 0, &mdhd_body);

        let (hdlr, sample_entry) = match state.format {
            SubtitleFormat::VobSub => {
                let hdlr = write_hdlr(b"subp", &spec.name);
                let esds = write_esds_vobsub(&spec.palette_yuv);
                let mut entry_body = Vec::with_capacity(8 + esds.len());
                entry_body.extend_from_slice(&[0u8; 6]);
                entry_body.extend_from_slice(&1u16.to_be_bytes());
                entry_body.extend_from_slice(&esds);
                (hdlr, box_wrap(b"mp4s", &entry_body))
            }
            SubtitleFormat::Tx3g => {
                let hdlr = write_hdlr(b"sbtl", &spec.name);
                let mut tx3g = Vec::with_capacity(64);
                tx3g.extend_from_slice(&[0u8; 6]); // reserved
                tx3g.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
                tx3g.extend_from_slice(&0u32.to_be_bytes()); // displayFlags
                tx3g.push(1); // horizontal justification (center)
                tx3g.push(0xFF); // vertical justification (bottom)
                tx3g.extend_from_slice(&[0, 0, 0, 0]); // bg RGBA transparent
                tx3g.extend_from_slice(&0i16.to_be_bytes()); // defaultTextBox top
                tx3g.extend_from_slice(&0i16.to_be_bytes()); // left
                tx3g.extend_from_slice(&(spec.height.min(u32::from(i16::MAX as u16)) as i16).to_be_bytes()); // bottom
                tx3g.extend_from_slice(&(spec.width.min(u32::from(i16::MAX as u16)) as i16).to_be_bytes()); // right
                tx3g.extend_from_slice(&0u16.to_be_bytes()); // startChar
                tx3g.extend_from_slice(&0u16.to_be_bytes()); // endChar
                tx3g.extend_from_slice(&1u16.to_be_bytes()); // fontID
                tx3g.push(0); // faceStyleFlags
                tx3g.push(18); // fontSize
                tx3g.extend_from_slice(&[255, 255, 255, 255]); // textColor RGBA white
                let mut ftab = Vec::new();
                ftab.extend_from_slice(&1u16.to_be_bytes());
                ftab.extend_from_slice(&1u16.to_be_bytes());
                let font = b"Sans";
                ftab.push(font.len() as u8);
                ftab.extend_from_slice(font);
                tx3g.extend_from_slice(&box_wrap(b"ftab", &ftab));
                (hdlr, box_wrap(b"tx3g", &tx3g))
            }
        };
        let nmhd = full_box(b"nmhd", 0, 0, &[]);
        let dinf = write_dinf();

        let mut stsd_body = Vec::with_capacity(4 + sample_entry.len());
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&sample_entry);
        let stsd = full_box(b"stsd", 0, 0, &stsd_body);

        let mut stts_body = Vec::with_capacity(4 + state.durations.len() * 8);
        let mut runs = 0u32;
        stts_body.extend_from_slice(&runs.to_be_bytes());
        for run in state.durations.chunk_by(|a, b| a == b) {
            runs += 1;
            stts_body.extend_from_slice(&(run.len() as u32).to_be_bytes());
            stts_body.extend_from_slice(&run[0].to_be_bytes());
        }
        stts_body[..4].copy_from_slice(&runs.to_be_bytes());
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
        minf_body.extend_from_slice(&nmhd);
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
        if let Some(file) = self.output_file.take() {
            drop(file);
            let _ = std::fs::remove_file(&self.target);
        }
    }
}

fn open_unique_scratch_file(target: &Path, part: &str) -> R<(PathBuf, File)> {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(1);

    let base = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "output.mp4".to_string());
    let pid = std::process::id();

    for attempt in 0u64..32 {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let mut h1 = RandomState::new().build_hasher();
        h1.write_u32(pid);
        h1.write_u64(seq);
        h1.write_u128(nanos);
        h1.write_u64(attempt);
        let r1 = h1.finish();
        let mut h2 = RandomState::new().build_hasher();
        h2.write_u64(r1 ^ 0x9E37_79B9_7F4A_7C15);
        h2.write(part.as_bytes());
        let r2 = h2.finish();

        let candidate = target.with_file_name(format!(
            ".{base}.tmp-{pid:x}-{seq:x}-{r1:016x}{r2:016x}.{part}"
        ));
        if std::fs::symlink_metadata(&candidate).is_ok() {
            continue;
        }
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("Cannot open the scratch file: {e}")),
        }
    }
    Err("Cannot allocate a unique scratch file".into())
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

fn build_ftyp(brand: Mp4Brand) -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    match brand {
        Mp4Brand::Isom => {
            body.extend_from_slice(b"isom");
            body.extend_from_slice(&0x0000_0200u32.to_be_bytes());
            body.extend_from_slice(b"isom");
            body.extend_from_slice(b"iso2");
            body.extend_from_slice(b"avc1");
            body.extend_from_slice(b"mp41");
        }
        Mp4Brand::M4a => {
            body.extend_from_slice(b"M4A ");
            body.extend_from_slice(&0u32.to_be_bytes());
            body.extend_from_slice(b"M4A ");
            body.extend_from_slice(b"mp42");
            body.extend_from_slice(b"isom");
            body.extend_from_slice(b"iso2");
        }
        Mp4Brand::QuickTime => {
            body.extend_from_slice(b"qt  ");
            body.extend_from_slice(&0x2005_0300u32.to_be_bytes());
            body.extend_from_slice(b"qt  ");
        }
    }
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

fn write_esds_aac(asc: &[u8; 2], bitrate_bps: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(40);
    body.push(0x03);
    body.push(25);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0x00);

    body.push(0x04);
    body.push(17);
    body.push(0x40);
    body.push(0x15);
    body.extend_from_slice(&[0x00, 0x06, 0x00]);
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.extend_from_slice(&bitrate_bps.to_be_bytes());

    body.push(0x05);
    body.push(asc.len() as u8);
    body.extend_from_slice(asc);

    body.push(0x06);
    body.push(0x01);
    body.push(0x02);

    full_box(b"esds", 0, 0, &body)
}

/// Build the ISO/IEC 14496-1 `esds` descriptor for a DVD VobSub (`mp4s`)
/// track carrying `objectTypeIndication = 0xE0` and the 64-byte YUV CLUT.
fn write_esds_vobsub(palette_yuv: &[u8; 64]) -> Vec<u8> {
    let dec_specific_len = 2 + palette_yuv.len(); // tag(1) + len(1) + 64 = 66
    let dec_config_body_len = 13 + dec_specific_len; // 79
    let es_desc_body_len = 3 + (2 + dec_config_body_len) + 3; // 3 + 81 + 3 = 87

    let mut body = Vec::with_capacity(2 + es_desc_body_len);
    body.push(0x03); // ES_DescrTag
    body.push(es_desc_body_len as u8);
    body.extend_from_slice(&0u16.to_be_bytes()); // ES_ID
    body.push(0x00); // flags

    body.push(0x04); // DecoderConfigDescrTag
    body.push(dec_config_body_len as u8);
    body.push(0xE0); // objectTypeIndication = DVD Subpicture (VobSub)
    body.push(0xE1); // streamType = 0x38 (private subtitle) << 2 | 1
    body.extend_from_slice(&[0x00, 0x00, 0x00]); // bufferSizeDB
    body.extend_from_slice(&64_000u32.to_be_bytes()); // maxBitrate
    body.extend_from_slice(&0u32.to_be_bytes()); // avgBitrate

    body.push(0x05); // DecSpecificInfoTag
    body.push(palette_yuv.len() as u8);
    body.extend_from_slice(palette_yuv);

    body.push(0x06); // SLConfigDescrTag
    body.push(0x01);
    body.push(0x02);

    full_box(b"esds", 0, 0, &body)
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
    /// The track number the movie header assigns. The fragment headers of a
    /// fragmented recording name their samples with this number.
    pub track_id: u32,
    pub handler: [u8; 4],
    pub language: [u8; 3],
    pub name: String,
    pub enabled: bool,
    pub alternate_group: u16,
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub sample_rate: u32,
    pub channels: u16,
    pub avcc_record: Vec<u8>,
    pub field_order: Option<(u8, u8)>,
    pub audio_specific_config: [u8; 2],
    pub audio_specific_config_raw: Vec<u8>,
    pub alac_cookie: Vec<u8>,
    pub is_ac3: bool,
    pub timescale: u32,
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
    /// True when the track holds an H.264 video stream.
    pub fn is_video(&self) -> bool {
        &self.handler == b"vide"
    }

    /// True when the track holds an audio stream.
    pub fn is_audio(&self) -> bool {
        &self.handler == b"soun"
    }

    /// True when the track holds a subtitle / subpicture stream.
    pub fn is_subtitle(&self) -> bool {
        matches!(&self.handler, b"subp" | b"subt" | b"sbtl" | b"text" | b"clcp")
    }

    /// Raw AudioSpecificConfig bytes from `esds` (preserving any trailing
    /// sync extension such as explicit backward-compatible SBR/PS signaling).
    pub fn aac_config(&self) -> &[u8] {
        if !self.audio_specific_config_raw.is_empty() {
            &self.audio_specific_config_raw
        } else {
            &self.audio_specific_config
        }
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
            if pos + 16 > data.len() {
                break;
            }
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
            let Some(end) = usize::try_from(large).ok().and_then(|len| pos.checked_add(len)) else {
                break;
            };
            (pos + 16, end)
        } else if size == 0 {
            (pos + 8, data.len())
        } else {
            let Some(end) = pos.checked_add(size) else { break };
            (pos + 8, end)
        };
        // An empty padding box is valid, including between ftyp and mdat.
        if end < start || end > data.len() {
            break;
        }
        out.push((fourcc, (start, end)));
        if size == 0 {
            break;
        }
        pos = end;
    }
    out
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

/// Read every top-level box of one kind without loading the rest of the
/// file, pairing each box's absolute position with its body.
///
/// The movie header carries the track tables and a fragmented recording
/// carries its sample tables in the movie fragments, so a feature-length
/// payload never has to be read into memory just to inspect what the file
/// holds.
fn top_level_bodies(path: &Path, wanted: &[u8; 4]) -> R<Vec<(u64, Vec<u8>)>> {
    let mut file = File::open(path).map_err(|e| format!("Cannot read the source: {e}"))?;
    let len = file
        .metadata()
        .map_err(|e| format!("Cannot read the source: {e}"))?
        .len();
    let mut out = Vec::new();
    let mut position = 0u64;
    while position.saturating_add(8) <= len {
        file.seek(SeekFrom::Start(position))
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        let mut header = [0u8; 16];
        file.read_exact(&mut header[..8])
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        let mut size = u64::from(u32::from_be_bytes([
            header[0], header[1], header[2], header[3],
        ]));
        let code = [header[4], header[5], header[6], header[7]];
        let mut header_len = 8u64;
        if size == 1 {
            file.read_exact(&mut header[8..16])
                .map_err(|e| format!("Cannot read the source: {e}"))?;
            size = u64::from_be_bytes([
                header[8], header[9], header[10], header[11], header[12], header[13],
                header[14], header[15],
            ]);
            header_len = 16;
        } else if size == 0 {
            size = len - position;
        }
        let Some(end) = position.checked_add(size) else {
            break;
        };
        if size < header_len || end > len {
            break;
        }
        if &code == wanted {
            let body = usize::try_from(size - header_len)
                .map_err(|_| "The MP4 header is too large to read".to_string())?;
            let mut data = vec![0u8; body];
            file.read_exact(&mut data)
                .map_err(|e| format!("Cannot read the source: {e}"))?;
            out.push((position, data));
        }
        position = end;
    }
    Ok(out)
}

/// Read one top-level box without loading the rest of the file.
fn top_level_box(path: &Path, wanted: &[u8; 4]) -> R<Vec<u8>> {
    top_level_bodies(path, wanted)?
        .into_iter()
        .next()
        .map(|(_, body)| body)
        .ok_or_else(|| "Not an MP4 file".to_string())
}

/// Read the Nero chapter markers (`moov/udta/chpl`) of an existing MP4 file.
pub fn read_chapters(path: &Path) -> R<Vec<MarkerSpan>> {
    let moov_data = top_level_box(path, b"moov")?;
    let Some(udta) = find_box(&moov_data, b"udta") else {
        return Ok(Vec::new());
    };
    let Some(chpl) = find_box(udta, b"chpl") else {
        return Ok(Vec::new());
    };
    // Full box: 4 bytes version/flags + 4 bytes reserved + 1 byte count
    if chpl.len() < 9 {
        return Ok(Vec::new());
    }
    let count = usize::from(chpl[8]);
    let mut pos = 9usize;
    let mut chapters = Vec::with_capacity(count);
    for idx in 0..count {
        if pos + 9 > chpl.len() {
            break;
        }
        let start_100ns = u64::from_be_bytes([
            chpl[pos],
            chpl[pos + 1],
            chpl[pos + 2],
            chpl[pos + 3],
            chpl[pos + 4],
            chpl[pos + 5],
            chpl[pos + 6],
            chpl[pos + 7],
        ]);
        let label_len = usize::from(chpl[pos + 8]);
        pos += 9;
        if pos + label_len > chpl.len() {
            break;
        }
        let label = String::from_utf8_lossy(&chpl[pos..pos + label_len])
            .trim()
            .to_owned();
        pos += label_len;
        let start_ms = start_100ns / 10_000;
        chapters.push(MarkerSpan {
            start_ms,
            end_ms: start_ms,
            kind: MarkerKind::Chapter,
            label: if label.is_empty() {
                format!("Chapter {}", idx + 1)
            } else {
                label
            },
        });
    }
    for i in 0..chapters.len().saturating_sub(1) {
        let next_start = chapters[i + 1].start_ms;
        chapters[i].end_ms = next_start.max(chapters[i].start_ms);
    }
    Ok(chapters)
}

/// Read the embedded MP4 title (`moov/udta/meta/ilst/©nam/data`), if present.
pub fn read_mp4_title(path: &Path) -> R<Option<String>> {
    let moov_data = top_level_box(path, b"moov")?;
    let Some(udta) = find_box(&moov_data, b"udta") else {
        return Ok(None);
    };
    let Some(meta) = find_box(udta, b"meta") else {
        return Ok(None);
    };
    if meta.len() < 4 {
        return Ok(None);
    }
    let Some(ilst) = find_box(&meta[4..], b"ilst") else {
        return Ok(None);
    };
    let Some(nam) = find_box(ilst, b"\xa9nam") else {
        return Ok(None);
    };
    let Some(data) = find_box(nam, b"data") else {
        return Ok(None);
    };
    // Apple iTunes `data` full-box payload: 4 bytes type/flags + 4 bytes locale + UTF-8 bytes.
    if data.len() < 8 {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&data[8..]).trim().to_owned();
    Ok((!text.is_empty()).then_some(text))
}

#[derive(Clone, Copy)]
struct TopLevelAtom {
    tag: [u8; 4],
    pos: u64,
    header_len: u64,
    size: u64,
}

fn scan_top_level_atoms(file: &mut File, file_len: u64) -> R<Vec<TopLevelAtom>> {
    let mut atoms = Vec::new();
    let mut pos = 0u64;
    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Cannot seek MP4: {e}"))?;
        let mut hdr = [0u8; 16];
        let to_read = usize::try_from((file_len - pos).min(16)).unwrap_or(8);
        file.read_exact(&mut hdr[..to_read])
            .map_err(|e| format!("Cannot read MP4 header: {e}"))?;
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let tag = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let (header_len, size) = if size32 == 1 {
            if to_read < 16 {
                return Err("Truncated 64-bit MP4 box header".into());
            }
            (
                16u64,
                u64::from_be_bytes([
                    hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
                ]),
            )
        } else if size32 == 0 {
            (8u64, file_len - pos)
        } else {
            (8u64, u64::from(size32))
        };
        if size < header_len || pos.checked_add(size).is_none_or(|end| end > file_len) {
            return Err("Invalid MP4 box size".into());
        }
        atoms.push(TopLevelAtom {
            tag,
            pos,
            header_len,
            size,
        });
        pos += size;
    }
    Ok(atoms)
}

/// Rebuild `udta` replacing `meta/ilst/©nam` with `clean_title` while preserving
/// `chpl` chapters, non-meta `udta` children, and non-provenance `ilst` items
/// (automatically stripping forbidden provenance boxes such as `©too`).
fn rebuild_udta_with_title(
    existing_udta_body: Option<&[u8]>,
    clean_title: &str,
    hdlr_extra_nuls: usize,
    free_pad_bytes: usize,
) -> Vec<u8> {
    let mut other_udta_children: Vec<Vec<u8>> = Vec::new();
    let mut preserved_ilst_items: Vec<Vec<u8>> = Vec::new();
    if let Some(udta_body) = existing_udta_body {
        for (code, (start, end)) in boxes(udta_body) {
            if &code == b"meta" {
                let meta_body = &udta_body[start..end];
                if meta_body.len() >= 4 {
                    if let Some(ilst) = find_box(&meta_body[4..], b"ilst") {
                        for (item_code, (is, ie)) in boxes(ilst) {
                            if &item_code == b"\xa9nam"
                                || super::metadata::FORBIDDEN_MP4_BOXES.contains(&&item_code)
                            {
                                continue;
                            }
                            preserved_ilst_items.push(box_wrap(&item_code, &ilst[is..ie]));
                        }
                    }
                }
            } else if &code == b"free" {
                // Regenerated on demand below when matching exact length.
            } else {
                other_udta_children.push(box_wrap(&code, &udta_body[start..end]));
            }
        }
    }

    let mut ilst_body = Vec::new();
    if !clean_title.is_empty() {
        ilst_body.extend_from_slice(&ilst_text(b"\xa9nam", clean_title));
    }
    for item in preserved_ilst_items {
        ilst_body.extend_from_slice(&item);
    }
    let ilst = box_wrap(b"ilst", &ilst_body);

    let mut hdlr_body = Vec::with_capacity(25 + hdlr_extra_nuls);
    hdlr_body.extend_from_slice(&0u32.to_be_bytes());
    hdlr_body.extend_from_slice(b"mdir");
    hdlr_body.extend_from_slice(&[0u8; 12]);
    hdlr_body.push(0);
    hdlr_body.resize(hdlr_body.len() + hdlr_extra_nuls, 0);
    let hdlr = full_box(b"hdlr", 0, 0, &hdlr_body);

    let mut meta_body = Vec::with_capacity(hdlr.len() + ilst.len());
    meta_body.extend_from_slice(&hdlr);
    meta_body.extend_from_slice(&ilst);
    let meta = full_box(b"meta", 0, 0, &meta_body);

    let mut udta_body = Vec::new();
    for child in other_udta_children {
        udta_body.extend_from_slice(&child);
    }
    udta_body.extend_from_slice(&meta);
    if free_pad_bytes >= 8 {
        let free_payload = vec![0u8; free_pad_bytes - 8];
        udta_body.extend_from_slice(&box_wrap(b"free", &free_payload));
    }
    box_wrap(b"udta", &udta_body)
}

fn replace_moov_udta(moov_body: &[u8], new_udta: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(moov_body.len() + new_udta.len());
    let mut replaced = false;
    for (code, (start, end)) in boxes(moov_body) {
        if &code == b"udta" {
            if !replaced {
                out.extend_from_slice(new_udta);
                replaced = true;
            }
        } else {
            out.extend_from_slice(&box_wrap(&code, &moov_body[start..end]));
        }
    }
    if !replaced {
        out.extend_from_slice(new_udta);
    }
    box_wrap(b"moov", &out)
}

/// Shift every `stco` / `co64` chunk offset inside `moov_body` by signed `delta`
/// bytes (used only when a faststart `moov` has to grow and shift `mdat`).
fn shift_moov_chunk_offsets(moov_box: &mut [u8], delta: i64) -> R<()> {
    fn patch_recursive(buf: &mut [u8], delta: i64) -> R<()> {
        let mut pos = 0usize;
        while pos + 8 <= buf.len() {
            let size32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
            let tag = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
            let (hdr, size) = if size32 == 1 {
                if pos + 16 > buf.len() {
                    break;
                }
                let s = u64::from_be_bytes([
                    buf[pos + 8],
                    buf[pos + 9],
                    buf[pos + 10],
                    buf[pos + 11],
                    buf[pos + 12],
                    buf[pos + 13],
                    buf[pos + 14],
                    buf[pos + 15],
                ]) as usize;
                (16usize, s)
            } else if size32 == 0 {
                (8usize, buf.len() - pos)
            } else {
                (8usize, size32 as usize)
            };
            if size < hdr || pos + size > buf.len() {
                break;
            }
            let body = &mut buf[pos + hdr..pos + size];
            if &tag == b"stco" && body.len() >= 8 {
                let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                for i in 0..count {
                    let off = 8 + i * 4;
                    if off + 4 > body.len() {
                        break;
                    }
                    let old = i64::from(u32::from_be_bytes([
                        body[off],
                        body[off + 1],
                        body[off + 2],
                        body[off + 3],
                    ]));
                    let next = old.checked_add(delta).ok_or("MP4 stco offset overflow")?;
                    let next32 = u32::try_from(next)
                        .map_err(|_| "Faststart MP4 exceeds 32-bit stco offset limit".to_string())?;
                    body[off..off + 4].copy_from_slice(&next32.to_be_bytes());
                }
            } else if &tag == b"co64" && body.len() >= 8 {
                let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                for i in 0..count {
                    let off = 8 + i * 8;
                    if off + 8 > body.len() {
                        break;
                    }
                    let old = u64::from_be_bytes([
                        body[off],
                        body[off + 1],
                        body[off + 2],
                        body[off + 3],
                        body[off + 4],
                        body[off + 5],
                        body[off + 6],
                        body[off + 7],
                    ]);
                    let next = (old as i128) + i128::from(delta);
                    let next64 = u64::try_from(next).map_err(|_| "MP4 co64 offset underflow")?;
                    body[off..off + 8].copy_from_slice(&next64.to_be_bytes());
                }
            } else if matches!(
                &tag,
                b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"dinf"
            ) {
                patch_recursive(body, delta)?;
            }
            pos += size;
        }
        Ok(())
    }
    patch_recursive(moov_box, delta)
}

/// Update the embedded MP4 title (`moov/udta/meta/ilst/©nam`) losslessly in
/// pure Rust without re-encoding a single video or audio sample, and strip any
/// forbidden provenance tags (`©too`, etc.) while preserving chapters (`chpl`).
///
/// Uses instant zero-copy in-place writes when `moov` is trailing (at EOF) or
/// when faststart `moov` fits within its existing allocation (padding with a
/// standard ISO BMFF `free` box or `hdlr` NUL bytes so `mdat` never moves);
/// falls back to a streaming atomic rewrite with patched `stco`/`co64` offsets
/// if a faststart `moov` must expand.
pub fn set_mp4_title(path: &Path, new_title: &str) -> R<()> {
    let clean_title = super::metadata::sanitize_text(new_title);
    if clean_title.is_empty() {
        return Err("MP4 title must not be empty".into());
    }
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("Cannot open MP4 for title update: {e}"))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot inspect MP4 metadata: {e}"))?
        .len();
    let atoms = scan_top_level_atoms(&mut file, file_len)?;
    let moov_idx = atoms
        .iter()
        .position(|a| &a.tag == b"moov")
        .ok_or("Not an MP4 file (missing moov box)")?;
    let moov_atom = atoms[moov_idx];
    let moov_body_len = usize::try_from(moov_atom.size - moov_atom.header_len)
        .map_err(|_| "MP4 moov box too large".to_string())?;
    let mut moov_body = vec![0u8; moov_body_len];
    file.seek(SeekFrom::Start(moov_atom.pos + moov_atom.header_len))
        .map_err(|e| format!("Cannot seek to MP4 moov: {e}"))?;
    file.read_exact(&mut moov_body)
        .map_err(|e| format!("Cannot read MP4 moov: {e}"))?;

    let existing_udta = find_box(&moov_body, b"udta");
    let base_udta = rebuild_udta_with_title(existing_udta, &clean_title, 0, 0);
    let base_moov = replace_moov_udta(&moov_body, &base_udta);
    let old_moov_len = usize::try_from(moov_atom.size)
        .map_err(|_| "MP4 moov box exceeds address space".to_string())?;

    // Fast path 1: `moov` is the last top-level atom (after `mdat`) — rewrite in place at EOF.
    let moov_is_last = moov_idx + 1 == atoms.len()
        || atoms[moov_idx + 1..].iter().all(|a| &a.tag == b"free");
    if moov_is_last {
        file.seek(SeekFrom::Start(moov_atom.pos))
            .map_err(|e| format!("Cannot seek to trailing moov: {e}"))?;
        file.write_all(&base_moov)
            .map_err(|e| format!("Cannot write updated moov: {e}"))?;
        file.set_len(moov_atom.pos + base_moov.len() as u64)
            .map_err(|e| format!("Cannot resize MP4 after moov update: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("Cannot flush MP4 metadata update: {e}"))?;
        return Ok(());
    }

    // Fast path 2: faststart `moov` before `mdat`, new `moov` <= existing `moov` (exact-size pad).
    if base_moov.len() <= old_moov_len {
        let delta = old_moov_len - base_moov.len();
        let padded_udta = if delta == 0 {
            base_udta
        } else if delta >= 8 {
            rebuild_udta_with_title(existing_udta, &clean_title, 0, delta)
        } else {
            // 1..=7 byte gap: absorb cleanly in `meta/hdlr`'s NUL-terminated name field.
            rebuild_udta_with_title(existing_udta, &clean_title, delta, 0)
        };
        let padded_moov = replace_moov_udta(&moov_body, &padded_udta);
        if padded_moov.len() != old_moov_len {
            return Err("Internal error: faststart moov size pad mismatch".into());
        }
        file.seek(SeekFrom::Start(moov_atom.pos))
            .map_err(|e| format!("Cannot seek to faststart moov: {e}"))?;
        file.write_all(&padded_moov)
            .map_err(|e| format!("Cannot write faststart moov: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("Cannot flush faststart moov: {e}"))?;
        return Ok(());
    }

    // Fast path 3: adjacent top-level `free` box right after faststart `moov` absorbs expansion.
    let grow = (base_moov.len() - old_moov_len) as u64;
    if let Some(next_atom) = atoms.get(moov_idx + 1).filter(|a| &a.tag == b"free") {
        if next_atom.size >= grow && (next_atom.size == grow || next_atom.size - grow >= 8) {
            let rem = next_atom.size - grow;
            file.seek(SeekFrom::Start(moov_atom.pos))
                .map_err(|e| format!("Cannot seek to faststart moov: {e}"))?;
            file.write_all(&base_moov)
                .map_err(|e| format!("Cannot write expanded faststart moov: {e}"))?;
            if rem >= 8 {
                let free_hdr = box_wrap(b"free", &vec![0u8; (rem - 8) as usize]);
                file.write_all(&free_hdr)
                    .map_err(|e| format!("Cannot write trailing free pad: {e}"))?;
            }
            file.sync_all()
                .map_err(|e| format!("Cannot flush faststart moov: {e}"))?;
            return Ok(());
        }
    }

    // Fallback: faststart `moov` must grow and shift `mdat` -> atomic temp-file rewrite.
    drop(file);
    let mut shifted_moov = base_moov;
    shift_moov_chunk_offsets(&mut shifted_moov, grow as i64)?;
    let tmp_path;
    {
        let mut src = File::open(path).map_err(|e| format!("Cannot reopen MP4: {e}"))?;
        let (candidate, mut dst) = open_unique_scratch_file(path, "title-update")
            .map_err(|e| format!("Cannot create temporary MP4 for title update: {e}"))?;
        tmp_path = candidate;
        let mut buf = vec![0u8; 4 * 1024 * 1024];
        // Copy prefix before `moov` (e.g. `ftyp`).
        let mut rem = moov_atom.pos;
        while rem > 0 {
            let want = usize::try_from(rem.min(buf.len() as u64)).unwrap_or(buf.len());
            src.read_exact(&mut buf[..want])
                .map_err(|e| format!("Cannot copy MP4 prefix: {e}"))?;
            dst.write_all(&buf[..want])
                .map_err(|e| format!("Cannot write MP4 prefix: {e}"))?;
            rem -= want as u64;
        }
        // Write expanded `moov`.
        dst.write_all(&shifted_moov)
            .map_err(|e| format!("Cannot write shifted moov: {e}"))?;
        // Copy remainder after old `moov` (`mdat`, etc.).
        src.seek(SeekFrom::Start(moov_atom.pos + moov_atom.size))
            .map_err(|e| format!("Cannot seek past old moov: {e}"))?;
        loop {
            let n = src
                .read(&mut buf)
                .map_err(|e| format!("Cannot stream MP4 media data: {e}"))?;
            if n == 0 {
                break;
            }
            dst.write_all(&buf[..n])
                .map_err(|e| format!("Cannot write MP4 media data: {e}"))?;
        }
        dst.sync_all()
            .map_err(|e| format!("Cannot flush updated MP4: {e}"))?;
    }
    std::fs::rename(&tmp_path, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("Cannot replace MP4 with updated title: {e}")
    })?;
    Ok(())
}

/// Read the track tables of an existing MP4 file.
pub fn read_tracks(path: &Path) -> R<Vec<Mp4Track>> {
    let moov_data = top_level_box(path, b"moov")?;
    let moov = moov_data.as_slice();
    let movie_clock = find_box(moov, b"mvhd").and_then(|header| {
        let at = if *header.first()? == 1 { 20 } else { 12 };
        Some(u32::from_be_bytes(header.get(at..at + 4)?.try_into().ok()?))
    });
    let mut tracks = Vec::new();
    let mut edits = Vec::new();
    for (code, (start, end)) in boxes(moov) {
        if &code != b"trak" {
            continue;
        }
        let trak = &moov[start..end];
        if let Some(track) = read_track(trak) {
            edits.push(edit_start(trak));
            tracks.push(track);
        }
    }
    if tracks.is_empty() {
        return Err("The MP4 file has no tracks".into());
    }
    // A fragmented recording carries its sample tables in the fragments,
    // and a track's start delay reads the composition offsets those
    // fragments place, so the fragments are merged before the delays are
    // worked out.
    let fragments = top_level_bodies(path, b"moof")?;
    merge_fragment_samples(&fragments, moov, &mut tracks);
    for (track, edit) in tracks.iter_mut().zip(edits) {
        if track.is_video() && track.timescale != 0 && track.media_start == 0 {
            let offset = track.composition_offsets.iter().copied().min().unwrap_or(0);
            if offset > 0 {
                let scale = u64::from(track.timescale);
                track.start_delay_ms = (offset as u64 * 1000 + scale / 2) / scale;
            }
        }
        if let Some(clock) = movie_clock.filter(|n| *n > 0) {
            if let Some((_, delay)) = edit {
                track.start_delay_ms = u64::try_from(
                    (u128::from(delay) * 1000 + u128::from(clock / 2)) / u128::from(clock)
                ).map_err(|_| "Movie start delay overflow")?;
            }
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

/// The sample flag fields that mark a sample a decoder cannot start from.
///
/// ISO/IEC 14496-12 places a sixteen bit degradation priority first, then
/// the non-sync field at bit sixteen and the depends-on field at bits
/// twenty-five and twenty-four, where the value one says the sample depends
/// on other frames. The writer of this product marks the same samples with
/// the two bit field at bits twenty-seven and twenty-six. A sample counts
/// as a sync sample only when no field of either convention is set.
const FRAGMENT_NOT_SYNC: u32 = 0x0C00_0000 | 0x0001_0000 | 0x0100_0000;

/// One sample a track fragment run points at, with everything the run
/// resolves for it: where the sample sits, how long it lasts, how large it
/// is, the marks that decide whether a decoder can start from it, and the
/// offset at which it is shown relative to its decode.
struct FragmentSample {
    /// The absolute position of the sample in the file.
    offset: i64,
    /// The length of the sample in bytes.
    size: u32,
    /// The length of the sample in the units of the track clock.
    duration: u32,
    /// The sample flags the recording carries for the sample.
    flags: u32,
    /// The offset at which the sample is shown, in the units of the track
    /// clock, relative to the moment it is decoded.
    composition_offset: i32,
}

/// A cursor over a box payload that yields whole numbered fields and reports
/// None when the payload runs out, so a short box cannot read past its end.
struct FragmentReader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> FragmentReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn u32(&mut self) -> Option<u32> {
        let bytes: [u8; 4] = self.data.get(self.at..self.at + 4)?.try_into().ok()?;
        self.at += 4;
        Some(u32::from_be_bytes(bytes))
    }

    fn u64(&mut self) -> Option<u64> {
        let bytes: [u8; 8] = self.data.get(self.at..self.at + 8)?.try_into().ok()?;
        self.at += 8;
        Some(u64::from_be_bytes(bytes))
    }

    /// A signed thirty-two bit field, read as a word and reinterpreted.
    fn i32(&mut self) -> Option<i32> {
        self.u32().map(|word| word as i32)
    }
}

/// Fill the tracks a fragmented recording left empty from its moof boxes.
///
/// A fragmented file names every track in its movie header but carries the
/// sample tables in the fragments: each moof holds track fragments whose
/// tfhd boxes name the track and place its runs, and whose trun boxes carry
/// the runs. The trex defaults of the movie header fill whatever a run does
/// not carry, in the order a track fragment header gives, then a track
/// extension entry gives, then zero. A track the movie header already gave
/// sample tables keeps them.
fn merge_fragment_samples(
    fragments: &[(u64, Vec<u8>)],
    moov: &[u8],
    tracks: &mut [Mp4Track],
) {
    // The track extension entries carry the defaults a run without them
    // falls back to: the track number, the duration, the size and the flags.
    let mut defaults: Vec<(u32, u32, u32, u32)> = Vec::new();
    if let Some(mvex) = find_box(moov, b"mvex") {
        for (code, (start, end)) in boxes(mvex) {
            if &code != b"trex" {
                continue;
            }
            let mut reader = FragmentReader::new(&mvex[start..end]);
            let _ = reader.u32();
            if let (Some(track_id), Some(_), Some(duration), Some(size), Some(flags)) = (
                reader.u32(),
                reader.u32(),
                reader.u32(),
                reader.u32(),
                reader.u32(),
            ) {
                defaults.push((track_id, duration, size, flags));
            }
        }
    }
    // A track is hungry when the movie header left its whole sample table
    // empty: sizes, offsets and durations together.
    let hungry: Vec<usize> = (0..tracks.len())
        .filter(|index| {
            let track = &tracks[*index];
            track.sizes.is_empty() && track.offsets.is_empty() && track.sample_durations.is_empty()
        })
        .collect();
    if hungry.is_empty() {
        return;
    }
    for (moof_start, body) in fragments {
        let moof = body.as_slice();
        let moof_base = i64::try_from(*moof_start).unwrap_or(i64::MAX);
        for (code, (start, end)) in boxes(moof) {
            if &code != b"traf" {
                continue;
            }
            let traf = &moof[start..end];
            // The context a track fragment header leaves for the runs that
            // follow it: the track the runs belong to, where they sit and
            // the defaults they fall back to.
            let mut track_id: Option<u32> = None;
            let mut reference: Option<i64> = None;
            let mut def_duration: Option<u32> = None;
            let mut def_size: Option<u32> = None;
            let mut def_flags: Option<u32> = None;
            for (child, (child_start, child_end)) in boxes(traf) {
                if &child == b"tfhd" {
                    let mut reader = FragmentReader::new(&traf[child_start..child_end]);
                    let Some(header) = reader.u32() else { continue };
                    let flags = header & 0x00ff_ffff;
                    let Some(id) = reader.u32() else { continue };
                    track_id = Some(id);
                    reference = None;
                    def_duration = None;
                    def_size = None;
                    def_flags = None;
                    if flags & 0x01 != 0 {
                        reference = reader.u64().map(|base| base as i64);
                    }
                    if flags & 0x02 != 0 {
                        let _ = reader.u32();
                    }
                    if flags & 0x08 != 0 {
                        def_duration = reader.u32();
                    }
                    if flags & 0x10 != 0 {
                        def_size = reader.u32();
                    }
                    if flags & 0x20 != 0 {
                        def_flags = reader.u32();
                    }
                } else if &child == b"trun" {
                    let Some(id) = track_id else { continue };
                    let Some(&index) = hungry.iter().find(|i| tracks[**i].track_id == id) else {
                        continue;
                    };
                    let run = &traf[child_start..child_end];
                    let mut reader = FragmentReader::new(run);
                    let Some(header) = reader.u32() else { continue };
                    let run_flags = header & 0x00ff_ffff;
                    let Some(count) = reader.u32() else { continue };
                    let data_offset = if run_flags & 0x01 != 0 {
                        reader.i32()
                    } else {
                        Some(0)
                    };
                    let first_flags = if run_flags & 0x04 != 0 {
                        reader.u32()
                    } else {
                        None
                    };
                    let Some(data_offset) = data_offset else { continue };
                    let trex = defaults.iter().find(|entry| entry.0 == id);
                    let run_duration =
                        def_duration.or_else(|| trex.map(|entry| entry.1)).unwrap_or(0);
                    let run_size = def_size.or_else(|| trex.map(|entry| entry.2)).unwrap_or(0);
                    let run_flags_word =
                        def_flags.or_else(|| trex.map(|entry| entry.3)).unwrap_or(0);
                    let has_composition = run_flags & 0x800 != 0;
                    // Without an explicit base the runs resolve against the
                    // start of their own fragment, which is the base both the
                    // moof-relative and the implicit layouts name.
                    let mut position =
                        reference.unwrap_or(moof_base).saturating_add(i64::from(data_offset));
                    // The payload holds only as many runs as its remaining
                    // bytes carry at the width the flags name, so a count
                    // that outruns the payload cannot read past its end.
                    let per_sample = ((run_flags >> 8) & 0xF).count_ones() as usize;
                    let room = if per_sample > 0 {
                        let width = per_sample * 4;
                        (run.len() - reader.at) / width
                    } else {
                        count as usize
                    };
                    let count = count.min(u32::try_from(room).unwrap_or(u32::MAX));
                    for sample_index in 0..count as usize {
                        let duration = if run_flags & 0x100 != 0 {
                            reader.u32()
                        } else {
                            None
                        };
                        let size = if run_flags & 0x200 != 0 { reader.u32() } else { None };
                        let flags_word = if run_flags & 0x400 != 0 {
                            reader.u32()
                        } else {
                            None
                        };
                        let composition = if has_composition {
                            reader.i32()
                        } else {
                            None
                        };
                        let sample = FragmentSample {
                            offset: position,
                            size: size.unwrap_or(run_size),
                            duration: duration.unwrap_or(run_duration),
                            flags: match flags_word {
                                Some(word) => word,
                                None if sample_index == 0 => {
                                    first_flags.unwrap_or(run_flags_word)
                                }
                                None => run_flags_word,
                            },
                            composition_offset: composition.unwrap_or(0),
                        };
                        let Ok(offset) = u64::try_from(sample.offset) else { break };
                        let track = &mut tracks[index];
                        track.sizes.push(sample.size);
                        track.offsets.push(offset);
                        track.sample_durations.push(sample.duration);
                        track.duration_ticks += u64::from(sample.duration);
                        if track.sample_delta == 0 {
                            track.sample_delta = sample.duration;
                        }
                        if has_composition {
                            track.composition_offsets.push(sample.composition_offset);
                        }
                        if sample.flags & FRAGMENT_NOT_SYNC == 0 {
                            track.sync_samples.push(track.sizes.len() as u32);
                        }
                        position = position.saturating_add(i64::from(sample.size));
                    }
                }
            }
        }
    }
}

pub fn is_generic_mp4_handler_name(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.ends_with("handler")
        || lower.ends_with("media audio")
        || lower.ends_with("media video")
}

fn decode_hdlr_track_name(trak: &[u8], hdlr: &[u8]) -> String {
    if let Some(raw_udta_name) = find_box(trak, b"udta").and_then(|u| find_box(u, b"name")) {
        let s: String = String::from_utf8_lossy(raw_udta_name)
            .trim_end_matches('\0')
            .chars()
            .filter(|c| !c.is_control())
            .collect();
        let trimmed = s.trim();
        if !trimmed.is_empty() && !is_generic_mp4_handler_name(trimmed) {
            return trimmed.to_owned();
        }
    }
    let raw = hdlr.get(24..).unwrap_or_default();
    if raw.is_empty() {
        return String::new();
    }
    // QuickTime `.mov` stores `hdlr` component name as a 1-byte length-prefixed
    // Pascal string (optionally followed by a trailing NUL), whereas ISO BMFF
    // stores a NUL-terminated UTF-8 string.
    let slice = if let Some(&plen) = raw.first() {
        let n = usize::from(plen);
        if n > 0 && (n + 1 == raw.len() || (n + 2 == raw.len() && raw.last() == Some(&0))) {
            &raw[1..1 + n]
        } else {
            raw
        }
    } else {
        raw
    };
    let cleaned: String = String::from_utf8_lossy(slice)
        .trim_end_matches('\0')
        .chars()
        .filter(|c| !c.is_control())
        .collect();
    let trimmed = cleaned.trim();
    if is_generic_mp4_handler_name(trimmed) {
        String::new()
    } else {
        trimmed.to_owned()
    }
}

fn unpack_mdhd_language(packed: u16) -> [u8; 3] {
    if packed >= 0x0400 && packed != 0x7FFF {
        let raw = [
            ((packed >> 10) as u8 & 31).saturating_add(0x60),
            ((packed >> 5) as u8 & 31).saturating_add(0x60),
            (packed as u8 & 31).saturating_add(0x60),
        ];
        if raw.iter().all(u8::is_ascii_lowercase) {
            return normalize_iso639_2t(raw);
        }
        return *b"und";
    }
    // QuickTime Macintosh Script Manager language codes (`packed < 0x0400`, QTFF Table 4-3).
    match packed {
        0 => *b"eng",
        1 => *b"fra",
        2 => *b"deu",
        3 => *b"ita",
        4 | 34 => *b"nld",
        5 => *b"swe",
        6 => *b"spa",
        7 => *b"dan",
        8 => *b"por",
        9 => *b"nor",
        10 => *b"heb",
        11 => *b"jpn",
        12 => *b"ara",
        13 => *b"fin",
        14 => *b"ell",
        15 => *b"isl",
        16 => *b"mlt",
        17 => *b"tur",
        18 => *b"hrv",
        19 | 33 => *b"zho",
        20 => *b"urd",
        21 => *b"hin",
        22 => *b"tha",
        23 => *b"kor",
        24 => *b"lit",
        25 => *b"pol",
        26 => *b"hun",
        27 => *b"est",
        28 => *b"lav",
        30 => *b"fao",
        31 => *b"fas",
        32 => *b"rus",
        35 => *b"gle",
        36 => *b"sqi",
        37 | 53 => *b"ron",
        38 => *b"ces",
        39 => *b"slk",
        40 => *b"slv",
        41 => *b"yid",
        42 => *b"srp",
        43 => *b"mkd",
        44 => *b"bul",
        45 => *b"ukr",
        46 => *b"bel",
        51 => *b"hye",
        52 => *b"kat",
        67 => *b"ben",
        74 => *b"tam",
        75 => *b"tel",
        80 => *b"vie",
        81 => *b"ind",
        82 => *b"tgl",
        83 | 84 => *b"msa",
        89 => *b"swa",
        128 => *b"cym",
        129 => *b"eus",
        130 => *b"cat",
        131 => *b"lat",
        _ => *b"und",
    }
}

fn read_track(trak: &[u8]) -> Option<Mp4Track> {
    let tkhd = find_box(trak, b"tkhd")?;
    let mdia = find_box(trak, b"mdia")?;
    let mut handler = [0u8; 4];
    let hdlr = find_box(mdia, b"hdlr")?;
    handler.copy_from_slice(hdlr.get(8..12)?);
    let name = decode_hdlr_track_name(trak, hdlr);
    let mdhd = find_box(mdia, b"mdhd")?;
    let mdhd_version = mdhd[0];
    let language_at = if mdhd_version == 1 { 32 } else { 20 };
    let packed = u16::from_be_bytes([*mdhd.get(language_at)?, *mdhd.get(language_at + 1)?]);
    let mut language = unpack_mdhd_language(packed);
    if language == *b"und" {
        if let Some(elng) = find_box(mdia, b"elng").and_then(|b| b.get(4..)) {
            if let Ok(tag) = std::str::from_utf8(elng) {
                let norm = disc_library::audio_codecs::normalize_language_code(
                    tag.trim_end_matches('\0'),
                );
                if norm != *b"und" {
                    language = norm;
                }
            }
        }
    }
    let flags = u32::from_be_bytes([0, *tkhd.get(1)?, *tkhd.get(2)?, *tkhd.get(3)?]);
    // A version one track header widens its time fields, which moves the
    // track number from offset twelve to offset twenty.
    let id_at = if tkhd[0] == 1 { 20 } else { 12 };
    let track_id = u32::from_be_bytes([
        *tkhd.get(id_at)?,
        *tkhd.get(id_at + 1)?,
        *tkhd.get(id_at + 2)?,
        *tkhd.get(id_at + 3)?,
    ]);
    let alternate_at = if tkhd[0] == 1 { 46 } else { 34 };
    let alternate_group = u16::from_be_bytes([*tkhd.get(alternate_at)?, *tkhd.get(alternate_at + 1)?]);
    let (timescale, _duration) = if mdhd_version == 1 {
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
    let minf = find_box(mdia, b"minf")?;
    let stbl = find_box(minf, b"stbl")?;
    let stsd = find_box(stbl, b"stsd")?;
    let (
        codec,
        width,
        height,
        avcc_record,
        field_order,
        audio_specific_config,
        audio_specific_config_raw,
        alac_cookie,
        pcm_frame_bytes,
        is_ac3,
        channels,
        sample_rate,
    ) = read_stsd(stsd)?;

    let mut sample_delta = 0u32;
    let mut duration_ticks = 0u64;
    let mut sample_durations = Vec::new();
    if let Some(stts) = find_box(stbl, b"stts") {
        let count = u32::from_be_bytes([stts[4], stts[5], stts[6], stts[7]]);
        for entry in 0..count as usize {
            let at = 8 + entry * 8;
            if at + 8 > stts.len() {
                break;
            }
            let samples = u32::from_be_bytes([stts[at], stts[at + 1], stts[at + 2], stts[at + 3]]);
            let delta = u32::from_be_bytes([stts[at + 4], stts[at + 5], stts[at + 6], stts[at + 7]]);
            if entry == 0 {
                sample_delta = delta;
            }
            duration_ticks += u64::from(samples) * u64::from(delta);
            sample_durations.extend(std::iter::repeat_n(delta, samples as usize));
        }
    }
    let mut sizes = Vec::new();
    if let Some(stsz) = find_box(stbl, b"stsz") {
        let uniform = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]);
        let count = u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
        if uniform > 0 {
            let actual_uniform = if uniform == 1 && pcm_frame_bytes > 1 {
                pcm_frame_bytes
            } else {
                uniform
            };
            sizes = vec![actual_uniform; count];
        } else {
            for i in 0..count {
                let at = 12 + i * 4;
                if at + 4 > stsz.len() {
                    break;
                }
                sizes.push(u32::from_be_bytes([
                    stsz[at],
                    stsz[at + 1],
                    stsz[at + 2],
                    stsz[at + 3],
                ]));
            }
        }
    }
    let mut chunk_offsets = Vec::new();
    if let Some(stco) = find_box(stbl, b"stco") {
        let count = u32::from_be_bytes([stco[4], stco[5], stco[6], stco[7]]) as usize;
        for i in 0..count {
            let at = 8 + i * 4;
            if at + 4 > stco.len() {
                break;
            }
            chunk_offsets.push(u64::from(u32::from_be_bytes([
                stco[at],
                stco[at + 1],
                stco[at + 2],
                stco[at + 3],
            ])));
        }
    } else if let Some(co64) = find_box(stbl, b"co64") {
        let count = u32::from_be_bytes([co64[4], co64[5], co64[6], co64[7]]) as usize;
        for i in 0..count {
            let at = 8 + i * 8;
            if at + 8 > co64.len() {
                break;
            }
            chunk_offsets.push(u64::from_be_bytes([
                co64[at],
                co64[at + 1],
                co64[at + 2],
                co64[at + 3],
                co64[at + 4],
                co64[at + 5],
                co64[at + 6],
                co64[at + 7],
            ]));
        }
    }
    // Sample-to-chunk mapping.
    let mut entries: Vec<(u32, u32)> = Vec::new();
    if let Some(stsc) = find_box(stbl, b"stsc") {
        let count = u32::from_be_bytes([stsc[4], stsc[5], stsc[6], stsc[7]]) as usize;
        for i in 0..count {
            let at = 8 + i * 12;
            if at + 12 > stsc.len() {
                break;
            }
            // An entry is first chunk, samples per chunk and the description
            // index, each a whole number of bytes.
            entries.push((
                u32::from_be_bytes([stsc[at], stsc[at + 1], stsc[at + 2], stsc[at + 3]]),
                u32::from_be_bytes([
                    stsc[at + 4],
                    stsc[at + 5],
                    stsc[at + 6],
                    stsc[at + 7],
                ]),
            ));
        }
    }
    let offsets = sample_offsets(&entries, &chunk_offsets, &sizes);
    let mut sync_samples = Vec::new();
    if let Some(stss) = find_box(stbl, b"stss") {
        let count = u32::from_be_bytes([stss[4], stss[5], stss[6], stss[7]]) as usize;
        for i in 0..count {
            let at = 8 + i * 4;
            if at + 4 > stss.len() {
                break;
            }
            sync_samples.push(u32::from_be_bytes([
                stss[at],
                stss[at + 1],
                stss[at + 2],
                stss[at + 3],
            ]));
        }
    }
    let mut composition_offsets = Vec::new();
    if let Some(ctts) = find_box(stbl, b"ctts") {
        let version = ctts[0];
        let count = u32::from_be_bytes([ctts[4], ctts[5], ctts[6], ctts[7]]) as usize;
        for i in 0..count {
            let at = 8 + i * 8;
            if at + 8 > ctts.len() {
                break;
            }
            let samples = u32::from_be_bytes([
                ctts[at],
                ctts[at + 1],
                ctts[at + 2],
                ctts[at + 3],
            ]);
            let offset = if version == 1 {
                i32::from_be_bytes([
                    ctts[at + 4],
                    ctts[at + 5],
                    ctts[at + 6],
                    ctts[at + 7],
                ])
            } else {
                u32::from_be_bytes([
                    ctts[at + 4],
                    ctts[at + 5],
                    ctts[at + 6],
                    ctts[at + 7],
                ]) as i32
            };
            for _ in 0..samples {
                composition_offsets.push(offset);
            }
        }
    }
    Some(Mp4Track {
        track_id,
        handler,
        language,
        name,
        enabled: flags & 1 != 0,
        alternate_group,
        codec,
        width,
        height,
        sample_rate,
        channels,
        avcc_record,
        field_order,
        audio_specific_config,
        audio_specific_config_raw,
        alac_cookie,
        is_ac3,
        timescale,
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
) -> Vec<u64> {
    let mut offsets = Vec::with_capacity(sizes.len());
    if entries.is_empty() || chunk_offsets.is_empty() {
        return offsets;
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
                offsets.push(offset);
                offset += u64::from(sizes[sample_index]);
                sample_index += 1;
            }
            chunk += 1;
        }
    }
    offsets
}

/// Read the sample description of a track.
type StsdInfo = (
    String,
    u32,
    u32,
    Vec<u8>,
    Option<(u8, u8)>,
    [u8; 2],
    Vec<u8>,
    Vec<u8>,
    u32,
    bool,
    u16,
    u32,
);

fn read_stsd(stsd: &[u8]) -> Option<StsdInfo> {
    let entry = boxes(stsd.get(8..)?).into_iter().next()?;
    let (code, (start, end)) = entry;
    // The entry sits behind the version, the flags and the entry count, so
    // its own range is offset by those eight bytes.
    let body = stsd.get(8 + start..8 + end)?;
    let mut codec = String::from_utf8_lossy(&code).into_owned();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut avcc_record = Vec::new();
    let mut field_order = None;
    let mut audio_specific_config = [0u8; 2];
    let mut audio_specific_config_raw = Vec::new();
    let mut alac_cookie = Vec::new();
    let mut pcm_frame_bytes = 0u32;
    let mut is_ac3 = false;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    if matches!(&code, b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"mp4v" | b"m2v1" | b"mp2v") {
        body.get(..28)?;
        width = u32::from(u16::from_be_bytes([body[24], body[25]]));
        height = u32::from(u16::from_be_bytes([body[26], body[27]]));
        if matches!(&code, b"avc1" | b"avc3" | b"hvc1" | b"hev1") {
            let config_box = if matches!(&code, b"hvc1" | b"hev1") { b"hvcC" } else { b"avcC" };
            if let Some(config) = find_child_box(body, 78, config_box) {
                avcc_record = config.to_vec();
            }
        }
        if let Some(fiel) = find_child_box(body, 78, b"fiel") {
            if fiel.len() >= 2 {
                field_order = Some((fiel[0], fiel[1]));
            }
        }
    } else if matches!(
        &code,
        b"mp4a"
            | b"ac-3"
            | b".mp2"
            | b".mp3"
            | b"alac"
            | b"lpcm"
            | b"sowt"
            | b"twos"
            | b"fl32"
            | b"in24"
            | b"in32"
    ) {
        body.get(..28)?;
        is_ac3 = &code == b"ac-3";
        let sound_version = u16::from_be_bytes([body[8], body[9]]);
        channels = u16::from_be_bytes([body[16], body[17]]);
        let sample_bits = u16::from_be_bytes([body[18], body[19]]);
        sample_rate = u32::from(u16::from_be_bytes([body[24], body[25]]));
        let child_offset = match sound_version {
            1 if body.len() >= 44 => {
                let bpf = u32::from_be_bytes([body[36], body[37], body[38], body[39]]);
                if bpf > 0 {
                    pcm_frame_bytes = bpf;
                }
                44
            }
            2 if body.len() >= 64 => {
                let rate_f64 = f64::from_be_bytes(body[32..40].try_into().unwrap_or([0; 8]));
                if rate_f64 > 0.0 {
                    sample_rate = rate_f64.round() as u32;
                }
                let ch_u32 = u32::from_be_bytes(body[40..44].try_into().unwrap_or([0; 4]));
                if ch_u32 > 0 && ch_u32 <= u32::from(u16::MAX) {
                    channels = ch_u32 as u16;
                }
                64
            }
            _ => 28,
        };
        if matches!(
            &code,
            b"lpcm" | b"sowt" | b"twos" | b"fl32" | b"in24" | b"in32"
        ) && pcm_frame_bytes == 0
        {
            let bps: u32 = match &code {
                b"in24" => 3,
                b"in32" | b"fl32" => 4,
                _ => u32::from((sample_bits.max(16) / 8).max(2)),
            };
            pcm_frame_bytes = bps.saturating_mul(u32::from(channels.max(1)));
        }
        if &code == b"alac" {
            let found = find_child_box(body, child_offset, b"alac")
                .or_else(|| {
                    find_child_box(body, child_offset, b"wave")
                        .and_then(|wave| find_box(wave, b"alac"))
                })
                .or_else(|| find_child_box(body, 28, b"alac"));
            if let Some(raw) = found {
                let cookie = if raw.len() >= 28 { &raw[4..28] } else { raw };
                alac_cookie = cookie.to_vec();
                if cookie.len() >= 24 {
                    channels = u16::from(cookie[9]);
                    let rate = u32::from_be_bytes([cookie[20], cookie[21], cookie[22], cookie[23]]);
                    if rate > 0 {
                        sample_rate = rate;
                    }
                }
            }
        } else {
            let esds = find_child_box(body, child_offset, b"esds")
                .or_else(|| {
                    find_child_box(body, child_offset, b"wave")
                        .and_then(|wave| find_box(wave, b"esds"))
                })
                .or_else(|| find_child_box(body, 28, b"esds"));
            if let Some(esds) = esds {
                if let Some(oti) = find_esds_object_type(esds) {
                    if matches!(oti, 0x69 | 0x6B) {
                        codec = ".mp2".into();
                    }
                }
                if let Some((asc, asc_raw, asc_rate, asc_channels)) = parse_esds_audio_config(esds) {
                    audio_specific_config = asc;
                    audio_specific_config_raw = asc_raw;
                    if asc_rate > 0 {
                        sample_rate = asc_rate;
                    }
                    if asc_channels > 0 {
                        channels = asc_channels;
                    }
                }
            }
        }
    } else if &code == b"mp4s" {
        if let Some(esds) = find_child_box(body, 8, b"esds") {
            // Preserve the 64-byte VobSub YUV CLUT from DecSpecificInfoTag (0x05).
            if let Some(pos) = esds.windows(2).position(|w| w == [0x05, 64]) {
                if pos + 2 + 64 <= esds.len() {
                    audio_specific_config_raw = esds[pos + 2..pos + 2 + 64].to_vec();
                }
            }
        }
    }
    Some((
        codec,
        width,
        height,
        avcc_record,
        field_order,
        audio_specific_config,
        audio_specific_config_raw,
        alac_cookie,
        pcm_frame_bytes,
        is_ac3,
        channels,
        sample_rate,
    ))
}

/// Read a descriptor's expandable length within its enclosing descriptor.
fn descriptor(data: &[u8], tag: u8) -> Option<&[u8]> {
    let (&actual, data) = data.split_first()?;
    if actual != tag {
        return None;
    }
    let mut length = 0usize;
    for (i, &byte) in data.iter().take(4).enumerate() {
        length = (length << 7) | usize::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            return data.get(i + 1..i + 1 + length);
        }
    }
    None
}

fn find_esds_decoder_config(esds: &[u8]) -> Option<&[u8]> {
    let body = esds.get(4..)?;
    let decoder = if body.first() == Some(&3) {
        let stream = descriptor(body, 3)?;
        let flags = *stream.get(2)?;
        let mut pos = 3;
        if flags & 0x80 != 0 {
            pos += 2;
        }
        if flags & 0x40 != 0 {
            pos += 1 + usize::from(*stream.get(pos)?);
        }
        if flags & 0x20 != 0 {
            pos += 2;
        }
        stream.get(pos..)?
    } else {
        body
    };
    if decoder.first() == Some(&4) {
        descriptor(decoder, 4)
    } else {
        Some(decoder)
    }
}

fn find_esds_object_type(esds: &[u8]) -> Option<u8> {
    let body = esds.get(4..)?;
    let decoder = if body.first() == Some(&3) {
        let stream = descriptor(body, 3)?;
        let flags = *stream.get(2)?;
        let mut pos = 3;
        if flags & 0x80 != 0 {
            pos += 2;
        }
        if flags & 0x40 != 0 {
            pos += 1 + usize::from(*stream.get(pos)?);
        }
        if flags & 0x20 != 0 {
            pos += 2;
        }
        stream.get(pos..)?
    } else {
        body
    };
    if decoder.first() == Some(&4) {
        descriptor(decoder, 4)?.first().copied()
    } else {
        None
    }
}

#[cfg(test)]
fn find_audio_specific_config(esds: &[u8]) -> Option<[u8; 2]> {
    parse_esds_audio_config(esds).map(|(asc, _, _, _)| asc)
}

fn parse_esds_audio_config(esds: &[u8]) -> Option<([u8; 2], Vec<u8>, u32, u16)> {
    const AAC_RATES: [u32; 13] = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ];
    fn read_bits(bytes: &[u8], bit: &mut usize, count: usize) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..count {
            let b = *bytes.get(*bit >> 3)?;
            v = (v << 1) | u32::from((b >> (7 - (*bit & 7))) & 1);
            *bit += 1;
        }
        Some(v)
    }

    let dec = find_esds_decoder_config(esds)?;
    let specific = if dec.len() >= 13 && dec.get(13).is_some_and(|&t| t == 5) {
        &dec[13..]
    } else {
        dec
    };
    let dsi = descriptor(specific, 5)?;
    let raw_asc: [u8; 2] = dsi.get(..2)?.try_into().ok()?;

    let mut bit = 0usize;
    let mut aot = read_bits(dsi, &mut bit, 5)?;
    if aot == 31 {
        aot = 32 + read_bits(dsi, &mut bit, 6)?;
    }
    let freq_idx = read_bits(dsi, &mut bit, 4)?;
    let rate = if freq_idx == 15 {
        read_bits(dsi, &mut bit, 24)?
    } else {
        AAC_RATES.get(freq_idx as usize).copied().unwrap_or(0)
    };
    let ch_cfg = read_bits(dsi, &mut bit, 4)?;
    let channels = match ch_cfg {
        n @ 1..=6 => n as u16,
        7 => 8,
        _ => 0,
    };
    let asc = if aot == 2 && freq_idx == 15 && rate > 0 {
        if let Some(idx) = AAC_RATES.iter().position(|&r| r == rate) {
            let mapped_idx = idx as u8;
            let ch_nibble = (ch_cfg as u8) & 0x0F;
            [
                (2u8 << 3) | ((mapped_idx >> 1) & 0x07),
                ((mapped_idx & 1) << 7) | (ch_nibble << 3),
            ]
        } else {
            raw_asc
        }
    } else {
        // Preserve the true AudioSpecificConfig object type (never rewrite SBR AOT 5 or PS AOT 29 to AAC-LC).
        raw_asc
    };
    Some((asc, dsi.to_vec(), rate, channels))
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

/// Read one sample of a track into a caller-owned buffer, so a long
/// verification pass can reuse the same allocation for every picture.
pub fn read_sample_into(
    file: &mut File,
    track: &Mp4Track,
    index: usize,
    buffer: &mut Vec<u8>,
) -> R<()> {
    let size = *track
        .sizes
        .get(index)
        .ok_or_else(|| "Sample index out of range".to_string())?;
    let offset = *track
        .offsets
        .get(index)
        .ok_or_else(|| "Sample offset out of range".to_string())?;
    use std::io::{Read, Seek, SeekFrom};
    buffer.resize(size as usize, 0);
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Cannot seek to the sample: {e}"))?;
    file.read_exact(buffer)
        .map_err(|e| format!("Cannot read the sample: {e}"))?;
    Ok(())
}

/// Read one sample of a track out of an open file.
pub fn read_sample(file: &mut File, track: &Mp4Track, index: usize) -> R<Vec<u8>> {
    let mut buffer = Vec::new();
    read_sample_into(file, track, index, &mut buffer)?;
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
        assert_eq!(find_audio_specific_config(&short[8..]), Some([0x11, 0x88]));
        let mut nested = vec![0, 0, 0, 0, 3, 0x80, 0x80, 0x80, 25];
        nested.extend_from_slice(&short[14..]);
        assert_eq!(find_audio_specific_config(&nested), Some([0x11, 0x88]));
        assert_eq!(find_audio_specific_config(&nested[..nested.len()-1]), None);
    }

    #[test]
    fn parse_esds_preserves_sbr_and_ps_object_types_and_extension_bytes() {
        fn wrap_dsi(dsi: &[u8]) -> Vec<u8> {
            let mut dec = vec![0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, dsi.len() as u8];
            dec.extend_from_slice(dsi);
            let mut es = vec![0, 1, 0, 4, dec.len() as u8];
            es.extend_from_slice(&dec);
            let mut body = vec![0, 0, 0, 0, 3, es.len() as u8];
            body.extend_from_slice(&es);
            body
        }
        // AOT 5 (SBR) must NOT be rewritten to AOT 2.
        let sbr_esds = wrap_dsi(&[0x2b, 0x92, 0x08, 0x00]);
        let (asc, raw, _, _) = parse_esds_audio_config(&sbr_esds).expect("parse AOT 5");
        assert_eq!(asc[0] >> 3, 5);
        assert_eq!(raw, vec![0x2b, 0x92, 0x08, 0x00]);

        // AOT 29 (PS) must NOT be rewritten to AOT 2.
        let ps_esds = wrap_dsi(&[0xeb, 0x8a, 0x08, 0x00]);
        let (asc, raw, _, _) = parse_esds_audio_config(&ps_esds).expect("parse AOT 29");
        assert_eq!(asc[0] >> 3, 29);
        assert_eq!(raw, vec![0xeb, 0x8a, 0x08, 0x00]);

        // Explicit backward-compatible SBR extension bytes must be retained verbatim.
        let bc_esds = wrap_dsi(&[0x13, 0x90, 0x56, 0xe5, 0xa0]);
        let (asc, raw, _, _) = parse_esds_audio_config(&bc_esds).expect("parse backcompat");
        assert_eq!(asc, [0x13, 0x90]);
        assert_eq!(raw, vec![0x13, 0x90, 0x56, 0xe5, 0xa0]);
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
        let picture = find_box(movie, b"trak").expect("picture track");
        let header = find_box(picture, b"tkhd").expect("picture header");
        assert_eq!(header.len(), 84, "picture header has every fixed field");
        let mut old_header = header.to_vec();
        old_header.drain(38..40);
        let old_header = box_wrap(b"tkhd", &old_header);
        let mut old_picture = old_header;
        old_picture.extend_from_slice(&picture[8 + header.len()..]);
        let old_track = read_track(&old_picture).expect("older short picture header remains readable");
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
        let recorded_scratches = writer.scratches.clone();
        assert!(
            recorded_scratches.iter().all(|p| p.exists()),
            "the unique scratch file must exist while open"
        );
        writer.finish().expect("finish");
        assert!(
            recorded_scratches.iter().all(|p| !p.exists()),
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
        verify_clean_metadata(&bytes).expect("clean metadata");

        let tracks = read_tracks(&target).expect("tracks");
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .expect("a video track");
        assert_eq!(video.composition_offsets.len(), 4);
        // The stored offsets are moved forward so the earliest one is zero.
        assert_eq!(video.composition_offsets, vec![2000, 4000, 2000, 0]);
        assert_eq!(
            (0..4)
                .map(|i| video.composition_offset_frames(i))
                .collect::<Vec<i32>>(),
            vec![2, 4, 2, 0]
        );
        // The picture that is shown two frames after it is decoded is the
        // second one, and the picture that is shown before it is decoded is
        // the last one.
        assert_eq!(video.composition_offset_frames(1), 4);
        assert_eq!(video.composition_offset_frames(3), 0);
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

    #[test]
    fn declared_audio_order_is_the_delivered_default_order() {
        let dir = scratch_dir("audio-order");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        let y = vec![100u8; w * h];
        let u = vec![120u8; (w / 2) * (h / 2)];
        let v = vec![140u8; (w / 2) * (h / 2)];
        let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, 0, true);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video");
        // The selected main track is declared first; a stereo English alternate
        // and a French alternate follow. The writer must not promote either
        // alternate ahead of the selected track.
        let first = writer.add_audio(AudioTrackSpec::ac3("Original Dolby Digital", *b"eng", 48_000, 6));
        let second = writer.add_audio(AudioTrackSpec::ac3("English", *b"eng", 48_000, 2));
        let third = writer.add_audio(AudioTrackSpec::ac3("French", *b"fra", 48_000, 2));
        for (index, fill) in [(first, 0xAAu8), (second, 0xBB), (third, 0xCC)] {
            writer.set_audio_frame_samples(index, 1536);
            writer.write_audio_sample(index, &vec![fill; 768]).expect("audio");
        }
        writer.finish().expect("finish");
        let tracks = read_tracks(&target).expect("tracks");
        let audio: Vec<_> = tracks.iter().filter(|t| !t.is_video()).collect();
        assert_eq!(audio.len(), 3);
        assert_eq!(audio[0].language, *b"eng");
        assert_eq!(audio[0].channels, 6);
        assert_eq!(audio[1].language, *b"eng");
        assert_eq!(audio[1].channels, 2);
        assert_eq!(audio[2].language, *b"fra");
        let mut file = std::fs::File::open(&target).expect("open");
        for (track, fill) in audio.iter().zip([0xAAu8, 0xBB, 0xCC]) {
            let bytes = read_sample(&mut file, track, 0).expect("sample");
            assert!(bytes.iter().all(|&b| b == fill));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_mp4_title_updates_faststart_and_trailing_moov_losslessly_and_strips_provenance() {
        let dir = scratch_dir("set-title");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let y = vec![110u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, 0, true);

        let initial_tags = MediaTags {
            title: "INCOMPLETE DVD RECOVERY".into(),
            ..MediaTags::default()
        };
        let chapters = vec![MarkerSpan {
            start_ms: 0,
            end_ms: 40,
            kind: MarkerKind::Chapter,
            label: "Opening".into(),
        }];

        // 1. Faststart MP4 (default Mp4Writer layout: ftyp -> moov -> mdat):
        //    Case A: 8-byte shrink ("INCOMPLETE DVD RECOVERY" -> "Pan's Labyrinth") uses free box pad.
        let fast = dir.join("fast.mp4");
        let mut writer = Mp4Writer::create(&fast, w as u32, h as u32, 25, &initial_tags, &chapters)
            .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video");
        writer.finish().expect("finish");
        let len_before = std::fs::metadata(&fast).unwrap().len();
        assert_eq!(
            read_mp4_title(&fast).unwrap().as_deref(),
            Some("INCOMPLETE DVD RECOVERY")
        );

        set_mp4_title(&fast, "Pan's Labyrinth").expect("faststart 8-byte shrink");
        assert_eq!(std::fs::metadata(&fast).unwrap().len(), len_before, "mdat must not move");
        assert_eq!(read_mp4_title(&fast).unwrap().as_deref(), Some("Pan's Labyrinth"));
        assert_eq!(read_chapters(&fast).unwrap().len(), 1, "chapters must survive");
        assert_eq!(crate::media_pipeline::analysis::count_decoded_frames(&fast).unwrap(), 1);

        //    Case B: 3-byte shrink ("Pan's Labyrinth" -> "Iron Man 2!!") uses hdlr NUL pad.
        set_mp4_title(&fast, "Iron Man 2!!").expect("faststart 3-byte shrink");
        assert_eq!(std::fs::metadata(&fast).unwrap().len(), len_before, "mdat must not move");
        assert_eq!(read_mp4_title(&fast).unwrap().as_deref(), Some("Iron Man 2!!"));
        assert_eq!(crate::media_pipeline::analysis::count_decoded_frames(&fast).unwrap(), 1);

        //    Case C: Expansion beyond initial moov size shifts stco/co64 cleanly.
        let long_title = "Iron Man 2 Extended Director Cut Collector Edition Remaster";
        set_mp4_title(&fast, long_title).expect("faststart expand");
        assert_eq!(read_mp4_title(&fast).unwrap().as_deref(), Some(long_title));
        assert_eq!(read_chapters(&fast).unwrap().len(), 1);
        assert_eq!(crate::media_pipeline::analysis::count_decoded_frames(&fast).unwrap(), 1);

        // 2. Trailing-moov MP4 (ftyp -> mdat -> moov, like legacy muxers with ©too provenance):
        let trailing = dir.join("trailing.mp4");
        {
            let mut src = File::open(&fast).unwrap();
            let src_len = src.metadata().unwrap().len();
            let atoms = scan_top_level_atoms(&mut src, src_len).unwrap();
            let ftyp = atoms.iter().find(|a| &a.tag == b"ftyp").unwrap();
            let moov = atoms.iter().find(|a| &a.tag == b"moov").unwrap();
            let mdat = atoms.iter().find(|a| &a.tag == b"mdat").unwrap();
            let read_raw = |f: &mut File, a: TopLevelAtom| -> Vec<u8> {
                let mut b = vec![0u8; a.size as usize];
                f.seek(SeekFrom::Start(a.pos)).unwrap();
                f.read_exact(&mut b).unwrap();
                b
            };
            let ftyp_raw = read_raw(&mut src, *ftyp);
            let mut moov_raw = read_raw(&mut src, *moov);
            let mdat_raw = read_raw(&mut src, *mdat);
            // Move mdat right after ftyp: shift chunk offsets by -(moov.size)
            shift_moov_chunk_offsets(&mut moov_raw, -(moov.size as i64)).unwrap();
            let mut dst = File::create(&trailing).unwrap();
            dst.write_all(&ftyp_raw).unwrap();
            dst.write_all(&mdat_raw).unwrap();
            dst.write_all(&moov_raw).unwrap();
        }
        assert_eq!(crate::media_pipeline::analysis::count_decoded_frames(&trailing).unwrap(), 1);
        set_mp4_title(&trailing, "Iron Man 2").expect("trailing moov update");
        assert_eq!(read_mp4_title(&trailing).unwrap().as_deref(), Some("Iron Man 2"));
        assert_eq!(crate::media_pipeline::analysis::count_decoded_frames(&trailing).unwrap(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mp4_writer_create_with_file_writes_directly_without_reopening_target() {
        let dir = crate::media_pipeline::scratch_dir("mp4-exclusive", "direct");
        let target = dir.join("exclusive.mp4");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&target)
            .unwrap();
        let (w, h) = (32, 32);
        let mut enc = crate::media_pipeline::h264::RealH264Encoder::new(w, h, 25, 400);
        let topo = crate::media_pipeline::compute::ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Standard,
            false,
        );
        let (sample, _) = enc.encode_yuv420p(
            &topo,
            &vec![128u8; w * h],
            &vec![128u8; (w / 2) * (h / 2)],
            &vec![128u8; (w / 2) * (h / 2)],
            0,
            true,
        );
        let mut writer = Mp4Writer::create_with_file(
            &target,
            file,
            w as u32,
            h as u32,
            25,
            &MediaTags::default(),
            &[],
        )
        .expect("create_with_file");
        writer.set_video_config(enc.avcc_record());
        writer.write_video_sample(&sample.avcc_sample, sample.keyframe).unwrap();
        writer.finish().unwrap();
        assert_eq!(
            crate::media_pipeline::analysis::count_decoded_frames(&target).unwrap(),
            1
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mov_extension_writes_quicktime_qt_major_brand() {
        let dir = scratch_dir("mov-qt-brand");
        let mov_target = dir.join("clip.mov");
        let mp4_target = dir.join("clip.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        for (target, expected_brand) in [(&mov_target, b"ftypqt  "), (&mp4_target, b"ftypisom")] {
            let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
            let mut writer =
                Mp4Writer::create(target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                    .expect("writer");
            writer.set_video_config(encoder.avcc_record());
            let y = vec![100u8; w * h];
            let u = vec![128u8; (w / 2) * (h / 2)];
            let v = vec![128u8; (w / 2) * (h / 2)];
            let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, 0, true);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .expect("video");
            writer.finish().expect("finish");
            let bytes = std::fs::read(target).expect("read");
            assert_eq!(&bytes[4..12], expected_brand);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Whole 32-bit fields, in the order a box carries them.
    fn words(values: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for value in values {
            out.extend_from_slice(&value.to_be_bytes());
        }
        out
    }

    /// An `stsd` carrying one H.264 sample entry of the given size.
    fn avc1_stsd(width: u16, height: u16) -> Vec<u8> {
        let mut entry = vec![0u8; 78];
        entry[6..8].copy_from_slice(&1u16.to_be_bytes());
        entry[24..26].copy_from_slice(&width.to_be_bytes());
        entry[26..28].copy_from_slice(&height.to_be_bytes());
        let mut body = words(&[1]);
        body.extend_from_slice(&box_wrap(b"avc1", &entry));
        full_box(b"stsd", 0, 0, &body)
    }

    /// A movie header with one video track whose sample table the caller
    /// supplies, the shape a fragmented recording leaves behind. The tail
    /// carries the children a movie header names after its tracks, such as
    /// the movie extension entry a fragmented recording appends.
    fn moov_with(track_id: u32, duration_ticks: u64, table: &[u8], tail: &[u8]) -> Vec<u8> {
        let mut mvhd = words(&[0, 0, 90_000, duration_ticks as u32, 0x0001_0000]);
        mvhd.extend_from_slice(&0x0100u16.to_be_bytes());
        mvhd.extend_from_slice(&0u16.to_be_bytes());
        mvhd.extend_from_slice(&words(&[0, 0]));
        mvhd.extend_from_slice(&words(&[
            0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000,
        ]));
        mvhd.extend_from_slice(&words(&[0u32; 6]));
        mvhd.extend_from_slice(&words(&[track_id + 1]));
        let mut tkhd = words(&[0, 0, track_id, 0, duration_ticks as u32, 0, 0]);
        tkhd.extend_from_slice(&0i16.to_be_bytes());
        tkhd.extend_from_slice(&0i16.to_be_bytes());
        tkhd.extend_from_slice(&0x0100u16.to_be_bytes());
        tkhd.extend_from_slice(&0u16.to_be_bytes());
        tkhd.extend_from_slice(&words(&[
            0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000,
        ]));
        tkhd.extend_from_slice(&words(&[640 << 16, 480 << 16]));
        let mut hdlr = words(&[0]);
        hdlr.extend_from_slice(b"vide");
        hdlr.extend_from_slice(&words(&[0, 0, 0]));
        hdlr.extend_from_slice(b"VideoHandler\0");
        let mut mdhd = words(&[0, 0, 90_000, duration_ticks as u32]);
        mdhd.extend_from_slice(&0x55C4u16.to_be_bytes());
        mdhd.extend_from_slice(&0u16.to_be_bytes());
        let mdia = box_wrap(
            b"mdia",
            &[
                full_box(b"hdlr", 0, 0, &hdlr),
                full_box(b"mdhd", 0, 0, &mdhd),
                box_wrap(b"minf", &box_wrap(b"stbl", table)),
            ]
            .concat(),
        );
        box_wrap(
            b"moov",
            &[
                full_box(b"mvhd", 0, 0, &mvhd),
                box_wrap(b"trak", &[full_box(b"tkhd", 0, 3, &tkhd), mdia].concat()),
                tail.to_vec(),
            ]
            .concat(),
        )
    }

    /// A movie header whose track carries an empty sample table, the shape a
    /// fragmented recording leaves behind.
    fn empty_moov(track_id: u32, duration_ticks: u64) -> Vec<u8> {
        let mut table = avc1_stsd(640, 480);
        table.extend_from_slice(&full_box(b"stts", 0, 0, &words(&[0])));
        table.extend_from_slice(&full_box(b"stsz", 0, 0, &words(&[0, 0])));
        moov_with(track_id, duration_ticks, &table, &[])
    }

    /// A track expansion entry carrying the defaults a run falls back to.
    fn trex(track_id: u32, duration: u32, size: u32, flags: u32) -> Vec<u8> {
        full_box(b"trex", 0, 0, &words(&[track_id, 1, duration, size, flags]))
    }

    /// A track fragment header naming the track and the fields its flags
    /// mark present, which the caller supplies in order.
    fn tfhd(track_id: u32, flags: u32, extra: &[u8]) -> Vec<u8> {
        let mut body = words(&[track_id]);
        body.extend_from_slice(extra);
        full_box(b"tfhd", 0, flags, &body)
    }

    /// A track fragment run carrying a data offset and a first-sample flag
    /// word, with no per-sample entries.
    fn trun_first(count: u32, data_offset: i32, first_flags: u32) -> Vec<u8> {
        let body = [
            words(&[count]),
            data_offset.to_be_bytes().to_vec(),
            first_flags.to_be_bytes().to_vec(),
        ]
        .concat();
        full_box(b"trun", 0, 0x0000_0005, &body)
    }

    /// A track fragment run carrying a data offset only, so every sample
    /// falls back to the defaults the track header or the track extension
    /// names.
    fn trun_bare(count: u32, data_offset: i32) -> Vec<u8> {
        let body = [words(&[count]), data_offset.to_be_bytes().to_vec()].concat();
        full_box(b"trun", 0, 0x0000_0001, &body)
    }

    /// Write a fragmented file: a file type box, the movie header, the
    /// fragment boxes and one media payload, then hand back the path.
    fn fragment_file(tag: &str, moov: &[u8], fragments: &[Vec<u8>], mdat: &[u8]) -> PathBuf {
        let dir = scratch_dir(tag);
        let target = dir.join("fragmented.mp4");
        let mut bytes = build_ftyp(Mp4Brand::Isom);
        bytes.extend_from_slice(moov);
        for fragment in fragments {
            bytes.extend_from_slice(fragment);
        }
        bytes.extend_from_slice(&box_wrap(b"mdat", mdat));
        std::fs::write(&target, &bytes).expect("fragmented file");
        target
    }

    #[test]
    fn fragment_samples_land_in_the_track_moov_left_empty() {
        let moov = empty_moov(1, 1536);
        // The track header names the defaults its runs fall back to: a
        // duration of 512 ticks, a size of 17 bytes and non-sync marks.
        let header = tfhd(1, 0x0002_0038, &words(&[512, 17, 0x0101_0000]));
        let probe = trun_first(3, 0, 0x0200_0000);
        // The first sample sits at the start of the media payload, which
        // follows the fragment and the media header, so the run counts its
        // offset from the start of the fragment itself.
        let run = trun_first(3, (header.len() + probe.len() + 24) as i32, 0x0200_0000);
        let fragment = box_wrap(b"moof", &box_wrap(b"traf", &[header, run].concat()));
        let mdat: Vec<u8> = (0..51u32).map(|byte| (byte * 7) as u8).collect();
        let fragment_len = fragment.len();
        let file = fragment_file("landed", &moov, &[fragment], &mdat);
        let tracks = read_tracks(&file).expect("tracks");
        let video = &tracks[0];
        assert_eq!(video.track_id, 1);
        assert_eq!(video.codec, "avc1");
        assert_eq!(video.sizes, vec![17; 3]);
        assert_eq!(video.sample_durations, vec![512; 3]);
        // Only the first sample carries a sync mark: the rest fall back to
        // the non-sync default the track header names.
        assert_eq!(video.sync_samples, vec![1]);
        let base = (build_ftyp(Mp4Brand::Isom).len() + moov.len() + fragment_len + 8) as u64;
        assert_eq!(video.offsets, vec![base, base + 17, base + 34]);
        let mut open = std::fs::File::open(&file).expect("open");
        assert_eq!(read_sample(&mut open, video, 0).expect("sample"), &mdat[..17]);
        assert_eq!(read_sample(&mut open, video, 2).expect("sample"), &mdat[34..51]);
    }

    #[test]
    fn track_expansion_defaults_fill_a_run_without_defaults() {
        // The movie extension entry sits among the children of the movie
        // header, where the fragment reader looks for it.
        let expansion = box_wrap(b"mvex", &trex(2, 640, 23, 0x0C00_0000));
        let mut table = avc1_stsd(640, 480);
        table.extend_from_slice(&full_box(b"stts", 0, 0, &words(&[0])));
        table.extend_from_slice(&full_box(b"stsz", 0, 0, &words(&[0, 0])));
        let moov = moov_with(2, 1280, &table, &expansion);
        let header = tfhd(2, 0x0002_0000, &[]);
        let probe = trun_bare(2, 0);
        let run = trun_bare(2, (header.len() + probe.len() + 24) as i32);
        let fragment = box_wrap(b"moof", &box_wrap(b"traf", &[header, run].concat()));
        let mdat = vec![9u8; 46];
        let fragment_len = fragment.len();
        let file = fragment_file("expansion", &moov, &[fragment], &mdat);
        let tracks = read_tracks(&file).expect("tracks");
        let video = &tracks[0];
        assert_eq!(video.track_id, 2);
        // Every sample falls back to the track expansion entry: a duration
        // of 640 ticks and a size of 23 bytes.
        assert_eq!(video.sizes, vec![23; 2]);
        assert_eq!(video.sample_durations, vec![640; 2]);
        // The expansion entry marks every sample non-sync, so the track
        // carries no sync sample at all.
        assert!(video.sync_samples.is_empty());
        let base = (build_ftyp(Mp4Brand::Isom).len() + moov.len() + fragment_len + 8) as u64;
        assert_eq!(video.offsets, vec![base, base + 23]);
    }

    #[test]
    fn explicit_base_and_per_sample_runs_place_samples_where_the_run_points() {
        let moov = empty_moov(1, 200);
        // An explicit base of 4096 and per-sample sizes and composition
        // offsets: the run places its two samples wherever it points.
        let header = tfhd(
            1,
            0x0039,
            &[4096u64.to_be_bytes().to_vec(), words(&[100, 99, 0x0101_0000])].concat(),
        );
        let run_body = [
            words(&[2]),
            8i32.to_be_bytes().to_vec(),
            0x0200_0000u32.to_be_bytes().to_vec(),
            words(&[10, 5, 20, 0]),
        ]
        .concat();
        let run = full_box(b"trun", 0, 0x0A05, &run_body);
        let fragment = box_wrap(b"moof", &box_wrap(b"traf", &[header, run].concat()));
        let mdat = vec![4u8; 30];
        let file = fragment_file("explicit", &moov, &[fragment], &mdat);
        let tracks = read_tracks(&file).expect("tracks");
        let video = &tracks[0];
        assert_eq!(video.sizes, vec![10, 20]);
        assert_eq!(video.sample_durations, vec![100; 2]);
        assert_eq!(video.composition_offsets, vec![5, 0]);
        assert_eq!(video.sync_samples, vec![1]);
        assert_eq!(video.offsets, vec![4104, 4114]);
    }

    #[test]
    fn a_non_sync_fragment_only_marks_its_own_samples() {
        let moov = empty_moov(1, 1024);
        // The track header marks every sample sync by default.
        let header = tfhd(1, 0x0002_0038, &words(&[512, 17, 0x0200_0000]));
        let build_first = |offset: i32| {
            box_wrap(
                b"moof",
                &box_wrap(b"traf", &[header.clone(), trun_bare(2, offset)].concat()),
            )
        };
        let build_second = |offset: i32| {
            let body = [
                words(&[2]),
                offset.to_be_bytes().to_vec(),
                words(&[0x0101_0000, 0x0101_0000]),
            ]
            .concat();
            box_wrap(
                b"moof",
                &box_wrap(
                    b"traf",
                    &[header.clone(), full_box(b"trun", 0, 0x0401, &body)].concat(),
                ),
            )
        };
        // The first fragment omits its marks and keeps the sync default; the
        // second marks both of its samples non-sync itself.
        let first = build_first(0);
        let second = build_second(0);
        let first_len = first.len();
        let second_len = second.len();
        // The first fragment's two samples occupy the first thirty-four
        // bytes of the payload, so the second fragment's run points past
        // them: its offset counts its own fragment, the media header and
        // the samples the first fragment already placed.
        let first = build_first((first_len + second_len + 8) as i32);
        let second = build_second((second_len + 8 + 34) as i32);
        let mdat = vec![3u8; 68];
        let file = fragment_file("own-marks", &moov, &[first, second], &mdat);
        let tracks = read_tracks(&file).expect("tracks");
        let video = &tracks[0];
        assert_eq!(video.sizes, vec![17; 4]);
        assert_eq!(video.sample_durations, vec![512; 4]);
        // The second fragment's non-sync marks apply only to its own two
        // samples; the first fragment's samples stay sync.
        assert_eq!(video.sync_samples, vec![1, 2]);
        let base = (build_ftyp(Mp4Brand::Isom).len() + moov.len() + first_len + second_len + 8) as u64;
        assert_eq!(video.offsets, vec![base, base + 17, base + 34, base + 51]);
    }

    #[test]
    fn an_aligned_sample_still_starts_at_the_beginning_of_its_mdat_payload() {
        let moov = empty_moov(1, 1024);
        let header = tfhd(1, 0x0002_0038, &words(&[512, 17, 0x0101_0000]));
        let probe = trun_first(2, 0, 0x0200_0000);
        let run = trun_first(2, (header.len() + probe.len() + 24) as i32, 0x0200_0000);
        let fragment = box_wrap(b"moof", &box_wrap(b"traf", &[header, run].concat()));
        let mdat: Vec<u8> = (0..34u32)
            .map(|byte| byte.wrapping_mul(13).wrapping_add(5) as u8)
            .collect();
        let fragment_len = fragment.len();
        let file = fragment_file("aligned", &moov, &[fragment], &mdat);
        let tracks = read_tracks(&file).expect("tracks");
        let video = &tracks[0];
        // The media payload starts right after the media header, and the
        // first sample starts at its first byte: the file type box and the
        // movie header precede the fragment, so the fragment does not sit
        // at the start of the file, and the sample still lands exactly on
        // the payload boundary.
        let base = (build_ftyp(Mp4Brand::Isom).len() + moov.len() + fragment_len + 8) as u64;
        assert_eq!(video.offsets, vec![base, base + 17]);
        let mut open = std::fs::File::open(&file).expect("open");
        assert_eq!(read_sample(&mut open, video, 0).expect("sample"), &mdat[..17]);
        assert_eq!(read_sample(&mut open, video, 1).expect("sample"), &mdat[17..34]);
    }

    #[test]
    fn fragment_offset_measured_from_earlier_in_the_file_is_followed() {
        let moov = empty_moov(1, 512);
        // An explicit base of zero sits at the start of the file, earlier
        // than the fragment that carries the run, and the run measures its
        // offset from it: an explicit zero base is a base, not an absence.
        let header = tfhd(
            1,
            0x0039,
            &[0u64.to_be_bytes().to_vec(), words(&[512, 17, 0x0200_0000])].concat(),
        );
        let probe = trun_first(1, 0, 0x0200_0000);
        let span = build_ftyp(Mp4Brand::Isom).len() + moov.len() + 16 + header.len() + probe.len() + 8;
        let run = trun_first(1, span as i32, 0x0200_0000);
        let fragment = box_wrap(b"moof", &box_wrap(b"traf", &[header, run].concat()));
        let mdat = vec![6u8; 17];
        let fragment_len = fragment.len();
        let file = fragment_file("earlier-base", &moov, &[fragment], &mdat);
        let tracks = read_tracks(&file).expect("tracks");
        let video = &tracks[0];
        let base = (build_ftyp(Mp4Brand::Isom).len() + moov.len() + fragment_len + 8) as u64;
        assert_eq!(video.offsets, vec![base]);
        let mut open = std::fs::File::open(&file).expect("open");
        assert_eq!(read_sample(&mut open, video, 0).expect("sample"), &mdat[..17]);
    }

    #[test]
    fn a_track_that_already_holds_samples_keeps_them() {
        // A movie header that already fills its sample tables: two samples
        // of seven bytes each in one chunk, and a fragment for the same
        // track that the reader must leave alone.
        let build = |offset: u32| {
            let mut table = avc1_stsd(640, 480);
            table.extend_from_slice(&full_box(b"stts", 0, 0, &words(&[1, 2, 512])));
            table.extend_from_slice(&full_box(b"stsz", 0, 0, &words(&[7, 2])));
            table.extend_from_slice(&full_box(b"stsc", 0, 0, &words(&[1, 1, 2, 1])));
            table.extend_from_slice(&full_box(b"stco", 0, 0, &words(&[1, offset])));
            moov_with(1, 1024, &table, &[])
        };
        let moov = build(0);
        let header = tfhd(1, 0x0002_0038, &words(&[512, 17, 0x0101_0000]));
        let probe = trun_first(3, 0, 0x0200_0000);
        let run = trun_first(3, (header.len() + probe.len() + 24) as i32, 0x0200_0000);
        let fragment = box_wrap(b"moof", &box_wrap(b"traf", &[header, run].concat()));
        // The chunk offset points five bytes into the media payload.
        let payload = build_ftyp(Mp4Brand::Isom).len() + moov.len() + fragment.len() + 8;
        let moov = build((payload + 5) as u32);
        let mdat: Vec<u8> = (0..32u32).map(|byte| byte as u8).collect();
        let file = fragment_file("keeps", &moov, &[fragment], &mdat);
        let tracks = read_tracks(&file).expect("tracks");
        let video = &tracks[0];
        // The track keeps the tables its movie header gave it: the fragment
        // lands nowhere. No sync sample table means every sample is a sync
        // sample, so the track carries no explicit sync list.
        assert_eq!(video.sizes, vec![7; 2]);
        assert_eq!(video.sample_durations, vec![512; 2]);
        let base = (payload + 5) as u64;
        assert_eq!(video.offsets, vec![base, base + 7]);
        assert!(video.sync_samples.is_empty());
        let mut open = std::fs::File::open(&file).expect("open");
        assert_eq!(read_sample(&mut open, video, 0).expect("sample"), &mdat[5..12]);
        assert_eq!(read_sample(&mut open, video, 1).expect("sample"), &mdat[12..19]);
    }

    #[test]
    fn audio_lead_writes_elst_empty_edit_and_keeps_stts_uniform() {
        let dir = scratch_dir("audio-lead-elst");
        let target = dir.join("lead.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        let y = vec![80u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        for f in 0..25u64 {
            let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, f * 40_000, f == 0);
            writer.write_video_sample(&sample.avcc_sample, sample.keyframe).unwrap();
        }
        let track = writer.add_audio(AudioTrackSpec::ac3("English", *b"eng", 48_000, 2));
        let ac3_stream = crate::media_pipeline::ac3::generate_ac3_stream(
            10,
            crate::media_pipeline::ac3::Ac3Role::Main,
        );
        let split = crate::media_pipeline::ac3::split_syncframes(&ac3_stream);
        for frame in &split.frames {
            writer.set_audio_frame_samples(track, 1536);
            writer.write_audio_sample(track, frame).unwrap();
        }
        writer.set_audio_lead_ms(track, 320);
        writer.finish().unwrap();

        let tracks = read_tracks(&target).unwrap();
        let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(audio.start_delay_ms, 320, "elst empty edit must delay audio by 320 ms");
        assert_eq!(audio.sample_delta, 1536, "sample 0 stts delta must stay 1536 ticks");
        assert!(
            audio.sample_durations.iter().all(|&d| d == 1536),
            "every AC-3 sample must keep exact 1536-tick duration in stts"
        );
        assert_eq!(audio.duration_ticks, 10 * 1536);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
