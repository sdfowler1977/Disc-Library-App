//! Keep picture packets in decode order while interleaving the replacement
//! sound on the source presentation timeline. Matroska uses a millisecond clock.
use super::{Render, R};
use crate::audio_io::{clean_track_name, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{
    h264::strip_non_playback_sei,
    mkv::{self, MkvAttachment, MkvBlock, MkvTrackKind, MkvTrackSpec, MkvWriter},
    mp4, profile, MarkerSpan,
};
use disc_library::audio_codecs::{flac, PcmTrack};
use std::path::Path;

#[derive(Default)]
pub(super) struct Mux {
    tracks: Vec<MkvTrackSpec>,
    pictures: Vec<MkvBlock>,
    audio: Vec<(u64, u64)>,
    chapters: Vec<MarkerSpan>,
    attachments: Vec<MkvAttachment>,
    color_info: Option<(u16, u16, u16, bool)>,
    end: u64,
}

fn colour(primaries: u16, transfer: u16, matrix: u16, full: Option<bool>) -> profile::Colour {
    profile::Colour {
        primaries: profile::primaries_name(primaries),
        transfer: profile::transfer_name(transfer),
        space: profile::matrix_name(matrix),
        range: full.map(|f| if f { "pc" } else { "tv" }.into()),
    }
}

fn ticks(value: u64, scale: u32, units: u32) -> u64 {
    ((u128::from(value) * u128::from(units) + u128::from(scale / 2)) / u128::from(scale.max(1)))
        .min(u128::from(u64::MAX)) as u64
}

impl Mux {
    pub(super) fn read(path: &Path, program: &mut MediaProgram, iso: bool) -> R<Self> {
        let mux = if iso {
            Self::movie(path, program)?
        } else {
            Self::matroska(path)?
        };
        if mux.audio.len() != program.audio.len() || mux.audio.is_empty() {
            return Err("Missing soundtrack or inconsistent audio track order".into());
        }
        Ok(mux)
    }

    fn movie(path: &Path, program: &mut MediaProgram) -> R<Self> {
        let mut mux = Self {
            chapters: mp4::read_chapters(path)?,
            ..Self::default()
        };
        let tracks = mp4::read_tracks(path)?;
        for (idx, tr) in tracks.iter().enumerate() {
            let number = idx as u64 + 1;
            if tr.is_audio() {
                let audio = program
                    .audio
                    .get_mut(mux.audio.len())
                    .ok_or("Missing movie sound")?;
                // Remove encoder priming and final packet padding when leaving
                // the container that carried the edit list.
                let start = ticks(tr.media_start, tr.timescale, audio.sample_rate) as usize;
                let end = ticks(tr.duration_ticks, tr.timescale, audio.sample_rate) as usize;
                if start >= end || end > audio.frames() {
                    return Err("Invalid movie audio edit or incomplete soundtrack".into());
                }
                let range = start * audio.channels..end * audio.channels;
                audio.samples.truncate(range.end);
                audio.samples.drain(..range.start);
                if let Some(exact) = audio.source_f64_samples.as_mut() {
                    exact.truncate(range.end);
                    exact.drain(..range.start);
                }
                mux.audio.push((number, tr.start_delay_ms));
            } else if tr.is_video() {
                let video = program
                    .video_compressed
                    .take()
                    .ok_or("Cannot carry this video into Matroska")?;
                let (p, t, m, full) = tr.color_description.unwrap_or((2, 2, 2, None));
                let timeline = tr.presentation_timeline()?;
                let mut pts = vec![0; video.samples.len()];
                for sample in timeline.samples {
                    pts[sample.decode_index] =
                        tr.start_delay_ms + ticks(sample.pts, tr.timescale, 1000);
                }
                mux.end = tr.start_delay_ms + ticks(timeline.duration_ticks, tr.timescale, 1000);
                let last = tr
                    .sample_durations
                    .last()
                    .copied()
                    .unwrap_or(tr.sample_delta);
                mux.tracks.push(MkvTrackSpec {
                    track_number: number,
                    codec_id: video.mkv_codec_id,
                    codec_private: video.config_record,
                    name: clean_track_name(&tr.name),
                    language: tr.language,
                    default_track: tr.enabled,
                    kind: MkvTrackKind::Video {
                        width: video.width,
                        height: video.height,
                        default_duration_ns: ticks(u64::from(last), tr.timescale, 1_000_000_000),
                        colour: colour(p, t, m, full),
                        bits_per_channel: 0,
                    },
                });
                for (index, data) in video.samples.into_iter().enumerate() {
                    mux.pictures.push(MkvBlock {
                        track_number: number,
                        keyframe: video.keyframes[index],
                        pts_ms: pts[index],
                        data,
                        duration_ms: None,
                    });
                }
            } else {
                return Err("Keep MOV or MP4 to preserve additional movie streams".into());
            }
        }
        Ok(mux)
    }

    fn matroska(path: &Path) -> R<Self> {
        let mut mux = Self::default();
        let tracks = crate::legacy_footage::matroska_tracks(path)?;
        for tr in &tracks {
            let primaries = u16::from(tr.color_primaries.unwrap_or(2));
            let transfer = u16::from(tr.transfer_characteristics.unwrap_or(2));
            let matrix = u16::from(tr.matrix_coefficients.unwrap_or(2));
            let full = tr.color_range.map(|r| r == 2);
            if tr.kind == 1 && (primaries != 2 || transfer != 2 || matrix != 2 || full.is_some()) {
                mux.color_info = Some((primaries, transfer, matrix, full.unwrap_or(false)));
            }
            let kind = match tr.kind {
                1 => MkvTrackKind::Video {
                    width: tr.width as u32,
                    height: tr.height as u32,
                    default_duration_ns: tr.default_duration,
                    colour: colour(primaries, transfer, matrix, full),
                    bits_per_channel: tr.bits_per_channel.unwrap_or(0),
                },
                2 => {
                    mux.audio.push((tr.number, u64::MAX));
                    continue;
                }
                17 => MkvTrackKind::Subtitle,
                _ => return Err(format!("Unsupported Matroska stream {}", tr.number)),
            };
            mux.tracks.push(MkvTrackSpec {
                track_number: tr.number,
                codec_id: tr.codec.clone(),
                codec_private: tr.private.clone(),
                language: tr.language,
                name: clean_track_name(&tr.name),
                default_track: tr.default_track,
                kind,
            });
        }
        let metadata = mkv::stream_mkv_blocks(path, |_, block| {
            if let Some((_, start)) = mux.audio.iter_mut().find(|(n, _)| *n == block.track_number) {
                *start = (*start).min(block.pts_ms);
            } else {
                let spec = mux
                    .tracks
                    .iter()
                    .find(|t| t.track_number == block.track_number)
                    .ok_or("Undeclared Matroska stream")?;
                for frame in &block.frames {
                    let data = match spec.codec_id.as_str() {
                        "V_MPEG4/ISO/AVC" => strip_non_playback_sei(frame),
                        "V_MPEGH/ISO/HEVC" => mkv::strip_hevc_non_playback_sei(frame),
                        _ => frame.to_vec(),
                    };
                    mux.pictures.push(MkvBlock {
                        track_number: block.track_number,
                        pts_ms: block.pts_ms,
                        data,
                        keyframe: block.keyframe,
                        duration_ms: block.duration_ms,
                    });
                }
            }
            Ok(true)
        })?;
        mux.chapters = metadata.chapters;
        mux.end = metadata.duration_ms;
        mux.attachments = metadata.attachments;
        Ok(mux)
    }

    pub(super) fn write_movie(
        self,
        path: &Path,
        audio: Vec<Soundtrack>,
        defaults: &[bool],
        render: &Render<'_>,
        format: disc_library::audio_codecs::AudioFormat,
        bitrate: u32,
    ) -> R<bool> {
        use mp4::{Mp4Brand, Mp4Writer};
        let (width, height, last_ns) = match self.tracks.as_slice() {
            [] => (0, 0, 0),
            [MkvTrackSpec {
                kind:
                    MkvTrackKind::Video {
                        width,
                        height,
                        default_duration_ns,
                        ..
                    },
                ..
            }] => (*width, *height, *default_duration_ns),
            _ => {
                return Err(
                    "Keep Matroska to preserve additional picture or subtitle streams".into(),
                )
            }
        };
        let mut writer =
            Mp4Writer::create(path, width, height, 1, &Default::default(), &self.chapters)?;
        writer.set_brand(if format == disc_library::audio_codecs::AudioFormat::Mov {
            Mp4Brand::QuickTime
        } else {
            Mp4Brand::Isom
        });
        for (index, (track, (_, start))) in audio.into_iter().zip(self.audio).enumerate() {
            render.check()?;
            let sound = super::movie::encode(track, None, bitrate)?;
            let id = writer.add_audio(sound.spec);
            writer.set_audio_default(id, defaults[index]);
            writer.set_audio_lead_ms(id, start);
            for (packet, frames) in sound.packets {
                render.check()?;
                writer.write_audio_sample_with_duration(id, &packet, frames)?;
            }
        }
        if let Some(picture) = self.tracks.first() {
            let (sample, config) = match picture.codec_id.as_str() {
                "V_MPEG4/ISO/AVC" => (*b"avc1", *b"avcC"),
                "V_MPEGH/ISO/HEVC" => (*b"hvc1", *b"hvcC"),
                _ => return Err("Keep Matroska to preserve this video codec".into()),
            };
            writer.set_video_codec(sample, config, picture.codec_private.clone());
            if let Some((p, t, m, full)) = self.color_info {
                writer.set_color_info(p, t, m, full);
            }
            // One millisecond per composition unit lets the picture writer
            // represent a variable presentation clock without rounding to fps.
            let mut display: Vec<_> = self
                .pictures
                .iter()
                .map(|p| (p.pts_ms, p.duration_ms))
                .collect();
            display.sort_unstable();
            let start = display.first().ok_or("Missing Matroska pictures")?.0;
            writer.set_picture_rate(1000, 1)?;
            writer.set_video_delay_ms(start)?;
            let mut durations = Vec::with_capacity(display.len());
            for (i, block) in self.pictures.into_iter().enumerate() {
                render.check()?;
                let (pts, duration) = display[i];
                let delta = if let Some(next) = display.get(i + 1) {
                    next.0 - pts
                } else {
                    duration
                        .or_else(|| (last_ns > 0).then_some(last_ns.div_ceil(1_000_000)))
                        .unwrap_or_else(|| self.end.saturating_sub(pts))
                };
                if delta == 0 {
                    return Err("Picture interval below the Matroska clock resolution".into());
                }
                durations.push(u32::try_from(delta).map_err(|_| "Picture duration overflow")?);
                let offset = i32::try_from(i128::from(block.pts_ms) - i128::from(pts))
                    .map_err(|_| "Picture offset overflow")?;
                writer.write_video_sample_at(&block.data, block.keyframe, offset)?;
            }
            writer.set_video_durations(&durations)?;
        }
        writer.finish()?;
        Ok(!self.tracks.is_empty())
    }

    pub(super) fn write(
        mut self,
        path: &Path,
        audio: Vec<Soundtrack>,
        defaults: &[bool],
        render: &Render<'_>,
    ) -> R<bool> {
        let video = self
            .tracks
            .iter()
            .any(|t| matches!(t.kind, MkvTrackKind::Video { .. }));
        let mut packets = Vec::new();
        for (index, (track, (number, start))) in audio.into_iter().zip(self.audio).enumerate() {
            render.check()?;
            let rate = track.sample_rate;
            let channels =
                u16::try_from(track.channels).map_err(|_| "Invalid Matroska channels")?;
            let pcm = PcmTrack::new(rate, track.channels, track.samples);
            let (private, frames) = flac::encode_flac_packets(&pcm)?;
            self.tracks.push(MkvTrackSpec {
                track_number: number,
                codec_id: "A_FLAC".into(),
                codec_private: private,
                language: track.language,
                name: clean_track_name(&track.name),
                default_track: defaults[index],
                kind: MkvTrackKind::Audio {
                    sample_rate: rate,
                    channels,
                },
            });
            let mut position = 0;
            let timestamp = |n| {
                start
                    .checked_add(ticks(n, rate, 1000))
                    .ok_or("Invalid Matroska audio clock")
            };
            for (data, count) in frames {
                packets.push(MkvBlock {
                    track_number: number,
                    keyframe: true,
                    pts_ms: timestamp(position)?,
                    data,
                    duration_ms: None,
                });
                position += u64::from(count);
            }
            self.end = self.end.max(timestamp(position)?);
        }
        packets.sort_by_key(|p| p.pts_ms);
        let mut sound = packets.into_iter().peekable();
        let mut writer = MkvWriter::create_with_tags_and_attachments(
            path,
            "",
            &self.tracks,
            &[],
            &self.attachments,
        )?;
        let mut block = |p: MkvBlock| {
            render.check()?;
            writer.write_block_with_duration(
                p.track_number,
                p.pts_ms,
                p.duration_ms,
                p.keyframe,
                &p.data,
            )
        };
        for picture in self.pictures {
            while sound.peek().is_some_and(|p| p.pts_ms <= picture.pts_ms) {
                block(sound.next().unwrap())?;
            }
            block(picture)?;
        }
        for packet in sound {
            block(packet)?;
        }
        writer.finish_with_chapters(Some(self.end), &self.chapters)?;
        Ok(video)
    }
}
