//! Feed the same analysis from indexed access units and DVD pictures.
use super::{check_cancel, metrics::Plane, Analysis, Coding, Picture, Result, Stamp};
use crate::media_pipeline::{
    av1_cpu::Av1SoftwareDecoder,
    h264::{BaselineH264Decoder, DecodedYuvFrame},
    hevc::dec::HvccStreamDecoder,
    mkv,
    mp4::{self, PresentedSample},
    mpeg2::Mpeg2Reader,
    source::{detect, SourceKind},
    transport::{Codec, TsDemuxer},
};
use crate::memory_budget::BudgetLease;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

pub(super) fn read(path: &Path, a: &mut Analysis<'_>) -> Result<()> {
    let mut file = File::open(path).map_err(|e| format!("Video source: {e}"))?;
    match detect(path)? {
        SourceKind::Mp4 => {
            let tracks = mp4::read_tracks_budgeted(path, a.report.yolo)?;
            let video = tracks
                .tracks()
                .iter()
                .find(|t| t.is_video())
                .ok_or("Source has no video track")?;
            let _index = index_budget(video.sizes.len(), a.report.yolo)?;
            let timeline = video.presentation_timeline()?;
            a.report.timescale = video.timescale;
            a.report.clock = "track_pts";
            let mut sync = vec![false; video.sizes.len()];
            for &number in &video.sync_samples {
                if let Some(i) = number.checked_sub(1).and_then(|n| sync.get_mut(n as usize)) {
                    *i = true;
                }
            }
            indexed(
                a,
                &video.codec,
                &video.avcc_record,
                &timeline.samples,
                &sync,
                |i| video.sizes[i] as usize,
                |i, data| mp4::read_sample_into(&mut file, video, i, data),
            )
        }
        SourceKind::Matroska => {
            let index = mkv::index_mkv_media(path)?;
            let track = index
                .tracks
                .iter()
                .find(|t| t.track_type == 1)
                .ok_or("Source has no video track")?;
            let _index = index_budget(index.blocks.len(), a.report.yolo)?;
            let blocks: Vec<_> = index
                .blocks
                .iter()
                .filter(|b| b.track_number == track.track_number)
                .collect();
            let sync: Vec<_> = blocks.iter().map(|b| b.keyframe).collect();
            let mut timeline: Vec<_> = blocks
                .iter()
                .enumerate()
                .map(|(i, b)| PresentedSample {
                    decode_index: i,
                    pts: b.pts_ms,
                    duration: b
                        .duration_ms
                        .unwrap_or(track.default_duration_ns / 1_000_000),
                })
                .collect();
            timeline.sort_unstable_by_key(|s| (s.pts, s.decode_index));
            let origin = timeline.first().map_or(0, |s| s.pts);
            for i in 0..timeline.len() {
                let pts = timeline[i].pts;
                if let Some(next) = timeline.get(i + 1) {
                    timeline[i].duration = next.pts - pts;
                } else if timeline[i].duration == 0 {
                    timeline[i].duration = index.duration_ms.saturating_sub(pts);
                }
                timeline[i].pts -= origin;
            }
            a.report.timescale = 1000;
            a.report.clock = "block_pts";
            indexed(
                a,
                &track.codec_id,
                &track.codec_private,
                &timeline,
                &sync,
                |i| blocks[i].block_len,
                |i, data| mkv::read_mkv_block_span(&mut file, blocks[i], data),
            )
        }
        SourceKind::Mpeg2Elementary | SourceKind::ProgramStream => {
            let mut input = BufReader::new(file);
            mpeg(a, |reader, lease, yolo| {
                let mut data = [0; 65536];
                let len = input.read(&mut data).map_err(|e| e.to_string())?;
                if len == 0 {
                    return Ok(false);
                }
                reader.try_push(&data[..len], |n| lease.resize("MPEG input", n as u64, yolo))?;
                Ok(true)
            })
        }
        SourceKind::TransportStream => {
            let mut ts = TsDemuxer::open(path)?;
            let mut video = None;
            let stop = a.stop;
            mpeg(a, |reader, lease, yolo| {
                while let Some(chunk) = ts.next_chunk()? {
                    check_cancel(stop)?;
                    if chunk.codec == Codec::Video && chunk.pid == *video.get_or_insert(chunk.pid) {
                        reader.try_push(&chunk.data, |n| {
                            lease.resize("MPEG input", n as u64, yolo)
                        })?;
                        return Ok(true);
                    }
                }
                if video.is_none() {
                    return Err("No MPEG-2 video in this transport stream".into());
                }
                Ok(false)
            })
        }
        _ => Err("Expected an indexed AVC, HEVC or AV1 movie or an MPEG-2 video stream".into()),
    }
}

fn index_budget(n: usize, yolo: bool) -> Result<BudgetLease> {
    BudgetLease::reserve("generation timeline", (n as u64).saturating_mul(96), yolo)
}

fn luma(f: DecodedYuvFrame, yolo: bool) -> Result<Picture> {
    let plane = if f.bit_depth == 8 {
        Plane::Byte(f.y)
    } else if !f.y16.is_empty() {
        Plane::Wide(f.y16)
    } else {
        Plane::Wide(f.high_bit_depth.ok_or("Missing high precision luma")?.y)
    };
    Picture::new(f.width, f.height, f.bit_depth, plane, yolo)
}

enum Decoder {
    Avc(BaselineH264Decoder),
    Hevc(Box<HvccStreamDecoder>),
    Av1(Box<Av1SoftwareDecoder>),
    Vp8,
}

fn indexed(
    a: &mut Analysis<'_>,
    codec: &str,
    config: &[u8],
    timeline: &[PresentedSample],
    sync: &[bool],
    size: impl Fn(usize) -> usize,
    mut read: impl FnMut(usize, &mut Vec<u8>) -> Result<()>,
) -> Result<()> {
    if a.report.timescale == 0 {
        return Err("Video track has no time base".into());
    }
    let yolo = a.report.yolo;
    let start = a.options.frame_start;
    let end = a.options.end().min(timeline.len());
    if start >= end {
        return Err("frame_start is outside the video".into());
    }
    let mut decoder = match codec {
        "avc1" | "avc3" | "V_MPEG4/ISO/AVC" => {
            a.report.codec = "AVC";
            a.report.quantizer_unit = "coded_macroblock_qp";
            Decoder::Avc(BaselineH264Decoder::from_avcc(config)?)
        }
        "hvc1" | "hev1" | "V_MPEGH/ISO/HEVC" => {
            a.report.codec = "HEVC";
            a.report.quantizer_unit = "minimum_coding_block_qp";
            Decoder::Hevc(Box::new(HvccStreamDecoder::from_hvcc(config)?))
        }
        "av01" | "V_AV1" => {
            a.report.codec = "AV1";
            a.report.quantizer_unit = "displayed_base_qindex";
            Decoder::Av1(Box::new(Av1SoftwareDecoder::from_av1c(config)?))
        }
        "vp08" | "V_VP8" => {
            a.report.codec = "VP8";
            a.report.quantizer_unit = "vp8_y_ac_qindex";
            Decoder::Vp8
        }
        _ => {
            return Err(format!(
                "Unsupported video codec for generation analysis: {codec}"
            ))
        }
    };
    let mut ranks = vec![0; timeline.len()];
    for (rank, s) in timeline.iter().enumerate() {
        ranks[s.decode_index] = rank;
    }
    // Decode dependencies but never mix their measurements into the range.
    let first = timeline[start..end]
        .iter()
        .map(|s| s.decode_index)
        .min()
        .unwrap();
    let last = timeline[start..end]
        .iter()
        .map(|s| s.decode_index)
        .max()
        .unwrap();
    let from = if matches!(decoder, Decoder::Vp8) {
        first
    } else if matches!(decoder, Decoder::Avc(_)) && codec != "avc3" {
        (0..=first).rev().find(|&i| sync[i]).unwrap_or(0)
    } else {
        0
    };
    let mut next = start;
    let mut hevc_rank = 0;
    let mut samples = Vec::new();
    let mut headers = BTreeMap::new();
    let mut planes = BTreeMap::new();
    let mut workspace = BudgetLease::empty();
    let mut packet = BudgetLease::empty();
    let mut capacity = 0;
    for i in from..=last {
        check_cancel(a.stop)?;
        let rank = ranks[i];
        let include = (start..end).contains(&rank);
        let bytes = size(i);
        if capacity < bytes {
            packet.resize("compressed sample", bytes as u64, yolo)?;
            samples
                .try_reserve_exact(bytes.saturating_sub(samples.len()))
                .map_err(|_| "Cannot allocate video sample")?;
            capacity = bytes;
        }
        read(i, &mut samples)?;
        let mut coding = Coding {
            key: sync[i],
            bytes: samples.len() as u64,
            ..Coding::default()
        };
        match &mut decoder {
            Decoder::Avc(d) => {
                let (f, _, idr, field) = d.decode_with_coding(
                    &samples,
                    false,
                    include.then_some(&mut coding.stats),
                    |n| workspace.resize("AVC analysis", n, yolo),
                )?;
                if field {
                    return Err("Separate field samples need a paired picture clock".into());
                }
                if include {
                    coding.key |= idr || coding.stats.intra_picture;
                    for (q, n) in std::mem::take(&mut coding.stats.qp) {
                        coding.quantizers.insert(i16::from(q), n);
                    }
                    planes.insert(rank, luma(f, yolo)?);
                }
            }
            Decoder::Av1(d) => {
                let f = d
                    .decode_obu_sample(&samples)?
                    .ok_or("AV1 sample has no displayed picture")?;
                if include {
                    coding.key |= d.displayed_keyframe;
                    if let Some(q) = d.displayed_qindex {
                        coding.quantizers.insert(i16::from(q), 1);
                    }
                    planes.insert(rank, luma(f, yolo)?);
                }
            }
            Decoder::Vp8 => {
                let (w, h, q, y, _u, _v) =
                    crate::media_pipeline::vp8::decode_vp8_keyframe_with_qindex(&samples)?;
                if include {
                    coding.key = true;
                    coding.quantizers.insert(i16::from(q), 1);
                    planes.insert(rank, Picture::new(w, h, 8, Plane::Byte(y), yolo)?);
                }
            }
            Decoder::Hevc(d) => {
                let mut output = d.push_signal(&samples)?;
                if include {
                    if let Some(units) = d.coding_units() {
                        coding.key |= units.intra;
                        coding.stats.bidirectional = units.bidirectional;
                        coding.stats.blocks = units.quantizers.len() as u64;
                        for (&q, &skip) in units.quantizers.iter().zip(units.skips) {
                            coding.stats.skipped += u64::from(skip);
                            if !skip {
                                *coding.quantizers.entry(i16::from(q)).or_default() += 1;
                            }
                        }
                    }
                }
                if i == last {
                    output.extend(d.flush_signal());
                }
                for f in output {
                    // DPB outputs are in POC order. A range can end with a
                    // future anchor in the queue, so consume by PTS rank.
                    if (start..end).contains(&hevc_rank) {
                        planes.insert(
                            hevc_rank,
                            Picture::new(f.width, f.height, f.depth, Plane::Wide(f.y), yolo)?,
                        );
                    }
                    hevc_rank += 1;
                }
            }
        }
        if include {
            headers.insert(rank, coding);
        }
        while planes.contains_key(&next) && headers.contains_key(&next) {
            let s = &timeline[next];
            let time = Stamp {
                start: s.pts,
                end: s
                    .pts
                    .checked_add(s.duration)
                    .ok_or("Video timestamp overflow")?,
            };
            a.frame(
                next,
                time,
                planes.remove(&next).unwrap(),
                headers.remove(&next).unwrap(),
            )?;
            next += 1;
        }
    }
    if next != end {
        return Err(format!("Incomplete presentation at frame {next}"));
    }
    Ok(())
}

fn mpeg(
    a: &mut Analysis<'_>,
    mut feed: impl FnMut(&mut Mpeg2Reader, &mut BudgetLease, bool) -> Result<bool>,
) -> Result<()> {
    a.report.codec = "MPEG-2";
    a.report.quantizer_unit = "macroblock_quantizer_scale";
    a.report.clock = "sequence_rate";
    let yolo = a.report.yolo;
    let mut input = Mpeg2Reader::with_coding_stats(a.options.workers);
    let mut workspace = BudgetLease::empty();
    let mut eof = false;
    let mut index = 0;
    let mut tick = 0u64;
    loop {
        check_cancel(a.stop)?;
        let frames = input
            .next_pictures_admitted(|n, _| workspace.resize("MPEG-2 analysis", n as u64, yolo))?;
        let stats = input.take_coding_stats();
        if frames.len() != stats.len() {
            return Err("Lost MPEG-2 picture measurements".into());
        }
        if frames.is_empty() {
            if eof {
                return Ok(());
            }
            if !feed(&mut input, &mut workspace, yolo)? {
                input.finish();
                eof = true;
            }
            continue;
        }
        for (f, stats) in frames.into_iter().zip(stats) {
            let (num, den) = stats.frame_rate;
            if num == 0 || den == 0 || (a.report.timescale != 0 && a.report.timescale != num * 2) {
                return Err("Inconsistent MPEG-2 sequence clock".into());
            }
            a.report.timescale = num * 2;
            let fields = u64::from(stats.display_fields);
            let end = tick
                .checked_add(u64::from(den) * fields)
                .ok_or("MPEG-2 timestamp overflow")?;
            if index >= a.options.frame_start {
                let mut coding = Coding {
                    key: f.coding_type == 1,
                    bytes: stats.slice_bytes,
                    ..Coding::default()
                };
                coding.stats.bidirectional = f.coding_type == 3;
                coding.stats.intra = stats.intra;
                coding.stats.skipped = stats.skipped;
                coding.stats.blocks = stats.skipped + stats.scales.values().sum::<u64>();
                coding.stats.residual_blocks = stats.residual;
                for ((scale, intra), hist) in stats.ac {
                    coding.stats.ac.insert((scale, true, intra), hist);
                }
                coding.quantizers = stats
                    .scales
                    .into_iter()
                    .map(|(q, n)| (i16::from(q), n))
                    .collect();
                let picture = Picture::new(f.width, f.height, 8, Plane::Byte(f.y), yolo)?;
                a.frame(index, Stamp { start: tick, end }, picture, coding)?;
            }
            tick = end;
            index += 1;
            if index >= a.options.end() {
                return Ok(());
            }
        }
    }
}
