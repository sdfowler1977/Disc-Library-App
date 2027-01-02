// Streaming ISO BMFF comparison input. Sample payloads are read one at a time;
// movie and fragment indexes are admitted before the shared track parser runs.
use std::io::{Read as MovieRead, Seek as MovieSeek, SeekFrom as MovieSeekFrom};

#[derive(Clone, Copy)]
struct MovieBox {
    kind: [u8; 4],
    start: u64,
    body: u64,
    end: u64,
}

fn movie_u32(b: &[u8], at: usize) -> R<u32> {
    Ok(u32::from_be_bytes(
        b.get(at..at + 4)
            .ok_or("Truncated movie field")?
            .try_into()
            .map_err(|_| "Truncated movie field")?,
    ))
}
fn movie_u64(b: &[u8], at: usize) -> R<u64> {
    Ok(u64::from_be_bytes(
        b.get(at..at + 8)
            .ok_or("Truncated movie field")?
            .try_into()
            .map_err(|_| "Truncated movie field")?,
    ))
}
fn movie_boxes(data: &[u8]) -> R<Vec<([u8; 4], usize, usize)>> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p < data.len() {
        if data.len() - p < 8 {
            return Err("Truncated movie box".into());
        }
        let mut n = movie_u32(data, p)? as usize;
        let header = if n == 1 {
            n = usize::try_from(movie_u64(data, p + 8)?).map_err(|_| "Movie box too large")?;
            16
        } else if n == 0 {
            n = data.len() - p;
            8
        } else {
            8
        };
        let end = p.checked_add(n).ok_or("Movie box overflow")?;
        if n < header || end > data.len() {
            return Err("Invalid movie box bounds".into());
        }
        out.try_reserve(1)
            .map_err(|_| "Movie index allocation failed")?;
        out.push((
            data[p + 4..p + 8]
                .try_into()
                .map_err(|_| "Movie box type")?,
            p + header,
            end,
        ));
        p = end;
    }
    Ok(out)
}
fn movie_find<'a>(data: &'a [u8], kind: &[u8; 4]) -> R<Option<&'a [u8]>> {
    Ok(movie_boxes(data)?
        .into_iter()
        .find(|(k, _, _)| k == kind)
        .map(|(_, s, e)| &data[s..e]))
}
fn movie_top(file: &mut std::fs::File, len: u64, pos: u64) -> R<MovieBox> {
    if len - pos < 8 {
        return Err("Truncated top-level movie box".into());
    }
    file.seek(MovieSeekFrom::Start(pos))
        .map_err(|e| e.to_string())?;
    let mut h = [0; 16];
    file.read_exact(&mut h[..8]).map_err(|e| e.to_string())?;
    let short = u32::from_be_bytes(h[..4].try_into().map_err(|_| "Movie header")?);
    let (size, head) = if short == 1 {
        file.read_exact(&mut h[8..]).map_err(|e| e.to_string())?;
        (
            u64::from_be_bytes(h[8..].try_into().map_err(|_| "Movie header")?),
            16,
        )
    } else if short == 0 {
        (len - pos, 8)
    } else {
        (u64::from(short), 8)
    };
    let end = pos.checked_add(size).ok_or("Movie box overflow")?;
    if size < head || end > len {
        return Err("Invalid top-level movie box".into());
    }
    Ok(MovieBox {
        kind: h[4..8].try_into().map_err(|_| "Movie header")?,
        start: pos,
        body: pos + head,
        end,
    })
}
fn movie_body(
    file: &mut std::fs::File,
    b: MovieBox,
    budget: &BudgetGuard,
    context: &str,
) -> R<Vec<u8>> {
    let n = usize::try_from(b.end - b.body).map_err(|_| "Movie box exceeds address space")?;
    let mut out = budget.alloc_vec_u8(n, context)?;
    out.resize(n, 0);
    file.seek(MovieSeekFrom::Start(b.body))
        .map_err(|e| e.to_string())?;
    file.read_exact(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}
#[derive(Clone, Copy)]
struct MovieSample {
    offset: u64,
    size: u32,
    duration: u32,
    composition: i64,
    decode_tick: u64,
}
fn movie_index_push(v: &mut Vec<MovieSample>, s: MovieSample, budget: &BudgetGuard) -> R<()> {
    if v.len() == v.capacity() {
        // Allow for allocator growth before it happens; all other resident
        // allocations are carried by `budget` at this call site.
        let target = v
            .len()
            .checked_add(1)
            .ok_or("Movie sample index overflow")?;
        budget.check(
            (target as u64)
                .saturating_mul(std::mem::size_of::<MovieSample>() as u64)
                .saturating_mul(2),
            "movie sample index",
        )?;
        v.try_reserve_exact(1)
            .map_err(|_| "Movie sample index allocation failed")?;
    }
    v.push(s);
    Ok(())
}
fn movie_table_bound(moov: &[u8]) -> R<u64> {
    let mut entries = 0u64;
    for (k, s, e) in movie_boxes(moov)? {
        if &k != b"trak" {
            continue;
        }
        let Some(mdia) = movie_find(&moov[s..e], b"mdia")? else {
            continue;
        };
        let Some(minf) = movie_find(mdia, b"minf")? else {
            continue;
        };
        let Some(stbl) = movie_find(minf, b"stbl")? else {
            continue;
        };
        let mut sample_count = 0;
        if let Some(stsz) = movie_find(stbl, b"stsz")? {
            let count = u64::from(movie_u32(stsz, 8)?);
            sample_count = count;
            if movie_u32(stsz, 4)? == 0
                && count.saturating_mul(4) > stsz.len().saturating_sub(12) as u64
            {
                return Err("Truncated movie sample sizes".into());
            }
            entries = entries.checked_add(count).ok_or("Movie table overflow")?;
        }
        if let Some(ctts) = movie_find(stbl, b"ctts")? {
            let runs = movie_u32(ctts, 4)? as usize;
            if runs > ctts.len().saturating_sub(8) / 8 {
                return Err("Truncated composition table".into());
            }
            let mut covered = 0u64;
            for run in 0..runs {
                covered = covered
                    .checked_add(u64::from(movie_u32(ctts, 8 + run * 8)?))
                    .ok_or("Composition count overflow")?;
                if covered > sample_count {
                    return Err("Composition table exceeds movie sample count".into());
                }
            }
            entries = entries.checked_add(covered).ok_or("Movie table overflow")?;
        }
        if let Some(stts) = movie_find(stbl, b"stts")? {
            let count = movie_u32(stts, 4)? as usize;
            if count.saturating_mul(8) > stts.len().saturating_sub(8) {
                return Err("Truncated movie timing table".into());
            }
            for i in 0..count {
                entries = entries
                    .checked_add(u64::from(movie_u32(stts, 8 + i * 8)?))
                    .ok_or("Movie table overflow")?;
            }
        }
    }
    entries
        .checked_mul(160)
        .and_then(|n| n.checked_add((moov.len() as u64).saturating_mul(4)))
        .ok_or("Movie table overflow".into())
}
fn movie_track_id(moov: &[u8], video_ordinal: usize) -> R<u32> {
    let mut ordinal = 0;
    for (kind, s, e) in movie_boxes(moov)? {
        if &kind != b"trak" {
            continue;
        }
        let trak = &moov[s..e];
        let mdia = movie_find(trak, b"mdia")?.ok_or("Movie track lacks media")?;
        let hdlr = movie_find(mdia, b"hdlr")?.ok_or("Movie track lacks handler")?;
        if hdlr.get(8..12) == Some(b"vide") {
            if ordinal == video_ordinal {
                let tkhd = movie_find(trak, b"tkhd")?.ok_or("Movie track lacks header")?;
                return movie_u32(tkhd, if tkhd.first() == Some(&1) { 20 } else { 12 });
            }
            ordinal += 1;
        }
    }
    Err("Movie video track ID absent".into())
}
fn movie_fragments(
    file: &mut std::fs::File,
    len: u64,
    top: &[MovieBox],
    track_id: u32,
    default_duration: u32,
    default_size: u32,
    samples: &mut Vec<MovieSample>,
    budget: &BudgetGuard,
) -> R<()> {
    for (bi, b) in top.iter().enumerate() {
        if &b.kind != b"moof" {
            continue;
        }
        check_cancelled()?;
        let body_bytes = b.end - b.body;
        budget.check(
            body_bytes
                .saturating_mul(9)
                .saturating_add((samples.capacity() * std::mem::size_of::<MovieSample>()) as u64),
            "movie fragment metadata",
        )?;
        let body = movie_body(file, *b, budget, "movie fragment header")?;
        let fragment_budget = budget.with_reserved(
            body.capacity() as u64 + body_bytes.saturating_mul(8),
            "movie fragment metadata",
        )?;
        for (kind, s, e) in movie_boxes(&body)? {
            if &kind != b"traf" {
                continue;
            }
            let traf = &body[s..e];
            let Some(tfhd) = movie_find(traf, b"tfhd")? else {
                continue;
            };
            if movie_u32(tfhd, 4)? != track_id {
                continue;
            }
            let flags = movie_u32(tfhd, 0)? & 0x00ff_ffff;
            let mut at = 8;
            let base = if flags & 1 != 0 {
                let x = movie_u64(tfhd, at)?;
                at += 8;
                x
            } else {
                b.start
            };
            if flags & 2 != 0 {
                at += 4;
            }
            let duration = if flags & 8 != 0 {
                let x = movie_u32(tfhd, at)?;
                at += 4;
                x
            } else {
                default_duration
            };
            let size_default = if flags & 16 != 0 {
                let x = movie_u32(tfhd, at)?;
                at += 4;
                x
            } else {
                default_size
            };
            let _ = at;
            let tfdt = movie_find(traf, b"tfdt")?;
            let mut tick = if let Some(t) = tfdt {
                if t.first() == Some(&1) {
                    movie_u64(t, 4)?
                } else {
                    u64::from(movie_u32(t, 4)?)
                }
            } else {
                samples
                    .last()
                    .map_or(0, |s| s.decode_tick.saturating_add(u64::from(s.duration)))
            };
            let mut cursor = if flags & 0x020000 != 0 { b.end } else { base };
            for (k, ts, te) in movie_boxes(traf)? {
                if &k != b"trun" {
                    continue;
                }
                let trun = &traf[ts..te];
                let vers = trun[0];
                let f = movie_u32(trun, 0)? & 0x00ff_ffff;
                let count = movie_u32(trun, 4)? as usize;
                let mut p = 8;
                if f & 1 != 0 {
                    let delta = movie_u32(trun, p)? as i32;
                    p += 4;
                    cursor = base
                        .checked_add_signed(i64::from(delta))
                        .ok_or("Fragment data offset overflow")?;
                }
                if f & 4 != 0 {
                    p += 4;
                }
                for _ in 0..count {
                    check_cancelled()?;
                    let d = if f & 0x100 != 0 {
                        let x = movie_u32(trun, p)?;
                        p += 4;
                        x
                    } else {
                        duration
                    };
                    let z = if f & 0x200 != 0 {
                        let x = movie_u32(trun, p)?;
                        p += 4;
                        x
                    } else {
                        size_default
                    };
                    if f & 0x400 != 0 {
                        p += 4;
                    }
                    let c = if f & 0x800 != 0 {
                        let x = movie_u32(trun, p)?;
                        p += 4;
                        if vers == 0 {
                            i32::try_from(x).map_err(|_| "Composition offset overflow")?
                        } else {
                            x as i32
                        }
                    } else {
                        0
                    };
                    if d == 0 || z == 0 || p > trun.len() {
                        return Err("Invalid fragment sample".into());
                    }
                    let end = cursor
                        .checked_add(u64::from(z))
                        .ok_or("Fragment sample overflow")?;
                    if end > len
                        || !top
                            .iter()
                            .skip(bi + 1)
                            .any(|m| &m.kind == b"mdat" && cursor >= m.body && end <= m.end)
                    {
                        return Err("Fragment sample outside media data".into());
                    }
                    movie_index_push(
                        samples,
                        MovieSample {
                            offset: cursor,
                            size: z,
                            duration: d,
                            composition: i64::from(c),
                            decode_tick: tick,
                        },
                        &fragment_budget,
                    )?;
                    cursor = end;
                    tick = tick
                        .checked_add(u64::from(d))
                        .ok_or("Movie clock overflow")?;
                }
            }
        }
    }
    Ok(())
}

fn load_movie(path: &Path, budget: &BudgetGuard) -> R<LoadedInput> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut top = Vec::new();
    let mut pos = 0;
    while pos < len {
        check_cancelled()?;
        let b = movie_top(&mut file, len, pos)?;
        if top.len() == top.capacity() {
            let n = (top.len() as u64 + 1)
                .saturating_mul(std::mem::size_of::<MovieBox>() as u64)
                .saturating_mul(2);
            budget.check(n, "movie box index")?;
            top.try_reserve_exact(1)
                .map_err(|_| "Movie box index allocation failed")?;
        }
        top.push(b);
        pos = b.end;
    }
    let moov_box = *top
        .iter()
        .find(|b| &b.kind == b"moov")
        .ok_or("Movie header absent")?;
    let top_bytes = (top.capacity() * std::mem::size_of::<MovieBox>()) as u64;
    let moov_budget = budget.with_reserved(top_bytes, "movie box index")?;
    let moov = movie_body(&mut file, moov_box, &moov_budget, "movie header")?;
    let moov_bytes = moov.capacity() as u64;
    moov_budget.check(
        moov_bytes.saturating_mul(9),
        "movie header and box traversal",
    )?;
    // The shared parser expands compressed tables for every track. Admit a
    // conservative expansion bound from the media length before calling it.
    let parser_bound = movie_table_bound(&moov)?;
    let header_budget = moov_budget.with_reserved(
        moov_bytes.saturating_mul(9),
        "movie header and box traversal",
    )?;
    header_budget.check(parser_bound, "movie track tables")?;
    let tracks = crate::media_pipeline::mp4::tracks_from_header(&moov)?;
    let video_ordinal = tracks
        .iter()
        .position(|t| t.is_video())
        .ok_or("Movie has no video track")?;
    let track = &tracks[video_ordinal];
    if !matches!(
        track.codec.as_str(),
        "avc1"
            | "avc3"
            | "hvc1"
            | "hev1"
            | "vp08"
            | "av01"
            | "apcn"
            | "apch"
            | "apcs"
            | "apco"
            | "ap4h"
            | "ap4x"
    ) {
        return Err(format!("Video codec {} is not decodable", track.codec));
    }
    if track.timescale == 0 {
        return Err("Movie picture clock is zero".into());
    }
    let id = movie_track_id(&moov, 0)?;
    let trex = if let Some(mvex) = movie_find(&moov, b"mvex")? {
        movie_boxes(mvex)?.into_iter().find_map(|(k, s, e)| {
            (&k == b"trex" && movie_u32(&mvex[s..e], 4).ok() == Some(id)).then_some(&mvex[s..e])
        })
    } else {
        None
    };
    let fragment_duration = trex
        .filter(|t| movie_u32(t, 4).ok() == Some(id))
        .and_then(|t| movie_u32(t, 12).ok())
        .unwrap_or(track.sample_delta);
    let fragment_size = trex
        .filter(|t| movie_u32(t, 4).ok() == Some(id))
        .and_then(|t| movie_u32(t, 16).ok())
        .unwrap_or(0);
    let mut samples = Vec::new();
    let mut tick = 0u64;
    if track.sizes.len() != track.offsets.len() || track.sizes.len() != track.sample_durations.len()
    {
        return Err("Movie sample tables disagree".into());
    }
    for i in 0..track.sizes.len() {
        check_cancelled()?;
        let d = track.sample_durations[i];
        if d == 0 {
            return Err("Movie sample duration is zero".into());
        }
        movie_index_push(
            &mut samples,
            MovieSample {
                offset: track.offsets[i],
                size: track.sizes[i],
                duration: d,
                composition: track.composition_offsets.get(i).copied().unwrap_or(0),
                decode_tick: tick,
            },
            &header_budget.with_reserved(parser_bound, "movie track tables")?,
        )?;
        tick = tick
            .checked_add(u64::from(d))
            .ok_or("Movie clock overflow")?;
    }
    let index_budget = header_budget.with_reserved(
        parser_bound
            .saturating_add((samples.capacity() * std::mem::size_of::<MovieSample>()) as u64),
        "movie track and sample tables",
    )?;
    movie_fragments(
        &mut file,
        len,
        &top,
        id,
        fragment_duration,
        fragment_size,
        &mut samples,
        &index_budget,
    )?;
    if samples.is_empty() {
        return Err("Movie contains no decodable pictures".into());
    }
    let w = track.width as usize;
    let h = track.height as usize;
    let frame_bytes = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Movie dimensions overflow")?;
    let total_ticks = samples
        .iter()
        .try_fold(0u64, |sum, s| sum.checked_add(u64::from(s.duration)))
        .ok_or("Movie duration overflow")?;
    let count = u64::try_from(samples.len()).map_err(|_| "Movie sample count overflow")?;
    let numerator = u64::from(track.timescale)
        .checked_mul(count)
        .ok_or("Movie cadence overflow")?;
    let mut a = numerator;
    let mut b = total_ticks;
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    let divisor = a.max(1);
    let fps = (
        u32::try_from(numerator / divisor).map_err(|_| "Movie cadence exceeds supported range")?,
        u32::try_from(total_ticks / divisor)
            .map_err(|_| "Movie cadence exceeds supported range")?,
    );
    let is_prores = matches!(
        track.codec.as_str(),
        "apcn" | "apch" | "apcs" | "apco" | "ap4h" | "ap4x"
    );
    let is_av1 = track.codec == "av01";
    let is_vp8 = track.codec == "vp08";
    let container_color = VideoColorSpec {
        primaries: track.color_primaries,
        transfer: track.transfer_characteristics,
        matrix: track.matrix_coefficients,
        full_range: track.full_range,
    };
    let mut out: Option<LoadedInput> = None;
    let index_bytes = (samples.capacity() * std::mem::size_of::<MovieSample>()) as u64;
    let base = budget.with_reserved(
        parser_bound
            .saturating_add(index_bytes)
            .saturating_add(moov_bytes)
            .saturating_add(top_bytes),
        "movie metadata",
    )?;
    let mut decoder = if is_prores {
        VideoDecoder::prores(container_color)
    } else if is_vp8 {
        VideoDecoder::vp8(container_color)
    } else if is_av1 {
        VideoDecoder::av1(&track.avcc_record, container_color, &base)?
    } else {
        VideoDecoder::new(
            matches!(track.codec.as_str(), "hvc1" | "hev1"),
            &track.avcc_record,
            container_color,
            &base,
        )?
    };
    let mut sample = Vec::new();
    let mut times = Vec::new();
    base.check(
        (samples.len() * std::mem::size_of::<(u64, usize)>()) as u64,
        "movie presentation index",
    )?;
    times
        .try_reserve_exact(samples.len())
        .map_err(|_| "Movie presentation index allocation failed")?;
    let min_tick = samples
        .iter()
        .map(|s| i128::from(s.decode_tick) + i128::from(s.composition))
        .min()
        .unwrap_or(0);
    let mut end_tick = 0u128;
    for (i, s) in samples.iter().enumerate() {
        check_cancelled()?;
        let present = i128::from(s.decode_tick) + i128::from(s.composition) - min_tick;
        end_tick = end_tick.max(present as u128 + u128::from(s.duration));
        let ns = u64::try_from(
            (present as u128)
                .checked_mul(1_000_000_000)
                .ok_or("Movie presentation clock overflow")?
                / u128::from(track.timescale),
        )
        .map_err(|_| "Movie presentation clock overflow")?;
        times.push((ns, i));
    }
    let hevc = matches!(track.codec.as_str(), "hvc1" | "hev1");
    let display_order_decoder = hevc || is_av1;
    let ordered = times.windows(2).all(|w| w[0] <= w[1]);
    if display_order_decoder {
        times.sort_unstable_by_key(|x| *x);
    }
    let mut emitted = 0usize;
    for s in &samples {
        check_cancelled()?;
        let n = s.size as usize;
        let live = base.with_reserved(times.capacity() as u64 * 16, "movie timing")?;
        let anticipated = (sample.capacity().max(n) as u64).saturating_mul(2);
        live.check(
            decoder.resident_bytes().saturating_add(anticipated),
            "movie sample and decoder",
        )?;
        if sample.capacity() < n {
            sample
                .try_reserve_exact(n - sample.len())
                .map_err(|_| "Movie sample allocation failed")?;
        }
        sample.resize(n, 0);
        file.seek(MovieSeekFrom::Start(s.offset))
            .map_err(|e| e.to_string())?;
        file.read_exact(&mut sample).map_err(|e| e.to_string())?;
        let push_budget = live.with_reserved(sample.capacity() as u64, "movie sample")?;
        decoder.push(&sample, &push_budget, |pic, b| {
            if pic.width != w || pic.height != h || pic.rgb24.len() != frame_bytes {
                return Err("Movie picture dimensions differ from track".into());
            }
            let stamp = times
                .get(emitted)
                .ok_or("Movie decoder emitted excess pictures")?
                .0;
            emitted += 1;
            video_output_picture(&mut out, path, pic, fps, Some(stamp), b)
        })?;
    }
    let flush_budget = base.with_reserved(
        sample.capacity() as u64 + times.capacity() as u64 * 16,
        "movie decoder flush",
    )?;
    flush_budget.check(decoder.resident_bytes(), "movie decoder flush")?;
    decoder.flush(&flush_budget, |pic, b| {
        if pic.width != w || pic.height != h || pic.rgb24.len() != frame_bytes {
            return Err("Movie picture dimensions differ from track".into());
        }
        let stamp = times
            .get(emitted)
            .ok_or("Movie decoder emitted excess pictures")?
            .0;
        emitted += 1;
        video_output_picture(&mut out, path, pic, fps, Some(stamp), b)
    })?;
    let mut out = out.ok_or("Movie decoder returned an incomplete picture sequence")?;
    if out.meta.frames != samples.len() {
        return Err("Movie decoder returned an incomplete picture sequence".into());
    }
    // AVC emits decode order. HEVC and AV1 emit display order.
    if !display_order_decoder && !ordered {
        drop(decoder);
        times.sort_unstable_by_key(|x| *x);
        flush_budget.check(frame_bytes as u64, "movie presentation reorder")?;
        out.order_pictures(&times, &flush_budget)?;
    }
    out.meta.presentation_end_ns = Some(
        u64::try_from(end_tick * 1_000_000_000 / u128::from(track.timescale))
            .map_err(|_| "Movie end time overflow")?,
    );
    Ok(out)
}

#[cfg(test)]
mod movie_tests {
    use super::*;
    fn bx(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
        v.extend_from_slice(kind);
        v.extend_from_slice(body);
        v
    }
    #[test]
    fn malformed_boxes_refuse_without_index_growth() {
        assert!(movie_boxes(&[0, 0, 0, 7, b'm', b'o', b'o', b'f']).is_err());
        assert!(movie_boxes(&[0, 0, 0, 1, b'm', b'o', b'o', b'f']).is_err());
        assert!(movie_boxes(&[0, 0, 0, 16, b'm', b'o', b'o', b'f']).is_err());
    }
    #[test]
    fn variable_duration_last_sample_sets_the_overlap_end() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("comparison-clock");
        let path = dir.path.join("duration.mp4");
        let mut opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            32,
            32,
            (25, 1),
            VIDEO_BITRATE_KBPS,
            None,
        );
        opts.cfr = false;
        let mut writer = ContainerMediaSink::create(&path, opts).unwrap();
        let picture = [160; 32 * 32 * 4];
        writer.push_bgra_vfr(&picture, 0, 20_000).unwrap();
        writer.push_bgra_vfr(&picture, 20_000, 100_000).unwrap();
        writer.finish().unwrap();
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 32_000_000);
        let input = load_movie(&path, &budget).unwrap();
        assert_eq!(input.time(1).unwrap(), 20_000_000);
        assert_eq!(input.end().unwrap(), 120_000_000);
        let mut other = LoadedInput::video(&path, 1, 1, (25, 1)).unwrap();
        for _ in 0..3 {
            other.push_picture(&[1, 2, 3], &budget).unwrap();
        }
        let pair = Sources {
            a: input,
            b: other,
            reverse: false,
            timed: true,
            count: 2,
            mismatch: true,
            dimension_mismatch: true,
            timing_mismatch: true,
        };
        assert_eq!(
            pair.reference_interval(1).unwrap(),
            (20_000_000, 100_000_000)
        );
    }
    #[test]
    fn composition_runs_cannot_expand_past_the_declared_samples() {
        let mut stsz = vec![0; 12];
        stsz[7] = 4;
        stsz[11] = 1;
        let mut ctts = vec![0; 16];
        ctts[7] = 1;
        ctts[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
        let table = bx(b"stbl", &[bx(b"stsz", &stsz), bx(b"ctts", &ctts)].concat());
        let moov = bx(b"trak", &bx(b"mdia", &bx(b"minf", &table)));
        assert!(movie_table_bound(&moov)
            .unwrap_err()
            .contains("Composition table"));
    }
    #[test]
    fn fragment_sample_offset_and_presentation_clock() {
        let mut tfhd = vec![0, 2, 0, 24];
        tfhd.extend_from_slice(&7u32.to_be_bytes());
        tfhd.extend_from_slice(&40u32.to_be_bytes());
        tfhd.extend_from_slice(&4u32.to_be_bytes());
        let mut tfdt = vec![1, 0, 0, 0];
        tfdt.extend_from_slice(&100u64.to_be_bytes());
        let mut trun = vec![1, 0, 8, 1];
        trun.extend_from_slice(&2u32.to_be_bytes());
        trun.extend_from_slice(&0i32.to_be_bytes());
        trun.extend_from_slice(&(-10i32).to_be_bytes());
        trun.extend_from_slice(&(5i32).to_be_bytes());
        let traf = bx(
            b"traf",
            &[bx(b"tfhd", &tfhd), bx(b"tfdt", &tfdt), bx(b"trun", &trun)].concat(),
        );
        let mut moof = bx(b"moof", &traf);
        let data_offset = (moof.len() + 8) as i32;
        let at = moof.windows(4).position(|x| x == b"trun").unwrap() + 12;
        moof[at..at + 4].copy_from_slice(&data_offset.to_be_bytes());
        let mdat = bx(b"mdat", &[1u8; 8]);
        let path = std::env::temp_dir().join(format!("movie-fragment-{}", std::process::id()));
        std::fs::write(&path, [moof, mdat].concat()).unwrap();
        let mut f = std::fs::File::open(&path).unwrap();
        let len = f.metadata().unwrap().len();
        let a = movie_top(&mut f, len, 0).unwrap();
        let b = movie_top(&mut f, len, a.end).unwrap();
        let mut samples = Vec::new();
        let budget = BudgetGuard::with_ceiling(ResourceMode::Performance, 1_000_000);
        movie_fragments(&mut f, len, &[a, b], 7, 0, 0, &mut samples, &budget).unwrap();
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].offset, b.body);
        assert_eq!(samples[0].decode_tick, 100);
        assert_eq!(samples[1].decode_tick, 140);
        assert_eq!(samples[0].composition, -10);
        assert_eq!(samples[1].composition, 5);
        std::fs::remove_file(path).unwrap();
    }
}
