// Legacy picture readers share the comparison spool and its operation budget.

fn legacy_time(index: usize, fps: (u32, u32)) -> R<u64> {
    if fps.0 == 0 || fps.1 == 0 {
        return Err("Legacy frame rate is zero".into());
    }
    let value = (index as u128)
        .checked_mul(fps.1 as u128)
        .and_then(|v| v.checked_mul(1_000_000_000))
        .ok_or("Legacy presentation time overflow")?
        / fps.0 as u128;
    u64::try_from(value).map_err(|_| "Legacy presentation time overflow".into())
}

fn decode_dv_picture(frame: &[u8], budget: &BudgetGuard) -> R<(usize, usize, Vec<u8>)> {
    let length = 720u64 * 576 * 3;
    budget.check(length.saturating_mul(5), "DV picture planes")?;
    let (width, height, _, rgb) = crate::legacy_footage::dv::decode_picture(frame)?;
    Ok((width, height, rgb))
}

fn load_legacy_video(
    path: &Path,
    kind: crate::media_pipeline::source::SourceKind,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    use crate::media_pipeline::legacy::Legacy;
    use crate::media_pipeline::source::SourceKind;
    match kind {
        SourceKind::Legacy(Legacy::Dv) => {
            let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let length = file.metadata().map_err(|e| e.to_string())?.len();
            let mut prefix = [0u8; 80];
            std::io::Read::read_exact(&mut file, &mut prefix).map_err(|e| e.to_string())?;
            let frame_size = crate::legacy_footage::dv::frame_size(&prefix)?;
            if length == 0 || length % frame_size as u64 != 0 {
                return Err("DV input ends with a partial frame".into());
            }
            let fps = if frame_size == 144_000 {
                (25, 1)
            } else {
                (30_000, 1_001)
            };
            let mut output = LoadedInput::video(
                path,
                720,
                if frame_size == 144_000 { 576 } else { 480 },
                fps,
            )?;
            let frame_budget = budget.with_reserved(frame_size as u64, "DV frame packet")?;
            let mut packet = Vec::new();
            packet
                .try_reserve_exact(frame_size)
                .map_err(|_| "DV frame allocation failed")?;
            packet.resize(frame_size, 0);
            packet[..80].copy_from_slice(&prefix);
            std::io::Read::read_exact(&mut file, &mut packet[80..]).map_err(|e| e.to_string())?;
            let mut index = 0usize;
            loop {
                check_cancelled()?;
                let (_, _, rgb) = decode_dv_picture(&packet, &frame_budget)?;
                output.push_timed_picture(&rgb, legacy_time(index, fps)?, &frame_budget)?;
                index += 1;
                if index as u64 == length / frame_size as u64 {
                    break;
                }
                std::io::Read::read_exact(&mut file, &mut packet).map_err(|e| e.to_string())?;
            }
            Ok(output)
        }
        SourceKind::Legacy(Legacy::Bink1 | Legacy::Bink2 | Legacy::Smacker) => {
            let mut header = [0u8; 28];
            let mut header_file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            std::io::Read::read_exact(&mut header_file, &mut header).map_err(|e| e.to_string())?;
            let (width_at, height_at) = if matches!(kind, SourceKind::Legacy(Legacy::Smacker)) {
                (4, 8)
            } else {
                (20, 24)
            };
            let width = u32::from_le_bytes(
                header[width_at..width_at + 4]
                    .try_into()
                    .map_err(|_| "Legacy width missing")?,
            );
            let height = u32::from_le_bytes(
                header[height_at..height_at + 4]
                    .try_into()
                    .map_err(|_| "Legacy height missing")?,
            );
            if width == 0 || height == 0 {
                return Err("Legacy picture dimensions are invalid".into());
            }
            let picture_bytes = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|n| n.checked_mul(3))
                .ok_or("Legacy picture dimensions overflow")?;
            let index_bytes = if matches!(kind, SourceKind::Legacy(Legacy::Smacker)) {
                0
            } else {
                u64::from(u32::from_le_bytes(
                    header[8..12]
                        .try_into()
                        .map_err(|_| "Bink frame count missing")?,
                ))
                .saturating_mul((std::mem::size_of::<usize>() * 8) as u64)
            };
            let working_bytes = picture_bytes.saturating_mul(6).saturating_add(index_bytes);
            budget.check(working_bytes, "legacy decoder picture planes and index")?;
            let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let file_len = file.metadata().map_err(|e| e.to_string())?.len();
            let base_budget = *budget;
            let mut output: Option<LoadedInput> = None;
            let mut emit = |width: usize,
                            height: usize,
                            fps: (u32, u32),
                            index: usize,
                            rgb: &[u8],
                            resident: usize|
             -> R<()> {
                check_cancelled()?;
                let picture_budget = base_budget.with_reserved(
                    (rgb.len() as u64)
                        .saturating_mul(5)
                        .saturating_add(resident as u64),
                    "legacy decoder picture planes",
                )?;
                if output.is_none() {
                    output = Some(LoadedInput::video(path, width, height, fps)?);
                }
                output
                    .as_mut()
                    .ok_or("Legacy spool is missing")?
                    .push_timed_picture(rgb, legacy_time(index, fps)?, &picture_budget)
            };
            match kind {
                SourceKind::Legacy(Legacy::Smacker) => crate::legacy_footage::smacker::stream_file(
                    &mut file,
                    file_len,
                    |header, packet| {
                        budget.check(
                            working_bytes
                                .saturating_add((header as u64).saturating_mul(64))
                                .saturating_add(packet as u64),
                            "Smacker packet and decoder",
                        )
                    },
                    check_cancelled,
                    &mut emit,
                )?,
                _ => crate::legacy_footage::bink::stream_file(
                    &mut file,
                    file_len,
                    |header, index, packet| {
                        budget.check(
                            working_bytes
                                .saturating_add(header as u64)
                                .saturating_add(index as u64)
                                .saturating_add(packet as u64),
                            "Bink packet and decoder",
                        )
                    },
                    check_cancelled,
                    &mut emit,
                )?,
            }
            output.ok_or_else(|| "Legacy video has no decodable pictures".into())
        }
        SourceKind::Asf => {
            let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let file_len = file.metadata().map_err(|e| e.to_string())?.len();
            let mut output: Option<LoadedInput> = None;
            let mut mpeg = MpegVideo::new();
            let mut avc: Option<VideoDecoder> = None;
            let mut mpeg_marker = u32::MAX;
            let mut mpeg_times = std::collections::VecDeque::<(u64, usize)>::new();
            let retained = std::cell::Cell::new(0u64);
            let mut codec_seen = None;
            crate::legacy_footage::asf::stream_video_file(
                &mut file,
                file_len,
                |header, packet, assembly| {
                    budget.check(
                        (header as u64)
                            .saturating_mul(2)
                            .saturating_add((packet as u64).saturating_mul(64))
                            .saturating_add(assembly as u64)
                            .saturating_add(retained.get()),
                        "ASF packet assemblies",
                    )
                },
                check_cancelled,
                |codec, width, height, depth, compression, private, timestamp, sample, resident| {
                    check_cancelled()?;
                    let input_budget =
                        budget.with_reserved(resident as u64, "ASF packet and assemblies")?;
                    let time_ns = u64::from(timestamp)
                        .checked_mul(1_000_000)
                        .ok_or("ASF presentation time overflow")?;
                    codec_seen = Some(codec);
                    if matches!(&codec, b"MPG2" | b"MPEG" | b"PIM2") {
                        let mut ordinal = 0usize;
                        for &byte in sample {
                            mpeg_marker = (mpeg_marker << 8) | u32::from(byte);
                            if mpeg_marker == 0x0000_0100 {
                                if mpeg_times.len() == mpeg_times.capacity() {
                                    let additional = mpeg_times.len().max(4);
                                    let next = mpeg_times.len().saturating_add(additional);
                                    let bytes = next
                                        .saturating_add(mpeg_times.len())
                                        .saturating_mul(size_of::<(u64, usize)>());
                                    input_budget.check(
                                        mpeg.resident_bytes().saturating_add(bytes as u64),
                                        "ASF timestamp growth",
                                    )?;
                                    mpeg_times
                                        .try_reserve_exact(additional)
                                        .map_err(|_| "ASF timestamp queue allocation failed")?;
                                }
                                mpeg_times.push_back((time_ns, ordinal));
                                ordinal += 1;
                            }
                        }
                        let queue_bytes =
                            (mpeg_times.capacity() * std::mem::size_of::<(u64, usize)>()) as u64;
                        let live =
                            input_budget.with_reserved(queue_bytes, "ASF picture timestamps")?;
                        mpeg.feed(sample, false, &live, |w, h, fps, rgb, working| {
                            let (base, subframe) = mpeg_times
                                .pop_front()
                                .ok_or("ASF MPEG picture lacks a presentation timestamp")?;
                            let ts = base
                                .checked_add(legacy_time(subframe, fps)?)
                                .ok_or("ASF presentation time overflow")?;
                            if output.is_none() {
                                output = Some(LoadedInput::video(path, w, h, fps)?);
                            }
                            output
                                .as_mut()
                                .ok_or("ASF spool is missing")?
                                .push_timed_picture(rgb, ts, working)
                        })?;
                    } else if matches!(&codec, b"H264" | b"AVC1" | b"avc1") {
                        if avc.is_none() {
                            avc = Some(VideoDecoder::new(
                                false,
                                private,
                                VideoColorSpec::default(),
                                &input_budget,
                            )?);
                        }
                        avc.as_mut().ok_or("ASF AVC decoder is missing")?.push(
                            sample,
                            &input_budget,
                            |pic, working| {
                                video_output_picture(
                                    &mut output,
                                    path,
                                    pic,
                                    (25, 1),
                                    Some(time_ns),
                                    working,
                                )
                            },
                        )?;
                    } else if (codec == *b"DIB " || compression == 0) && matches!(depth, 24 | 32) {
                        let len = width
                            .checked_mul(height)
                            .and_then(|n| n.checked_mul(3))
                            .ok_or("ASF picture size overflow")?;
                        let working = input_budget
                            .with_reserved((len as u64).saturating_mul(2), "ASF bitmap")?;
                        let rgb = crate::legacy_footage::asf::decode_bitmap(
                            sample, width, height, depth,
                        )?;
                        if output.is_none() {
                            output = Some(LoadedInput::video(path, width, height, (25, 1))?);
                        }
                        output
                            .as_mut()
                            .ok_or("ASF spool is missing")?
                            .push_timed_picture(&rgb, time_ns, &working)?;
                    } else {
                        return Err(format!(
                            "Unsupported ASF video codec {}",
                            String::from_utf8_lossy(&codec)
                        ));
                    }
                    let queue = mpeg_times
                        .capacity()
                        .saturating_mul(size_of::<(u64, usize)>())
                        as u64;
                    retained.set(
                        queue
                            .saturating_add(mpeg.resident_bytes())
                            .saturating_add(avc.as_ref().map_or(0, VideoDecoder::resident_bytes)),
                    );
                    Ok(())
                },
            )?;
            if codec_seen.is_some_and(|codec| matches!(&codec, b"MPG2" | b"MPEG" | b"PIM2")) {
                let queue_bytes =
                    (mpeg_times.capacity() * std::mem::size_of::<(u64, usize)>()) as u64;
                let live = budget.with_reserved(queue_bytes, "ASF picture timestamps")?;
                mpeg.feed(&[], true, &live, |w, h, fps, rgb, working| {
                    let (base, subframe) = mpeg_times
                        .pop_front()
                        .ok_or("ASF MPEG picture lacks a presentation timestamp")?;
                    let time = base
                        .checked_add(legacy_time(subframe, fps)?)
                        .ok_or("ASF presentation time overflow")?;
                    if output.is_none() {
                        output = Some(LoadedInput::video(path, w, h, fps)?);
                    }
                    output
                        .as_mut()
                        .ok_or("ASF spool is missing")?
                        .push_timed_picture(rgb, time, working)
                })?;
                if !mpeg_times.is_empty() {
                    return Err("ASF MPEG pictures remain without decoded output".into());
                }
            }
            drop((avc, mpeg, mpeg_times));
            let mut output = output.ok_or("ASF video stream contains no decodable pictures")?;
            output.normalize_presentation_order(budget)?;
            if !codec_seen.is_some_and(|codec| matches!(&codec, b"MPG2" | b"MPEG" | b"PIM2")) {
                let span = output
                    .time(output.meta.frames - 1)?
                    .saturating_sub(output.time(0)?);
                if span > 0 {
                    output.meta.fps = Some(video_rate(output.meta.frames, span)?);
                }
            }
            Ok(output)
        }
        _ => Err("Unsupported legacy comparison source".into()),
    }
}

fn avi_word(bytes: &[u8], at: usize) -> R<u32> {
    let field = bytes.get(at..at + 4).ok_or("Truncated AVI field")?;
    Ok(u32::from_le_bytes(
        field.try_into().map_err(|_| "Truncated AVI field")?,
    ))
}

fn avi_chunk(
    file: &mut VideoFile,
    at: u64,
    end: u64,
    budget: &BudgetGuard,
) -> R<([u8; 4], u64, u64, u64)> {
    let header_end = at.checked_add(8).ok_or("AVI chunk offset overflow")?;
    if header_end > end {
        return Err("Truncated AVI chunk".into());
    }
    let header = video_bytes(file, at, 8, budget)?;
    let tag: [u8; 4] = header[..4]
        .try_into()
        .map_err(|_| "Invalid AVI chunk tag")?;
    let size = u64::from(avi_word(&header, 4)?);
    let body_end = header_end
        .checked_add(size)
        .ok_or("AVI chunk size overflow")?;
    let next = body_end
        .checked_add(size & 1)
        .ok_or("AVI alignment overflow")?;
    if body_end > end || next > end {
        return Err("AVI chunk exceeds its parent".into());
    }
    Ok((tag, header_end, body_end, next))
}

fn avi_movi(
    file: &mut VideoFile,
    start: u64,
    end: u64,
    budget: &BudgetGuard,
    visit: &mut impl FnMut(&mut VideoFile, [u8; 4], u64, u64, &BudgetGuard) -> R<()>,
) -> R<()> {
    let mut at = start;
    while at < end {
        check_cancelled()?;
        let (tag, body, body_end, next) = avi_chunk(file, at, end, budget)?;
        if tag == *b"LIST" {
            if body + 4 > body_end {
                return Err("Truncated AVI nested list".into());
            }
            avi_movi(file, body + 4, body_end, budget, visit)?;
        } else {
            visit(file, tag, body, body_end - body, budget)?;
        }
        at = next;
    }
    Ok(())
}

fn load_avi_video(
    path: &Path,
    file: &mut VideoFile,
    len: u64,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    let riff = video_bytes(file, 0, 12, budget)?;
    if riff.get(..4) != Some(b"RIFF") || riff.get(8..12) != Some(b"AVI ") {
        return Err("Not an AVI file".into());
    }
    let end = 8u64
        .checked_add(u64::from(avi_word(&riff, 4)?))
        .ok_or("AVI RIFF size overflow")?;
    if end > len {
        return Err("Truncated AVI RIFF".into());
    }
    let mut streams: Vec<([u8; 4], [u8; 4], u32, u32, Vec<u8>)> = Vec::new();
    let mut metadata_bytes = 0u64;
    let mut movie = None;
    let mut at = 12u64;
    while at < end {
        check_cancelled()?;
        let (tag, body, body_end, next) = avi_chunk(file, at, end, budget)?;
        if tag == *b"LIST" && body + 4 <= body_end {
            let kind = video_bytes(file, body, 4, budget)?;
            if kind == b"hdrl" {
                let mut child = body + 4;
                while child < body_end {
                    let (child_tag, child_body, child_end, child_next) =
                        avi_chunk(file, child, body_end, budget)?;
                    if child_tag == *b"LIST"
                        && child_body + 4 <= child_end
                        && video_bytes(file, child_body, 4, budget)? == b"strl"
                    {
                        let mut stream = ([0u8; 4], [0u8; 4], 0u32, 0u32, Vec::new());
                        let mut entry = child_body + 4;
                        while entry < child_end {
                            let (entry_tag, entry_body, entry_end, entry_next) =
                                avi_chunk(file, entry, child_end, budget)?;
                            if entry_tag == *b"strh" {
                                let hdr =
                                    video_bytes(file, entry_body, entry_end - entry_body, budget)?;
                                if hdr.len() < 32 {
                                    return Err("Truncated AVI stream header".into());
                                }
                                stream.0.copy_from_slice(&hdr[..4]);
                                stream.1.copy_from_slice(&hdr[4..8]);
                                stream.2 = avi_word(&hdr, 20)?;
                                stream.3 = avi_word(&hdr, 24)?;
                            } else if entry_tag == *b"strf" {
                                let bytes = entry_end - entry_body;
                                let live = budget
                                    .with_reserved(metadata_bytes, "AVI stream descriptions")?;
                                stream.4 = video_bytes(file, entry_body, bytes, &live)?;
                            }
                            entry = entry_next;
                        }
                        let next_metadata = metadata_bytes
                            .saturating_add(stream.4.capacity() as u64)
                            .saturating_add(
                                std::mem::size_of::<([u8; 4], [u8; 4], u32, u32, Vec<u8>)>() as u64,
                            );
                        budget.check(next_metadata, "AVI stream descriptions")?;
                        streams
                            .try_reserve_exact(1)
                            .map_err(|_| "AVI stream index allocation failed")?;
                        metadata_bytes = next_metadata;
                        streams.push(stream);
                    }
                    child = child_next;
                }
            } else if kind == b"movi" {
                movie = Some((body + 4, body_end));
            }
        }
        at = next;
    }
    let budget = &budget.with_reserved(metadata_bytes, "AVI stream descriptions")?;
    let index = streams
        .iter()
        .position(|s| s.0 == *b"vids")
        .ok_or("AVI has no video stream")?;
    let video = &streams[index];
    let mpeg2 = matches!(&video.1, b"MPG2" | b"mpg2" | b"MPEG");
    let dv = matches!(&video.1, b"dvsd" | b"DVSD" | b"dv25" | b"DV25");
    let avc = matches!(&video.1, b"H264" | b"h264" | b"AVC1" | b"avc1");
    if !mpeg2 && !dv && !avc && video.1 != [0; 4] && video.1 != *b"DIB " {
        return Err(format!(
            "Unsupported AVI video codec {}",
            String::from_utf8_lossy(&video.1)
        ));
    }
    if video.2 == 0 || video.3 == 0 {
        return Err("Invalid AVI frame rate".into());
    }
    if video.4.len() < 40 {
        return Err("Truncated AVI bitmap header".into());
    }
    let width = avi_word(&video.4, 4)? as usize;
    let raw_height = avi_word(&video.4, 8)? as i32;
    let height = raw_height.unsigned_abs() as usize;
    let depth = u16::from_le_bytes(
        video.4[14..16]
            .try_into()
            .map_err(|_| "Truncated AVI depth")?,
    );
    if width == 0
        || height == 0
        || (!mpeg2 && !dv && !avc && (!matches!(depth, 24 | 32) || avi_word(&video.4, 16)? != 0))
    {
        return Err("Unsupported AVI bitmap format".into());
    }
    let fps = (video.3, video.2);
    let mut output = None;
    let mut mpeg = MpegVideo::new();
    let config = if avc {
        let config_at = avi_word(&video.4, 0)? as usize;
        video
            .4
            .get(config_at..)
            .ok_or("AVI codec configuration exceeds stream format")?
    } else {
        &[]
    };
    let mut avcc = if avc && config.first() == Some(&1) {
        Some(VideoDecoder::new(
            false,
            config,
            VideoColorSpec::default(),
            budget,
        )?)
    } else {
        None
    };
    let mut annex = if avc && avcc.is_none() {
        Some(AnnexAvc::new())
    } else {
        None
    };
    if let Some(decoder) = annex.as_mut() {
        decoder.feed(path, config, None, budget)?;
    }
    let mut dv_packet = Vec::new();
    let mut dv_frame_size = None;
    let mut picture_index = 0usize;
    let (movie_start, movie_end) = movie.ok_or("AVI has no movie data")?;
    avi_movi(
        file,
        movie_start,
        movie_end,
        budget,
        &mut |file, tag, at, size, budget| {
            let track = std::str::from_utf8(&tag[..2])
                .ok()
                .and_then(|s| s.parse::<usize>().ok());
            if track != Some(index) || !(&tag[2..] == b"dc" || (!dv && &tag[2..] == b"db")) {
                return Ok(());
            }
            let packet = video_bytes(file, at, size, budget)?;
            check_cancelled()?;
            if dv {
                let new_len = dv_packet
                    .len()
                    .checked_add(packet.len())
                    .ok_or("DV packet length overflow")?;
                budget.check(
                    new_len as u64 + 720 * 576 * 3 * 5,
                    "AVI DV packet and picture planes",
                )?;
                dv_packet
                    .try_reserve(packet.len())
                    .map_err(|_| "AVI DV packet allocation failed")?;
                dv_packet.extend_from_slice(&packet);
                if dv_frame_size.is_none() && dv_packet.len() >= 80 {
                    dv_frame_size = Some(crate::legacy_footage::dv::frame_size(&dv_packet[..80])?);
                }
                while dv_frame_size.is_some_and(|n| dv_packet.len() >= n) {
                    let frame_size = dv_frame_size.ok_or("DV frame size missing")?;
                    let live = budget.with_reserved(
                        (dv_packet.capacity() + packet.capacity()) as u64,
                        "AVI DV packets",
                    )?;
                    let (w, h, rgb) = decode_dv_picture(&dv_packet[..frame_size], &live)?;
                    video_output(&mut output, path, w, h, fps)?.push_timed_picture(
                        &rgb,
                        legacy_time(picture_index, fps)?,
                        &live,
                    )?;
                    picture_index += 1;
                    dv_packet.drain(..frame_size);
                }
            } else if mpeg2 {
                mpeg.feed(
                    &packet,
                    false,
                    &budget.with_reserved(packet.capacity() as u64, "AVI MPEG packet")?,
                    |w, h, _, rgb, working| {
                        video_output(&mut output, path, w, h, fps)?.push_timed_picture(
                            rgb,
                            legacy_time(picture_index, fps)?,
                            working,
                        )?;
                        picture_index += 1;
                        Ok(())
                    },
                )?;
            } else if let Some(decoder) = avcc.as_mut() {
                decoder.push(
                    &packet,
                    &budget.with_reserved(packet.capacity() as u64, "AVI AVC packet")?,
                    |pic, working| {
                        video_output_picture(
                            &mut output,
                            path,
                            pic,
                            fps,
                            Some(legacy_time(picture_index, fps)?),
                            working,
                        )?;
                        picture_index += 1;
                        Ok(())
                    },
                )?;
            } else if let Some(decoder) = annex.as_mut() {
                decoder.feed(
                    path,
                    &packet,
                    None,
                    &budget.with_reserved(packet.capacity() as u64, "AVI AVC packet")?,
                )?;
            } else {
                let len = width
                    .checked_mul(height)
                    .and_then(|n| n.checked_mul(3))
                    .ok_or("AVI picture size overflow")?;
                let live = budget.with_reserved(
                    (len as u64).saturating_add(packet.capacity() as u64),
                    "AVI bitmap picture",
                )?;
                let rgb = crate::legacy_footage::frame_rgb::<3>(
                    &packet,
                    width,
                    height,
                    depth,
                    raw_height < 0,
                )?;
                video_output(&mut output, path, width, height, fps)?.push_timed_picture(
                    &rgb,
                    legacy_time(picture_index, fps)?,
                    &live,
                )?;
                picture_index += 1;
            }
            Ok(())
        },
    )?;
    if !dv_packet.is_empty() {
        return Err("AVI DV input ends with a partial frame".into());
    }
    if mpeg2 {
        mpeg.feed(&[], true, budget, |w, h, _, rgb, working| {
            video_output(&mut output, path, w, h, fps)?.push_timed_picture(
                rgb,
                legacy_time(picture_index, fps)?,
                working,
            )?;
            picture_index += 1;
            Ok(())
        })?;
    }
    if let Some(decoder) = annex {
        return decoder.finish(path, fps, budget);
    }
    output.ok_or_else(|| "AVI contains no decodable frames".into())
}
