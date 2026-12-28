/// Decode the pictures of a source and hand them out one at a time.
///
/// The pictures are scaled to fit a 640 by 360 frame, which is the shape the
/// preview surface expects. The callback is given the picture, the size the
/// picture carries and the time it appears at, and returns false to stop the
/// preview. The size travels with the picture because a picture that keeps a
/// ratio other than the frame's is smaller than the frame, and a surface that
/// does not know the size would read past the end of the picture.
pub fn preview_stream(
    source: &Path,
    frame: impl FnMut(Vec<u32>, (u32, u32), i64) -> bool,
) -> R<()> {
    preview_stream_from(source, 0, frame)
}

pub fn preview_stream_from(
    source: &Path,
    start_ms: u64,
    mut frame: impl FnMut(Vec<u32>, (u32, u32), i64) -> bool,
) -> R<()> {
    if matches!(source::detect(source)?, SourceKind::Mp4) {
        let tracks = mp4::read_tracks(source)?;
        let video = tracks
            .iter()
            .find(|t| t.is_video() && matches!(t.codec.as_str(), "avc1" | "avc3" | "av01"))
            .ok_or("Preview requires an AVC or AV1 picture track")?;
        if video.sizes.is_empty() || video.timescale == 0 || video.sample_delta == 0 {
            return Err("The movie has no timed pictures".into());
        }
        let mut file = std::fs::File::open(source).map_err(|e| e.to_string())?;
        let topology = active_topology(crate::overrides::accelerators_enabled());
        let timeline = video.presentation_timeline()?;
        let time = |pts: u64| u128::from(pts) * 1000 / u128::from(video.timescale);
        let first = timeline
            .samples
            .partition_point(|sample| time(sample.pts) <= u128::from(start_ms))
            .saturating_sub(1);
        let mut present = |index: usize, picture: h264::DecodedYuvFrame| -> R<bool> {
            if index < first {
                return Ok(true);
            }
            let (w, h) = fit(picture.width, picture.height);
            let (y, u, v) = if (w, h) == (picture.width, picture.height) {
                (picture.y, picture.u, picture.v)
            } else {
                scale::upscale_yuv420p(
                    &topology,
                    &picture.y,
                    &picture.u,
                    &picture.v,
                    picture.width,
                    picture.height,
                    w,
                    h,
                )
            };
            let sample = timeline.samples.get(index).ok_or("Missing picture time")?;
            let ms = i64::try_from(time(sample.pts))
                .map_err(|_| "Picture time exceeds the preview clock")?;
            Ok(frame(to_rgba(&y, &u, &v, w, h), (w as u32, h as u32), ms))
        };
        if matches!(video.codec.as_str(), "avc1" | "avc3") {
            let key = video
                .sync_samples
                .iter()
                .filter_map(|s| s.checked_sub(1))
                .map(|i| i as usize)
                .filter(|&i| i <= first)
                .max()
                .unwrap_or(0);
            analysis::stream_ordered_avc_frames_from(&mut file, video, key, &mut present)?;
        } else {
            analysis::stream_ordered_video_frames(&mut file, video, &mut present)?;
        }
        return Ok(());
    }
    let (num, den) = source::probe(source)?.fps;
    let topology = active_topology(crate::overrides::accelerators_enabled());
    let mut reader = Mpeg2Reader::new();
    let mut index = 0i64;
    let mut drain = |reader: &mut Mpeg2Reader| -> R<bool> {
        loop {
            let pictures = reader.next_pictures()?;
            if pictures.is_empty() {
                return Ok(true);
            }
            for picture in pictures {
                let at = index * 1000 * i64::from(den.max(1)) / i64::from(num.max(1));
                index += 1;
                if at < start_ms as i64 {
                    continue;
                }
                let (dw, dh) = fit(picture.width, picture.height);
                let (y, u, v) = if dw == picture.width && dh == picture.height {
                    (picture.y, picture.cb, picture.cr)
                } else {
                    scale::upscale_yuv420p(
                        &topology,
                        &picture.y,
                        &picture.cb,
                        &picture.cr,
                        picture.width,
                        picture.height,
                        dw,
                        dh,
                    )
                };
                let pixels = to_rgba(&y, &u, &v, dw, dh);
                if !frame(pixels, (dw as u32, dh as u32), at) {
                    return Ok(false);
                }
            }
        }
    };
    match source::detect(source)? {
        SourceKind::ProgramStream => {
            let mut demuxer = PsDemuxer::open(source)?;
            while let Some(chunk) = demuxer.next_chunk()? {
                if chunk.kind == EsKind::Video {
                    reader.push(&chunk.data);
                    if !drain(&mut reader)? {
                        return Ok(());
                    }
                }
            }
        }
        SourceKind::Mpeg2Elementary => {
            use std::io::BufRead;
            let mut file =
                std::io::BufReader::new(std::fs::File::open(source).map_err(|e| e.to_string())?);
            loop {
                let bytes = file.fill_buf().map_err(|e| e.to_string())?;
                if bytes.is_empty() {
                    break;
                }
                reader.push(bytes);
                let n = bytes.len();
                file.consume(n);
                if !drain(&mut reader)? {
                    return Ok(());
                }
            }
        }
        _ => return Err("The source needs indexed playback".into()),
    }
    reader.finish();
    drain(&mut reader)?;
    Ok(())
}
