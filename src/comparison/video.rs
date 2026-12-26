// Comparison reads only the video track. Decoder references stay in memory,
// while decoded pictures go directly to the seekable comparison input.
use crate::legacy_footage::hevc::HevcPictures;
use crate::media_pipeline::h264::BaselineH264Decoder as AvcPictures;
use std::fs::File as VideoFile;

include!("movie.rs");
include!("legacy.rs");

fn video_rgb(w: usize, h: usize, y: &[u8], u: &[u8], v: &[u8], budget: &BudgetGuard) -> R<Vec<u8>> {
    let pixels = w
        .checked_mul(h)
        .ok_or("Video picture dimensions overflow")?;
    if w == 0
        || h == 0
        || w % 2 != 0
        || h % 2 != 0
        || y.len() < pixels
        || u.len() < pixels / 4
        || v.len() < pixels / 4
    {
        return Err("Invalid planar video picture".into());
    }
    let mut rgb = budget.alloc_zeroed(
        pixels.checked_mul(3).ok_or("Video RGB size overflow")?,
        "video RGB picture",
    )?;
    rows_mut(
        &mut rgb,
        w * 3,
        pixels >= PARALLEL_ROW_PIXEL_THRESHOLD,
        |row, line| {
            for (x, dst) in line.chunks_exact_mut(3).enumerate() {
                let chroma = (row / 2) * (w / 2) + x / 2;
                let luma = (i32::from(y[row * w + x]) - 16) * 298 + 128;
                let blue = i32::from(u[chroma]) - 128;
                let red = i32::from(v[chroma]) - 128;
                dst[0] = ((luma + red * 409) >> 8).clamp(0, 255) as u8;
                dst[1] = ((luma - blue * 100 - red * 208) >> 8).clamp(0, 255) as u8;
                dst[2] = ((luma + blue * 516) >> 8).clamp(0, 255) as u8;
            }
        },
    )?;
    Ok(rgb)
}

struct MpegVideo {
    reader: crate::media_pipeline::mpeg2::Mpeg2Reader,
    geometry: Option<crate::media_pipeline::mpeg2::SequenceInfo>,
    retained: u64,
}

impl MpegVideo {
    fn new() -> Self {
        Self {
            reader: crate::media_pipeline::mpeg2::Mpeg2Reader::new(),
            geometry: None,
            retained: 0,
        }
    }

    fn resident_bytes(&self) -> u64 {
        self.retained + self.reader.input_bytes() as u64
    }

    fn feed(
        &mut self,
        chunk: &[u8],
        eof: bool,
        budget: &BudgetGuard,
        mut emit: impl FnMut(usize, usize, (u32, u32), &[u8], &BudgetGuard) -> R<()>,
    ) -> R<()> {
        check_cancelled()?;
        // Include both 13-bit lookup tables and the packet/result headers.
        let base = budget.with_reserved(2 * 8192 * 3 + 4096, "MPEG coefficient tables")?;
        self.reader.try_push(chunk, |n| {
            base.check(self.retained.saturating_add(n as u64), "MPEG input packet")
        })?;
        if eof {
            self.reader.finish();
        }
        loop {
            check_cancelled()?;
            let pictures = self.reader.next_pictures_admitted(|bytes, info| {
                check_cancelled()?;
                base.check(
                    self.retained.saturating_add(bytes as u64),
                    "MPEG coded picture",
                )?;
                if let Some(info) = info {
                    if self
                        .geometry
                        .is_some_and(|old| (old.width, old.height) != (info.width, info.height))
                    {
                        return Err("MPEG picture dimensions change within the source".into());
                    }
                    self.geometry = Some(info);
                    self.retained = (info.width.next_multiple_of(16) as u64)
                        .saturating_mul(info.height.next_multiple_of(32) as u64)
                        .saturating_mul(6);
                }
                Ok(())
            })?;
            if pictures.is_empty() {
                break;
            }
            let info = self.geometry.ok_or("MPEG picture has no sequence clock")?;
            let output_bytes = pictures
                .iter()
                .map(|p| (p.y.capacity() + p.cb.capacity() + p.cr.capacity()) as u64)
                .sum::<u64>();
            let live = base.with_reserved(
                self.resident_bytes().saturating_add(output_bytes),
                "MPEG references and display pictures",
            )?;
            for p in pictures {
                let rgb = video_rgb(p.width, p.height, &p.y, &p.cb, &p.cr, &live)?;
                emit(
                    p.width,
                    p.height,
                    (info.frame_rate_num, info.frame_rate_den),
                    &rgb,
                    &live.with_reserved(rgb.capacity() as u64, "MPEG RGB picture")?,
                )?;
            }
        }
        Ok(())
    }
}

// HEVC parameter arrays include scaling lists, 16 SPS and 64 PPS slots,
// short-term reference sets and tile boundaries. Payload copies are additional.
const HEVC_PARAMETERS: u64 = 1024 * 1024;

enum VideoDecoder {
    Avc(AvcPictures),
    Hevc(HevcPictures),
    ProRes,
}
impl VideoDecoder {
    fn new(hevc: bool, config: &[u8], budget: &BudgetGuard) -> R<Self> {
        check_cancelled()?;
        let config_bytes = (config.len() as u64).saturating_mul(16);
        if hevc {
            budget.check(
                HEVC_PARAMETERS.saturating_add(config_bytes),
                "HEVC configuration",
            )?;
            let mut reader = HevcPictures::new();
            reader.configuration(config)?;
            Ok(Self::Hevc(reader))
        } else {
            budget.check(
                AvcPictures::parameter_bytes().saturating_add(config_bytes),
                "AVC configuration",
            )?;
            Ok(Self::Avc(AvcPictures::from_avcc(config)?))
        }
    }

    fn prores() -> Self {
        Self::ProRes
    }

    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Avc(d) => d.resident_bytes(),
            Self::Hevc(d) => HEVC_PARAMETERS.saturating_add(d.picture_bytes()),
            Self::ProRes => 0,
        }
    }

    fn push(
        &mut self,
        sample: &[u8],
        budget: &BudgetGuard,
        mut emit: impl FnMut(usize, usize, &[u8], &BudgetGuard) -> R<()>,
    ) -> R<()> {
        check_cancelled()?;
        match self {
            Self::Avc(dec) => {
                let (frame, _, _, _) =
                    dec.decode_admitted(sample, false, |n| budget.check(n, "AVC coded picture"))?;
                avc_display(dec, &frame, budget, emit)
            }
            Self::Hevc(dec) => {
                let mut rest = sample;
                let field = dec.length_size();
                if !(1..=4).contains(&field) {
                    return Err("Invalid HEVC sample framing".into());
                }
                while !rest.is_empty() {
                    let size = rest
                        .get(..field)
                        .ok_or("Truncated HEVC NAL size")?
                        .iter()
                        .fold(0usize, |n, b| (n << 8) | usize::from(*b));
                    let nal = rest.get(field..field + size).ok_or("Truncated HEVC NAL")?;
                    hevc_nal(dec, nal, budget, &mut emit)?;
                    rest = &rest[field + size..];
                }
                Ok(())
            }
            Self::ProRes => {
                let decoded = crate::media_pipeline::prores::decode_frame_rgb24(sample)?;
                let live = budget.with_reserved(
                    decoded.rgb24.capacity() as u64,
                    "ProRes decoded RGB picture",
                )?;
                emit(decoded.width, decoded.height, &decoded.rgb24, &live)
            }
        }
    }

    fn flush(
        &mut self,
        budget: &BudgetGuard,
        mut emit: impl FnMut(usize, usize, &[u8], &BudgetGuard) -> R<()>,
    ) -> R<()> {
        check_cancelled()?;
        if let Self::Hevc(reader) = self {
            let live = budget.with_reserved(
                HEVC_PARAMETERS.saturating_add(reader.picture_bytes()),
                "HEVC display queue",
            )?;
            reader.finish(|w, h, rgb| emit(w, h, rgb, &live))?;
        }
        Ok(())
    }
}

fn hevc_nal(
    dec: &mut HevcPictures,
    nal: &[u8],
    budget: &BudgetGuard,
    mut emit: impl FnMut(usize, usize, &[u8], &BudgetGuard) -> R<()>,
) -> R<()> {
    check_cancelled()?;
    // The unescaped slice and its byte-position map coexist with the NAL.
    let bytes = (nal.len() as u64).saturating_mul((2 + 2 * std::mem::size_of::<usize>()) as u64);
    let live = budget.with_reserved(
        HEVC_PARAMETERS
            .saturating_add(dec.picture_bytes())
            .saturating_add(bytes),
        "HEVC coded picture",
    )?;
    dec.nal(nal, |w, h, rgb| emit(w, h, rgb, &live))
}

fn avc_display(
    dec: &AvcPictures,
    frame: &crate::media_pipeline::h264::DecodedYuvFrame,
    budget: &BudgetGuard,
    mut emit: impl FnMut(usize, usize, &[u8], &BudgetGuard) -> R<()>,
) -> R<()> {
    let planes = frame.y.capacity() + frame.u.capacity() + frame.v.capacity();
    let live = budget.with_reserved(
        dec.resident_bytes().saturating_add(planes as u64),
        "AVC reference pictures",
    )?;
    let rgb = video_rgb(
        frame.width,
        frame.height,
        &frame.y,
        &frame.u,
        &frame.v,
        &live,
    )?;
    emit(
        frame.width,
        frame.height,
        &rgb,
        &live.with_reserved(rgb.capacity() as u64, "AVC RGB picture")?,
    )
}

fn video_output<'a>(
    output: &'a mut Option<LoadedInput>,
    path: &Path,
    w: usize,
    h: usize,
    fps: (u32, u32),
) -> R<&'a mut LoadedInput> {
    if output.is_none() {
        *output = Some(LoadedInput::video(path, w, h, fps)?);
    }
    let out = output.as_mut().ok_or("Missing video picture spool")?;
    if (out.meta.width, out.meta.height) != (w, h) {
        return Err("Picture dimensions change within the source".into());
    }
    Ok(out)
}

fn video_rate(count: usize, span_ns: u64) -> R<(u32, u32)> {
    if count <= 1 {
        return Ok(STILL_VIDEO_FPS);
    }
    if span_ns == 0 {
        return Err("Video timestamps do not advance".into());
    }
    let n = ((count - 1) as u128) * 1_000_000_000;
    let d = u128::from(span_ns);
    let (mut a, mut b) = (n, d);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    if let (Ok(n), Ok(d)) = (u32::try_from(n / a), u32::try_from(d / a)) {
        return Ok((n, d));
    }
    // Represent a long, non-integral clock at the finest common scale
    // supported by the container rate interface. Per-picture times stay exact.
    let divisor = n.max(d).div_ceil(u128::from(u32::MAX));
    Ok((
        ((n + divisor / 2) / divisor).max(1) as u32,
        ((d + divisor / 2) / divisor).max(1) as u32,
    ))
}

fn video_bytes(file: &mut VideoFile, at: u64, n: u64, budget: &BudgetGuard) -> R<Vec<u8>> {
    check_cancelled()?;
    let n = usize::try_from(n).map_err(|_| "Video packet exceeds the address space")?;
    let mut bytes = budget.alloc_zeroed(n, "video packet")?;
    video_read_at(file, at, &mut bytes)?;
    Ok(bytes)
}

fn video_read_at(file: &mut VideoFile, at: u64, bytes: &mut [u8]) -> R<()> {
    file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
    for chunk in bytes.chunks_mut(64 * 1024) {
        check_cancelled()?;
        file.read_exact(chunk).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn load_video(path: &Path, budget: &BudgetGuard) -> R<LoadedInput> {
    use crate::media_pipeline::{legacy::Legacy, source::SourceKind};
    check_cancelled()?;
    // Source detection reads 576 bytes, plus 64 KiB for elementary sources.
    budget.check(576, "video format detection")?;
    let mut file = VideoFile::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut head = [0u8; 576];
    let n = len.min(head.len() as u64) as usize;
    video_read_at(&mut file, 0, &mut head[..n])?;
    if let Some((packet, prefix)) = crate::media_pipeline::transport::packet_layout(&head[..n]) {
        return load_transport_video(path, &mut file, len, packet, prefix, budget);
    }
    if n >= 8
        && matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot"
        )
    {
        return load_movie(path, budget);
    }
    if head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        return load_matroska_video(path, &mut file, len, budget);
    }
    if head.starts_with(b"RIFF") && &head[8..12] == b"AVI " {
        return load_avi_video(path, &mut file, len, budget);
    }
    if let Some(kind) = crate::media_pipeline::legacy::detect(&head[..n]) {
        if kind == Legacy::Flv {
            return load_flash_video(path, &mut file, len, budget);
        }
        return load_legacy_video(path, SourceKind::Legacy(kind), budget);
    }
    if head.starts_with(&[
        0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0, 0xaa, 0, 0x62, 0xce, 0x6c,
    ]) {
        return load_legacy_video(path, SourceKind::Asf, budget);
    }
    if head[..n]
        .windows(5)
        .take(5)
        .any(|w| w[..3] == [0, 0, 1] && w[3] == 64 && w[4] & 7 != 0)
    {
        return load_elementary_hevc(path, &mut file, budget);
    }
    if head.starts_with(&[0, 0, 1, 0xba]) {
        return load_program_video(path, budget);
    }
    if !head[..n].windows(4).any(|w| w == [0, 0, 1, 0xb3]) {
        // Some movie writers put a private or padding box before ftyp.
        // Keep the same extension-assisted lookup as the footage reader,
        // using the budgeted box reader to validate the file.
        if n >= 8
            && path.extension().is_some_and(|ext| {
                ["mov", "m4v", "m4a", "m4b", "alac", "3gp", "3g2"]
                    .iter()
                    .any(|alias| ext.eq_ignore_ascii_case(alias))
            })
        {
            return load_movie(path, budget);
        }
        budget.check(65_536 + 576, "video sequence search")?;
        if crate::media_pipeline::source::detect(path)? != SourceKind::Mpeg2Elementary {
            return Err("No decodable pictures in the input".into());
        }
    }
    let mut decoder = MpegVideo::new();
    let mut output = None;
    let mut pos = 0;
    let mut chunk = [0; 16 * 1024];
    while pos < len {
        let take = (len - pos).min(chunk.len() as u64) as usize;
        video_read_at(&mut file, pos, &mut chunk[..take])?;
        pos += take as u64;
        decoder.feed(
            &chunk[..take],
            pos == len,
            budget,
            |w, h, fps, rgb, live| {
                video_output(&mut output, path, w, h, fps)?.push_picture(rgb, live)
            },
        )?;
    }
    output.ok_or_else(|| "No decodable MPEG pictures".into())
}

fn load_program_video(path: &Path, budget: &BudgetGuard) -> R<LoadedInput> {
    use crate::media_pipeline::ps::{EsKind, PsDemuxer};
    // The shared demuxer retains a 1 MiB reader, a PES packet and its
    // extracted payload. PES lengths use a 16-bit field.
    let live = budget.with_reserved((1 << 20) + 3 * 65536, "program stream reader")?;
    let mut reader = PsDemuxer::open(path)?;
    let mut decoder = MpegVideo::new();
    let mut clock = VideoClock::default();
    let mut timer = PesClock::default();
    let mut output = None;
    let mut emit = |w, h, fps, rgb: &[u8], b: &BudgetGuard| {
        video_output(&mut output, path, w, h, fps)?.push_picture(rgb, b)
    };
    while let Some(chunk) = reader.next_chunk()? {
        check_cancelled()?;
        if chunk.kind == EsKind::Video {
            if let Some(pts) = chunk.pts {
                clock.stamp(
                    i128::from(timer.time(pts)?),
                    &live.with_reserved(decoder.resident_bytes(), "MPEG references")?,
                )?;
            }
            decoder.feed(
                &chunk.data,
                false,
                &live.with_reserved(clock.bytes(), "program stream presentation clock")?,
                &mut emit,
            )?;
        }
    }
    decoder.feed(
        &[],
        true,
        &live.with_reserved(clock.bytes(), "program stream presentation clock")?,
        emit,
    )?;
    drop((decoder, reader));
    let out = output.ok_or("No decodable program stream pictures")?;
    // PES timestamps are optional and may apply only to some pictures.
    // Use the sequence clock when there is no one-to-one presentation map.
    if clock.0.len() == out.meta.frames && clock.0.iter().any(|t| t.0 != clock.0[0].0) {
        clock.finish(out, true, budget)
    } else {
        Ok(out)
    }
}

// Keep timing and ordinal metadata, never a collection of RGB pictures.
// Bias signed timestamps so a negative composition offset sorts naturally.
#[derive(Default)]
struct VideoClock(Vec<(u64, usize)>);
impl VideoClock {
    fn bytes(&self) -> u64 {
        (std::mem::size_of::<(u64, usize)>() * self.0.capacity()) as u64
    }
    fn stamp(&mut self, ns: i128, budget: &BudgetGuard) -> R<()> {
        let stamp =
            (i64::try_from(ns).map_err(|_| "Video timestamp exceeds nanosecond precision")? as u64)
                ^ (1 << 63);
        if self.0.len() == self.0.capacity() {
            let next = self
                .0
                .capacity()
                .max(8)
                .checked_mul(2)
                .ok_or("Video clock length overflow")?;
            budget.check(
                (next as u64).saturating_mul(std::mem::size_of::<(u64, usize)>() as u64),
                "video presentation index",
            )?;
            self.0
                .try_reserve_exact(next - self.0.len())
                .map_err(|_| "Cannot allocate presentation index")?;
        }
        self.0.push((stamp, self.0.len()));
        Ok(())
    }

    fn finish(
        mut self,
        mut out: LoadedInput,
        ordered: bool,
        budget: &BudgetGuard,
    ) -> R<LoadedInput> {
        check_cancelled()?;
        if self.0.is_empty() || self.0.len() != out.meta.frames {
            return Err("Video sample and picture counts differ".into());
        }
        self.0.sort_unstable();
        let origin = self.0[0].0;
        let span = self.0.last().ok_or("Video clock absent")?.0 - origin;
        if self.0.len() > 1 {
            out.meta.fps = Some(video_rate(self.0.len(), span)?);
        }
        for (n, (stamp, ordinal)) in self.0.iter_mut().enumerate() {
            *stamp -= origin;
            if ordered {
                *ordinal = n;
            }
        }
        out.order_pictures(
            &self.0,
            &budget.with_reserved(self.bytes(), "video presentation index")?,
        )?;
        Ok(out)
    }
}

fn load_flash_video(
    path: &Path,
    file: &mut VideoFile,
    len: u64,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    let mut offset = [0; 4];
    video_read_at(file, 5, &mut offset)?;
    let mut at = u64::from(u32::from_be_bytes(offset)) + 4;
    if !(13..=len).contains(&at) {
        return Err("Invalid FLV header offset".into());
    }
    let mut clock = VideoClock::default();
    let mut decoder = None::<VideoDecoder>;
    let mut output = None;
    let mut epoch = 0i128;
    let mut last = None::<u32>;
    while at < len {
        let mut tag = [0; 11];
        video_read_at(file, at, &mut tag)?;
        let n = u64::from(u32::from_be_bytes([0, tag[1], tag[2], tag[3]]));
        at = at
            .checked_add(15 + n)
            .filter(|&v| v <= len)
            .ok_or("Truncated FLV packet")?;
        if tag[0] != 9 {
            continue;
        }
        let bytes = video_bytes(
            file,
            at - 4 - n,
            n,
            &budget.with_reserved(
                clock
                    .bytes()
                    .saturating_add(decoder.as_ref().map_or(0, VideoDecoder::resident_bytes)),
                "FLV decoder",
            )?,
        )?;
        if bytes.len() < 5 || bytes[0] & 15 != 7 {
            return Err("Unsupported FLV video codec".into());
        }
        let live = budget.with_reserved(bytes.capacity() as u64, "FLV packet")?;
        match bytes[1] {
            0 => {
                drop(decoder.take());
                decoder = Some(VideoDecoder::new(
                    false,
                    &bytes[5..],
                    &live.with_reserved(clock.bytes(), "FLV clock")?,
                )?);
            }
            1 => {
                let decoder = decoder
                    .as_mut()
                    .ok_or("FLV picture before decoder configuration")?;
                let stamp = u32::from_be_bytes([tag[7], tag[4], tag[5], tag[6]]);
                if last.is_some_and(|v| v.saturating_sub(stamp) > 1 << 31) {
                    epoch += 1i128 << 32;
                }
                last = Some(stamp);
                let offset = i32::from_be_bytes([
                    if bytes[2] & 0x80 != 0 { 0xff } else { 0 },
                    bytes[2],
                    bytes[3],
                    bytes[4],
                ]);
                clock.stamp(
                    (epoch + i128::from(stamp) + i128::from(offset)) * 1_000_000,
                    &live.with_reserved(decoder.resident_bytes(), "FLV decoder")?,
                )?;
                decoder.push(
                    &bytes[5..],
                    &live.with_reserved(clock.bytes(), "FLV clock")?,
                    |w, h, rgb, b| {
                        video_output(&mut output, path, w, h, STILL_VIDEO_FPS)?.push_picture(rgb, b)
                    },
                )?;
            }
            2 => {}
            _ => return Err("Invalid FLV video packet type".into()),
        }
    }
    drop(decoder);
    clock.finish(output.ok_or("No FLV pictures")?, false, budget)
}

#[derive(Clone, Copy)]
struct VideoElement {
    id: u64,
    body: u64,
    end: u64,
}
impl VideoElement {
    fn uint(self, file: &mut VideoFile) -> R<u64> {
        let n = usize::try_from(self.end - self.body).map_err(|_| "Invalid EBML number length")?;
        if n > 8 {
            return Err("EBML integer too wide".into());
        }
        let mut bytes = [0; 8];
        video_read_at(file, self.body, &mut bytes[8 - n..])?;
        Ok(u64::from_be_bytes(bytes))
    }
}

fn ebml_video_header(file: &mut VideoFile, pos: u64, end: u64) -> R<(VideoElement, bool)> {
    let mut buf = [0u8; 16];
    let n = (end - pos).min(16) as usize;
    video_read_at(file, pos, &mut buf[..n])?;
    if buf[0] == 0 {
        return Ok((
            VideoElement {
                id: 0,
                body: pos + 1,
                end: pos + 1,
            },
            false,
        ));
    }
    let id_len = buf[0].leading_zeros() as usize + 1;
    let size_len = buf[id_len].leading_zeros() as usize + 1;
    if id_len > 4 || size_len > 8 || id_len + size_len > n {
        return Err("Truncated EBML element".into());
    }
    let id = buf[..id_len]
        .iter()
        .fold(0u64, |v, b| v << 8 | u64::from(*b));
    let mask = (1u64 << (7 * size_len)) - 1;
    let size = buf[id_len..id_len + size_len]
        .iter()
        .fold(0u64, |v, b| v << 8 | u64::from(*b))
        & mask;
    let body = pos + (id_len + size_len) as u64;
    let unknown = size == mask;
    if unknown && !matches!(id, 0x18538067 | 0x1f43b675) {
        return Err("Unknown length for nested Matroska element".into());
    }
    let finish = if unknown {
        end
    } else {
        body.checked_add(size)
            .filter(|&v| v <= end)
            .ok_or("Matroska element exceeds parent")?
    };
    Ok((
        VideoElement {
            id,
            body,
            end: finish,
        },
        unknown,
    ))
}

fn video_elements(
    file: &mut VideoFile,
    parent: VideoElement,
    mut visit: impl FnMut(&mut VideoFile, VideoElement) -> R<()>,
) -> R<()> {
    let mut at = parent.body;
    while at < parent.end {
        let (mut child, unknown) = ebml_video_header(file, at, parent.end)?;
        if unknown && child.id == 0x1f43b675 {
            let mut cursor = child.body;
            while cursor < parent.end {
                let (item, _) = ebml_video_header(file, cursor, parent.end)?;
                if matches!(
                    item.id,
                    0x1f43b675
                        | 0x114d9b74
                        | 0x1549a966
                        | 0x1654ae6b
                        | 0x1c53bb6b
                        | 0x1941a469
                        | 0x1043a770
                        | 0x1254c367
                ) {
                    break;
                }
                cursor = item.end;
            }
            child.end = cursor;
        }
        at = child.end;
        visit(file, child)?;
    }
    Ok(())
}

fn load_matroska_video(
    path: &Path,
    file: &mut VideoFile,
    len: u64,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    let root = VideoElement {
        id: 0,
        body: 0,
        end: len,
    };
    let mut track = None;
    let mut scale = 1_000_000u64;
    let mut track_bytes = 0u64;
    // Track headers are permitted to follow clusters. Walk element extents
    // twice instead of retaining clusters or payload offsets.
    video_elements(file, root, |file, seg| {
        if seg.id == 0x18538067 {
            video_elements(file, seg, |file, header| {
                if header.id == 0x1549a966 {
                    video_elements(file, header, |file, v| {
                        if v.id == 0x2ad7b1 {
                            scale = v.uint(file)?;
                        }
                        Ok(())
                    })?;
                } else if header.id == 0x1654ae6b && track.is_none() {
                    video_elements(file, header, |file, entry| {
                        if entry.id == 0xae && track.is_none() {
                            let n = entry.end - entry.body;
                            budget.check(n.saturating_mul(3), "Matroska track description")?;
                            let raw = video_bytes(file, entry.body, n, budget)?;
                            let desc = crate::legacy_footage::mkv_track(&raw)?;
                            if desc.kind == 1 {
                                track = Some(desc);
                                track_bytes = n;
                            }
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            })?;
        }
        Ok(())
    })?;
    let track = track.ok_or("No Matroska video track")?;
    if scale == 0 {
        return Err("Matroska timestamp scale is zero".into());
    }
    let hevc = track.codec == "V_MPEGH/ISO/HEVC";
    let base = budget.with_reserved(track_bytes, "Matroska video track")?;
    let mut decoder = match track.codec.as_str() {
        "V_MPEG4/ISO/AVC" => VideoDecoder::new(false, &track.private, &base)?,
        "V_MPEGH/ISO/HEVC" => VideoDecoder::new(true, &track.private, &base)?,
        "V_QUICKTIME"
            if track
                .private
                .get(4..8)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .and_then(|tag| crate::media_pipeline::prores::ProResProfile::from_fourcc(&tag))
                .is_some() =>
        {
            VideoDecoder::prores()
        }
        _ => return Err(format!("Unsupported Matroska video codec {}", track.codec)),
    };
    let mut clock = VideoClock::default();
    let mut output = None;
    let nominal = if track.default_duration == 0 {
        STILL_VIDEO_FPS
    } else {
        video_rate(2, track.default_duration)?
    };
    let is_prores = matches!(decoder, VideoDecoder::ProRes);
    video_elements(file, root, |file, seg| {
        if seg.id != 0x18538067 {
            return Ok(());
        }
        video_elements(file, seg, |file, cluster| {
            if cluster.id != 0x1f43b675 {
                return Ok(());
            }
            let mut origin = 0u64;
            video_elements(file, cluster, |file, node| {
                if node.id == 0xe7 {
                    origin = node.uint(file)?;
                }
                Ok(())
            })?;
            video_elements(file, cluster, |file, node| {
                let mut duration = None;
                let block = match node.id {
                    0xa3 => node,
                    0xa0 => {
                        let mut block = None;
                        video_elements(file, node, |file, v| {
                            match v.id {
                                0xa1 if block.replace(v).is_some() => {
                                    return Err("Multiple Matroska Blocks in one BlockGroup".into())
                                }
                                0x9b => duration = Some(v.uint(file)?),
                                _ => {}
                            }
                            Ok(())
                        })?;
                        block.ok_or("Matroska BlockGroup missing Block")?
                    }
                    _ => return Ok(()),
                };
                let n = block.end - block.body;
                let mut prefix = [0u8; 8];
                video_read_at(file, block.body, &mut prefix[..n.min(8) as usize])?;
                let width = prefix[0].leading_zeros() as usize + 1;
                if width > 8 || (width as u64) + 3 > n {
                    return Err("Invalid Matroska block header".into());
                }
                let number = prefix[..width]
                    .iter()
                    .fold(0u64, |a, b| (a << 8) | u64::from(*b))
                    & ((1u64 << (7 * width)) - 1);
                if number != track.number {
                    return Ok(());
                }
                // A lace has an eight-bit count-minus-one field. At most
                // 256 lengths and 256 borrowed packet slices can coexist.
                let live = base.with_reserved(
                    256 * (std::mem::size_of::<usize>() + std::mem::size_of::<&[u8]>()) as u64,
                    "Matroska lace index",
                )?;
                let payload = video_bytes(
                    file,
                    block.body,
                    n,
                    &live.with_reserved(
                        clock.bytes().saturating_add(decoder.resident_bytes()),
                        "Matroska decoder and timing",
                    )?,
                )?;
                let live = live.with_reserved(payload.capacity() as u64, "Matroska block")?;
                let (_, relative, parts) = crate::legacy_footage::block_frames(&payload)?;
                if parts.len() > 1 && duration.is_none() && track.default_duration == 0 {
                    return Err("Laced Matroska video lacks picture duration".into());
                }
                let time = (i128::from(origin) + i128::from(relative))
                    .checked_mul(i128::from(scale))
                    .ok_or("Matroska timestamp overflow")?;
                for (i, part) in parts.iter().enumerate() {
                    let delta = match duration {
                        Some(ticks) => {
                            i128::from(ticks)
                                .checked_mul(i128::from(scale))
                                .and_then(|v| v.checked_mul(i as i128))
                                .ok_or("Matroska lace duration overflow")?
                                / (parts.len() as i128)
                        }
                        None => (i as i128) * i128::from(track.default_duration),
                    };
                    clock.stamp(
                        time.checked_add(delta)
                            .ok_or("Matroska timestamp overflow")?,
                        &live.with_reserved(decoder.resident_bytes(), "Matroska decoder")?,
                    )?;
                    if is_prores {
                        let decoded = crate::media_pipeline::prores::decode_frame_rgba16(part)?;
                        let live_dec = live.with_reserved(
                            clock.bytes().saturating_add(
                                (decoded.rgb24.capacity() + decoded.rgba16.capacity() * 8) as u64,
                            ),
                            "Matroska ProRes high-depth picture",
                        )?;
                        let target = match &mut output {
                            Some(existing) => existing,
                            None => {
                                output = Some(LoadedInput::video_precise(
                                    path,
                                    decoded.width,
                                    decoded.height,
                                    nominal,
                                )?);
                                output.as_mut().unwrap()
                            }
                        };
                        target.push_picture_precise(&decoded.rgb24, &decoded.rgba16, &live_dec)?;
                    } else {
                        decoder.push(
                            part,
                            &live.with_reserved(clock.bytes(), "Matroska clock")?,
                            |w, h, rgb, b| {
                                video_output(&mut output, path, w, h, nominal)?
                                    .push_picture(rgb, b)
                            },
                        )?;
                    }
                }
                Ok(())
            })
        })
    })?;
    decoder.flush(
        &base.with_reserved(clock.bytes(), "Matroska clock")?,
        |w, h, rgb, b| video_output(&mut output, path, w, h, nominal)?.push_picture(rgb, b),
    )?;
    drop(decoder);
    clock.finish(output.ok_or("No Matroska pictures")?, hevc, &base)
}

// Retain a single incomplete Annex B NAL. A start code may itself cross a
// file-read, AVI chunk or transport packet boundary.
#[derive(Default)]
struct AnnexUnits {
    bytes: Vec<u8>,
    start: Option<usize>,
    scan: usize,
    stamp: Option<u64>,
}

impl AnnexUnits {
    fn feed(
        &mut self,
        chunk: &[u8],
        stamp: Option<u64>,
        eof: bool,
        resident: u64,
        budget: &BudgetGuard,
        mut nal: impl FnMut(&[u8], Option<u64>, &BudgetGuard) -> R<()>,
    ) -> R<()> {
        check_cancelled()?;
        let previous = self.bytes.len();
        let next = previous
            .checked_add(chunk.len())
            .ok_or("Annex B packet length overflow")?;
        budget.check(
            resident.saturating_add(next.max(self.bytes.capacity()) as u64),
            "Annex B packet",
        )?;
        self.bytes
            .try_reserve_exact(chunk.len())
            .map_err(|_| "Cannot allocate Annex B packet")?;
        self.bytes.extend_from_slice(chunk);
        let live = budget.with_reserved(self.bytes.capacity() as u64, "Annex B packet")?;
        let mut pos = self.scan;
        while pos + 3 <= self.bytes.len() {
            if self.bytes[pos..pos + 3] != [0, 0, 1] {
                pos += 1;
                continue;
            }
            if let Some(begin) = self.start {
                let mut end = pos;
                while end > begin && self.bytes[end - 1] == 0 {
                    end -= 1;
                }
                if end > begin {
                    nal(&self.bytes[begin..end], self.stamp, &live)?;
                }
            }
            pos += 3;
            self.start = Some(pos);
            if pos >= previous {
                self.stamp = stamp;
            }
        }
        if eof {
            if let Some(start) = self.start {
                let mut end = self.bytes.len();
                while end > start && self.bytes[end - 1] == 0 {
                    end -= 1;
                }
                if end > start {
                    nal(&self.bytes[start..end], self.stamp, &live)?;
                }
            }
            self.bytes.clear();
            self.start = None;
            self.scan = 0;
        } else {
            let discard = self.start.unwrap_or(pos);
            self.bytes.drain(..discard);
            if self.start.is_some() {
                self.start = Some(0);
            }
            self.scan = pos - discard;
        }
        Ok(())
    }
}

fn load_elementary_hevc(path: &Path, file: &mut VideoFile, budget: &BudgetGuard) -> R<LoadedInput> {
    budget.check(HEVC_PARAMETERS, "HEVC parameters")?;
    let mut units = AnnexUnits::default();
    let mut reader = HevcPictures::new();
    let mut output = None;
    let mut chunk = [0u8; 16 * 1024];
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    loop {
        let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
        units.feed(
            &chunk[..n],
            None,
            n == 0,
            HEVC_PARAMETERS.saturating_add(reader.picture_bytes()),
            budget,
            |nal, _, live| {
                let fps = reader.frame_rate();
                hevc_nal(&mut reader, nal, live, |w, h, rgb, b| {
                    let fps = fps.ok_or("HEVC sequence has no VUI timing")?;
                    video_output(&mut output, path, w, h, fps)?.push_picture(rgb, b)
                })
            },
        )?;
        if n == 0 {
            break;
        }
    }
    drop(units);
    let fps = reader
        .frame_rate()
        .ok_or("HEVC sequence has no VUI timing")?;
    let live = budget.with_reserved(
        HEVC_PARAMETERS.saturating_add(reader.picture_bytes()),
        "HEVC display queue",
    )?;
    reader
        .finish(|w, h, rgb| video_output(&mut output, path, w, h, fps)?.push_picture(rgb, &live))?;
    output.ok_or_else(|| "No HEVC pictures".into())
}

#[derive(Default)]
struct AnnexAvc {
    units: AnnexUnits,
    picture: AvcAccess,
}

#[derive(Default)]
struct AvcAccess {
    data: Vec<u8>,
    has_slice: bool,
    decoder: Option<AvcPictures>,
    output: Option<LoadedInput>,
    stamp: Option<u64>,
    clock: VideoClock,
    complete_clock: bool,
    poc_order: VideoClock,
    group: u32,
    held: Option<(
        crate::media_pipeline::h264::DecodedYuvFrame,
        i32,
        bool,
        Option<u64>,
    )>,
}

impl AvcAccess {
    fn retained(&self) -> u64 {
        self.clock.bytes()
            + self.poc_order.bytes()
            + self.held.as_ref().map_or(0, |(f, _, _, _)| {
                (f.y.capacity() + f.u.capacity() + f.v.capacity()) as u64
            })
    }
    fn resident_bytes(&self) -> u64 {
        self.retained()
            + self.data.capacity() as u64
            + self.decoder.as_ref().map_or(0, AvcPictures::resident_bytes)
    }
    fn nal(&mut self, path: &Path, nal: &[u8], stamp: Option<u64>, budget: &BudgetGuard) -> R<()> {
        check_cancelled()?;
        let kind = nal[0] & 31;
        // first_mb_in_slice == 0 has the one-bit Exp-Golomb code '1'.
        let first = matches!(kind, 1 | 5) && nal.get(1).is_some_and(|v| v & 0x80 != 0);
        if self.has_slice && (matches!(kind, 6..=9) || first) {
            self.decode(path, budget)?;
        }
        if matches!(kind, 1 | 5 | 6 | 7 | 8) {
            if !self.has_slice && matches!(kind, 1 | 5) {
                self.has_slice = true;
                self.stamp = stamp;
            }
            let size = nal.len().checked_add(4).ok_or("AVC NAL length overflow")?;
            let next = self
                .data
                .len()
                .checked_add(size)
                .ok_or("AVC picture size overflow")?;
            budget.check(
                self.resident_bytes()
                    .saturating_add(next.saturating_sub(self.data.capacity()) as u64),
                "AVC access unit",
            )?;
            self.data
                .try_reserve_exact(size)
                .map_err(|_| "Cannot allocate AVC access unit")?;
            self.data.extend_from_slice(&[0, 0, 0, 1]);
            self.data.extend_from_slice(nal);
        }
        Ok(())
    }
    fn decode(&mut self, path: &Path, budget: &BudgetGuard) -> R<()> {
        if !self.has_slice {
            return Ok(());
        }
        let live = budget.with_reserved(
            self.retained() + self.data.capacity() as u64,
            "AVC access unit and clock",
        )?;
        if self.decoder.is_none() {
            let count = self.data.windows(3).filter(|b| *b == [0, 0, 1]).count();
            live.check(
                AvcPictures::parameter_bytes()
                    .saturating_add(self.data.len() as u64 * 2)
                    .saturating_add((count.max(4) as u64) * 32),
                "Annex B parameter sets",
            )?;
            self.decoder = Some(AvcPictures::from_annexb(&self.data)?);
        }
        let dec = self.decoder.as_mut().ok_or("No AVC decoder")?;
        let (frame, poc, idr, field) =
            dec.decode_admitted(&self.data, true, |n| live.check(n, "Annex B coded picture"))?;
        self.data.clear();
        self.has_slice = false;
        if field {
            if let Some((f, poc, idr, stamp)) = self.held.replace((frame, poc, idr, self.stamp)) {
                self.emit(path, f, poc, idr, stamp, budget)?;
            }
        } else {
            let stamp = self
                .held
                .take()
                .and_then(|(_, _, _, time)| time)
                .or(self.stamp);
            self.emit(path, frame, poc, idr, stamp, budget)?;
        }
        Ok(())
    }
    fn emit(
        &mut self,
        path: &Path,
        frame: crate::media_pipeline::h264::DecodedYuvFrame,
        poc: i32,
        idr: bool,
        stamp: Option<u64>,
        budget: &BudgetGuard,
    ) -> R<()> {
        if idr {
            self.group = self
                .group
                .checked_add(1)
                .ok_or("AVC group count overflow")?;
        }
        let planes = (frame.y.capacity() + frame.u.capacity() + frame.v.capacity()) as u64;
        let held = self.retained() - self.clock.bytes() - self.poc_order.bytes();
        let dec = self.decoder.as_ref().ok_or("No AVC decoder")?;
        let base = budget.with_reserved(held + self.data.capacity() as u64, "AVC coded data")?;
        let timing = base.with_reserved(planes + dec.resident_bytes(), "AVC reference pictures")?;
        let key = (i128::from(self.group) << 32) + i128::from(poc);
        self.poc_order.stamp(
            key,
            &timing.with_reserved(self.clock.bytes(), "AVC presentation times")?,
        )?;
        if self.poc_order.0.len() == 1 {
            self.complete_clock = stamp.is_some();
        }
        if let Some(t) = stamp {
            self.clock.stamp(
                i128::from(t),
                &timing.with_reserved(self.poc_order.bytes(), "AVC picture order")?,
            )?;
        } else {
            self.complete_clock = false;
        }
        let live = base.with_reserved(
            self.clock.bytes() + self.poc_order.bytes(),
            "AVC presentation index",
        )?;
        avc_display(dec, &frame, &live, |w, h, rgb, b| {
            video_output(&mut self.output, path, w, h, STILL_VIDEO_FPS)?.push_picture(rgb, b)
        })
    }
}

impl AnnexAvc {
    fn new() -> Self {
        Self::default()
    }
    fn resident_bytes(&self) -> u64 {
        self.units.bytes.capacity() as u64 + self.picture.resident_bytes()
    }
    fn feed(
        &mut self,
        path: &Path,
        chunk: &[u8],
        stamp: Option<u64>,
        budget: &BudgetGuard,
    ) -> R<()> {
        self.units.feed(
            chunk,
            stamp,
            false,
            self.picture.resident_bytes(),
            budget,
            |nal, time, b| self.picture.nal(path, nal, time, b),
        )
    }
    fn finish(mut self, path: &Path, fps: (u32, u32), budget: &BudgetGuard) -> R<LoadedInput> {
        self.units.feed(
            &[],
            None,
            true,
            self.picture.resident_bytes(),
            budget,
            |nal, time, b| self.picture.nal(path, nal, time, b),
        )?;
        drop(self.units);
        self.picture.decode(path, budget)?;
        if let Some((frame, poc, idr, stamp)) = self.picture.held.take() {
            self.picture.emit(path, frame, poc, idr, stamp, budget)?;
        }
        let AvcAccess {
            output,
            decoder,
            data,
            mut poc_order,
            clock,
            complete_clock,
            ..
        } = self.picture;
        drop((decoder, data));
        let mut output = output.ok_or("No AVC Annex B pictures")?;
        output.meta.fps = Some(fps);
        if complete_clock && (clock.0.len() < 2 || clock.0.iter().any(|p| p.0 != clock.0[0].0)) {
            drop(poc_order);
            clock.finish(output, false, budget)
        } else {
            drop(clock);
            poc_order.0.sort_unstable();
            for (i, (stamp, _)) in poc_order.0.iter_mut().enumerate() {
                *stamp = output.meta.frame_time(i)?;
            }
            output.order_pictures(
                &poc_order.0,
                &budget.with_reserved(poc_order.bytes(), "AVC display index")?,
            )?;
            Ok(output)
        }
    }
}

// MPEG timestamps count 90 kHz ticks modulo 2^33. Preserve local B-picture
// inversions without interpreting a normal wrap as a multi-hour discontinuity.
#[derive(Default)]
struct PesClock {
    previous: Option<u64>,
    epoch: i128,
}
impl PesClock {
    fn time(&mut self, value: u64) -> R<u64> {
        const WRAP: i128 = 1i128 << 33;
        // A first B-picture may precede the first DTS by several ticks.
        if self.previous.is_none() {
            self.epoch = WRAP;
        }
        if let Some(prev) = self.previous {
            let diff = i128::from(value) - i128::from(prev);
            if diff < -(WRAP / 2) {
                self.epoch += WRAP;
            } else if diff > WRAP / 2 {
                self.epoch -= WRAP;
            }
        }
        self.previous = Some(value);
        u64::try_from((self.epoch + i128::from(value)) * 1_000_000_000 / 90_000)
            .map_err(|_| "PES clock overflow".into())
    }
}

#[derive(Default)]
struct TransportHeader {
    bytes: Vec<u8>,
    remaining: Option<usize>,
    active: bool,
    ready: bool,
    stamp: Option<u64>,
    timer: PesClock,
}
impl TransportHeader {
    fn payload<'a>(&mut self, mut payload: &'a [u8], start: bool) -> R<(&'a [u8], Option<u64>)> {
        if start {
            self.complete()?;
            self.bytes.clear();
            self.active = true;
            self.ready = false;
            self.remaining = None;
            self.stamp = None;
        }
        if !self.active {
            return Ok((&[], None));
        }
        while !self.ready {
            let target = if self.bytes.len() < 9 {
                9
            } else {
                9 + usize::from(self.bytes[8])
            };
            let take = (target - self.bytes.len()).min(payload.len());
            self.bytes
                .try_reserve_exact(take)
                .map_err(|_| "Cannot allocate PES header")?;
            self.bytes.extend_from_slice(&payload[..take]);
            payload = &payload[take..];
            if self.bytes.len() < target {
                return Ok((&[], None));
            }
            if &self.bytes[..3] != b"\0\0\x01" || self.bytes[6] & 0x30 != 0 {
                return Err("Invalid or scrambled transport video packet".into());
            }
            if self.bytes.len() < 9 + usize::from(self.bytes[8]) {
                continue;
            }
            let n = usize::from(u16::from_be_bytes([self.bytes[4], self.bytes[5]]));
            if n != 0 {
                self.remaining = Some(
                    (n + 6)
                        .checked_sub(self.bytes.len())
                        .ok_or("Transport header exceeds PES length")?,
                );
            }
            if self.bytes[7] & 0x80 != 0 {
                let p = self
                    .bytes
                    .get(9..14)
                    .ok_or("Truncated transport timestamp")?;
                if p[0] & p[2] & p[4] & 1 == 0 {
                    return Err("Invalid transport timestamp markers".into());
                }
                let pts = (u64::from((p[0] >> 1) & 7) << 30)
                    | (u64::from(u16::from_be_bytes([p[1], p[2]]) >> 1) << 15)
                    | u64::from(u16::from_be_bytes([p[3], p[4]]) >> 1);
                self.stamp = Some(self.timer.time(pts)?);
            }
            self.ready = true;
        }
        if let Some(left) = &mut self.remaining {
            payload = &payload[..payload.len().min(*left)];
            *left -= payload.len();
        }
        Ok((payload, self.stamp))
    }
    fn complete(&self) -> R<()> {
        if self.active && (!self.ready || self.remaining.is_some_and(|n| n != 0)) {
            return Err("Truncated transport PES".into());
        }
        Ok(())
    }
}

fn load_transport_video(
    path: &Path,
    file: &mut VideoFile,
    len: u64,
    size: usize,
    prefix: usize,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    if len % size as u64 != 0 {
        return Err("Incomplete transport packet".into());
    }
    // Two PSI assemblers, their completed sections and the PES header.
    let base = budget.with_reserved(16 * 1024, "transport program tables")?;
    let mut tables = std::collections::BTreeMap::new();
    let mut pmt = None;
    let mut video = None::<(u16, u8)>;
    let mut cc = None::<u8>;
    let mut header = TransportHeader::default();
    let mut avc = AnnexAvc::new();
    let mut mpeg = MpegVideo::new();
    let mut output = None;
    let mut clock = VideoClock::default();
    let mut previous_stamp = None;
    let mut emit = |w, h, fps, rgb: &[u8], b: &BudgetGuard| {
        video_output(&mut output, path, w, h, fps)?.push_picture(rgb, b)
    };
    let mut bytes = [0; 192];
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    for _ in 0..len / size as u64 {
        check_cancelled()?;
        file.read_exact(&mut bytes[..size])
            .map_err(|e| e.to_string())?;
        let p = &bytes[prefix..size];
        if p[0] != 0x47 || p[1] & 0x80 != 0 {
            return Err("Lost transport packet sync or transmission error".into());
        }
        let pid = u16::from_be_bytes([p[1] & 31, p[2]]);
        let control = (p[3] >> 4) & 3;
        if control == 0 {
            return Err("Invalid transport adaptation control".into());
        }
        let start = p[1] & 0x40 != 0;
        let discontinuity = control & 2 != 0 && p[4] != 0 && p[5] & 0x80 != 0;
        if discontinuity {
            tables.remove(&pid);
            if video.is_some_and(|(id, _)| id == pid) {
                cc = None;
                header.active = false;
            }
        }
        if control & 1 == 0 {
            continue;
        }
        let payload = p
            .get(
                if control & 2 != 0 {
                    5 + usize::from(p[4])
                } else {
                    4
                }..,
            )
            .ok_or("Invalid transport adaptation length")?;
        if payload.is_empty() {
            continue;
        }
        if pid == 0 || Some(pid) == pmt {
            for table in
                crate::media_pipeline::transport::table_packet(pid, start, payload, &mut tables)?
            {
                if table.len() < 12 || table[5] & 1 == 0 {
                    continue;
                }
                if pid == 0 && table[0] == 0 && pmt.is_none() {
                    if let Some(entry) = table[8..table.len() - 4]
                        .chunks_exact(4)
                        .find(|b| b[..2] != [0, 0])
                    {
                        pmt = Some(u16::from_be_bytes([entry[2] & 31, entry[3]]));
                    }
                } else if Some(pid) == pmt && table[0] == 2 && table.len() >= 16 && video.is_none()
                {
                    let mut at = 12 + usize::from(u16::from_be_bytes([table[10] & 15, table[11]]));
                    while at + 5 <= table.len() - 4 {
                        let n =
                            usize::from(u16::from_be_bytes([table[at + 3] & 15, table[at + 4]]));
                        if at + 5 + n > table.len() - 4 {
                            return Err("Invalid transport descriptor length".into());
                        }
                        if matches!(table[at], 1 | 2 | 0x1b) {
                            let id = u16::from_be_bytes([table[at + 1] & 31, table[at + 2]]);
                            video = Some((id, table[at]));
                            break;
                        }
                        at += n + 5;
                    }
                }
            }
            continue;
        }
        let Some((wanted, codec)) = video else {
            continue;
        };
        if pid != wanted {
            continue;
        }
        if cc.is_some_and(|prev| (prev + 1) & 15 != p[3] & 15) {
            return Err("Transport video packet loss".into());
        }
        cc = Some(p[3] & 15);
        let (payload, stamp) = header.payload(payload, start)?;
        if payload.is_empty() {
            continue;
        }
        if codec == 0x1b {
            avc.feed(path, payload, stamp, &base)?;
        } else {
            if stamp != previous_stamp {
                if let Some(stamp) = stamp {
                    clock.stamp(
                        i128::from(stamp),
                        &base.with_reserved(mpeg.resident_bytes(), "MPEG references")?,
                    )?;
                }
                previous_stamp = stamp;
            }
            mpeg.feed(
                payload,
                false,
                &base.with_reserved(clock.bytes(), "MPEG presentation clock")?,
                &mut emit,
            )?;
        }
    }
    header.complete()?;
    if video.is_some_and(|(_, codec)| codec == 0x1b) {
        return avc.finish(path, STILL_VIDEO_FPS, &base);
    }
    mpeg.feed(
        &[],
        true,
        &base.with_reserved(clock.bytes(), "MPEG presentation clock")?,
        emit,
    )?;
    drop(mpeg);
    let out = output.ok_or("No pictures in transport stream")?;
    if clock.0.len() == out.meta.frames {
        clock.finish(out, true, &base)
    } else {
        Ok(out)
    }
}

#[cfg(test)]
mod video_input_tests {
    use super::*;
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    fn sequence(n: u32) -> Vec<u8> {
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: n,
            telecined: false,
            letterboxed: false,
            luma_level: 20,
        })
    }

    #[test]
    fn mpeg_admits_coded_picture_before_decoding_and_streams_over_the_clip_limit() {
        let bytes = sequence(48);
        let mut decoder = MpegVideo::new();
        let mut emitted = 0;
        let tight = BudgetGuard::with_ceiling(ResourceMode::Standard, 100_000);
        let error = decoder
            .feed(&bytes, true, &tight, |_, _, _, _, _| {
                emitted += 1;
                Ok(())
            })
            .unwrap_err();
        assert!(error.contains("MPEG coded picture"), "{error}");
        assert_eq!(emitted, 0);
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 270_000);
        let mut decoder = MpegVideo::new();
        // Deliberately split through sequence headers and slice data.
        for chunk in bytes.chunks(37) {
            decoder
                .feed(chunk, false, &budget, |w, h, fps, rgb, _| {
                    assert_eq!((w, h, rgb.len()), (64, 48, 64 * 48 * 3));
                    assert_eq!(fps, (30000, 1001));
                    emitted += 1;
                    Ok(())
                })
                .unwrap();
        }
        decoder
            .feed(&[], true, &budget, |_, _, _, _, _| {
                emitted += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(emitted, 48);
        assert!(64 * 48 * 3 * emitted > budget.ceiling_bytes as usize);
    }

    #[test]
    fn cancellation_during_mpeg_decode_stops_before_another_picture() {
        let budget = BudgetGuard::with_ceiling(ResourceMode::Yolo, 1);
        let bytes = sequence(8);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut count = 0;
        let result = crate::net::with_operation_token(&cancel, || {
            MpegVideo::new().feed(&bytes, true, &budget, |_, _, _, _, _| {
                count += 1;
                cancel.store(true, Ordering::Relaxed);
                Ok(())
            })
        });
        assert_eq!(count, 1);
        assert!(result.unwrap_err().contains("cancelled"));
        check_cancelled().unwrap();
    }

    #[test]
    fn split_start_codes_and_wrapped_transport_clocks_preserve_picture_boundaries() {
        let budget = BudgetGuard::with_ceiling(ResourceMode::Performance, 1024);
        let mut units = AnnexUnits::default();
        let mut output = Vec::new();
        let bytes = [
            0, 0, 0, 1, 0x67, 0x01, 0, 0, 1, 0x68, 0x02, 0, 0, 0, 1, 0x65, 0x80,
        ];
        for (i, byte) in bytes.iter().enumerate() {
            units
                .feed(
                    std::slice::from_ref(byte),
                    None,
                    i + 1 == bytes.len(),
                    0,
                    &budget,
                    |nal, _, _| {
                        output.push(nal.to_vec());
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert_eq!(output, vec![vec![0x67, 1], vec![0x68, 2], vec![0x65, 0x80]]);
        let mut clock = PesClock::default();
        let before = clock.time((1 << 33) - 900).unwrap();
        assert_eq!(clock.time(900).unwrap() - before, 20_000_000);
        assert_eq!(clock.time(0).unwrap() - before, 10_000_000);
    }

    #[test]
    fn signed_composition_offsets_order_real_picture_bytes_and_preserve_gaps() {
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 4096);
        let mut out = LoadedInput::video(Path::new("timing.mkv"), 2, 2, (25, 1)).unwrap();
        let mut clock = VideoClock::default();
        for (value, stamp) in [(10, 0i128), (20, 80_000_000), (30, -40_000_000)] {
            out.push_picture(&[value; 12], &budget).unwrap();
            clock.stamp(stamp, &budget).unwrap();
        }
        let out = clock.finish(out, false, &budget).unwrap();
        assert_eq!(out.time(0).unwrap(), 0);
        assert_eq!(out.time(1).unwrap(), 40_000_000);
        assert_eq!(out.time(2).unwrap(), 120_000_000);
        for (n, value) in [30, 10, 20].into_iter().enumerate() {
            assert_eq!(out.picture(n, &budget).unwrap().rgb, [value; 12]);
        }
    }
}
