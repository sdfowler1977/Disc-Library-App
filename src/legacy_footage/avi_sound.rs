//! Frame-aligned AVI soundtrack access. Keeping every RIFF chunk in place
//! preserves the original stream clocks, record interleaving and indexes.
use super::*;
use std::io::Write;
type R<T> = Result<T, String>;

pub(crate) struct AudioLayout {
    pub rate: u32,
    pub channels: usize,
    pub video_start: f64,
    pub audio_start: f64,
    depth: usize,
    float: bool,
    spans: Vec<MediaSpan>,
    metadata: Vec<MediaSpan>,
    frames: usize,
}

fn start(s: &Stream) -> R<f64> {
    if s.start == 0 {
        return Ok(0.);
    }
    if s.rate == 0 || s.scale == 0 {
        return Err("Invalid AVI stream start".into());
    }
    Ok(1000. * s.start as f64 * s.scale as f64 / s.rate as f64)
}

impl AudioLayout {
    pub fn open(file: &mut File, track: usize) -> R<Self> {
        let mut budget = ParseBudget::system();
        let (streams, movie) = scan_avi_headers_streaming(file, &mut budget)?;
        let video = streams
            .iter()
            .find(|s| &s.kind == b"vids")
            .ok_or("AVI has no video")?;
        let (idx, audio) = streams
            .iter()
            .enumerate()
            .filter(|(_, s)| &s.kind == b"auds")
            .nth(track)
            .ok_or("AVI audio track does not exist")?;
        let f = &audio.format;
        let kind = u16le(f, 0)?;
        let bits = u16le(f, 14)?;
        if !matches!((kind, bits), (1, 8 | 16 | 24 | 32) | (3, 32 | 64)) {
            return Err("AVI timing correction needs integer or floating-point PCM".into());
        }
        let rate = u32le(f, 4)?;
        let channels = usize::from(u16le(f, 2)?);
        let depth = usize::from(bits) / 8;
        if channels == 0 || rate == 0 || usize::from(u16le(f, 12)?) != depth * channels {
            return Err("Invalid AVI PCM format".into());
        }
        let mut spans = Vec::new();
        let mut frames = 0usize;
        avi_movie(file, movie.ok_or("Missing AVI movie")?, |_, tag, span| {
            if &tag[2..] == b"wb"
                && std::str::from_utf8(&tag[..2])
                    .ok()
                    .and_then(|s| s.parse().ok())
                    == Some(idx)
            {
                let len = span.len()?;
                if len % (channels * depth) != 0 {
                    return Err("Partial AVI audio frame".into());
                }
                frames += len / (channels * depth);
                budget.push(&mut spans, span)?;
            }
            Ok(())
        })?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len();
        let header = MediaSpan { start: 0, end: file_len }.prefix::<12>(file)?;
        let first_end = 8 + u64::from(u32le(&header, 4)?);
        if first_end > file_len {
            return Err("Truncated AVI RIFF segment".into());
        }
        let mut segment_spans = vec![MediaSpan {
            start: 12,
            end: first_end,
        }];
        let mut pos = first_end.checked_add(first_end & 1).unwrap_or(file_len);
        while pos < file_len {
            if file_len - pos < 8 {
                return Err("Truncated trailing AVI chunk".into());
            }
            let chunk_hdr = MediaSpan {
                start: pos,
                end: file_len,
            }
            .prefix::<8>(file)?;
            let tag: [u8; 4] = chunk_hdr[..4].try_into().unwrap();
            let size = u64::from(u32le(&chunk_hdr, 4)?);
            let body_start = pos + 8;
            let body_end = body_start
                .checked_add(size)
                .ok_or("AVI segment size overflow")?;
            if body_end > file_len {
                return Err("Trailing AVI segment exceeds file length".into());
            }
            if &tag == b"RIFF" {
                if size < 4 {
                    return Err("Truncated OpenDML AVIX segment".into());
                }
                let form = MediaSpan {
                    start: body_start,
                    end: body_end,
                }
                .prefix::<4>(file)?;
                if &form != b"AVIX" {
                    return Err("Unsupported trailing RIFF form in AVI".into());
                }
                let seg_body = MediaSpan {
                    start: body_start + 4,
                    end: body_end,
                };
                segment_spans.push(seg_body);
                avi_chunks(file, seg_body, |file, sub_tag, sub_span| {
                    if sub_tag == b"LIST" {
                        let (kind, body) = avi_list(file, sub_span)?;
                        if &kind == b"movi" {
                            avi_movie(file, body, |_, mtag, mspan| {
                                if &mtag[2..] == b"wb"
                                    && std::str::from_utf8(&mtag[..2])
                                        .ok()
                                        .and_then(|s| s.parse().ok())
                                        == Some(idx)
                                {
                                    let len = mspan.len()?;
                                    if len % (channels * depth) != 0 {
                                        return Err("Partial AVI audio frame".into());
                                    }
                                    frames += len / (channels * depth);
                                    budget.push(&mut spans, mspan)?;
                                }
                                Ok(())
                            })?;
                        }
                    }
                    Ok(())
                })?;
            } else if &tag != b"JUNK" {
                return Err("Unexpected trailing chunk outside AVI RIFF segments".into());
            }
            pos = body_end
                .checked_add(size & 1)
                .ok_or("AVI segment padding overflow")?;
        }
        if frames == 0 {
            return Err("Empty AVI audio track".into());
        }
        let mut metadata = Vec::new();
        for seg in segment_spans {
            avi_chunks(file, seg, |file, tag, span| {
                if matches!(
                    tag,
                    b"ISFT" | b"ICMT" | b"IDIT" | b"ID3 " | b"ID32" | b"JUNK"
                ) || (tag == b"LIST" && &avi_list(file, span)?.0 == b"INFO")
                {
                    budget.push(&mut metadata, span)?;
                }
                Ok(())
            })?;
        }
        Ok(Self {
            rate,
            channels,
            video_start: start(video)?,
            audio_start: start(audio)?,
            depth,
            float: kind == 3,
            spans,
            metadata,
            frames,
        })
    }

    pub fn bit_depth_label(&self) -> &'static str {
        match (self.float, self.depth) {
            (false, 1) => "8",
            (false, 2) => "16",
            (false, 3) => "24",
            (false, 4) => "32",
            (true, 4) => "32f",
            (true, 8) => "64f",
            _ => "16",
        }
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn decode(&self, file: &mut File, check: &dyn Fn() -> R<()>) -> R<Vec<f64>> {
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(self.frames * self.channels)
            .map_err(|_| "AVI PCM allocation failed")?;
        let mut buf = [0u8; 49152];
        for &span in &self.spans {
            let mut reader = span.reader(file)?;
            while reader.remaining() > 0 {
                check()?;
                let take = reader.remaining().min(buf.len());
                reader
                    .read_exact(&mut buf[..take])
                    .map_err(|e| e.to_string())?;
                for b in buf[..take].chunks_exact(self.depth) {
                    samples.push(match (self.float, self.depth) {
                        (false, 1) => (b[0] as f64 - 128.) / 128.,
                        (false, 2) => i16::from_le_bytes(b.try_into().unwrap()) as f64 / 32768.,
                        (false, 3) => {
                            i32::from_le_bytes([0, b[0], b[1], b[2]]) as f64 / 2147483648.
                        }
                        (false, 4) => {
                            i32::from_le_bytes(b.try_into().unwrap()) as f64 / 2147483648.
                        }
                        (true, 4) => f32::from_le_bytes(b.try_into().unwrap()) as f64,
                        (true, 8) => f64::from_le_bytes(b.try_into().unwrap()),
                        _ => unreachable!(),
                    });
                }
            }
        }
        Ok(samples)
    }

    pub fn write(
        &self,
        input: &mut File,
        mut output: File,
        pcm: &[f64],
        check: &dyn Fn() -> R<()>,
    ) -> R<()> {
        let io = |e: std::io::Error| e.to_string();
        if pcm.len() != self.frames * self.channels {
            return Err("AVI replacement length mismatch".into());
        }
        input.rewind().map_err(io)?;
        let mut buf = [0u8; 65536];
        loop {
            check()?;
            let read = input.read(&mut buf).map_err(io)?;
            if read == 0 {
                break;
            }
            output.write_all(&buf[..read]).map_err(io)?;
        }
        buf.fill(0);
        for span in &self.metadata {
            output.seek(SeekFrom::Start(span.start - 8)).map_err(io)?;
            output.write_all(b"JUNK").map_err(io)?;
            output.seek(SeekFrom::Start(span.start)).map_err(io)?;
            let mut left = span.len()?;
            while left > 0 {
                check()?;
                let take = left.min(buf.len());
                output.write_all(&buf[..take]).map_err(io)?;
                left -= take;
            }
        }
        let mut pos = 0;
        let mut bytes = Vec::new();
        for &span in &self.spans {
            output.seek(SeekFrom::Start(span.start)).map_err(io)?;
            let end = pos + span.len()? / self.depth;
            for chunk in pcm[pos..end].chunks(8192) {
                check()?;
                bytes.clear();
                for &x in chunk {
                    if self.float {
                        if self.depth == 8 {
                            bytes.extend(x.to_le_bytes());
                        } else {
                            bytes.extend((x as f32).to_le_bytes());
                        }
                    } else if self.depth == 1 {
                        // Microsoft RIFF WAVE WAVE_FORMAT_PCM (RFC 2361): 8-bit PCM is unsigned offset-binary [0, 255].
                        bytes.push((x * 128. + 128.).round().clamp(0., 255.) as u8);
                    } else {
                        // Microsoft RIFF WAVE WAVE_FORMAT_PCM: 16/24/32-bit PCM is signed two's-complement [-2^(N-1), 2^(N-1) - 1].
                        let scale = (1u64 << (self.depth * 8 - 1)) as f64;
                        let value = (x * scale).round().clamp(-scale, scale - 1.) as i32;
                        bytes.extend_from_slice(&value.to_le_bytes()[..self.depth]);
                    }
                }
                output.write_all(&bytes).map_err(io)?;
            }
            pos = end;
        }
        output.sync_all().map_err(io)
    }
}
