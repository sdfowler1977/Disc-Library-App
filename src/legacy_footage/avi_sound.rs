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
        if frames == 0 {
            return Err("Empty AVI audio track".into());
        }
        let end = file.metadata().map_err(|e| e.to_string())?.len();
        let header = MediaSpan { start: 0, end }.prefix::<12>(file)?;
        if 8 + u64::from(u32le(&header, 4)?) != end {
            return Err("Expected a single complete AVI segment".into());
        }
        let mut metadata = Vec::new();
        avi_chunks(file, MediaSpan { start: 12, end }, |file, tag, span| {
            if matches!(
                tag,
                b"ISFT" | b"ICMT" | b"IDIT" | b"ID3 " | b"ID32" | b"JUNK"
            ) || (tag == b"LIST" && &avi_list(file, span)?.0 == b"INFO")
            {
                budget.push(&mut metadata, span)?;
            }
            Ok(())
        })?;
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
                        bytes.push((x * 128. + 128.).round() as u8);
                    } else {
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
