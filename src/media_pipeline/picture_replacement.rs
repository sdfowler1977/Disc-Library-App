//! One independently decodable replacement sample per presented picture.
//! Keep the original media clocks (including signed composition offsets),
//! display matrix, edits and auxiliary streams. Assign each picture its own
//! chunk so display-order writes need no buffering even with reordered PTS.

use super::*;

pub struct PictureReplacement {
    file: BufWriter<File>,
    brand: Vec<u8>,
    codec: [u8; 4],
    config: Vec<u8>,
    sizes: Vec<u32>,
    offsets: Vec<u64>,
    position: u64,
}

fn header(kind: &[u8; 4], data: &[u8]) -> R<Vec<u8>> {
    let mut body = data.to_vec();
    let end = if data.first() == Some(&1) { 20 } else { 12 };
    body.get_mut(4..end)
        .ok_or("Truncated timing header")?
        .fill(0);
    Ok(box_wrap(kind, &body))
}

impl PictureReplacement {
    pub fn new(output: File, brand: Mp4Brand, codec: [u8; 4], config: Vec<u8>) -> R<Self> {
        let mut file = BufWriter::new(output);
        let mut brand = build_ftyp(brand);
        if let Some(start) = brand.windows(4).position(|w| w == b"avc1") {
            brand[start..start + 4].copy_from_slice(&codec);
        }
        file.write_all(&brand)
            .and_then(|_| file.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0"))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            file,
            position: brand.len() as u64 + 16,
            brand,
            codec,
            config,
            sizes: Vec::new(),
            offsets: Vec::new(),
        })
    }

    pub fn picture(&mut self, bytes: &[u8]) -> R<()> {
        self.sizes
            .push(u32::try_from(bytes.len()).map_err(|_| "Picture exceeds movie sample size")?);
        self.offsets.push(self.position);
        self.file.write_all(bytes).map_err(|e| e.to_string())?;
        self.position = self
            .position
            .checked_add(bytes.len() as u64)
            .ok_or("Movie too large")?;
        Ok(())
    }

    fn video_description(&self, stsd: &[u8]) -> R<Vec<u8>> {
        let (_, (a, b)) = boxes(stsd.get(8..).ok_or("Missing picture description")?)
            .into_iter()
            .next()
            .ok_or("Missing video sample entry")?;
        let entry = &stsd[8 + a..8 + b];
        let mut visual = entry
            .get(..78)
            .ok_or("Incomplete video sample entry")?
            .to_vec();
        visual[8..24].fill(0);
        visual[42..74].fill(0);
        let depth: u16 = if self.codec == *b"b64a" { 32 } else { 24 };
        visual[74..76].copy_from_slice(&depth.to_be_bytes());
        if self.codec == *b"hvc1" {
            visual.extend(box_wrap(b"hvcC", &self.config));
        }
        for (tag, (x, y)) in boxes(&entry[78..]) {
            if matches!(
                &tag,
                b"pasp"
                    | b"clap"
                    | b"colr"
                    | b"mdcv"
                    | b"clli"
                    | b"fiel"
                    | b"st3d"
                    | b"sv3d"
                    | b"gama"
            ) {
                visual.extend(box_wrap(&tag, &entry[78 + x..78 + y]));
            } else if matches!(&tag, b"dvcC" | b"dvvC") {
                return Err(
                    "Dynamic HDR instructions cannot be transferred to replacement samples".into(),
                );
            }
        }
        let mut result = stsd[..8].to_vec();
        result.extend(box_wrap(&self.codec, &visual));
        Ok(box_wrap(b"stsd", &result))
    }

    fn tables(
        &mut self,
        source: &mut File,
        track: &Mp4Track,
        table: &[u8],
        check: &impl Fn() -> R<()>,
    ) -> R<Vec<u8>> {
        let stsd = required(table, b"stsd")?;
        if stsd.get(4..8) != Some(&1u32.to_be_bytes()) || find_box(table, b"senc").is_some() {
            return Err("Expected one unprotected sample description per track".into());
        }
        let mut out = if track.is_video() {
            self.video_description(stsd)?
        } else {
            sanitize_stsd(stsd, false)?
        };
        out.extend(box_wrap(b"stts", required(table, b"stts")?));
        if let Some(offsets) = find_box(table, b"ctts") {
            out.extend(box_wrap(b"ctts", offsets));
        }
        if track.is_video() {
            if self.sizes.len() != track.sizes.len() {
                return Err("Replacement frame count differs from reference".into());
            }
            let mut sizes = vec![0; self.sizes.len()];
            let count = u32::try_from(sizes.len()).map_err(|_| "Too many video samples")?;
            let mut chunks = vec![0; 4 + sizes.len() * 8];
            chunks[..4].copy_from_slice(&count.to_be_bytes());
            for (i, sample) in track.presentation_timeline()?.samples.iter().enumerate() {
                let j = sample.decode_index;
                sizes[j] = self.sizes[i];
                chunks[4 + 8 * j..12 + 8 * j].copy_from_slice(&self.offsets[i].to_be_bytes());
            }
            out.extend(write_stsz(&sizes));
            out.extend(write_stsc_single_chunk(1));
            out.extend(full_box(b"co64", 0, 0, &chunks));
        } else {
            let start = self.position;
            let mut data = Vec::new();
            for i in 0..track.sizes.len() {
                check()?;
                read_sample_into(source, track, i, &mut data)?;
                sanitize_track_sample(track, &mut data)?;
                if data.len() != track.sizes[i] as usize {
                    return Err("Auxiliary sample size changed".into());
                }
                self.file.write_all(&data).map_err(|e| e.to_string())?;
                self.position = self
                    .position
                    .checked_add(data.len() as u64)
                    .ok_or("Movie too large")?;
            }
            out.extend(write_stsz(&track.sizes));
            out.extend(write_stsc_single_chunk(track.sizes.len() as u32));
            out.extend(write_stco_or_co64(start, true));
            for tag in [b"stss", b"sgpd", b"sbgp"] {
                if let Some(body) = find_box(table, tag) {
                    out.extend(box_wrap(tag, body));
                }
            }
        }
        Ok(box_wrap(b"stbl", &out))
    }

    pub fn finish(mut self, path: &Path, yolo: bool, check: impl Fn() -> R<()>) -> R<()> {
        check()?;
        let tracks = read_tracks_budgeted(path, yolo)?;
        let moov = top_level_box_budgeted(path, b"moov", yolo)?;
        let moov = moov.as_slice();
        let original: Vec<_> = boxes(moov)
            .into_iter()
            .filter(|(tag, _)| tag == b"trak")
            .collect();
        if tracks.tracks().len() != original.len()
            || tracks.tracks().iter().filter(|t| t.is_video()).count() != 1
            || find_box(moov, b"mvex").is_some()
        {
            return Err("Fusion needs a finalized reference movie with one video track".into());
        }
        let mut source = File::open(path).map_err(|e| e.to_string())?;
        let mut movie = header(b"mvhd", required(moov, b"mvhd")?)?;
        for (t, (_, (a, b))) in tracks.tracks().iter().zip(original) {
            check()?;
            let trak = &moov[a..b];
            let mdia = required(trak, b"mdia")?;
            let minf = required(mdia, b"minf")?;
            let tables = self.tables(&mut source, t, required(minf, b"stbl")?, &check)?;
            let mut info = Vec::new();
            for (tag, (x, y)) in boxes(minf) {
                if matches!(&tag, b"vmhd" | b"smhd" | b"gmhd" | b"nmhd" | b"hmhd") {
                    info.extend(box_wrap(&tag, &minf[x..y]));
                }
            }
            info.extend(write_dinf());
            info.extend(tables);
            let mut media = header(b"mdhd", required(mdia, b"mdhd")?)?;
            media.extend(sanitize_hdlr(required(mdia, b"hdlr")?));
            media.extend(box_wrap(b"minf", &info));
            let mut body = header(b"tkhd", required(trak, b"tkhd")?)?;
            for tag in [b"edts", b"tref", b"tapt"] {
                if let Some(data) = find_box(trak, tag) {
                    body.extend(box_wrap(tag, data));
                }
            }
            body.extend(box_wrap(b"mdia", &media));
            movie.extend(box_wrap(b"trak", &body));
        }
        if let Some(chpl) = find_box(moov, b"udta").and_then(|b| find_box(b, b"chpl")) {
            movie.extend(box_wrap(b"udta", &box_wrap(b"chpl", chpl)));
        }
        let movie = box_wrap(b"moov", &movie);
        verify_clean_metadata(&movie)?;
        self.file.write_all(&movie).map_err(|e| e.to_string())?;
        let size = self.position - self.brand.len() as u64;
        self.file
            .seek(SeekFrom::Start(self.brand.len() as u64 + 8))
            .map_err(|e| e.to_string())?;
        self.file
            .write_all(&size.to_be_bytes())
            .and_then(|_| self.file.flush())
            .map_err(|e| e.to_string())
    }
}
