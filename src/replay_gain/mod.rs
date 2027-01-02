//! Container metadata edits. Only the enclosing lengths, tags and, for Ogg,
//! page framing can change. Encoded samples never pass through an encoder.
type R<T> = Result<T, String>;

mod id3;
pub use id3::elementary_body;
mod mp4;
mod ogg;

const KEYS: [&str; 4] = [
    "REPLAYGAIN_TRACK_GAIN",
    "REPLAYGAIN_TRACK_PEAK",
    "REPLAYGAIN_ALBUM_GAIN",
    "REPLAYGAIN_ALBUM_PEAK",
];

/// The album identity a tagging pass carries beside the gain tags.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Album {
    pub title: Option<String>,
    pub artist: Option<String>,
}

impl Album {
    /// The value of one slot, when the request names it.
    pub fn slot(&self, slot: Slot) -> Option<&str> {
        match slot {
            Slot::Title => self.title.as_deref(),
            Slot::Artist => self.artist.as_deref(),
        }
    }
}

/// The two album slots a container can carry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Slot {
    Title,
    Artist,
}

impl Slot {
    /// The container-native names each slot answers to. Vorbis comments and
    /// APEv2 items, ID3 text frames and MP4 items all spell them differently.
    fn matches(self, name: &str) -> bool {
        let name = name.trim().to_ascii_lowercase();
        match self {
            Self::Title => matches!(name.as_str(), "album" | "talb" | "\u{a9}alb"),
            Self::Artist => matches!(
                name.as_str(),
                "albumartist" | "album artist" | "album_artist" | "tpe2" | "aart"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tags {
    pub track_gain_db: Option<f64>,
    pub track_peak: Option<f64>,
    pub album_gain_db: Option<f64>,
    pub album_peak: Option<f64>,
}

impl Tags {
    /// Compare at the exact decimal precision used by the tag writer.
    pub fn matches_encoded(self, decoded: Tags) -> bool {
        self.entries().eq(decoded.entries())
    }

    fn entries(self) -> impl Iterator<Item = (&'static str, String)> {
        KEYS.into_iter()
            .zip([
                self.track_gain_db,
                self.track_peak,
                self.album_gain_db,
                self.album_peak,
            ])
            .enumerate()
            .filter_map(|(i, (key, value))| {
                let v = value?;
                let text = if i % 2 == 0 {
                    format!("{v:+.2} dB")
                } else {
                    format!("{v:.9}")
                };
                Some((key, text))
            })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Format {
    Wave,
    Aiff,
    Flac,
    Mpeg,
    Adts,
    Vorbis,
    OggOpus,
    OggFlac,
    Mp4,
}

impl Format {
    pub fn label(self) -> &'static str {
        match self {
            Self::Wave => "WAVE",
            Self::Aiff => "AIFF",
            Self::Flac => "FLAC",
            Self::Mpeg => "MPEG audio",
            Self::Adts => "ADTS",
            Self::Vorbis => "Ogg Vorbis",
            Self::OggOpus => "Ogg Opus",
            Self::OggFlac => "Ogg FLAC",
            Self::Mp4 => "MP4",
        }
    }
}

pub struct Edit {
    pub format: Format,
    pub saved: Tags,
    pub saved_album: Album,
    pub bytes: Vec<u8>,
}

struct Fields {
    saved: Tags,
    // None only inspects. Some(empty) strips the four fields.
    replacement: Option<Tags>,
    // The album identity to write. A slot the request leaves unset keeps the
    // tag the file already carries.
    album: Option<Album>,
    saved_album: Album,
}

impl Fields {
    /// Identify by exact field name, never by searching an opaque payload.
    fn consume(&mut self, name: &str, value: &str) -> R<bool> {
        let Some(index) = KEYS.iter().position(|key| key.eq_ignore_ascii_case(name)) else {
            return self.consume_album(name, value);
        };
        if self.replacement.is_some() {
            // Retagging and removal also repair malformed or duplicate values.
            return Ok(true);
        }
        let value = value.trim_matches('\0').trim();
        let gain = index % 2 == 0;
        let number = if gain && value.to_ascii_lowercase().ends_with("db") {
            value[..value.len() - 2].trim_end()
        } else {
            value
        };
        let v = number
            .parse::<f64>()
            .ok()
            .filter(|n| n.is_finite() && (gain || *n >= 0.0))
            .ok_or_else(|| format!("Invalid {} value", KEYS[index]))?;
        let slot = match index {
            0 => &mut self.saved.track_gain_db,
            1 => &mut self.saved.track_peak,
            2 => &mut self.saved.album_gain_db,
            _ => &mut self.saved.album_peak,
        };
        if slot.replace(v).is_some_and(|prior| prior != v) {
            return Err(format!("Conflicting {} values", KEYS[index]));
        }
        Ok(true)
    }

    /// The album identity travels under the name each container gives it.
    fn consume_album(&mut self, name: &str, value: &str) -> R<bool> {
        let Some(slot) = [Slot::Title, Slot::Artist]
            .into_iter()
            .find(|slot| slot.matches(name))
        else {
            return Ok(false);
        };
        if self.replaces(slot) {
            // A write replaces the identity the request names.
            return Ok(true);
        }
        let value = value.trim_matches('\0').trim();
        if value.is_empty() {
            return Ok(false);
        }
        let saved = match slot {
            Slot::Title => &mut self.saved_album.title,
            Slot::Artist => &mut self.saved_album.artist,
        };
        if saved.is_none() {
            *saved = Some(value.to_owned());
        }
        Ok(false)
    }

    /// True when the pass writes the named album slot.
    fn replaces(&self, slot: Slot) -> bool {
        self.replacement.is_some() && self.album_value(slot).is_some()
    }

    /// The album identity the request names, slot by slot.
    fn album_value(&self, slot: Slot) -> Option<&str> {
        self.album.as_ref().and_then(|album| album.slot(slot))
    }

    /// True when the pass writes an album field the file may not carry yet.
    fn writes_album(&self) -> bool {
        [Slot::Title, Slot::Artist]
            .into_iter()
            .any(|slot| self.album_value(slot).is_some())
    }

    fn additions(&self) -> impl Iterator<Item = (&'static str, String)> {
        self.replacement.unwrap_or_default().entries()
    }
}

/// Inspect with `None`, replace the four standard fields with `Some(tags)`,
/// or remove them with `Some(Tags::default())`. Unrelated fields are opaque.
/// An album identity is written beside the gain tags when the pass names one;
/// a slot it leaves unset keeps the tag the file already carries.
pub fn edit(data: &[u8], replacement: Option<Tags>, album: Option<&Album>) -> R<Edit> {
    if let Some(t) = replacement {
        if [t.track_gain_db, t.album_gain_db]
            .into_iter()
            .flatten()
            .any(|v| !v.is_finite())
            || [t.track_peak, t.album_peak]
                .into_iter()
                .flatten()
                .any(|v| !v.is_finite() || v < 0.0)
        {
            return Err("Invalid ReplayGain fields".into());
        }
    }
    if let Some(album) = album {
        for (field, value) in [
            ("album title", album.title.as_deref()),
            ("album artist", album.artist.as_deref()),
        ] {
            let Some(value) = value else { continue };
            if value.trim().is_empty() {
                return Err(format!("Empty {field}"));
            }
            if value.chars().any(|c| c.is_control()) {
                return Err(format!("Invalid {field}"));
            }
        }
    }
    let mut fields = Fields {
        saved: Tags::default(),
        replacement,
        album: album.cloned(),
        saved_album: Album::default(),
    };
    let (format, bytes) = if data.starts_with(b"fLaC") {
        (Format::Flac, flac(data, &mut fields)?)
    } else if data.starts_with(b"OggS") {
        ogg::comments(data, &mut fields)?
    } else if matches!(data.get(4..8), Some(b"ftyp" | b"moov" | b"free" | b"mdat")) {
        (Format::Mp4, mp4::metadata(data, &mut fields)?)
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WAVE") {
        (Format::Wave, chunks(data, &mut fields, true)?)
    } else if data.starts_with(b"FORM") && matches!(data.get(8..12), Some(b"AIFF" | b"AIFC")) {
        (Format::Aiff, chunks(data, &mut fields, false)?)
    } else {
        id3::elementary(data, &mut fields)?
    };
    Ok(Edit {
        format,
        bytes,
        saved: fields.saved,
        saved_album: fields.saved_album,
    })
}

fn length(n: usize) -> R<u32> {
    n.try_into()
        .map_err(|_| "Metadata exceeds the container size field".into())
}

fn chunks(data: &[u8], fields: &mut Fields, wave: bool) -> R<Vec<u8>> {
    let read = |b: &[u8]| {
        let n = b[..4].try_into().unwrap();
        (if wave {
            u32::from_le_bytes(n)
        } else {
            u32::from_be_bytes(n)
        }) as usize
    };
    let size = |n: usize| -> R<[u8; 4]> {
        Ok(if wave {
            length(n)?.to_le_bytes()
        } else {
            length(n)?.to_be_bytes()
        })
    };
    let end = read(&data[4..])
        .checked_add(8)
        .ok_or("Chunk size overflow")?;
    if end < 12 || end > data.len() {
        return Err("Invalid audio container size".into());
    }
    let mut at = 12;
    let mut tag = None;
    let mut sound = false;
    let mut block_align = None;
    let mut pcm_bytes = 0;
    while at < end {
        let header = data[..end]
            .get(at..at + 8)
            .ok_or("Truncated chunk header")?;
        let n = read(&header[4..]);
        let next = (at + 8)
            .checked_add(n)
            .filter(|v| *v <= end)
            .ok_or("Truncated audio chunk")?;
        let body = &data[at + 8..next];
        let padded = next + (n & 1);
        if padded > end {
            return Err("Missing audio chunk padding".into());
        }
        let id = &header[..4];
        if id.eq_ignore_ascii_case(b"id3 ") {
            if tag
                .replace((at, padded, id3::embedded(body, fields)?))
                .is_some()
            {
                return Err("Multiple ID3 chunks".into());
            }
        } else if wave && id == b"fmt " {
            if n < 16 || block_align.is_some() {
                return Err("Invalid WAVE format chunk".into());
            }
            let channels = u16::from_le_bytes(body[2..4].try_into().unwrap()) as usize;
            let bits = u16::from_le_bytes(body[14..16].try_into().unwrap()) as usize;
            let stride = u16::from_le_bytes(body[12..14].try_into().unwrap()) as usize;
            let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            if stride == 0 || stride != channels * bits.div_ceil(8) || rate == 0 {
                return Err("Invalid WAVE block alignment or rate".into());
            }
            block_align = Some(stride);
        } else if (wave && id == b"data") || (!wave && id == b"SSND") {
            if sound || n == 0 {
                return Err("Expected one nonempty audio chunk".into());
            }
            sound = true;
            pcm_bytes = n;
        }
        at = padded;
    }
    if !sound || wave && !block_align.is_some_and(|n| pcm_bytes % n == 0) {
        return Err("Missing or incomplete audio frames".into());
    }
    if fields.replacement.is_none() {
        return Ok(Vec::new());
    }
    let (before, after, payload) = match tag {
        Some(t) => t,
        None => (end, end, id3::new_tag(fields)?),
    };
    let mut out = data[..before].to_vec();
    if !payload.is_empty() {
        let id = if before < end {
            &data[before..before + 4]
        } else if wave {
            b"id3 "
        } else {
            b"ID3 "
        };
        out.extend_from_slice(id);
        out.extend_from_slice(&size(payload.len())?);
        out.extend_from_slice(&payload);
        if payload.len() % 2 == 1 {
            out.push(0);
        }
    }
    out.extend_from_slice(&data[after..end]);
    let bytes = size(out.len() - 8)?;
    out[4..8].copy_from_slice(&bytes);
    out.extend_from_slice(&data[end..]);
    Ok(out)
}

fn take<'a>(input: &mut &'a [u8], n: usize) -> R<&'a [u8]> {
    let (value, rest) = input.split_at_checked(n).ok_or("Truncated metadata")?;
    *input = rest;
    Ok(value)
}

fn word(input: &mut &[u8]) -> R<usize> {
    Ok(u32::from_le_bytes(take(input, 4)?.try_into().unwrap()) as usize)
}

fn comments(mut input: &[u8], fields: &mut Fields) -> R<Vec<u8>> {
    let vendor_len = word(&mut input)?;
    let vendor = take(&mut input, vendor_len)?;
    let mut out = Vec::new();
    out.extend_from_slice(&length(vendor.len())?.to_le_bytes());
    out.extend_from_slice(vendor);
    let pos = out.len();
    out.extend_from_slice(&[0; 4]);
    let mut count = 0;
    for _ in 0..word(&mut input)? {
        let n = word(&mut input)?;
        let field = take(&mut input, n)?;
        if let Ok(text) = std::str::from_utf8(field) {
            if let Some((key, value)) = text.split_once('=') {
                if fields.consume(key, value)? {
                    continue;
                }
            }
        }
        out.extend_from_slice(&length(n)?.to_le_bytes());
        out.extend_from_slice(field);
        count += 1;
    }
    for (key, value) in fields.additions() {
        let field = format!("{key}={value}");
        out.extend_from_slice(&length(field.len())?.to_le_bytes());
        out.extend_from_slice(field.as_bytes());
        count += 1;
    }
    for (slot, key) in [(Slot::Title, "ALBUM"), (Slot::Artist, "ALBUMARTIST")] {
        let Some(value) = fields.album_value(slot) else {
            continue;
        };
        let field = format!("{key}={value}");
        out.extend_from_slice(&length(field.len())?.to_le_bytes());
        out.extend_from_slice(field.as_bytes());
        count += 1;
    }
    out[pos..pos + 4].copy_from_slice(&length(count)?.to_le_bytes());
    out.extend_from_slice(input);
    Ok(out)
}

fn comment_block(out: &mut Vec<u8>, last: bool, body: &[u8]) -> R<()> {
    if body.len() > 0xff_ffff {
        return Err("FLAC comments exceed the 24-bit block length".into());
    }
    out.push(if last { 0x84 } else { 4 });
    out.extend_from_slice(&length(body.len())?.to_be_bytes()[1..]);
    out.extend_from_slice(body);
    Ok(())
}

fn flac(data: &[u8], fields: &mut Fields) -> R<Vec<u8>> {
    let mut input = &data[4..];
    let mut out = b"fLaC".to_vec();
    let mut found = false;
    let mut first = true;
    loop {
        let header = take(&mut input, 4)?;
        let kind = header[0] & 0x7f;
        let last = header[0] & 0x80 != 0;
        let n = u32::from_be_bytes([0, header[1], header[2], header[3]]) as usize;
        let body = take(&mut input, n)?;
        if first != (kind == 0) || first && n != 34 || kind == 127 {
            return Err("Invalid FLAC metadata header".into());
        }
        first = false;
        let offset = out.len();
        if kind == 4 {
            if found {
                return Err("Duplicate FLAC comment block".into());
            }
            found = true;
            let payload = comments(body, fields)?;
            comment_block(&mut out, last, &payload)?;
        } else {
            out.extend_from_slice(header);
            out.extend_from_slice(body);
        }
        if last {
            if !found && (fields.additions().next().is_some() || fields.writes_album()) {
                out[offset] &= 0x7f;
                comment_block(&mut out, true, &comments(&[0; 8], fields)?)?;
            }
            break;
        }
    }
    if input.is_empty() {
        return Err("Missing FLAC frames".into());
    }
    if fields.replacement.is_some() {
        out.extend_from_slice(input);
    } else {
        out.clear();
    }
    Ok(out)
}
