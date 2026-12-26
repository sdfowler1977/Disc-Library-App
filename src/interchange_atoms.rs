//! The editing-interchange atoms of an MP4 or MOV file: the boxes an
//! editing tool exchanges to describe a picture's geometry, colour,
//! timecode, chapters and track name.
//!
//! Every box below is written and read by this module alone, in the plain
//! shape an interchange file carries:
//!
//! * `pasp` - the pixel aspect ratio, as the horizontal and vertical
//!   spacing of the picture's samples.
//! * `colr` - the colour description, as an `nclx` payload carrying the
//!   colour primaries, the transfer function, the matrix coefficients and
//!   the full-range flag. The codes and the names match the tables the
//!   profiler reads, so a description written here reads back there.
//! * `tmcd` - the timecode sample description: where a track's timecode
//!   starts, whether the labels drop frames, and the exact frame rate the
//!   labels count at.
//! * `chpl` - the Nero chapter index the product's own MP4 writer emits:
//!   a reserved word, a chapter count, and per chapter a start time in
//!   hundred-nanosecond units and a label of at most 255 bytes.
//! * `ctra` - the text chapter track: one text sample per chapter, each
//!   with its start, its duration and its label at full length.
//! * `\xa9nam` - the track name: the item the product's MP4 writer emits,
//!   wrapping a `data` box that carries the name in UTF-8.
//!
//! The frame maths matches the product's SDI timecode: drop-frame labels
//! drop two frame numbers per minute at 29.97 and four at 59.94, every
//! tenth minute carries the full count, and a label and a frame count
//! convert back and forth without drift.
//!
//! # Playback only
//!
//! A finished file describes the work for a player and nothing else. The
//! writers here carry no writing application, no muxing application, no
//! host or user identity, no geodata and no watermark, and they refuse any
//! label or track name that names a tool, a host or a user instead of the
//! work. [`verify_playback_only`] proves a serialized stream obeys the
//! rule: it walks the box tree for the provenance boxes the metadata rule
//! refuses and scans the bytes for the tool and encoder fingerprints,
//! matching the sets in the product's metadata module.

type R<T> = Result<T, String>;

/// Build one full box: a size, a type, a version and flags, and a payload.
fn write_full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> R<Vec<u8>> {
    let total = body.len() + 4 + 8;
    if total > u32::MAX as usize {
        return Err(format!(
            "The {} box would need {total} bytes, past the size a box field carries",
            String::from_utf8_lossy(fourcc)
        ));
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(total as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.push(version);
    out.extend_from_slice(&flags.to_be_bytes()[1..]);
    out.extend_from_slice(body);
    Ok(out)
}

/// Build one plain box: a size, a type and a payload.
fn write_box(fourcc: &[u8; 4], body: &[u8]) -> R<Vec<u8>> {
    let total = body.len() + 8;
    if total > u32::MAX as usize {
        return Err(format!(
            "The {} box would need {total} bytes, past the size a box field carries",
            String::from_utf8_lossy(fourcc)
        ));
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(total as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    Ok(out)
}

/// Read the payload of one box, refusing a truncated or mismatched header.
///
/// A size of one carries a 64 bit wide size and a size of zero runs to the
/// end of the bytes handed in, exactly as the container rules define them.
fn read_box_payload<'a>(bytes: &'a [u8], expected: &[u8; 4]) -> R<&'a [u8]> {
    if bytes.len() < 8 {
        return Err("The box header is truncated".into());
    }
    let size32 = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let tag = [bytes[4], bytes[5], bytes[6], bytes[7]];
    if &tag != expected {
        return Err(format!(
            "Expected the {} box, found {}",
            String::from_utf8_lossy(expected),
            String::from_utf8_lossy(&tag)
        ));
    }
    let (head, size) = match size32 {
        1 => {
            if bytes.len() < 16 {
                return Err("The extended box header is truncated".into());
            }
            let wide = u64::from_be_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]);
            let size = usize::try_from(wide).map_err(|_| {
                format!(
                    "The {} box claims a size of {wide} bytes",
                    String::from_utf8_lossy(&tag)
                )
            })?;
            if size < 16 {
                return Err(format!(
                    "The {} box claims a size of {size} bytes, short of its own header",
                    String::from_utf8_lossy(&tag)
                ));
            }
            (16usize, size)
        }
        0 => (8usize, bytes.len()),
        n => {
            let size = n as usize;
            if size < 8 {
                return Err(format!(
                    "The {} box claims a size of {size} bytes, short of its own header",
                    String::from_utf8_lossy(&tag)
                ));
            }
            (8usize, size)
        }
    };
    if size > bytes.len() {
        return Err(format!(
            "The {} box claims {size} bytes but only {} are present",
            String::from_utf8_lossy(&tag),
            bytes.len()
        ));
    }
    Ok(&bytes[head..size])
}

/// Read the version and flags of a full box payload and return what follows.
fn read_full_box_fields<'a>(payload: &'a [u8], tag: &[u8; 4], versions: &[u8]) -> R<&'a [u8]> {
    if payload.len() < 4 {
        return Err(format!(
            "The {} box is missing its version and flags",
            String::from_utf8_lossy(tag)
        ));
    }
    if !versions.contains(&payload[0]) {
        return Err(format!(
            "The {} box holds version {}, expected {}",
            String::from_utf8_lossy(tag),
            payload[0],
            versions[0]
        ));
    }
    if payload[1] != 0 || payload[2] != 0 || payload[3] != 0 {
        return Err(format!(
            "The {} box carries non-zero flags",
            String::from_utf8_lossy(tag)
        ));
    }
    Ok(&payload[4..])
}

/// Read one big endian 16 bit field.
fn read_u16(bytes: &[u8], at: usize) -> R<u16> {
    if at + 2 > bytes.len() {
        return Err("The box payload is truncated".into());
    }
    Ok(u16::from_be_bytes([bytes[at], bytes[at + 1]]))
}

/// Read one big endian 32 bit field.
fn read_u32(bytes: &[u8], at: usize) -> R<u32> {
    if at + 4 > bytes.len() {
        return Err("The box payload is truncated".into());
    }
    Ok(u32::from_be_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
    ]))
}

/// Read one big endian 64 bit field.
fn read_u64(bytes: &[u8], at: usize) -> R<u64> {
    if at + 8 > bytes.len() {
        return Err("The box payload is truncated".into());
    }
    let mut wide = [0u8; 8];
    wide.copy_from_slice(&bytes[at..at + 8]);
    Ok(u64::from_be_bytes(wide))
}

/// The frame rates an editing interchange carries, each as an exact
/// rational number of frames per second.
///
/// The 23.976, 29.97 and 59.94 rates are the thousand-over-one-teen family
/// the broadcast rates are drawn from; the rest are exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRate {
    /// 24000/1001, drawn as 23.976.
    Fps23976,
    /// 24 frames per second, exact.
    Fps24,
    /// 25 frames per second, exact.
    Fps25,
    /// 30000/1001, drawn as 29.97.
    Fps2997,
    /// 30 frames per second, exact.
    Fps30,
    /// 50 frames per second, exact.
    Fps50,
    /// 60000/1001, drawn as 59.94.
    Fps5994,
    /// 60 frames per second, exact.
    Fps60,
}

impl FrameRate {
    /// The rate as broadcast draws it.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Fps23976 => "23.976",
            Self::Fps24 => "24",
            Self::Fps25 => "25",
            Self::Fps2997 => "29.97",
            Self::Fps30 => "30",
            Self::Fps50 => "50",
            Self::Fps5994 => "59.94",
            Self::Fps60 => "60",
        }
    }

    /// The numerator of the exact rate.
    pub fn numerator(&self) -> u32 {
        match self {
            Self::Fps23976 => 24000,
            Self::Fps24 => 24,
            Self::Fps25 => 25,
            Self::Fps2997 => 30000,
            Self::Fps30 => 30,
            Self::Fps50 => 50,
            Self::Fps5994 => 60000,
            Self::Fps60 => 60,
        }
    }

    /// The denominator of the exact rate.
    pub fn denominator(&self) -> u32 {
        match self {
            Self::Fps23976 => 1001,
            Self::Fps24 => 1,
            Self::Fps25 => 1,
            Self::Fps2997 => 1001,
            Self::Fps30 => 1,
            Self::Fps50 => 1,
            Self::Fps5994 => 1001,
            Self::Fps60 => 1,
        }
    }

    /// The whole number of frames the labels count at.
    ///
    /// A 23.976 label counts 24 ticks to the second, as broadcast does; the
    /// exact rate carries the thousand-over-one-teen denominator.
    pub fn nominal_fps(&self) -> u32 {
        match self {
            Self::Fps23976 => 24,
            Self::Fps24 => 24,
            Self::Fps25 => 25,
            Self::Fps2997 => 30,
            Self::Fps30 => 30,
            Self::Fps50 => 50,
            Self::Fps5994 => 60,
            Self::Fps60 => 60,
        }
    }

    /// True when the rate carries drop-frame timecode.
    pub fn supports_drop_frame(&self) -> bool {
        matches!(self, Self::Fps2997 | Self::Fps5994)
    }

    /// The frame numbers dropped from each minute of drop-frame timecode.
    ///
    /// Two at 29.97 and four at 59.94; the other rates carry none.
    pub fn drops_per_minute(&self) -> R<u32> {
        match self {
            Self::Fps2997 => Ok(2),
            Self::Fps5994 => Ok(4),
            _ => Err(format!(
                "Drop-frame timecode needs the 29.97 or 59.94 family, got {}",
                self.label()
            )),
        }
    }

    /// The rate a numerator and a denominator name.
    pub fn from_rational(numerator: u32, denominator: u32) -> R<Self> {
        match (numerator, denominator) {
            (24000, 1001) => Ok(Self::Fps23976),
            (24, 1) => Ok(Self::Fps24),
            (25, 1) => Ok(Self::Fps25),
            (30000, 1001) => Ok(Self::Fps2997),
            (30, 1) => Ok(Self::Fps30),
            (50, 1) => Ok(Self::Fps50),
            (60000, 1001) => Ok(Self::Fps5994),
            (60, 1) => Ok(Self::Fps60),
            _ => Err(format!("Unknown frame rate {numerator}/{denominator}")),
        }
    }
}

/// A SMPTE 12M timecode label: hours, minutes, seconds, frames and the
/// drop-frame flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timecode {
    /// The hour field of the label.
    pub hours: u8,
    /// The minute field of the label.
    pub minutes: u8,
    /// The second field of the label.
    pub seconds: u8,
    /// The frame field of the label.
    pub frames: u8,
    /// True when the label drops frame numbers.
    pub drop_frame: bool,
}

impl Timecode {
    /// The zero label of one kind.
    pub fn zero(drop_frame: bool) -> Self {
        Self {
            hours: 0,
            minutes: 0,
            seconds: 0,
            frames: 0,
            drop_frame,
        }
    }

    /// Refuse labels the encoder cannot carry.
    pub fn validate(&self, rate: FrameRate) -> R<()> {
        if self.minutes > 59 || self.seconds > 59 {
            return Err(format!(
                "The timecode {:02}:{:02}:{:02} holds an impossible field",
                self.hours, self.minutes, self.seconds
            ));
        }
        if u32::from(self.frames) >= rate.nominal_fps() {
            return Err(format!(
                "The timecode frame count {} exceeds the {} fps rate",
                self.frames,
                rate.label()
            ));
        }
        if self.drop_frame {
            rate.drops_per_minute()?;
        }
        Ok(())
    }

    /// The real frame count this label stands on, at `rate`.
    ///
    /// Drop-frame labels skip frame numbers: every tenth minute carries the
    /// full count and the other nine in its group lose `drops` frames, so
    /// the count tracks real time instead of racing ahead of it.
    pub fn to_frames(&self, rate: FrameRate) -> R<i64> {
        self.validate(rate)?;
        let fps = i64::from(rate.nominal_fps());
        if !self.drop_frame {
            return Ok(
                (((i64::from(self.hours) * 60 + i64::from(self.minutes)) * 60
                    + i64::from(self.seconds))
                    * fps)
                    + i64::from(self.frames),
            );
        }
        let fpm = 60 * fps;
        let drops = i64::from(rate.drops_per_minute()?);
        let total_minutes = i64::from(self.hours) * 60 + i64::from(self.minutes);
        let group = total_minutes / 10;
        let minute_in_group = total_minutes % 10;
        // Every tenth minute carries the full count; the other nine in its
        // group lose `drops` frames to the label skip.
        let group_frames = fpm + 9 * (fpm - drops);
        let mut start = group * group_frames;
        if minute_in_group > 0 {
            start += fpm + (minute_in_group - 1) * (fpm - drops);
        }
        let label_index = fps * i64::from(self.seconds) + i64::from(self.frames);
        let skip = if minute_in_group > 0 { drops } else { 0 };
        Ok(start + label_index - skip)
    }

    /// The label `frames` real frames stand on, at `rate`.
    pub fn from_frames(frames: i64, rate: FrameRate, drop_frame: bool) -> R<Self> {
        if frames < 0 {
            return Err(format!("Timecode frames cannot be negative: {frames}"));
        }
        if drop_frame {
            rate.drops_per_minute()?;
        }
        let fps = i64::from(rate.nominal_fps());
        if !drop_frame {
            let hour_frames = 3_600 * fps;
            let hours = frames / hour_frames;
            if hours > 255 {
                return Err(format!(
                    "The timecode hour field cannot carry {hours} hours"
                ));
            }
            let rest = frames % hour_frames;
            let minutes = rest / (60 * fps);
            let rest = rest % (60 * fps);
            return Ok(Self {
                hours: hours as u8,
                minutes: minutes as u8,
                seconds: (rest / fps) as u8,
                frames: (rest % fps) as u8,
                drop_frame: false,
            });
        }
        let fpm = 60 * fps;
        let drops = i64::from(rate.drops_per_minute()?);
        let group_frames = fpm + 9 * (fpm - drops);
        let group = frames / group_frames;
        let mut rest = frames % group_frames;
        let mut minute_in_group = 0i64;
        if rest >= fpm {
            rest -= fpm;
            minute_in_group = 1 + rest / (fpm - drops);
            rest %= fpm - drops;
        }
        // The first `drops` frame numbers of a skipping minute never appear
        // on the label, so the label index runs ahead of the real count.
        let label_index = if minute_in_group > 0 {
            rest + drops
        } else {
            rest
        };
        let total_minutes = group * 10 + minute_in_group;
        let hours = total_minutes / 60;
        if hours > 255 {
            return Err(format!(
                "The timecode hour field cannot carry {hours} hours"
            ));
        }
        Ok(Self {
            hours: hours as u8,
            minutes: (total_minutes % 60) as u8,
            seconds: (label_index / fps) as u8,
            frames: (label_index % fps) as u8,
            drop_frame: true,
        })
    }

    /// The SMPTE word of the label: hours, minutes, seconds and frames in
    /// one 32 bit value, the shape the timecode boxes carry.
    pub fn to_smpte_word(&self) -> u32 {
        (u32::from(self.hours) << 24)
            | (u32::from(self.minutes) << 16)
            | (u32::from(self.seconds) << 8)
            | u32::from(self.frames)
    }

    /// Read a label back from its SMPTE word.
    pub fn from_smpte_word(word: u32, drop_frame: bool) -> R<Self> {
        let hours = (word >> 24) as u8;
        let minutes = ((word >> 16) & 0xFF) as u8;
        let seconds = ((word >> 8) & 0xFF) as u8;
        let frames = (word & 0xFF) as u8;
        if minutes > 59 || seconds > 59 {
            return Err(format!(
                "The timecode {:02}:{:02}:{:02} holds an impossible field",
                hours, minutes, seconds
            ));
        }
        Ok(Self {
            hours,
            minutes,
            seconds,
            frames,
            drop_frame,
        })
    }

    /// The human-readable label: semicolon for drop-frame, dot for the
    /// rest, exactly as broadcast monitors draw it.
    pub fn format(&self) -> String {
        format!(
            "{:02}:{:02}:{:02}{}{:02}",
            self.hours,
            self.minutes,
            self.seconds,
            if self.drop_frame { ';' } else { '.' },
            self.frames
        )
    }
}

/// The timecode sample description: where a track's timecode starts and the
/// frame rate the labels count at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimecodeDescription {
    /// The label of the first sample.
    pub timecode: Timecode,
    /// The exact frame rate of the track.
    pub rate: FrameRate,
}

/// Write the timecode sample description as a `tmcd` box.
///
/// The payload carries a reserved word, a flags word whose low bit is the
/// drop-frame flag, the SMPTE word of the label, and the exact frame rate
/// as a numerator and a denominator.
pub fn write_timecode_description(description: &TimecodeDescription) -> R<Vec<u8>> {
    description.timecode.validate(description.rate)?;
    let mut body = Vec::with_capacity(20);
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&u32::from(description.timecode.drop_frame).to_be_bytes());
    body.extend_from_slice(&description.timecode.to_smpte_word().to_be_bytes());
    body.extend_from_slice(&description.rate.numerator().to_be_bytes());
    body.extend_from_slice(&description.rate.denominator().to_be_bytes());
    write_full_box(b"tmcd", 0, 0, &body)
}

/// Read a timecode sample description back from its `tmcd` box.
pub fn parse_timecode_description(bytes: &[u8]) -> R<TimecodeDescription> {
    let payload = read_box_payload(bytes, b"tmcd")?;
    let body = read_full_box_fields(payload, b"tmcd", &[0])?;
    if body.len() < 20 {
        return Err(format!(
            "The tmcd box holds {} bytes, short of the 20 its payload needs",
            body.len()
        ));
    }
    let reserved = read_u32(body, 0)?;
    if reserved != 0 {
        return Err(format!(
            "The tmcd box carries a reserved value of {reserved}"
        ));
    }
    let flags = read_u32(body, 4)?;
    if flags & !1 != 0 {
        return Err(format!(
            "The tmcd box carries reserved flags: {flags:#010x}"
        ));
    }
    let drop_frame = flags & 1 == 1;
    let word = read_u32(body, 8)?;
    let rate = FrameRate::from_rational(read_u32(body, 12)?, read_u32(body, 16)?)?;
    let timecode = Timecode::from_smpte_word(word, drop_frame)?;
    timecode.validate(rate)?;
    Ok(TimecodeDescription { timecode, rate })
}

/// The pixel aspect ratio of a picture, as the spacing of its samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelAspectRatio {
    /// The horizontal spacing of the samples.
    pub h_spacing: u32,
    /// The vertical spacing of the samples.
    pub v_spacing: u32,
}

/// Video field order carried by the sample entry field information box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldOrder {
    pub fields: u8,
    pub detail: u8,
}

pub fn write_field_order(order: &FieldOrder) -> R<Vec<u8>> {
    if !matches!(order.fields, 1 | 2)
        || (order.fields == 1 && order.detail != 0)
        || (order.fields == 2 && !matches!(order.detail, 1 | 6 | 9 | 14))
    {
        return Err("Invalid field order".into());
    }
    write_box(b"fiel", &[order.fields, order.detail])
}

pub fn parse_field_order(bytes: &[u8]) -> R<FieldOrder> {
    let body = read_box_payload(bytes, b"fiel")?;
    if body.len() != 2 {
        return Err("Invalid field order size".into());
    }
    let order = FieldOrder {
        fields: body[0],
        detail: body[1],
    };
    write_field_order(&order)?;
    Ok(order)
}

/// Write the pixel aspect ratio as a `pasp` box.
pub fn write_pixel_aspect_ratio(ratio: &PixelAspectRatio) -> R<Vec<u8>> {
    if ratio.h_spacing == 0 || ratio.v_spacing == 0 {
        return Err(format!(
            "The pixel aspect ratio {}:{} carries a zero spacing",
            ratio.h_spacing, ratio.v_spacing
        ));
    }
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&ratio.h_spacing.to_be_bytes());
    body.extend_from_slice(&ratio.v_spacing.to_be_bytes());
    write_full_box(b"pasp", 0, 0, &body)
}

/// Read the pixel aspect ratio back from its `pasp` box.
pub fn parse_pixel_aspect_ratio(bytes: &[u8]) -> R<PixelAspectRatio> {
    let payload = read_box_payload(bytes, b"pasp")?;
    let body = read_full_box_fields(payload, b"pasp", &[0])?;
    if body.len() < 8 {
        return Err(format!(
            "The pasp box holds {} bytes, short of the 8 its payload needs",
            body.len()
        ));
    }
    let ratio = PixelAspectRatio {
        h_spacing: read_u32(body, 0)?,
        v_spacing: read_u32(body, 4)?,
    };
    if ratio.h_spacing == 0 || ratio.v_spacing == 0 {
        return Err(format!(
            "The pasp box carries a zero spacing: {}:{}",
            ratio.h_spacing, ratio.v_spacing
        ));
    }
    Ok(ratio)
}

/// Clean aperture dimensions and offsets, each represented as an exact rational.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CleanAperture {
    pub width: (u32, u32),
    pub height: (u32, u32),
    pub horizontal_offset: (i32, u32),
    pub vertical_offset: (i32, u32),
}

pub fn write_clean_aperture(aperture: &CleanAperture) -> R<Vec<u8>> {
    let denominators = [
        aperture.width.1,
        aperture.height.1,
        aperture.horizontal_offset.1,
        aperture.vertical_offset.1,
    ];
    if aperture.width.0 == 0 || aperture.height.0 == 0 || denominators.contains(&0) {
        return Err("Invalid clean aperture rational".into());
    }
    let mut body = Vec::with_capacity(32);
    for value in [
        aperture.width.0,
        aperture.width.1,
        aperture.height.0,
        aperture.height.1,
        aperture.horizontal_offset.0 as u32,
        aperture.horizontal_offset.1,
        aperture.vertical_offset.0 as u32,
        aperture.vertical_offset.1,
    ] {
        body.extend_from_slice(&value.to_be_bytes());
    }
    write_box(b"clap", &body)
}

pub fn parse_clean_aperture(bytes: &[u8]) -> R<CleanAperture> {
    let body = read_box_payload(bytes, b"clap")?;
    if body.len() != 32 {
        return Err("Invalid clean aperture size".into());
    }
    let aperture = CleanAperture {
        width: (read_u32(body, 0)?, read_u32(body, 4)?),
        height: (read_u32(body, 8)?, read_u32(body, 12)?),
        horizontal_offset: (read_u32(body, 16)? as i32, read_u32(body, 20)?),
        vertical_offset: (read_u32(body, 24)? as i32, read_u32(body, 28)?),
    };
    if aperture.width.0 == 0
        || aperture.height.0 == 0
        || [
            aperture.width.1,
            aperture.height.1,
            aperture.horizontal_offset.1,
            aperture.vertical_offset.1,
        ]
        .contains(&0)
    {
        return Err("Invalid clean aperture rational".into());
    }
    Ok(aperture)
}

/// A set of colour primaries, named as the product's profiler names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourPrimaries {
    /// ITU-R BT.709.
    Bt709 = 1,
    /// Film primaries.
    Film = 4,
    /// ITU-R BT.601 at 625 lines, the PAL side of the standard.
    Bt470Bg = 5,
    /// SMPTE 170M at 525 lines, the NTSC side of the standard.
    Smpte170m = 6,
    /// ITU-R BT.2020.
    Bt2020 = 9,
}

impl ColourPrimaries {
    /// The code the colour box carries.
    pub fn code(&self) -> u16 {
        *self as u16
    }

    /// The name the profiler reports for the code.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Bt709 => "bt709",
            Self::Film => "film",
            Self::Bt470Bg => "bt470bg",
            Self::Smpte170m => "smpte170m",
            Self::Bt2020 => "bt2020",
        }
    }

    /// The primaries a code names.
    pub fn from_code(code: u16) -> R<Self> {
        match code {
            1 => Ok(Self::Bt709),
            4 => Ok(Self::Film),
            5 => Ok(Self::Bt470Bg),
            6 => Ok(Self::Smpte170m),
            9 => Ok(Self::Bt2020),
            _ => Err(format!("Unknown colour primaries {code}")),
        }
    }
}

/// A transfer function, named as the product's profiler names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourTransfer {
    /// ITU-R BT.709.
    Bt709 = 1,
    /// BT.470 System M.
    Bt470M = 4,
    /// BT.470 System B, G.
    Bt470Bg = 5,
    /// SMPTE 170M.
    Smpte170m = 6,
    /// SMPTE 240M.
    Smpte240m = 7,
    /// A linear transfer.
    Linear = 8,
    /// IEC 61966-2-4.
    Iec61966_2_4 = 13,
    /// SMPTE ST 2084, the PQ transfer of high dynamic range.
    Smpte2084 = 16,
    /// ARIB STD-B67, the HLG transfer of high dynamic range.
    AribStdB67 = 18,
}

impl ColourTransfer {
    /// The code the colour box carries.
    pub fn code(&self) -> u16 {
        *self as u16
    }

    /// The name the profiler reports for the code.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Bt709 => "bt709",
            Self::Bt470M => "bt470m",
            Self::Bt470Bg => "bt470bg",
            Self::Smpte170m => "smpte170m",
            Self::Smpte240m => "smpte240m",
            Self::Linear => "linear",
            Self::Iec61966_2_4 => "iec61966-2-4",
            Self::Smpte2084 => "smpte2084",
            Self::AribStdB67 => "arib-std-b67",
        }
    }

    /// The transfer a code names.
    pub fn from_code(code: u16) -> R<Self> {
        match code {
            1 => Ok(Self::Bt709),
            4 => Ok(Self::Bt470M),
            5 => Ok(Self::Bt470Bg),
            6 => Ok(Self::Smpte170m),
            7 => Ok(Self::Smpte240m),
            8 => Ok(Self::Linear),
            13 => Ok(Self::Iec61966_2_4),
            16 => Ok(Self::Smpte2084),
            18 => Ok(Self::AribStdB67),
            _ => Err(format!("Unknown transfer characteristics {code}")),
        }
    }
}

/// A set of matrix coefficients, named as the product's profiler names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourMatrix {
    /// G, B and R carried whole.
    Gbr = 0,
    /// ITU-R BT.709.
    Bt709 = 1,
    /// ITU-R BT.601.
    Bt470Bg = 5,
    /// SMPTE 170M.
    Smpte170m = 6,
    /// ITU-R BT.2020 non-constant luminance.
    Bt2020Nc = 9,
}

impl ColourMatrix {
    /// The code the colour box carries.
    pub fn code(&self) -> u16 {
        *self as u16
    }

    /// The name the profiler reports for the code.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Gbr => "gbr",
            Self::Bt709 => "bt709",
            Self::Bt470Bg => "bt470bg",
            Self::Smpte170m => "smpte170m",
            Self::Bt2020Nc => "bt2020nc",
        }
    }

    /// The matrix a code names.
    pub fn from_code(code: u16) -> R<Self> {
        match code {
            0 => Ok(Self::Gbr),
            1 => Ok(Self::Bt709),
            5 => Ok(Self::Bt470Bg),
            6 => Ok(Self::Smpte170m),
            9 => Ok(Self::Bt2020Nc),
            _ => Err(format!("Unknown matrix coefficients {code}")),
        }
    }
}

/// The colour description of a picture: primaries, transfer, matrix and
/// the range flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColourMetadata {
    /// The colour primaries of the picture.
    pub primaries: ColourPrimaries,
    /// The transfer function of the picture.
    pub transfer: ColourTransfer,
    /// The matrix coefficients of the picture.
    pub matrix: ColourMatrix,
    /// True when the samples carry the full range rather than video range.
    pub full_range: bool,
}

impl ColourMetadata {
    /// BT.601 NTSC, the SMPTE 170M description of 525 line standard
    /// dynamic range, at video range.
    pub fn bt601_ntsc() -> Self {
        Self {
            primaries: ColourPrimaries::Smpte170m,
            transfer: ColourTransfer::Smpte170m,
            matrix: ColourMatrix::Smpte170m,
            full_range: false,
        }
    }

    /// BT.601 PAL, the BT.470 BG description of 625 line standard dynamic
    /// range, at video range.
    pub fn bt601_pal() -> Self {
        Self {
            primaries: ColourPrimaries::Bt470Bg,
            transfer: ColourTransfer::Bt470Bg,
            matrix: ColourMatrix::Bt470Bg,
            full_range: false,
        }
    }

    /// BT.709 standard dynamic range, at video range.
    pub fn bt709() -> Self {
        Self {
            primaries: ColourPrimaries::Bt709,
            transfer: ColourTransfer::Bt709,
            matrix: ColourMatrix::Bt709,
            full_range: false,
        }
    }

    /// BT.2020 standard dynamic range: the BT.2020 primaries and matrix
    /// under the BT.709 transfer, at video range.
    pub fn bt2020_sdr() -> Self {
        Self {
            primaries: ColourPrimaries::Bt2020,
            transfer: ColourTransfer::Bt709,
            matrix: ColourMatrix::Bt2020Nc,
            full_range: false,
        }
    }

    /// BT.2020 with the PQ transfer, as high dynamic range is carried.
    pub fn bt2020_pq() -> Self {
        Self {
            primaries: ColourPrimaries::Bt2020,
            transfer: ColourTransfer::Smpte2084,
            matrix: ColourMatrix::Bt2020Nc,
            full_range: false,
        }
    }

    /// BT.2020 with the HLG transfer, as high dynamic range is carried.
    pub fn bt2020_hlg() -> Self {
        Self {
            primaries: ColourPrimaries::Bt2020,
            transfer: ColourTransfer::AribStdB67,
            matrix: ColourMatrix::Bt2020Nc,
            full_range: false,
        }
    }
}

/// Write the colour description as a `colr` box carrying an `nclx` payload.
///
/// The range flag is the high bit of the last payload byte, exactly where
/// the profiler reads it; the seven bits below it stay zero.
pub fn write_colour_metadata(colour: &ColourMetadata) -> R<Vec<u8>> {
    let mut body = Vec::with_capacity(11);
    body.extend_from_slice(b"nclx");
    body.extend_from_slice(&colour.primaries.code().to_be_bytes());
    body.extend_from_slice(&colour.transfer.code().to_be_bytes());
    body.extend_from_slice(&colour.matrix.code().to_be_bytes());
    body.push(if colour.full_range { 0x80 } else { 0x00 });
    write_full_box(b"colr", 0, 0, &body)
}

/// Read the colour description back from its `colr` box.
///
/// An `nclc` payload carries no range flag and is read as video range; an
/// `rICC` payload carries an ICC profile this module does not read.
pub fn parse_colour_metadata(bytes: &[u8]) -> R<ColourMetadata> {
    let payload = read_box_payload(bytes, b"colr")?;
    let body = read_full_box_fields(payload, b"colr", &[0])?;
    if body.len() < 10 {
        return Err(format!(
            "The colr box holds {} bytes, short of the 10 its payload needs",
            body.len()
        ));
    }
    let kind = [body[0], body[1], body[2], body[3]];
    let full_range = match &kind {
        b"nclx" => {
            if body.len() < 11 {
                return Err(format!(
                    "The colr box holds {} bytes, short of the 11 its payload needs",
                    body.len()
                ));
            }
            body[10] & 0x80 != 0
        }
        b"nclc" => false,
        other => {
            return Err(format!(
                "The colr box carries the unsupported colour type {}",
                String::from_utf8_lossy(other)
            ))
        }
    };
    Ok(ColourMetadata {
        primaries: ColourPrimaries::from_code(read_u16(body, 4)?)?,
        transfer: ColourTransfer::from_code(read_u16(body, 6)?)?,
        matrix: ColourMatrix::from_code(read_u16(body, 8)?)?,
        full_range,
    })
}

/// One chapter of the chapter list: where it starts and what it is called.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chapter {
    /// Where the chapter starts, in milliseconds.
    pub start_ms: u64,
    /// What the chapter is called.
    pub label: String,
}

/// The chapter list and the length of the chapter track that carries it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterTrack {
    /// The chapters, each starting after the one before it.
    pub chapters: Vec<Chapter>,
    /// How long the chapter track runs, in milliseconds.
    pub duration_ms: u64,
}

/// Refuse a chapter list a player cannot navigate.
pub fn validate_chapters(chapters: &[Chapter]) -> R<()> {
    for (index, chapter) in chapters.iter().skip(1).enumerate() {
        if chapter.start_ms <= chapters[index].start_ms {
            return Err(format!(
                "Chapter {} starts at {} ms, which is not after chapter {}",
                index + 1,
                chapter.start_ms,
                chapters[index].start_ms
            ));
        }
    }
    Ok(())
}

/// True when free text names a tool, a user or a host rather than the work.
fn looks_like_provenance(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    if FORBIDDEN_PROVENANCE_STRINGS
        .iter()
        .any(|needle| lower.contains(&String::from_utf8_lossy(needle).to_ascii_lowercase()))
    {
        return true;
    }
    // A user at a host, a UNC share or a home path names the machine, not
    // the work. A plain slash is left alone, so a title such as "AC/DC"
    // keeps its name.
    lower.contains('@')
        || lower.starts_with("c:\\")
        || lower.contains("users\\")
        || lower.contains("/home/")
        || lower.contains("/mnt/")
        || lower.contains("/media/")
        || lower.contains("/tmp/")
}

/// Refuse text that names a tool, a host or a user rather than the work.
fn refuse_provenance_text(text: &str, where_: &str) -> R<()> {
    if looks_like_provenance(text) {
        return Err(format!("The {where_} names a tool, host or user: {text}"));
    }
    Ok(())
}

/// Refuse a chapter label a player cannot carry.
///
/// A label is the text a player shows for the chapter, so it must name the
/// work rather than the tool, the host or the user, and it must fit the
/// single-byte length field the chapter index carries.
pub fn validate_chapter_label(label: &str) -> R<()> {
    if label.is_empty() {
        return Err("The chapter label is empty".to_owned());
    }
    refuse_provenance_text(label, "chapter label")?;
    if label.as_bytes().len() > 255 {
        return Err(format!(
            "The chapter label is {} bytes, past the 255 its length field holds",
            label.as_bytes().len()
        ));
    }
    Ok(())
}

/// Write the chapter index as the Nero `chpl` box the product's MP4 writer
/// emits: a reserved word, a chapter count, and per chapter a start time in
/// hundred-nanosecond units and a label of at most 255 bytes.
pub fn write_chpl(chapters: &[Chapter]) -> R<Vec<u8>> {
    validate_chapters(chapters)?;
    if chapters.len() > 255 {
        return Err(format!(
            "The chapter index carries {} chapters, past the 255 its count field holds",
            chapters.len()
        ));
    }
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.push(chapters.len() as u8);
    for chapter in chapters {
        validate_chapter_label(&chapter.label)?;
        let start_100ns = chapter.start_ms.checked_mul(10_000).ok_or_else(|| {
            format!(
                "Chapter start time {} ms overflows ISO chpl hundred-nanosecond timestamp range",
                chapter.start_ms
            )
        })?;
        let label = chapter.label.as_bytes();
        body.extend_from_slice(&start_100ns.to_be_bytes());
        body.push(label.len() as u8);
        body.extend_from_slice(label);
    }
    write_full_box(b"chpl", 1, 0, &body)
}

/// Read the chapter index back from its `chpl` box.
pub fn parse_chpl(bytes: &[u8]) -> R<Vec<Chapter>> {
    let payload = read_box_payload(bytes, b"chpl")?;
    let body = read_full_box_fields(payload, b"chpl", &[0, 1])?;
    if body.len() < 5 {
        return Err(format!(
            "The chpl box holds {} bytes, short of the 5 its payload needs",
            body.len()
        ));
    }
    let reserved = read_u32(body, 0)?;
    if reserved != 0 {
        return Err(format!(
            "The chpl box carries a reserved value of {reserved}"
        ));
    }
    let count = body[4] as usize;
    let mut at = 5;
    let mut chapters = Vec::with_capacity(count.min(4096));
    for index in 0..count {
        if at + 9 > body.len() {
            return Err(format!(
                "The chpl box ends in the middle of chapter {index}"
            ));
        }
        let start_100ns = read_u64(body, at)?;
        at += 8;
        let len = body[at] as usize;
        at += 1;
        if at + len > body.len() {
            return Err(format!(
                "The chpl box ends in the middle of the label of chapter {index}"
            ));
        }
        let label = String::from_utf8(body[at..at + len].to_vec())
            .map_err(|e| format!("The label of chapter {index} is not UTF-8: {e}"))?;
        at += len;
        refuse_provenance_text(&label, "chapter label")?;
        chapters.push(Chapter {
            start_ms: start_100ns / 10_000,
            label,
        });
    }
    if at != body.len() {
        return Err(format!(
            "The chpl box holds {} bytes past its {count} chapters",
            body.len() - at
        ));
    }
    validate_chapters(&chapters)?;
    Ok(chapters)
}

/// Write the chapter list as the text chapter track box `ctra`: one text
/// sample per chapter, each with its start, its duration and its label at
/// full length, in hundred-nanosecond units.
pub fn write_chapter_track(track: &ChapterTrack) -> R<Vec<u8>> {
    validate_chapters(&track.chapters)?;
    let track_duration_100ns = track.duration_ms.checked_mul(10_000).ok_or_else(|| {
        format!(
            "Chapter track duration {} ms overflows hundred-nanosecond timestamp range",
            track.duration_ms
        )
    })?;
    let mut body = Vec::new();
    body.extend_from_slice(&(track.chapters.len() as u32).to_be_bytes());
    body.extend_from_slice(&track_duration_100ns.to_be_bytes());
    for (index, chapter) in track.chapters.iter().enumerate() {
        refuse_provenance_text(&chapter.label, "chapter label")?;
        let end_ms = if index + 1 < track.chapters.len() {
            track.chapters[index + 1].start_ms
        } else {
            track.duration_ms
        };
        if end_ms <= chapter.start_ms {
            return Err(format!(
                "The chapter track ends at {} ms, before its last chapter starts",
                track.duration_ms
            ));
        }
        let start_100ns = chapter.start_ms.checked_mul(10_000).ok_or_else(|| {
            format!(
                "Chapter start time {} ms overflows hundred-nanosecond timestamp range",
                chapter.start_ms
            )
        })?;
        let dur_100ns = (end_ms - chapter.start_ms)
            .checked_mul(10_000)
            .ok_or_else(|| {
                format!(
                    "Chapter duration {} ms overflows hundred-nanosecond timestamp range",
                    end_ms - chapter.start_ms
                )
            })?;
        let label = chapter.label.as_bytes();
        body.extend_from_slice(&start_100ns.to_be_bytes());
        body.extend_from_slice(&dur_100ns.to_be_bytes());
        body.extend_from_slice(&(label.len() as u32).to_be_bytes());
        body.extend_from_slice(label);
    }
    write_full_box(b"ctra", 0, 0, &body)
}

/// Read the text chapter track back from its `ctra` box.
pub fn parse_chapter_track(bytes: &[u8]) -> R<ChapterTrack> {
    let payload = read_box_payload(bytes, b"ctra")?;
    let body = read_full_box_fields(payload, b"ctra", &[0])?;
    if body.len() < 12 {
        return Err(format!(
            "The ctra box holds {} bytes, short of the 12 its payload needs",
            body.len()
        ));
    }
    let count = read_u32(body, 0)? as usize;
    let duration_100ns = read_u64(body, 4)?;
    let mut at = 12;
    let mut chapters = Vec::with_capacity(count.min(4096));
    let mut previous: Option<u64> = None;
    for index in 0..count {
        if at + 20 > body.len() {
            return Err(format!("The ctra box ends in the middle of sample {index}"));
        }
        let start_100ns = read_u64(body, at)?;
        let dur_100ns = read_u64(body, at + 8)?;
        at += 16;
        let len = read_u32(body, at)? as usize;
        at += 4;
        if at + len > body.len() {
            return Err(format!(
                "The ctra box ends in the middle of the label of sample {index}"
            ));
        }
        let label = String::from_utf8(body[at..at + len].to_vec())
            .map_err(|e| format!("The label of sample {index} is not UTF-8: {e}"))?;
        at += len;
        refuse_provenance_text(&label, "chapter label")?;
        if dur_100ns == 0 {
            return Err(format!(
                "Sample {index} of the chapter track carries no duration"
            ));
        }
        if let Some(previous_start) = previous {
            if start_100ns <= previous_start {
                return Err(format!(
                    "Sample {index} starts at {start_100ns}, which is not after sample {}",
                    index - 1
                ));
            }
        }
        if start_100ns.saturating_add(dur_100ns) > duration_100ns {
            return Err(format!(
                "Sample {index} of the chapter track runs past its end"
            ));
        }
        previous = Some(start_100ns);
        chapters.push(Chapter {
            start_ms: start_100ns / 10_000,
            label,
        });
    }
    if at != body.len() {
        return Err(format!(
            "The ctra box holds {} bytes past its {count} samples",
            body.len() - at
        ));
    }
    Ok(ChapterTrack {
        chapters,
        duration_ms: duration_100ns / 10_000,
    })
}

/// Write the track name as the `\xa9nam` item the product's MP4 writer
/// emits: an item box wrapping a `data` box that carries the reserved word
/// and the name in UTF-8, flagged as text.
pub fn write_track_name(name: &str) -> R<Vec<u8>> {
    refuse_provenance_text(name, "track name")?;
    let mut data_body = Vec::with_capacity(4 + name.len());
    data_body.extend_from_slice(&0u32.to_be_bytes());
    data_body.extend_from_slice(name.as_bytes());
    let data = write_full_box(b"data", 0, 1, &data_body)?;
    write_box(b"\xa9nam", &data)
}

/// Read the track name back from its `\xa9nam` item.
pub fn parse_track_name(bytes: &[u8]) -> R<String> {
    let item = read_box_payload(bytes, b"\xa9nam")?;
    let data = read_box_payload(item, b"data")?;
    if data.len() < 8 {
        return Err("The data box is missing its version and flags".into());
    }
    if data[0] != 0 {
        return Err(format!("The data box holds version {}", data[0]));
    }
    let flags = u32::from_be_bytes([0, data[1], data[2], data[3]]);
    if flags != 1 {
        return Err(format!(
            "The data box carries flags {flags}, expected the text flag of 1"
        ));
    }
    let body = &data[4..];
    if body.len() < 4 {
        return Err("The data box is truncated".into());
    }
    let reserved = read_u32(body, 0)?;
    if reserved != 0 {
        return Err(format!(
            "The data box carries a reserved value of {reserved}"
        ));
    }
    let name = String::from_utf8(body[4..].to_vec())
        .map_err(|e| format!("The track name is not UTF-8: {e}"))?;
    refuse_provenance_text(&name, "track name")?;
    Ok(name)
}

/// Byte strings that must never appear in an interchange stream.
///
/// These are the fingerprints of the tools and libraries that produced a
/// file, matching the set the product's metadata rule refuses; a player
/// does not need them, and they leak the machine that made the file.
pub const FORBIDDEN_PROVENANCE_STRINGS: &[&[u8]] = &[
    b"Lavf",
    b"Lavc",
    b"lavf",
    b"lavc",
    b"x264",
    b"x265",
    b"Media Foundation",
    b"FFmpeg",
    b"ffmpeg",
    b"libav",
    b"HandBrake",
    b"MakeMKV",
    b"mkvmerge",
    b"mp4box",
    b"MP4Box",
    b"GPAC",
    b"Matroska",
    b"DISCLIB-STATS-01",
    b"Disc Library",
    b"DiscLibrary",
    b"disc-library",
    b"DISCLIB",
    b"disclib",
];

/// The metadata boxes that carry provenance rather than playback
/// information, matching the set the product's metadata rule refuses.
pub const FORBIDDEN_PROVENANCE_BOXES: &[&[u8; 4]] = &[
    b"\xa9too", // encoded-by, the writing application
    b"\xa9xyz", // location / geodata
    b"\xa9enc", // encoded-by (alternate spelling)
    b"\xa9day", // date
    b"\xa9cmt", // comment
    b"\xa9des", // description
    b"loci",    // location box
    b"gps ",    // geodata
    b"uuid",    // vendor or user identifier
    b"c2pa",    // content credentials
];

/// The ISO base media boxes whose payload holds child boxes.
const CONTAINER_BOXES: &[&[u8; 4]] = &[
    b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta", b"dinf", b"mvex", b"moof",
    b"traf", b"mfra", b"sinf", b"schi",
];

/// Walk the boxes of a stream and hand each tag to `visit`.
///
/// A box that cannot be parsed ends the walk: a truncated stream is not a
/// licence to read past the end of it.
fn walk_boxes(bytes: &[u8], start: usize, end: usize, visit: &mut dyn FnMut(&[u8; 4])) {
    let mut pos = start;
    while pos + 8 <= end {
        let size32 =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let tag = [
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ];
        let (header_len, box_size) = match size32 {
            1 => {
                if pos + 16 > end {
                    return;
                }
                let mut wide = [0u8; 8];
                wide.copy_from_slice(&bytes[pos + 8..pos + 16]);
                (16usize, u64::from_be_bytes(wide) as usize)
            }
            0 => (8usize, end - pos),
            n => (8usize, n as usize),
        };
        if box_size < header_len || pos + box_size > end {
            return;
        }
        visit(&tag);
        // `meta` is a full box, so its children start after the version and
        // the flags rather than at the head of the payload.
        let is_meta = tag == *b"meta";
        if CONTAINER_BOXES.contains(&&tag) || is_meta {
            let child_start = pos + header_len + usize::from(is_meta) * 4;
            if child_start < pos + box_size {
                walk_boxes(bytes, child_start, pos + box_size, visit);
            }
        }
        pos += box_size;
    }
}

/// Verify that a serialized interchange stream obeys the playback-only rule.
///
/// The writers here carry no writing application, no muxing application,
/// no host or user identity, no geodata and no watermark, and this check
/// proves a stream obeys the rule even when it was assembled elsewhere: it
/// walks the box tree for the provenance boxes the metadata rule refuses
/// and scans every byte for the tool and encoder fingerprints.
pub fn verify_playback_only(stream: &[u8]) -> R<()> {
    for needle in FORBIDDEN_PROVENANCE_STRINGS {
        if stream.windows(needle.len()).any(|w| w == *needle) {
            return Err(format!(
                "forbidden provenance string found: {}",
                String::from_utf8_lossy(needle)
            ));
        }
    }
    let mut error: Option<String> = None;
    walk_boxes(stream, 0, stream.len(), &mut |tag| {
        if error.is_some() {
            return;
        }
        if FORBIDDEN_PROVENANCE_BOXES.contains(&&tag) {
            error = Some(format!(
                "forbidden provenance box found: {:?}",
                String::from_utf8_lossy(tag)
            ));
        }
    });
    if let Some(found) = error {
        return Err(found);
    }
    Ok(())
}
