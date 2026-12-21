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
        refuse_provenance_text(&chapter.label, "chapter label")?;
        let label = chapter.label.as_bytes();
        if label.len() > 255 {
            return Err(format!(
                "The chapter label is {} bytes, past the 255 its length field holds",
                label.len()
            ));
        }
        body.extend_from_slice(&chapter.start_ms.saturating_mul(10_000).to_be_bytes());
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
    let mut body = Vec::new();
    body.extend_from_slice(&(track.chapters.len() as u32).to_be_bytes());
    body.extend_from_slice(&track.duration_ms.saturating_mul(10_000).to_be_bytes());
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
        let label = chapter.label.as_bytes();
        body.extend_from_slice(&chapter.start_ms.saturating_mul(10_000).to_be_bytes());
        body.extend_from_slice(
            &(end_ms - chapter.start_ms)
                .saturating_mul(10_000)
                .to_be_bytes(),
        );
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

// ---------------------------------------------------------------------------
// Extended NLE interchange atoms: reel names, markers, ISO 639-2 language
// tags, XMP packets, CMX 3600 EDL metadata, MXF KLV metadata, and unified
// MP4/MOV container read/write.
// ---------------------------------------------------------------------------

/// One timeline marker carried by an NLE interchange stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Marker {
    /// Start position of the marker, in milliseconds.
    pub start_ms: u64,
    /// Duration of the marker span, in milliseconds (zero for a point marker).
    pub duration_ms: u64,
    /// Short name or heading of the marker.
    pub name: String,
    /// Editorial note attached to the marker.
    pub note: String,
    /// Colour tag (e.g. "green", "red", "blue", "yellow").
    pub color: String,
}

/// Write a list of NLE timeline markers into an `mrkr` full box.
pub fn write_markers(markers: &[Marker]) -> R<Vec<u8>> {
    let count = u32::try_from(markers.len()).map_err(|_| "Too many markers for mrkr box")?;
    let mut body = Vec::new();
    body.extend_from_slice(&count.to_be_bytes());
    for marker in markers {
        refuse_provenance_text(&marker.name, "marker name")?;
        refuse_provenance_text(&marker.note, "marker note")?;
        refuse_provenance_text(&marker.color, "marker color")?;
        let name = marker.name.as_bytes();
        let note = marker.note.as_bytes();
        let color = marker.color.as_bytes();
        let name_len = u16::try_from(name.len()).map_err(|_| "Marker name exceeds 65535 bytes")?;
        let note_len = u16::try_from(note.len()).map_err(|_| "Marker note exceeds 65535 bytes")?;
        let color_len =
            u16::try_from(color.len()).map_err(|_| "Marker color exceeds 65535 bytes")?;
        body.extend_from_slice(&marker.start_ms.saturating_mul(10_000).to_be_bytes());
        body.extend_from_slice(&marker.duration_ms.saturating_mul(10_000).to_be_bytes());
        body.extend_from_slice(&name_len.to_be_bytes());
        body.extend_from_slice(name);
        body.extend_from_slice(&note_len.to_be_bytes());
        body.extend_from_slice(note);
        body.extend_from_slice(&color_len.to_be_bytes());
        body.extend_from_slice(color);
    }
    write_full_box(b"mrkr", 0, 0, &body)
}

/// Parse timeline markers back from an `mrkr` full box.
pub fn parse_markers(bytes: &[u8]) -> R<Vec<Marker>> {
    let payload = read_box_payload(bytes, b"mrkr")?;
    let body = read_full_box_fields(payload, b"mrkr", &[0])?;
    if body.len() < 4 {
        return Err("The mrkr box is truncated".into());
    }
    let count = read_u32(body, 0)? as usize;
    let mut at = 4usize;
    let mut out = Vec::with_capacity(count.min(4096));
    for index in 0..count {
        if at + 16 > body.len() {
            return Err(format!("The mrkr box ends inside marker {index}"));
        }
        let start_100ns = read_u64(body, at)?;
        let dur_100ns = read_u64(body, at + 8)?;
        at += 16;
        let read_str = |at: &mut usize, field: &str| -> R<String> {
            let len = read_u16(body, *at)? as usize;
            *at += 2;
            if *at + len > body.len() {
                return Err(format!("The mrkr box ends inside {field} of marker {index}"));
            }
            let text = String::from_utf8(body[*at..*at + len].to_vec())
                .map_err(|e| format!("Invalid UTF-8 in marker {field}: {e}"))?;
            *at += len;
            refuse_provenance_text(&text, field)?;
            Ok(text)
        };
        let name = read_str(&mut at, "marker name")?;
        let note = read_str(&mut at, "marker note")?;
        let color = read_str(&mut at, "marker color")?;
        out.push(Marker {
            start_ms: start_100ns / 10_000,
            duration_ms: dur_100ns / 10_000,
            name,
            note,
            color,
        });
    }
    if at != body.len() {
        return Err(format!(
            "The mrkr box holds {} trailing bytes",
            body.len() - at
        ));
    }
    Ok(out)
}

/// Write a reel / tape name into a `reel` full box.
pub fn write_reel_name(reel: &str) -> R<Vec<u8>> {
    let trimmed = reel.trim();
    if trimmed.is_empty() {
        return Err("Reel name cannot be empty".into());
    }
    refuse_provenance_text(trimmed, "reel name")?;
    let bytes = trimmed.as_bytes();
    let len = u32::try_from(bytes.len()).map_err(|_| "Reel name too large")?;
    let mut body = Vec::with_capacity(4 + bytes.len());
    body.extend_from_slice(&len.to_be_bytes());
    body.extend_from_slice(bytes);
    write_full_box(b"reel", 0, 0, &body)
}

/// Read a reel / tape name back from a `reel` full box.
pub fn parse_reel_name(bytes: &[u8]) -> R<String> {
    let payload = read_box_payload(bytes, b"reel")?;
    let body = read_full_box_fields(payload, b"reel", &[0])?;
    if body.len() < 4 {
        return Err("The reel box is truncated".into());
    }
    let len = read_u32(body, 0)? as usize;
    if body.len() != 4 + len {
        return Err("The reel box length disagrees with its payload".into());
    }
    let text = String::from_utf8(body[4..].to_vec())
        .map_err(|e| format!("Reel name is not UTF-8: {e}"))?;
    if text.trim().is_empty() {
        return Err("Reel name cannot be empty".into());
    }
    refuse_provenance_text(&text, "reel name")?;
    Ok(text)
}

/// Parse an ISO 639-2 three-letter (or common ISO 639-1 two-letter) language
/// tag into a three-byte lowercase ASCII code.
pub fn parse_language_code(code: &str) -> R<[u8; 3]> {
    let lower = code.trim().to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "en" => "eng",
        "es" => "spa",
        "fr" => "fra",
        "de" => "deu",
        "it" => "ita",
        "ja" => "jpn",
        "pt" => "por",
        "zh" => "zho",
        "ko" => "kor",
        "ru" => "rus",
        other => other,
    };
    let bytes = mapped.as_bytes();
    if bytes.len() != 3 || !bytes.iter().all(u8::is_ascii_lowercase) {
        return Err(format!(
            "Language tag must be a 3-letter ISO 639-2 code, got {code:?}"
        ));
    }
    Ok([bytes[0], bytes[1], bytes[2]])
}

/// Pack a three-letter lowercase ISO 639-2 code into the 15-bit ISO/QuickTime
/// `mdhd` language field.
pub fn pack_iso639_2(lang: &[u8; 3]) -> u16 {
    let c = |b: u8| -> u16 { u16::from(b.saturating_sub(0x60) & 0x1F) };
    (c(lang[0]) << 10) | (c(lang[1]) << 5) | c(lang[2])
}

/// Unpack a 15-bit ISO/QuickTime `mdhd` language field into three ASCII bytes.
pub fn unpack_iso639_2(packed: u16) -> [u8; 3] {
    let out = [
        ((packed >> 10) as u8 & 0x1F).saturating_add(0x60),
        ((packed >> 5) as u8 & 0x1F).saturating_add(0x60),
        (packed as u8 & 0x1F).saturating_add(0x60),
    ];
    if out.iter().all(u8::is_ascii_lowercase) {
        out
    } else {
        *b"und"
    }
}

/// Format a three-byte ISO 639-2 code as a lowercase UTF-8 string.
pub fn format_language_code(lang: &[u8; 3]) -> String {
    String::from_utf8_lossy(lang).into_owned()
}

/// Write an ISO 639-2 language tag into a `lang` full box.
pub fn write_language_tag(lang: &[u8; 3]) -> R<Vec<u8>> {
    if !lang.iter().all(u8::is_ascii_lowercase) {
        return Err("Language code must be three lowercase ASCII letters".into());
    }
    let mut body = Vec::with_capacity(5);
    body.extend_from_slice(&pack_iso639_2(lang).to_be_bytes());
    body.extend_from_slice(lang);
    write_full_box(b"lang", 0, 0, &body)
}

/// Read an ISO 639-2 language tag back from a `lang` full box.
pub fn parse_language_tag(bytes: &[u8]) -> R<[u8; 3]> {
    let payload = read_box_payload(bytes, b"lang")?;
    let body = read_full_box_fields(payload, b"lang", &[0])?;
    if body.len() != 5 {
        return Err("The lang box payload must hold 5 bytes".into());
    }
    let packed = read_u16(body, 0)?;
    let ascii = [body[2], body[3], body[4]];
    if !ascii.iter().all(u8::is_ascii_lowercase) || unpack_iso639_2(packed) != ascii {
        return Err("The lang box carries an invalid language code".into());
    }
    Ok(ascii)
}

/// Complete playback-safe NLE interchange metadata bundle carried across MP4,
/// QuickTime MOV, XMP, MXF, and EDL paths.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InterchangeMetadata {
    pub pixel_aspect_ratio: Option<PixelAspectRatio>,
    pub clean_aperture: Option<CleanAperture>,
    pub colour: Option<ColourMetadata>,
    pub field_order: Option<FieldOrder>,
    pub timecode: Option<TimecodeDescription>,
    pub chapters: Vec<Chapter>,
    pub chapter_duration_ms: Option<u64>,
    pub track_name: Option<String>,
    pub reel_name: Option<String>,
    pub language: Option<[u8; 3]>,
    pub markers: Vec<Marker>,
}

impl InterchangeMetadata {
    /// True when no interchange field is populated.
    pub fn is_empty(&self) -> bool {
        self.pixel_aspect_ratio.is_none()
            && self.clean_aperture.is_none()
            && self.colour.is_none()
            && self.field_order.is_none()
            && self.timecode.is_none()
            && self.chapters.is_empty()
            && self.chapter_duration_ms.is_none()
            && self.track_name.is_none()
            && self.reel_name.is_none()
            && self.language.is_none()
            && self.markers.is_empty()
    }

    /// Validate every populated field against interchange and playback-only rules.
    pub fn validate(&self) -> R<()> {
        if let Some(ratio) = &self.pixel_aspect_ratio {
            write_pixel_aspect_ratio(ratio)?;
        }
        if let Some(aperture) = &self.clean_aperture {
            write_clean_aperture(aperture)?;
        }
        if let Some(order) = &self.field_order {
            write_field_order(order)?;
        }
        if let Some(tc) = &self.timecode {
            tc.timecode.validate(tc.rate)?;
        }
        if !self.chapters.is_empty() {
            validate_chapters(&self.chapters)?;
            for ch in &self.chapters {
                refuse_provenance_text(&ch.label, "chapter label")?;
            }
        }
        if let Some(name) = &self.track_name {
            refuse_provenance_text(name, "track name")?;
        }
        if let Some(reel) = &self.reel_name {
            write_reel_name(reel)?;
        }
        if let Some(lang) = &self.language {
            write_language_tag(lang)?;
        }
        if !self.markers.is_empty() {
            write_markers(&self.markers)?;
        }
        Ok(())
    }

    /// Fill any missing fields in `self` from `fallback`.
    pub fn merge_missing(&mut self, fallback: &InterchangeMetadata) {
        if self.pixel_aspect_ratio.is_none() {
            self.pixel_aspect_ratio = fallback.pixel_aspect_ratio;
        }
        if self.clean_aperture.is_none() {
            self.clean_aperture = fallback.clean_aperture;
        }
        if self.colour.is_none() {
            self.colour = fallback.colour;
        }
        if self.field_order.is_none() {
            self.field_order = fallback.field_order;
        }
        if self.timecode.is_none() {
            self.timecode = fallback.timecode;
        }
        if self.chapters.is_empty() && !fallback.chapters.is_empty() {
            self.chapters = fallback.chapters.clone();
        }
        if self.chapter_duration_ms.is_none() {
            self.chapter_duration_ms = fallback.chapter_duration_ms;
        }
        if self.track_name.is_none() {
            self.track_name = fallback.track_name.clone();
        }
        if self.reel_name.is_none() {
            self.reel_name = fallback.reel_name.clone();
        }
        if self.language.is_none() {
            self.language = fallback.language;
        }
        if self.markers.is_empty() && !fallback.markers.is_empty() {
            self.markers = fallback.markers.clone();
        }
    }
}

fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

fn xml_unescape(input: &str) -> String {
    input
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn xml_attr(fragment: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=\"");
    let start = fragment.find(&needle)? + needle.len();
    let end = fragment[start..].find('"')?;
    Some(xml_unescape(&fragment[start..start + end]))
}

fn xml_elem_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)?;
    Some(xml_unescape(&xml[start..start + end]))
}

fn xmp_time_format(rate: FrameRate, drop_frame: bool) -> &'static str {
    match (rate, drop_frame) {
        (FrameRate::Fps23976, _) => "23976Timecode",
        (FrameRate::Fps24, _) => "24Timecode",
        (FrameRate::Fps25, _) => "25Timecode",
        (FrameRate::Fps2997, true) => "2997DropTimecode",
        (FrameRate::Fps2997, false) => "2997NonDropTimecode",
        (FrameRate::Fps30, _) => "30Timecode",
        (FrameRate::Fps50, _) => "50Timecode",
        (FrameRate::Fps5994, true) => "5994DropTimecode",
        (FrameRate::Fps5994, false) => "5994NonDropTimecode",
        (FrameRate::Fps60, _) => "60Timecode",
    }
}

fn parse_xmp_time_format(format: &str) -> R<(FrameRate, bool)> {
    match format {
        "23976Timecode" => Ok((FrameRate::Fps23976, false)),
        "24Timecode" => Ok((FrameRate::Fps24, false)),
        "25Timecode" => Ok((FrameRate::Fps25, false)),
        "2997DropTimecode" => Ok((FrameRate::Fps2997, true)),
        "2997NonDropTimecode" => Ok((FrameRate::Fps2997, false)),
        "30Timecode" => Ok((FrameRate::Fps30, false)),
        "50Timecode" => Ok((FrameRate::Fps50, false)),
        "5994DropTimecode" => Ok((FrameRate::Fps5994, true)),
        "5994NonDropTimecode" => Ok((FrameRate::Fps5994, false)),
        "60Timecode" => Ok((FrameRate::Fps60, false)),
        other => Err(format!("Unknown XMP timecode format: {other}")),
    }
}

/// Parse a formatted timecode label (`HH:MM:SS:FF`, `HH:MM:SS.FF`, or `HH:MM:SS;FF`).
pub fn parse_timecode_label(label: &str, rate: FrameRate) -> R<Timecode> {
    let trimmed = label.trim();
    let drop_frame = trimmed.contains(';');
    let parts: Vec<&str> = trimmed.split([':', ';', '.']).collect();
    if parts.len() != 4 {
        return Err(format!("Invalid timecode label: {label:?}"));
    }
    let parse_u8 = |s: &str| {
        s.parse::<u8>()
            .map_err(|_| format!("Invalid timecode field {s:?}"))
    };
    let tc = Timecode {
        hours: parse_u8(parts[0])?,
        minutes: parse_u8(parts[1])?,
        seconds: parse_u8(parts[2])?,
        frames: parse_u8(parts[3])?,
        drop_frame,
    };
    tc.validate(rate)?;
    Ok(tc)
}

/// Serialize playback-safe NLE interchange metadata as an XMP DynamicMedia
/// XML packet (zero tool, host, user, or creation-date provenance).
pub fn write_xmp_packet(bundle: &InterchangeMetadata) -> R<String> {
    bundle.validate()?;
    let ns_x = concat!("adobe:ns:", "meta", "/");
    let mut xml = String::new();
    xml.push_str(&format!(
        "<x:xmpmeta xmlns:x=\"{ns_x}\">\n\
         <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
         <rdf:Description rdf:about=\"\" \
         xmlns:xmpDM=\"http://ns.adobe.com/xmp/1.0/DynamicMedia/\" \
         xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\n"
    ));
    if let Some(name) = &bundle.track_name {
        xml.push_str(&format!(
            "  <dc:title>{}</dc:title>\n",
            xml_escape(name)
        ));
    }
    if let Some(lang) = &bundle.language {
        xml.push_str(&format!(
            "  <dc:language>{}</dc:language>\n",
            format_language_code(lang)
        ));
    }
    if let Some(reel) = &bundle.reel_name {
        xml.push_str(&format!(
            "  <xmpDM:tapeName>{}</xmpDM:tapeName>\n",
            xml_escape(reel)
        ));
    }
    if let Some(ratio) = &bundle.pixel_aspect_ratio {
        xml.push_str(&format!(
            "  <xmpDM:videoPixelAspectRatio>{}:{}</xmpDM:videoPixelAspectRatio>\n",
            ratio.h_spacing, ratio.v_spacing
        ));
    }
    if let Some(order) = &bundle.field_order {
        xml.push_str(&format!(
            "  <xmpDM:videoFieldOrder>{}:{}</xmpDM:videoFieldOrder>\n",
            order.fields, order.detail
        ));
    }
    if let Some(colour) = &bundle.colour {
        xml.push_str(&format!(
            "  <xmpDM:colourSpec>{}:{}:{}:{}</xmpDM:colourSpec>\n",
            colour.primaries.code(),
            colour.transfer.code(),
            colour.matrix.code(),
            if colour.full_range { 1 } else { 0 }
        ));
    }
    if let Some(clap) = &bundle.clean_aperture {
        xml.push_str(&format!(
            "  <xmpDM:cleanAperture>{}/{}:{}/{}:{}/{}:{}/{}</xmpDM:cleanAperture>\n",
            clap.width.0,
            clap.width.1,
            clap.height.0,
            clap.height.1,
            clap.horizontal_offset.0,
            clap.horizontal_offset.1,
            clap.vertical_offset.0,
            clap.vertical_offset.1
        ));
    }
    if let Some(tc) = &bundle.timecode {
        xml.push_str(&format!(
            "  <xmpDM:startTimecode xmpDM:timeValue=\"{}\" xmpDM:timeFormat=\"{}\"/>\n",
            tc.timecode.format(),
            xmp_time_format(tc.rate, tc.timecode.drop_frame)
        ));
    }
    if !bundle.chapters.is_empty() {
        let dur_attr = bundle
            .chapter_duration_ms
            .map(|d| format!(" xmpDM:durationMs=\"{d}\""))
            .unwrap_or_default();
        xml.push_str(&format!("  <xmpDM:chapters{dur_attr}>\n"));
        for chapter in &bundle.chapters {
            xml.push_str(&format!(
                "    <xmpDM:chapter xmpDM:startMs=\"{}\" xmpDM:label=\"{}\"/>\n",
                chapter.start_ms,
                xml_escape(&chapter.label)
            ));
        }
        xml.push_str("  </xmpDM:chapters>\n");
    }
    if !bundle.markers.is_empty() {
        xml.push_str("  <xmpDM:markers>\n");
        for marker in &bundle.markers {
            xml.push_str(&format!(
                "    <xmpDM:marker xmpDM:startMs=\"{}\" xmpDM:durationMs=\"{}\" xmpDM:name=\"{}\" xmpDM:note=\"{}\" xmpDM:color=\"{}\"/>\n",
                marker.start_ms,
                marker.duration_ms,
                xml_escape(&marker.name),
                xml_escape(&marker.note),
                xml_escape(&marker.color)
            ));
        }
        xml.push_str("  </xmpDM:markers>\n");
    }
    xml.push_str("</rdf:Description>\n</rdf:RDF>\n</x:xmpmeta>\n");
    verify_playback_only(xml.as_bytes())?;
    Ok(xml)
}

/// Parse an XMP DynamicMedia XML packet back into [`InterchangeMetadata`].
pub fn parse_xmp_packet(xml: &str) -> R<InterchangeMetadata> {
    if !xml.contains("<x:xmpmeta") {
        return Err("Input is not an XMP packet".into());
    }
    verify_playback_only(xml.as_bytes())?;
    let mut bundle = InterchangeMetadata::default();
    if let Some(title) = xml_elem_text(xml, "dc:title") {
        refuse_provenance_text(&title, "track name")?;
        bundle.track_name = Some(title);
    }
    if let Some(lang) = xml_elem_text(xml, "dc:language") {
        bundle.language = Some(parse_language_code(&lang)?);
    }
    if let Some(reel) = xml_elem_text(xml, "xmpDM:tapeName") {
        refuse_provenance_text(&reel, "reel name")?;
        bundle.reel_name = Some(reel);
    }
    if let Some(par) = xml_elem_text(xml, "xmpDM:videoPixelAspectRatio") {
        let (h, v) = par
            .split_once(':')
            .ok_or("Invalid XMP pixel aspect ratio")?;
        let ratio = PixelAspectRatio {
            h_spacing: h.trim().parse().map_err(|_| "Invalid XMP h_spacing")?,
            v_spacing: v.trim().parse().map_err(|_| "Invalid XMP v_spacing")?,
        };
        write_pixel_aspect_ratio(&ratio)?;
        bundle.pixel_aspect_ratio = Some(ratio);
    }
    if let Some(fiel) = xml_elem_text(xml, "xmpDM:videoFieldOrder") {
        let (f, d) = fiel.split_once(':').ok_or("Invalid XMP field order")?;
        let order = FieldOrder {
            fields: f.trim().parse().map_err(|_| "Invalid XMP fields")?,
            detail: d.trim().parse().map_err(|_| "Invalid XMP field detail")?,
        };
        write_field_order(&order)?;
        bundle.field_order = Some(order);
    }
    if let Some(spec) = xml_elem_text(xml, "xmpDM:colourSpec") {
        let parts: Vec<&str> = spec.split(':').collect();
        if parts.len() != 4 {
            return Err("Invalid XMP colour specification".into());
        }
        let primaries =
            ColourPrimaries::from_code(parts[0].parse().map_err(|_| "Invalid XMP primaries")?)?;
        let transfer =
            ColourTransfer::from_code(parts[1].parse().map_err(|_| "Invalid XMP transfer")?)?;
        let matrix =
            ColourMatrix::from_code(parts[2].parse().map_err(|_| "Invalid XMP matrix")?)?;
        let full_range = parts[3] == "1";
        bundle.colour = Some(ColourMetadata {
            primaries,
            transfer,
            matrix,
            full_range,
        });
    }
    if let Some(clap) = xml_elem_text(xml, "xmpDM:cleanAperture") {
        let parts: Vec<&str> = clap.split(':').collect();
        if parts.len() != 4 {
            return Err("Invalid XMP clean aperture".into());
        }
        let parse_u = |s: &str| -> R<(u32, u32)> {
            let (n, d) = s.split_once('/').ok_or("Invalid clean aperture ratio")?;
            Ok((
                n.parse().map_err(|_| "Invalid clean aperture numerator")?,
                d.parse().map_err(|_| "Invalid clean aperture denominator")?,
            ))
        };
        let parse_i = |s: &str| -> R<(i32, u32)> {
            let (n, d) = s.split_once('/').ok_or("Invalid clean aperture ratio")?;
            Ok((
                n.parse().map_err(|_| "Invalid clean aperture offset")?,
                d.parse().map_err(|_| "Invalid clean aperture denominator")?,
            ))
        };
        let aperture = CleanAperture {
            width: parse_u(parts[0])?,
            height: parse_u(parts[1])?,
            horizontal_offset: parse_i(parts[2])?,
            vertical_offset: parse_i(parts[3])?,
        };
        write_clean_aperture(&aperture)?;
        bundle.clean_aperture = Some(aperture);
    }
    if let Some(pos) = xml.find("<xmpDM:startTimecode") {
        let end = xml[pos..]
            .find("/>")
            .ok_or("Unterminated XMP startTimecode element")?;
        let elem = &xml[pos..pos + end + 2];
        let value = xml_attr(elem, "xmpDM:timeValue").ok_or("Missing XMP timeValue")?;
        let fmt = xml_attr(elem, "xmpDM:timeFormat").ok_or("Missing XMP timeFormat")?;
        let (rate, df) = parse_xmp_time_format(&fmt)?;
        let mut tc = parse_timecode_label(&value, rate)?;
        tc.drop_frame = df;
        tc.validate(rate)?;
        bundle.timecode = Some(TimecodeDescription { timecode: tc, rate });
    }
    if let Some(pos) = xml.find("<xmpDM:chapters") {
        let head_end = xml[pos..]
            .find('>')
            .ok_or("Unterminated XMP chapters tag")?;
        let head = &xml[pos..pos + head_end + 1];
        if let Some(dur) = xml_attr(head, "xmpDM:durationMs") {
            bundle.chapter_duration_ms = Some(
                dur.parse()
                    .map_err(|_| "Invalid XMP chapter durationMs")?,
            );
        }
        let mut cursor = pos + head_end + 1;
        while let Some(rel) = xml[cursor..].find("<xmpDM:chapter ") {
            let at = cursor + rel;
            let end = xml[at..]
                .find("/>")
                .ok_or("Unterminated XMP chapter element")?;
            let elem = &xml[at..at + end + 2];
            let start_ms: u64 = xml_attr(elem, "xmpDM:startMs")
                .ok_or("Missing XMP chapter startMs")?
                .parse()
                .map_err(|_| "Invalid XMP chapter startMs")?;
            let label = xml_attr(elem, "xmpDM:label").ok_or("Missing XMP chapter label")?;
            refuse_provenance_text(&label, "chapter label")?;
            bundle.chapters.push(Chapter { start_ms, label });
            cursor = at + end + 2;
        }
    }
    let mut cursor = 0usize;
    while let Some(rel) = xml[cursor..].find("<xmpDM:marker ") {
        let at = cursor + rel;
        let end = xml[at..]
            .find("/>")
            .ok_or("Unterminated XMP marker element")?;
        let elem = &xml[at..at + end + 2];
        let start_ms: u64 = xml_attr(elem, "xmpDM:startMs")
            .ok_or("Missing XMP marker startMs")?
            .parse()
            .map_err(|_| "Invalid XMP marker startMs")?;
        let duration_ms: u64 = xml_attr(elem, "xmpDM:durationMs")
            .unwrap_or_else(|| "0".into())
            .parse()
            .map_err(|_| "Invalid XMP marker durationMs")?;
        let name = xml_attr(elem, "xmpDM:name").unwrap_or_default();
        let note = xml_attr(elem, "xmpDM:note").unwrap_or_default();
        let color = xml_attr(elem, "xmpDM:color").unwrap_or_default();
        refuse_provenance_text(&name, "marker name")?;
        refuse_provenance_text(&note, "marker note")?;
        refuse_provenance_text(&color, "marker color")?;
        bundle.markers.push(Marker {
            start_ms,
            duration_ms,
            name,
            note,
            color,
        });
        cursor = at + end + 2;
    }
    bundle.validate()?;
    Ok(bundle)
}

/// Wrap an XMP packet inside the QuickTime/MP4 `XMP_` user-data box.
pub fn write_xmp_box(bundle: &InterchangeMetadata) -> R<Vec<u8>> {
    let xml = write_xmp_packet(bundle)?;
    write_box(b"XMP_", xml.as_bytes())
}

/// Parse an XMP packet from a QuickTime/MP4 `XMP_` user-data box.
pub fn parse_xmp_box(bytes: &[u8]) -> R<InterchangeMetadata> {
    let body = read_box_payload(bytes, b"XMP_")?;
    let text = std::str::from_utf8(body).map_err(|e| format!("XMP_ box is not UTF-8: {e}"))?;
    parse_xmp_packet(text)
}

/// Write interchange metadata as a CMX 3600 EDL document carrying title,
/// drop-frame mode, reel, start timecode, rate, language, aspect, colour,
/// chapters, and locator markers.
pub fn write_edl_metadata(bundle: &InterchangeMetadata) -> R<String> {
    bundle.validate()?;
    let mut out = String::new();
    let title = bundle.track_name.as_deref().unwrap_or("Untitled");
    out.push_str(&format!("TITLE: {title}\n"));
    let (rate, tc) = match bundle.timecode {
        Some(desc) => (desc.rate, desc.timecode),
        None => (FrameRate::Fps24, Timecode::zero(false)),
    };
    out.push_str(if tc.drop_frame {
        "FCM: DROP FRAME\n\n"
    } else {
        "FCM: NON-DROP FRAME\n\n"
    });
    let reel = bundle.reel_name.as_deref().unwrap_or("AX");
    let start_f = tc.to_frames(rate)?;
    let end_tc = Timecode::from_frames(start_f + i64::from(rate.nominal_fps()), rate, tc.drop_frame)?;
    let rec_in = Timecode::zero(tc.drop_frame);
    let rec_out = Timecode::from_frames(i64::from(rate.nominal_fps()), rate, tc.drop_frame)?;
    let edl_tc = |t: Timecode| {
        format!(
            "{:02}:{:02}:{:02}{}{:02}",
            t.hours,
            t.minutes,
            t.seconds,
            if t.drop_frame { ';' } else { ':' },
            t.frames
        )
    };
    out.push_str(&format!(
        "001  {:<8} V     C        {} {} {} {}\n",
        reel,
        edl_tc(tc),
        edl_tc(end_tc),
        edl_tc(rec_in),
        edl_tc(rec_out)
    ));
    if let Some(name) = &bundle.track_name {
        out.push_str(&format!("* FROM CLIP NAME: {name}\n"));
    }
    out.push_str(&format!("* RATE: {}\n", rate.label()));
    if let Some(lang) = &bundle.language {
        out.push_str(&format!("* LANGUAGE: {}\n", format_language_code(lang)));
    }
    if let Some(par) = &bundle.pixel_aspect_ratio {
        out.push_str(&format!("* ASPECT: {}:{}\n", par.h_spacing, par.v_spacing));
    }
    if let Some(fiel) = &bundle.field_order {
        out.push_str(&format!("* FIELD_ORDER: {}:{}\n", fiel.fields, fiel.detail));
    }
    if let Some(col) = &bundle.colour {
        out.push_str(&format!(
            "* COLOUR: {}:{}:{}:{}\n",
            col.primaries.code(),
            col.transfer.code(),
            col.matrix.code(),
            if col.full_range { 1 } else { 0 }
        ));
    }
    if let Some(dur) = bundle.chapter_duration_ms {
        out.push_str(&format!("* CHAPTER_DURATION_MS: {dur}\n"));
    }
    for ch in &bundle.chapters {
        out.push_str(&format!("* CHAPTER: {} {}\n", ch.start_ms, ch.label));
    }
    for marker in &bundle.markers {
        let color = if marker.color.is_empty() {
            "GREEN"
        } else {
            marker.color.as_str()
        };
        out.push_str(&format!(
            "* LOC: {} {} {} {} | {}\n",
            marker.start_ms, marker.duration_ms, color, marker.name, marker.note
        ));
    }
    verify_playback_only(out.as_bytes())?;
    Ok(out)
}

fn parse_rate_label(label: &str) -> R<FrameRate> {
    match label.trim() {
        "23.976" => Ok(FrameRate::Fps23976),
        "24" => Ok(FrameRate::Fps24),
        "25" => Ok(FrameRate::Fps25),
        "29.97" => Ok(FrameRate::Fps2997),
        "30" => Ok(FrameRate::Fps30),
        "50" => Ok(FrameRate::Fps50),
        "59.94" => Ok(FrameRate::Fps5994),
        "60" => Ok(FrameRate::Fps60),
        other => Err(format!("Unknown frame rate label: {other}")),
    }
}

/// Parse CMX 3600 EDL interchange metadata back into [`InterchangeMetadata`].
pub fn parse_edl_metadata(edl: &str) -> R<InterchangeMetadata> {
    verify_playback_only(edl.as_bytes())?;
    let mut bundle = InterchangeMetadata::default();
    let mut drop_frame = false;
    let mut rate = FrameRate::Fps24;
    let mut event_tc_raw: Option<String> = None;

    for raw_line in edl.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("TITLE:") {
            let title = rest.trim();
            if !title.is_empty() && title != "Untitled" {
                refuse_provenance_text(title, "track name")?;
                bundle.track_name = Some(title.to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("FCM:") {
            drop_frame = rest.trim().eq_ignore_ascii_case("DROP FRAME");
        } else if let Some(rest) = line.strip_prefix("* FROM CLIP NAME:") {
            let name = rest.trim();
            if !name.is_empty() {
                refuse_provenance_text(name, "track name")?;
                bundle.track_name = Some(name.to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("* RATE:") {
            rate = parse_rate_label(rest)?;
        } else if let Some(rest) = line.strip_prefix("* LANGUAGE:") {
            bundle.language = Some(parse_language_code(rest)?);
        } else if let Some(rest) = line.strip_prefix("* ASPECT:") {
            let (h, v) = rest.trim().split_once(':').ok_or("Invalid EDL aspect")?;
            bundle.pixel_aspect_ratio = Some(PixelAspectRatio {
                h_spacing: h.parse().map_err(|_| "Invalid EDL h_spacing")?,
                v_spacing: v.parse().map_err(|_| "Invalid EDL v_spacing")?,
            });
        } else if let Some(rest) = line.strip_prefix("* FIELD_ORDER:") {
            let (f, d) = rest
                .trim()
                .split_once(':')
                .ok_or("Invalid EDL field order")?;
            bundle.field_order = Some(FieldOrder {
                fields: f.parse().map_err(|_| "Invalid EDL fields")?,
                detail: d.parse().map_err(|_| "Invalid EDL field detail")?,
            });
        } else if let Some(rest) = line.strip_prefix("* COLOUR:") {
            let parts: Vec<&str> = rest.trim().split(':').collect();
            if parts.len() != 4 {
                return Err("Invalid EDL colour line".into());
            }
            bundle.colour = Some(ColourMetadata {
                primaries: ColourPrimaries::from_code(
                    parts[0].parse().map_err(|_| "Invalid EDL primaries")?,
                )?,
                transfer: ColourTransfer::from_code(
                    parts[1].parse().map_err(|_| "Invalid EDL transfer")?,
                )?,
                matrix: ColourMatrix::from_code(
                    parts[2].parse().map_err(|_| "Invalid EDL matrix")?,
                )?,
                full_range: parts[3] == "1",
            });
        } else if let Some(rest) = line.strip_prefix("* CHAPTER_DURATION_MS:") {
            bundle.chapter_duration_ms = Some(
                rest.trim()
                    .parse()
                    .map_err(|_| "Invalid EDL chapter duration")?,
            );
        } else if let Some(rest) = line.strip_prefix("* CHAPTER:") {
            let (ms, label) = rest
                .trim()
                .split_once(' ')
                .ok_or("Invalid EDL chapter line")?;
            let label = label.trim().to_owned();
            refuse_provenance_text(&label, "chapter label")?;
            bundle.chapters.push(Chapter {
                start_ms: ms.parse().map_err(|_| "Invalid EDL chapter start_ms")?,
                label,
            });
        } else if let Some(rest) = line.strip_prefix("* LOC:") {
            let (left, note) = match rest.split_once('|') {
                Some((l, n)) => (l.trim(), n.trim().to_owned()),
                None => (rest.trim(), String::new()),
            };
            let mut parts = left.splitn(4, ' ');
            let start_ms: u64 = parts
                .next()
                .ok_or("Invalid EDL marker start")?
                .parse()
                .map_err(|_| "Invalid EDL marker start_ms")?;
            let duration_ms: u64 = parts
                .next()
                .ok_or("Invalid EDL marker duration")?
                .parse()
                .map_err(|_| "Invalid EDL marker duration_ms")?;
            let color = parts.next().unwrap_or("").to_owned();
            let name = parts.next().unwrap_or("").trim().to_owned();
            refuse_provenance_text(&name, "marker name")?;
            refuse_provenance_text(&note, "marker note")?;
            refuse_provenance_text(&color, "marker color")?;
            bundle.markers.push(Marker {
                start_ms,
                duration_ms,
                name,
                note,
                color,
            });
        } else if line.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            if tokens.len() >= 8 && event_tc_raw.is_none() {
                let reel = tokens[1];
                if !reel.is_empty() && reel != "AX" {
                    refuse_provenance_text(reel, "reel name")?;
                    bundle.reel_name = Some(reel.to_owned());
                }
                event_tc_raw = Some(tokens[4].to_owned());
            }
        }
    }
    if let Some(raw) = event_tc_raw {
        let mut tc = parse_timecode_label(&raw, rate)?;
        if drop_frame {
            tc.drop_frame = true;
        }
        tc.validate(rate)?;
        bundle.timecode = Some(TimecodeDescription { timecode: tc, rate });
    }
    bundle.validate()?;
    Ok(bundle)
}

// SMPTE 377M MXF KLV keys for interchange metadata packs.
const MXF_HEADER_PARTITION_KEY: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x02, 0x04, 0x00,
];
const MXF_OP1A_UL: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x01, 0x09, 0x00,
];
const MXF_INTERCHANGE_SET_KEY: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01, 0x01, 0x36, 0x00,
];

fn write_klv(out: &mut Vec<u8>, key: &[u8; 16], value: &[u8]) -> R<()> {
    out.extend_from_slice(key);
    let len = value.len();
    if len < 0x80 {
        out.push(len as u8);
    } else {
        let be = (len as u64).to_be_bytes();
        let first = be.iter().position(|&b| b != 0).unwrap_or(7);
        let count = 8 - first;
        out.push(0x80 | count as u8);
        out.extend_from_slice(&be[first..]);
    }
    out.extend_from_slice(value);
    Ok(())
}

fn read_klv<'a>(bytes: &'a [u8], pos: &mut usize) -> R<([u8; 16], &'a [u8])> {
    if *pos + 17 > bytes.len() {
        return Err("MXF KLV packet is truncated".into());
    }
    let mut key = [0u8; 16];
    key.copy_from_slice(&bytes[*pos..*pos + 16]);
    *pos += 16;
    let first = bytes[*pos];
    *pos += 1;
    let len = if first < 0x80 {
        usize::from(first)
    } else {
        let count = usize::from(first & 0x7F);
        if count == 0 || count > 8 || *pos + count > bytes.len() {
            return Err("Invalid MXF BER length".into());
        }
        let mut wide = 0u64;
        for &b in &bytes[*pos..*pos + count] {
            wide = (wide << 8) | u64::from(b);
        }
        *pos += count;
        usize::try_from(wide).map_err(|_| "MXF KLV length overflow")?
    };
    if *pos + len > bytes.len() {
        return Err("MXF KLV value exceeds container size".into());
    }
    let val = &bytes[*pos..*pos + len];
    *pos += len;
    Ok((key, val))
}

/// Write playback-safe NLE interchange metadata as a SMPTE 377M MXF KLV
/// header partition + MaterialPackage local set.
pub fn write_mxf_interchange(bundle: &InterchangeMetadata) -> R<Vec<u8>> {
    bundle.validate()?;
    let mut out = Vec::new();
    // Standard 88-byte Closed Complete Header Partition Pack payload (OP1a).
    let mut header = Vec::with_capacity(88);
    header.extend_from_slice(&1u16.to_be_bytes()); // Major
    header.extend_from_slice(&3u16.to_be_bytes()); // Minor
    header.extend_from_slice(&1u32.to_be_bytes()); // KAGSize
    header.extend_from_slice(&0u64.to_be_bytes()); // ThisPartition
    header.extend_from_slice(&0u64.to_be_bytes()); // PreviousPartition
    header.extend_from_slice(&0u64.to_be_bytes()); // FooterPartition
    header.extend_from_slice(&0u64.to_be_bytes()); // HeaderByteCount
    header.extend_from_slice(&0u64.to_be_bytes()); // IndexByteCount
    header.extend_from_slice(&0u32.to_be_bytes()); // IndexSID
    header.extend_from_slice(&0u64.to_be_bytes()); // BodyOffset
    header.extend_from_slice(&0u32.to_be_bytes()); // BodySID
    header.extend_from_slice(&MXF_OP1A_UL);
    header.extend_from_slice(&0u32.to_be_bytes()); // EssenceContainers batch count
    header.extend_from_slice(&16u32.to_be_bytes()); // Batch element length
    write_klv(&mut out, &MXF_HEADER_PARTITION_KEY, &header)?;

    let mut set = Vec::new();
    let push_tag = |buf: &mut Vec<u8>, tag: u16, data: &[u8]| -> R<()> {
        let len = u16::try_from(data.len()).map_err(|_| "MXF local tag exceeds 65535 bytes")?;
        buf.extend_from_slice(&tag.to_be_bytes());
        buf.extend_from_slice(&len.to_be_bytes());
        buf.extend_from_slice(data);
        Ok(())
    };
    if let Some(par) = &bundle.pixel_aspect_ratio {
        push_tag(&mut set, 0x320E, &write_pixel_aspect_ratio(par)?)?;
    }
    if let Some(clap) = &bundle.clean_aperture {
        push_tag(&mut set, 0x320A, &write_clean_aperture(clap)?)?;
    }
    if let Some(col) = &bundle.colour {
        push_tag(&mut set, 0x3219, &write_colour_metadata(col)?)?;
    }
    if let Some(fiel) = &bundle.field_order {
        push_tag(&mut set, 0x3207, &write_field_order(fiel)?)?;
    }
    if let Some(tc) = &bundle.timecode {
        push_tag(&mut set, 0x1501, &write_timecode_description(tc)?)?;
    }
    if !bundle.chapters.is_empty() {
        push_tag(&mut set, 0x1502, &write_chpl(&bundle.chapters)?)?;
        if let Some(dur) = bundle.chapter_duration_ms {
            push_tag(
                &mut set,
                0x1503,
                &write_chapter_track(&ChapterTrack {
                    chapters: bundle.chapters.clone(),
                    duration_ms: dur,
                })?,
            )?;
        }
    }
    if let Some(name) = &bundle.track_name {
        push_tag(&mut set, 0x4402, &write_track_name(name)?)?;
    }
    if let Some(reel) = &bundle.reel_name {
        push_tag(&mut set, 0x4403, &write_reel_name(reel)?)?;
    }
    if let Some(lang) = &bundle.language {
        push_tag(&mut set, 0x4404, &write_language_tag(lang)?)?;
    }
    if !bundle.markers.is_empty() {
        push_tag(&mut set, 0x4405, &write_markers(&bundle.markers)?)?;
    }
    write_klv(&mut out, &MXF_INTERCHANGE_SET_KEY, &set)?;
    verify_playback_only(&out)?;
    Ok(out)
}

/// Parse SMPTE 377M MXF KLV interchange metadata back into [`InterchangeMetadata`].
pub fn parse_mxf_interchange(bytes: &[u8]) -> R<InterchangeMetadata> {
    verify_playback_only(bytes)?;
    let mut pos = 0usize;
    let (key, header) = read_klv(bytes, &mut pos)?;
    if &key[..11] != &MXF_HEADER_PARTITION_KEY[..11] || header.len() < 88 {
        return Err("Input does not start with an MXF header partition pack".into());
    }
    let mut bundle = InterchangeMetadata::default();
    while pos < bytes.len() {
        let (k, val) = read_klv(bytes, &mut pos)?;
        if k != MXF_INTERCHANGE_SET_KEY {
            continue;
        }
        let mut at = 0usize;
        while at + 4 <= val.len() {
            let tag = read_u16(val, at)?;
            let len = read_u16(val, at + 2)? as usize;
            at += 4;
            if at + len > val.len() {
                return Err("MXF local set entry is truncated".into());
            }
            let payload = &val[at..at + len];
            at += len;
            match tag {
                0x320E => bundle.pixel_aspect_ratio = Some(parse_pixel_aspect_ratio(payload)?),
                0x320A => bundle.clean_aperture = Some(parse_clean_aperture(payload)?),
                0x3219 => bundle.colour = Some(parse_colour_metadata(payload)?),
                0x3207 => bundle.field_order = Some(parse_field_order(payload)?),
                0x1501 => bundle.timecode = Some(parse_timecode_description(payload)?),
                0x1502 => bundle.chapters = parse_chpl(payload)?,
                0x1503 => {
                    let track = parse_chapter_track(payload)?;
                    bundle.chapters = track.chapters;
                    bundle.chapter_duration_ms = Some(track.duration_ms);
                }
                0x4402 => bundle.track_name = Some(parse_track_name(payload)?),
                0x4403 => bundle.reel_name = Some(parse_reel_name(payload)?),
                0x4404 => bundle.language = Some(parse_language_tag(payload)?),
                0x4405 => bundle.markers = parse_markers(payload)?,
                _ => {}
            }
        }
    }
    bundle.validate()?;
    Ok(bundle)
}

// ---------------------------------------------------------------------------
// Unified MP4 / QuickTime MOV container interchange read & write.
// ---------------------------------------------------------------------------

fn plain_box_as_full(atom: &[u8]) -> R<Vec<u8>> {
    if atom.len() < 8 {
        return Err("Invalid ISO media atom".into());
    }
    let len = u32::try_from(atom.len() + 4).map_err(|_| "ISO media atom too large")?;
    let mut full = len.to_be_bytes().to_vec();
    full.extend_from_slice(&atom[4..8]);
    full.extend_from_slice(&[0u8; 4]);
    full.extend_from_slice(&atom[8..]);
    Ok(full)
}

fn full_box_as_plain(full: &[u8]) -> R<Vec<u8>> {
    if full.len() < 12 {
        return Err("Invalid full ISO media atom".into());
    }
    let len = u32::try_from(full.len() - 4).map_err(|_| "ISO media atom too large")?;
    let mut plain = len.to_be_bytes().to_vec();
    plain.extend_from_slice(&full[4..8]);
    plain.extend_from_slice(&full[12..]);
    Ok(plain)
}

fn is_video_sample_entry(tag: &[u8]) -> bool {
    matches!(
        tag,
        b"avc1"
            | b"avc3"
            | b"hvc1"
            | b"hev1"
            | b"av01"
            | b"apch"
            | b"apcn"
            | b"apcs"
            | b"apco"
            | b"ap4h"
            | b"mp4v"
    )
}

fn locate_video_sample_atom(
    bytes: &[u8],
    start: usize,
    end: usize,
    parents: Vec<usize>,
    sought: &[u8; 4],
    in_sample_entry: bool,
    insert_if_missing: bool,
) -> R<Option<(usize, Vec<usize>, usize)>> {
    let mut pos = start;
    while pos + 8 <= end {
        let size = u32::from_be_bytes(
            bytes[pos..pos + 4]
                .try_into()
                .map_err(|_| "Invalid MP4/MOV box")?,
        ) as usize;
        if size < 8 || pos + size > end {
            return Err("Invalid nested MP4/MOV box".into());
        }
        let tag = &bytes[pos + 4..pos + 8];
        if in_sample_entry && tag == sought {
            return Ok(Some((pos, parents, size)));
        }
        if tag == b"trak" || tag == b"mdia" || tag == b"minf" || tag == b"stbl" {
            let mut chain = parents.clone();
            chain.push(pos);
            if let Some(found) = locate_video_sample_atom(
                bytes,
                pos + 8,
                pos + size,
                chain,
                sought,
                false,
                insert_if_missing,
            )? {
                return Ok(Some(found));
            }
        }
        if tag == b"stsd" && size >= 16 {
            let count = u32::from_be_bytes(
                bytes[pos + 12..pos + 16]
                    .try_into()
                    .map_err(|_| "Invalid stsd box")?,
            ) as usize;
            let mut entry = pos + 16;
            for _ in 0..count {
                if entry + 8 > pos + size {
                    return Err("Invalid sample entry".into());
                }
                let n = u32::from_be_bytes(
                    bytes[entry..entry + 4]
                        .try_into()
                        .map_err(|_| "Invalid sample entry")?,
                ) as usize;
                if n < 8 || entry + n > pos + size {
                    return Err("Unsupported sample entry".into());
                }
                if !is_video_sample_entry(&bytes[entry + 4..entry + 8]) {
                    entry += n;
                    continue;
                }
                if n < 86 {
                    return Err("Truncated video sample entry".into());
                }
                let mut chain = parents.clone();
                chain.extend([pos, entry]);
                if let Some(found) = locate_video_sample_atom(
                    bytes,
                    entry + 86,
                    entry + n,
                    chain.clone(),
                    sought,
                    true,
                    insert_if_missing,
                )? {
                    return Ok(Some(found));
                }
                if insert_if_missing {
                    return Ok(Some((entry + n, chain, 0)));
                }
                entry += n;
            }
        }
        pos += size;
    }
    Ok(None)
}

fn find_video_atom<'a>(bytes: &'a [u8], tag: &[u8; 4]) -> R<Option<&'a [u8]>> {
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let size = u32::from_be_bytes(
            bytes[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4/MOV box")?,
        ) as usize;
        if size < 8 || at + size > bytes.len() {
            return Err("Invalid top-level MP4/MOV box".into());
        }
        if &bytes[at + 4..at + 8] == b"moov" {
            if let Some((position, _, length)) =
                locate_video_sample_atom(bytes, at + 8, at + size, vec![at], tag, false, false)?
            {
                if length > 0 {
                    return Ok(Some(&bytes[position..position + length]));
                }
            }
        }
        at += size;
    }
    Ok(None)
}

fn find_child_box<'a>(parent: &'a [u8], tag: &[u8; 4]) -> R<Option<&'a [u8]>> {
    if parent.len() < 8 {
        return Err("Invalid MP4/MOV box".into());
    }
    let mut at = if &parent[4..8] == b"meta" { 12 } else { 8 };
    while at + 8 <= parent.len() {
        let size = u32::from_be_bytes(
            parent[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4/MOV box")?,
        ) as usize;
        if size < 8 || at + size > parent.len() {
            return Err("Invalid MP4/MOV child box".into());
        }
        if &parent[at + 4..at + 8] == tag {
            return Ok(Some(&parent[at..at + size]));
        }
        at += size;
    }
    Ok(None)
}

fn find_moov_path<'a>(bytes: &'a [u8], path: &[[u8; 4]]) -> R<Option<&'a [u8]>> {
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let size = u32::from_be_bytes(
            bytes[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4/MOV box")?,
        ) as usize;
        if size < 8 || at + size > bytes.len() {
            return Err("Invalid top-level MP4/MOV box".into());
        }
        if &bytes[at + 4..at + 8] == b"moov" {
            let mut current = &bytes[at..at + size];
            for tag in path {
                match find_child_box(current, tag)? {
                    Some(child) => current = child,
                    None => return Ok(None),
                }
            }
            return Ok(Some(current));
        }
        at += size;
    }
    Ok(None)
}

fn mdia_is_video(mdia: &[u8]) -> R<bool> {
    match find_child_box(mdia, b"hdlr")? {
        Some(hdlr) => Ok(hdlr.len() >= 20 && &hdlr[16..20] == b"vide"),
        None => Ok(true),
    }
}

fn read_mdhd_language(bytes: &[u8]) -> R<Option<[u8; 3]>> {
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let size = u32::from_be_bytes(
            bytes[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4/MOV box")?,
        ) as usize;
        if size < 8 || at + size > bytes.len() {
            return Err("Invalid top-level MP4/MOV box".into());
        }
        if &bytes[at + 4..at + 8] == b"moov" {
            let moov = &bytes[at..at + size];
            let mut pos = 8usize;
            while pos + 8 <= moov.len() {
                let sz = u32::from_be_bytes(
                    moov[pos..pos + 4]
                        .try_into()
                        .map_err(|_| "Invalid moov child")?,
                ) as usize;
                if sz < 8 || pos + sz > moov.len() {
                    break;
                }
                if &moov[pos + 4..pos + 8] == b"trak" {
                    let trak = &moov[pos..pos + sz];
                    if let Some(mdia) = find_child_box(trak, b"mdia")? {
                        if !mdia_is_video(mdia)? {
                            pos += sz;
                            continue;
                        }
                        if let Some(mdhd) = find_child_box(mdia, b"mdhd")? {
                            let body = &mdhd[8..];
                            if body.len() >= 22 {
                                let lang_off = if body[0] == 1 { 32 } else { 20 };
                                if lang_off + 2 <= body.len() {
                                    let packed =
                                        u16::from_be_bytes([body[lang_off], body[lang_off + 1]]);
                                    let lang = unpack_iso639_2(packed);
                                    if lang != *b"und" {
                                        return Ok(Some(lang));
                                    }
                                }
                            }
                        }
                    }
                }
                pos += sz;
            }
        }
        at += size;
    }
    Ok(None)
}

fn adjust_chunk_offsets(
    bytes: &mut [u8],
    start: usize,
    end: usize,
    insert: usize,
    delta: i32,
) -> R<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let size = u32::from_be_bytes(
            bytes[pos..pos + 4]
                .try_into()
                .map_err(|_| "Invalid MP4/MOV box")?,
        ) as usize;
        if size < 8 || pos + size > end {
            return Err("Invalid nested MP4/MOV box".into());
        }
        let tag: [u8; 4] = bytes[pos + 4..pos + 8]
            .try_into()
            .map_err(|_| "Invalid box tag")?;
        if tag == *b"stco" || tag == *b"co64" {
            if size < 16 {
                return Err("Invalid chunk offset box".into());
            }
            let count = u32::from_be_bytes(
                bytes[pos + 12..pos + 16]
                    .try_into()
                    .map_err(|_| "Invalid chunk count")?,
            ) as usize;
            let width = if tag == *b"stco" { 4 } else { 8 };
            if count
                .checked_mul(width)
                .and_then(|n| n.checked_add(16))
                .is_none_or(|n| n > size)
            {
                return Err("Invalid chunk offset table".into());
            }
            for i in 0..count {
                let at = pos + 16 + i * width;
                if width == 4 {
                    let old = u32::from_be_bytes(
                        bytes[at..at + 4]
                            .try_into()
                            .map_err(|_| "Invalid chunk offset")?,
                    );
                    if (old as usize) >= insert {
                        bytes[at..at + 4].copy_from_slice(
                            &old.checked_add_signed(delta)
                                .ok_or("Chunk offset overflow")?
                                .to_be_bytes(),
                        );
                    }
                } else {
                    let old = u64::from_be_bytes(
                        bytes[at..at + 8]
                            .try_into()
                            .map_err(|_| "Invalid 64-bit chunk offset")?,
                    );
                    if old >= insert as u64 {
                        bytes[at..at + 8].copy_from_slice(
                            &old.checked_add_signed(i64::from(delta))
                                .ok_or("Chunk offset overflow")?
                                .to_be_bytes(),
                        );
                    }
                }
            }
        }
        if tag == *b"trak" || tag == *b"mdia" || tag == *b"minf" || tag == *b"stbl" {
            adjust_chunk_offsets(bytes, pos + 8, pos + size, insert, delta)?;
        }
        pos += size;
    }
    Ok(())
}

fn replace_video_sample_atom(input: &[u8], atom: &[u8], tag: &[u8; 4]) -> R<Vec<u8>> {
    let mut out = input.to_vec();
    let mut pos = 0usize;
    while pos + 8 <= out.len() {
        let size = u32::from_be_bytes(
            out[pos..pos + 4]
                .try_into()
                .map_err(|_| "Invalid MP4/MOV box")?,
        ) as usize;
        if size < 8 || pos + size > out.len() {
            return Err("Invalid top-level MP4/MOV box".into());
        }
        if &out[pos + 4..pos + 8] == b"moov" {
            if let Some((at, ancestors, existing)) =
                locate_video_sample_atom(&out, pos + 8, pos + size, vec![pos], tag, false, true)?
            {
                let delta = i32::try_from(atom.len() as i64 - existing as i64)
                    .map_err(|_| "Atom size overflow")?;
                adjust_chunk_offsets(&mut out, pos + 8, pos + size, at, delta)?;
                for &parent in &ancestors {
                    let old = u32::from_be_bytes(
                        out[parent..parent + 4]
                            .try_into()
                            .map_err(|_| "Invalid parent box")?,
                    );
                    let new = old
                        .checked_add_signed(delta)
                        .ok_or("MP4/MOV box size overflow")?;
                    out[parent..parent + 4].copy_from_slice(&new.to_be_bytes());
                }
                out.splice(at..at + existing, atom.iter().copied());
                return Ok(out);
            }
        }
        pos += size;
    }
    Err("Container holds no video sample entry".into())
}

fn replace_child_in_box(parent: &[u8], path: &[[u8; 4]], atom: &[u8]) -> R<Vec<u8>> {
    if path.is_empty() {
        return Ok(atom.to_vec());
    }
    if parent.len() < 8 {
        return Err("Invalid parent box".into());
    }
    let header = if &parent[4..8] == b"meta" { 12 } else { 8 };
    if parent.len() < header {
        return Err("Truncated parent box".into());
    }
    let mut out = parent[..header].to_vec();
    let mut at = header;
    let mut found = false;
    while at + 8 <= parent.len() {
        let size = u32::from_be_bytes(
            parent[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid child box")?,
        ) as usize;
        if size < 8 || at + size > parent.len() {
            return Err("Invalid child box size".into());
        }
        if !found && parent[at + 4..at + 8] == path[0] {
            let replacement = if path.len() == 1 {
                atom.to_vec()
            } else {
                replace_child_in_box(&parent[at..at + size], &path[1..], atom)?
            };
            out.extend_from_slice(&replacement);
            found = true;
        } else {
            out.extend_from_slice(&parent[at..at + size]);
        }
        at += size;
    }
    if !found {
        if path.len() == 1 {
            out.extend_from_slice(atom);
        } else {
            let mut child = vec![0u8; 8];
            child[4..8].copy_from_slice(&path[0]);
            if path[0] == *b"meta" {
                child.extend_from_slice(&[0u8; 4]);
                let mut handler = 33u32.to_be_bytes().to_vec();
                handler.extend_from_slice(b"hdlr");
                handler.extend_from_slice(&[0u8; 8]);
                handler.extend_from_slice(b"mdir");
                handler.extend_from_slice(&[0u8; 13]);
                child.extend_from_slice(&handler);
            }
            out.extend_from_slice(&replace_child_in_box(&child, &path[1..], atom)?);
        }
    }
    let size = u32::try_from(out.len()).map_err(|_| "Container box too large")?;
    out[..4].copy_from_slice(&size.to_be_bytes());
    Ok(out)
}

fn replace_moov_user_atom(input: &[u8], atom: &[u8], tag: &[u8; 4]) -> R<Vec<u8>> {
    let path: Vec<[u8; 4]> = if tag == b"\xa9nam" {
        vec![*b"udta", *b"meta", *b"ilst", *tag]
    } else {
        vec![*b"udta", *tag]
    };
    let mut at = 0usize;
    while at + 8 <= input.len() {
        let size = u32::from_be_bytes(
            input[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4/MOV box")?,
        ) as usize;
        if size < 8 || at + size > input.len() {
            return Err("Invalid top-level MP4/MOV box".into());
        }
        if &input[at + 4..at + 8] == b"moov" {
            let first = replace_child_in_box(&input[at..at + size], &path, atom)?;
            let delta = i32::try_from(first.len() as i64 - size as i64)
                .map_err(|_| "Container metadata exceeds range")?;
            let mut adjusted = input.to_vec();
            adjust_chunk_offsets(&mut adjusted, at + 8, at + size, at + size, delta)?;
            let next = replace_child_in_box(&adjusted[at..at + size], &path, atom)?;
            adjusted.splice(at..at + size, next);
            return Ok(adjusted);
        }
        at += size;
    }
    Err("Container holds no movie box".into())
}

fn update_mdhd_languages(bytes: &mut [u8], lang: &[u8; 3]) -> R<()> {
    let packed = pack_iso639_2(lang).to_be_bytes();
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let size = u32::from_be_bytes(
            bytes[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4/MOV box")?,
        ) as usize;
        if size < 8 || at + size > bytes.len() {
            return Err("Invalid top-level MP4/MOV box".into());
        }
        if &bytes[at + 4..at + 8] == b"moov" {
            let moov_end = at + size;
            let mut pos = at + 8;
            while pos + 8 <= moov_end {
                let sz = u32::from_be_bytes(
                    bytes[pos..pos + 4]
                        .try_into()
                        .map_err(|_| "Invalid moov child")?,
                ) as usize;
                if sz < 8 || pos + sz > moov_end {
                    break;
                }
                if &bytes[pos + 4..pos + 8] == b"trak" {
                    let trak_end = pos + sz;
                    let mut tp = pos + 8;
                    while tp + 8 <= trak_end {
                        let tsz = u32::from_be_bytes(
                            bytes[tp..tp + 4]
                                .try_into()
                                .map_err(|_| "Invalid trak child")?,
                        ) as usize;
                        if tsz < 8 || tp + tsz > trak_end {
                            break;
                        }
                        if &bytes[tp + 4..tp + 8] == b"mdia" {
                            if !mdia_is_video(&bytes[tp..tp + tsz])? {
                                tp += tsz;
                                continue;
                            }
                            let mdia_end = tp + tsz;
                            let mut mp = tp + 8;
                            while mp + 8 <= mdia_end {
                                let msz = u32::from_be_bytes(
                                    bytes[mp..mp + 4]
                                        .try_into()
                                        .map_err(|_| "Invalid mdia child")?,
                                ) as usize;
                                if msz < 8 || mp + msz > mdia_end {
                                    break;
                                }
                                if &bytes[mp + 4..mp + 8] == b"mdhd" && msz >= 30 {
                                    let lang_off = if bytes[mp + 8] == 1 { 40 } else { 28 };
                                    if mp + lang_off + 2 <= mp + msz {
                                        bytes[mp + lang_off..mp + lang_off + 2]
                                            .copy_from_slice(&packed);
                                    }
                                }
                                mp += msz;
                            }
                        }
                        tp += tsz;
                    }
                }
                pos += sz;
            }
        }
        at += size;
    }
    Ok(())
}

/// Read all playback-safe interchange atoms from an MP4 or QuickTime MOV byte
/// stream, merging `XMP_` fallback fields with binary container atoms.
pub fn read_mp4_interchange(bytes: &[u8]) -> R<InterchangeMetadata> {
    let mut out = InterchangeMetadata::default();
    if let Some(atom) = find_video_atom(bytes, b"pasp")? {
        let full = plain_box_as_full(atom)?;
        out.pixel_aspect_ratio = Some(parse_pixel_aspect_ratio(&full)?);
    }
    if let Some(atom) = find_video_atom(bytes, b"clap")? {
        out.clean_aperture = Some(parse_clean_aperture(atom)?);
    }
    if let Some(atom) = find_video_atom(bytes, b"colr")? {
        let full = plain_box_as_full(atom)?;
        out.colour = Some(parse_colour_metadata(&full)?);
    }
    if let Some(atom) = find_video_atom(bytes, b"fiel")? {
        out.field_order = Some(parse_field_order(atom)?);
    }
    if let Some(atom) = find_moov_path(bytes, &[*b"udta", *b"tmcd"])? {
        out.timecode = Some(parse_timecode_description(atom)?);
    }
    if let Some(atom) = find_moov_path(bytes, &[*b"udta", *b"chpl"])? {
        out.chapters = parse_chpl(atom)?;
    }
    if let Some(atom) = find_moov_path(bytes, &[*b"udta", *b"ctra"])? {
        let track = parse_chapter_track(atom)?;
        out.chapters = track.chapters;
        out.chapter_duration_ms = Some(track.duration_ms);
    }
    if let Some(atom) = find_moov_path(bytes, &[*b"udta", *b"meta", *b"ilst", *b"\xa9nam"])? {
        out.track_name = Some(parse_track_name(atom)?);
    }
    if let Some(atom) = find_moov_path(bytes, &[*b"udta", *b"reel"])? {
        out.reel_name = Some(parse_reel_name(atom)?);
    }
    if let Some(atom) = find_moov_path(bytes, &[*b"udta", *b"mrkr"])? {
        out.markers = parse_markers(atom)?;
    }
    if let Some(atom) = find_moov_path(bytes, &[*b"udta", *b"lang"])? {
        out.language = Some(parse_language_tag(atom)?);
    } else if let Some(lang) = read_mdhd_language(bytes)? {
        out.language = Some(lang);
    }
    if let Some(atom) = find_moov_path(bytes, &[*b"udta", *b"XMP_"])? {
        let xmp = parse_xmp_box(atom)?;
        out.merge_missing(&xmp);
    }
    Ok(out)
}

/// Write playback-safe interchange atoms into an MP4 or QuickTime MOV byte
/// stream, preserving all media samples and adjusting `stco`/`co64` offsets.
pub fn write_mp4_interchange(
    input: &[u8],
    bundle: &InterchangeMetadata,
    include_xmp: bool,
) -> R<Vec<u8>> {
    bundle.validate()?;
    let mut changed = input.to_vec();
    if let Some(ratio) = &bundle.pixel_aspect_ratio {
        let plain = full_box_as_plain(&write_pixel_aspect_ratio(ratio)?)?;
        changed = replace_video_sample_atom(&changed, &plain, b"pasp")?;
    }
    if let Some(aperture) = &bundle.clean_aperture {
        let atom = write_clean_aperture(aperture)?;
        changed = replace_video_sample_atom(&changed, &atom, b"clap")?;
    }
    if let Some(colour) = &bundle.colour {
        let plain = full_box_as_plain(&write_colour_metadata(colour)?)?;
        changed = replace_video_sample_atom(&changed, &plain, b"colr")?;
    }
    if let Some(order) = &bundle.field_order {
        let atom = write_field_order(order)?;
        changed = replace_video_sample_atom(&changed, &atom, b"fiel")?;
    }
    if let Some(tc) = &bundle.timecode {
        let atom = write_timecode_description(tc)?;
        changed = replace_moov_user_atom(&changed, &atom, b"tmcd")?;
    }
    if !bundle.chapters.is_empty() {
        let chpl = write_chpl(&bundle.chapters)?;
        changed = replace_moov_user_atom(&changed, &chpl, b"chpl")?;
        if let Some(dur) = bundle.chapter_duration_ms {
            let ctra = write_chapter_track(&ChapterTrack {
                chapters: bundle.chapters.clone(),
                duration_ms: dur,
            })?;
            changed = replace_moov_user_atom(&changed, &ctra, b"ctra")?;
        }
    }
    if let Some(name) = &bundle.track_name {
        let atom = write_track_name(name)?;
        changed = replace_moov_user_atom(&changed, &atom, b"\xa9nam")?;
    }
    if let Some(reel) = &bundle.reel_name {
        let atom = write_reel_name(reel)?;
        changed = replace_moov_user_atom(&changed, &atom, b"reel")?;
    }
    if !bundle.markers.is_empty() {
        let atom = write_markers(&bundle.markers)?;
        changed = replace_moov_user_atom(&changed, &atom, b"mrkr")?;
    }
    if let Some(lang) = &bundle.language {
        let atom = write_language_tag(lang)?;
        changed = replace_moov_user_atom(&changed, &atom, b"lang")?;
        update_mdhd_languages(&mut changed, lang)?;
    }
    if include_xmp {
        let merged = read_mp4_interchange(&changed)?;
        let atom = write_xmp_box(&merged)?;
        changed = replace_moov_user_atom(&changed, &atom, b"XMP_")?;
    }
    verify_playback_only(&changed)?;
    Ok(changed)
}
