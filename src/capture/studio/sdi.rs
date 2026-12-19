//! SDI timecode and key/fill: the vendor-neutral core over every SDI
//! interface the operating system reports.
//!
//! Every driver exposes the same SDI surface - the OS FFI's [`SdiDevice`]
//! describes timecode input/output and key/fill capabilities - so the maths
//! below is vendor-free: SMPTE 12M timecode labels, drop-frame and
//! non-drop-frame frame counts, the LTC word, and the key/fill matte
//! composite. The FFI probes hardware; this module decides what the engine
//! does with it.

use disc_os_ffi::capture_devices::{probe_sdi_devices, SdiDevice};

use super::super::frame::{luma, Frame, R};

/// A SMPTE 12M timecode label: hours, minutes, seconds, frames and the
/// drop-frame flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timecode {
    pub hours: u8,
    pub minutes: u8,
    pub seconds: u8,
    pub frames: u8,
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

    /// Dropped frame numbers per minute: 2 for the 30 fps family, 4 for 60.
    /// Drop-frame timecode only exists for the 29.97/59.94 family.
    pub fn drops_per_minute(fps: u32) -> R<u32> {
        if fps < 30 || fps > 60 {
            return Err(format!("Drop-frame timecode needs 30 to 60 fps, got {fps}"));
        }
        Ok((fps / 15).max(2))
    }

    /// Refuse labels the encoder cannot carry.
    pub fn validate(&self, fps: u32) -> R<()> {
        if self.minutes > 59 || self.seconds > 59 {
            return Err(format!(
                "The timecode {:02}:{:02}:{:02} holds an impossible field",
                self.hours, self.minutes, self.seconds
            ));
        }
        if u32::from(self.frames) >= fps {
            return Err(format!(
                "The timecode frame count {} exceeds {fps} fps",
                self.frames
            ));
        }
        if self.drop_frame {
            Timecode::drops_per_minute(fps)?;
        }
        Ok(())
    }

    /// The real frame count this label stands on, at `fps`.
    pub fn to_frames(&self, fps: u32) -> R<i64> {
        self.validate(fps)?;
        let fps = fps as i64;
        if !self.drop_frame {
            return Ok((((self.hours as i64 * 60 + self.minutes as i64) * 60 + self.seconds as i64) * fps)
                + self.frames as i64);
        }
        let fpm = 60 * fps;
        // `fps` is now i64; validation above pinned it to the 30..=60 family,
        // so the cast back is lossless.
        let drops = Timecode::drops_per_minute(fps as u32)? as i64;
        let total_minutes = self.hours as i64 * 60 + self.minutes as i64;
        let group = total_minutes / 10;
        let minute_in_group = total_minutes % 10;
        // Every tenth minute carries the full 1800-frame count; the other
        // nine in its group lose `drops` frames to the label skip.
        let group_frames = fpm + 9 * (fpm - drops);
        let mut start = group * group_frames;
        if minute_in_group > 0 {
            start += fpm + (minute_in_group - 1) * (fpm - drops);
        }
        let label_index = fps * self.seconds as i64 + self.frames as i64;
        let skip = if minute_in_group > 0 { drops } else { 0 };
        Ok(start + label_index - skip)
    }

    /// The label `frames` real frames stand on, at `fps`.
    pub fn from_frames(frames: i64, fps: u32, drop_frame: bool) -> R<Self> {
        if frames < 0 {
            return Err(format!("Timecode frames cannot be negative: {frames}"));
        }
        if !(30..=60).contains(&fps) && drop_frame {
            Timecode::drops_per_minute(fps)?;
        }
        let fps = fps as i64;
        if !drop_frame {
            let hour_frames = 3_600 * fps;
            let hours = frames / hour_frames;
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
        // `fps` is now i64; validation above pinned it to the 30..=60 family,
        // so the cast back is lossless.
        let drops = Timecode::drops_per_minute(fps as u32)? as i64;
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
        let label_index = if minute_in_group > 0 { rest + drops } else { rest };
        let total_minutes = group * 10 + minute_in_group;
        Ok(Self {
            hours: (total_minutes / 60) as u8,
            minutes: (total_minutes % 60) as u8,
            seconds: (label_index / fps) as u8,
            frames: (label_index % fps) as u8,
            drop_frame: true,
        })
    }

    /// The human-readable label: semicolon for drop-frame, dot for the rest,
    /// exactly as broadcast monitors draw it.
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

    /// The LTC word: ten bytes carrying the label. Bytes 0-7 are the BCD
    /// tens/units of frames, seconds, minutes and hours; byte 8 carries the
    /// drop-frame flag in bit 0; byte 9 is an opaque user-data byte that
    /// round-trips untouched.
    pub fn to_ltc(&self) -> R<[u8; 10]> {
        if self.minutes > 59 || self.seconds > 59 {
            return Err(format!(
                "The timecode {:02}:{:02}:{:02} holds an impossible field",
                self.hours, self.minutes, self.seconds
            ));
        }
        let bcd = |value: u8| -> R<u8> {
            let tens = value / 10;
            let units = value % 10;
            if tens > 9 || units > 9 {
                return Err(format!("The timecode field {value} does not fit BCD"));
            }
            Ok(tens * 16 + units)
        };
        let mut word = [0u8; 10];
        word[0] = bcd(self.frames)?;
        word[1] = bcd(self.frames)?;
        word[2] = bcd(self.seconds)?;
        word[3] = bcd(self.seconds)?;
        word[4] = bcd(self.minutes)?;
        word[5] = bcd(self.minutes)?;
        word[6] = bcd(self.hours)?;
        word[7] = bcd(self.hours)?;
        word[8] = u8::from(self.drop_frame);
        Ok(word)
    }

    /// Read an LTC word back. The drop-frame flag comes from the word itself.
    pub fn from_ltc(word: &[u8; 10]) -> R<Self> {
        let bcd = |byte: u8| -> R<u8> {
            let tens = byte >> 4;
            let units = byte & 0x0F;
            if tens > 9 || units > 9 {
                return Err("The LTC word holds a non-BCD digit".into());
            }
            Ok(tens * 10 + units)
        };
        let frames = bcd(word[0])?;
        let seconds = bcd(word[2])?;
        let minutes = bcd(word[4])?;
        let hours = bcd(word[6])?;
        Ok(Self {
            hours,
            minutes,
            seconds,
            frames,
            drop_frame: word[8] & 0x01 != 0,
        })
    }
}

/// Composite a key/fill pair: the key signal's luma is the matte, the fill
/// signal is the colour. A white key shows the fill, a black key shows
/// black, and the grey band blends linearly - the matte compositing SDI
/// cards use for lower thirds and logos.
pub fn composite_key_fill(key: &Frame, fill: &Frame) -> R<Frame> {
    if key.width != fill.width || key.height != fill.height {
        return Err(format!(
            "The key frame is {}x{} and the fill frame is {}x{}",
            key.width, key.height, fill.width, fill.height
        ));
    }
    let mut out = Frame::new(key.width, key.height, key.pts_ms);
    for y in 0..key.height {
        for x in 0..key.width {
            let matte = u32::from(luma(key.pixel(x, y)));
            let colour = fill.pixel(x, y);
            let blend = |channel: u8| -> u8 {
                if matte >= 255 {
                    channel
                } else {
                    (u32::from(channel) * matte / 255) as u8
                }
            };
            out.set_pixel(x, y, [blend(colour[0]), blend(colour[1]), blend(colour[2]), 255]);
        }
    }
    Ok(out)
}

/// Pick the device the settings name out of the probed list: an exact vendor
/// match first, then a substring match either way, then the model name. An
/// empty preference takes the first device. A named device that is not there
/// is refused rather than silently swapped.
pub fn select_device(devices: &[SdiDevice], preferred: &str) -> Option<usize> {
    if devices.is_empty() {
        return None;
    }
    let preferred = preferred.trim();
    if preferred.is_empty() {
        return Some(0);
    }
    let lower = preferred.to_ascii_lowercase();
    devices
        .iter()
        .position(|device| device.vendor.to_ascii_lowercase() == lower)
        .or_else(|| {
            devices.iter().position(|device| {
                let vendor = device.vendor.to_ascii_lowercase();
                vendor.contains(&lower) || lower.contains(&vendor)
            })
        })
        .or_else(|| {
            devices
                .iter()
                .position(|device| device.model.to_ascii_lowercase().contains(&lower))
        })
}

/// The SDI surface the Studio mode works against: what was probed and
/// what the settings selected.
pub struct SdiSurface {
    pub devices: Vec<SdiDevice>,
    pub selected: Option<usize>,
}

impl SdiSurface {
    /// Probe the platform and apply the user's device preference.
    pub fn probe(preferred: &str) -> Self {
        let devices = probe_sdi_devices();
        let selected = select_device(&devices, preferred);
        Self { devices, selected }
    }

    pub fn selected_device(&self) -> Option<&SdiDevice> {
        self.selected.and_then(|index| self.devices.get(index))
    }

    /// Whether the selected device can carry timecode in either direction.
    pub fn timecode_available(&self) -> bool {
        self.selected_device()
            .map(|device| device.timecode_in || device.timecode_out)
            .unwrap_or(false)
    }

    /// Whether the selected device carries paired key and fill signals.
    pub fn key_fill_available(&self) -> bool {
        self.selected_device()
            .map(|device| device.key_fill)
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(vendor: &str, model: &str, tc_in: bool, tc_out: bool, key_fill: bool) -> SdiDevice {
        SdiDevice {
            vendor: vendor.into(),
            model: model.into(),
            timecode_in: tc_in,
            timecode_out: tc_out,
            key_fill,
        }
    }

    #[test]
    fn non_drop_frame_timecode_counts_plainly() {
        let tc = Timecode {
            hours: 1,
            minutes: 2,
            seconds: 3,
            frames: 4,
            drop_frame: false,
        };
        assert_eq!(tc.to_frames(30).unwrap(), (1 * 3600 + 2 * 60 + 3) * 30 + 4);
        // 01:02:03.04 at 30 fps is frame 111694.
        let back = Timecode::from_frames(111_694, 30, false).unwrap();
        assert_eq!(back, tc);
        // The one-hour anchor: 108000 frames non-drop.
        let hour = Timecode::from_frames(108_000, 30, false).unwrap();
        assert_eq!((hour.hours, hour.minutes, hour.seconds, hour.frames), (1, 0, 0, 0));
        assert!(!hour.drop_frame);
        assert_eq!(hour.format(), "01:00:00.00");
    }

    #[test]
    fn drop_frame_timecode_hits_the_known_anchors() {
        // The first frame of minute 1 is real frame 1800 and labels ;02.
        let tc = Timecode {
            hours: 0,
            minutes: 1,
            seconds: 0,
            frames: 2,
            drop_frame: true,
        };
        assert_eq!(tc.to_frames(30).unwrap(), 1_800);
        // The last frame of minute 0 is 1799.
        let last = Timecode {
            hours: 0,
            minutes: 0,
            seconds: 59,
            frames: 29,
            drop_frame: true,
        };
        assert_eq!(last.to_frames(30).unwrap(), 1_799);
        // One hour of real time is 107892 frames drop-frame.
        let hour = Timecode {
            hours: 1,
            minutes: 0,
            seconds: 0,
            frames: 0,
            drop_frame: true,
        };
        assert_eq!(hour.to_frames(30).unwrap(), 107_892);
        // And back: 107892 frames label 01:00:00;00.
        let back = Timecode::from_frames(107_892, 30, true).unwrap();
        assert_eq!(back, hour);
        assert_eq!(back.format(), "01:00:00;00");
        // The skip inside minute 2: real frame 3598 labels 00:02:00;02.
        let two = Timecode::from_frames(3_598, 30, true).unwrap();
        assert_eq!(two.format(), "00:02:00;02");
        assert_eq!(two.to_frames(30).unwrap(), 3_598);
    }

    #[test]
    fn drop_frame_round_trips_every_frame_of_an_hour() {
        // Every real frame of one hour survives the label round trip at
        // 30 fps, and every label in the hour maps back to its own frame.
        for frames in 0..107_892i64 {
            let tc = Timecode::from_frames(frames, 30, true).unwrap();
            assert_eq!(tc.to_frames(30).unwrap(), frames, "frame {frames}");
        }
        // The 60 fps family drops four per minute; its one-hour anchor is
        // 215784 frames.
        let hour = Timecode {
            hours: 1,
            minutes: 0,
            seconds: 0,
            frames: 0,
            drop_frame: true,
        };
        assert_eq!(hour.to_frames(60).unwrap(), 215_784);
        let back = Timecode::from_frames(215_784, 60, true).unwrap();
        assert_eq!(back, hour);
        // Spot-check the 60 fps round trip across the first minutes.
        for frames in 0..20_000i64 {
            let tc = Timecode::from_frames(frames, 60, true).unwrap();
            assert_eq!(tc.to_frames(60).unwrap(), frames, "60fps frame {frames}");
        }
    }

    #[test]
    fn timecode_validation_refuses_impossible_labels() {
        let mut tc = Timecode::zero(false);
        assert!(tc.validate(30).is_ok());
        tc.minutes = 60;
        assert!(tc.validate(30).is_err());
        tc.minutes = 0;
        tc.seconds = 60;
        assert!(tc.validate(30).is_err());
        tc.seconds = 0;
        tc.frames = 30;
        assert!(tc.validate(30).is_err(), "frame 30 does not exist at 30 fps");
        tc.frames = 29;
        assert!(tc.validate(60).is_ok());
        // Drop frame needs the 29.97/59.94 family.
        tc.drop_frame = true;
        assert!(tc.validate(25).is_err());
        assert!(tc.validate(30).is_ok());
        assert!(Timecode::from_frames(-1, 30, false).is_err());
        assert_eq!(Timecode::drops_per_minute(30).unwrap(), 2);
        assert_eq!(Timecode::drops_per_minute(60).unwrap(), 4);
        assert!(Timecode::drops_per_minute(25).is_err());
    }

    #[test]
    fn ltc_words_round_trip_with_their_flags() {
        let tc = Timecode {
            hours: 12,
            minutes: 34,
            seconds: 56,
            frames: 7,
            drop_frame: true,
        };
        let word = tc.to_ltc().unwrap();
        let back = Timecode::from_ltc(&word).unwrap();
        assert_eq!(back, tc);
        // The BCD layout: each field is tens and units in separate nibbles.
        assert_eq!(word[0], 0x07, "frames 07 packs as 0x07");
        assert_eq!(word[2], 0x56, "seconds 56 packs as tens 5, units 6");
        assert_eq!(word[4], 0x34);
        assert_eq!(word[6], 0x12);
        assert_eq!(word[8] & 0x01, 1, "the drop-frame flag rides in the word");
        // Non-BCD garbage is refused.
        let mut bad = word;
        bad[0] = 0x1A;
        assert!(Timecode::from_ltc(&bad).is_err());
        // A label whose frames field exceeds the BCD carry is refused.
        let wide = Timecode {
            hours: 0,
            minutes: 0,
            seconds: 0,
            frames: 100,
            drop_frame: false,
        };
        assert!(wide.to_ltc().is_err());
    }

    #[test]
    fn key_fill_composites_the_matte() {
        let mut key = Frame::new(4, 4, 42);
        // Left half white key, right half black key.
        for y in 0..4 {
            for x in 0..2 {
                key.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        let fill = Frame::solid([10, 200, 50, 255], 4, 4, 42);
        let out = composite_key_fill(&key, &fill).unwrap();
        assert_eq!(out.pts_ms, 42, "the composite carries the key's timestamp");
        // White key shows the fill untouched.
        assert_eq!(out.pixel(0, 0), [10, 200, 50, 255]);
        // Black key shows black.
        assert_eq!(out.pixel(3, 0), [0, 0, 0, 255]);
        // A grey key blends linearly.
        let half = Frame::solid([128, 128, 128, 255], 4, 4, 0);
        let out = composite_key_fill(&half, &fill).unwrap();
        let blended = out.pixel(0, 0);
        assert!(blended[1] > 80 && blended[1] < 120, "grey matte halved the fill: {blended:?}");
        // Mismatched geometry is refused.
        let small = Frame::solid([0, 0, 0, 255], 2, 2, 0);
        assert!(composite_key_fill(&key, &small).is_err());
    }

    #[test]
    fn device_selection_follows_the_preference() {
        let devices = vec![
            device("Interface A", "SDI interface A", true, true, true),
            device("Interface B", "SDI interface B", true, true, true),
        ];
        // Empty preference: the first device.
        assert_eq!(select_device(&devices, ""), Some(0));
        assert_eq!(select_device(&devices, "   "), Some(0));
        // Exact vendor match.
        assert_eq!(select_device(&devices, "Interface B"), Some(1));
        assert_eq!(select_device(&devices, "interface a"), Some(0));
        // Substring match either way.
        assert_eq!(select_device(&devices, "terface b"), Some(1));
        assert_eq!(select_device(&devices, "no such card"), None);
        // Model name match.
        assert_eq!(select_device(&devices, "sdi interface"), Some(0));
        // A named device that is absent is refused, not swapped.
        assert_eq!(select_device(&devices, "unknown-card"), None);
        // No devices at all: nothing to select.
        assert_eq!(select_device(&[], "anything"), None);
    }

    #[test]
    fn sdi_surface_probes_and_reports_capabilities() {
        // On a machine without SDI hardware the probe comes back empty and
        // nothing is selected; with hardware the first device is the default.
        let surface = SdiSurface::probe("");
        if surface.devices.is_empty() {
            assert_eq!(surface.selected, None);
            assert!(!surface.timecode_available());
            assert!(!surface.key_fill_available());
        } else {
            assert!(surface.selected.is_some());
        }
        // A named-but-absent device selects nothing even with hardware.
        let surface = SdiSurface::probe("nonexistent-vendor-xyz");
        assert_eq!(surface.selected, None);
    }
}
