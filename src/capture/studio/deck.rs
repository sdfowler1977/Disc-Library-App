//! A Windows analog digitizer is a Studio camera layer with its own line input.
//! Enumeration is passive. Only an unambiguous pair may be opened for capture.
use super::sources::FrameSource;
use crate::screen_capture::{
    analysis::AudioChunk,
    config::GuidedInput,
    frame::{Frame, R},
};
use disc_os_ffi::{
    capture_devices::{open_capture_device, CameraInfo, DeviceKind},
    media_mf::{g, kind, A, ALL, AUD, BITS, C, CHANNELS, HZ, SIZE, V, VID},
};
use std::collections::VecDeque;

pub(super) const ID: &str = "guided:analog-deck";

pub(crate) fn identify(devices: &[CameraInfo]) -> R<Option<GuidedInput>> {
    let mut pictures = devices.iter().filter(|d| {
        let name = d.name.to_ascii_lowercase();
        d.kind == DeviceKind::Camera
            && !name.contains("virtual")
            && [
                "vhs",
                "vcr",
                "easycap",
                "ezcap",
                "dazzle",
                "video capture",
                "av to usb",
                "digitizer",
                "usb 2861",
                "usbtv",
            ]
            .iter()
            .any(|hint| name.contains(hint))
    });
    let Some(video) = pictures.next() else {
        return Ok(None);
    };
    if pictures.next().is_some() {
        return Err("Connect one tape adapter or open its preview.".into());
    }
    let label = video.name.to_ascii_lowercase();
    let mut audio = devices
        .iter()
        .filter_map(|d| {
            if d.kind != DeviceKind::Microphone {
                return None;
            }
            let name = d.name.to_ascii_lowercase();
            let paired = name.contains(&label)
                || [
                    "easycap",
                    "ezcap",
                    "dazzle",
                    "usbtv",
                    "2861",
                    "elgato",
                    "hauppauge",
                ]
                .iter()
                .any(|model| label.contains(model) && name.contains(model));
            if paired {
                Some((2, d))
            } else if name.contains("line in") && name.contains("usb") {
                Some((1, d))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    audio.sort_by_key(|(rank, _)| *rank);
    let Some((rank, sound)) = audio.pop() else {
        return Err("Connect the sound input from your tape adapter or open its preview.".into());
    };
    if audio.last().is_some_and(|(next, _)| *next == rank) {
        return Err("Open your tape preview to choose its sound input.".into());
    }
    Ok(Some(GuidedInput::Deck {
        video: video.clone(),
        sound: sound.clone(),
    }))
}

pub(super) struct Deck {
    video: C,
    audio: C,
    pub size: (u32, u32),
    stride: i32,
    audio_at: u64,
    pending: VecDeque<i16>,
}

impl Deck {
    pub fn open(video: &CameraInfo, audio: &CameraInfo) -> R<Self> {
        let video = open_capture_device(video)?;
        video.select(ALL, false)?;
        video.select(V, true)?;
        // MFVideoFormat_RGB32 (D3DFMT_X8R8G8B8), converted by the source
        // reader so interlaced capture adapters can supply native YUY2.
        video.set(V, &C::ty(VID, kind(22))?)?;
        let format = video.current(V)?;
        let size = format.ratio(SIZE);
        let stride = format.get(g(0x644b4e48_1e02_4516_b0eb_c01ca9d49ac6)) as i32;
        if size.0 < 2 || size.1 < 2 || size.0 > (i32::MAX / 4) as u32 {
            return Err("The tape adapter did not report a picture size.".into());
        }
        let audio = open_capture_device(audio)?;
        audio.select(ALL, false)?;
        audio.select(A, true)?;
        let pcm = C::ty(AUD, kind(1))?;
        pcm.u(CHANNELS, 2)?;
        pcm.u(HZ, 48_000)?;
        pcm.u(BITS, 16)?;
        audio.set(A, &pcm)?;
        Ok(Self {
            video,
            audio,
            size,
            stride,
            audio_at: 0,
            pending: VecDeque::new(),
        })
    }
}

fn picture(pixels: &[u8], (w, h): (u32, u32), stride: i32, pts: u64) -> R<Frame> {
    let row = w as usize * 4;
    let pitch = if stride == 0 {
        row
    } else {
        stride.unsigned_abs() as usize
    };
    if pitch < row || pixels.len() / pitch < h as usize {
        return Err("Incomplete picture from the tape adapter.".into());
    }
    let mut bytes = Vec::with_capacity(row * h as usize);
    for y in 0..h {
        // RGB DIBs are bottom-up unless a positive default stride is present.
        let start = (if stride <= 0 { h - 1 - y } else { y }) as usize * pitch;
        bytes.extend_from_slice(&pixels[start..start + row]);
    }
    for px in bytes.chunks_exact_mut(4) {
        px[3] = 255;
    }
    Frame::from_bgra(w, h, pts, bytes)
}

impl FrameSource for Deck {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let (sample, ts, flags) = self.video.read(V)?;
        if flags & (2 | 32) != 0 {
            return Err("The tape adapter stopped or changed its picture format.".into());
        }
        if sample.is_null() {
            return Ok(None);
        }
        sample
            .pixels(|p| picture(p, self.size, self.stride, ts.max(0) as u64 / 10_000))
            .map(Some)
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<AudioChunk>> {
        // Consume the exact number of stereo frames since the previous
        // compositor tick. Retain the unused tail of each device buffer.
        let needed = pts_ms.saturating_sub(self.audio_at) as usize * 96;
        if needed == 0 {
            return Ok(None);
        }
        while self.pending.len() < needed {
            let (sample, _, flags) = self.audio.read(A)?;
            if flags & (2 | 32) != 0 {
                return Err("The tape adapter stopped sending sound.".into());
            }
            if sample.is_null() {
                break;
            }
            sample.pixels(|p| {
                if p.is_empty() || p.len() % 4 != 0 {
                    return Err("Incomplete sound from the tape adapter.".into());
                }
                self.pending
                    .extend(p.chunks_exact(2).map(|x| i16::from_le_bytes([x[0], x[1]])));
                Ok(())
            })?;
        }
        self.audio_at = pts_ms;
        let count = needed.min(self.pending.len());
        Ok((count > 0).then(|| AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: self.pending.drain(..count).collect(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guided_deck_requires_a_distinct_picture_and_sound_pair() {
        let device = |kind, name: &str| CameraInfo {
            index: 0,
            kind,
            name: name.into(),
        };
        let mut list = vec![
            device(DeviceKind::Camera, "Integrated Camera"),
            device(DeviceKind::Microphone, "Headset Microphone"),
        ];
        assert_eq!(identify(&list).unwrap(), None);
        list.push(device(DeviceKind::Camera, "Dazzle Video Capture"));
        assert!(identify(&list).is_err());
        list.push(device(DeviceKind::Microphone, "Dazzle Audio"));
        assert_eq!(
            identify(&list).unwrap(),
            Some(GuidedInput::Deck {
                video: list[2].clone(),
                sound: list[3].clone()
            })
        );
        list.push(device(DeviceKind::Camera, "easycap"));
        assert!(identify(&list).is_err());
    }
    #[test]
    fn guided_deck_unpacks_padded_bottom_up_frames() {
        let pixels = [2u8; 12].into_iter().chain([7; 12]).collect::<Vec<_>>();
        let f = picture(&pixels, (2, 2), -12, 13).unwrap();
        assert_eq!(&f.bgra[..4], &[7, 7, 7, 255]);
        assert_eq!(&f.bgra[8..12], &[2, 2, 2, 255]);
        assert!(picture(&pixels[..18], (2, 2), 12, 0).is_err());
    }
}
