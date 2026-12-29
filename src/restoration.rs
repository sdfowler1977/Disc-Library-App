//! Shared video settings, clean-up calibration and H.264 rate control.
//!
//! The picture work is done by the owned pipeline, so this module holds the
//! settings a plan asks for, the clean-up they describe and the measurement
//! that picks the strength of the deblocker. Nothing here starts a program.
use crate::disc::{Io, R};
use crate::media_pipeline::cleanup::Cleanup;
use crate::media_pipeline::scale::Resampler;
use std::{fs, path::Path};
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Quality {
    pub rate_id: usize,
    pub texture_id: usize,
}
pub const RATES: [&str; 3] = ["normal", "high", "maximum"];
pub const TEXTURES: [&str; 3] = ["off", "balanced", "grain"];
pub const RATE_LABELS: [&str; 3] = ["Default", "High", "Maximum"];
pub const TEXTURE_LABELS: [&str; 3] = ["Off", "Balanced", "Grainy film"];
impl Quality {
    pub fn parse(rate: &str, texture: &str) -> R<Self> {
        let r = RATES
            .iter()
            .position(|&x| x == rate)
            .ok_or("Use normal, high or maximum for bitrate")?;
        let t = TEXTURES
            .iter()
            .position(|&x| x == texture)
            .ok_or("Use off, balanced or grain for cleanup")?;
        Ok(Self {
            rate_id: r,
            texture_id: t,
        })
    }
    pub fn rate(self) -> &'static str {
        RATES[self.rate_id]
    }
    pub fn texture(self) -> &'static str {
        TEXTURES[self.texture_id]
    }
    pub fn cleanup(self) -> bool {
        self.texture_id != 0
    }
    pub fn grain(self) -> bool {
        self.texture_id == 2
    }
    pub fn kbps(self, h: u32, queen: bool) -> u32 {
        let rates = if h > 2160 {
            [80000, 110000, 150000]
        } else if h > 1080 {
            [32000, 45000, 60000]
        } else if queen {
            [5900, 12000, 20000]
        } else if h > 720 {
            [10000, 14000, 20000]
        } else {
            [5500, 8000, 12000]
        };
        rates[self.rate_id]
    }
    pub fn cli(&mut self, args: &[String]) -> R<()> {
        for pair in args.windows(2) {
            match pair[0].as_str() {
                "--bitrate" => *self = Self::parse(&pair[1], self.texture())?,
                "--cleanup" => *self = Self::parse(self.rate(), &pair[1])?,
                _ => (),
            }
        }
        if args
            .last()
            .is_some_and(|s| matches!(s.as_str(), "--bitrate" | "--cleanup"))
        {
            return Err("Missing quality value".into());
        }
        Ok(())
    }
    pub fn from_job(job: &Path) -> R<(Self, u32)> {
        let p = job.join("quality.txt");
        if !p.exists() {
            return Ok((Self::default(), 1080));
        }
        let data = fs::read_to_string(p).msg()?;
        match data.split_whitespace().collect::<Vec<_>>().as_slice() {
            [r, t, h @ ("1080" | "2160")] => {
                Ok((Self::parse(r, t)?, if *h == "2160" { 2160 } else { 1080 }))
            }
            _ => Err("Invalid job quality".into()),
        }
    }
    /// The clean-up the picture gets, from the strengths a plan asks for.
    ///
    /// Chroma edges are kept aligned and the temporal strength is held down
    /// on moving textures. Each strength is kept inside the range the texture
    /// choice allows, so a plan can ask for more or less within that range
    /// but never beyond it. When the texture is left alone the strengths are
    /// taken as the plan asked for them.
    pub fn cleanup_for(
        self,
        spatial: f64,
        chroma: f64,
        temporal: f64,
        deband: f64,
        block: usize,
        sharpness: f64,
        deblock: bool,
    ) -> Cleanup {
        let grain = self.grain();
        if !self.cleanup() {
            return Cleanup {
                block: if deblock { block.min(3) } else { 0 },
                denoise_luma: spatial,
                denoise_chroma: chroma,
                denoise_temporal: temporal,
                deband,
                sharpen: sharpness,
            };
        }
        let (s, c, t, d) = if grain {
            (
                spatial.clamp(1.8, 2.6),
                chroma.clamp(1.4, 2.4),
                temporal.clamp(2.4, 3.6),
                deband.clamp(0.006, 0.011),
            )
        } else {
            (
                spatial.clamp(0.85, 1.7),
                chroma.clamp(0.9, 1.6),
                temporal.clamp(1.2, 2.5),
                deband.clamp(0.004, 0.009),
            )
        };
        Cleanup {
            block: block.min(3),
            denoise_luma: s,
            denoise_chroma: c,
            denoise_temporal: t,
            deband: d,
            sharpen: if grain { 0.0 } else { sharpness.min(0.12) },
        }
    }
    /// The kernel a picture is rescaled with.
    pub fn kernel(self) -> Resampler {
        if self.grain() {
            Resampler::Bicubic
        } else {
            Resampler::Lanczos
        }
    }
    /// The encoder the pipeline uses.
    ///
    /// The owned pipeline encodes the pictures itself, so there is one
    /// encoder and no probing of anything outside this process.
    pub fn select_encoder(self, _hardware: bool) -> Encoder {
        Encoder::Cpu
    }
}
/// The encoder that writes the picture track.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Encoder {
    /// The owned H.264 encoder that runs inside this process.
    Cpu,
}
impl Encoder {
    pub fn codec(self) -> &'static str {
        "H.264"
    }
    pub fn name(self) -> &'static str {
        "CPU"
    }
}
#[test]
fn the_encoder_is_the_one_that_runs_inside_this_process() {
    assert_eq!(Quality::default().select_encoder(true), Encoder::Cpu);
    assert_eq!(Encoder::Cpu.codec(), "H.264");
    assert_eq!(Encoder::Cpu.name(), "CPU");
}
#[test]
fn the_clean_up_keeps_the_strengths_inside_their_ranges() {
    let balanced = Quality::parse("normal", "balanced").expect("quality");
    let clean = balanced.cleanup_for(9.0, 0.1, 0.1, 0.5, 9, 9.0, true);
    assert_eq!(clean.denoise_luma, 1.7);
    assert_eq!(clean.denoise_chroma, 0.9);
    assert_eq!(clean.denoise_temporal, 1.2);
    assert_eq!(clean.deband, 0.009);
    assert_eq!(clean.block, 3);
    assert_eq!(clean.sharpen, 0.12);
    // A strength inside the range is kept as it was asked for.
    let clean = balanced.cleanup_for(1.0, 1.0, 2.0, 0.008, 1, 0.3, true);
    assert_eq!(clean.denoise_luma, 1.0);
    assert_eq!(clean.denoise_chroma, 1.0);
    assert_eq!(clean.denoise_temporal, 2.0);
    assert_eq!(clean.deband, 0.008);
    // A strength below the range is held up to it.
    let clean = balanced.cleanup_for(0.0, 0.0, 0.0, 0.0, 0, 0.0, true);
    assert_eq!(clean.denoise_luma, 0.85);
    assert_eq!(clean.denoise_chroma, 0.9);
    assert_eq!(clean.denoise_temporal, 1.2);
    assert_eq!(clean.deband, 0.004);
    let grain = Quality::parse("normal", "grain").expect("quality");
    let clean = grain.cleanup_for(0.1, 9.0, 9.0, 9.0, 0, 0.5, true);
    assert_eq!(clean.denoise_luma, 1.8);
    assert_eq!(clean.denoise_chroma, 2.4);
    assert_eq!(clean.denoise_temporal, 3.6);
    assert_eq!(clean.deband, 0.011);
    assert_eq!(clean.sharpen, 0.0);
    // Grainy film is held to a higher range of its own.
    let clean = grain.cleanup_for(0.0, 0.0, 0.0, 0.0, 0, 0.0, true);
    assert_eq!(clean.deband, 0.006);
    // With the texture left alone the strengths are taken as the plan asked
    // for them, and the deblocker follows the plan's own choice.
    let off = Quality::parse("normal", "off").expect("quality");
    assert_eq!(
        off.cleanup_for(4.0, 4.0, 4.0, 0.01, 3, 0.5, false),
        Cleanup {
            block: 0,
            denoise_luma: 4.0,
            denoise_chroma: 4.0,
            denoise_temporal: 4.0,
            deband: 0.01,
            sharpen: 0.5,
        }
    );
    assert_eq!(off.cleanup_for(0.0, 0.0, 0.0, 0.0, 3, 0.0, true).block, 3);
}
// Estimate excess steps at DVD block boundaries relative to interior pixels.
// Score horizontal and vertical edges separately and penalize smoothing the
// grid more than the rest of the picture. One decision per film avoids pumping.
pub(crate) fn pick_block(samples: &[u8]) -> usize {
    const W: usize = 320;
    const H: usize = 240;
    let mut sums = [[[0u64; 2]; 2]; 4];
    for frame in samples.chunks_exact(W * H * 4) {
        for (n, s) in sums.iter_mut().enumerate() {
            for y in 8..H - 8 {
                for x in 8..W - 8 {
                    let i = y * 4 * W + n * W + x;
                    for (axis, offset, p) in [(0, 1, x), (1, W * 4, y)] {
                        if p % 4 == 0 {
                            s[axis][(p / 4) % 2] +=
                                frame[i].abs_diff(frame[i - offset]).min(15) as u64;
                        }
                    }
                }
            }
        }
    }
    let mut best = 0;
    let mut cost = f64::INFINITY;
    for (i, axes) in sums.iter().enumerate() {
        let score = axes
            .iter()
            .map(|[a, b]| ((*a as f64 - *b as f64) / (*b as f64 + 1000.)).abs())
            .sum::<f64>()
            + i as f64 * 0.018;
        if score < cost {
            best = i;
            cost = score
        }
    }
    best
}
/// Choose the strength of the deblocker for a source.
pub fn calibrate(src: &Path, step: usize) -> R<usize> {
    calibrate_at(src, step, 0, 16)
}
/// Choose the strength of the deblocker for the part of a source that starts
/// at the given byte.
pub fn calibrate_at(src: &Path, step: usize, offset: u64, frames: usize) -> R<usize> {
    crate::media_pipeline::calibrate_block_at(src, step, offset, frames)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn settings_are_opt_in() {
        let q = Quality::default();
        assert!(!q.cleanup());
        assert_eq!(
            (
                q.kbps(480, false),
                q.kbps(1080, false),
                q.kbps(1080, true),
                q.kbps(2160, false),
                q.kbps(4320, false),
            ),
            (5500, 10000, 5900, 32000, 80000)
        );
        assert_eq!(
            Quality::parse("maximum", "grain").unwrap().kbps(2160, true),
            60000
        );
        assert_eq!(
            Quality::parse("maximum", "grain")
                .unwrap()
                .kbps(4320, false),
            150000
        );
        assert!(Quality::parse("ultra", "grain").is_err());
    }
    #[test]
    fn calibration_chooses_even_texture() {
        let mut frame = vec![100u8; 320 * 240 * 4];
        assert_eq!(pick_block(&frame), 0);
        for y in 0..240 {
            for x in 0..320 {
                for (i, step) in [12, 6, 0, 3].iter().enumerate() {
                    frame[y * 1280 + i * 320 + x] =
                        100 + if (x / 8 + y / 8) % 2 == 1 { *step } else { 0 };
                }
            }
        }
        assert_eq!(pick_block(&frame), 2);
    }
}
