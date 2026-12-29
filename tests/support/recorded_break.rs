//! Two quiet joins either side of a louder, spectrally distinct insert.
//! Opposite polarity in the right channel catches accidental mono cancellation.
pub fn recording(path: &std::path::Path, advert: bool) -> Vec<u8> {
    let frames = 22 * 8000u32;
    let mut wav = Vec::from(*b"RIFF");
    wav.extend((36 + frames * 4).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(8000u32.to_le_bytes());
    wav.extend(32000u32.to_le_bytes());
    wav.extend(4u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend((frames * 4).to_le_bytes());
    for i in 0..frames {
        let s = i / 8000;
        let sample: i16 = if s == 5 || s == 16 {
            0
        } else if advert && (6..16).contains(&s) {
            if i % 4 < 2 {
                20000
            } else {
                -20000
            }
        } else if i % 64 < 32 {
            2500
        } else {
            -2500
        };
        wav.extend(sample.to_le_bytes());
        wav.extend((-sample).to_le_bytes());
    }
    std::fs::write(path, &wav).unwrap();
    wav
}
