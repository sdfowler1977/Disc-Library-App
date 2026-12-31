// Playable recordings made entirely with the product's codecs.
use disc_library::audio_track_splitter::{
    audio_codecs::{flac, PcmTrack},
    stream,
};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub fn audio(root: &Path) -> [PathBuf; 3] {
    let files = [
        root.join("Sweep.wav"),
        root.join("Archive copy.flac"),
        root.join("Alternate.wav"),
    ];
    fs::create_dir_all(root).unwrap();
    for (i, path) in files.iter().enumerate() {
        let rate = if i == 1 { 16000 } else { 8000 };
        let channels = if i == 1 { 2 } else { 1 };
        let samples = (0..rate)
            .flat_map(|frame| {
                let time = frame as f32 / rate as f32;
                let hz = if i == 2 { 1040. } else { 360. };
                let sample = (std::f32::consts::TAU * (hz + 80. * time) * time).sin()
                    * if i == 1 { 0.25 } else { 0.7 };
                std::iter::repeat_n(sample, channels)
            })
            .collect();
        let mut track = PcmTrack::new(rate, channels, samples);
        track.bit_depth = if i == 1 { 24 } else { 16 };
        let bytes = if i == 1 {
            flac::encode_flac_with_comments(
                &track,
                &[
                    ("TITLE".into(), "Sweep".into()),
                    ("ARTIST".into(), "Ensemble".into()),
                ],
            )
            .unwrap()
        } else {
            // Both WAV files carry the same tags as the FLAC. One is a
            // different recording and must remain separate despite the tags.
            let mut wav = stream::write_wav(&track).unwrap();
            let info = b"INFOINAM\x06\0\0\0Sweep\0IART\x09\0\0\0Ensemble\0\0";
            wav.extend_from_slice(b"LIST");
            wav.extend_from_slice(&(info.len() as u32).to_le_bytes());
            wav.extend_from_slice(info);
            let length = (wav.len() - 8) as u32;
            wav[4..8].copy_from_slice(&length.to_le_bytes());
            wav
        };
        let decoded =
            stream::decode_input(stream::detect_format(&bytes).unwrap(), &bytes, path).unwrap();
        assert_eq!(decoded.frames() as u32, rate);
        fs::write(path, bytes).unwrap();
    }
    files
}
