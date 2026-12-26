use disc_library::disc_optical::ifo::{
    build_vmg_ifo, build_vts_ifo, AspectRatio, AudioCoding, AudioRole, AudioTrack, CellSpec,
    PgcSpec, VtsSpec,
};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// A synthetic two-title DVD. Title one carries three chapters of one minute,
/// two angles, English and French audio, English and French subtitles and one
/// menu VM command; title two carries two chapters, one angle and Japanese
/// audio. Every count and duration below is read back from the IFO bytes the
/// builders write, never asserted from a constant alone.
pub fn disc_fixture(root: &Path) -> PathBuf {
    let disc = root.join("disc");
    let video_ts = disc.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).expect("VIDEO_TS is created");
    let first = VtsSpec {
        vts_number: 1,
        aspect: AspectRatio::Ratio16x9,
        angles: 2,
        audio_tracks: vec![
            AudioTrack {
                index: 0,
                coding: AudioCoding::Ac3,
                channels: 6,
                language: "en".to_string(),
                role: AudioRole::Normal,
            },
            AudioTrack {
                index: 1,
                coding: AudioCoding::Ac3,
                channels: 2,
                language: "fr".to_string(),
                role: AudioRole::VisuallyImpaired,
            },
        ],
        pgcs: vec![PgcSpec {
            chapters: 3,
            cells: vec![
                CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 90_000,
                    duration_secs: 60,
                },
                CellSpec {
                    vob_id: 1,
                    cell_id: 2,
                    first_sector: 90_001,
                    last_sector: 180_000,
                    duration_secs: 60,
                },
                CellSpec {
                    vob_id: 1,
                    cell_id: 3,
                    first_sector: 180_001,
                    last_sector: 270_000,
                    duration_secs: 60,
                },
            ],
            vm_commands: vec![[0xE9, 0x01, 0, 0, 0, 0, 0, 0]],
        }],
    };
    let second = VtsSpec {
        vts_number: 2,
        aspect: AspectRatio::Ratio4x3,
        angles: 1,
        audio_tracks: vec![AudioTrack {
            index: 0,
            coding: AudioCoding::Dts,
            channels: 6,
            language: "ja".to_string(),
            role: AudioRole::Normal,
        }],
        pgcs: vec![PgcSpec {
            chapters: 2,
            cells: vec![
                CellSpec {
                    vob_id: 2,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 67_500,
                    duration_secs: 45,
                },
                CellSpec {
                    vob_id: 2,
                    cell_id: 2,
                    first_sector: 67_501,
                    last_sector: 135_000,
                    duration_secs: 45,
                },
            ],
            vm_commands: vec![],
        }],
    };
    fs::write(
        video_ts.join("VIDEO_TS.IFO"),
        build_vmg_ifo(&[first.clone(), second.clone()], &[]),
    )
    .expect("the VMG IFO is written");
    let mut first_ifo = build_vts_ifo(&first);
    // The VTS subtitle pointer table at 0x254: a stream count followed by
    // six-byte entries whose language lives at entry + 2.
    first_ifo[0x254..0x256].copy_from_slice(&2u16.to_be_bytes());
    first_ifo[0x258..0x25A].copy_from_slice(b"en");
    first_ifo[0x25E..0x260].copy_from_slice(b"fr");
    fs::write(video_ts.join("VTS_01_0.IFO"), first_ifo).expect("the first VTS IFO is written");
    fs::write(video_ts.join("VTS_02_0.IFO"), build_vts_ifo(&second))
        .expect("the second VTS IFO is written");
    disc
}
