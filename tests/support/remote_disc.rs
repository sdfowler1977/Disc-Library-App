//! Real authored DVD-Video (VOB + PCI menu + AC-3 + SPU + ISO) and Blu-ray
//! BDMV (M2TS + PGS + MovieObject + multi-angle + UDF 2.50 ISO) fixtures for
//! virtual remote and live playback verification.

use disc_library::disc_mastering::iso_udf::{
    write_iso_image, DiscFilesystem, ImageInputEntry, ImagePayload, IsoImageSpec,
};
use disc_library::disc_optical::ifo::{
    build_vmg_ifo, build_vts_ifo, AspectRatio, AudioCoding, AudioRole, AudioTrack, CellSpec,
    PgcSpec, VtsSpec,
};
use disc_library::media_pipeline::{
    ac3::{generate_ac3_stream, Ac3Role},
    mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect},
};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn ps_pack(stream_id: u8, payload: &[u8]) -> [u8; 2048] {
    let mut out = [0xFF; 2048];
    out[..14].copy_from_slice(&[
        0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x89, 0xC3, 0xF8, 0x00,
    ]);
    out[14..18].copy_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    let size = payload.len() + 8;
    out[18..20].copy_from_slice(&(size as u16).to_be_bytes());
    out[20..28].copy_from_slice(&[0x80, 0x80, 0x05, 0x21, 0x00, 0x01, 0x00, 0x01]);
    out[28..28 + payload.len()].copy_from_slice(payload);
    let at = 20 + size;
    if at + 6 <= 2048 {
        out[at..at + 4].copy_from_slice(&[0x00, 0x00, 0x01, 0xBE]);
        out[at + 4..at + 6].copy_from_slice(&((2048 - at - 6) as u16).to_be_bytes());
    }
    out
}

/// Build a valid DVD SPU subpicture packet painting a colored strip at `(x, y)`.
fn spu_packet(x: u16, y: u16, color_code: u8) -> Vec<u8> {
    let x1 = x + 15;
    let y1 = y + 3;
    let b0 = ((x >> 4) & 0xFF) as u8;
    let b1 = (((x & 0x0F) << 4) | ((x1 >> 8) & 0x0F)) as u8;
    let b2 = (x1 & 0xFF) as u8;
    let b3 = ((y >> 4) & 0xFF) as u8;
    let b4 = (((y & 0x0F) << 4) | ((y1 >> 8) & 0x0F)) as u8;
    let b5 = (y1 & 0xFF) as u8;
    // Two interlaced rows (each 16 px wide) using fill-rest-of-line code `0x00, 0x00 | color_code`.
    let row_code = color_code & 0x03;
    let field = [0x00, row_code, 0x00, row_code];
    let mut p = Vec::new();
    p.extend_from_slice(&[0x00, 0x00]); // size patched below
    p.extend_from_slice(&[0x00, 0x04]); // control seq offset = 4
    p.extend_from_slice(&[0x00, 0x00]); // date = 0
    p.extend_from_slice(&[0x00, 0x04]); // next = self (end)
    p.push(0x01); // start display
    p.extend_from_slice(&[0x03, 0xE1, 0x42]); // colormap: [2, 4, 1, 14]
    p.extend_from_slice(&[0x04, 0xFF, 0xF0]); // alpha: color 0 transparent, 1..3 opaque
    p.extend_from_slice(&[0x05, b0, b1, b2, b3, b4, b5]);
    let f0_off = 28u16;
    let f1_off = f0_off + field.len() as u16;
    p.push(0x06);
    p.extend_from_slice(&f0_off.to_be_bytes());
    p.extend_from_slice(&f1_off.to_be_bytes());
    p.push(0xFF);
    debug_assert_eq!(p.len(), f0_off as usize);
    p.extend_from_slice(&field);
    p.extend_from_slice(&field);
    let len = p.len() as u16;
    p[0..2].copy_from_slice(&len.to_be_bytes());
    p
}

/// Build a 2048-byte DVD PCI navigation pack with two authored buttons that
/// jump via real DVD VM `JumpTT 1` and `JumpTT 2` commands.
fn menu_pci_nav_pack() -> [u8; 2048] {
    let mut sec = [0x00u8; 2048];
    sec[..14].copy_from_slice(&[
        0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x89, 0xC3, 0xF8, 0x00,
    ]);
    // Private stream 2 (0xBF), PCI packet (substream 0x00), length 0x03D4 (980 bytes).
    sec[14..18].copy_from_slice(&[0x00, 0x00, 0x01, 0xBF]);
    sec[18..20].copy_from_slice(&0x03D4u16.to_be_bytes());
    sec[20] = 0x00; // PCI substream id
    let pkt = &mut sec[21..21 + 0x03D3];
    // HLI status = 1 (new highlight info)
    pkt[0x60..0x62].copy_from_slice(&1u16.to_be_bytes());
    pkt[0x71] = 2; // 2 buttons
                   // Highlight color table 1 (selected = yellow/white, activated = red)
    pkt[0x76..0x7A].copy_from_slice(&[0x22, 0x22, 0xFF, 0xFF]);
    pkt[0x7A..0x7E].copy_from_slice(&[0x44, 0x44, 0xFF, 0xFF]);
    // Highlight color table 2 (selected = cyan, activated = white)
    pkt[0x7E..0x82].copy_from_slice(&[0x33, 0x33, 0xFF, 0xFF]);
    pkt[0x82..0x86].copy_from_slice(&[0xEE, 0xEE, 0xFF, 0xFF]);

    let write_btn = |dst: &mut [u8],
                     table: u8,
                     x0: u16,
                     x1: u16,
                     y0: u16,
                     y1: u16,
                     up: u8,
                     down: u8,
                     left: u8,
                     right: u8,
                     cmd: [u8; 8]| {
        dst[0] = ((table & 0x03) << 6) | ((x0 >> 4) as u8 & 0x3F);
        dst[1] = (((x0 & 0x0F) as u8) << 4) | ((x1 >> 8) as u8 & 0x03);
        dst[2] = (x1 & 0xFF) as u8;
        dst[3] = (y0 >> 4) as u8 & 0x3F;
        dst[4] = (((y0 & 0x0F) as u8) << 4) | ((y1 >> 8) as u8 & 0x03);
        dst[5] = (y1 & 0xFF) as u8;
        dst[6] = up & 0x3F;
        dst[7] = down & 0x3F;
        dst[8] = left & 0x3F;
        dst[9] = right & 0x3F;
        dst[10..18].copy_from_slice(&cmd);
    };
    // Button 1 -> JumpTT 1 (`0x30 0x02 0x00 0x00 0x00 0x01 0x00 0x00`)
    write_btn(
        &mut pkt[0x8E..0x8E + 18],
        1,
        4,
        24,
        6,
        14,
        2,
        2,
        2,
        2,
        [0x30, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00],
    );
    // Button 2 -> JumpTT 2 (`0x30 0x02 0x00 0x00 0x00 0x02 0x00 0x00`)
    write_btn(
        &mut pkt[0x8E + 18..0x8E + 36],
        2,
        4,
        24,
        22,
        30,
        1,
        1,
        1,
        1,
        [0x30, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00],
    );
    sec
}

/// Build one cell's MPEG-2 PS sectors carrying real video frames, optional AC-3
/// audio streams, and optional SPU subtitle streams.
fn build_cell_vob(
    lumas: &[u8],
    aspect: VideoAspect,
    ac3_tracks: &[(u8, Ac3Role)],
    spu_tracks: &[(u8, u16, u16, u8)],
) -> Vec<u8> {
    let mut sectors = Vec::new();
    for &luma in lumas {
        let es = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 1,
            aspect,
            telecined: false,
            letterboxed: false,
            luma_level: luma,
        });
        for chunk in es.chunks(1900) {
            sectors.extend_from_slice(&ps_pack(0xE0, chunk));
        }
    }
    for &(substream_id, role) in ac3_tracks {
        let ac3 = generate_ac3_stream(2, role);
        for chunk in ac3.chunks(1880) {
            let mut private = vec![substream_id, 0x01, 0x00, 0x01];
            private.extend_from_slice(chunk);
            sectors.extend_from_slice(&ps_pack(0xBD, &private));
        }
    }
    for &(substream_id, x, y, color_code) in spu_tracks {
        let spu = spu_packet(x, y, color_code);
        let mut private = vec![substream_id];
        private.extend_from_slice(&spu);
        sectors.extend_from_slice(&ps_pack(0xBD, &private));
    }
    sectors
}

fn write_pgc_clut(ifo: &mut [u8], pgc_off: usize) {
    // 16 YCrCb entries: 0=black, 1=white, 2=yellow, 3=cyan, 4=red, 14=bright white
    let palette: [[u8; 4]; 16] = [
        [0, 16, 128, 128],
        [0, 235, 128, 128],
        [0, 210, 146, 16],
        [0, 170, 16, 166],
        [0, 81, 240, 90],
        [0, 145, 34, 54],
        [0, 106, 202, 222],
        [0, 180, 128, 128],
        [0, 64, 128, 128],
        [0, 200, 128, 128],
        [0, 120, 180, 100],
        [0, 120, 100, 180],
        [0, 220, 160, 80],
        [0, 90, 90, 200],
        [0, 255, 128, 128],
        [0, 235, 128, 128],
    ];
    for (i, entry) in palette.iter().enumerate() {
        let at = pgc_off + 0xA4 + i * 4;
        if at + 4 <= ifo.len() {
            ifo[at..at + 4].copy_from_slice(entry);
        }
    }
}

fn patch_vts_pgc_playback_tables(
    ifo: &mut [u8],
    audio_count: usize,
    program_cells: &[u8],
    angle_flags: &[u8],
) {
    let pgcit_sector = u32::from_be_bytes(ifo[0xCC..0xD0].try_into().unwrap()) as usize;
    let pgcit_base = pgcit_sector * 2048;
    let pgc_rel =
        u32::from_be_bytes(ifo[pgcit_base + 12..pgcit_base + 16].try_into().unwrap()) as usize;
    let pgc_off = pgcit_base + pgc_rel;

    // Audio stream control table at pgc + 0x0C (mark all tracks available on sequential substreams).
    for i in 0..audio_count.min(8) {
        let ctrl: u16 = 0x8000 | ((i as u16) << 8);
        let at = pgc_off + 0x0C + i * 2;
        ifo[at..at + 2].copy_from_slice(&ctrl.to_be_bytes());
    }
    write_pgc_clut(ifo, pgc_off);

    // Patch cell condition bytes for multi-angle blocks.
    let cell_pb_rel = u16::from_be_bytes([ifo[pgc_off + 0xE8], ifo[pgc_off + 0xE9]]) as usize;
    for (idx, &flag) in angle_flags.iter().enumerate() {
        let at = pgc_off + cell_pb_rel + idx * 24;
        if at < ifo.len() {
            ifo[at] = flag;
        }
    }

    // Place program map in unused space right after cell position table inside the PGCIT sector.
    if !program_cells.is_empty() {
        let cell_pos_rel = u16::from_be_bytes([ifo[pgc_off + 0xEA], ifo[pgc_off + 0xEB]]) as usize;
        let cell_count = usize::from(ifo[pgc_off + 3]);
        let prog_map_rel = cell_pos_rel + cell_count * 4;
        let prog_map_abs = pgc_off + prog_map_rel;
        if prog_map_abs + program_cells.len() <= ifo.len() {
            ifo[pgc_off + 0xE6..pgc_off + 0xE8]
                .copy_from_slice(&(prog_map_rel as u16).to_be_bytes());
            ifo[prog_map_abs..prog_map_abs + program_cells.len()].copy_from_slice(program_cells);
            let new_end = (prog_map_abs + program_cells.len() - pgcit_base - 1) as u32;
            ifo[pgcit_base + 4..pgcit_base + 8].copy_from_slice(&new_end.to_be_bytes());
        }
    }
}

/// A real authored two-title DVD with playable MPEG-2 VOB streams, PCI menu
/// navigation buttons (`JumpTT 1` / `JumpTT 2`), multi-angle cells, two AC-3
/// audio streams, and two SPU subtitle streams.
///
/// Title one carries three chapters of one minute (`0`, `60_060`, `120_120` ms),
/// two distinct visual angles, English and French AC-3 audio, English and French
/// subtitles and one PGC VM command (`SetGPRM r0 = 7`); title two carries two
/// chapters of 45 seconds, one angle, and Japanese DTS metadata + real MPEG-2 VOB.
pub fn disc_fixture(root: &Path) -> PathBuf {
    let disc = root.join("disc");
    let video_ts = disc.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).expect("VIDEO_TS is created");

    // Title 1 VOB: 3 chapters × 2 distinct interleaved angles = 6 cells with real video, audio & SPU.
    let mut vts1_vob = Vec::new();
    let mut vts1_cells = Vec::new();
    let t1_audio = [(0x80u8, Ac3Role::Main), (0x81u8, Ac3Role::Commentary)];
    let t1_spu = [
        (0x20u8, 6u16, 8u16, 1u8),   // English subtitle strip (white)
        (0x21u8, 28u16, 28u16, 3u8), // French subtitle strip (cyan/white)
    ];
    let angle_lumas: [[&[u8]; 2]; 3] = [
        [
            &[42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112, 119],
            &[180, 184, 188, 192, 196, 200, 204, 208, 212, 216, 220, 224],
        ],
        [
            &[76, 82, 88, 94, 100, 106, 112, 118, 124, 130, 136, 142],
            &[196, 200, 204, 208, 212, 216, 220, 224, 228, 232, 236, 240],
        ],
        [
            &[110, 116, 122, 128, 134, 140, 146, 152, 158, 164, 170, 176],
            &[160, 164, 168, 172, 176, 180, 184, 188, 192, 196, 200, 204],
        ],
    ];
    for (ch_idx, pair) in angle_lumas.iter().enumerate() {
        for (ang_idx, lumas) in pair.iter().enumerate() {
            let first_sector = (vts1_vob.len() / 2048) as u32;
            let bytes = build_cell_vob(lumas, VideoAspect::Ratio16x9, &t1_audio, &t1_spu);
            vts1_vob.extend_from_slice(&bytes);
            let last_sector = (vts1_vob.len() / 2048).saturating_sub(1) as u32;
            vts1_cells.push(CellSpec {
                vob_id: (ang_idx + 1) as u16,
                cell_id: (ch_idx + 1) as u8,
                first_sector,
                last_sector,
                duration_secs: 60,
            });
        }
    }

    // Title 2 VOB: 2 chapters × 1 angle = 2 cells with real MPEG-2 video.
    let mut vts2_vob = Vec::new();
    let mut vts2_cells = Vec::new();
    for (ch_idx, lumas) in [[50u8, 80, 110], [130u8, 160, 190]].iter().enumerate() {
        let first_sector = (vts2_vob.len() / 2048) as u32;
        let bytes = build_cell_vob(lumas, VideoAspect::Ratio4x3, &[], &[]);
        vts2_vob.extend_from_slice(&bytes);
        let last_sector = (vts2_vob.len() / 2048).saturating_sub(1) as u32;
        vts2_cells.push(CellSpec {
            vob_id: 2,
            cell_id: (ch_idx + 1) as u8,
            first_sector,
            last_sector,
            duration_secs: 45,
        });
    }

    // Menu VOB (VIDEO_TS.VOB): real PCI 2-button nav pack + MPEG-2 background + 2-button SPU.
    let mut menu_vob = Vec::new();
    menu_vob.extend_from_slice(&menu_pci_nav_pack());
    let menu_video = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 48,
        frame_count: 1,
        aspect: VideoAspect::Ratio16x9,
        telecined: false,
        letterboxed: false,
        luma_level: 36,
    });
    for chunk in menu_video.chunks(1900) {
        menu_vob.extend_from_slice(&ps_pack(0xE0, chunk));
    }
    // Menu subpicture covering both button 1 (y=6..14) and button 2 (y=22..30).
    for (x, y) in [(4u16, 6u16), (4u16, 22u16)] {
        let mut priv_spu = vec![0x20];
        priv_spu.extend_from_slice(&spu_packet(x, y, 1));
        menu_vob.extend_from_slice(&ps_pack(0xBD, &priv_spu));
    }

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
            cells: vts1_cells,
            // Real DVD VM command: SetGPRM r0 = 7 (`0x71 0x00 0x00 0x00 0x00 0x07 0x00 0x00`)
            vm_commands: vec![[0x71, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00]],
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
            cells: vts2_cells,
            vm_commands: vec![],
        }],
    };

    let mut vmg = build_vmg_ifo(&[first.clone(), second.clone()], &[]);
    // Write menu PGC CLUT inside VMGM_PGCI_UT (sector 2, LU at +16, PGC at +32).
    write_pgc_clut(&mut vmg, 2 * 2048 + 32);
    fs::write(video_ts.join("VIDEO_TS.IFO"), vmg).expect("the VMG IFO is written");
    fs::write(video_ts.join("VIDEO_TS.VOB"), menu_vob).expect("the menu VOB is written");

    let mut first_ifo = build_vts_ifo(&first);
    // VTS subtitle pointer table at 0x254: 2 streams ("en", "fr").
    first_ifo[0x254..0x256].copy_from_slice(&2u16.to_be_bytes());
    first_ifo[0x258..0x25A].copy_from_slice(b"en");
    first_ifo[0x25E..0x260].copy_from_slice(b"fr");
    patch_vts_pgc_playback_tables(
        &mut first_ifo,
        2,
        &[1, 3, 5],
        &[0x50, 0xD0, 0x50, 0xD0, 0x50, 0xD0],
    );
    fs::write(video_ts.join("VTS_01_0.IFO"), first_ifo).expect("the first VTS IFO is written");
    fs::write(video_ts.join("VTS_01_1.VOB"), vts1_vob).expect("the first VTS VOB is written");

    let mut second_ifo = build_vts_ifo(&second);
    patch_vts_pgc_playback_tables(&mut second_ifo, 1, &[1, 2], &[0x00, 0x00]);
    fs::write(video_ts.join("VTS_02_0.IFO"), second_ifo).expect("the second VTS IFO is written");
    fs::write(video_ts.join("VTS_02_1.VOB"), vts2_vob).expect("the second VTS VOB is written");

    disc
}

/// Package the real authored DVD fixture into a spec-compliant ISO 9660 + UDF 1.02 `.iso` file.
#[allow(dead_code)]
pub fn dvd_iso_fixture(root: &Path) -> PathBuf {
    let folder = disc_fixture(&root.join("iso-staging"));
    let video_ts = folder.join("VIDEO_TS");
    let mut entries = Vec::new();
    for name in [
        "VIDEO_TS.IFO",
        "VIDEO_TS.VOB",
        "VTS_01_0.IFO",
        "VTS_01_1.VOB",
        "VTS_02_0.IFO",
        "VTS_02_1.VOB",
    ] {
        let p = video_ts.join(name);
        entries.push(ImageInputEntry {
            disc_path: format!("VIDEO_TS/{name}"),
            payload: ImagePayload::Bytes(fs::read(&p).expect("read DVD file for ISO")),
        });
    }
    let iso_path = root.join("authored_dvd.iso");
    write_iso_image(
        &IsoImageSpec {
            volume_label: "AUTHORED_DVD".to_owned(),
            filesystem: DiscFilesystem::Iso9660Udf102,
            entries,
            finalize: true,
        },
        &iso_path,
        &mut |_, _, _| {},
    )
    .expect("author DVD ISO image");
    iso_path
}

/// A 2-title DVD where Title 1 is a 5-second silent warning intro and Title 2
/// is the real 60-second feature, verifying that `auto_skip_warnings` genuinely
/// skips the warning title in playback.
#[allow(dead_code)]
pub fn warning_intro_dvd_fixture(root: &Path) -> PathBuf {
    let disc = root.join("warning-disc");
    let video_ts = disc.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).expect("VIDEO_TS is created");

    let warn_vob = build_cell_vob(&[220, 220], VideoAspect::Ratio16x9, &[], &[]);
    let warn_last = (warn_vob.len() / 2048).saturating_sub(1) as u32;
    let feat_vob = build_cell_vob(
        &[64, 96, 128],
        VideoAspect::Ratio16x9,
        &[(0x80, Ac3Role::Main)],
        &[],
    );
    let feat_last = (feat_vob.len() / 2048).saturating_sub(1) as u32;

    let warn_vts = VtsSpec {
        vts_number: 1,
        aspect: AspectRatio::Ratio16x9,
        angles: 1,
        audio_tracks: vec![],
        pgcs: vec![PgcSpec {
            chapters: 1,
            cells: vec![CellSpec {
                vob_id: 1,
                cell_id: 1,
                first_sector: 0,
                last_sector: warn_last,
                duration_secs: 5,
            }],
            vm_commands: vec![],
        }],
    };
    let feat_vts = VtsSpec {
        vts_number: 2,
        aspect: AspectRatio::Ratio16x9,
        angles: 1,
        audio_tracks: vec![AudioTrack {
            index: 0,
            coding: AudioCoding::Ac3,
            channels: 6,
            language: "en".to_string(),
            role: AudioRole::Normal,
        }],
        pgcs: vec![PgcSpec {
            chapters: 1,
            cells: vec![CellSpec {
                vob_id: 2,
                cell_id: 1,
                first_sector: 0,
                last_sector: feat_last,
                duration_secs: 60,
            }],
            vm_commands: vec![],
        }],
    };

    fs::write(
        video_ts.join("VIDEO_TS.IFO"),
        build_vmg_ifo(&[warn_vts.clone(), feat_vts.clone()], &[]),
    )
    .unwrap();
    let mut w_ifo = build_vts_ifo(&warn_vts);
    patch_vts_pgc_playback_tables(&mut w_ifo, 0, &[1], &[0x00]);
    fs::write(video_ts.join("VTS_01_0.IFO"), w_ifo).unwrap();
    fs::write(video_ts.join("VTS_01_1.VOB"), warn_vob).unwrap();

    let mut f_ifo = build_vts_ifo(&feat_vts);
    patch_vts_pgc_playback_tables(&mut f_ifo, 1, &[1], &[0x00]);
    fs::write(video_ts.join("VTS_02_0.IFO"), f_ifo).unwrap();
    fs::write(video_ts.join("VTS_02_1.VOB"), feat_vob).unwrap();

    disc
}

// ---------------------------------------------------------------------------
// Real authored Blu-ray BDMV fixture (192-byte BDAV M2TS + AC-3 + PGS +
// MovieObject.bdmv + multi-angle + interactive pop-up menu + optional UDF 2.50 ISO)
// ---------------------------------------------------------------------------

fn mpeg_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            crc = if (crc & 0x8000_0000) != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn ts_packet(pid: u16, pusi: bool, cc: u8, payload: &[u8]) -> [u8; 192] {
    let mut unit = [0xFFu8; 192];
    unit[0..4].copy_from_slice(&0u32.to_be_bytes());
    let p = &mut unit[4..192];
    p[0] = 0x47;
    p[1] = if pusi { 0x40 } else { 0x00 } | ((pid >> 8) as u8 & 0x1F);
    p[2] = (pid & 0xFF) as u8;
    let max_pay = 184;
    if payload.len() >= max_pay {
        p[3] = 0x10 | (cc & 0x0F);
        p[4..188].copy_from_slice(&payload[..max_pay]);
    } else {
        let stuff = max_pay - payload.len();
        if stuff == 1 {
            p[3] = 0x30 | (cc & 0x0F);
            p[4] = 0; // 0 extra adaptation bytes (1 byte total)
            p[5..5 + payload.len()].copy_from_slice(payload);
        } else {
            p[3] = 0x30 | (cc & 0x0F);
            p[4] = (stuff - 1) as u8;
            p[5] = 0x00;
            for b in &mut p[6..4 + stuff] {
                *b = 0xFF;
            }
            p[4 + stuff..4 + stuff + payload.len()].copy_from_slice(payload);
        }
    }
    unit
}

fn pes_wrap(stream_id: u8, es: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(14 + es.len());
    out.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    let pes_len = if es.len() + 8 <= u16::MAX as usize {
        (es.len() + 8) as u16
    } else {
        0
    };
    out.extend_from_slice(&pes_len.to_be_bytes());
    out.extend_from_slice(&[0x80, 0x80, 0x05, 0x21, 0x00, 0x01, 0x00, 0x01]);
    out.extend_from_slice(es);
    out
}

fn build_pgs_display_set() -> Vec<u8> {
    let mut segs = Vec::new();
    // PCS (0x16): 1 composition object at (8, 8)
    let mut pcs = vec![0u8; 19];
    pcs[0..2].copy_from_slice(&64u16.to_be_bytes());
    pcs[2..4].copy_from_slice(&48u16.to_be_bytes());
    pcs[4] = 0x10;
    pcs[7] = 0x80; // epoch start
    pcs[10] = 1; // 1 object
    pcs[15..17].copy_from_slice(&8u16.to_be_bytes());
    pcs[17..19].copy_from_slice(&8u16.to_be_bytes());
    segs.push(0x16);
    segs.extend_from_slice(&(pcs.len() as u16).to_be_bytes());
    segs.extend_from_slice(&pcs);

    // PDS (0x14): palette entry 1 = bright yellow opaque
    let pds = [0x00u8, 0x00, 0x01, 220, 146, 16, 255];
    segs.push(0x14);
    segs.extend_from_slice(&(pds.len() as u16).to_be_bytes());
    segs.extend_from_slice(&pds);

    // ODS (0x15): 16x4 solid color-1 RLE bitmap
    let mut rle = Vec::new();
    for _ in 0..4 {
        rle.extend_from_slice(&[0x00, 0x80 | 16, 0x01, 0x00, 0x00]);
    }
    let mut ods = vec![0u8; 11];
    ods[3] = 0xC0; // first & last in sequence
    let obj_len = (4 + rle.len()) as u32;
    ods[4] = ((obj_len >> 16) & 0xFF) as u8;
    ods[5] = ((obj_len >> 8) & 0xFF) as u8;
    ods[6] = (obj_len & 0xFF) as u8;
    ods[7..9].copy_from_slice(&16u16.to_be_bytes());
    ods[9..11].copy_from_slice(&4u16.to_be_bytes());
    ods.extend_from_slice(&rle);
    segs.push(0x15);
    segs.extend_from_slice(&(ods.len() as u16).to_be_bytes());
    segs.extend_from_slice(&ods);

    // END (0x80)
    segs.extend_from_slice(&[0x80, 0x00, 0x00]);
    segs
}

fn build_m2ts_clip(lumas: &[u8], include_pgs: bool) -> Vec<u8> {
    let mut out = Vec::new();
    // PAT (PID 0x0000) -> program 1 on PMT PID 0x0100
    let mut pat = vec![
        0x00, 0x00, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xE1, 0x00,
    ];
    let crc = mpeg_crc32(&pat[1..]);
    pat.extend_from_slice(&crc.to_be_bytes());
    out.extend_from_slice(&ts_packet(0x0000, true, 0, &pat));

    // PMT (PID 0x0100): video MPEG-2 PID 0x1011 (type 0x02), AC-3 audio PID 0x1100 (type 0x81),
    // optional PGS subtitle PID 0x1200 (type 0x90).
    let mut pmt_body = vec![
        0x02, 0xB0, 0x00, // length patched
        0x00, 0x01, 0xC1, 0x00, 0x00, 0xF0, 0x11, // PCR PID 0x1011
        0xF0, 0x00, // program_info_length = 0
        0x02, 0xF0, 0x11, 0xF0, 0x00, // MPEG-2 video PID 0x1011
        0x81, 0xF1, 0x00, 0xF0, 0x00, // AC-3 audio PID 0x1100
    ];
    if include_pgs {
        pmt_body.extend_from_slice(&[0x90, 0xF2, 0x00, 0xF0, 0x00]); // PGS PID 0x1200
    }
    let sec_len = (pmt_body.len() - 3 + 4) as u16;
    pmt_body[1] = 0xB0 | ((sec_len >> 8) as u8 & 0x0F);
    pmt_body[2] = (sec_len & 0xFF) as u8;
    let pmt_crc = mpeg_crc32(&pmt_body);
    pmt_body.extend_from_slice(&pmt_crc.to_be_bytes());
    let mut pmt = vec![0x00];
    pmt.extend_from_slice(&pmt_body);
    out.extend_from_slice(&ts_packet(0x0100, true, 0, &pmt));

    // Video packets on PID 0x1011
    let mut video_es = Vec::new();
    for &luma in lumas {
        video_es.extend_from_slice(&generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 1,
            aspect: VideoAspect::Ratio16x9,
            telecined: false,
            letterboxed: false,
            luma_level: luma,
        }));
    }
    let v_pes = pes_wrap(0xE0, &video_es);
    for (i, chunk) in v_pes.chunks(184).enumerate() {
        out.extend_from_slice(&ts_packet(0x1011, i == 0, (i & 0x0F) as u8, chunk));
    }

    // AC-3 audio packets on PID 0x1100
    let ac3_es = generate_ac3_stream(2, Ac3Role::Main);
    let a_pes = pes_wrap(0xBD, &ac3_es);
    for (i, chunk) in a_pes.chunks(184).enumerate() {
        out.extend_from_slice(&ts_packet(0x1100, i == 0, (i & 0x0F) as u8, chunk));
    }

    // PGS subtitle packets on PID 0x1200
    if include_pgs {
        let pgs = build_pgs_display_set();
        let s_pes = pes_wrap(0xBD, &pgs);
        for (i, chunk) in s_pes.chunks(184).enumerate() {
            out.extend_from_slice(&ts_packet(0x1200, i == 0, (i & 0x0F) as u8, chunk));
        }
    }

    out
}

fn build_movie_object_bdmv() -> Vec<u8> {
    let mut out = vec![0u8; 40];
    out[0..8].copy_from_slice(b"MOBJ0200");
    // Section header at byte 40: section_len (u32), reserved (4), num_objects (u16)
    // Object 0: 1 command -> PlayPL(0) (opcode: group=0, sub=2, opt=0 => 0x0800_0000; dst=0)
    let mut section = Vec::new();
    section.extend_from_slice(&0u32.to_be_bytes()); // section len patched
    section.extend_from_slice(&0u32.to_be_bytes()); // reserved
    section.extend_from_slice(&1u16.to_be_bytes()); // 1 movie object
    section.extend_from_slice(&[0x80, 0x00, 0x00, 0x01]); // resume=1, 1 command
    section.extend_from_slice(&0x0A00_0000u32.to_be_bytes()); // HDMV PlayPL imm_op1=1
    section.extend_from_slice(&0u32.to_be_bytes()); // playlist 00000
    section.extend_from_slice(&0u32.to_be_bytes());
    let len = (section.len() - 4) as u32;
    section[0..4].copy_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&section);
    out
}

fn build_bdmv_index_bytes() -> Vec<u8> {
    let mut out = vec![0u8; 40];
    out[0..8].copy_from_slice(b"INDX0200");
    out[8..12].copy_from_slice(&40u32.to_be_bytes());
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes()); // length patched
                                                 // FirstPlay (object_type=1 -> playlist 0)
    let push_playlist_obj = |buf: &mut Vec<u8>, playlist_ref: u16| {
        buf.extend_from_slice(&[0x40, 0x00, 0x00, 0x00]); // object_type=1 (2 bits) + 30 bits
        buf.extend_from_slice(&[0x00, 0x00]); // playback_type=0 + 14 bits
        buf.extend_from_slice(&playlist_ref.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
    };
    push_playlist_obj(&mut body, 0);
    // TopMenu (object_type=2 -> named "MENU1")
    body.extend_from_slice(&[0x80, 0x00, 0x00, 0x00]);
    body.extend_from_slice(&[0x00, 0x00]);
    body.extend_from_slice(b"MENU1");
    body.push(0x00);
    // 1 title referencing playlist 00000
    body.extend_from_slice(&1u16.to_be_bytes());
    push_playlist_obj(&mut body, 0);
    let len = (body.len() - 4) as u32;
    body[0..4].copy_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&body);
    out
}

fn build_bdmv_mpls_bytes() -> Vec<u8> {
    // Build a spec-compliant MPLS with 1 multi-angle PlayItem (clips 00000 / 00001),
    // video 0x1011, AC-3 audio 0x1100 ("eng"), PGS subtitle 0x1200 ("eng"),
    // IG pop-up menu stream 0x1400, and 2 chapter marks (0 ms and 2000 ms).
    let mut stn = Vec::new();
    stn.extend_from_slice(&0u16.to_be_bytes()); // length patched
    stn.extend_from_slice(&0u16.to_be_bytes()); // reserved
    stn.push(1); // 1 video
    stn.push(1); // 1 audio
    stn.push(1); // 1 PG subtitle
    stn.push(1); // 1 IG menu
    stn.push(0); // 0 sec audio
    stn.push(0); // 0 sec video
    stn.push(0); // 0 PiP
    stn.push(0); // 0 enhancement
    stn.extend_from_slice(&0u32.to_be_bytes());
    // Video stream entry (type 1, pid 0x1011, coding 0x02 MPEG-2, format=6 1080p, rate=4 29.97)
    stn.extend_from_slice(&[3, 1, 0x10, 0x11, 2, 0x02, 0x64]);
    // Audio stream entry (type 1, pid 0x1100, coding 0x81 AC-3, "eng")
    stn.extend_from_slice(&[3, 1, 0x11, 0x00, 5, 0x81, 0x31, b'e', b'n', b'g']);
    // PG subtitle entry (type 1, pid 0x1200, coding 0x90 PGS, "eng")
    stn.extend_from_slice(&[3, 1, 0x12, 0x00, 4, 0x90, b'e', b'n', b'g']);
    // IG menu entry (type 1, pid 0x1400, coding 0x91 IG, "eng")
    stn.extend_from_slice(&[3, 1, 0x14, 0x00, 4, 0x91, b'e', b'n', b'g']);
    let stn_len = (stn.len() - 2) as u16;
    stn[0..2].copy_from_slice(&stn_len.to_be_bytes());

    let mut pi = Vec::new();
    pi.extend_from_slice(&0u16.to_be_bytes()); // length patched
    pi.extend_from_slice(b"00000M2TS");
    pi.extend_from_slice(&[0x00, 0x11]); // 11 zero bits + multi_angle=1 + conn=1
    pi.push(0); // stc_id
    pi.extend_from_slice(&0u32.to_be_bytes()); // in_time = 0
    pi.extend_from_slice(&180_000u32.to_be_bytes()); // out_time = 4000 ms (at 45 kHz)
    pi.extend_from_slice(&[0u8; 8]); // UO mask
    pi.push(0x80); // random_access=1
    pi.push(0); // still_mode=0
    pi.extend_from_slice(&0u16.to_be_bytes());
    // Multi-angle table: 2 angles (angle 1 = 00000, angle 2 = 00001)
    pi.push(2); // angle_count = 2
    pi.push(0); // flags
    pi.extend_from_slice(b"00001M2TS");
    pi.push(0); // angle 2 stc_id
    pi.extend_from_slice(&stn);
    let pi_len = (pi.len() - 2) as u16;
    pi[0..2].copy_from_slice(&pi_len.to_be_bytes());

    let mut list = Vec::new();
    list.extend_from_slice(&0u32.to_be_bytes());
    list.extend_from_slice(&0u16.to_be_bytes());
    list.extend_from_slice(&1u16.to_be_bytes()); // 1 play item
    list.extend_from_slice(&0u16.to_be_bytes()); // 0 sub paths
    list.extend_from_slice(&pi);
    let list_len = (list.len() - 4) as u32;
    list[0..4].copy_from_slice(&list_len.to_be_bytes());

    let mut marks = Vec::new();
    marks.extend_from_slice(&0u32.to_be_bytes());
    marks.extend_from_slice(&2u16.to_be_bytes());
    for time in [0u32, 90_000u32] {
        marks.push(0); // reserved
        marks.push(1); // entry mark
        marks.extend_from_slice(&0u16.to_be_bytes()); // play_item_ref = 0
        marks.extend_from_slice(&time.to_be_bytes());
        marks.extend_from_slice(&0x1011u16.to_be_bytes());
        marks.extend_from_slice(&0u32.to_be_bytes());
    }
    let marks_len = (marks.len() - 4) as u32;
    marks[0..4].copy_from_slice(&marks_len.to_be_bytes());

    let mut out = vec![0u8; 40];
    out[0..8].copy_from_slice(b"MPLS0200");
    // AppInfoPlayList (18 bytes after 40)
    let app = [
        0, 0, 0, 14, // len = 14
        0, 1, // playback_type = 1 (movie)
        0, 0, // count
        0, 0, 0, 0, 0, 0, 0, 0, // UO mask
        0x80, 0x00, // random_access=1
    ];
    out.extend_from_slice(&app);
    let list_pos = out.len() as u32;
    out.extend_from_slice(&list);
    let mark_pos = out.len() as u32;
    out.extend_from_slice(&marks);
    out[8..12].copy_from_slice(&list_pos.to_be_bytes());
    out[12..16].copy_from_slice(&mark_pos.to_be_bytes());
    out
}

/// Create a real playable Blu-ray BDMV folder (and optionally package it into
/// a UDF 2.50 `.iso` image) carrying multi-angle M2TS video, AC-3 audio, PGS
/// subtitles, Interactive Graphics pop-up menu metadata, and `MovieObject.bdmv`.
#[allow(dead_code)]
pub fn bluray_fixture(root: &Path, package_iso: bool) -> PathBuf {
    let disc = root.join("bd-disc");
    let bdmv = disc.join("BDMV");
    fs::create_dir_all(bdmv.join("PLAYLIST")).unwrap();
    fs::create_dir_all(bdmv.join("CLIPINF")).unwrap();
    fs::create_dir_all(bdmv.join("STREAM")).unwrap();

    let index_bytes = build_bdmv_index_bytes();
    let mobj_bytes = build_movie_object_bdmv();
    let mpls_bytes = build_bdmv_mpls_bytes();
    let m2ts_ang1 = build_m2ts_clip(&[48, 84, 120], true);
    let m2ts_ang2 = build_m2ts_clip(&[190, 210, 230], true);

    fs::write(bdmv.join("index.bdmv"), &index_bytes).unwrap();
    fs::write(bdmv.join("MovieObject.bdmv"), &mobj_bytes).unwrap();
    fs::write(bdmv.join("PLAYLIST/00000.mpls"), &mpls_bytes).unwrap();
    fs::write(bdmv.join("STREAM/00000.m2ts"), &m2ts_ang1).unwrap();
    fs::write(bdmv.join("STREAM/00001.m2ts"), &m2ts_ang2).unwrap();

    if !package_iso {
        return disc;
    }

    let iso_path = root.join("authored_bluray.iso");
    write_iso_image(
        &IsoImageSpec {
            volume_label: "AUTHORED_BDMV".to_owned(),
            filesystem: DiscFilesystem::Udf250,
            entries: vec![
                ImageInputEntry {
                    disc_path: "BDMV/index.bdmv".into(),
                    payload: ImagePayload::Bytes(index_bytes),
                },
                ImageInputEntry {
                    disc_path: "BDMV/MovieObject.bdmv".into(),
                    payload: ImagePayload::Bytes(mobj_bytes),
                },
                ImageInputEntry {
                    disc_path: "BDMV/PLAYLIST/00000.mpls".into(),
                    payload: ImagePayload::Bytes(mpls_bytes),
                },
                ImageInputEntry {
                    disc_path: "BDMV/STREAM/00000.m2ts".into(),
                    payload: ImagePayload::Bytes(m2ts_ang1),
                },
                ImageInputEntry {
                    disc_path: "BDMV/STREAM/00001.m2ts".into(),
                    payload: ImagePayload::Bytes(m2ts_ang2),
                },
            ],
            finalize: true,
        },
        &iso_path,
        &mut |_, _, _| {},
    )
    .expect("author Blu-ray UDF 2.50 ISO image");
    iso_path
}

/// Multi-cell progressive DVD fixture carrying 40 distinct frames across 2 cells
/// (exceeding the old 24-frame prefix ceiling) to verify progressive decoding
/// and truthful end-of-stream stopping without modulo looping.
#[allow(dead_code)]
pub fn long_progressive_dvd_fixture(root: &Path) -> PathBuf {
    let disc = root.join("long-progressive-dvd");
    let video_ts = disc.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).expect("VIDEO_TS is created");

    let mut vob = Vec::new();
    let mut cells = Vec::new();
    let cell1_lumas: Vec<u8> = (0..20u8).map(|i| 24 + i * 4).collect();
    let cell2_lumas: Vec<u8> = (0..20u8).map(|i| 120 + i * 5).collect();
    for (idx, lumas) in [&cell1_lumas, &cell2_lumas].iter().enumerate() {
        let first_sector = (vob.len() / 2048) as u32;
        let bytes = build_cell_vob(lumas, VideoAspect::Ratio16x9, &[(0x80, Ac3Role::Main)], &[]);
        vob.extend_from_slice(&bytes);
        let last_sector = (vob.len() / 2048).saturating_sub(1) as u32;
        cells.push(CellSpec {
            vob_id: 1,
            cell_id: (idx + 1) as u8,
            first_sector,
            last_sector,
            duration_secs: 2,
        });
    }
    let vts = VtsSpec {
        vts_number: 1,
        aspect: AspectRatio::Ratio16x9,
        angles: 1,
        audio_tracks: vec![AudioTrack {
            index: 0,
            coding: AudioCoding::Ac3,
            channels: 2,
            language: "en".to_string(),
            role: AudioRole::Normal,
        }],
        pgcs: vec![PgcSpec {
            chapters: 2,
            cells,
            vm_commands: vec![],
        }],
    };
    fs::write(
        video_ts.join("VIDEO_TS.IFO"),
        build_vmg_ifo(std::slice::from_ref(&vts), &[]),
    )
    .unwrap();
    let mut ifo = build_vts_ifo(&vts);
    patch_vts_pgc_playback_tables(&mut ifo, 1, &[1, 2], &[0x00, 0x00]);
    fs::write(video_ts.join("VTS_01_0.IFO"), ifo).unwrap();
    fs::write(video_ts.join("VTS_01_1.VOB"), vob).unwrap();
    disc
}

/// Two-title DVD fixture verifying truthful high-resolution LPCM decoding and
/// honest DTS bitstream-only reporting:
/// - Title 1: real DVD 24-bit 96 kHz stereo LPCM (`0xA0`)
/// - Title 2: real ETSI TS 102 114 DTS 5.1 48 kHz 24-bit syncframe (`0x88`)
#[allow(dead_code)]
pub fn lpcm_dts_dvd_fixture(root: &Path) -> PathBuf {
    let disc = root.join("lpcm-dts-dvd");
    let video_ts = disc.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).expect("VIDEO_TS is created");

    // Title 1: MPEG-2 + real 24-bit 96 kHz stereo DVD LPCM private_stream_1 (0xA0)
    let mut vts1_vob = build_cell_vob(&[60, 90, 120, 150], VideoAspect::Ratio16x9, &[], &[]);
    let mut lpcm_priv = vec![
        0xA0, // LPCM substream 0
        0x01,
        0x00,
        0x04,                    // frame count + access unit ptr
        0x00,                    // flags
        (2 << 6) | (1 << 4) | 1, // 24-bit (quant=2), 96 kHz (rate=1), 2 ch (ch-1=1)
        0x80,                    // DRC
    ];
    // 16 stereo 24-bit frames (8 pairs of 2 frames, 12 bytes per pair = 96 bytes)
    for _ in 0..8 {
        for _ in 0..4 {
            lpcm_priv.extend_from_slice(&0x4000i16.to_be_bytes());
        }
        lpcm_priv.extend_from_slice(&[0x12, 0x34, 0x56, 0x78]);
    }
    vts1_vob.extend_from_slice(&ps_pack(0xBD, &lpcm_priv));
    let vts1_last = (vts1_vob.len() / 2048).saturating_sub(1) as u32;

    // Title 2: MPEG-2 + real ETSI TS 102 114 DTS 5.1 48 kHz 24-bit syncframe (0x88)
    let mut vts2_vob = build_cell_vob(&[70, 100, 130, 160], VideoAspect::Ratio16x9, &[], &[]);
    let mut dts = vec![0u8; 128];
    dts[0..4].copy_from_slice(&0x7FFE_8001u32.to_be_bytes());
    let set_bits = |buf: &mut [u8], start: usize, len: usize, val: u32| {
        for i in 0..len {
            let bit = ((val >> (len - 1 - i)) & 1) as u8;
            let b = start + i;
            buf[b / 8] |= bit << (7 - (b % 8));
        }
    };
    set_bits(&mut dts, 46, 14, 127); // fsize = 128 bytes
    set_bits(&mut dts, 60, 6, 9); // amode = 9 (5ch)
    set_bits(&mut dts, 66, 4, 13); // sfreq = 13 (48 kHz)
    set_bits(&mut dts, 85, 2, 1); // lff = 1 (+LFE -> 6ch)
    set_bits(&mut dts, 95, 3, 6); // pcmr = 6 (24-bit)
    let mut dts_priv = vec![0x88, 0x01, 0x00, 0x01];
    dts_priv.extend_from_slice(&dts);
    vts2_vob.extend_from_slice(&ps_pack(0xBD, &dts_priv));
    let vts2_last = (vts2_vob.len() / 2048).saturating_sub(1) as u32;

    let t1 = VtsSpec {
        vts_number: 1,
        aspect: AspectRatio::Ratio16x9,
        angles: 1,
        audio_tracks: vec![AudioTrack {
            index: 0,
            coding: AudioCoding::Lpcm,
            channels: 2,
            language: "en".to_string(),
            role: AudioRole::Normal,
        }],
        pgcs: vec![PgcSpec {
            chapters: 1,
            cells: vec![CellSpec {
                vob_id: 1,
                cell_id: 1,
                first_sector: 0,
                last_sector: vts1_last,
                duration_secs: 10,
            }],
            vm_commands: vec![],
        }],
    };
    let t2 = VtsSpec {
        vts_number: 2,
        aspect: AspectRatio::Ratio16x9,
        angles: 1,
        audio_tracks: vec![AudioTrack {
            index: 0,
            coding: AudioCoding::Dts,
            channels: 6,
            language: "ja".to_string(),
            role: AudioRole::Normal,
        }],
        pgcs: vec![PgcSpec {
            chapters: 1,
            cells: vec![CellSpec {
                vob_id: 2,
                cell_id: 1,
                first_sector: 0,
                last_sector: vts2_last,
                duration_secs: 10,
            }],
            vm_commands: vec![],
        }],
    };

    fs::write(
        video_ts.join("VIDEO_TS.IFO"),
        build_vmg_ifo(&[t1.clone(), t2.clone()], &[]),
    )
    .unwrap();
    let mut ifo1 = build_vts_ifo(&t1);
    // Set VTS_AST_ATR[0] byte 1 quantization=2 (24-bit) and sample_rate=1 (96 kHz).
    ifo1[0x205] = (2 << 6) | (1 << 4) | 1;
    patch_vts_pgc_playback_tables(&mut ifo1, 1, &[1], &[0x00]);
    fs::write(video_ts.join("VTS_01_0.IFO"), ifo1).unwrap();
    fs::write(video_ts.join("VTS_01_1.VOB"), vts1_vob).unwrap();

    let mut ifo2 = build_vts_ifo(&t2);
    patch_vts_pgc_playback_tables(&mut ifo2, 1, &[1], &[0x00]);
    fs::write(video_ts.join("VTS_02_0.IFO"), ifo2).unwrap();
    fs::write(video_ts.join("VTS_02_1.VOB"), vts2_vob).unwrap();
    disc
}

/// Authored DVD whose PCI menu button 1 carries an unsupported DVD VM opcode
/// (`0xFF`) to verify explicit scoped refusal rather than silent no-op.
#[allow(dead_code)]
pub fn unsupported_vm_dvd_fixture(root: &Path) -> PathBuf {
    let disc = disc_fixture(root);
    let menu_path = disc.join("VIDEO_TS/VIDEO_TS.VOB");
    let mut menu = fs::read(&menu_path).expect("read menu VOB");
    // Patch Button 1 command at sector 0, PCI pkt + 0x8E + 10 -> 0xFF unsupported class/op.
    let cmd_off = 21 + 0x8E + 10;
    menu[cmd_off..cmd_off + 8].copy_from_slice(&[0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    fs::write(&menu_path, menu).expect("write patched menu VOB");
    disc
}
