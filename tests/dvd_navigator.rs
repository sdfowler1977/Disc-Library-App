//! Tests for the DVD-Video VTS_IFO navigator and subpicture decoder.
//!
//! The module is compiled into this test crate through the `#[path]` include
//! below; nothing else in the product tree references it.

#[path = "../src/dvd_navigator.rs"]
mod dvd_navigator;

use dvd_navigator::*;

// ---------------------------------------------------------------------------
// Synthetic VTS IFO builder.
// ---------------------------------------------------------------------------

/// One twenty-four-byte cell playback entry: a condition byte, a four-byte
/// BCD playback time and first/last sector numbers.
fn cell_entry(condition: u8, dur: [u8; 4], first: u32, last: u32) -> [u8; 24] {
    let mut e = [0u8; 24];
    e[0] = condition;
    e[4..8].copy_from_slice(&dur);
    e[8..12].copy_from_slice(&first.to_be_bytes());
    e[20..24].copy_from_slice(&last.to_be_bytes());
    e
}

struct PgcSpec {
    programs: Vec<u8>,
    cells: Vec<[u8; 24]>,
}

/// Build a spec-shaped VTS_XX_0.IFO image: the DVDVIDEO-VTS magic, the
/// VTS_PGCIT sector pointer at 0xCC, a two-sector PGCIT and one program chain
/// per specification, each with a program map and a cell playback table.
fn build_vts_ifo(pgcs: &[PgcSpec]) -> Vec<u8> {
    const PGCIT_SECTOR: u32 = 2;
    let pgcit_base = PGCIT_SECTOR as usize * 2048;

    let mut pgc_bases = Vec::new();
    let mut off = pgcit_base + 8 + 8 * pgcs.len();
    for spec in pgcs {
        pgc_bases.push(off);
        off += 0xEC + spec.programs.len() + 24 * spec.cells.len();
    }
    let mut image = vec![0u8; off.max(3 * 2048)];
    image[0..12].copy_from_slice(b"DVDVIDEO-VTS");
    image[0xCC..0xD0].copy_from_slice(&PGCIT_SECTOR.to_be_bytes());

    image[pgcit_base..pgcit_base + 2].copy_from_slice(&(pgcs.len() as u16).to_be_bytes());
    for (k, spec) in pgcs.iter().enumerate() {
        let srp = pgcit_base + 8 + 8 * k;
        image[srp] = 0x81;
        let pgc_base = pgc_bases[k];
        image[srp + 4..srp + 8]
            .copy_from_slice(&((pgc_base - pgcit_base) as u32).to_be_bytes());

        image[pgc_base + 2] = spec.programs.len() as u8;
        image[pgc_base + 3] = spec.cells.len() as u8;
        let map_off = 0xECusize;
        image[pgc_base + 0xE6..pgc_base + 0xE8].copy_from_slice(&(map_off as u16).to_be_bytes());
        let cell_off = map_off + spec.programs.len();
        image[pgc_base + 0xE8..pgc_base + 0xEA]
            .copy_from_slice(&(cell_off as u16).to_be_bytes());
        for (i, &v) in spec.programs.iter().enumerate() {
            image[pgc_base + map_off + i] = v;
        }
        for (i, entry) in spec.cells.iter().enumerate() {
            let at = pgc_base + cell_off + 24 * i;
            image[at..at + 24].copy_from_slice(entry);
        }
    }
    image
}

/// A ten-second cell at 25 Hz: zero hours, zero minutes, ten seconds, zero
/// frames, with the 25 Hz rate bits set in the frame byte's top bits.
const TEN_SECONDS_25HZ: [u8; 4] = [0x00, 0x00, 0x10, 0x40];

// ---------------------------------------------------------------------------
// Program chain, chapter and cell navigation.
// ---------------------------------------------------------------------------

#[test]
fn pgc_program_chain_cell_and_chapter_navigation() {
    let spec = PgcSpec {
        programs: vec![1, 3, 5],
        cells: vec![
            cell_entry(0x00, TEN_SECONDS_25HZ, 1000, 1044),
            cell_entry(0x20, TEN_SECONDS_25HZ, 1045, 1089),
            cell_entry(0x80, TEN_SECONDS_25HZ, 1090, 1134),
            cell_entry(0x00, TEN_SECONDS_25HZ, 1135, 1179),
            cell_entry(0x00, TEN_SECONDS_25HZ, 1180, 1224),
        ],
    };
    let image = build_vts_ifo(&[spec]);
    let ifo = VtsIfo::parse(&image).expect("synthetic image parses");
    assert_eq!(ifo.pgc_count(), 1);
    assert_eq!(ifo.pgcs().len(), 1);

    let pgc = ifo.pgc(0).expect("first chain");
    assert!(ifo.pgc(1).is_err());
    assert_eq!(pgc.cell_count(), 5);
    assert_eq!(pgc.program_count(), 3);
    assert_eq!(pgc.cells().len(), 5);
    assert_eq!(pgc.program_map(), &[1, 3, 5]);

    // Cell playback information comes straight from the cell table.
    let c0 = pgc.cell(0).expect("cell one");
    assert_eq!(c0.index, 0);
    assert_eq!(c0.condition, 0x00);
    assert_eq!(c0.role, CellRole::Normal);
    assert_eq!(c0.duration_frames, 250);
    assert_eq!(c0.frame_rate, 25);
    assert_eq!(c0.first_sector, 1000);
    assert_eq!(c0.last_sector, 1044);
    assert_eq!(c0.raw[0], 0x00);
    assert_eq!(c0.raw[8..12], 1000u32.to_be_bytes());
    assert_eq!(pgc.cell(4).expect("cell five").first_sector, 1180);
    assert!(pgc.cell(5).is_err());

    // The program map is the chapter map: each program starts a chapter.
    let chapters = pgc.chapters().expect("chapter map");
    assert_eq!(chapters.len(), 3);
    assert_eq!(chapters[0].number, 1);
    assert_eq!(chapters[0].start_cell, 0);
    assert_eq!(chapters[0].start_sector, 1000);
    assert_eq!(chapters[0].start_frame, 0);
    assert_eq!(chapters[0].frame_count, 500);
    assert_eq!(chapters[1].number, 2);
    assert_eq!(chapters[1].start_cell, 2);
    assert_eq!(chapters[1].start_sector, 1090);
    assert_eq!(chapters[1].start_frame, 500);
    assert_eq!(chapters[1].frame_count, 500);
    assert_eq!(chapters[2].number, 3);
    assert_eq!(chapters[2].start_cell, 4);
    assert_eq!(chapters[2].start_frame, 1000);
    // The last chapter covers only the final cell.
    assert_eq!(chapters[2].frame_count, 250);
    assert_eq!(pgc.playback_path().expect("path"), vec![0, 1, 2, 3, 4]);

    // Malformed images are refused.
    assert!(VtsIfo::parse(b"not a DVD IFO").is_err());
    let mut bad_magic = image;
    bad_magic[0] = b'X';
    assert!(VtsIfo::parse(&bad_magic).is_err());
}

#[test]
fn chapter_map_errors_on_inconsistent_program_maps() {
    // Program two points at a cell the feature path never reaches.
    let spec = PgcSpec {
        programs: vec![1, 3],
        cells: vec![cell_entry(0x00, TEN_SECONDS_25HZ, 100, 144)],
    };
    let ifo = VtsIfo::parse(&build_vts_ifo(&[spec])).expect("parses");
    assert!(ifo.pgc(0).expect("chain").chapters().is_err());

    // A chain without a program map has no chapters.
    let mut no_map = build_vts_ifo(&[PgcSpec {
        programs: vec![1],
        cells: vec![cell_entry(0x00, TEN_SECONDS_25HZ, 100, 144)],
    }]);
    // Zero out the program-map offset field and the map itself.
    let pgc_base = 2 * 2048 + 8 + 8;
    no_map[pgc_base + 0xE6] = 0;
    no_map[pgc_base + 0xE7] = 0;
    let ifo2 = VtsIfo::parse(&no_map).expect("parses");
    assert!(ifo2.pgc(0).expect("chain").program_map().is_empty());
    assert!(ifo2.pgc(0).expect("chain").chapters().is_err());
}

// ---------------------------------------------------------------------------
// Multi-angle cell filtering.
// ---------------------------------------------------------------------------

#[test]
fn multi_angle_cell_filtering_selects_one_cell_per_block() {
    let spec = PgcSpec {
        programs: vec![1, 6],
        cells: vec![
            cell_entry(0x00, TEN_SECONDS_25HZ, 100, 144),
            cell_entry(0x00, TEN_SECONDS_25HZ, 145, 189),
            cell_entry(0x50, [0x00, 0x00, 0x12, 0x40], 190, 234),
            cell_entry(0x90, [0x00, 0x00, 0x12, 0x40], 191, 235),
            cell_entry(0xD0, [0x00, 0x00, 0x12, 0x40], 192, 236),
            cell_entry(0x00, TEN_SECONDS_25HZ, 237, 281),
            cell_entry(0x00, TEN_SECONDS_25HZ, 282, 326),
        ],
    };
    let ifo = VtsIfo::parse(&build_vts_ifo(&[spec])).expect("parses");
    let pgc = ifo.pgc(0).expect("chain");

    let blocks = pgc.angle_blocks();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].start_cell, 2);
    assert_eq!(blocks[0].cells, vec![2, 3, 4]);
    for cell in &blocks[0].cells {
        let info = pgc.cell(*cell).expect("block cell");
        assert_eq!(info.duration_frames, 300);
    }

    // Angle one is the feature path; angles two and three swap in their own
    // cell while every ordinary cell stays in place.
    assert_eq!(pgc.playback_path().expect("path"), vec![0, 1, 2, 5, 6]);
    assert_eq!(pgc.cells_for_angle(1).expect("angle 1"), vec![0, 1, 2, 5, 6]);
    assert_eq!(pgc.cells_for_angle(2).expect("angle 2"), vec![0, 1, 3, 5, 6]);
    assert_eq!(pgc.cells_for_angle(3).expect("angle 3"), vec![0, 1, 4, 5, 6]);
    assert!(pgc.cells_for_angle(0).is_err());
    assert!(pgc.cells_for_angle(4).is_err());

    // A block whose cells disagree about duration is not one clock slot.
    let mixed = PgcSpec {
        programs: vec![1],
        cells: vec![
            cell_entry(0x50, [0x00, 0x00, 0x12, 0x40], 190, 234),
            cell_entry(0x90, [0x00, 0x00, 0x11, 0x40], 191, 235),
            cell_entry(0xD0, [0x00, 0x00, 0x12, 0x40], 192, 236),
        ],
    };
    let ifo2 = VtsIfo::parse(&build_vts_ifo(&[mixed])).expect("parses");
    assert!(ifo2.pgc(0).expect("chain").cells_for_angle(1).is_err());

    // A block that never closes with an angle-last cell is refused.
    let unclosed = PgcSpec {
        programs: vec![1],
        cells: vec![
            cell_entry(0x50, [0x00, 0x00, 0x12, 0x40], 190, 234),
            cell_entry(0x90, [0x00, 0x00, 0x12, 0x40], 191, 235),
        ],
    };
    let ifo3 = VtsIfo::parse(&build_vts_ifo(&[unclosed])).expect("parses");
    assert!(ifo3.pgc(0).expect("chain").cells_for_angle(1).is_err());

    // An angle cell with no angle-first cell before it is refused.
    let stray = PgcSpec {
        programs: vec![1],
        cells: vec![
            cell_entry(0x00, TEN_SECONDS_25HZ, 100, 144),
            cell_entry(0x90, [0x00, 0x00, 0x12, 0x40], 145, 189),
        ],
    };
    let ifo4 = VtsIfo::parse(&build_vts_ifo(&[stray])).expect("parses");
    assert!(ifo4.pgc(0).expect("chain").cells_for_angle(1).is_err());
}

// ---------------------------------------------------------------------------
// Seamless-branching chapter map.
// ---------------------------------------------------------------------------

#[test]
fn seamless_branching_cells_stay_on_the_chapter_map() {
    let spec = PgcSpec {
        programs: vec![1, 3],
        cells: vec![
            cell_entry(0x00, TEN_SECONDS_25HZ, 100, 144),
            cell_entry(0x10, TEN_SECONDS_25HZ, 145, 189),
            cell_entry(0x00, TEN_SECONDS_25HZ, 190, 234),
            cell_entry(0xF0, TEN_SECONDS_25HZ, 235, 279),
        ],
    };
    let ifo = VtsIfo::parse(&build_vts_ifo(&[spec])).expect("parses");
    let pgc = ifo.pgc(0).expect("chain");

    // Condition markers outside the normal and angle set are branch cells.
    assert_eq!(pgc.branch_cells(), vec![1, 3]);
    assert_eq!(pgc.cell(1).expect("branch").role, CellRole::Branch);

    // The navigator follows branching cells in sequence order.
    assert_eq!(pgc.playback_path().expect("path"), vec![0, 1, 2, 3]);

    // The chapter map still splits on the program map.
    let chapters = pgc.chapters().expect("chapters");
    assert_eq!(chapters.len(), 2);
    assert_eq!(chapters[0].start_cell, 0);
    assert_eq!(chapters[1].start_cell, 2);
    assert_eq!(chapters[1].start_frame, 500);
}

// ---------------------------------------------------------------------------
// Color lookup table.
// ---------------------------------------------------------------------------

#[test]
fn clut_converts_ycbcr_entries_to_rgb() {
    // Achromatic entries convert exactly.
    assert_eq!(ycbcr_to_rgb(128, 128, 128), [128, 128, 128]);
    assert_eq!(ycbcr_to_rgb(255, 128, 128), [255, 255, 255]);
    assert_eq!(ycbcr_to_rgb(0, 128, 128), [0, 0, 0]);

    // BT.601 primaries land where the published weights put them.
    assert_eq!(ycbcr_to_rgb(76, 85, 255), [254, 0, 0]);
    assert_eq!(ycbcr_to_rgb(29, 255, 128), [29, 0, 254]);
    assert_eq!(ycbcr_to_rgb(150, 44, 21), [0, 255, 1]);

    let mut entries = [[0u8; 3]; 16];
    entries[0] = [128, 128, 128];
    entries[14] = [255, 128, 128];
    let clut = Clut::new(entries);
    assert_eq!(clut.ycbcr(0).expect("entry"), [128, 128, 128]);
    assert_eq!(clut.rgb(0).expect("entry"), [128, 128, 128]);
    assert_eq!(clut.rgb(14).expect("entry"), [255, 255, 255]);
    assert!(clut.rgb(16).is_err());
    assert!(clut.ycbcr(16).is_err());
    let rgb = clut.to_rgb();
    assert_eq!(rgb.len(), 16);
    assert_eq!(rgb[14], [255, 255, 255]);

    let mut raw = [0u8; 48];
    raw[0] = 128;
    raw[1] = 128;
    raw[2] = 128;
    raw[42] = 255;
    raw[43] = 128;
    raw[44] = 128;
    let clut2 = Clut::from_bytes(&raw).expect("table");
    assert_eq!(clut2.rgb(0).expect("entry"), [128, 128, 128]);
    assert_eq!(clut2.rgb(14).expect("entry"), [255, 255, 255]);
    assert!(Clut::from_bytes(&raw[..47]).is_err());
}

// ---------------------------------------------------------------------------
// Subpicture unit decoding.
// ---------------------------------------------------------------------------

/// A two-byte-offset subpicture packet: one highlighted control record with
/// start, end, colormap and alpha commands over a four-by-two display area.
/// Each field encodes two pixels of color one followed by the fill-rest-of-
/// line code for color three.
fn spu_highlight_packet() -> Vec<u8> {
    let mut p: Vec<u8> = Vec::new();
    p.extend_from_slice(&[0x00, 0x00]); // packet size, patched below
    p.extend_from_slice(&[0x00, 0x04]); // control record offset
    p.extend_from_slice(&[0x00, 0x5A]); // record date: 90 -> 1024 ms
    p.extend_from_slice(&[0x00, 0x00]); // chain end
    p.push(0x00); // highlight control
    p.push(0x01); // start time
    p.push(0x02); // end time
    p.extend_from_slice(&[0x03, 0xE1, 0x42]); // colormap -> [2, 4, 1, 14]
    p.extend_from_slice(&[0x04, 0xF0, 0x03]); // alpha -> [3, 0, 0, 15]
    p.extend_from_slice(&[0x05, 0x00, 0x00, 0x03, 0x00, 0x00, 0x01]); // area (0,0)-(3,1)
    p.extend_from_slice(&[0x06, 0x00, 0x1E, 0x00, 0x21]); // field offsets 30 and 33
    p.push(0xFF); // end of control list
    p.extend_from_slice(&[0x90, 0x00, 0x30]); // field zero RLE
    p.extend_from_slice(&[0x90, 0x00, 0x30]); // field one RLE
    let size = p.len() as u16;
    p[0] = (size >> 8) as u8;
    p[1] = (size & 0xFF) as u8;
    p
}

#[test]
fn spu_rle_bitmap_decodes_with_highlight_and_alpha_controls() {
    let packet = spu_highlight_packet();
    let subs = parse_spu(&packet).expect("packet parses");
    assert_eq!(subs.len(), 1);
    let spu = &subs[0];

    // The highlight control marks the subpicture; the record date sets both
    // timing endpoints.
    assert!(spu.highlighted);
    assert_eq!(spu.start_ms, 1024);
    assert_eq!(spu.end_ms, 1024);
    assert_eq!(
        (spu.x, spu.y, spu.width, spu.height),
        (0, 0, 4, 2)
    );
    assert!(!spu.is_8bit);

    // The control-sequence colormap and alpha survive decoding.
    assert_eq!(spu.colormap, [2, 4, 1, 14]);
    assert_eq!(spu.alpha, [3, 0, 0, 15]);

    // Two pixels of color one, then the fill-rest-of-line code fills the rest
    // of the row with color three; both interlaced fields carry the same row.
    assert_eq!(spu.bitmap, vec![1, 1, 3, 3, 1, 1, 3, 3]);

    // Compositing through the color table: color one has alpha zero and
    // renders black; color three maps through colormap[3] = 14 to the entry
    // [255, 128, 128], which converts to white.
    let mut entries = [[0u8; 3]; 16];
    entries[14] = [255, 128, 128];
    let clut = Clut::new(entries);
    assert_eq!(
        spu.paint(&clut),
        vec![
            [0, 0, 0],
            [0, 0, 0],
            [255, 255, 255],
            [255, 255, 255],
            [0, 0, 0],
            [0, 0, 0],
            [255, 255, 255],
            [255, 255, 255]
        ]
    );

    // A truncated packet is refused rather than half-decoded.
    assert!(parse_spu(&packet[..10]).is_err());
    assert!(parse_spu(&[]).is_err());
}

#[test]
fn spu_rle_deinterlaces_top_and_bottom_fields() {
    // A four-by-four area: field zero paints color two, field one color one.
    // After deinterlacing, even rows carry the top field and odd rows the
    // bottom field.
    let mut p: Vec<u8> = Vec::new();
    p.extend_from_slice(&[0x00, 0x00]); // packet size, patched below
    p.extend_from_slice(&[0x00, 0x04]); // control record offset
    p.extend_from_slice(&[0x00, 0x64]); // record date: 100 -> 1137 ms
    p.extend_from_slice(&[0x00, 0x00]); // chain end
    p.push(0x01); // start time
    p.push(0x02); // end time
    p.extend_from_slice(&[0x05, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03]); // area (0,0)-(3,3)
    p.extend_from_slice(&[0x06, 0x00, 0x17, 0x00, 0x19]); // field offsets 23 and 25
    p.push(0xFF); // end of control list
    p.extend_from_slice(&[0x12, 0x12]); // field zero: two rows of four color twos
    p.extend_from_slice(&[0x11, 0x11]); // field one: two rows of four color ones
    let size = p.len() as u16;
    p[0] = (size >> 8) as u8;
    p[1] = (size & 0xFF) as u8;

    let subs = parse_spu(&p).expect("packet parses");
    assert_eq!(subs.len(), 1);
    let spu = &subs[0];
    assert_eq!(spu.width, 4);
    assert_eq!(spu.height, 4);
    assert_eq!(spu.start_ms, 1137);
    assert_eq!(spu.end_ms, 1137);
    assert!(!spu.highlighted);
    assert_eq!(
        spu.bitmap,
        vec![
            2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1
        ]
    );
}

// ---------------------------------------------------------------------------
// Real disc: Book of Life VTS_02_0.IFO.
// ---------------------------------------------------------------------------

#[test]
fn real_disc_book_of_life_program_chain_navigation() {
    let bytes =
        std::fs::read("tests/fixtures/book_of_life/VIDEO_TS/VTS_02_0.IFO").expect("fixture");
    let ifo = VtsIfo::parse(&bytes).expect("real VTS IFO parses");
    assert_eq!(ifo.pgc_count(), 2);

    let feature = ifo.pgc(0).expect("feature chain");
    assert_eq!(feature.cell_count(), 70);
    assert_eq!(feature.program_count(), 29);
    assert_eq!(
        feature.program_map(),
        &[
            1, 2, 3, 4, 6, 7, 9, 11, 13, 17, 23, 25, 28, 29, 32, 35, 36, 37, 38, 39, 40, 41, 42,
            45, 48, 49, 50, 52, 68
        ]
    );

    // Cell playback information read off the disc.
    let first = feature.cell(0).expect("cell one");
    assert_eq!(first.condition, 0x02);
    assert_eq!(first.role, CellRole::Normal);
    assert_eq!(first.first_sector, 142);
    assert_eq!(first.last_sector, 64746);
    assert_eq!(first.frame_rate, 30);

    let angle_first = feature.cell(52).expect("cell fifty-three");
    assert_eq!(angle_first.condition, 0x5F);
    assert_eq!(angle_first.role, CellRole::AngleFirst);
    assert_eq!(angle_first.first_sector, 2102802);
    assert_eq!(angle_first.last_sector, 2135879);
    assert_eq!(angle_first.frame_rate, 30);
    // 00 00 37 d1: thirty-seven seconds plus eleven frames at 30 Hz.
    assert_eq!(angle_first.duration_frames, 1121);

    // Six interleaved angle blocks of three angles each cover cells 53-70.
    let blocks = feature.angle_blocks();
    assert_eq!(blocks.len(), 6);
    for (n, block) in blocks.iter().enumerate() {
        assert_eq!(block.start_cell, 52 + 3 * n);
        assert_eq!(block.cells, vec![52 + 3 * n, 53 + 3 * n, 54 + 3 * n]);
    }
    assert!(feature.branch_cells().is_empty());

    // Multi-angle filtering over the real disc.
    let path1 = feature.playback_path().expect("angle one");
    assert_eq!(path1.len(), 58);
    assert_eq!(path1[..52], (0..52).collect::<Vec<usize>>());
    assert_eq!(path1[52..], [52, 55, 58, 61, 64, 67]);
    let path2 = feature.cells_for_angle(2).expect("angle two");
    assert_eq!(path2[52..], [53, 56, 59, 62, 65, 68]);
    let path3 = feature.cells_for_angle(3).expect("angle three");
    assert_eq!(path3[52..], [54, 57, 60, 63, 66, 69]);
    assert!(feature.cells_for_angle(4).is_err());

    // The seamless-branching chapter map: twenty-nine chapters, the last one
    // starting on the final angle block, with frame spans that add up to the
    // feature path length.
    let chapters = feature.chapters().expect("chapter map");
    assert_eq!(chapters.len(), 29);
    assert_eq!(chapters[0].start_cell, 0);
    assert_eq!(chapters[28].number, 29);
    assert_eq!(chapters[28].start_cell, 67);
    assert_eq!(chapters[28].start_sector, 2546618);
    let total: u64 = path1
        .iter()
        .map(|&i| feature.cell(i).expect("path cell").duration_frames)
        .sum();
    let mut expected = 0u64;
    for chapter in &chapters {
        assert_eq!(chapter.start_frame, expected);
        expected += chapter.frame_count;
    }
    assert_eq!(expected, total);

    // The menu chain: one cell, one program.
    let menu = ifo.pgc(1).expect("menu chain");
    assert_eq!(menu.cell_count(), 1);
    assert_eq!(menu.program_count(), 1);
    assert_eq!(menu.program_map(), &[1]);
    let menu_cell = menu.cell(0).expect("menu cell");
    assert_eq!(menu_cell.condition, 0x02);
    assert_eq!(menu_cell.role, CellRole::Normal);
    assert_eq!(menu_cell.first_sector, 0);
    assert_eq!(menu_cell.last_sector, 141);
    // 00 00 00 d5: fifteen frames at 30 Hz.
    assert_eq!(menu_cell.duration_frames, 15);
    assert_eq!(menu.chapters().expect("menu chapters").len(), 1);
}