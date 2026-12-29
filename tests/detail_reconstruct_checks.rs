//! Checks for the multi-frame detail reconstruction.
//!
//! The module under test is pulled in by path because the crate has no
//! library target of its own. Every check is built on a picture that is
//! known exactly: the copies are taken from a continuous scene at a known
//! sub-pixel offset, so the reconstruction can be held against the truth
//! it was asked to recover.

#[path = "../src/detail_reconstruct.rs"]
mod detail_reconstruct;

use detail_reconstruct::{
    compare, diff_map, edge_sharpness_at, psnr_db, reconstruct, register, resample,
    strongest_edge_column, Plane, Settings,
};

/// The width of the picture the checks are taken on.
const WIDTH: usize = 96;
/// The height of the picture the checks are taken on.
const HEIGHT: usize = 64;
/// The column the soft vertical edge of the scene sits on.
const EDGE_COLUMN: usize = 34;
/// The row the soft horizontal edge of the scene sits on.
const EDGE_ROW: usize = 26;
/// The width of the edges of the scene, in pixels.
const EDGE_WIDTH: f64 = 2.0;
/// The size of the moving object of the ghost checks.
const OBJECT: f64 = 6.0;

/// The scene the copies are taken from, as a continuous function of the
/// position in the picture.
///
/// The scene carries a flat field, a soft vertical edge, a soft horizontal
/// edge and a soft blob. The edges are band limited on purpose: a
/// sampled picture cannot carry the place of a hard edge, because every
/// hard edge that falls between two samples looks the same, so a copy
/// taken a fraction of a pixel away would be indistinguishable from a
/// copy taken whole pixels away and the registration would have nothing
/// to read. A picture that was really photographed is band limited too.
fn scene(x: f64, y: f64) -> f64 {
    let mut value = 28.0 + 18.0 * (x / WIDTH as f64);
    value += 90.0 * raised_cosine(x, EDGE_COLUMN as f64, EDGE_WIDTH);
    value += 40.0 * raised_cosine(y, EDGE_ROW as f64, EDGE_WIDTH);
    let blob_x = x - 60.0;
    let blob_y = y - 48.0;
    value += 24.0 * (-(blob_x * blob_x + blob_y * blob_y) / 300.0).exp();
    value.clamp(0.0, 255.0)
}

/// A step from nothing to everything over a width of pixels, rising the
/// way a lens blurs a hard edge.
fn raised_cosine(place: f64, edge: f64, width: f64) -> f64 {
    let step = ((place - edge) / width + 0.5).clamp(0.0, 1.0);
    0.5 - 0.5 * (std::f64::consts::PI * step).cos()
}

/// The scene with a bright square standing at a place of its own.
fn scene_with_object(x: f64, y: f64, object_x: f64) -> f64 {
    let mut value = scene(x, y);
    if x >= object_x && x < object_x + OBJECT && y >= 30.0 && y < 30.0 + OBJECT {
        value = 220.0;
    }
    value
}

/// A noise source that reads the same every time it is run.
struct Noise {
    state: u64,
}

impl Noise {
    fn new(seed: u64) -> Noise {
        Noise { state: seed | 1 }
    }

    fn unit(&mut self) -> f64 {
        let mut value = self.state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.state = value;
        (value >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A sample of a distribution that is close enough to a normal one for
    /// the checks that measure a noise floor.
    fn sample(&mut self) -> f64 {
        let mut total = 0.0;
        for _ in 0..12 {
            total += self.unit();
        }
        total - 6.0
    }
}

/// The eight bit luma of a picture the sampler describes.
fn luma(width: usize, height: usize, mut sampler: impl FnMut(usize, usize) -> f64) -> Vec<u8> {
    let mut luma = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let value = sampler(x, y).round().clamp(0.0, 255.0);
            luma[y * width + x] = value as u8;
        }
    }
    luma
}

/// The scene on its own grid, without noise. This is the truth the
/// reconstruction is measured against.
fn truth_plane() -> Plane {
    let luma = luma(WIDTH, HEIGHT, |x, y| scene(x as f64, y as f64));
    Plane::from_u8(WIDTH, HEIGHT, &luma).expect("the luma plane matches the geometry")
}

/// The copies of the recording, each one taken with the scene offset and
/// carrying its own noise.
fn copies(shifts: &[(f64, f64)], sigma: f64) -> Vec<Plane> {
    shifts
        .iter()
        .enumerate()
        .map(|(index, (shift_x, shift_y))| {
            let mut noise =
                Noise::new(0x9E37_79B9_7F4A_7C15 ^ ((index as u64 + 1) * 0x100_0000_01B3));
            let shift_x = *shift_x;
            let shift_y = *shift_y;
            let luma = luma(WIDTH, HEIGHT, |x, y| {
                scene(x as f64 - shift_x, y as f64 - shift_y) + sigma * noise.sample()
            });
            Plane::from_u8(WIDTH, HEIGHT, &luma).expect("the luma plane matches the geometry")
        })
        .collect()
}

/// The places the copies of the recording were taken at.
fn shifts() -> [(f64, f64); 8] {
    [
        (0.0, 0.0),
        (0.37, -0.21),
        (-0.63, 0.44),
        (1.12, 0.78),
        (-1.41, -0.92),
        (0.85, 1.35),
        (-0.28, -1.58),
        (0.51, 0.09),
    ]
}

/// The copies of a recording in which a bright square walks across the
/// picture.
fn copies_with_walking_object(sigma: f64) -> Vec<Plane> {
    (0..8)
        .map(|index| {
            let mut noise =
                Noise::new(0x9E37_79B9_7F4A_7C15 ^ ((index as u64 + 11) * 0x100_0000_01B3));
            let object_x = 20.0 + index as f64;
            let luma = luma(WIDTH, HEIGHT, |x, y| {
                scene_with_object(x as f64, y as f64, object_x) + sigma * noise.sample()
            });
            Plane::from_u8(WIDTH, HEIGHT, &luma).expect("the luma plane matches the geometry")
        })
        .collect()
}

/// The mean of the copies, taken without any alignment and without any
/// rejection. This is the result the reconstruction has to beat.
fn plain_mean(frames: &[Plane]) -> Plane {
    let mut sum: Vec<u32> = vec![0; WIDTH * HEIGHT];
    for frame in frames.iter() {
        for (index, value) in frame.samples.iter().enumerate() {
            sum[index] += *value as u32;
        }
    }
    let mut mean = Plane::new(WIDTH, HEIGHT);
    for (index, value) in sum.iter().enumerate() {
        mean.samples[index] = ((*value as f64 / frames.len() as f64).round()) as u16;
    }
    mean
}

#[test]
fn the_registration_reads_the_sub_pixel_offset_of_every_copy() {
    let places = shifts();
    let frames = copies(&places, 0.0);
    let settings = Settings::default();
    for (index, frame) in frames.iter().enumerate().skip(1) {
        let registration = register(&frames[0], frame, &settings).expect("the copy registers");
        let (shift_x, shift_y) = places[index];
        assert!(
            (registration.shift_x - shift_x).abs() <= 0.2,
            "copy {} was taken {} pixels to the right, the search found {}",
            index,
            shift_x,
            registration.shift_x
        );
        assert!(
            (registration.shift_y - shift_y).abs() <= 0.2,
            "copy {} was taken {} pixels down, the search found {}",
            index,
            shift_y,
            registration.shift_y
        );
        assert!(
            registration.residual < 1000.0,
            "copy {} fitted the picture but the cost at the shift it found is {}",
            index,
            registration.residual
        );
    }
}

#[test]
fn a_reconstruction_holds_a_higher_fidelity_than_any_single_copy() {
    let frames = copies(&shifts(), 4.0);
    let truth = truth_plane();
    let reconstruction =
        reconstruct(&frames, &Settings::default()).expect("the copies reconstruct");
    let reached =
        psnr_db(&reconstruction.plane, &truth).expect("the planes have the same geometry");

    let mut best_single = f64::NEG_INFINITY;
    for (index, frame) in frames.iter().enumerate() {
        let single = psnr_db(frame, &truth).expect("the planes have the same geometry");
        if single > best_single {
            best_single = single;
        }
        assert!(
            reached > single,
            "the reconstruction reached {} dB, copy {} only reached {} dB",
            reached,
            index,
            single
        );
    }
    assert!(
        reached > best_single,
        "the reconstruction reached {} dB, the best single copy reached {} dB",
        reached,
        best_single
    );

    // The plain mean of the copies carries no alignment, so the edges of
    // the copies are smeared over the places each of them held them. The
    // reconstruction has to beat that as well as the single copies.
    let baseline = plain_mean(&frames);
    let reached_baseline = psnr_db(&baseline, &truth).expect("the planes have the same geometry");
    assert!(
        reached > reached_baseline,
        "the reconstruction reached {} dB, the plain mean of the copies only reached {} dB",
        reached,
        reached_baseline
    );
}

#[test]
fn a_reconstruction_holds_a_sharper_edge_than_any_single_copy() {
    let frames = copies(&shifts(), 4.0);
    let reconstruction =
        reconstruct(&frames, &Settings::default()).expect("the copies reconstruct");
    let rebuilt_column = strongest_edge_column(&reconstruction.plane);
    let rebuilt = edge_sharpness_at(&reconstruction.plane, rebuilt_column);

    assert_eq!(
        rebuilt.column, rebuilt_column,
        "the edge reading moved away from the column the search found"
    );
    assert!(
        (rebuilt.contrast - 90.0 * 257.0).abs() < 25.0 * 257.0,
        "the reconstruction measured a contrast of {} where the scene edge carries {}",
        rebuilt.contrast,
        90.0 * 257.0
    );

    for (index, frame) in frames.iter().enumerate() {
        let column = strongest_edge_column(frame);
        let edge = edge_sharpness_at(frame, column);
        assert!(
            rebuilt.sharpness > edge.sharpness,
            "the reconstruction held an edge of {} over a noise of {}, copy {} held {} over {}",
            rebuilt.sharpness,
            rebuilt.noise,
            index,
            edge.sharpness,
            edge.noise
        );
        assert!(
            rebuilt.rise <= edge.rise + 0.35,
            "the reconstruction rose in {} pixels, copy {} rose in {}",
            rebuilt.rise,
            index,
            edge.rise
        );
        assert!(
            column.abs_diff(EDGE_COLUMN) <= 2,
            "copy {} held its strongest edge at column {} where the scene edge sits at {}",
            index,
            column,
            EDGE_COLUMN
        );
        assert!(
            (edge.contrast - 90.0 * 257.0).abs() < 25.0 * 257.0,
            "copy {} measured a contrast of {} where the scene edge carries {}",
            index,
            edge.contrast,
            90.0 * 257.0
        );
    }
}

#[test]
fn a_moving_object_leaves_no_ghost_behind_it() {
    let frames = copies_with_walking_object(2.0);
    let settings = Settings::default();
    let reconstruction = reconstruct(&frames, &settings).expect("the copies reconstruct");

    assert_eq!(
        reconstruction.anchor, 0,
        "the result lives on the grid of the copy it was anchored to"
    );
    assert_eq!(
        reconstruction.registrations.len(),
        frames.len() - 1,
        "every copy but the anchor was searched"
    );
    for (index, registration) in reconstruction.registrations.iter().enumerate() {
        assert_eq!(
            registration.frame,
            index + 1,
            "the registration at {} does not name copy {}",
            index,
            index + 1
        );
    }

    // The rejected samples are exactly the pixels that sit under a block
    // the copy was rejected for, counted the way the merge counts them.
    let size = settings.block_size.max(4);
    let stride = (size / 2).max(1);
    let columns = if WIDTH <= size {
        1
    } else {
        (WIDTH - size + stride - 1) / stride + 1
    };
    let rows = if HEIGHT <= size {
        1
    } else {
        (HEIGHT - size + stride - 1) / stride + 1
    };
    let mut expected_rejected = 0usize;
    for registration in reconstruction.registrations.iter() {
        let mut moving = vec![false; columns * rows];
        for block in registration.blocks.iter() {
            moving[block.block_y * columns + block.block_x] = block.moving;
        }
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let at = (y / stride).min(rows - 1) * columns + (x / stride).min(columns - 1);
                if moving[at] {
                    expected_rejected += 1;
                }
            }
        }
    }
    assert_eq!(
        reconstruction.rejected_samples, expected_rejected,
        "the merge rejected {} samples but the registrations hold {} under rejected blocks",
        reconstruction.rejected_samples, expected_rejected
    );

    let bright = |plane: &Plane| -> Vec<(usize, usize)> {
        let mut found = Vec::new();
        for y in 0..plane.height {
            for x in 0..plane.width {
                if plane.get(x, y) > 210 * 257 {
                    found.push((x, y));
                }
            }
        }
        found
    };

    let anchor_bright = bright(&frames[0]);
    let rebuilt_bright = bright(&reconstruction.plane);
    assert_eq!(
        anchor_bright.len(),
        rebuilt_bright.len(),
        "the reconstruction carries {} bright pixels where the anchor carries {}",
        rebuilt_bright.len(),
        anchor_bright.len()
    );
    for (x, y) in rebuilt_bright.iter() {
        let inside = *x >= 20 && *x < 20 + OBJECT as usize && *y >= 30 && *y < 30 + OBJECT as usize;
        assert!(
            inside,
            "the reconstruction left a bright pixel at {}, {} that the anchor did not have",
            x, y
        );
    }

    // Nothing along the path the object took may stand above the anchor.
    let tolerance = 10 * 257;
    let lifted = |plane: &Plane| -> usize {
        let mut count = 0usize;
        for y in 0..plane.height {
            for x in 0..plane.width {
                let inside =
                    x >= 20 && x < 20 + OBJECT as usize && y >= 30 && y < 30 + OBJECT as usize;
                if inside {
                    continue;
                }
                if plane.get(x, y) > frames[0].get(x, y) + tolerance {
                    count += 1;
                }
            }
        }
        count
    };
    assert_eq!(
        lifted(&reconstruction.plane),
        0,
        "the reconstruction lifted {} pixels above the anchor along the path of the object",
        lifted(&reconstruction.plane)
    );

    // The same copies, lined up but without the rejection, do leave a
    // ghost, so the check above can tell one from a clean path.
    let mut aligned = Vec::new();
    for frame in frames.iter().skip(1) {
        let registration = register(&frames[0], frame, &settings).expect("the copy registers");
        aligned.push(resample(frame, registration.shift_x, registration.shift_y));
    }
    let mut aligned_mean = Plane::new(WIDTH, HEIGHT);
    let mut sum: Vec<u32> = vec![0; WIDTH * HEIGHT];
    for frame in aligned.iter() {
        for (index, value) in frame.samples.iter().enumerate() {
            sum[index] += *value as u32;
        }
    }
    for (index, value) in sum.iter().enumerate() {
        aligned_mean.samples[index] = ((*value as f64 / aligned.len() as f64).round()) as u16;
    }
    assert!(
        lifted(&aligned_mean) > 0,
        "the copies lined up without the rejection leave no ghost, so the check cannot tell one from a clean path"
    );
}

#[test]
fn a_reconstruction_stays_inside_the_range_its_sources_carry() {
    let frames = copies(&shifts(), 4.0);
    let reconstruction =
        reconstruct(&frames, &Settings::default()).expect("the copies reconstruct");
    assert_eq!(
        reconstruction.fidelity.envelope_violations, 0,
        "the reconstruction left the range of its sources at {} pixels",
        reconstruction.fidelity.envelope_violations
    );

    let lowest = frames
        .iter()
        .flat_map(|frame| frame.samples.iter())
        .min()
        .expect("the copies carry samples");
    let highest = frames
        .iter()
        .flat_map(|frame| frame.samples.iter())
        .max()
        .expect("the copies carry samples");
    for value in reconstruction.plane.samples.iter() {
        assert!(
            *value >= *lowest && *value <= *highest,
            "the reconstruction carries {} which the sources never held",
            value
        );
    }
}

#[test]
fn the_fidelity_of_a_reconstruction_is_measured_against_its_anchor() {
    let frames = copies(&shifts(), 4.0);
    let reconstruction =
        reconstruct(&frames, &Settings::default()).expect("the copies reconstruct");
    let fidelity =
        compare(&reconstruction.plane, &frames[0]).expect("the planes have the same geometry");
    assert_eq!(fidelity.pixels, WIDTH * HEIGHT);
    assert!(fidelity.psnr_db.is_finite());
    assert!(fidelity.mean_abs_diff >= 0.0);
    assert!(fidelity.max_abs_diff as f64 >= fidelity.mean_abs_diff);
    assert!(fidelity.changed_pixels <= fidelity.pixels);

    let map =
        diff_map(&reconstruction.plane, &frames[0]).expect("the planes have the same geometry");
    assert_eq!(map.len(), WIDTH * HEIGHT);
    let largest = map.iter().copied().max().expect("the map carries samples");
    assert_eq!(largest, fidelity.max_abs_diff);
}

#[test]
fn a_reconstruction_is_the_same_every_time_it_is_built() {
    let frames = copies(&shifts(), 4.0);
    let settings = Settings::default();
    let first = reconstruct(&frames, &settings).expect("the copies reconstruct");
    let second = reconstruct(&frames, &settings).expect("the copies reconstruct");
    assert_eq!(first.plane.samples, second.plane.samples);
    assert_eq!(first.fidelity.psnr_db, second.fidelity.psnr_db);
    assert_eq!(first.fallback_pixels, second.fallback_pixels);
}

#[test]
fn a_reconstruction_needs_copies_that_share_its_geometry() {
    let frames = copies(&shifts(), 4.0);
    let settings = Settings::default();
    let single = reconstruct(&frames[..1], &settings);
    assert!(single.is_err(), "one copy is not a reconstruction");

    let mut wrong = frames[1].clone();
    wrong.samples.pop();
    let mismatched = reconstruct(&[frames[0].clone(), wrong], &settings);
    assert!(
        mismatched.is_err(),
        "a copy that carries fewer samples than its geometry does not align"
    );

    let other_shape = Plane::solid(WIDTH - 1, HEIGHT, 40 * 257);
    let mismatched = reconstruct(&[frames[0].clone(), other_shape], &settings);
    assert!(
        mismatched.is_err(),
        "copies of different shapes do not align"
    );
}

#[test]
fn a_plane_addresses_its_samples_in_raster_order() {
    let mut plane = Plane::new(4, 3);
    for y in 0..3 {
        for x in 0..4 {
            plane.set(x, y, (y * 4 + x) as u16);
        }
    }
    assert_eq!(plane.samples, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    for y in 0..3 {
        for x in 0..4 {
            assert_eq!(plane.get(x, y), (y * 4 + x) as u16);
        }
    }

    let luma = vec![10u8, 20, 30, 40, 50, 60];
    let lifted = Plane::from_u8(3, 2, &luma).expect("the luma plane matches the geometry");
    assert_eq!(
        lifted.samples,
        vec![10 * 257, 20 * 257, 30 * 257, 40 * 257, 50 * 257, 60 * 257]
    );
    for (index, value) in luma.iter().enumerate() {
        assert_eq!(lifted.get(index % 3, index / 3), *value as u16 * 257);
    }
}

#[test]
fn the_residual_of_a_registration_separates_agreement_from_disagreement() {
    let frames = copies(&shifts(), 0.0);
    let settings = Settings::default();
    let same = register(&frames[0], &frames[1], &settings).expect("the copy registers");
    let shifted = resample(&frames[2], 3.0, 2.0);
    let shifted_registration =
        register(&frames[1], &shifted, &settings).expect("the copy registers");
    let solid = Plane::solid(WIDTH, HEIGHT, 128 * 257);
    let different = register(&frames[0], &solid, &settings).expect("the registration runs");

    assert!(
        same.residual < 1000.0,
        "two copies of one scene registered at a cost of {}",
        same.residual
    );
    assert!(
        same.residual < shifted_registration.residual,
        "an exactly aligned copy cost {} while a copy resampled off the grid cost {}",
        same.residual,
        shifted_registration.residual
    );
    assert!(
        shifted_registration.residual < different.residual / 4.0,
        "a copy of the same scene cost {} while a copy of another picture cost {}",
        shifted_registration.residual,
        different.residual
    );
    assert!(
        different.residual > 5000.0,
        "a solid plane against the scene only cost {}",
        different.residual
    );
}

#[test]
fn the_texture_of_a_block_sets_the_worth_of_its_vote() {
    let frames = copies(&shifts(), 0.0);
    let settings = Settings::default();
    let registration = register(&frames[0], &frames[1], &settings).expect("the copy registers");
    let find = |block_x: usize, block_y: usize| {
        registration
            .blocks
            .iter()
            .find(|block| block.block_x == block_x && block.block_y == block_y)
            .expect("the grid carries the block")
    };

    // The block grid has a stride of eight pixels, and the scene carries
    // the vertical edge at column 34 and the horizontal edge at row 26,
    // so the block at (4, 3) covers both edges and the block at (0, 0)
    // covers only the flat field.
    let edge = find(4, 3);
    let flat = find(0, 0);
    assert!(
        edge.texture > 4.0 * flat.texture,
        "the block over the edges carries a texture of {} and the flat block {}",
        edge.texture,
        flat.texture
    );
    assert!(
        edge.spread > flat.spread,
        "the cost of the block over the edges turned over by {} and the flat block by {}",
        edge.spread,
        flat.spread
    );
    for block in registration.blocks.iter() {
        assert!(
            block.spread >= 0.0,
            "the block at {} {} carries a negative spread of {}",
            block.block_x,
            block.block_y,
            block.spread
        );
    }
}
