use super::*;
use crate::media_pipeline::types::MemoryPolicy;

fn fixture(f: impl Fn(usize, usize) -> [u16; 3]) -> Frame {
    let mut p = Picture::new(48, 24);
    for y in 0..24 {
        for x in 0..48 {
            let [r, g, b] = f(x, y);
            p.set(x as u32, y as u32, Colour::new(r, g, b));
        }
    }
    Frame::rgb(&p)
}

fn topology() -> ComputeTopology {
    ComputeTopology::discover(MemoryPolicy::Standard, false)
}

#[test]
fn a_colour_cut_holds_the_departing_shot_until_the_exact_boundary() {
    let a = fixture(|_, _| [65000, 0, 0]);
    let b = fixture(|_, _| [0, 19320, 0]);
    let opts = Options::parse(&Map::new()).unwrap();
    let cpu = topology();
    let mut engine = Engine::new(&opts, &cpu, &|| false);
    let pair = engine.interval(&a, &b).unwrap();
    assert!(pair.is_cut());
    for t in [0., 0.25, 0.5, 0.99, 1.] {
        let expected = if t < 1. { a.pixels[0] } else { b.pixels[0] };
        let result = engine.render(&pair, t).unwrap();
        assert!(result.pixels.iter().all(|p| *p == expected));
    }
    assert_eq!(engine.measurements.scene_cuts, 1);
}

#[test]
fn translation_uses_one_pair_for_multiple_instants_and_detects_exposed_samples() {
    let moving = |offset: usize| {
        fixture(|x, y| {
            let level = if (10 + offset..24 + offset).contains(&x) && (5..19).contains(&y) {
                49000 + (((x - offset) * 13 + y * 17) % 7) as u16 * 1500
            } else {
                2000
            };
            [level; 3]
        })
    };
    let (a, b) = (moving(0), moving(4));
    let cpu = topology();
    let options = Options::parse(&Map::new()).unwrap();
    let mut engine = Engine::new(&options, &cpu, &|| false);
    let pair = engine.interval(&a, &b).unwrap();
    assert!(!pair.is_cut());
    assert!(engine.measurements.occluded_samples > 0);
    let mut centres = vec![];
    for t in [0., 0.25, 0.5, 0.75, 1.] {
        let result = engine.render(&pair, t).unwrap();
        let row = &result.pixels[24 * 96..25 * 96];
        let bright: Vec<_> = row
            .iter()
            .enumerate()
            .filter(|(_, p)| p[0] > 30000)
            .map(|(i, _)| i)
            .collect();
        let centre = bright.iter().sum::<usize>() as f32 / bright.len() as f32;
        centres.push(centre);
        assert!((centre - (33.5 + 8. * t)).abs() < 1.5, "{centres:?}");
    }
    assert!(centres.windows(2).all(|p| p[0] < p[1]), "{centres:?}");
    assert_eq!(engine.measurements.motion_pairs, 1);
}

#[test]
fn an_uncovered_region_uses_one_observation_without_a_ghost() {
    let behind = fixture(|_, _| [3500; 3]);
    let front = fixture(|x, y| {
        if (18..30).contains(&x) && (7..17).contains(&y) {
            [61000; 3]
        } else {
            [3500; 3]
        }
    });
    let mut options = Options::parse(&Map::new()).unwrap();
    options.search_radius = 2;
    let cpu = topology();
    let mut engine = Engine::new(&options, &cpu, &|| false);
    let pair = engine.interval(&front, &behind).unwrap();
    assert!(!pair.is_cut());
    let index = 12 * front.width + 24;
    let tracks = pair.tracks.as_ref().unwrap();
    for side in [0, front.pixels.len()] {
        assert_eq!(tracks[side + index].confidence, 0.);
        assert!(tracks[side].confidence > 0.);
    }
    for (phase, level) in [(0.25, 61000), (0.5, 61000), (0.75, 3500)] {
        let image = engine.render(&pair, phase).unwrap();
        assert_eq!(image.pixels[24 * image.width + 48][0], level);
    }
}

#[test]
fn detail_recovers_shifted_observations_at_source_times_and_workers_agree() {
    let texture = |dx: f32| {
        fixture(|x, y| {
            let p = (x as f32 - dx) * 0.67 + y as f32 * 0.24;
            [(31000. + 16000. * p.sin() + 5200. * (1.7 * p).cos()) as u16; 3]
        })
    };
    let (a, b) = (texture(0.), texture(1.4));
    let mut cpu = topology();
    cpu.cpu_cores = 2;
    let run = |strength, workers| {
        let mut opts = Options::parse(&Map::new()).unwrap();
        opts.workers = workers;
        opts.detail_strength = strength;
        let mut engine = Engine::new(&opts, &cpu, &|| false);
        let pair = engine.interval(&a, &b).unwrap();
        let anchor = engine.render(&pair, 0.).unwrap();
        let still = engine.still(&a).unwrap();
        assert_eq!(engine.measurements.workers_used, workers);
        (anchor.pixels, still.pixels)
    };
    let (smooth, base) = run(0., 1);
    assert_eq!(smooth, base);
    let (full, solo) = run(1., 5);
    assert_ne!(full, solo);
    assert_ne!(full, smooth);
    assert_eq!(full, run(1., 1).0);
}

#[test]
fn cancelled_work_stops_before_result_assembly_and_does_not_poison_a_retry() {
    let cpu = topology();
    let opts = Options::parse(&Map::new()).unwrap();
    let f = fixture(|_, _| [10001, 9002, 8003]);
    let mut cancelled = Engine::new(&opts, &cpu, &|| true);
    assert!(cancelled.still(&f).err().unwrap().contains("cancelled"));
    let mut retry = Engine::new(&opts, &cpu, &|| false);
    let image = retry.still(&f).unwrap();
    assert_eq!((image.width, image.height), (96, 48));
    assert_eq!(image.pixels[0], f.pixels[0]);
    if cpu.cpu_cores > 1 {
        assert!(retry.measurements.workers_used > 1);
    }
}

#[test]
fn subpixel_observations_reduce_reconstruction_error_on_a_moving_grating() {
    let signal = |x: f32| 32000. + (1.7 * x).sin() * 13000.;
    let source = |offset| fixture(|x, _| [signal(x as f32 - offset) as u16; 3]);
    let (a, b) = (source(0.), source(0.5));
    let cpu = topology();
    let mut opts = Options::parse(&Map::new()).unwrap();
    opts.detail_strength = 1.;
    opts.workers = 2;
    let mut engine = Engine::new(&opts, &cpu, &|| false);
    let pair = engine.interval(&a, &b).unwrap();
    assert!(!pair.is_cut());
    let row = &pair.tracks.as_ref().unwrap()[12 * 48 + 6..12 * 48 + 42];
    let correct = row
        .iter()
        .filter(|p| p.confidence > 0. && (p.offset.x - 0.5).abs() < 0.1)
        .count();
    assert!(correct > row.len() / 2, "only {correct} half-pixel tracks");
    let error = |frame: Frame| {
        (12..84)
            .map(|x| {
                let expected = signal((x as f32 + 0.5) / 2. - 0.5);
                (frame.pixels[24 * 96 + x][0] as f32 - expected).abs()
            })
            .sum::<f32>()
            / 72.
    };
    let spatial = error(engine.still(&a).unwrap());
    let joint = error(engine.render(&pair, 0.).unwrap());
    eprintln!("mean absolute error in 16-bit levels: joint {joint}, single frame {spatial}");
    assert!(joint < spatial, "joint {joint}, single frame {spatial}");
}
