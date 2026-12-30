use super::*;

fn settings() -> Settings {
    let (_, _, json) = crate::settings_registry::OPERATIONS
        .iter()
        .find(|(key, ..)| *key == "multi_copy_video_fusion")
        .unwrap();
    Settings::read(&serde_json::from_str(json).unwrap()).unwrap()
}

fn vote(index: usize, luma: u16, weight: f64, suspect: bool) -> Vote {
    Vote {
        index,
        pixel: [luma, 12234, 17890, 65535],
        weight,
        suspect,
        support: 0,
    }
}

fn blend(votes: &[Vote], settings: &Settings) -> (u16, Totals) {
    let mut counts = Totals {
        supplied: vec![0; votes.len()],
        ..Default::default()
    };
    let pixel = combine(&mut votes.to_vec(), settings, &mut counts);
    assert_eq!(pixel[1..], [12234, 17890, 65535]);
    (pixel[0], counts)
}

#[test]
fn consensus_excludes_an_isolated_high_weight_sample() {
    let mut s = settings();
    let votes = [
        vote(0, 61000, 50., false),
        vote(1, 20000, 1., false),
        vote(2, 24000, 3., false),
    ];
    let (value, stats) = blend(&votes, &s);
    assert_eq!(value, 23000);
    assert_eq!(stats.supplied, [0, 1, 1]);
    assert_eq!(stats.repaired, 1);
    s.mode = Mode::Median;
    assert_eq!(blend(&votes, &s).0, 22000);
    s.mode = Mode::Best;
    assert_eq!(blend(&votes, &s).0, 24000);
    s.mode = Mode::Repair;
    s.strength = 0.5;
    assert_eq!(blend(&votes, &s).0, 42000);
    s.strength = 0.;
    assert_eq!(blend(&votes, &s).0, 61000);
}

#[test]
fn repair_only_changes_rejected_reference_pixels() {
    let mut s = settings();
    s.mode = Mode::Repair;
    let intact = vote(1, 30000, 5., false);
    for value in [31000, 54000] {
        let (v, t) = blend(&[vote(0, value, 1., false), intact], &s);
        assert_eq!((v, t.changed, t.repaired), (value, 0, 0));
    }
    let (v, t) = blend(&[vote(0, 0, 1., true), intact], &s);
    assert_eq!((v, t.changed, t.repaired), (30000, 1, 1));
    assert_eq!(t.supplied, [0, 1]);
}

#[test]
fn fractional_translation_is_refined_and_edges_do_not_wrap() {
    let mut s = settings();
    s.workers = 3;
    s.sample_step = 1;
    let ramp = |offset: f32| Raster {
        width: 16,
        height: 8,
        pixels: (0..128).map(|i| [i * 100; 4]).collect(),
        light: (0..128)
            .map(|i| ((i % 16) as f32 + 1. - offset) / 20.)
            .collect(),
    };
    let a = ramp(0.);
    let b = ramp(0.4);
    assert_eq!(a.sample(3.5, 1.25).unwrap().0, [2350; 4]);
    assert!(a.sample(15.1, 3.).is_none());
    assert!(a.sample(0., -0.1).is_none());
    let job = Job {
        stop: &AtomicBool::new(false),
        progress: None,
    };
    let (shift, loss) = register(&a, &b, a.region(), Shift::default(), 2, &s, &job).unwrap();
    assert!(shift.x > 0. && shift.x <= 0.5 && shift.y == 0., "{shift:?}");
    s.subpixel = false;
    let (integer, base) = register(&a, &b, a.region(), Shift::default(), 2, &s, &job).unwrap();
    assert!(loss < base);
    assert_eq!(integer, Shift::default());
}

#[test]
fn worker_count_is_applied_to_execution_and_results_are_ordered() {
    let mut s = settings();
    assert_eq!(s.workers, host_cpu_cores());
    s.workers += 1;
    let mut items = vec![0; s.workers * 3];
    let ids = parallel(&mut items, s.workers, |offset, rows| {
        for (n, item) in rows.iter_mut().enumerate() {
            *item = offset + n;
        }
        Ok(std::thread::current().id())
    })
    .unwrap();
    assert_eq!(
        ids.into_iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        s.workers
    );
    assert!(items.iter().copied().eq(0..items.len()));
}

#[test]
fn exact_border_strip_does_not_displace_the_overlapping_picture() {
    let mut s = settings();
    s.workers = 2;
    s.sample_step = 1;
    s.subpixel = false;
    let raster = |v| Raster {
        width: 8,
        height: 4,
        pixels: vec![[0; 4]; 32],
        light: vec![v; 32],
    };
    let a = raster(0.5);
    let mut b = raster(0.51);
    for row in b.light.chunks_exact_mut(8) {
        row[7] = 0.5;
    }
    let job = Job {
        stop: &AtomicBool::new(false),
        progress: None,
    };
    let (found, _) = register(&a, &b, a.region(), Shift::default(), 7, &s, &job).unwrap();
    assert_eq!(found, Shift::default());
    let fixed = Shift { x: 7., y: 0. };
    let (_, residual) = register(&a, &b, a.region(), fixed, 0, &s, &job).unwrap();
    assert_eq!(residual, 0.);
}
