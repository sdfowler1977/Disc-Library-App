use super::*;
use crate::media_pipeline::{
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::Mp4Writer,
    types::MediaTags,
};
use std::fs;

fn options() -> Options {
    Options {
        frame_start: 0,
        frame_count: 0,
        sensitivity: 50.0,
        cut_threshold: 30.0,
        min_repetitions: 3,
        workers: 2,
        yolo: false,
    }
}

#[test]
fn ac_peaks_need_multiple_supported_harmonics() {
    let mut hist = [0; 64];
    for (i, n) in hist.iter_mut().enumerate() {
        *n = 10000 / (i as u64 + 1);
    }
    assert_eq!(metrics::comb(&hist), (0.0, None));
    hist[4] += 5000;
    assert_eq!(metrics::comb(&hist), (0.0, None));
    for k in (8..60).step_by(4) {
        hist[k] += 5000;
    }
    assert_eq!(metrics::comb(&hist).1, Some(4));
}

#[test]
fn only_recurring_off_gop_peaks_contribute() {
    let stop = AtomicBool::new(false);
    let mut f: Vec<_> = (0..50)
        .map(|i| Footprint {
            key: i % 12 == 0,
            b: i % 3 != 0,
            bytes: if i % 12 == 0 {
                10000.0
            } else if i % 3 == 0 {
                900.0
            } else {
                400.0
            },
            ..Footprint::default()
        })
        .collect();
    assert_eq!(metrics::cadence(&f, 3, &stop).unwrap(), (0.0, None));
    for i in (5..50).step_by(12) {
        f[i].activity = 1.0;
        f[i].bytes = 4000.0;
    }
    assert_eq!(metrics::cadence(&f, 3, &stop).unwrap().1, Some(12));
    assert_eq!(metrics::cadence(&f, 5, &stop).unwrap(), (0.0, None));
}

#[test]
fn precise_block_measurement_is_invariant_across_partitions() {
    use metrics::Plane;
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let y: Vec<_> = (0..64 * 48)
        .map(|i| if i % 16 < 8 { 400 } else { 405 })
        .collect();
    let picture = Picture::new(64, 48, 10, Plane::Wide(y), false).unwrap();
    let stop = AtomicBool::new(false);
    let first = metrics::measure(&picture, None, &topo, 1, &stop).unwrap();
    let parallel = metrics::measure(&picture, None, &topo, 3, &stop).unwrap();
    assert_eq!(parallel.workers, 3);
    assert_eq!(first.excess, parallel.excess);
    assert_eq!(first.excess[1], 1.25);
    assert_eq!(first.ac, parallel.ac);
    assert_eq!(first.luma, parallel.luma);
}

#[test]
fn cancellation_and_invalid_options_are_local() {
    let stop = AtomicBool::new(true);
    assert!(
        analyze(Path::new("missing"), options(), &stop, &AtomicUsize::new(0))
            .unwrap_err()
            .contains("cancelled")
    );
    assert!(Options {
        sensitivity: f64::NAN,
        ..options()
    }
    .validate()
    .is_err());
    assert!(Options {
        min_repetitions: 2,
        ..options()
    }
    .validate()
    .is_err());
    assert!(options().validate().is_ok());
}

#[test]
fn matched_encodes_distinguish_a_second_quantizer_from_a_single_pass() {
    const W: usize = 128;
    const H: usize = 96;
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let encoder = |qp| {
        let mut c = H264EncoderConfig::new(W, H, 25, 0);
        c.rate_control = RateControlMode::Cqp { qp };
        c.qp_min = qp;
        c.qp_max = qp;
        c.keyframe_interval = 8;
        RealH264Encoder::with_config(c)
    };
    let scratch =
        std::env::temp_dir().join(format!("generation-comparison-{}", std::process::id()));
    fs::create_dir_all(&scratch).unwrap();
    let source = scratch.join("comparison.mp4");
    let run = |first: Option<u8>, second: u8| {
        let mut prior = encoder(first.unwrap_or(second));
        let mut decoder = BaselineH264Decoder::from_avcc(&prior.avcc_record()).unwrap();
        let mut final_encoder = encoder(second);
        let mut writer =
            Mp4Writer::create(&source, W as u32, H as u32, 25, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(final_encoder.avcc_record());
        let c = vec![128u8; W * H / 4];
        for n in 0..12 {
            let pts = n * 40000;
            let mut y: Vec<u8> = (0..W * H)
                .map(|i| {
                    let x = (i % W + n as usize) % W;
                    let row = i / W;
                    let detail = ((x * 17 + row * 71 + x * row * 3) % 47) as i32 - 23;
                    (118.0
                        + 47.0 * (x as f64 / 6.7).sin()
                        + 32.0 * (row as f64 / 10.4).cos()
                        + detail as f64) as u8
                })
                .collect();
            if first.is_some() {
                let (encoded, _) = prior
                    .try_encode_yuv420p(&topo, &y, &c, &c, pts, n % 4 == 0)
                    .unwrap();
                y = decoder.decode_avcc_sample(&encoded.avcc_sample).unwrap().y;
            }
            let (encoded, _) = final_encoder
                .try_encode_yuv420p(&topo, &y, &c, &c, pts, n % 8 == 0)
                .unwrap();
            writer
                .write_video_sample(&encoded.avcc_sample, encoded.keyframe)
                .unwrap();
        }
        writer.finish().unwrap();
        let report = analyze(
            &source,
            options(),
            &AtomicBool::new(false),
            &AtomicUsize::new(0),
        )
        .unwrap();
        assert_eq!(report.shots.len(), 1);
        let s = report.shots.into_iter().next().unwrap();
        println!("Initial {first:?} final {second} {s:?}");
        fs::remove_file(&source).unwrap();
        s
    };
    let clean = run(None, 18);
    let twice = run(Some(30), 18);
    let coarse = run(None, 30);
    fs::remove_dir(&scratch).unwrap();
    assert!(!clean.suspected_double_compression && !coarse.suspected_double_compression);
    assert!(twice.suspected_double_compression);
    assert!(twice.double_compression_score > clean.double_compression_score);
    assert!(twice.coded_ac_samples > 0 && twice.mean_quantizer.is_some());
}
