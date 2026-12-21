//! Real-file decoder comparison. Supply a movie and its independently decoded
//! packed RGB pictures, in presentation order, without container padding.
use std::{fs, path::Path};

#[test]
#[ignore = "Needs MOVIE_INPUT and MOVIE_RGB from the reference decoder"]
fn reference_pictures() {
    let input = std::env::var_os("MOVIE_INPUT").expect("MOVIE_INPUT");
    let reference = fs::read(std::env::var_os("MOVIE_RGB").expect("MOVIE_RGB")).unwrap();
    compare(Path::new(&input), &reference);
}

#[test]
#[ignore = "Needs the recorded movie corpus and independent RGB decodes in bloat/samples"]
fn recorded_pictures() {
    let samples = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/samples");
    for (name, frames) in [
        ("camera.mp4", 10),
        ("camera.m2ts", 10),
        ("packets.ts", 10),
        ("recorded.mp4", 5),
        ("recorded.m2ts", 5),
        ("recorded.avi", 5),
        ("recorded.wmv", 5),
        ("detail.mp4", 5),
        ("scene.mp4", 5),
        ("key.wmv", 1),
        ("keys.wmv", 2),
    ] {
        let reference = fs::read(samples.join(format!("{name}.rgb"))).unwrap();
        assert_eq!(reference.len(), frames * 320 * 240 * 3, "{name}");
        compare(&samples.join(name), &reference);
    }
    for (name, frames) in [
        ("tagged.wmv", 5),
        ("video.wmv", 5),
        ("main.mp4", 5),
        ("complex.mp4", 5),
    ] {
        let reference = fs::read(samples.join(format!("{name}.rgb"))).unwrap();
        assert_eq!(reference.len(), frames * 64 * 48 * 3, "{name}");
        compare(&samples.join(name), &reference);
    }
}

fn compare(path: &Path, reference: &[u8]) {
    compare_stream(path, std::io::Cursor::new(reference));
}

#[test]
#[ignore = "Needs recorded Bink movie and independent RGB reference"]
fn bink_source_pictures() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let reference = fs::File::open(root.join("bloat/reference/animation.rgb")).unwrap();
    assert_eq!(reference.metadata().unwrap().len(), 490 * 1024 * 576 * 3);
    compare_stream(&root.join("bloat/samples/animation.bk2"), reference);
}

fn compare_stream(path: &Path, mut reference: impl std::io::Read) {
    let clip = match crate::media_pipeline::source::detect(path) {
        Ok(crate::media_pipeline::source::SourceKind::TransportStream) => {
            crate::footage::transport_movie(path).unwrap().0
        }
        _ => crate::footage::read_picture_only(path).unwrap(),
    };
    assert!(!clip.frames.is_empty());
    let stride = clip.width * clip.height * 3;
    let mut expected = vec![0; stride];
    let mut peak = 0;
    let mut squares = 0u128;
    for (index, frame) in clip.frames.iter().enumerate() {
        reference.read_exact(&mut expected).unwrap();
        let expected = expected.as_slice();
        if let Some(dump) = std::env::var_os("MOVIE_DUMP") {
            let path = Path::new(&dump).with_extension(format!("{index}.rgb"));
            fs::write(path, frame).unwrap();
        }
        assert_eq!(frame.len(), stride);
        let mut frame_peak = 0;
        let before = squares;
        for (a, b) in frame.iter().zip(expected) {
            let error = a.abs_diff(*b);
            frame_peak = frame_peak.max(error);
            squares += u128::from(error).pow(2);
        }
        peak = peak.max(frame_peak);
        let frame_psnr =
            10.0 * (255.0f64.powi(2) * stride as f64 / (squares - before) as f64).log10();
        if frame_peak > 16 || frame_psnr < 35.0 {
            let position = frame
                .iter()
                .zip(expected)
                .position(|(a, b)| a.abs_diff(*b) == frame_peak)
                .unwrap();
            let x = position / 3 % clip.width;
            let y = position / 3 / clip.width;
            let channel = position % 3;
            let mismatches = frame
                .iter()
                .zip(expected)
                .filter(|(a, b)| a.abs_diff(**b) > 16)
                .count();
            eprintln!("Frame {index} RGB PSNR {frame_psnr:.3} dB maximum difference {frame_peak} at ({x},{y}) channel {channel}, {} vs {}, {mismatches} samples exceed tolerance", frame[position], expected[position]);
        }
    }
    assert_eq!(reference.read(&mut [0]).unwrap(), 0);
    let psnr = 10.0 * (255.0f64.powi(2) * (clip.frames.len() * stride) as f64 / squares as f64).log10();
    println!(
        "{}: {} pictures {}x{} RGB PSNR {psnr:.3} dB maximum difference {peak}",
        path.display(),
        clip.frames.len(),
        clip.width,
        clip.height
    );
    assert!(
        psnr >= 35.0 && peak <= 16,
        "Decoded pictures differ from the reference"
    );
}

#[test]
fn compressed_pictures_in_presentation_order() {
    use std::process::Command;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(crate::queue::id());
    fs::create_dir_all(&dir).unwrap();
    let patterns: &[(&str, &str, &[&str])] = &[
        (
            "high.mp4",
            "testsrc2=size=64x48:rate=5:duration=1",
            &["-c:v", "libx264", "-profile:v", "high"],
        ),
        (
            "intra.mp4",
            "testsrc2=size=64x48:rate=5:duration=1",
            &["-c:v", "libx264", "-profile:v", "high", "-g", "1"],
        ),
        (
            "transport.m2ts",
            "testsrc2=size=64x48:rate=5:duration=1",
            &[
                "-c:v",
                "libx264",
                "-profile:v",
                "high",
                "-x264-params",
                "bframes=2:b-adapt=0:b-pyramid=none:weightp=0:weightb=0:ref=1:8x8dct=1:direct=spatial",
                "-mpegts_m2ts_mode",
                "1",
            ],
        ),
        (
            "moving.avi",
            "testsrc2=size=64x48:rate=5:duration=3",
            &["-c:v", "mpeg4", "-bf", "2"],
        ),
        ("intra.wmv", "testsrc2=size=64x48:rate=5:duration=1", &["-c:v","wmv2","-g","1"]),
        (
            "pan.wmv",
            "testsrc2=size=144x64:rate=10:duration=1,crop=96:64:4*n:0",
            &["-c:v", "wmv2"],
        ),
        (
            "edge.avi",
            "testsrc2=size=62x44:rate=5:duration=1",
            &["-c:v", "mpeg4", "-bf", "2"],
        ),
        (
            "texture.mp4",
            "testsrc2=size=64x48:rate=5:duration=1",
            &["-c:v","libx265","-preset","ultrafast","-x265-params",
              "ctu=16:pools=1:frame-threads=1:log-level=error:no-sao=1:no-deblock=1:keyint=1","-tag:v","hvc1"],
        ),
        (
            "filtered.mp4",
            "testsrc2=size=64x48:rate=5:duration=1",
            &["-c:v","libx265","-preset","ultrafast","-x265-params",
              "ctu=16:pools=1:frame-threads=1:log-level=error:sao=1:deblock=1:keyint=1","-tag:v","hvc1"],
        ),
        (
            "ramp.mp4",
            "nullsrc=s=64x48:r=5:d=1,geq=lum='16+2*X+Y+4*N':cb=128:cr=128",
            &["-c:v","libx265","-preset","ultrafast","-x265-params",
              "ctu=16:pools=1:frame-threads=1:log-level=error:no-sao=1:no-deblock=1:keyint=1","-tag:v","hvc1"],
        ),
        (
            "gray.mp4",
            "color=gray:size=16x16:rate=1:duration=1",
            &[
                "-c:v",
                "libx265",
                "-preset",
                "ultrafast",
                "-x265-params",
                "ctu=16:pools=1:frame-threads=1:log-level=error:no-sao=1:no-deblock=1",
                "-tag:v",
                "hvc1",
            ],
        ),
    ];
    for (name, pattern, encoder) in patterns {
        let path = dir.join(name);
        let input = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                pattern,
                "-threads",
                "2",
            ])
            .args(*encoder)
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            input.status.success(),
            "{}",
            String::from_utf8_lossy(&input.stderr)
        );
        let expected = Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-xerror", "-i"])
            .arg(&path)
            .args([
                "-map",
                "0:v:0",
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ])
            .output()
            .unwrap();
        assert!(
            expected.status.success(),
            "{}",
            String::from_utf8_lossy(&expected.stderr)
        );
        compare(&path, &expected.stdout);
    }
}

#[test]
#[ignore = "Needs the preserved VC-1 recording in bloat/standard"]
fn recorded_asf_predicted_pictures() {
    use std::process::Command;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let scratch = root.join("bloat/tmp").join(crate::queue::id());
    fs::create_dir_all(&scratch).unwrap();
    let source = scratch.join("predicted.wmv");
    let prepared = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-i"])
        .arg(root.join("bloat/standard/movie.wmv"))
        .args(["-map", "0:v:0", "-frames:v", "3", "-c:v", "copy", "-an", "-f", "asf"])
        .arg(&source).output().unwrap();
    assert!(prepared.status.success(), "{}", String::from_utf8_lossy(&prepared.stderr));
    let reference = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-xerror", "-i"])
        .arg(&source)
        .args(["-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        .output().unwrap();
    assert!(reference.status.success(), "{}", String::from_utf8_lossy(&reference.stderr));
    assert_eq!(reference.stdout.len(), 3 * 320 * 240 * 3);
    compare(&source, &reference.stdout);
}
