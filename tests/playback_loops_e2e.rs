//! A-B repeat loops, end to end.
//!
//! The test builds a real movie with a picture, a sound track and chapter
//! markers, saves loops for it through the command line, activates one,
//! exports the span as a clip of its own and reads the results back. Nothing
//! here is stubbed: the movie is decoded, cut and written by the product's
//! own engine, and every refusal is checked for the words it names.

#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::mp4;
use movie_rpc::{enable_mcp_settings, rpc_call, rpc_reply, start_serve, tool_call};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn call(work: &Path, operation: &str, request: Value) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", work)
        .arg(format!("--{}", operation.replace('_', "-")))
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{operation} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "{operation} answered with unreadable JSON: {error}: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

/// Run the command line and report whether it succeeded, with both streams.
fn run(work: &Path, args: &[String]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", work)
        .args(args)
        .output()
        .unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// One loops request through the command line.
fn loops_call(work: &Path, request: Value) -> Value {
    call(work, "playback_loops", request)
}

/// One loops request that must be refused, with the words of the refusal.
fn refuse(work: &Path, request: Value) -> String {
    let (ok, _, err) = run(work, &["--playback-loops".into(), request.to_string()]);
    assert!(!ok, "the request is refused: {request}");
    err
}

/// The canonical path the store keys a source under.
fn canonical(path: &Path) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|e| panic!("the source canonicalizes: {e}"))
        .to_string_lossy()
        .into_owned()
}

/// A plain PCM WAV of the given number of sample frames, stereo at 48 kHz.
fn wave_at(path: &Path, samples: usize) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36u32 + samples as u32 * 4).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&48_000u32.to_le_bytes());
    bytes.extend_from_slice(&192_000u32.to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(samples as u32 * 4).to_le_bytes());
    for index in 0..samples {
        let sample = (((index % 97) as i16) - 48) * 400;
        bytes.extend_from_slice(&sample.to_le_bytes());
        bytes.extend_from_slice(&(-sample).to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

/// A working folder that belongs to this test alone.
fn work_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let work = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("playback-loops-{tag}-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&work).unwrap();
    work
}

/// The length of a movie in milliseconds, read the same way the loops
/// operation reads it, so the fixture never asks for more than the media
/// holds. The longest track is the fallback for a movie the probe cannot
/// place.
fn movie_duration_ms(path: &Path) -> u64 {
    if let Ok(profile) = disc_library::media_pipeline::profile::profile(path) {
        if let Some(seconds) = profile.duration.filter(|d| d.is_finite() && *d > 0.0) {
            return (seconds * 1000.0).round() as u64;
        }
    }
    let tracks = mp4::read_tracks(path).expect("the movie reads back");
    let mut best = 0u64;
    for track in tracks.iter() {
        let timescale = u64::from(track.timescale.max(1));
        let ms = track.duration_ticks.saturating_mul(1000).div_ceil(timescale);
        best = best.max(ms);
    }
    best
}

/// What the fixture movie holds and where its interesting times are.
struct Fixture {
    source: PathBuf,
    duration_ms: u64,
    start_ms: u64,
    end_ms: u64,
    middle_ms: u64,
}

/// A real movie: a picture, a sound track and chapter markers. The markers
/// are placed from the finished mix's own length, so the test never guesses
/// at the frame rate the encoder landed on.
fn movie(work: &Path) -> Fixture {
    let picture = work.join("picture.m2v");
    fs::write(
        &picture,
        disc_library::media_pipeline::mpeg2::generate_mpeg2_clip(
            &disc_library::media_pipeline::mpeg2::Mpeg2ClipSpec {
                width: 320,
                height: 240,
                aspect: disc_library::media_pipeline::mpeg2::VideoAspect::Ratio4x3,
                frame_count: 60,
                telecined: false,
                letterboxed: false,
                luma_level: 100,
            },
        ),
    )
    .unwrap();
    let sound = work.join("sound.wav");
    wave_at(&sound, 48_000 * 3);
    let mixed = work.join("mixed.mp4");
    call(
        work,
        "studio_audio_mixer",
        json!({"source":picture,"output":mixed,"media":true,
        "tracks":[{"source":picture},{"source":sound}]}),
    );
    let duration_ms = movie_duration_ms(&mixed);
    assert!(duration_ms > 1000, "the movie holds real media");
    let start_ms = duration_ms / 4;
    let end_ms = duration_ms * 3 / 4;
    let middle_ms = start_ms + (end_ms - start_ms) / 2;
    let tail_ms = end_ms + (duration_ms - end_ms) / 2;
    let source = work.join("marked.mp4");
    call(
        work,
        "interchange_atoms",
        json!({"source":mixed,"output":source,
        "chapters":[
            {"start_ms":0,"label":"Opening"},
            {"start_ms":middle_ms,"label":"Middle"},
            {"start_ms":tail_ms,"label":"Tail"},
        ]}),
    );
    let tracks = mp4::read_tracks(&source).expect("the fixture reads back");
    assert_eq!(
        tracks.iter().filter(|t| t.is_audio()).count(),
        1,
        "the fixture holds one sound track"
    );
    assert_eq!(
        mp4::read_chapters(&source).expect("the fixture chapters read").len(),
        3,
        "the fixture holds three markers"
    );
    Fixture {
        source,
        duration_ms,
        start_ms,
        end_ms,
        middle_ms,
    }
}

#[test]
fn loops_are_saved_named_listed_activated_and_removed() {
    let work = work_dir("lifecycle");
    let fixture = movie(&work);
    let source_key = canonical(&fixture.source);

    let first = loops_call(
        &work,
        json!({"action":"set","source":fixture.source,
        "name":"intro","start_ms":fixture.start_ms,"end_ms":fixture.middle_ms,"repeats":2}),
    );
    assert_eq!(first["action"], "set");
    assert_eq!(first["source"], source_key);
    assert_eq!(first["name"], "intro");
    assert_eq!(first["start_ms"], fixture.start_ms);
    assert_eq!(first["end_ms"], fixture.middle_ms);
    assert_eq!(first["repeats"], 2);
    assert_eq!(first["saved"], 1);

    // The name is trimmed and a second loop joins the first for the same item.
    let second = loops_call(
        &work,
        json!({"action":"set","source":fixture.source,
        "name":"  Outro  ","start_ms":fixture.middle_ms,"end_ms":fixture.end_ms,"repeats":0}),
    );
    assert_eq!(second["name"], "Outro");
    assert_eq!(second["repeats"], 0);
    assert_eq!(second["saved"], 2);

    // Both loops sit on disk under the data directory.
    let store: Value = serde_json::from_str(
        &fs::read_to_string(work.join("loops.json")).expect("the store writes"),
    )
    .unwrap();
    assert_eq!(store["loops"].as_array().unwrap().len(), 2);
    assert_eq!(store["active"].as_object().unwrap().len(), 0);

    // The list shows both, neither active.
    let listed = loops_call(&work, json!({"action":"list"}));
    assert_eq!(listed["count"], 2);
    for entry in listed["loops"].as_array().unwrap() {
        assert_eq!(entry["active"], false);
    }

    // One loop becomes the one the media item plays.
    let activated = loops_call(
        &work,
        json!({"action":"activate","source":fixture.source,"name":"intro"}),
    );
    assert_eq!(activated["active"], true);
    let listed = loops_call(&work, json!({"action":"list","source":fixture.source}));
    let actives: Vec<&Value> = listed["loops"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| entry["active"] == true)
        .collect();
    assert_eq!(actives.len(), 1);
    assert_eq!(actives[0]["name"], "intro");

    // Another media item holds no loops.
    let other = loops_call(
        &work,
        json!({"action":"list","source":work.join("other.mp4")}),
    );
    assert_eq!(other["count"], 0);

    // A saved loop goes, and going twice is refused.
    let deleted = loops_call(
        &work,
        json!({"action":"delete","source":fixture.source,"name":"Outro"}),
    );
    assert_eq!(deleted["deleted"], true);
    let err = refuse(
        &work,
        json!({"action":"delete","source":fixture.source,"name":"Outro"}),
    );
    assert!(err.contains("No saved loop"), "{err}");

    // Clearing takes the rest and leaves the item with none.
    let cleared = loops_call(&work, json!({"action":"clear","source":fixture.source}));
    assert_eq!(cleared["cleared"], 1);
    let listed = loops_call(&work, json!({"action":"list"}));
    assert_eq!(listed["count"], 0);
}

#[test]
fn a_loop_saved_without_a_name_gets_the_next_free_one() {
    let work = work_dir("auto-name");
    let source = work.join("sound.wav");
    wave_at(&source, 48_000);

    let first = loops_call(
        &work,
        json!({"action":"set","source":source,"start_ms":100,"end_ms":600}),
    );
    assert_eq!(first["name"], "loop-1");
    assert_eq!(first["repeats"], 0, "the built-in budget repeats without end");
    let second = loops_call(
        &work,
        json!({"action":"set","source":source,"start_ms":100,"end_ms":600}),
    );
    assert_eq!(second["name"], "loop-2");
    let listed = loops_call(&work, json!({"action":"list"}));
    assert_eq!(listed["count"], 2);
}

#[test]
fn a_saved_span_exports_as_a_clip_of_its_own() {
    let work = work_dir("export");
    let fixture = movie(&work);
    let source_key = canonical(&fixture.source);
    let before = fs::read(&fixture.source).unwrap();

    loops_call(
        &work,
        json!({"action":"set","source":fixture.source,"name":"span",
        "start_ms":fixture.start_ms,"end_ms":fixture.end_ms,"repeats":0}),
    );

    let output = work.join("clip.mp4");
    let receipt = loops_call(
        &work,
        json!({"action":"export","source":fixture.source,"name":"span","output":output}),
    );
    let span = fixture.end_ms - fixture.start_ms;

    assert_eq!(receipt["action"], "export");
    assert_eq!(receipt["source"], source_key);
    assert_eq!(receipt["name"], "span");
    assert_eq!(receipt["output"], output.to_string_lossy().to_string());
    assert_eq!(receipt["start_ms"], fixture.start_ms);
    assert_eq!(receipt["end_ms"], fixture.end_ms);
    let duration_ms = receipt["duration_ms"].as_u64().expect("the clip length");
    // The clip begins at the last key frame at or before the loop start, so
    // it covers the whole span and may run a group of pictures longer.
    assert!(
        duration_ms + 100 >= span,
        "the clip runs {duration_ms} ms, covering the {span} ms span"
    );
    assert!(
        duration_ms <= fixture.end_ms + 100,
        "the clip ends near the loop end, not past it"
    );
    assert_eq!(receipt["tracks"], 2);

    // The clip is a movie of its own: picture, sound, and the chapters that
    // overlap it moved onto the clip's clock.
    let tracks = mp4::read_tracks(&output).expect("the clip reads back");
    let video = tracks.iter().find(|t| t.is_video()).expect("video");
    let audio = tracks.iter().find(|t| t.is_audio()).expect("audio");
    let source_tracks = mp4::read_tracks(&fixture.source).unwrap();
    let source_video = source_tracks.iter().find(|t| t.is_video()).expect("source video");
    assert_eq!(
        (video.width, video.height),
        (source_video.width, source_video.height)
    );
    assert!(video.sizes.len() >= 10, "the clip holds pictures");
    assert!(video.sizes.len() < source_video.sizes.len());
    assert!(!audio.sizes.is_empty(), "the clip holds sound");
    let chapters = mp4::read_chapters(&output).expect("the clip chapters read");
    assert_eq!(
        chapters.len(),
        2,
        "the chapters that overlap the clip move onto it"
    );
    assert_eq!(chapters[0].label, "Opening");
    assert_eq!(chapters[0].start_ms, 0, "a chapter already running stays at the head");
    assert_eq!(chapters[1].label, "Middle");
    assert!(chapters[1].start_ms > 0);
    assert!(chapters[1].start_ms <= fixture.middle_ms);

    // The product reads the clip, and the source is untouched.
    let (ok, out, err) = run(
        &work,
        &["--probe".into(), output.to_string_lossy().into_owned()],
    );
    assert!(ok, "the clip probes: {err}");
    assert!(
        out.contains(&format!("({}, {})", video.width, video.height)),
        "the probe names the clip's picture: {out}"
    );
    assert_eq!(fs::read(&fixture.source).unwrap(), before, "the source is untouched");
}

#[test]
fn a_wav_source_exports_a_slice_of_its_own() {
    let work = work_dir("wav-export");
    let source = work.join("sound.wav");
    wave_at(&source, 48_000 * 2);
    let before = fs::read(&source).unwrap();

    loops_call(
        &work,
        json!({"action":"set","source":source,"name":"slice",
        "start_ms":250,"end_ms":1250,"repeats":0}),
    );
    let output = work.join("slice.wav");
    let receipt = loops_call(
        &work,
        json!({"action":"export","source":source,"name":"slice","output":output}),
    );

    assert_eq!(receipt["action"], "export");
    assert_eq!(receipt["duration_ms"], 1000);
    assert_eq!(receipt["tracks"], 1);

    // The slice is a plain PCM WAV of exactly the span.
    let bytes = fs::read(&output).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 192_036);
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()), 192_000);
    assert_eq!(bytes.len(), 192_044);
    assert_eq!(fs::read(&source).unwrap(), before, "the source is untouched");
}

#[test]
fn export_never_replaces_the_source_and_requires_consent_for_existing_files() {
    let work = work_dir("publication");
    let movie = movie(&work);
    for source in [movie.source, work.join("sound.wav")] {
        let original = fs::read(&source).unwrap();
        loops_call(
            &work,
            json!({"action":"set","source":source,"name":"part",
            "start_ms":200,"end_ms":600}),
        );
        let mut request = json!({"action":"export","source":source,"name":"part","output":source});
        for overwrite in [false, true] {
            request["overwrite"] = json!(overwrite);
            assert!(refuse(&work, request.clone()).contains("loop source"));
        }
        let alias = work.join("alias").with_extension(source.extension().unwrap());
        fs::hard_link(&source, &alias).unwrap();
        request["output"] = json!(alias);
        assert!(refuse(&work, request.clone()).contains("loop source"));
        let output = work.join("existing").with_extension(source.extension().unwrap());
        fs::write(&output, b"another recording").unwrap();
        #[cfg(unix)]
        {
            let link = work.join("link").with_extension(source.extension().unwrap());
            std::os::unix::fs::symlink(&output, &link).unwrap();
            request["output"] = json!(link);
            assert!(refuse(&work, request.clone()).contains("regular file"));
        }
        request["output"] = json!(output);
        request.as_object_mut().unwrap().remove("overwrite");
        assert!(refuse(&work, request.clone()).contains("already exists"));
        request["overwrite"] = json!("true");
        assert!(refuse(&work, request.clone()).contains("overwrite"));
        assert_eq!(fs::read(&output).unwrap(), b"another recording");
        request["overwrite"] = json!(true);
        let result = loops_call(&work, request);
        assert!(result["tracks"].as_u64().unwrap() > 0);
        assert!(fs::metadata(&output).unwrap().len() > 44);
        assert_eq!(fs::read(&source).unwrap(), original);
        assert_eq!(fs::read(&alias).unwrap(), original);
    }
}

#[test]
fn audio_exports_follow_the_source_bytes_and_selected_output_format() {
    use disc_library::audio_codecs::{aiff, flac};
    let work = work_dir("audio-formats");
    let source = work.join("sound.wav");
    wave_at(&source, 48_000);
    let flac = work.join("sound.flac");
    loops_call(
        &work,
        json!({"action":"set","source":source,"name":"first",
        "start_ms":50,"end_ms":950}),
    );
    loops_call(
        &work,
        json!({"action":"export","source":source,"name":"first","output":flac}),
    );
    let recorded = flac::decode_flac(&fs::read(&flac).unwrap()).unwrap();
    assert_eq!(recorded.frames(), 900 * 48);
    let renamed = work.join("recording.data");
    fs::rename(&flac, &renamed).unwrap();
    let out = work.join("excerpt.aiff");
    loops_call(
        &work,
        json!({"action":"set","source":renamed,"name":"middle",
        "start_ms":113,"end_ms":613}),
    );
    let clip = loops_call(
        &work,
        json!({"action":"export","source":renamed,"name":"middle","output":out}),
    );
    assert_eq!(clip["duration_ms"], 500);
    let decoded = aiff::decode_aiff(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(
        (decoded.channels, decoded.sample_rate, decoded.frames()),
        (2, 48_000, 24_000)
    );
    let expected = &recorded.samples[113 * 96..613 * 96];
    assert!(decoded
        .samples
        .iter()
        .zip(expected)
        .all(|(a, b)| (a - b).abs() < 0.00001));
    let wav = work.join("excerpt.wav");
    loops_call(
        &work,
        json!({"action":"set","source":out,"name":"last",
        "start_ms":300,"end_ms":500}),
    );
    loops_call(
        &work,
        json!({"action":"export","source":out,"name":"last","output":wav}),
    );
    let layout = disc_library::playback_loops::wav_layout(fs::File::open(&wav).unwrap()).unwrap();
    assert_eq!(layout.total_frames, 200 * 48);
}

#[test]
fn indexed_yuv_stream_exports_only_the_selected_pictures() {
    let work = work_dir("indexed");
    let source = work.join("raw.y4m");
    let mut bytes = b"YUV4MPEG2 W64 H48 F25:1 Ip A1:1 C420jpeg\n".to_vec();
    for i in 0..25 {
        bytes.extend_from_slice(b"FRAME\n");
        bytes.extend([50 + i * 5; 64 * 48]);
        bytes.extend([128; 64 * 24]);
    }
    fs::write(&source, &bytes).unwrap();
    loops_call(
        &work,
        json!({"action":"set","source":source,"name":"section",
        "start_ms":200,"end_ms":600}),
    );
    let output = work.join("segment.mp4");
    loops_call(
        &work,
        json!({"action":"export","source":source,"name":"section","output":output}),
    );
    let tracks = mp4::read_tracks(&output).unwrap();
    assert_eq!(tracks.len(), 1);
    assert!(tracks[0].is_video());
    assert_eq!(tracks[0].sizes.len(), 10);
    assert_eq!(movie_duration_ms(&output), 400);
    assert_eq!(fs::read(source).unwrap(), bytes);
}

#[test]
fn movie_exports_include_picture_and_sound_across_containers() {
    use disc_library::media_pipeline::mkv;
    let work = work_dir("movie-formats");
    let fixture = movie(&work);
    let source = &fixture.source;
    loops_call(
        &work,
        json!({"action":"set","source":source,"name":"movie",
        "start_ms":0,"end_ms":1000}),
    );
    for ext in ["mkv", "mov", "avi"] {
        let container = work.join("span").with_extension(ext);
        let result = loops_call(
            &work,
            json!({"action":"export","source":source,"name":"movie",
            "output":container}),
        );
        assert_eq!(result["tracks"], 2, "{ext}");
        if ext == "mkv" {
            let media = mkv::read_mkv_media(&container).unwrap();
            assert_eq!(media.tracks.len(), 2);
            assert!(media.blocks.len() > 2);
        } else if ext == "mov" {
            assert_eq!(&fs::read(&container).unwrap()[8..12], b"qt  ");
        } else {
            assert_eq!(&fs::read(&container).unwrap()[8..12], b"AVI ");
        }
        let target = work.join(format!("from-{ext}.mp4"));
        loops_call(
            &work,
            json!({"action":"set","source":container,"name":"clip",
            "start_ms":100,"end_ms":500}),
        );
        loops_call(
            &work,
            json!({"action":"export","source":container,"name":"clip","output":target}),
        );
        let tracks = mp4::read_tracks(&target).unwrap();
        assert!(
            tracks.iter().any(|t| t.is_video() && !t.sizes.is_empty()),
            "{ext}"
        );
        assert!(
            tracks.iter().any(|t| t.is_audio() && !t.sizes.is_empty()),
            "{ext}"
        );
        assert!(movie_duration_ms(&target) < 1000, "{ext}");
    }
    let picture = work.join("picture.m2v");
    let output = work.join("silent.mp4");
    loops_call(
        &work,
        json!({"action":"set","source":picture,"name":"silent",
        "start_ms":0,"end_ms":400}),
    );
    loops_call(
        &work,
        json!({"action":"export","source":picture,"name":"silent","output":output}),
    );
    let tracks = mp4::read_tracks(&output).unwrap();
    assert_eq!(tracks.len(), 1);
    assert!(tracks[0].is_video() && (1..60).contains(&tracks[0].sizes.len()));
}

#[test]
fn the_default_repeat_budget_comes_from_the_settings() {
    let work = work_dir("settings");
    let source = work.join("sound.wav");
    wave_at(&source, 48_000 * 2);

    for key in ["playback_loops.default_repeats", "playback_loops.mark_snap_ms"] {
        let (ok, _, err) = run(
            &work,
            &["--settings-set".into(), format!("{key}={}", u64::MAX)],
        );
        assert!(ok, "the setting writes: {err}");
    }
    let document: Value =
        serde_json::from_slice(&fs::read(work.join("studio.json")).unwrap()).unwrap();
    let saved =
        disc_library::settings_registry::SettingsRegistry::from_json_value(&document).unwrap();
    assert_eq!(saved.get_u64("playback_loops.mark_snap_ms").unwrap(), u64::MAX);

    let receipt = loops_call(
        &work,
        json!({"action":"set","source":source,"start_ms":100,"end_ms":800}),
    );
    assert_eq!(receipt["repeats"], u64::MAX, "the saved budget carries to a new loop");

    let explicit = loops_call(
        &work,
        json!({"action":"set","source":source,"name":"named",
        "start_ms":100,"end_ms":800,"repeats":9}),
    );
    assert_eq!(explicit["repeats"], 9, "an explicit count wins over the setting");

    // Both loop settings are described with the rest of the registry.
    let (ok, out, err) = run(&work, &["--settings-describe".into()]);
    assert!(ok, "{err}");
    let rows: Value = serde_json::from_str(&out).unwrap();
    let keys: Vec<&str> = rows
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|row| row["key"].as_str())
        .collect();
    assert!(keys.contains(&"playback_loops.default_repeats"));
    assert!(keys.contains(&"playback_loops.mark_snap_ms"));
}

#[test]
fn long_names_and_large_repeat_counts_round_trip() {
    let work = work_dir("large-values");
    let source = work.join("sound.wav");
    wave_at(&source, 48_000);
    let name = "段落 ".repeat(100);
    let saved = loops_call(
        &work,
        json!({"action":"set","source":source,"name":name,
        "start_ms":0,"end_ms":1_000,"repeats":u64::MAX}),
    );
    assert_eq!(saved["name"], name.trim());
    let listed = loops_call(&work, json!({"action":"list","source":source}));
    assert_eq!(listed["loops"][0]["name"], name.trim());
    assert_eq!(listed["loops"][0]["repeats"], u64::MAX);
    let err = refuse(
        &work,
        json!({"action":"set","source":source,"name":name,"start_ms":0,"end_ms":1_001}),
    );
    assert!(err.contains("past the end of the media"), "{err}");

    // Replacing the source with a shorter recording invalidates the old end.
    wave_at(&source, 24_000);
    let err = refuse(&work, json!({"action":"activate","source":source,"name":name}));
    assert!(err.contains("past the end of the media"), "{err}");
    let listed = loops_call(&work, json!({"action":"list"}));
    assert_eq!(listed["loops"][0]["active"], false);
    assert_eq!(listed["loops"][0]["end_ms"], 1_000);
}

#[test]
fn span_refusals_name_what_is_wrong() {
    let work = work_dir("span-refusals");
    let source = work.join("sound.wav");
    wave_at(&source, 48_000 * 2);

    let err = refuse(
        &work,
        json!({"action":"set","source":source,"start_ms":500,"end_ms":500}),
    );
    assert!(err.contains("before the loop end"), "{err}");

    let err = refuse(
        &work,
        json!({"action":"set","source":source,"start_ms":500,"end_ms":400}),
    );
    assert!(err.contains("before the loop end"), "{err}");

    let err = refuse(
        &work,
        json!({"action":"set","source":source,"start_ms":100,"end_ms":500,"repeats":-1}),
    );
    assert!(err.contains("repeats"), "{err}");

    let err = refuse(&work, json!({"action":"set","start_ms":100,"end_ms":500}));
    assert!(err.contains("source is required"), "{err}");

    let err = refuse(
        &work,
        json!({"action":"set","source":work.join("nowhere.mp4"),"start_ms":100,"end_ms":500}),
    );
    assert!(err.contains("does not exist"), "{err}");

    let err = refuse(&work, json!({"action":"set","source":source,"end_ms":500}));
    assert!(err.contains("start_ms"), "{err}");

    // A span the media cannot hold is turned away by the length the probe
    // reads, on a movie whose length is known.
    let fixture = movie(&work);
    let saved = loops_call(
        &work,
        json!({"action":"set","source":fixture.source,"name":"to end",
        "start_ms":fixture.start_ms,"end_ms":fixture.duration_ms}),
    );
    assert_eq!(saved["end_ms"], fixture.duration_ms);
    let err = refuse(
        &work,
        json!({"action":"set","source":fixture.source,"name":"to end",
        "start_ms":fixture.start_ms,"end_ms":fixture.duration_ms + 1}),
    );
    assert!(err.contains("past the end of the media"), "{err}");
    let listed = loops_call(&work, json!({"action":"list"}));
    assert_eq!(listed["loops"][0]["end_ms"], fixture.duration_ms);
}

#[test]
fn store_refusals_name_what_is_missing() {
    let work = work_dir("store-refusals");
    let source = work.join("sound.wav");
    wave_at(&source, 48_000);

    loops_call(
        &work,
        json!({"action":"set","source":source,"name":"one",
        "start_ms":100,"end_ms":400,"repeats":0}),
    );

    // A loop that was never saved cannot be activated, deleted or exported.
    let err = refuse(
        &work,
        json!({"action":"activate","source":source,"name":"ghost"}),
    );
    assert!(err.contains("No saved loop"), "{err}");
    let err = refuse(&work, json!({"action":"delete","source":source,"name":"ghost"}));
    assert!(err.contains("No saved loop"), "{err}");
    let err = refuse(
        &work,
        json!({"action":"export","source":source,"name":"ghost",
        "output":work.join("clip.wav")}),
    );
    assert!(err.contains("No saved loop"), "{err}");

    // The export directory must exist.
    let err = refuse(
        &work,
        json!({"action":"export","source":source,"name":"one",
        "output":work.join("missing").join("clip.wav")}),
    );
    assert!(err.contains("export directory does not exist"), "{err}");

    // A source that is neither a movie nor a sound cannot be exported.
    let notes = work.join("notes.txt");
    fs::write(&notes, "not a movie").unwrap();
    loops_call(
        &work,
        json!({"action":"set","source":notes,"name":"span","start_ms":0,"end_ms":100}),
    );
    let existing = work.join("notes.wav");
    fs::write(&existing, b"saved clip").unwrap();
    let err = refuse(
        &work,
        json!({"action":"export","source":notes,"name":"span",
        "output":existing,"overwrite":true}),
    );
    assert!(err.contains("Cannot decode loop source"), "{err}");
    assert_eq!(fs::read(&existing).unwrap(), b"saved clip");
}

#[test]
fn request_refusals_name_the_unknown_field_or_action() {
    let work = work_dir("request-refusals");

    // The declaration's action list turns an unknown action away.
    let err = refuse(&work, json!({"action":"hop"}));
    assert!(err.contains("Invalid action"), "{err}");
    assert!(err.contains("hop"), "{err}");

    // A field the declaration does not hold is turned away by name.
    let err = refuse(&work, json!({"action":"list","colour":"red"}));
    assert!(err.contains("Unknown playback_loops field"), "{err}");
    assert!(err.contains("colour"), "{err}");
}

#[test]
fn the_shipped_widget_declarations_verify() {
    let work = work_dir("widgets");
    let (ok, out, err) = run(&work, &["--widget-diagnostics".into()]);
    assert!(ok, "{err}");
    assert!(out.contains("Widget declarations verified"), "{out}");
}

#[test]
fn the_loop_operations_answer_over_rpc() {
    let work = work_dir("rpc");
    let fixture = movie(&work);
    enable_mcp_settings(&work);
    let (_serve, port, key) = start_serve(&work);

    // The tool is advertised, and its request table is the declaration's.
    let tools = rpc_call(port, &key, "tools/list", json!({}));
    let listed = tools["tools"].as_array().expect("the tool list");
    let names: Vec<&str> = listed.iter().filter_map(|t| t["name"].as_str()).collect();
    assert!(
        names.contains(&"playback_loops"),
        "the tool is advertised: {names:?}"
    );
    let schema = listed
        .iter()
        .find(|t| t["name"] == "playback_loops")
        .map(|t| t["inputSchema"].to_string())
        .unwrap_or_default();
    assert!(
        schema.contains("start_ms") && schema.contains("overwrite"),
        "the declaration drives the request table: {schema}"
    );

    let receipt = tool_call(
        port,
        &key,
        "playback_loops",
        json!({"action":"set","source":fixture.source,"name":"rpc",
        "start_ms":fixture.start_ms,"end_ms":fixture.duration_ms,"repeats":1_000_001}),
    );
    assert_eq!(receipt["action"], "set");
    assert_eq!(receipt["name"], "rpc");
    assert_eq!(receipt["repeats"], 1_000_001);

    let listed = tool_call(port, &key, "playback_loops", json!({"action":"list"}));
    assert_eq!(listed["count"], 1);

    let output = work.join("served.mp4");
    let args = json!({"action":"export","source":fixture.source,"name":"rpc","output":output});
    let exported = tool_call(port, &key, "playback_loops", args.clone());
    assert_eq!(exported["tracks"], 2);
    assert!(mp4::read_tracks(&output).unwrap().iter().any(|t| t.is_audio()));
    let original = fs::read(&output).unwrap();
    let duplicate = rpc_reply(port, &key, "tools/call",
        json!({"name":"playback_loops","arguments":args}));
    assert_eq!(duplicate["result"]["isError"], true, "{duplicate}");
    assert!(duplicate.to_string().contains("already exists"));
    assert_eq!(original, fs::read(&output).unwrap());

    // A scoped refusal comes back as an error, and the server survives it.
    let reply = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":"playback_loops","arguments":{"action":"set",
        "source":fixture.source,"name":"flat",
        "start_ms":fixture.start_ms,"end_ms":fixture.start_ms}}),
    );
    let text = reply.to_string();
    assert!(
        text.contains("before the loop end"),
        "the refusal names the flat span: {text}"
    );
    let reply = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":"playback_loops","arguments":{"action":"set",
        "source":fixture.source,"name":"rpc",
        "start_ms":fixture.start_ms,"end_ms":fixture.duration_ms + 1}}),
    );
    assert_eq!(reply["result"]["isError"], true, "{reply}");
    assert!(reply.to_string().contains("past the end of the media"), "{reply}");

    let still = tool_call(port, &key, "playback_loops", json!({"action":"list"}));
    assert_eq!(still["count"], 1, "the server survives the refusal");
    assert_eq!(still["loops"][0]["end_ms"], fixture.duration_ms);
    assert_eq!(still["loops"][0]["repeats"], 1_000_001);
    let status = tool_call(
        port,
        &key,
        "watch_state",
        json!({"action":"status","source":fixture.source}),
    );
    assert_eq!(status["item"]["duration_ms"], fixture.duration_ms);
}
