use disc_library::denoise_grain::{process_rgb24, process_rgba, Mode};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[test]
fn modes_change_real_pixels_and_preserve_alpha() {
    let width = 9;
    let height = 9;
    let mut source = vec![120u8; width * height * 4];
    for (index, pixel) in source.chunks_exact_mut(4).enumerate() {
        let noise = if index % 2 == 0 { 14 } else { 0 };
        pixel[0] += noise;
        pixel[1] += noise;
        pixel[2] += noise;
        pixel[3] = index as u8;
    }
    let mut off = source.clone();
    process_rgba(width, height, &mut off, Mode::Off).unwrap();
    assert_eq!(off, source);
    for mode in [Mode::Remove, Mode::Preserve, Mode::Synthesize] {
        let mut treated = source.clone();
        process_rgba(width, height, &mut treated, mode).unwrap();
        assert_ne!(treated, source);
        assert!(treated.chunks_exact(4).zip(source.chunks_exact(4)).all(|(a, b)| a[3] == b[3]));
        let mut repeated = source.clone();
        process_rgba(width, height, &mut repeated, mode).unwrap();
        assert_eq!(treated, repeated);
    }
}

#[test]
fn rgb_geometry_and_mode_are_checked() {
    let mut rgb = vec![100u8; 3 * 3 * 3];
    process_rgb24(3, 3, &mut rgb, Mode::Remove).unwrap();
    assert!(process_rgb24(4, 3, &mut rgb, Mode::Remove).is_err());
    assert!(Mode::parse("unknown").is_err());
}

#[test]
fn persisted_mode_and_explicit_cli_override_reach_upscale() {
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("grain-cli-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir(&dir).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &dir)
            .args(args)
            .output().unwrap()
    };
    let set = run(&["--settings-set", "denoise_grain.mode=remove"]);
    assert!(set.status.success(), "{}", String::from_utf8_lossy(&set.stderr));
    let get = run(&["--settings-get", "denoise_grain.mode"]);
    assert!(String::from_utf8_lossy(&get.stdout).contains("\"value\":\"remove\""));
    let input = dir.join("input.rgb");
    let pixels: Vec<u8> = (0..81).flat_map(|index| [if index % 2 == 0 { 128 } else { 144 }; 3]).collect();
    std::fs::write(&input, pixels).unwrap();
    let source = input.to_str().unwrap();
    let removed = dir.join("removed.rgb");
    let off = dir.join("off.rgb");
    let a = run(&["--upscale", source, removed.to_str().unwrap(), "9x9", "18x18", "--cpu"]);
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
    let b = run(&["--upscale", source, off.to_str().unwrap(), "9x9", "18x18", "--cpu", "--grain-mode", "off"]);
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    assert_ne!(std::fs::read(removed).unwrap(), std::fs::read(off).unwrap());
    let tile = run(&["--settings-set", "accelerator_tile=64"]);
    assert!(tile.status.success(), "{}", String::from_utf8_lossy(&tile.stderr));
    let tile_get = run(&["--settings-get", "accelerator_tile"]);
    assert!(String::from_utf8_lossy(&tile_get.stdout).contains("\"value\":64"));

    let missing = dir.join("missing.weights");
    let missing = missing.to_str().unwrap();
    let output = dir.join("invalid.rgb");
    let invalid = run(&["--upscale", source, output.to_str().unwrap(), "9x9", "18x18", "--weights", missing]);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("Weight file does not exist"));
    assert!(!output.exists());
    let pipeline = run(&["--pipeline", source, output.to_str().unwrap(), "--weights", missing]);
    assert!(!pipeline.status.success());
    assert!(String::from_utf8_lossy(&pipeline.stderr).contains("Weight file does not exist"));
    assert!(!output.exists());
    let missing_arg = run(&["--upscale", source, output.to_str().unwrap(), "9x9", "18x18", "--weights", "--grain-mode", "off"]);
    assert!(!missing_arg.status.success());
    assert!(String::from_utf8_lossy(&missing_arg.stderr).contains("--weights requires a file path"));
}

// ---------------------------------------------------------------------------
// grain, deband and dither: the whole chain through the shipped binary and
// through the served request surface
// ---------------------------------------------------------------------------

/// A scratch directory that is unique per run: the process id and a counter,
/// never the clock.
static GRAIN_RUN: AtomicU64 = AtomicU64::new(0);

fn grain_scratch() -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "grain-dither-{}-{}",
        std::process::id(),
        GRAIN_RUN.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

/// A banded RGBA picture: a ramp quantised into plateaus, the banding the
/// deband pass breaks. Every neighbour step stays inside the band step, so
/// the whole picture is gated and the plateau boundaries are the samples
/// that move. The alpha carries a different value per pixel so the chain's
/// claim to keep the alpha is measured and not assumed.
fn banded_rgba(width: usize, height: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let ramp = 40 + (x * 3 + y * 2) / 8;
            let alpha = ((x * 13 + y * 29) % 251 + 2) as u8;
            pixels.extend_from_slice(&[
                ramp.min(255) as u8,
                (ramp + 3).min(255) as u8,
                (ramp + 6).min(255) as u8,
                alpha,
            ]);
        }
    }
    pixels
}

fn to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push(DIGITS[(byte >> 4) as usize] as char);
        text.push(DIGITS[(byte & 0xf) as usize] as char);
    }
    text
}

fn from_hex(encoded: &str) -> Vec<u8> {
    encoded
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let digit = |byte: u8| (byte as char).to_digit(16).unwrap() as u8;
            (digit(pair[0]) << 4) | digit(pair[1])
        })
        .collect()
}

/// The scene every reconstruction copy is taken from: a gradient, a soft
/// vertical edge and a soft horizontal edge, band limited so a copy taken at
/// any sub-pixel offset still carries the same picture.
fn reconstruction_scene(width: usize, height: usize) -> Vec<u8> {
    (0..width * height)
        .map(|index| {
            let x = (index % width) as f64;
            let y = (index / width) as f64;
            let edge_x = ((x - width as f64 / 2.0) / 4.0 + 0.5).clamp(0.0, 1.0);
            let edge_y = ((y - height as f64 / 2.0) / 4.0 + 0.5).clamp(0.0, 1.0);
            let mut value = 70.0 + 25.0 * (x / width as f64);
            value += 60.0 * (0.5 - 0.5 * (std::f64::consts::PI * edge_x).cos());
            value += 35.0 * (0.5 - 0.5 * (std::f64::consts::PI * edge_y).cos());
            value.clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// One noisy copy of the scene: a deterministic xorshift noise added to
/// every sample, within the given amplitude.
fn noisy_copy(scene: &[u8], seed: u64, amplitude: i64) -> Vec<u8> {
    let mut state = seed | 1;
    scene
        .iter()
        .map(|&sample| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = ((state >> 11) as i64).rem_euclid(2 * amplitude + 1) - amplitude;
            (sample as i64 + noise).clamp(0, 255) as u8
        })
        .collect()
}

/// The served request surface: the shipped binary on a loopback port, the
/// same way a harness client reaches it.
struct Serve {
    child: std::process::Child,
    port: u16,
    key: String,
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Serve {
    fn start(data: &Path) -> Self {
        if !data.join("settings").exists() {
            std::fs::write(
                data.join("settings"),
                "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
            )
            .unwrap();
        }
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut banner = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut banner)
            .unwrap();
        assert!(banner.starts_with("http://127.0.0.1:"), "{banner:?}");
        let key = std::fs::read_to_string(data.join("harness-v2.key"))
            .unwrap()
            .trim()
            .to_string();
        Self { child, port, key }
    }

    fn request(&self, body: &str) -> Value {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            body.len(),
            body
        );
        stream.write_all(head.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let head = raw
            .windows(4)
            .position(|pair| pair == b"\r\n\r\n")
            .unwrap()
            + 4;
        assert!(
            raw.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&raw)
        );
        serde_json::from_slice::<Value>(&raw[head..]).unwrap()
    }

    fn list(&self) -> Value {
        self.request(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}).to_string())
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.request(
            &json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
                "params":{"name":name,"arguments":args}})
                .to_string(),
        )["result"]
            .clone()
    }
}

#[test]
fn grain_dither_moves_real_pixels_and_keeps_the_alpha() {
    let dir = grain_scratch();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &dir)
            .args(args)
            .output()
            .unwrap()
    };

    let width = 16usize;
    let height = 16usize;
    let pixels = banded_rgba(width, height);
    let input = dir.join("source.rgb");
    std::fs::write(&input, &pixels).unwrap();
    let source = input.to_str().unwrap();
    let size = format!("{width}x{height}");

    let treated = dir.join("treated.rgb");
    let treated = treated.to_str().unwrap();
    let answer = run(&["--grain-dither", source, treated, &size]);
    assert!(
        answer.status.success(),
        "{}",
        String::from_utf8_lossy(&answer.stderr)
    );
    let answer = String::from_utf8_lossy(&answer.stdout).to_string();
    assert!(answer.contains("luma samples moved"), "{answer}");
    let moved: usize = answer
        .split(';')
        .nth(1)
        .unwrap()
        .trim()
        .split(' ')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(moved > 0, "the chain must move real samples: {answer}");

    let output = std::fs::read(&treated).unwrap();
    assert_eq!(output.len(), pixels.len());
    assert_ne!(output, pixels);
    assert!(
        output
            .chunks_exact(4)
            .zip(pixels.chunks_exact(4))
            .all(|(after, before)| after[3] == before[3]),
        "the treated picture must keep the alpha it was handed"
    );

    // The chain is deterministic: the same picture and the same seed give the
    // same treated picture.
    let again = dir.join("again.rgb");
    let again = again.to_str().unwrap();
    let repeat = run(&["--grain-dither", source, again, &size]);
    assert!(
        repeat.status.success(),
        "{}",
        String::from_utf8_lossy(&repeat.stderr)
    );
    assert_eq!(std::fs::read(&again).unwrap(), output);

    // Every pass can be measured alone: the grain moves samples when the
    // deband carries nothing, the deband moves samples when the grain
    // carries nothing, and the dither alone only redistributes the rounding
    // of the integer samples it is handed, so it moves none of its own.
    let measure = |flags: &[&str], name: &str| -> (Vec<u8>, usize) {
        let out = dir.join(name);
        let out = out.to_str().unwrap();
        let mut args = vec!["--grain-dither", source, out, size.as_str()];
        args.extend_from_slice(flags);
        let run = run(&args);
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let answer = String::from_utf8_lossy(&run.stdout).to_string();
        let moved: usize = answer
            .split(';')
            .nth(1)
            .unwrap()
            .trim()
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap_or_else(|e| panic!("the answer must carry the moved share: {answer} ({e})"));
        (std::fs::read(out).unwrap(), moved)
    };

    let (grain_output, grain_moved) = measure(&["--no-deband"], "grain.rgb");
    assert!(grain_moved > 0, "the grain alone must move real samples");
    assert_ne!(grain_output, pixels);

    let (deband_output, deband_moved) = measure(&["--no-grain"], "deband.rgb");
    assert!(deband_moved > 0, "the deband alone must move real samples");
    assert_ne!(deband_output, pixels);

    let (dither_output, dither_moved) = measure(&["--no-deband", "--no-grain"], "dither.rgb");
    assert_eq!(
        dither_moved, 0,
        "the dither alone redistributes rounding and moves no integer sample"
    );

    // Every treated picture keeps the alpha it was handed.
    for treated_bytes in [&grain_output, &deband_output, &dither_output] {
        assert!(
            treated_bytes
                .chunks_exact(4)
                .zip(pixels.chunks_exact(4))
                .all(|(after, before)| after[3] == before[3]),
            "every treated picture must keep the alpha it was handed"
        );
    }

    // A stronger grain moves the picture further than the shipped one.
    let loud = dir.join("loud.rgb");
    let loud = loud.to_str().unwrap();
    let louder = run(&["--grain-dither", source, loud, &size, "--grain-amp", "24"]);
    assert!(
        louder.status.success(),
        "{}",
        String::from_utf8_lossy(&louder.stderr)
    );
    assert_ne!(std::fs::read(&loud).unwrap(), output);

    // The refusals: odd geometry, a flag without a value, an unknown option
    // and an output that already exists.
    let odd = dir.join("odd.rgb");
    let odd = odd.to_str().unwrap();
    let refusal = run(&["--grain-dither", source, odd, "15x16"]);
    assert!(!refusal.status.success());
    assert!(String::from_utf8_lossy(&refusal.stderr).contains("even"));
    assert!(!std::path::Path::new(odd).exists());

    let valueless = dir.join("valueless.rgb");
    let valueless = valueless.to_str().unwrap();
    let no_value = run(&["--grain-dither", source, valueless, &size, "--grain-amp"]);
    assert!(!no_value.status.success());
    assert!(String::from_utf8_lossy(&no_value.stderr).contains("needs a value"));

    let unknown = dir.join("unknown.rgb");
    let unknown = unknown.to_str().unwrap();
    let unknown_option = run(&["--grain-dither", source, unknown, &size, "--no-such-flag"]);
    assert!(!unknown_option.status.success());
    assert!(String::from_utf8_lossy(&unknown_option.stderr).contains("unknown option"));

    let exists = run(&["--grain-dither", source, treated, &size]);
    assert!(!exists.status.success());
}

#[test]
fn grain_dither_and_detail_reconstruct_are_served_and_move_real_pixels() {
    let dir = grain_scratch();
    let server = Serve::start(&dir);

    // Both entries are in the served catalog.
    let catalog = server.list();
    let tools = catalog["result"]["tools"]
        .as_array()
        .expect("the served tool catalog");
    for name in ["grain_dither.process", "detail_reconstruct.process"] {
        assert!(
            tools.iter().any(|tool| tool["name"] == name),
            "{name} is missing from the served catalog"
        );
    }

    // The grain chain answers with a treated picture, the share of the luma
    // samples it moved, and the alpha it kept.
    let width = 16usize;
    let height = 16usize;
    let pixels = banded_rgba(width, height);
    let request = json!({"width":width,"height":height,"rgba":to_hex(&pixels)});
    let answer = server.call("grain_dither.process", request.clone());
    assert_ne!(answer["isError"], true, "{answer}");
    let treated = answer["structuredContent"].clone();
    assert_eq!(treated["width"], json!(width));
    assert_eq!(treated["height"], json!(height));
    let moved = treated["changed_samples"].as_u64().unwrap();
    assert!(moved > 0, "the served chain must move real samples: {treated}");
    let treated_pixels = from_hex(treated["rgba"].as_str().unwrap());
    assert_eq!(treated_pixels.len(), pixels.len());
    assert_ne!(treated_pixels, pixels);
    assert!(
        treated_pixels
            .chunks_exact(4)
            .zip(pixels.chunks_exact(4))
            .all(|(after, before)| after[3] == before[3]),
        "the treated picture must keep the alpha it was handed"
    );

    // The served chain is deterministic.
    let again = server.call("grain_dither.process", request);
    assert_eq!(again["structuredContent"]["rgba"], treated["rgba"]);

    // Every knob is a plain argument: a stronger grain answers a different
    // picture.
    let louder = server.call(
        "grain_dither.process",
        json!({"width":width,"height":height,"rgba":to_hex(&pixels),"grain_amplitude":24.0}),
    );
    assert_ne!(louder["isError"], true, "{louder}");
    assert_ne!(louder["structuredContent"]["rgba"], treated["rgba"]);

    // A geometry the passes cannot carry is refused.
    let odd = server.call(
        "grain_dither.process",
        json!({"width":15,"height":16,"rgba":to_hex(&banded_rgba(15,16))}),
    );
    assert_eq!(odd["isError"], true, "{odd}");

    // The reconstruction: five noisy copies of one scene. The result must sit
    // closer to the scene than the copies do, and the fidelity report must
    // carry the share of pixels the reconstruction moved off the anchor.
    let width = 32usize;
    let height = 32usize;
    let scene = reconstruction_scene(width, height);
    let copies: Vec<Vec<u8>> = [0x1234u64, 0x5678, 0x9ABC, 0xCDEF, 0x1357]
        .iter()
        .map(|seed| noisy_copy(&scene, *seed, 6))
        .collect();
    let frames: Vec<String> = copies.iter().map(|copy| to_hex(copy)).collect();
    let arguments = json!({"width":width,"height":height,"frames":frames});
    let answer = server.call("detail_reconstruct.process", arguments.clone());
    assert_ne!(answer["isError"], true, "{answer}");
    let reconstruction = answer["structuredContent"].clone();
    assert_eq!(reconstruction["width"], json!(width));
    assert_eq!(reconstruction["height"], json!(height));
    assert_eq!(reconstruction["anchor"], json!(0));
    let fidelity = reconstruction["fidelity"].clone();
    let psnr = fidelity["psnr_db"].as_f64().unwrap();
    assert!(psnr.is_finite() && psnr > 20.0, "{fidelity}");
    let changed = fidelity["changed_pixels"].as_u64().unwrap();
    assert!(changed > 0, "the reconstruction must move real pixels: {fidelity}");

    let answer_pixels = from_hex(reconstruction["rgba"].as_str().unwrap());
    assert_eq!(answer_pixels.len(), width * height * 4);
    let reconstructed: Vec<u8> = answer_pixels
        .chunks_exact(4)
        .map(|pixel| pixel[0])
        .collect();
    let mean_error = |picture: &[u8]| {
        picture
            .iter()
            .zip(scene.iter())
            .map(|(value, truth)| (*value as i64 - *truth as i64).abs())
            .sum::<i64>() as f64
            / picture.len() as f64
    };
    let copy_error = copies.iter().map(|copy| mean_error(copy)).sum::<f64>() / copies.len() as f64;
    let reconstruct_error = mean_error(&reconstructed);
    assert!(
        reconstruct_error < copy_error,
        "the reconstruction ({reconstruct_error:.2}) must sit closer to the scene than the copies ({copy_error:.2})"
    );

    // The reconstruction is deterministic.
    let again = server.call("detail_reconstruct.process", arguments);
    assert_eq!(again["structuredContent"]["rgba"], reconstruction["rgba"]);

    // The refusals: no copies, and a copy whose bytes do not carry the stated
    // geometry.
    let empty = server.call(
        "detail_reconstruct.process",
        json!({"width":width,"height":height,"frames":[]}),
    );
    assert_eq!(empty["isError"], true, "{empty}");

    let short = server.call(
        "detail_reconstruct.process",
        json!({"width":width,"height":height,"frames":[
            to_hex(&copies[0]),
            to_hex(&copies[0][..copies[0].len() - 1])
        ]}),
    );
    assert_eq!(short["isError"], true, "{short}");
}
