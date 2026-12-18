//! Quality and restoration choices are independent. Do all cleanup on the
//! source pixel grid, before resizing, with the same settings across a shot.
use crate::{
    disc::{Io, R},
    media,
    queue::Config,
};
use std::{
    fs,
    path::Path,
    process::Command,
    time::Duration,
};
pub use crate::restoration::*;
pub(crate) fn run(
    cmd: &mut Command,
    log: &Path,
    progress: &Path,
    secs: f32,
    mut update: impl FnMut(f32) -> R<()>,
) -> R<()> {
    let mut proc = cmd.stderr(fs::File::create(log).msg()?).spawn().msg()?;
    loop {
        if let Some(exit) = proc.try_wait().msg()? {
            if !exit.success() {
                return Err(fs::read_to_string(log)
                    .unwrap_or_default()
                    .lines()
                    .next()
                    .unwrap_or("Video processing failed")
                    .chars()
                    .take(180)
                    .collect());
            }
            break;
        }
        let t = fs::read_to_string(progress)
            .unwrap_or_default()
            .lines()
            .rev()
            .find_map(|l| l.strip_prefix("out_time_us="))
            .and_then(|x| x.parse::<f32>().ok())
            .unwrap_or(0.);
        if let Err(e) = update((t / 1e6 / secs.max(0.01)).clamp(0., 1.)) {
            let _ = proc.kill();
            let _ = proc.wait();
            return Err(e);
        }
        std::thread::sleep(Duration::from_millis(190));
    }
    Ok(())
}
pub(crate) fn count(progress: &Path) -> R<u64> {
    let s = fs::read_to_string(progress).msg()?;
    if !s.trim_end().ends_with("progress=end") {
        return Err("Incomplete media pass".into());
    }
    s.lines()
        .rev()
        .find_map(|l| l.strip_prefix("frame="))
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .ok_or("No video frames".into())
}
pub fn encode(
    exe: &Path,
    input: &Path,
    out: &Path,
    info: &media::Info,
    cfg: &Config,
    hw: bool,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let q = cfg.quality;
    let (w, h) = media::target(info, cfg.height)?;
    let secs = info.ticks as f32 / 1e7;
    let log = out.with_extension("log");
    let p = out.with_extension("progress");
    let check = out.with_extension("decode");
    let mut vf = String::from("bwdif=mode=send_frame:parity=auto:deint=interlaced,");
    let block = if q.cleanup() && info.size.0 >= 320 && info.size.1 >= 240 {
        calibrate(exe, input, 24)?
    } else {
        0
    };
    if q.cleanup(){vf += &q.prefilter(1.25, 1.1, 1.8, 0.007, block);}
    // No sharpening of noisy film, even when Adaptive is selected. With
    // balanced cleanup constrain local contrast adjustments to luma.
    if cfg.detail && !q.grain() {
        vf += "cas=strength=0.12:planes=1,"
    }
    let matrix = if info.size.1 <= 576 { "bt601" } else { "bt709" };
    vf += &format!(
        "scale={w}:{h}:flags={}:in_color_matrix={matrix}:out_color_matrix=bt709",
        q.kernel()
    );
    if cfg.height != 0 {
        vf += ",setsar=1"
    }
    let encoder=q.select_encoder(exe,hw,w,h,false,"30");
    vf += if encoder!=Encoder::Cpu {
        ",format=nv12"
    } else {
        ",format=yuv420p"
    };
    vf+=encoder.upload();
    let mut cmd = command(exe);
    encoder.input(&mut cmd);
    cmd.arg("-progress").arg(&p).arg("-i").arg(input).args([
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-vf",
        &vf,
        "-fps_mode",
        "passthrough",
    ]);
    q.apply_encoder(&mut cmd, encoder, h, false);
    cmd.args([
        "-g",
        "48",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-b:a",
        "224k",
        "-movflags",
        "+faststart+write_colr",
    ])
    .arg(out);
    run(&mut cmd, &log, &p, secs, |x| progress(x * 0.85))?;
    let frames = count(&p)?;
    let result = media::probe(out)?;
    if result.size != (w, h)
        || result.ticks.abs_diff(info.ticks) > 15_000_000
        || result.video != 0x34363248
        || result.audio != 0x1610
    {
        return Err("Check video dimensions, tracks or runtime".into());
    }
    let mut decode = command(exe);
    decode
        .arg("-progress")
        .arg(&check)
        .arg("-i")
        .arg(out)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "null",
            "-",
        ]);
    run(&mut decode, &log, &check, secs, |x| {
        progress(0.85 + 0.15 * x)
    })?;
    if count(&check)? != frames {
        return Err("Encoded and decoded picture counts differ".into());
    }
    for f in [log, p, check] {
        let _ = fs::remove_file(f);
    }
    Ok(format!(
        "{w} × {h}  ·  {}  ·  {} Mbps target  ·  Checked {frames} frames  ·  {}",
        TEXTURE_LABELS[q.texture_id],
        q.kbps(h, false) as f32 / 1000.,encoder.name()
    ))
}

