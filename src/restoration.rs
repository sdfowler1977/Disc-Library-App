//! Shared video settings, filter calibration and H.264 rate control.
use crate::disc::{Io, R};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    fs,
    path::Path,
    process::{Command, Stdio},
};
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Quality {
    pub rate_id: usize,
    pub texture_id: usize,
}
pub const RATES: [&str; 3] = ["normal", "high", "maximum"];
pub const TEXTURES: [&str; 3] = ["off", "balanced", "grain"];
pub const RATE_LABELS: [&str; 3] = ["Default", "High", "Maximum"];
pub const TEXTURE_LABELS: [&str; 3] = ["Off", "Balanced", "Grainy film"];
impl Quality {
    pub fn parse(rate: &str, texture: &str) -> R<Self> {
        let r = RATES
            .iter()
            .position(|&x| x == rate)
            .ok_or("Use normal, high or maximum for bitrate")?;
        let t = TEXTURES
            .iter()
            .position(|&x| x == texture)
            .ok_or("Use off, balanced or grain for cleanup")?;
        Ok(Self {
            rate_id: r,
            texture_id: t,
        })
    }
    pub fn rate(self) -> &'static str {
        RATES[self.rate_id]
    }
    pub fn texture(self) -> &'static str {
        TEXTURES[self.texture_id]
    }
    pub fn cleanup(self) -> bool {
        self.texture_id != 0
    }
    pub fn grain(self) -> bool {
        self.texture_id == 2
    }
    pub fn kbps(self, h: u32, queen: bool) -> u32 {
        let rates = if h > 1080 {
            [32000, 45000, 60000]
        } else if queen {
            [5900, 12000, 20000]
        } else if h > 720 {
            [10000, 14000, 20000]
        } else {
            [5500, 8000, 12000]
        };
        rates[self.rate_id]
    }
    pub fn cli(&mut self, args: &[String]) -> R<()> {
        for pair in args.windows(2) {
            match pair[0].as_str() {
                "--bitrate" => *self = Self::parse(&pair[1], self.texture())?,
                "--cleanup" => *self = Self::parse(self.rate(), &pair[1])?,
                _ => (),
            }
        }
        if args
            .last()
            .is_some_and(|s| matches!(s.as_str(), "--bitrate" | "--cleanup"))
        {
            return Err("Missing quality value".into());
        }
        Ok(())
    }
    pub fn from_job(job: &Path) -> R<(Self, u32)> {
        let p = job.join("quality.txt");
        if !p.exists() {
            return Ok((Self::default(), 1080));
        }
        let data = fs::read_to_string(p).msg()?;
        match data.split_whitespace().collect::<Vec<_>>().as_slice() {
            [r, t, h @ ("1080" | "2160")] => {
                Ok((Self::parse(r, t)?, if *h == "2160" { 2160 } else { 1080 }))
            }
            _ => Err("Invalid job quality".into()),
        }
    }
    // Keep chroma edges aligned. Limit temporal strength on moving textures.
    pub fn prefilter(
        self,
        spatial: f64,
        chroma: f64,
        temporal: f64,
        deband: f64,
        block: usize,
    ) -> String {
        let grain = self.grain();
        let (s, c, t, d) = if grain {
            (
                spatial.clamp(1.8, 2.6),
                chroma.clamp(1.4, 2.4),
                temporal.clamp(2.4, 3.6),
                deband.clamp(0.006, 0.011),
            )
        } else {
            (
                spatial.clamp(0.85, 1.7),
                chroma.clamp(0.9, 1.6),
                temporal.clamp(1.2, 2.5),
                deband.clamp(0.004, 0.009),
            )
        };
        format!(
            "{},hqdn3d={s}:{c}:{t}:{t},deband={d}:{d}:{d}:{d}:8,",
            BLOCKS[block.min(3)]
        )
    }
    pub fn kernel(self) -> &'static str {
        if self.grain() {
            "bicubic:param0=0.333333:param1=0.333333"
        } else {
            "spline"
        }
    }
    // Probe the same resolution and options used by the job. A compiled
    // encoder can be present with no device, driver or free session.
    pub fn select_encoder(
        self,
        exe: &Path,
        hw: bool,
        width: u32,
        height: u32,
        queen: bool,
        fps: &str,
    ) -> Encoder {
        if !hw {
            return Encoder::Cpu;
        }
        let mut options = vec![
            Encoder::NvidiaHq,
            Encoder::Nvidia,
            Encoder::Intel,
            Encoder::Amd,
        ];
        #[cfg(windows)]
        {
            if std::env::var("PROCESSOR_ARCHITEW6432")
                .or_else(|_| std::env::var("PROCESSOR_ARCHITECTURE"))
                .is_ok_and(|a| a.eq_ignore_ascii_case("arm64"))
            {
                options.insert(0, Encoder::Windows);
            } else {
                options.push(Encoder::Windows);
            }
        }
        #[cfg(target_os = "linux")]
        if let Ok(nodes) = fs::read_dir("/dev/dri") {
            let mut nodes: Vec<_> = nodes
                .flatten()
                .filter_map(|e| {
                    e.file_name()
                        .to_str()?
                        .strip_prefix("renderD")?
                        .parse::<u32>()
                        .ok()
                })
                .collect();
            nodes.sort_unstable();
            options.extend(nodes.into_iter().take(8).map(Encoder::Vaapi));
        }
        choose(&options, |option| {
            let mut cmd = command(exe);
            option.input(&mut cmd);
            cmd.args([
                "-f",
                "lavfi",
                "-i",
                &format!("color=s={width}x{height}:r={fps},format=nv12"),
                "-an",
                "-frames:v",
                "4",
                "-vf",
                &format!("null{}", option.upload()),
            ]);
            self.apply_encoder(&mut cmd, option, height, queen);
            cmd.args(["-g", "48", "-f", "null", "-"])
                .stderr(Stdio::null());
            let Ok(mut child) = cmd.spawn() else {
                return false;
            };
            let start = std::time::Instant::now();
            loop {
                match child.try_wait() {
                    Ok(Some(status)) => return status.success(),
                    Ok(None) if start.elapsed().as_secs() < 8 => {
                        std::thread::sleep(std::time::Duration::from_millis(25))
                    }
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return false;
                    }
                }
            }
        })
    }
    pub fn apply_encoder(self, cmd: &mut Command, encoder: Encoder, height: u32, queen: bool) {
        let target = self.kbps(height, queen);
        if encoder != Encoder::Cpu {
            cmd.args(["-c:v", encoder.codec()]);
            match encoder {
                Encoder::NvidiaHq | Encoder::Nvidia => {
                    cmd.args([
                        "-preset",
                        "p5",
                        "-rc",
                        "vbr",
                        "-profile:v",
                        "high",
                        "-maxrate",
                        &format!("{}k", target * 3 / 2),
                        "-bufsize",
                        &format!("{}k", target * 2),
                    ]);
                    if encoder == Encoder::NvidiaHq {
                        cmd.args([
                            "-rc-lookahead",
                            "20",
                            // NVENC advises selecting just one AQ mode.
                            if self.grain() {
                                "-spatial-aq"
                            } else {
                                "-temporal-aq"
                            },
                            "1",
                            "-multipass",
                            "qres",
                        ]);
                    }
                }
                Encoder::Intel => {
                    cmd.args(["-preset", "medium", "-profile:v", "high"]);
                }
                Encoder::Amd => {
                    cmd.args(["-quality", "quality", "-profile:v", "high"]);
                }
                #[cfg(windows)]
                Encoder::Windows => {
                    cmd.args([
                        "-hw_encoding",
                        "1",
                        "-profile:v",
                        "100",
                        "-rate_control",
                        "u_vbr",
                    ]);
                    if queen {
                        cmd.args(["-level:v", if height > 1080 { "51" } else { "41" }]);
                    }
                }
                #[cfg(target_os = "linux")]
                Encoder::Vaapi(_) => {
                    cmd.args(["-profile:v", "high"]);
                }
                Encoder::Cpu => unreachable!(),
            }
        } else {
            cmd.args([
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            ]);
            if queen && self.rate_id == 0 && height == 1080 {
                cmd.args(["-crf", "17"]);
                return;
            }
            cmd.args([
                "-maxrate",
                &format!("{}k", target * 3 / 2),
                "-bufsize",
                &format!("{}k", target * 2),
            ]);
        }
        cmd.args(["-b:v", &format!("{target}k")]);
    }
}
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Encoder {
    Cpu,
    NvidiaHq,
    Nvidia,
    Intel,
    Amd,
    #[cfg(windows)]
    Windows,
    #[cfg(target_os = "linux")]
    Vaapi(u32),
}
impl Encoder {
    pub fn codec(self) -> &'static str {
        match self {
            Self::Cpu => "libx264",
            Self::NvidiaHq | Self::Nvidia => "h264_nvenc",
            Self::Intel => "h264_qsv",
            Self::Amd => "h264_amf",
            #[cfg(windows)]
            Self::Windows => "h264_mf",
            #[cfg(target_os = "linux")]
            Self::Vaapi(_) => "h264_vaapi",
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::NvidiaHq => "NVENC HQ",
            Self::Nvidia => "NVENC",
            Self::Intel => "Quick Sync",
            Self::Amd => "AMD AMF",
            #[cfg(windows)]
            Self::Windows => "Media Foundation",
            #[cfg(target_os = "linux")]
            Self::Vaapi(_) => "VA-API",
        }
    }
    pub fn input(self, _cmd: &mut Command) {
        #[cfg(target_os = "linux")]
        if let Self::Vaapi(n) = self {
            _cmd.args(["-vaapi_device", &format!("/dev/dri/renderD{n}")]);
        }
    }
    pub fn upload(self) -> &'static str {
        #[cfg(target_os = "linux")]
        if matches!(self, Self::Vaapi(_)) {
            return ",hwupload";
        }
        ""
    }
}
fn choose(options: &[Encoder], mut works: impl FnMut(Encoder) -> bool) -> Encoder {
    options
        .iter()
        .copied()
        .find(|&e| works(e))
        .unwrap_or(Encoder::Cpu)
}
#[test]
fn hardware_selection_requires_a_successful_probe() {
    use Encoder::*;
    let all = [NvidiaHq, Nvidia, Intel, Amd];
    assert_eq!(choose(&all, |_| false), Cpu);
    for (i, &expected) in all.iter().enumerate() {
        let mut tried = Vec::new();
        assert_eq!(
            choose(&all, |e| {
                tried.push(e);
                e == expected
            }),
            expected
        );
        assert_eq!(&tried[..], &all[..=i]);
    }
    let mut cmd = Command::new("ffmpeg");
    Quality::default().apply_encoder(&mut cmd, NvidiaHq, 1080, true);
    assert!(!cmd.get_args().any(|v| v == "-spatial-aq"));
    let mut grain = Command::new("ffmpeg");
    Quality::parse("maximum", "grain")
        .unwrap()
        .apply_encoder(&mut grain, NvidiaHq, 2160, true);
    assert!(grain.get_args().any(|v| v == "-spatial-aq"));
    assert!(!grain.get_args().any(|v| v == "-temporal-aq"));
    for arg in ["h264_nvenc", "-rc-lookahead", "-temporal-aq"] {
        assert!(cmd.get_args().any(|v| v == arg));
    }
    assert_eq!(
        Quality::default().select_encoder(Path::new("unused"), false, 1920, 1080, true, "25"),
        Cpu
    );
}
const BLOCKS: [&str; 4] = [
    "null",
    "deblock=filter=weak:block=8:alpha=0.025:beta=0.008:gamma=0.008:delta=0.008",
    "deblock=filter=weak:block=8:alpha=0.035:beta=0.012:gamma=0.012:delta=0.012",
    "deblock=filter=weak:block=8:alpha=0.065:beta=0.038:gamma=0.038:delta=0.038",
];
// Estimate excess steps at DVD block boundaries relative to interior pixels.
// Score horizontal and vertical edges separately and penalize smoothing the
// grid more than the rest of the picture. One decision per film avoids pumping.
pub(crate) fn pick_block(samples: &[u8]) -> usize {
    const W: usize = 320;
    const H: usize = 240;
    let mut sums = [[[0u64; 2]; 2]; 4];
    for frame in samples.chunks_exact(W * H * 4) {
        for (n, s) in sums.iter_mut().enumerate() {
            for y in 8..H - 8 {
                for x in 8..W - 8 {
                    let i = y * 4 * W + n * W + x;
                    for (axis, offset, p) in [(0, 1, x), (1, W * 4, y)] {
                        if p % 4 == 0 {
                            s[axis][(p / 4) % 2] +=
                                frame[i].abs_diff(frame[i - offset]).min(15) as u64;
                        }
                    }
                }
            }
        }
    }
    let mut best = 0;
    let mut cost = f64::INFINITY;
    for (i, axes) in sums.iter().enumerate() {
        let score = axes
            .iter()
            .map(|[a, b]| ((*a as f64 - *b as f64) / (*b as f64 + 1000.)).abs())
            .sum::<f64>()
            + i as f64 * 0.018;
        if score < cost {
            best = i;
            cost = score
        }
    }
    best
}
pub fn calibrate(exe: &Path, src: &Path, step: usize) -> R<usize> {
    calibrate_at(exe, src, step, 0, 16)
}
pub fn calibrate_at(exe: &Path, src: &Path, step: usize, offset: u64, frames: usize) -> R<usize> {
    let mut graph=format!("select=not(mod(n\\,{step})),crop=320:240:trunc((iw-320)/16)*8:trunc((ih-240)/16)*8,format=yuv420p,split=4[a][b][c][d];");
    for (n, id) in ["a", "b", "c", "d"].iter().enumerate() {
        graph += &format!("[{id}]{}[f{n}];", BLOCKS[n]);
    }
    graph += "[f0][f1][f2][f3]hstack=inputs=4,format=yuv420p,extractplanes=y";
    let mut c = if offset == 0 {
        command(exe)
    } else {
        let mut p = Command::new(exe);
        #[cfg(windows)]
        p.creation_flags(0x08000000);
        p.args([
            "-nostdin",
            "-v",
            "error",
            "-nostats",
            "-skip_initial_bytes",
            &offset.to_string(),
            "-f",
            "mpeg",
        ]);
        p
    };
    let sample = c
        .args(["-protocol_whitelist", "file,pipe", "-i"])
        .arg(src)
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            &graph,
            "-frames:v",
            &frames.to_string(),
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-",
        ])
        .stdout(Stdio::piped())
        .output()
        .msg()?;
    if !sample.status.success() || sample.stdout.len() < 320 * 240 * 4 {
        return Err("No frames available to check for blocking".into());
    }
    Ok(pick_block(&sample.stdout))
}
pub(crate) fn command(exe: &Path) -> Command {
    let mut p = Command::new(exe);
    #[cfg(windows)]
    p.creation_flags(0x08000000);
    p.stdin(Stdio::null())
        .stdout(Stdio::null())
        .args(["-nostdin", "-nostats", "-v", "error", "-xerror", "-y"]);
    p
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn settings_are_opt_in() {
        let q = Quality::default();
        assert!(!q.cleanup());
        assert_eq!(
            (
                q.kbps(480, false),
                q.kbps(1080, false),
                q.kbps(1080, true),
                q.kbps(2160, false)
            ),
            (5500, 10000, 5900, 32000)
        );
        assert_eq!(
            Quality::parse("maximum", "grain").unwrap().kbps(2160, true),
            60000
        );
        assert!(Quality::parse("ultra", "grain").is_err());
    }
    #[test]
    fn calibration_chooses_even_texture() {
        let mut frame = vec![100u8; 320 * 240 * 4];
        assert_eq!(pick_block(&frame), 0);
        for y in 0..240 {
            for x in 0..320 {
                for (i, step) in [12, 6, 0, 3].iter().enumerate() {
                    frame[y * 1280 + i * 320 + x] =
                        100 + if (x / 8 + y / 8) % 2 == 1 { *step } else { 0 };
                }
            }
        }
        assert_eq!(pick_block(&frame), 2);
    }
}
