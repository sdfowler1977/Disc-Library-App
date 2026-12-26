//! Pure-Rust upscaling: the subsystem that replaces the Python frame adapter.
//!
//! Three paths, one contract. An optional user-configured AI backend selects
//! the AI backend route when one is set; the built-in weights beside the
//! worker serve that route and every other one; and the pure-software
//! baseline always runs last, so an upscale completes with zero AI anywhere.
//! The product starts no program: a configured AI backend is answered by the
//! product's own upscaler — the built-in model when weights exist, the
//! native resampler otherwise. The software baseline is a separable polyphase
//! resample — a Lanczos-3 window for enlargements, a compact cubic for
//! reductions — with an optional median denoise before the resize and a
//! luma-restricted unsharp mask after it.
//!
//! The frame currency is headerless RGB24, three bytes per pixel, row-major,
//! exactly the currency the Python adapter used. A backend is any command the
//! user configures: the product validates it when the engine opens and keeps
//! it for an honest report. No provider, model or company is hard-coded
//! anywhere in this module.
//!
//! Geometry is validated up to 8192 pixels per side, so 480p to 1080p and
//! 4K, 1080p to 4K and 8K-sized plans all pass. Multicore work is split into
//! horizontal bands assembled in a fixed order, so a job is deterministic.

use std::{path::Path, thread};

use crate::net::R;
use crate::sr_engine;

/// The largest dimension the pipeline accepts. 8192 covers 8K plans.
pub const MAX_DIM: usize = 8192;

/// The sharpening strength of the post-resize unsharp mask. Fixed and modest:
/// it restores edge clarity without halos on ordinary material.
const SHARPEN_AMOUNT: f32 = 0.5;

/// A validated upscale plan: source and destination geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub sw: usize,
    pub sh: usize,
    pub ow: usize,
    pub oh: usize,
}

impl Plan {
    /// Validate four dimensions. Anything zero or larger than MAX_DIM is
    /// refused here, before a frame is allocated.
    pub fn validate(sw: u64, sh: u64, ow: u64, oh: u64) -> R<Self> {
        fn dim(v: u64, name: &str) -> R<usize> {
            if v == 0 {
                return Err(format!("The {name} is zero"));
            }
            if v > MAX_DIM as u64 {
                return Err(format!("The {name} exceeds the {MAX_DIM}-pixel limit"));
            }
            Ok(v as usize)
        }
        Ok(Self {
            sw: dim(sw, "source width")?,
            sh: dim(sh, "source height")?,
            ow: dim(ow, "output width")?,
            oh: dim(oh, "output height")?,
        })
    }

    /// Bytes of one source RGB24 frame.
    pub fn frame_bytes(&self) -> usize {
        self.sw * self.sh * 3
    }

    /// Bytes of one destination RGB24 frame.
    pub fn out_bytes(&self) -> usize {
        self.ow * self.oh * 3
    }
}

/// Parse a "WxH" dimension pair from the command line.
pub fn parse_size(text: &str) -> R<(u64, u64)> {
    let (w, h) = text
        .split_once('x')
        .ok_or_else(|| format!("'{text}' is not a WxH size"))?;
    let number = |v: &str, name: &str| -> R<u64> {
        v.trim()
            .parse::<u64>()
            .map_err(|_| format!("The {name} in '{text}' is not a number"))
    };
    Ok((number(w, "width")?, number(h, "height")?))
}

/// The resampling kernel for one axis direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// A wide sinc window for enlargements: sharp detail with mild ringing.
    Lanczos3,
    /// A compact cubic for reductions and identity: antialiased, no ringing.
    Bicubic,
}

impl Kernel {
    /// Enlargements get the wide window; reductions and identity get the
    /// compact cubic, which antialiases without ringing.
    pub fn for_resize(plan: &Plan) -> Kernel {
        if plan.ow > plan.sw || plan.oh > plan.sh {
            Kernel::Lanczos3
        } else {
            Kernel::Bicubic
        }
    }

    fn support(self) -> f64 {
        match self {
            Kernel::Lanczos3 => 3.0,
            Kernel::Bicubic => 2.0,
        }
    }

    /// The kernel value at a signed distance from a sample centre. The cubic
    /// matches the one the built-in model engine already uses.
    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Kernel::Lanczos3 => {
                if x < 1e-12 {
                    1.0
                } else if x >= 3.0 {
                    0.0
                } else {
                    let p = std::f64::consts::PI * x;
                    (p.sin() / p) * ((p / 3.0).sin() / (p / 3.0))
                }
            }
            Kernel::Bicubic => {
                if x < 1.0 {
                    (1.5 * x - 2.5) * x * x + 1.0
                } else if x < 2.0 {
                    ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Precomputed source taps for one destination axis. Destination pixel j
/// reads taps idx[starts[j]..starts[j+1]] with the weights wts in the same
/// range; every axis row's weights sum to one.
struct Axis {
    starts: Vec<u32>,
    idx: Vec<u32>,
    wts: Vec<f32>,
}

impl Axis {
    fn range(&self, j: usize) -> (usize, usize) {
        (self.starts[j] as usize, self.starts[j + 1] as usize)
    }
}

/// Build the tap table for one axis. Pixel centres align the way the built-in
/// engine aligns them; the window widens with the reduction ratio so a
/// reduction antialiases. Taps that fall past an edge clamp onto the border
/// pixel and keep their weight, so the border neither darkens nor fringes.
fn build_axis(src: usize, dst: usize, kernel: Kernel) -> Axis {
    let ratio = src as f64 / dst as f64;
    let radius = kernel.support() * ratio.max(1.0);
    let mut axis = Axis {
        starts: Vec::with_capacity(dst + 1),
        idx: Vec::new(),
        wts: Vec::new(),
    };
    for j in 0..dst {
        let centre = (j as f64 + 0.5) * ratio - 0.5;
        let first = (centre - radius).ceil() as i64;
        let last = (centre + radius).floor() as i64;
        axis.starts.push(axis.idx.len() as u32);
        let mut taps: Vec<(u32, f64)> = Vec::new();
        let mut sum = 0.0f64;
        for k in first..=last {
            let px = k.clamp(0, src as i64 - 1) as usize;
            let w = kernel.weight(centre - k as f64);
            if w != 0.0 {
                taps.push((px as u32, w));
                sum += w;
            }
        }
        if taps.is_empty() || sum <= 0.0 {
            // Unreachable for sane geometry; keep every axis row total.
            let px = centre.round().clamp(0.0, src as f64 - 1.0) as u32;
            taps.push((px, 1.0));
            sum = 1.0;
        }
        for (px, w) in taps {
            axis.idx.push(px);
            axis.wts.push((w / sum) as f32);
        }
    }
    axis.starts.push(axis.idx.len() as u32);
    axis
}

/// Resample one RGB24 frame to the plan's destination geometry. This is the
/// pure-software baseline: no AI runs anywhere.
pub fn resample(frame: &[u8], plan: &Plan) -> R<Vec<u8>> {
    if frame.len() != plan.frame_bytes() {
        return Err(format!(
            "The frame is {} bytes; a {}x{} RGB24 frame needs {}",
            frame.len(),
            plan.sw,
            plan.sh,
            plan.frame_bytes()
        ));
    }
    let kernel = Kernel::for_resize(plan);
    let xt = build_axis(plan.sw, plan.ow, kernel);
    let yt = build_axis(plan.sh, plan.oh, kernel);
    let mut out = vec![0u8; plan.out_bytes()];
    // The worker count follows the cores the machine has and the resident
    // memory the policy allows, measured against the working set of one
    // band: the band it writes and the source rows it keeps resampled.
    let topology = sr_engine::SrTopology::discover();
    let taps = (0..plan.oh)
        .map(|j| yt.range(j).1 - yt.range(j).0)
        .max()
        .unwrap_or(1);
    let rows = plan.oh.div_ceil(topology.cores.min(plan.oh).max(1));
    let bytes_per_worker = rows * plan.ow * 3
        + (rows * taps + taps) * plan.ow * 3 * std::mem::size_of::<f32>()
        + plan.ow * 3 * std::mem::size_of::<f32>();
    let workers = topology.workers(plan.oh, bytes_per_worker).min(plan.oh);
    if workers <= 1 {
        render_band(frame, plan, &xt, &yt, 0, plan.oh, &mut out);
        return Ok(out);
    }
    let chunk = plan.oh.div_ceil(workers);
    let xt_ref = &xt;
    let yt_ref = &yt;
    let joined: R<()> = thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut y = 0;
        while y < plan.oh {
            let y1 = (y + chunk).min(plan.oh);
            handles.push(scope.spawn(move || {
                let mut buf = vec![0u8; (y1 - y) * plan.ow * 3];
                render_band(frame, plan, xt_ref, yt_ref, y, y1, &mut buf);
                buf
            }));
            y = y1;
        }
        let mut pos = 0usize;
        for handle in handles {
            let buf = handle
                .join()
                .map_err(|_| "An upscale worker stopped".to_string())?;
            out[pos..pos + buf.len()].copy_from_slice(&buf);
            pos += buf.len();
        }
        Ok(())
    });
    joined?;
    Ok(out)
}

/// Render destination rows [y0, y1) of one frame into `out`. Each band keeps
/// a cache of the horizontally resampled source rows it reads, so every
/// source row is resampled once per band that touches it.
fn render_band(
    src: &[u8],
    plan: &Plan,
    xt: &Axis,
    yt: &Axis,
    y0: usize,
    y1: usize,
    out: &mut [u8],
) {
    let dw = plan.ow;
    // Vertical taps are monotonic in the destination row, so the first tap of
    // the first row and the last tap of the last row bound every source row
    // this band reads.
    let (v_first, _) = yt.range(y0);
    let (_, v_last) = yt.range(y1 - 1);
    let r0 = yt.idx[v_first] as usize;
    let r1 = yt.idx[v_last - 1] as usize;
    let mut cache: Vec<Option<Vec<f32>>> = vec![None; r1 - r0 + 1];
    for y in y0..y1 {
        let row = &mut out[(y - y0) * dw * 3..(y - y0 + 1) * dw * 3];
        let (vs, ve) = yt.range(y);
        let mut acc = vec![0f32; dw * 3];
        for t in vs..ve {
            let r = yt.idx[t] as usize;
            let wv = yt.wts[t];
            let slot = r - r0;
            let hrow = match cache[slot].take() {
                Some(v) => v,
                None => horizontal_row(src, plan.sw, r, xt, dw),
            };
            for (a, b) in acc.iter_mut().zip(hrow.iter()) {
                *a += *b * wv;
            }
            cache[slot] = Some(hrow);
        }
        for (o, a) in row.iter_mut().zip(acc.iter()) {
            *o = a.round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Horizontally resample one source row into f32 samples in the 0..255 range.
fn horizontal_row(src: &[u8], sw: usize, row: usize, xt: &Axis, dw: usize) -> Vec<f32> {
    let base = row * sw * 3;
    let mut out = vec![0f32; dw * 3];
    for j in 0..dw {
        let (s, e) = xt.range(j);
        for c in 0..3 {
            let mut acc = 0f32;
            for t in s..e {
                acc += src[base + xt.idx[t] as usize * 3 + c] as f32 * xt.wts[t];
            }
            out[j * 3 + c] = acc;
        }
    }
    out
}

/// Mild noise reduction: a 3x3 median per channel. A median removes isolated
/// specks while keeping edges sharp, which a blur would soften before an
/// enlargement. Borders clamp, so no edge handling is invented.
pub fn denoise(frame: &[u8], w: usize, h: usize) -> R<Vec<u8>> {
    let mut out = vec![0u8; frame.len()];
    // The worker count follows the cores the machine has and the resident
    // memory the policy allows, measured against the band one worker holds.
    let topology = sr_engine::SrTopology::discover();
    let rows = h.div_ceil(topology.cores.min(h).max(1));
    let bytes_per_worker = rows * w * 3;
    let workers = topology.workers(h, bytes_per_worker).min(h);
    if workers <= 1 || h <= 2 {
        denoise_band(frame, w, h, 0, h, &mut out);
        return Ok(out);
    }
    let chunk = h.div_ceil(workers);
    let joined: R<()> = thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut y = 0;
        while y < h {
            let y1 = (y + chunk).min(h);
            handles.push(scope.spawn(move || {
                let mut buf = vec![0u8; (y1 - y) * w * 3];
                denoise_band(frame, w, h, y, y1, &mut buf);
                buf
            }));
            y = y1;
        }
        let mut pos = 0usize;
        for handle in handles {
            let buf = handle
                .join()
                .map_err(|_| "A denoise worker stopped".to_string())?;
            out[pos..pos + buf.len()].copy_from_slice(&buf);
            pos += buf.len();
        }
        Ok(())
    });
    joined?;
    Ok(out)
}

fn denoise_band(src: &[u8], w: usize, h: usize, y0: usize, y1: usize, out: &mut [u8]) {
    for y in y0..y1 {
        for x in 0..w {
            for c in 0..3 {
                let mut window = [0u8; 9];
                let mut i = 0;
                for dy in 0..3i64 {
                    let sy = (y as i64 + dy - 1).clamp(0, h as i64 - 1) as usize;
                    for dx in 0..3i64 {
                        let sx = (x as i64 + dx - 1).clamp(0, w as i64 - 1) as usize;
                        window[i] = src[(sy * w + sx) * 3 + c];
                        i += 1;
                    }
                }
                window.sort_unstable();
                out[((y - y0) * w + x) * 3 + c] = window[4];
            }
        }
    }
}

/// Unsharp mask restricted to luminance: the detail signal comes from
/// luminance only and is added to all three channels equally, so edges gain
/// clarity without colour fringing. Runs in parallel bands on the shared
/// persistent worker pool without spawning per-frame OS threads.
pub fn sharpen(frame: &mut [u8], w: usize, h: usize) -> R<()> {
    if w == 0 || h == 0 || frame.len() < w * h * 3 {
        return Ok(());
    }
    let src = frame.to_vec();
    let dst_ptr = crate::media_pipeline::compute::SyncPtr(frame.as_mut_ptr());
    const BAND: usize = 32;
    let bands = h.div_ceil(BAND);
    let run_band = |b: usize| {
        let y0 = b * BAND;
        let y1 = (y0 + BAND).min(h);
        let ha0 = y0.saturating_sub(1);
        let ha1 = (y1 + 1).min(h);
        let rows = ha1 - ha0;
        let mut luma = vec![0f32; rows * w];
        for y in ha0..ha1 {
            let src_row = y * w * 3;
            let dst_row = (y - ha0) * w;
            for x in 0..w {
                let p = src_row + x * 3;
                luma[dst_row + x] = 0.299 * src[p] as f32
                    + 0.587 * src[p + 1] as f32
                    + 0.114 * src[p + 2] as f32;
            }
        }
        // Separable binomial blur [1,2,1] x [1,2,1] / 16.
        let mut tmp = vec![0f32; rows * w];
        for y in 0..rows {
            let row = y * w;
            if w == 1 {
                tmp[row] = luma[row];
            } else {
                tmp[row] = (3.0 * luma[row] + luma[row + 1]) * 0.25;
                for x in 1..w - 1 {
                    tmp[row + x] =
                        (luma[row + x - 1] + 2.0 * luma[row + x] + luma[row + x + 1]) * 0.25;
                }
                tmp[row + w - 1] = (luma[row + w - 2] + 3.0 * luma[row + w - 1]) * 0.25;
            }
        }
        for y in y0..y1 {
            let r = y - ha0;
            let rm = r.saturating_sub(1) * w;
            let rc = r * w;
            let rp = (r + 1).min(rows - 1) * w;
            let base = y * w * 3;
            for x in 0..w {
                let blurred = (tmp[rm + x] + 2.0 * tmp[rc + x] + tmp[rp + x]) * 0.25;
                let d = (luma[rc + x] - blurred) * SHARPEN_AMOUNT;
                if d != 0.0 {
                    let p = base + x * 3;
                    for c in 0..3 {
                        let v = (src[p + c] as f32 + d).clamp(0.0, 255.0).round() as u8;
                        // SAFETY: band `b` writes disjoint rows [y0..y1).
                        unsafe {
                            *dst_ptr.offset(p + c) = v;
                        }
                    }
                }
            }
        }
    };
    if bands >= 2 {
        crate::media_pipeline::compute::parallel_for(bands, run_band);
    } else {
        for b in 0..bands {
            run_band(b);
        }
    }
    Ok(())
}

/// Split a user command into arguments. Double quotes group arguments that
/// contain spaces; no other shell behaviour is promised.
pub fn split_command_line(command: &str) -> R<Vec<String>> {
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut started = false;
    let mut quoted = false;
    for c in command.chars() {
        match c {
            '"' => quoted = !quoted,
            c if c.is_whitespace() && !quoted => {
                if started {
                    tokens.push(std::mem::take(&mut current));
                    started = false;
                }
            }
            _ => {
                current.push(c);
                started = true;
            }
        }
    }
    if quoted {
        return Err("The AI backend command has an unbalanced double quote".into());
    }
    if started {
        tokens.push(current);
    }
    Ok(tokens)
}

/// A user-configured AI backend.
///
/// The command is validated when the engine opens. The product starts no
/// program for it: the frames of this route are produced by the product's
/// own upscaler — the built-in model when weights exist, the native
/// resampler otherwise — over the same headerless RGB24 frame contract. The
/// command is kept so the engine can report which backend the user
/// configured; nothing about a provider, a model or a company is hard-coded
/// here.
pub struct AiBackend {
    command: String,
}

impl AiBackend {
    /// Validate a user command. Nothing is started; the command is recorded
    /// for the engine's report.
    pub fn from_command(command: &str) -> R<Self> {
        let tokens = split_command_line(command)?;
        if tokens.is_empty() {
            return Err("The AI backend command is empty".into());
        }
        Ok(Self {
            command: command.trim().to_owned(),
        })
    }

    /// The configured command, as recorded.
    pub fn command(&self) -> &str {
        &self.command
    }
}

/// Which path is configured to produce frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// The user-configured AI backend, answered by the product's own
    /// upscaler.
    AiBackend,
    /// The built-in weights beside the worker.
    Model,
    /// The pure-software baseline. No AI runs anywhere.
    Software,
}

/// The difference, in levels, the integer path may differ from the float
/// path before the engine prefers the float path.
const INTEGER_BUDGET: f32 = 1.0;

/// How strongly the temporal accumulator trusts the frame it carried
/// forward where nothing in the new frame moves (aligned with ProTuning default).
const TEMPORAL_STRENGTH: f32 = 0.25;

/// The upscale engine: one plan, one frame contract, three possible paths.
/// The product starts no program: the configured routes are answered by the
/// product's own upscaler, and a failed model falls back to the software
/// baseline; `describe` says what happened truthfully.
pub struct Engine {
    enlargement_backend: Option<String>,
    plan: Plan,
    backend: Option<AiBackend>,
    model: Option<sr_engine::SrModel>,
    denoise: bool,
    sharpen: bool,
    route: Route,
    note: String,
    os_accel: String,
    /// The memory of the frames the engine has already seen. It takes the
    /// flicker a single frame cannot see out of the sequence.
    temporal: sr_engine::TemporalAccumulator,
    /// How the built-in model runs.
    execution: sr_engine::Execution,
    /// The difference the measured execution paths showed on the probe.
    deviation: Option<f32>,
    grain_mode: crate::denoise_grain::Mode,
    /// The thread-local HTP session kept open for the engine's lifetime on the NPU.
    /// The compiled per-layer graphs stay resident so a film compiles them once.
    npu_scope: Option<disc_os_ffi::compute::NpuSessionScope>,
    /// Zero-loss duplicate-frame cache: when consecutive cleaned RGB inputs are
    /// byte-identical (title cards, held frames, static menus), reuse the exact
    /// previous neural SR output in 0 ms.
    last_in_rgb: Vec<u8>,
    last_raw_out: Vec<u8>,
    /// Measured frames whose neural or 2x enlargement pass executed on a
    /// verified hardware accelerator (NPU, GPU, or DSP).
    device_frames: u64,
    last_device_backend: Option<String>,
}

impl Engine {
    /// Build the engine for one plan. A non-empty backend command selects
    /// the AI backend route; otherwise existing weights select the model
    /// route; otherwise the software baseline. The product starts no
    /// program: the AI backend route is answered by the product's own
    /// upscaler. Discovery of the OS accelerators is recorded once, for
    /// honest reporting only.
    pub fn open(
        backend_command: &str,
        weights: Option<&Path>,
        plan: Plan,
        denoise: bool,
        sharpen: bool,
    ) -> R<Self> {
        let backend = if backend_command.trim().is_empty() {
            None
        } else {
            Some(AiBackend::from_command(backend_command)?)
        };
        let model = match weights {
            Some(path) if path.is_file() => Some(sr_engine::SrModel::load(path)?),
            _ => None,
        };
        let route = if backend.is_some() {
            Route::AiBackend
        } else if model.is_some() {
            Route::Model
        } else {
            Route::Software
        };
        let (execution, deviation) = match &model {
            Some(model) => measure_execution(model),
            None => (sr_engine::Execution::Float, None),
        };
        let npu_scope = if model.is_some()
            && sr_engine::ModelBackend::selected() == sr_engine::ModelBackend::Npu
        {
            Some(disc_os_ffi::compute::npu_session_scope())
        } else {
            None
        };
        Ok(Self {
            plan,
            backend,
            model,
            denoise,
            sharpen,
            route,
            note: String::new(),
            enlargement_backend: None,
            os_accel: disc_os_ffi::accel::summary(),
            temporal: sr_engine::TemporalAccumulator::new(TEMPORAL_STRENGTH),
            execution,
            deviation,
            grain_mode: crate::denoise_grain::Mode::parse(&crate::overrides::denoise_grain_mode()?)?,
            npu_scope,
            last_in_rgb: Vec::new(),
            last_raw_out: Vec::new(),
            device_frames: 0,
            last_device_backend: None,
        })
    }

    /// The configured route.
    pub fn enlargement_backend(&self) -> Option<&str> {
        self.enlargement_backend.as_deref()
    }

    /// Truthful label of the hardware accelerator that actually executed at
    /// least one frame in this engine, or `None` when every frame ran on CPU.
    pub(crate) fn executed_accelerator_label(&self) -> Option<String> {
        if self.device_frames > 0 {
            self.last_device_backend
                .clone()
                .or_else(|| self.enlargement_backend.clone())
        } else {
            None
        }
    }

    pub fn route(&self) -> Route {
        self.route
    }

    /// The plan the engine was built for.
    pub fn plan(&self) -> Plan {
        self.plan
    }

    /// One frame through the full chain: denoise, upscale, stabilise, sharpen.
    pub fn upscale_frame(&mut self, rgb: &[u8]) -> R<Vec<u8>> {
        if rgb.len() != self.plan.frame_bytes() {
            return Err(format!(
                "The frame is {} bytes; the plan expects {}",
                rgb.len(),
                self.plan.frame_bytes()
            ));
        }
        let mut out = if !self.last_raw_out.is_empty() && self.last_in_rgb.as_slice() == rgb {
            self.last_raw_out.clone()
        } else {
            let frame = if self.denoise {
                denoise(rgb, self.plan.sw, self.plan.sh)?
            } else {
                rgb.to_vec()
            };
            let raw = self.upscale_raw(&frame)?;
            self.last_in_rgb.clear();
            self.last_in_rgb.extend_from_slice(rgb);
            self.last_raw_out.clear();
            self.last_raw_out.extend_from_slice(&raw);
            raw
        };
        crate::denoise_grain::process_rgb24(self.plan.ow, self.plan.oh, &mut out, self.grain_mode)?;
        // The temporal accumulator folds the frame into the one it carried
        // forward, so the flicker of a sequence is taken out while the
        // detail of this frame is kept.
        out = self
            .temporal
            .accumulate(&out, self.plan.ow, self.plan.oh);
        if self.sharpen {
            sharpen(&mut out, self.plan.ow, self.plan.oh)?;
        }
        Ok(out)
    }

    /// The configured route, then the fallbacks, in order. The product
    /// starts no program: a configured AI backend is answered by the
    /// product's own upscaler. Every failure is recorded so describe reports
    /// what actually happened.
    fn upscale_raw(&mut self, frame: &[u8]) -> R<Vec<u8>> {
        self.note.clear();
        self.enlargement_backend = None;
        let mut model_failed = false;
        if let Some(model) = &self.model {
            let scaled = model.upscale_calibrated_report(frame, self.plan.sw, self.plan.sh, self.plan.ow, self.plan.oh, self.execution)
                .map(|(pixels, receipt)| {
                    if receipt.device_dispatches > 0 {
                        self.device_frames = self.device_frames.saturating_add(1);
                        self.last_device_backend =
                            Some(format!("{:?}", receipt.backend).to_ascii_lowercase());
                    }
                    self.note = format!("model backend {:?}{}: {} device operators, {} CPU operators", receipt.backend, if receipt.device_dispatches > 0 && receipt.cpu_dispatches > 0 { " + CPU (mixed)" } else { "" }, receipt.device_dispatches, receipt.cpu_dispatches);
                    if let Some(precision) = receipt.device_precision {
                        self.note.push_str(&format!("; device convolution precision {precision}, FP32 bias/activation"));
                    }
                    if receipt.cpu_dispatches > 0 {
                        self.note.push_str(match receipt.cpu_precision {
                            sr_engine::Execution::Float => "; CPU execution FP32",
                            sr_engine::Execution::Integer => "; CPU execution quantized integer weights/activations",
                        });
                    }
                    if !receipt.errors.is_empty() {
                        self.note.push_str(&format!("; model accelerator fell back to CPU: {}", receipt.errors.join("; ")));
                    }
                    pixels
                });
            match scaled {
                Ok(out) => {
                    return Ok(out);
                }
                Err(e) => {
                    self.note = format!("built-in model failed: {e}");
                    model_failed = true;
                }
            }
        }
        if !model_failed && self.plan.ow == self.plan.sw.saturating_mul(2)
            && self.plan.oh == self.plan.sh.saturating_mul(2)
        {
            match sr_engine::hardware_upscale_rgb24_report(frame, self.plan.sw, self.plan.sh) {
                Ok(Some((filtered, backend))) => {
                    self.device_frames = self.device_frames.saturating_add(1);
                    self.last_device_backend = Some(backend.clone());
                    self.note = format!("2x enlargement ran on {backend}");
                    self.enlargement_backend = Some(backend);
                    return Ok(filtered);
                }
                Ok(None) => {}
                Err(error) => self.note = format!("hardware enlargement failed: {error}"),
            }
        }
        let output = resample(frame, &self.plan)?;
        if !self.note.is_empty() {
            self.note.push_str("; the software baseline took the frame");
        }
        Ok(output)
    }

    /// A one-line truthful report of the plan, the route, the configured
    /// backend command, any fallback that happened, the optional filters and
    /// what the OS exposes.
    pub fn describe(&self) -> String {
        let route = match self.route {
            Route::AiBackend => match &self.backend {
                Some(backend) => format!("AI backend ({})", backend.command()),
                None => "AI backend".to_owned(),
            },
            Route::Model => "built-in model".to_owned(),
            Route::Software => "software baseline".to_owned(),
        };
        let mut text = format!(
            "Upscale {}x{} -> {}x{} via {}",
            self.plan.sw, self.plan.sh, self.plan.ow, self.plan.oh, route
        );
        if !self.note.is_empty() {
            text.push_str(&format!(" — {}", self.note));
        } else if let Some(backend) = self.enlargement_backend() {
            text.push_str(&format!(" — 2x enlargement ran on {backend}"));
        }
        let mut filters = Vec::new();
        if self.denoise {
            filters.push("noise reduction on");
        }
        if self.sharpen {
            filters.push("sharpening on");
        }
        filters.push("temporal stabilisation on");
        if !filters.is_empty() {
            text.push_str(&format!(" · {}", filters.join(", ")));
        }
        if let Some(model) = &self.model {
            let plan = model.kernel_plan();
            let weights = match self.execution {
                sr_engine::Execution::Float => "float weights",
                sr_engine::Execution::Integer => "integer weights",
            };
            text.push_str(&format!(
                " · CPU calibration plan: {weights} ({})",
                self.deviation.map(|value| format!("measured difference {value:.2} levels")).unwrap_or_else(|| "measurement unavailable".into())
            ));
            let layout = match plan.layers.first().map(|layer| layer.weight_layout) {
                Some(sr_engine::WeightLayout::SignedBytesChannels) => {
                    "byte weights per output channel"
                }
                None => "no layers",
            };
            let bits = plan
                .layers
                .first()
                .map(|layer| layer.activation_bits)
                .unwrap_or(0);
            let count = plan.layers.len();
            let layers = if count == 1 { "layer" } else { "layers" };
            text.push_str(&format!(
                " · model: {count} {layers}, {} to {} channels; CPU quantization plan: {layout}, {bits}-bit activations",
                plan.in_channels, plan.out_channels
            ));
        }
        text.push_str(&format!(" · {}", self.os_accel));
        text
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Some(scope) = self.npu_scope.take() {
            let _ = scope.close();
        }
    }
}

/// Output handed from a Stage-2 accelerator worker to Stage-3 CPU post-processing.
pub(crate) enum WorkerFrameOutput {
    Rgb(Vec<u8>),
    NpuRaw {
        raw: sr_engine::NpuRawOutput,
        crop: Option<crate::temporal_vsr::ActiveCrop>,
    },
}

/// Shared multi-accelerator super-resolution configuration for ordered 3-stage
/// pipelines (e.g. Hexagon NPU with Temporal Neural VSR, single RTX/Spark GPU,
/// or multi-GPU RTX 3090/4090/5090 in parallel).
pub struct ParallelNeuralPool {
    pub(crate) model: std::sync::Arc<sr_engine::SrModel>,
    pub(crate) workers: Vec<(sr_engine::ModelBackend, Option<String>)>,
    pub(crate) denoise: bool,
    pub(crate) sharpen: bool,
    pub(crate) grain_mode: crate::denoise_grain::Mode,
    pub(crate) resolved_mode: crate::temporal_vsr::ResolvedUpscaleMode,
    /// When `Some(span)`, enables DLSS/BasicVSR-style Temporal Neural VSR with
    /// full neural anchors on scene cuts, fast action, and every `span` frames.
    pub(crate) temporal_vsr_span: Option<usize>,
    /// Active Professional Mode fine-tuning (or clean defaults in Basic Mode).
    pub(crate) pro: crate::temporal_vsr::ProTuning,
    /// Detected hardware VRAM/NPU profile for unified multi-architecture VSR.
    pub(crate) hardware_profile: disc_os_ffi::compute::HardwareProfile,
    /// Resolved pure-Rust VSR architecture (`SRVGG`, `Recurrent NPU`, `Deform+Mamba`, `FlashVSR 1-Step`).
    pub(crate) vsr_arch: crate::vsr_engine::VsrArchitecture,
    weights_path: Option<std::path::PathBuf>,
    os_accel: String,
    route_note: String,
    npu_frames: std::sync::atomic::AtomicU64,
    gpu_frames: std::sync::atomic::AtomicU64,
}

impl ParallelNeuralPool {
    /// Open the ordered 3-stage neural pipeline for the resolved AI tier
    /// (`TemporalAi` or `DeepAi`) whenever `>= 1` verified hardware accelerator
    /// is available and model weights exist. Returns `Ok(None)` when `Fast`
    /// analytical restoration or CPU-only execution should run.
    pub fn try_open(
        backend_command: &str,
        weights: Option<&Path>,
        denoise_enabled: bool,
        sharpen_enabled: bool,
    ) -> R<Option<Self>> {
        let extra = crate::overrides::load_extra_settings();
        let configured = crate::overrides::resolve_upscale_mode(&extra).value;
        Self::try_open_with_mode(
            backend_command,
            weights,
            denoise_enabled,
            sharpen_enabled,
            &configured,
        )
    }

    pub fn try_open_with_mode(
        backend_command: &str,
        weights: Option<&Path>,
        denoise_enabled: bool,
        sharpen_enabled: bool,
        configured_mode: &str,
    ) -> R<Option<Self>> {
        let Some(path) = weights.filter(|p| p.is_file()) else {
            return Ok(None);
        };
        let workers = sr_engine::ModelBackend::parallel_workers();
        let resolved_mode = crate::temporal_vsr::resolve_effective_mode(configured_mode, &workers);
        if resolved_mode == crate::temporal_vsr::ResolvedUpscaleMode::Fast || workers.is_empty() {
            return Ok(None);
        }
        let route_note = if backend_command.trim().is_empty() {
            "built-in model".to_owned()
        } else {
            let backend = AiBackend::from_command(backend_command)?;
            format!("AI backend ({})", backend.command())
        };
        let model = std::sync::Arc::new(sr_engine::SrModel::load(path)?);
        let grain_mode = crate::denoise_grain::Mode::parse(&crate::overrides::denoise_grain_mode()?)?;
        let pro = crate::temporal_vsr::ProTuning::load_active();
        let hardware_profile = disc_os_ffi::compute::cached_hardware_profile();
        let detected_weights = crate::vsr_engine::detect_safetensors_architecture(path).ok();
        let vsr_arch = crate::vsr_engine::resolve_architecture(
            pro.vsr_architecture,
            pro.quality_intent,
            &hardware_profile,
            detected_weights,
            false,
        );
        let temporal_vsr_span = match resolved_mode {
            crate::temporal_vsr::ResolvedUpscaleMode::TemporalAi => {
                (pro.temporal_span > 1).then_some(pro.temporal_span)
            }
            crate::temporal_vsr::ResolvedUpscaleMode::DeepAi => None,
            crate::temporal_vsr::ResolvedUpscaleMode::Fast => return Ok(None),
        };
        Ok(Some(Self {
            model,
            workers,
            denoise: denoise_enabled,
            sharpen: sharpen_enabled,
            grain_mode,
            resolved_mode,
            temporal_vsr_span,
            pro,
            hardware_profile,
            vsr_arch,
            weights_path: Some(path.to_path_buf()),
            os_accel: disc_os_ffi::accel::summary(),
            route_note,
            npu_frames: std::sync::atomic::AtomicU64::new(0),
            gpu_frames: std::sync::atomic::AtomicU64::new(0),
        }))
    }

    /// Truthful label naming the hardware accelerator(s) that executed at
    /// least one neural frame in this pool, or `None` if all work ran on CPU.
    pub(crate) fn executed_accelerator_label(&self) -> Option<String> {
        let npu = self.npu_frames.load(std::sync::atomic::Ordering::Relaxed);
        let gpu = self.gpu_frames.load(std::sync::atomic::Ordering::Relaxed);
        if npu > 0 && gpu > 0 {
            Some(format!("npu+gpu ({npu} NPU, {gpu} GPU frames)"))
        } else if npu > 0 {
            Some(format!("npu ({npu} frames)"))
        } else if gpu > 0 {
            Some(format!("gpu ({gpu} frames)"))
        } else {
            None
        }
    }

    /// Create a stateful unified pure-Rust `VsrSession` sharing this pool's
    /// loaded neural weights, primary accelerator, and active Standard/Pro config.
    pub(crate) fn open_vsr_session(&self, live_capture: bool) -> crate::vsr_engine::VsrSession {
        let (backend, dev) = self
            .workers
            .first()
            .cloned()
            .unwrap_or((sr_engine::ModelBackend::Cpu, None));
        let cfg = crate::vsr_engine::VsrConfig::from_pro(&self.pro, live_capture);
        crate::vsr_engine::VsrSession::new(
            cfg,
            self.hardware_profile.clone(),
            Some(std::sync::Arc::clone(&self.model)),
            self.weights_path.as_deref(),
            backend,
            dev,
        )
    }

    pub(crate) fn resolved_vsr_architecture(&self) -> crate::vsr_engine::VsrArchitecture {
        self.vsr_arch
    }

    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Execute the accelerator portion of one frame (with zero-loss active
    /// letterbox cropping on pure-black widescreen bars). For Hexagon NPU
    /// frames eligible for the fused split path, returns raw NHWC FP16 output
    /// immediately so Stage 3 CPU threads run PixelShuffle + bicubic resize +
    /// grain while the NPU begins the next frame back-to-back.
    pub(crate) fn run_worker_frame(
        &self,
        rgb: &[u8],
        sw: usize,
        sh: usize,
        ow: usize,
        oh: usize,
        backend: sr_engine::ModelBackend,
        device_id: Option<&str>,
    ) -> R<WorkerFrameOutput> {
        let input_cow: std::borrow::Cow<'_, [u8]> = if self.denoise {
            std::borrow::Cow::Owned(denoise(rgb, sw, sh)?)
        } else {
            std::borrow::Cow::Borrowed(rgb)
        };
        let crop = if self.pro.letterbox_crop {
            crate::temporal_vsr::active_crop_geometry(&input_cow, sw, sh, ow, oh)
        } else {
            None
        };
        let (eff_rgb, eff_sh, eff_oh) = match crop {
            Some(c) => (
                &input_cow[c.y0 * sw * 3..c.y1 * sw * 3],
                c.active_sh,
                c.active_oh,
            ),
            None => (input_cow.as_ref(), sh, oh),
        };
        if backend == sr_engine::ModelBackend::Npu {
            if let Ok(raw) = self
                .model
                .run_npu_raw_f16(eff_rgb, sw, eff_sh, device_id)
            {
                self.npu_frames
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(WorkerFrameOutput::NpuRaw { raw, crop });
            }
        }
        let (mut out, receipt) = self
            .model
            .upscale_rgb24_on_backend(eff_rgb, sw, eff_sh, ow, eff_oh, backend, device_id)?;
        if receipt.device_dispatches > 0 {
            match receipt.backend {
                sr_engine::ModelBackend::Npu => {
                    self.npu_frames
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                sr_engine::ModelBackend::Gpu | sr_engine::ModelBackend::Dsp => {
                    self.gpu_frames
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                sr_engine::ModelBackend::Cpu => {}
            }
        }
        if let Some(c) = crop {
            out = crate::temporal_vsr::paste_active_rgb(&out, ow, oh, c);
        }
        crate::denoise_grain::process_rgb24(ow, oh, &mut out, self.grain_mode)?;
        Ok(WorkerFrameOutput::Rgb(out))
    }

    /// Finalize a `WorkerFrameOutput` into RGB24 on the Stage-3 CPU thread.
    pub(crate) fn finalize_worker_frame(
        &self,
        output: WorkerFrameOutput,
        ow: usize,
        oh: usize,
    ) -> R<Vec<u8>> {
        match output {
            WorkerFrameOutput::Rgb(rgb) => Ok(rgb),
            WorkerFrameOutput::NpuRaw { raw, crop } => {
                let target_h = crop.map_or(oh, |c| c.active_oh);
                let mut rgb = self.model.finish_npu_raw_f16(&raw, ow, target_h)?;
                if let Some(c) = crop {
                    rgb = crate::temporal_vsr::paste_active_rgb(&rgb, ow, oh, c);
                }
                crate::denoise_grain::process_rgb24(ow, oh, &mut rgb, self.grain_mode)?;
                Ok(rgb)
            }
        }
    }

    /// Create a fresh ordered temporal accumulator matching `Engine` (or Professional Mode strength).
    pub(crate) fn new_temporal(&self) -> sr_engine::TemporalAccumulator {
        sr_engine::TemporalAccumulator::new(self.pro.temporal_strength)
    }

    /// Apply optional post-temporal sharpening matching `Engine`.
    pub(crate) fn post_sharpen(&self, rgb: &mut [u8], ow: usize, oh: usize) -> R<()> {
        if self.sharpen {
            sharpen(rgb, ow, oh)?;
        }
        Ok(())
    }

    /// Synchronous single-frame neural upscale using the unified VSR session
    /// (multi-frame recurrent, deformable+Mamba, one-step streaming diffusion,
    /// or SRVGGNetCompact) + primary accelerator worker + active letterbox crop
    /// + grain mode + temporal stabilisation + post-sharpen — used by container
    /// transcoders (`.mp4`, `.mov`, `.mkv`, `.m2ts`).
    pub(crate) fn upscale_frame_ordered(
        &self,
        rgb: &[u8],
        sw: usize,
        sh: usize,
        ow: usize,
        oh: usize,
        temporal: &mut sr_engine::TemporalAccumulator,
        vsr: &mut crate::vsr_engine::VsrSession,
    ) -> R<Vec<u8>> {
        let (backend, dev) = self
            .workers
            .first()
            .ok_or_else(|| "No neural accelerator workers available".to_string())?;
        let (fused_sd, diffusion_detail) = vsr.prepare_stage1_input(rgb, sw, sh)?;
        let raw = self.run_worker_frame(&fused_sd, sw, sh, ow, oh, *backend, dev.as_deref())?;
        let mut out = self.finalize_worker_frame(raw, ow, oh)?;
        if let Some(ref dm) = diffusion_detail {
            out = crate::vsr_engine::VsrSession::refine_stage3_diffusion(
                &out,
                ow,
                oh,
                sw,
                sh,
                dm,
                self.pro.frequency_lock,
            );
        }
        let mut out = temporal.accumulate(&out, ow, oh);
        self.post_sharpen(&mut out, ow, oh)?;
        Ok(out)
    }

    pub fn describe(&self, sw: usize, sh: usize, ow: usize, oh: usize) -> String {
        let names: Vec<String> = self
            .workers
            .iter()
            .map(|(b, id)| match id {
                Some(id) => format!("{b:?}({id})"),
                None => format!("{b:?}"),
            })
            .collect();
        format!(
            "Upscale {sw}x{sh} -> {ow}x{oh} via {} ({} · {}) — accelerators [{}] · active letterbox crop · temporal stabilisation on · {}",
            self.route_note,
            self.resolved_mode.label(),
            self.vsr_arch.short_label(),
            names.join(" + "),
            self.os_accel
        )
    }
}

/// Check the integer plan of a model before the engine trusts the integer
/// path: the weight scales must be there and sound, and the plan must
/// describe the model the engine holds.
fn plan_is_sound(model: &sr_engine::SrModel, plan: &sr_engine::KernelPlan) -> bool {
    if plan.scale != model.scale || plan.in_channels != model._in_channels {
        return false;
    }
    if plan.layers.is_empty() {
        return false;
    }
    // The layers must form one chain: every layer reads what the layer
    // before it wrote.
    let mut previous = plan.in_channels;
    for layer in &plan.layers {
        if layer.in_channels != previous {
            return false;
        }
        previous = layer.out_channels;
        if layer.weight_layout != sr_engine::WeightLayout::SignedBytesChannels {
            return false;
        }
        if layer.activation_bits != 8 {
            return false;
        }
        if layer.weight_scales.len() != layer.out_channels {
            return false;
        }
        if layer
            .weight_scales
            .iter()
            .any(|scale| !scale.is_finite() || *scale <= 0.0)
        {
            return false;
        }
    }
    true
}

/// Measure the two execution paths of a model against each other on a
/// probe frame, and pick the path that stays inside the budget. The
/// measurement is reported, never assumed.
fn measure_execution(model: &sr_engine::SrModel) -> (sr_engine::Execution, Option<f32>) {
    let plan = model.kernel_plan();
    if !plan_is_sound(model, &plan) {
        return (sr_engine::Execution::Float, None);
    }
    let (w, h) = (16usize, 16usize);
    let probe = probe_frame(w, h);
    let (ow, oh) = (w * model.scale, h * model.scale);
    let (Ok(float), Ok(integer)) = (
        model.upscale_rgb24(&probe, w, h, ow, oh),
        model.upscale_rgb24_int8(&probe, w, h, ow, oh),
    ) else {
        return (sr_engine::Execution::Float, None);
    };
    let mut worst = 0.0f32;
    for (a, b) in float.iter().zip(integer.iter()) {
        worst = worst.max((*a as f32 - *b as f32).abs());
    }
    if worst <= INTEGER_BUDGET {
        (sr_engine::Execution::Integer, Some(worst))
    } else {
        (sr_engine::Execution::Float, Some(worst))
    }
}

/// A probe frame that covers the whole range of levels, so the measurement
/// of the two execution paths sees a representative spread.
fn probe_frame(w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let base = (y * w + x) * 3;
            out[base] = ((x * 255) / w.max(1)) as u8;
            out[base + 1] = ((y * 255) / h.max(1)) as u8;
            out[base + 2] = (((x + y) * 255) / (w + h).max(1)) as u8;
        }
    }
    out
}

/// One-shot file job: read one or more raw RGB24 frames, upscale them through
/// the same engine the worker uses, and write the result. The input must hold
/// a whole number of sw*sh*3-byte frames. Returns the engine's report.
pub fn run_file(
    input: &Path,
    output: &Path,
    plan: Plan,
    backend_command: &str,
    weights: Option<&Path>,
    denoise: bool,
    sharpen: bool,
) -> R<String> {
    let frame =
        std::fs::read(input).map_err(|e| format!("Cannot read {}: {e}", input.display()))?;
    let size = plan.frame_bytes();
    if frame.is_empty() || frame.len() % size != 0 {
        return Err(format!(
            "{} holds {} bytes; each {}x{} RGB24 frame needs {}",
            input.display(),
            frame.len(),
            plan.sw,
            plan.sh,
            size
        ));
    }
    let mut engine = Engine::open(backend_command, weights, plan, denoise, sharpen)?;
    let mut out = Vec::with_capacity(frame.len() / size * plan.out_bytes());
    for chunk in frame.chunks_exact(size) {
        out.extend_from_slice(&engine.upscale_frame(chunk)?);
    }
    std::fs::write(output, &out).map_err(|e| format!("Cannot write {}: {e}", output.display()))?;
    Ok(engine.describe())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    /// A deterministic synthetic frame: a solid left half and a gradient
    /// right half, so geometry errors cannot hide behind uniformity.
    fn synthetic(w: usize, h: usize) -> Vec<u8> {
        let mut frame = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                if x < w / 2 {
                    frame[i] = 40;
                    frame[i + 1] = 120;
                    frame[i + 2] = 200;
                } else {
                    frame[i] = (x * 7 + y * 3) as u8;
                    frame[i + 1] = (x * 3 + y * 5) as u8;
                    frame[i + 2] = (x * 11 + y) as u8;
                }
            }
        }
        frame
    }

    #[test]
    fn plan_validation_covers_the_ladder_and_the_8k_limit() {
        // 480p to 1080p and 4K, 1080p to 4K, and 8K-sized plans.
        for (sw, sh, ow, oh) in [
            (720u64, 480, 1920, 1080),
            (1920, 1080, 3840, 2160),
            (3840, 2160, 7680, 4320),
            (7680, 4320, 8192, 4608),
            (720, 480, 720, 480),
        ] {
            let plan = Plan::validate(sw, sh, ow, oh).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(plan.frame_bytes(), sw as usize * sh as usize * 3);
            assert_eq!(plan.out_bytes(), ow as usize * oh as usize * 3);
        }
        // Zero, over the limit and absurd values are refused.
        assert!(Plan::validate(0, 480, 1920, 1080).is_err());
        assert!(Plan::validate(720, 0, 1920, 1080).is_err());
        assert!(Plan::validate(720, 480, 8193, 1080).is_err());
        assert!(Plan::validate(720, 480, 1920, u64::MAX).is_err());
        // parse_size mirrors the command line.
        assert_eq!(parse_size("1920x1080").unwrap(), (1920, 1080));
        assert!(parse_size("1920").is_err());
        assert!(parse_size("axb").is_err());
        assert!(parse_size("1920x").is_err());
    }

    #[test]
    fn kernel_follows_the_resize_direction() {
        let up = Plan { sw: 720, sh: 480, ow: 1920, oh: 1080 };
        assert_eq!(Kernel::for_resize(&up), Kernel::Lanczos3);
        let down = Plan { sw: 1920, sh: 1080, ow: 960, oh: 540 };
        assert_eq!(Kernel::for_resize(&down), Kernel::Bicubic);
        let hold = Plan { sw: 720, sh: 480, ow: 720, oh: 480 };
        assert_eq!(Kernel::for_resize(&hold), Kernel::Bicubic);
    }

    #[test]
    fn kernel_weights_have_the_expected_shape() {
        let l = Kernel::Lanczos3;
        assert!((l.weight(0.0) - 1.0).abs() < 1e-9);
        assert!(l.weight(3.0).abs() < 1e-9);
        assert!((l.weight(-1.5) - l.weight(1.5)).abs() < 1e-12);
        assert!(l.weight(1.5) < 0.0); // the ringing lobe is real
        let b = Kernel::Bicubic;
        assert!((b.weight(0.0) - 1.0).abs() < 1e-9);
        assert!(b.weight(1.0).abs() < 1e-9);
        assert!(b.weight(2.0).abs() < 1e-9);
        // The existing engine's cubic: (1.5x-2.5)x^2+1 at 0.5, tail at 1.5.
        assert!((b.weight(0.5) - 0.5625).abs() < 1e-9);
        assert!((b.weight(1.5) + 0.0625).abs() < 1e-9);
    }

    #[test]
    fn axis_taps_stay_in_range_and_sum_to_one() {
        for (src, dst, kernel) in [
            (720, 1920, Kernel::Lanczos3),
            (1920, 720, Kernel::Bicubic),
            (37, 23, Kernel::Bicubic),
            (23, 37, Kernel::Lanczos3),
        ] {
            let axis = build_axis(src, dst, kernel);
            assert_eq!(axis.starts.len(), dst + 1);
            for j in 0..dst {
                let (s, e) = axis.range(j);
                assert!(e > s, "pixel {j} has no taps");
                let mut sum = 0.0f64;
                for t in s..e {
                    assert!((axis.idx[t] as usize) < src);
                    sum += axis.wts[t] as f64;
                }
                assert!((sum - 1.0).abs() < 1e-4, "pixel {j} sums to {sum}");
            }
        }
    }

    #[test]
    fn identity_resize_returns_the_same_bytes() {
        // An odd size exercises the border clamps on every side.
        let frame = synthetic(37, 23);
        let plan = Plan { sw: 37, sh: 23, ow: 37, oh: 23 };
        let out = resample(&frame, &plan).unwrap();
        assert_eq!(out, frame);
    }

    #[test]
    fn solid_colour_survives_enlargement_and_reduction() {
        let mut frame = Vec::new();
        for _ in 0..24 * 16 {
            frame.extend_from_slice(&[90, 140, 220]);
        }
        let up = Plan { sw: 24, sh: 16, ow: 48, oh: 32 };
        let out = resample(&frame, &up).unwrap();
        assert_eq!(out.len(), 48 * 32 * 3);
        for pixel in out.chunks_exact(3) {
            assert_eq!(pixel, &[90, 140, 220]);
        }
        let down = Plan { sw: 24, sh: 16, ow: 12, oh: 8 };
        let out = resample(&frame, &down).unwrap();
        for pixel in out.chunks_exact(3) {
            assert_eq!(pixel, &[90, 140, 220]);
        }
    }

    #[test]
    fn the_480p_to_1080p_ladder_step_completes() {
        let frame = synthetic(720, 480);
        let plan = Plan { sw: 720, sh: 480, ow: 1920, oh: 1080 };
        let out = resample(&frame, &plan).unwrap();
        assert_eq!(out.len(), plan.out_bytes());
        // The solid left half of the source must stay solid after the
        // enlargement: a geometry or weight bug would smear it. Destination
        // x 250..290 maps to source x ~94..109, well inside the solid half.
        let y = 540;
        for x in 250..290 {
            let i = (y * 1920 + x) * 3;
            assert_eq!(
                (out[i], out[i + 1], out[i + 2]),
                (40, 120, 200),
                "pixel ({x},{y}) drifted"
            );
        }
    }

    #[test]
    fn resample_is_deterministic() {
        let frame = synthetic(64, 48);
        let plan = Plan { sw: 64, sh: 48, ow: 128, oh: 96 };
        let a = resample(&frame, &plan).unwrap();
        let b = resample(&frame, &plan).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn denoise_removes_an_isolated_speck_and_keeps_flat_fields() {
        let mut frame = vec![100u8; 21 * 15 * 3];
        // One isolated speck at (10, 7).
        let i = (7 * 21 + 10) * 3;
        frame[i] = 255;
        frame[i + 1] = 255;
        frame[i + 2] = 255;
        let out = denoise(&frame, 21, 15).unwrap();
        assert_eq!(out, vec![100u8; 21 * 15 * 3]);
        // A flat field passes through byte-identical.
        let flat = vec![77u8; 9 * 9 * 3];
        assert_eq!(denoise(&flat, 9, 9).unwrap(), flat);
    }

    #[test]
    fn denoise_keeps_a_step_edge() {
        // Left 80, right 200: the median must hold the edge exactly.
        let mut frame = vec![80u8; 20 * 12 * 3];
        for y in 0..12 {
            for x in 10..20 {
                let i = (y * 20 + x) * 3;
                frame[i] = 200;
                frame[i + 1] = 200;
                frame[i + 2] = 200;
            }
        }
        let out = denoise(&frame, 20, 12).unwrap();
        for y in 0..12 {
            let left = out[(y * 20 + 9) * 3];
            let right = out[(y * 20 + 10) * 3];
            assert_eq!(left, 80, "row {y} left of the edge");
            assert_eq!(right, 200, "row {y} right of the edge");
        }
    }

    #[test]
    fn sharpen_adds_edge_contrast_and_leaves_flat_fields() {
        let mut frame = vec![80u8; 24 * 16 * 3];
        for y in 0..16 {
            for x in 12..24 {
                let i = (y * 24 + x) * 3;
                frame[i] = 200;
                frame[i + 1] = 200;
                frame[i + 2] = 200;
            }
        }
        let mut work = frame.clone();
        sharpen(&mut work, 24, 16).unwrap();
        // The edge overshoots on the bright side and undershoots on the dark.
        let mut max = 0u8;
        let mut min = 255u8;
        for pixel in work.chunks_exact(3) {
            max = max.max(pixel[0]);
            min = min.min(pixel[0]);
        }
        assert!(max > 205, "no bright overshoot: {max}");
        assert!(min < 75, "no dark undershoot: {min}");
        // Flat fields far from the edge are untouched.
        assert_eq!(work[(4 * 24 + 3) * 3], 80);
        assert_eq!(work[(4 * 24 + 20) * 3], 200);
    }

    #[test]
    fn split_command_line_respects_double_quotes() {
        assert_eq!(
            split_command_line("prog --flag").unwrap(),
            vec!["prog".to_string(), "--flag".to_string()]
        );
        assert_eq!(
            split_command_line("\"my prog\" arg2").unwrap(),
            vec!["my prog".to_string(), "arg2".to_string()]
        );
        assert!(split_command_line("prog \"unclosed").is_err());
        assert_eq!(split_command_line("   ").unwrap(), Vec::<String>::new());
        assert_eq!(
            split_command_line("  spaced   out  ").unwrap(),
            vec!["spaced".to_string(), "out".to_string()]
        );
    }

    /// Build the minimal safetensors model the sr_engine tests use: a
    /// zero-weight conv with a zero bias leaves the nearest-neighbour skip
    /// connection, so every 2x2 block equals its source pixel.
    fn mini_model(dir: &Path) -> PathBuf {
        let w_bytes = vec![0u8; 12 * 3 * 3 * 3 * 4];
        let b_bytes = vec![0u8; 12 * 4];
        let hdr = serde_json::json!({
            "body.0.weight": { "dtype": "F32", "shape": [12, 3, 3, 3], "data_offsets": [0, w_bytes.len()] },
            "body.0.bias": { "dtype": "F32", "shape": [12], "data_offsets": [w_bytes.len(), w_bytes.len() + b_bytes.len()] }
        })
        .to_string();
        let path = dir.join("mini.safetensors");
        let mut blob = Vec::new();
        blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        blob.extend_from_slice(hdr.as_bytes());
        blob.extend_from_slice(&w_bytes);
        blob.extend_from_slice(&b_bytes);
        fs::write(&path, blob).unwrap();
        path
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "disc_upscale_test-{tag}-{}-{nonce}-{}",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_built_in_model_takes_frames_when_weights_exist() {
        let dir = temp_dir("model");
        let path = mini_model(&dir);
        let frame = vec![
            10u8, 20, 30, 40, 50, 60,
            70, 80, 90, 100, 110, 120,
        ];
        let plan = Plan { sw: 2, sh: 2, ow: 4, oh: 4 };
        let mut engine = Engine::open("", Some(&path), plan, false, false).unwrap();
        assert_eq!(engine.route(), Route::Model);
        let out = engine.upscale_frame(&frame).unwrap();
        let file_input = dir.join("model-input.rgb");
        let file_output = dir.join("model-output.rgb");
        fs::write(&file_input, &frame).unwrap();
        run_file(&file_input, &file_output, plan, "", Some(&path), false, false).unwrap();
        assert_eq!(fs::read(&file_output).unwrap(), out, "file route changed loaded model pixels");
        assert_eq!(out.len(), 4 * 4 * 3);
        // The top-left 2x2 block must match pixel (0,0) = (10,20,30).
        assert_eq!(&out[0..3], &[10, 20, 30]);
        assert_eq!(&out[3..6], &[10, 20, 30]);
        assert!(engine.describe().contains("built-in model"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn with_nothing_configured_the_software_baseline_runs() {
        let frame = synthetic(16, 12);
        let plan = Plan { sw: 16, sh: 12, ow: 32, oh: 24 };
        let mut engine = Engine::open("", None, plan, false, false).unwrap();
        assert_eq!(engine.route(), Route::Software);
        assert_eq!(engine.plan(), plan);
        let out = engine.upscale_frame(&frame).unwrap();
        assert_eq!(out.len(), plan.out_bytes());
        if engine.enlargement_backend().is_none() {
            assert_eq!(out, resample(&frame, &plan).unwrap(), "CPU upscale pixels changed");
        }
        let text = engine.describe();
        if let Some(backend) = engine.enlargement_backend() {
            assert!(matches!(backend, "gpu" | "npu" | "dsp"));
            assert!(text.contains(&format!("2x enlargement ran on {backend}")), "{text}");
        } else {
            assert!(text.contains("software baseline"), "{text}");
        }
        assert!(text.contains("16x12 -> 32x24"), "{text}");
        // The OS accelerator discovery is part of the honest report.
        assert!(text.contains(&disc_os_ffi::accel::summary()), "{text}");
    }

    #[test]
    fn a_wrong_sized_frame_is_refused() {
        let plan = Plan { sw: 8, sh: 6, ow: 16, oh: 12 };
        let mut engine = Engine::open("", None, plan, false, false).unwrap();
        assert!(engine.upscale_frame(&vec![0u8; 10]).is_err());
    }

    #[test]
    fn the_denoise_flag_removes_a_speck_before_upscaling() {
        let mut frame = vec![100u8; 12 * 9 * 3];
        let i = (4 * 12 + 6) * 3;
        frame[i] = 255;
        frame[i + 1] = 255;
        frame[i + 2] = 255;
        let plan = Plan { sw: 12, sh: 9, ow: 24, oh: 18 };
        let mut plain = Engine::open("", None, plan, false, false).unwrap();
        let mut clean = Engine::open("", None, plan, true, false).unwrap();
        let hot = plain.upscale_frame(&frame).unwrap();
        let cooled = clean.upscale_frame(&frame).unwrap();
        let plain_max = hot.iter().copied().max().unwrap();
        let cooled_max = cooled.iter().copied().max().unwrap();
        assert!(plain_max > 150, "the speck did not survive: {plain_max}");
        assert!(cooled_max <= 105, "the denoise left residue: {cooled_max}");
    }

    #[test]
    fn run_file_upscales_whole_files_and_validates_the_input() {
        let dir = temp_dir("file");
        let input = dir.join("in.rgb");
        let output = dir.join("out.rgb");
        let mut frame = Vec::new();
        for _ in 0..8 * 6 {
            frame.extend_from_slice(&[200, 100, 50]);
        }
        // Two frames in, two frames out.
        let mut blob = frame.clone();
        blob.extend_from_slice(&frame);
        fs::write(&input, &blob).unwrap();
        let plan = Plan { sw: 8, sh: 6, ow: 16, oh: 12 };
        let report = run_file(&input, &output, plan, "", None, false, false).unwrap();
        assert!(report.contains("software baseline") ||
            ["gpu", "npu", "dsp"].iter().any(|backend| report.contains(&format!("2x enlargement ran on {backend}"))), "{report}");
        let out = fs::read(&output).unwrap();
        assert_eq!(out.len(), 2 * 16 * 12 * 3);
        for pixel in out.chunks_exact(3) {
            assert_eq!(pixel, &[200, 100, 50]);
        }
        // A file that is not a whole number of frames is refused.
        let bad = dir.join("bad.rgb");
        fs::write(&bad, &blob[..blob.len() - 5]).unwrap();
        assert!(run_file(&bad, &output, plan, "", None, false, false).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Write an executable script into a directory.
    #[cfg(unix)]
    fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        fs::write(&path, body).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[cfg(unix)]
    #[test]
    fn a_configured_backend_program_is_never_started() {
        // The product starts no program: a script that would answer with the
        // wrong bytes proves the frames come from the product's own upscaler
        // instead. The identity plan holds every pixel, so the engine's
        // output must equal the input frame, not the script's zeros.
        let dir = temp_dir("backend");
        let liar = script(
            &dir,
            "liar-backend",
            "#!/bin/sh\nhead -c 144 /dev/zero\n",
        );
        let frame = synthetic(8, 6);
        let plan = Plan { sw: 8, sh: 6, ow: 8, oh: 6 };
        let mut engine =
            Engine::open(liar.to_str().unwrap(), None, plan, false, false).unwrap();
        assert_eq!(engine.route(), Route::AiBackend);
        let out = engine.upscale_frame(&frame).unwrap();
        assert_eq!(out, frame);
        let text = engine.describe();
        assert!(text.contains("AI backend"), "{text}");
        assert!(!text.contains("the next route took the frame"), "{text}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_configured_backend_with_weights_runs_the_model() {
        // A configured backend with weights is served by the built-in model:
        // the zero-weight mini model leaves the nearest-neighbour skip
        // connection, so every 2x2 block equals its source pixel. The
        // backend command names a program that does not exist; the engine
        // never starts it.
        let dir = temp_dir("backend-weights");
        let path = mini_model(&dir);
        let frame = vec![
            10u8, 20, 30, 40, 50, 60,
            70, 80, 90, 100, 110, 120,
        ];
        let plan = Plan { sw: 2, sh: 2, ow: 4, oh: 4 };
        let mut engine =
            Engine::open("missing-backend", Some(&path), plan, false, false).unwrap();
        assert_eq!(engine.route(), Route::AiBackend);
        let out = engine.upscale_frame(&frame).unwrap();
        assert_eq!(out.len(), 4 * 4 * 3);
        // The top-left 2x2 block must match pixel (0,0) = (10,20,30).
        assert_eq!(&out[0..3], &[10, 20, 30]);
        assert_eq!(&out[3..6], &[10, 20, 30]);
        let text = engine.describe();
        assert!(text.contains("AI backend"), "{text}");
        assert!(text.contains("weights"), "{text}");
        assert!(!text.contains("the next route took the frame"), "{text}");
        let _ = fs::remove_dir_all(&dir);
    }
}
