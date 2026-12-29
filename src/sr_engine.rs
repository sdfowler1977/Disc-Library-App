//! Pure-Rust SafeTensors loader and SRVGGNetCompact super-resolution
//! engine.
//!
//! The engine has four parts that work together:
//!
//! - The convolution core. Every 3x3 convolution runs through the Winograd
//!   transform: the weights and the input move into the transform domain,
//!   the sixteen products of every 2x2 tile accumulate across the input
//!   channels, and the result moves back. The accumulation walks the tile
//!   axis in unit steps, so the compiler lays the loop out for the vector
//!   units the processor has, and the tiles are blocked so the accumulators
//!   stay in the cache.
//! - The integer path. The same convolution runs with byte weights and
//!   integer accumulation, and the model describes itself in the integer
//!   domain so an accelerator can take the same plan.
//! - The temporal accumulator. The engine remembers the low-frequency band
//!   of the frame it produced last and folds the new frame into it, so the
//!   flicker a single frame cannot see is taken out while the detail of the
//!   new frame is kept as it is.
//! - The recurrent multi-frame engine. A sequence of frames is folded into
//!   one temporal feedback state through occlusion-aware warping: the
//!   carried state is motion-compensated onto the incoming frame, pixels
//!   the motion cannot explain are refreshed from the frame, and the rest
//!   keeps the temporal average. The fusion and the enlargement dispatch
//!   through the tile-batching scheduler. Graph bindings describe possible
//!   accelerator work; the recurrent tensor handoff runs on the CPU.
use serde_json::Value;
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use crate::accel_kernels::{
    self, ComputeGraph, EngineCapability, GraphBinding, GraphStage, KernelKind,
};
use crate::memory_budget;
use crate::npu_scheduler::{
    self, ComputeRequest, Engine, QuantizationDescriptor, Scheduler, Skipped, TensorShape,
    TensorSpec, TileShape,
};

pub type R<T> = Result<T, String>;

/// Run the shared planar filter on an RGB frame. The caller owns the final
/// resampling or denoise policy; this returns the filter's measured pixels.
pub fn filter_rgb24_report(
    frame: &[u8],
    width: usize,
    height: usize,
    scale: usize,
) -> R<(Vec<u8>, String)> {
    let count = width
        .checked_mul(height)
        .ok_or("filter dimensions overflow")?;
    if width == 0
        || height == 0
        || frame.len() != count.checked_mul(3).ok_or("filter size overflow")?
    {
        return Err("filter input is not an RGB24 frame".into());
    }
    if scale == 0 {
        return Err("filter scale must be positive".into());
    }
    let output_count = width
        .checked_mul(scale)
        .and_then(|w| height.checked_mul(scale).and_then(|h| w.checked_mul(h)))
        .ok_or("filter output overflows")?;
    let output_bytes = output_count
        .checked_mul(3)
        .ok_or("filter output overflows")?;
    let mut input = vec![0.0f32; count * 3];
    for (index, pixel) in frame.chunks_exact(3).enumerate() {
        for channel in 0..3 {
            input[channel * count + index] = pixel[channel] as f32 / 255.0;
        }
    }
    let (filtered, receipt) =
        crate::accelerator::process_channels(&input, width, height, scale, 3)?;
    if filtered.len() != output_bytes || filtered.iter().any(|value| !value.is_finite()) {
        return Err("filter returned invalid pixels".into());
    }
    let mut output = vec![0u8; output_bytes];
    for index in 0..output_count {
        for channel in 0..3 {
            output[index * 3 + channel] =
                (filtered[channel * output_count + index].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Ok((
        output,
        receipt["backend"].as_str().unwrap_or("unknown").to_owned(),
    ))
}

/// Try the selected accelerator for exact 2x enlargement. The bicubic result is
/// accepted only when its receipt confirms hardware executed every plane.
/// A CPU fallback within the accelerator layer is left to the caller's own
/// upscale path, which retains its existing interpolation or model semantics.
pub fn hardware_upscale_rgb24_report(
    frame: &[u8],
    width: usize,
    height: usize,
) -> R<Option<(Vec<u8>, String)>> {
    if !crate::accelerator::hardware_selected() {
        return Ok(None);
    }
    let (pixels, backend) = filter_rgb24_report(frame, width, height, 2)?;
    if matches!(backend.as_str(), "cpu" | "mixed" | "unknown") {
        return Ok(None);
    }
    Ok(Some((pixels, backend)))
}

pub struct ModelReceipt {
    pub backend: ModelBackend,
    pub device_dispatches: usize,
    pub cpu_dispatches: usize,
    pub errors: Vec<String>,
    pub cpu_precision: Execution,
    pub device_precision: Option<&'static str>,
}

/// Raw fused NPU NHWC FP16 output paired with its CHW input for
/// overlapped Stage-3 CPU PixelShuffle + bicubic resize + RGB packing.
pub(crate) struct NpuRawOutput {
    pub nhwc_f16: Vec<u16>,
    pub in_chw: Vec<f32>,
    pub w: usize,
    pub h: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ModelBackend {
    Cpu,
    Gpu,
    Npu,
    Dsp,
}
impl ModelBackend {
    pub(crate) fn selected() -> Self {
        if !crate::accelerator::hardware_selected() {
            return Self::Cpu;
        }
        match crate::accelerator::status()["selected"].as_str() {
            Some("gpu") => Self::Gpu,
            Some("npu") => Self::Npu,
            Some("dsp") => Self::Dsp,
            _ => Self::Cpu,
        }
    }

    /// Return verified fast hardware accelerators for the ordered 3-stage neural
    /// pipeline.
    /// - Multi-GPU desktops (e.g. dual discrete GPUs): returns every
    ///   verified GPU so frames scale linearly across all discrete GPUs.
    /// - Unified-memory NPU+iGPU SoC platforms: returns ONLY
    ///   the NPU (avoiding iGPU shared-memory/TDP contention that throttles
    ///   the NPU from 9.0 fps down to 3.1 fps), overlapped with Stage 1/Stage 3
    ///   CPU work so the NPU stays ~99% busy.
    /// - Single-GPU desktops: returns that
    ///   GPU overlapped with Stage 1/Stage 3 CPU work.
    pub(crate) fn parallel_workers() -> Vec<(Self, Option<String>)> {
        if !crate::accelerator::hardware_selected() {
            return Vec::new();
        }
        let opts = crate::accelerator::options();
        let report = disc_os_ffi::compute::probe();
        if opts.accelerator == "auto" {
            let gpus: Vec<(Self, Option<String>)> = if report.gpu.is_ok() {
                report
                    .devices
                    .iter()
                    .filter(|d| d.backend == "gpu")
                    .map(|d| (Self::Gpu, Some(format!("gpu:{}", d.id))))
                    .collect()
            } else {
                Vec::new()
            };
            if gpus.len() >= 2 {
                return gpus;
            }
            if report.npu.is_ok() {
                return vec![(Self::Npu, None)];
            }
            return gpus;
        }
        match Self::selected() {
            Self::Npu if report.npu.is_ok() => {
                let pinned = crate::accelerator::selected_device().ok().flatten();
                vec![(Self::Npu, pinned)]
            }
            Self::Gpu if report.gpu.is_ok() => {
                let pinned = crate::accelerator::selected_device().ok().flatten();
                vec![(Self::Gpu, pinned)]
            }
            _ => Vec::new(),
        }
    }
}

fn model_convolution(
    input: &[f32],
    layer: &ConvLayer,
    width: usize,
    height: usize,
    selected: ModelBackend,
) -> R<Vec<f32>> {
    let output = match selected {
        ModelBackend::Npu => disc_os_ffi::compute::convolve(
            true,
            input,
            width,
            height,
            layer.in_c,
            layer.out_c,
            &layer.weights,
        ),
        ModelBackend::Gpu => disc_os_ffi::compute::convolve(
            false,
            input,
            width,
            height,
            layer.in_c,
            layer.out_c,
            &layer.weights,
        ),
        ModelBackend::Dsp => disc_os_ffi::signal::convolve(
            input,
            width,
            height,
            layer.in_c,
            layer.out_c,
            &layer.weights,
        ),
        _ => return Err("no selected model accelerator".into()),
    }?;
    if output.len() != layer.out_c * width * height || output.iter().any(|value| !value.is_finite())
    {
        return Err("model accelerator returned invalid pixels".into());
    }
    Ok(output)
}
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone)]
pub struct SafeTensors {
    pub tensors: HashMap<String, TensorInfo>,
    pub _data_offset: u64,
    pub data: Vec<u8>,
}

impl SafeTensors {
    /// Parse only the header of a .safetensors file (fast validation).
    pub fn read_header(path: &Path) -> R<(HashMap<String, TensorInfo>, u64)> {
        let mut f = File::open(path).map_err(|e| format!("Open safetensors: {e}"))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .map_err(|e| format!("Read safetensors header length: {e}"))?;
        let hdr_len = u64::from_le_bytes(len_buf);
        if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 {
            return Err(format!("Invalid safetensors header size: {hdr_len}"));
        }
        let mut hdr_buf = vec![0u8; hdr_len as usize];
        f.read_exact(&mut hdr_buf)
            .map_err(|e| format!("Read safetensors header: {e}"))?;
        let v: Value = serde_json::from_slice(&hdr_buf)
            .map_err(|e| format!("Invalid safetensors JSON header: {e}"))?;
        let obj = v.as_object().ok_or("SafeTensors header is not an object")?;
        let mut tensors = HashMap::new();
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val["dtype"]
                .as_str()
                .ok_or_else(|| format!("Missing dtype for {name}"))?
                .to_string();
            let shape = val["shape"]
                .as_array()
                .ok_or_else(|| format!("Missing shape for {name}"))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .ok_or_else(|| "Invalid dim".to_string())
                        .map(|d| d as usize)
                })
                .collect::<R<Vec<_>>>()?;
            let offsets = val["data_offsets"]
                .as_array()
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("Invalid data_offsets for {name}"))?;
            let start = offsets[0].as_u64().ok_or("Invalid start offset")? as usize;
            let end = offsets[1].as_u64().ok_or("Invalid end offset")? as usize;
            if end < start {
                return Err(format!("Inverted data_offsets for {name}"));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok((tensors, 8 + hdr_len))
    }

    pub fn load(path: &Path) -> R<Self> {
        let (tensors, data_offset) = Self::read_header(path)?;
        let mut f = File::open(path).map_err(|e| format!("Open safetensors: {e}"))?;
        f.seek(SeekFrom::Start(data_offset))
            .map_err(|e| format!("Seek safetensors data: {e}"))?;
        let mut data = Vec::new();
        f.read_to_end(&mut data)
            .map_err(|e| format!("Read safetensors data: {e}"))?;
        for (name, info) in &tensors {
            if info.end > data.len() {
                return Err(format!("Tensor {name} exceeds file bounds"));
            }
        }
        Ok(Self {
            tensors,
            _data_offset: data_offset,
            data,
        })
    }

    pub fn f32_tensor(&self, name: &str) -> R<(Vec<usize>, Vec<f32>)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor {name}"))?;
        let bytes = &self.data[info.start..info.end];
        let vals: Vec<f32> = match info.dtype.as_str() {
            "F32" => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "F16" => bytes
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => return Err(format!("Unsupported dtype {other} for {name}")),
        };
        let expected: usize = info.shape.iter().product();
        if vals.len() != expected {
            return Err(format!(
                "Tensor {name} element mismatch: got {}, expected {expected}",
                vals.len()
            ));
        }
        Ok((info.shape.clone(), vals))
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

/// The CPU topology the engine schedules over: the cores the machine has
/// and the resident-memory ceiling the active policy allows.
#[derive(Clone, Copy, Debug)]
pub struct SrTopology {
    /// The usable CPU cores the operating system reports.
    pub cores: usize,
    /// The resident-memory ceiling the active policy allows.
    pub memory_ceiling_bytes: u64,
}

impl SrTopology {
    /// Discover the topology. The core count comes from the host, and the
    /// memory ceiling follows the active shared R16 budget policy, so
    /// switching between Standard, Performance, and YOLO updates worker
    /// admission dynamically.
    pub fn discover() -> Self {
        static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let cores = *CORES.get_or_init(memory_budget::host_cpu_cores);
        let policy = memory_budget::shared_policy();
        Self {
            cores,
            memory_ceiling_bytes: policy.system_ceiling(),
        }
    }

    /// The number of workers for `items` independent jobs that each hold
    /// `bytes_per_worker` bytes of working set. The count follows the cores
    /// the machine has and the resident-memory ceiling the policy allows.
    /// It never falls below one while there is work to do.
    pub fn workers(&self, items: usize, bytes_per_worker: usize) -> usize {
        if items == 0 {
            return 0;
        }
        let by_cores = self.cores.min(items).max(1);
        if bytes_per_worker == 0 {
            return by_cores;
        }
        let ceiling = self.memory_ceiling_bytes / bytes_per_worker as u64;
        let by_memory = usize::try_from(ceiling).unwrap_or(usize::MAX);
        by_cores.min(by_memory.max(1))
    }
}

/// The layout the integer weights are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightLayout {
    /// Signed bytes laid out [out_channels][in_channels][3][3], with one
    /// scale per output channel.
    SignedBytesChannels,
}

/// One convolution of the integer execution plan.
#[derive(Clone, Debug)]
pub struct KernelLayer {
    /// The channels the convolution reads.
    pub in_channels: usize,
    /// The channels the convolution writes.
    pub out_channels: usize,
    /// The layout the weights are stored in.
    pub weight_layout: WeightLayout,
    /// The value one weight byte stands for, per output channel.
    pub weight_scales: Vec<f32>,
    /// The width of the activation byte. The activation scale itself is set
    /// per tensor at run time from the range of that tensor.
    pub activation_bits: u8,
}

/// The model described in the integer domain: the shapes, the weight layout
/// and the quantization an accelerator needs to run the model.
#[derive(Clone, Debug)]
pub struct KernelPlan {
    /// The channels the model reads.
    pub in_channels: usize,
    /// The channels the model writes.
    pub out_channels: usize,
    /// The enlargement the model applies.
    pub scale: usize,
    /// One entry per convolution, in run order.
    pub layers: Vec<KernelLayer>,
}

/// The weights of one convolution as signed bytes, with one scale per output
/// channel.
#[derive(Clone, Debug)]
pub struct QuantizedLayer {
    /// The weights as signed bytes, laid out [out_c][in_c][3][3].
    pub weights: Vec<i8>,
    /// The value one weight byte stands for, per output channel.
    pub scales: Vec<f32>,
}

struct ConvLayer {
    out_c: usize,
    in_c: usize,
    bias: Vec<f32>, // [out_c]
    weights: Vec<f32>,
    prelu: Option<Vec<f32>>,
    /// The weights in the Winograd domain: [out_c, in_c, 16].
    winograd: Vec<f32>,
    /// The same weights as signed bytes with one scale per output channel.
    quant: QuantizedLayer,
}

/// Pure-Rust SRVGGNetCompact super-resolution model.
pub struct SrModel {
    layers: Vec<ConvLayer>,
    pub scale: usize,
    pub _in_channels: usize,
    pub out_channels: usize,
    /// The widest layer of the model: the number of channels the working set
    /// of one tile is sized from.
    channels: usize,
    /// Deterministic 128-bit fingerprint of all layer shapes, weights, biases,
    /// and PReLU slopes so fused NPU graphs cache safely per model.
    model_key: [u64; 2],
}

fn compute_model_key(scale: usize, layers: &[ConvLayer]) -> [u64; 2] {
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0xaf63_dc4c_8601_ec8c;
    let mix = |h0: &mut u64, h1: &mut u64, v: u64| {
        *h0 = (*h0 ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        *h1 = (*h1 ^ v.rotate_left(29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    };
    mix(&mut h0, &mut h1, scale as u64);
    mix(&mut h0, &mut h1, layers.len() as u64);
    for layer in layers {
        mix(&mut h0, &mut h1, layer.in_c as u64);
        mix(&mut h0, &mut h1, layer.out_c as u64);
        for &w in &layer.weights {
            mix(&mut h0, &mut h1, u64::from(w.to_bits()));
        }
        for &b in &layer.bias {
            mix(&mut h0, &mut h1, u64::from(b.to_bits()));
        }
        if let Some(prelu) = &layer.prelu {
            mix(&mut h0, &mut h1, prelu.len() as u64);
            for &a in prelu {
                mix(&mut h0, &mut h1, u64::from(a.to_bits()));
            }
        } else {
            mix(&mut h0, &mut h1, 0xffff_ffff);
        }
    }
    [h0, h1]
}

impl SrModel {
    pub fn load(path: &Path) -> R<Self> {
        let st = SafeTensors::load(path)?;
        let mut indices: Vec<usize> = st
            .tensors
            .keys()
            .filter_map(|k| {
                k.strip_prefix("body.")?
                    .strip_suffix(".weight")?
                    .parse()
                    .ok()
            })
            .collect();
        indices.sort_unstable();
        if indices.is_empty() {
            return Err("No SRVGGNetCompact body.* weights found".into());
        }
        let max_idx = *indices.last().unwrap();
        let mut layers = Vec::new();
        let mut i = 0;
        while i <= max_idx {
            let w_name = format!("body.{i}.weight");
            let b_name = format!("body.{i}.bias");
            let (shape, weight) = st.f32_tensor(&w_name)?;
            if shape.len() != 4 || shape[2] != 3 || shape[3] != 3 {
                return Err(format!("Unsupported conv shape for {w_name}: {shape:?}"));
            }
            let (_, bias) = st.f32_tensor(&b_name)?;
            let prelu_name = format!("body.{}.weight", i + 1);
            let prelu = if st.tensors.contains_key(&prelu_name) {
                let (ps, pv) = st.f32_tensor(&prelu_name)?;
                if ps.len() == 1 {
                    i += 1;
                    Some(pv)
                } else {
                    None
                }
            } else {
                None
            };
            let out_c = shape[0];
            let in_c = shape[1];
            let winograd = winograd_weights(&weight, out_c, in_c);
            let quant = quantize_weights(&weight, out_c, in_c);
            layers.push(ConvLayer {
                out_c,
                in_c,
                bias,
                weights: weight,
                prelu,
                winograd,
                quant,
            });
            i += 1;
        }
        let in_channels = layers.first().ok_or("Empty model")?.in_c;
        let last_out = layers.last().ok_or("Empty model")?.out_c;
        let out_channels = in_channels;
        if last_out % out_channels != 0 {
            return Err(format!(
                "Invalid output channels {last_out} for {out_channels}"
            ));
        }
        let sq = last_out / out_channels;
        let scale = (sq as f64).sqrt().round() as usize;
        if scale == 0 || scale * scale != sq {
            return Err(format!("Invalid pixel shuffle factor {sq}"));
        }
        let channels = layers
            .iter()
            .map(|l| l.out_c.max(l.in_c))
            .max()
            .unwrap_or(1);
        let model_key = compute_model_key(scale, &layers);
        Ok(Self {
            layers,
            scale,
            _in_channels: in_channels,
            out_channels,
            channels,
            model_key,
        })
    }

    /// The model described in the integer domain: the shapes, the weight
    /// layout and the quantization an accelerator needs to run it.
    pub fn kernel_plan(&self) -> KernelPlan {
        KernelPlan {
            in_channels: self._in_channels,
            out_channels: self.out_channels,
            scale: self.scale,
            layers: self
                .layers
                .iter()
                .map(|layer| KernelLayer {
                    in_channels: layer.in_c,
                    out_channels: layer.out_c,
                    weight_layout: WeightLayout::SignedBytesChannels,
                    weight_scales: layer.quant.scales.clone(),
                    activation_bits: 8,
                })
                .collect(),
        }
    }

    /// Run tiled super-resolution on an RGB24 frame (w x h) and bicubic-resize to (ow x oh).
    pub fn upscale_rgb24(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        ow: usize,
        oh: usize,
    ) -> R<Vec<u8>> {
        self.upscale_with(rgb, w, h, ow, oh, Execution::Float)
    }

    /// Return the frame and whether a selected device executed model weights.
    pub fn upscale_rgb24_report(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        ow: usize,
        oh: usize,
    ) -> R<(Vec<u8>, ModelReceipt)> {
        self.upscale_with_report(
            rgb,
            w,
            h,
            ow,
            oh,
            Execution::Float,
            ModelBackend::selected(),
        )
    }

    /// Execute ONLY the fused 34-layer NPU graph and return the raw
    /// NHWC FP16 output + CHW skip input so a downstream CPU thread can run
    /// PixelShuffle, bicubic resize, and RGB packing while the NPU immediately
    /// begins the next frame (~99% NPU duty cycle).
    pub(crate) fn run_npu_raw_f16(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        device_id: Option<&str>,
    ) -> R<NpuRawOutput> {
        let s = self.scale;
        if rgb.len() != w * h * 3
            || w.saturating_mul(h) > 524_288
            || self.layers.is_empty()
            || self.layers.last().map(|l| l.out_c) != Some(self.out_channels * s * s)
        {
            return Err("frame ineligible for raw fused NPU split path".into());
        }
        let prev = disc_os_ffi::compute::JOB_DEVICE.with_borrow(|slot| slot.clone());
        disc_os_ffi::compute::JOB_DEVICE.set(device_id.map(str::to_owned));
        let hw = h * w;
        let mut in_chw = vec![0.0f32; 3 * hw];
        for y in 0..h {
            let row = y * w;
            for ix in 0..w {
                let px = row + ix;
                let base = px * 3;
                in_chw[px] = rgb[base] as f32 / 255.0;
                in_chw[hw + px] = rgb[base + 1] as f32 / 255.0;
                in_chw[2 * hw + px] = rgb[base + 2] as f32 / 255.0;
            }
        }
        let last_out = self.layers.last().unwrap().out_c;
        let model_layers: Vec<disc_os_ffi::compute::ModelLayer<'_>> = self
            .layers
            .iter()
            .map(|layer| disc_os_ffi::compute::ModelLayer {
                weights: &layer.weights,
                bias: &layer.bias,
                prelu: layer.prelu.as_deref(),
                in_channels: layer.in_c,
                out_channels: layer.out_c,
            })
            .collect();
        let mut nhwc_f16 = Vec::new();
        let res = SR_SCRATCH.with_borrow_mut(|scratch| {
            disc_os_ffi::compute::convolve_model_nhwc_f16_into(
                &in_chw,
                w,
                h,
                &model_layers,
                self._in_channels,
                last_out,
                self.model_key,
                &mut scratch.npu_in_f16,
                &mut nhwc_f16,
            )
        });
        disc_os_ffi::compute::JOB_DEVICE.set(prev);
        res?;
        Ok(NpuRawOutput {
            nhwc_f16,
            in_chw,
            w,
            h,
        })
    }

    /// Finish a raw fused NPU output on the CPU (parallel PixelShuffle + skip
    /// add + bicubic resize + RGB24 pack), bit-exact with `upscale_with_report`.
    pub(crate) fn finish_npu_raw_f16(
        &self,
        raw: &NpuRawOutput,
        ow: usize,
        oh: usize,
    ) -> R<Vec<u8>> {
        let s = self.scale;
        let w = raw.w;
        let h = raw.h;
        let hw = w * h;
        let sw = w * s;
        let sh = h * s;
        let s2 = s * s;
        let out_c = self.out_channels;
        let last_out = out_c * s2;
        SR_SCRATCH.with_borrow_mut(|scratch| {
            ensure_f32_len(&mut scratch.shuffle_out, out_c * sh * sw);
            let lut = disc_os_ffi::compute::f16_to_f32_lut();
            let in_ref = raw.in_chw.as_slice();
            let nhwc_ref = raw.nhwc_f16.as_slice();
            let out_ptr = crate::media_pipeline::compute::SyncPtr(scratch.shuffle_out.as_mut_ptr());
            let run_rows = |y0: usize, y1: usize| {
                for y in y0..y1 {
                    let row_in = y * w;
                    for x in 0..w {
                        let px = row_in + x;
                        let base = px * last_out;
                        for oc in 0..out_c {
                            let skip = in_ref[oc * hw + px];
                            let oc_off = oc * sh * sw;
                            let c_base = base + oc * s2;
                            for ry in 0..s {
                                let dst_row = oc_off + (y * s + ry) * sw + x * s;
                                let r_base = c_base + ry * s;
                                for rx in 0..s {
                                    let v = lut[usize::from(nhwc_ref[r_base + rx])] + skip;
                                    // SAFETY: row bands [y0*s..y1*s) are disjoint across tasks.
                                    unsafe {
                                        *out_ptr.offset(dst_row + rx) = v;
                                    }
                                }
                            }
                        }
                    }
                }
            };
            if h >= 32 {
                let band = 16usize;
                let bands = h.div_ceil(band);
                crate::media_pipeline::compute::parallel_for(bands, |b| {
                    let y0 = b * band;
                    let y1 = (y0 + band).min(h);
                    run_rows(y0, y1);
                });
            } else {
                run_rows(0, h);
            }
            let resized_slice: &[f32] = if sw == ow && sh == oh {
                &scratch.shuffle_out
            } else {
                bicubic_resize_chw_into(
                    &scratch.shuffle_out,
                    3,
                    sh,
                    sw,
                    oh,
                    ow,
                    &mut scratch.resize_tmp,
                    &mut scratch.resize_dst,
                );
                &scratch.resize_dst
            };
            let mut out_rgb = vec![0u8; ow * oh * 3];
            let plane = ow * oh;
            if oh >= 32 {
                let band = 16usize;
                let bands = oh.div_ceil(band);
                let dst_ptr = crate::media_pipeline::compute::SyncPtr(out_rgb.as_mut_ptr());
                crate::media_pipeline::compute::parallel_for(bands, |b| {
                    let y0 = b * band;
                    let y1 = (y0 + band).min(oh);
                    for y in y0..y1 {
                        let row = y * ow;
                        for x in 0..ow {
                            let px = row + x;
                            let base = px * 3;
                            for c in 0..3 {
                                let v = (resized_slice[c * plane + px].clamp(0.0, 1.0) * 255.0)
                                    .round() as u8;
                                unsafe {
                                    *dst_ptr.offset(base + c) = v;
                                }
                            }
                        }
                    }
                });
            } else {
                for px in 0..plane {
                    let base = px * 3;
                    for c in 0..3 {
                        out_rgb[base + c] =
                            (resized_slice[c * plane + px].clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
            }
            Ok(out_rgb)
        })
    }

    /// Execute model super-resolution on an explicitly targeted backend and
    /// optional device identifier (e.g. `Some("gpu:0000000000012984")`) so
    /// heterogeneous worker threads (NPU + GPU or multi-GPU) can share one
    /// `Arc<SrModel>` with zero lock contention.
    pub fn upscale_rgb24_on_backend(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        ow: usize,
        oh: usize,
        backend: ModelBackend,
        device_id: Option<&str>,
    ) -> R<(Vec<u8>, ModelReceipt)> {
        let prev = disc_os_ffi::compute::JOB_DEVICE.with_borrow(|slot| slot.clone());
        disc_os_ffi::compute::JOB_DEVICE.set(device_id.map(str::to_owned));
        let res = self.upscale_with_report(rgb, w, h, ow, oh, Execution::Float, backend);
        disc_os_ffi::compute::JOB_DEVICE.set(prev);
        res
    }

    /// The same frame through the integer path: the byte weights, the byte
    /// activations and the integer accumulation.
    pub fn upscale_rgb24_int8(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        ow: usize,
        oh: usize,
    ) -> R<Vec<u8>> {
        self.upscale_with(rgb, w, h, ow, oh, Execution::Integer)
    }

    pub fn upscale_calibrated_report(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        ow: usize,
        oh: usize,
        execution: Execution,
    ) -> R<(Vec<u8>, ModelReceipt)> {
        match execution {
            Execution::Float => self.upscale_rgb24_report(rgb, w, h, ow, oh),
            _ => self.upscale_with_report(rgb, w, h, ow, oh, execution, ModelBackend::selected()),
        }
    }

    fn upscale_with(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        ow: usize,
        oh: usize,
        execution: Execution,
    ) -> R<Vec<u8>> {
        self.upscale_with_report(rgb, w, h, ow, oh, execution, ModelBackend::Cpu)
            .map(|(frame, _)| frame)
    }

    fn upscale_with_report(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        ow: usize,
        oh: usize,
        execution: Execution,
        selected: ModelBackend,
    ) -> R<(Vec<u8>, ModelReceipt)> {
        let pinned = crate::accelerator::selected_device()?;
        if let Some(id) = &pinned {
            let expected = if id.starts_with("npu:") {
                ModelBackend::Npu
            } else {
                ModelBackend::Gpu
            };
            if selected != expected {
                return Err(format!("selected model device unavailable: {id}"));
            }
        }
        if rgb.len() != w * h * 3 {
            return Err(format!(
                "RGB24 buffer size mismatch: got {}, expected {}",
                rgb.len(),
                w * h * 3
            ));
        }
        let s = self.scale;
        let sh = h * s;
        let sw = w * s;
        let options = crate::accelerator::options();
        // When running a fused NPU or GPU model graph on SD/DVD frames (up to 768x680),
        // running the whole frame as one graph avoids 36%+ halo recomputation,
        // eliminates tile-boundary seams, compiles only one graph, and reuses
        // thread-local frame scratch buffers with zero per-frame VirtualAlloc overhead.
        if (selected == ModelBackend::Npu || selected == ModelBackend::Gpu)
            && w.saturating_mul(h) <= 524_288
            && !self.layers.is_empty()
            && self.layers.last().map(|l| l.out_c) == Some(self.out_channels * s * s)
        {
            let device_used = std::sync::atomic::AtomicUsize::new(0);
            let cpu_used = std::sync::atomic::AtomicUsize::new(0);
            let device_errors = std::sync::Mutex::new(Vec::new());
            let npu_scope =
                (selected == ModelBackend::Npu).then(disc_os_ffi::compute::npu_session_scope);
            disc_os_ffi::compute::JOB_DEVICE.set(pinned.clone());

            let out_rgb = SR_SCRATCH.with_borrow_mut(|scratch| -> R<Vec<u8>> {
                ensure_f32_len(&mut scratch.in_chw, 3 * h * w);
                let hw = h * w;
                for y in 0..h {
                    for ix in 0..w {
                        let base = (y * w + ix) * 3;
                        let px = y * w + ix;
                        scratch.in_chw[px] = rgb[base] as f32 / 255.0;
                        scratch.in_chw[hw + px] = rgb[base + 1] as f32 / 255.0;
                        scratch.in_chw[2 * hw + px] = rgb[base + 2] as f32 / 255.0;
                    }
                }
                let last_out = self.layers.last().unwrap().out_c;
                let model_layers: Vec<disc_os_ffi::compute::ModelLayer<'_>> = self
                    .layers
                    .iter()
                    .map(|layer| disc_os_ffi::compute::ModelLayer {
                        weights: &layer.weights,
                        bias: &layer.bias,
                        prelu: layer.prelu.as_deref(),
                        in_channels: layer.in_c,
                        out_channels: layer.out_c,
                    })
                    .collect();
                let fused_ok = if selected == ModelBackend::Npu {
                    let ok = disc_os_ffi::compute::convolve_model_nhwc_f16_into(
                        &scratch.in_chw,
                        w,
                        h,
                        &model_layers,
                        self._in_channels,
                        last_out,
                        self.model_key,
                        &mut scratch.npu_in_f16,
                        &mut scratch.npu_out_f16,
                    )
                    .is_ok();
                    if ok {
                        device_used
                            .fetch_add(self.layers.len(), std::sync::atomic::Ordering::Relaxed);
                        ensure_f32_len(&mut scratch.shuffle_out, self.out_channels * sh * sw);
                        let lut = disc_os_ffi::compute::f16_to_f32_lut();
                        let s2 = s * s;
                        let out_c = self.out_channels;
                        let in_ref = scratch.in_chw.as_slice();
                        let nhwc_ref = scratch.npu_out_f16.as_slice();
                        let out_ptr = crate::media_pipeline::compute::SyncPtr(
                            scratch.shuffle_out.as_mut_ptr(),
                        );
                        let run_rows = |y0: usize, y1: usize| {
                            for y in y0..y1 {
                                let row_in = y * w;
                                for x in 0..w {
                                    let px = row_in + x;
                                    let base = px * last_out;
                                    for oc in 0..out_c {
                                        let skip = in_ref[oc * hw + px];
                                        let oc_off = oc * sh * sw;
                                        let c_base = base + oc * s2;
                                        for ry in 0..s {
                                            let dst_row = oc_off + (y * s + ry) * sw + x * s;
                                            let r_base = c_base + ry * s;
                                            for rx in 0..s {
                                                let v =
                                                    lut[usize::from(nhwc_ref[r_base + rx])] + skip;
                                                // SAFETY: row bands [y0*s..y1*s) are disjoint across tasks.
                                                unsafe {
                                                    *out_ptr.offset(dst_row + rx) = v;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        };
                        if h >= 32 {
                            let band = 16usize;
                            let bands = h.div_ceil(band);
                            crate::media_pipeline::compute::parallel_for(bands, |b| {
                                let y0 = b * band;
                                let y1 = (y0 + band).min(h);
                                run_rows(y0, y1);
                            });
                        } else {
                            run_rows(0, h);
                        }
                    }
                    ok
                } else {
                    match disc_os_ffi::compute::convolve_model_gpu(
                        &scratch.in_chw,
                        w,
                        h,
                        &model_layers,
                        self._in_channels,
                        last_out,
                        self.model_key,
                    ) {
                        Ok(gpu_out) => {
                            device_used
                                .fetch_add(self.layers.len(), std::sync::atomic::Ordering::Relaxed);
                            ensure_f32_len(&mut scratch.shuffle_out, self.out_channels * sh * sw);
                            let out_c = self.out_channels;
                            let in_ref = scratch.in_chw.as_slice();
                            let out_ptr = crate::media_pipeline::compute::SyncPtr(
                                scratch.shuffle_out.as_mut_ptr(),
                            );
                            let run_rows = |y0: usize, y1: usize| {
                                for oc in 0..out_c {
                                    let in_plane = &in_ref[oc * hw..(oc + 1) * hw];
                                    for ry in 0..s {
                                        for rx in 0..s {
                                            let ic = oc * s * s + ry * s + rx;
                                            let ic_plane = &gpu_out[ic * hw..(ic + 1) * hw];
                                            for y in y0..y1 {
                                                let oy = y * s + ry;
                                                let row_off = oc * sh * sw + oy * sw;
                                                let in_row = y * w;
                                                for x in 0..w {
                                                    let ox = x * s + rx;
                                                    // SAFETY: row bands [y0*s..y1*s) are disjoint across tasks.
                                                    unsafe {
                                                        *out_ptr.offset(row_off + ox) = ic_plane
                                                            [in_row + x]
                                                            + in_plane[in_row + x];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            };
                            if h >= 32 {
                                let band = 16usize;
                                let bands = h.div_ceil(band);
                                crate::media_pipeline::compute::parallel_for(bands, |b| {
                                    let y0 = b * band;
                                    let y1 = (y0 + band).min(h);
                                    run_rows(y0, y1);
                                });
                            } else {
                                run_rows(0, h);
                            }
                            true
                        }
                        Err(_) => false,
                    }
                };
                if !fused_ok {
                    scratch.shuffle_out = self.forward_chw(
                        &scratch.in_chw,
                        h,
                        w,
                        execution,
                        selected,
                        &device_used,
                        &cpu_used,
                        &device_errors,
                    );
                }

                let resized_slice: &[f32] = if sw == ow && sh == oh {
                    &scratch.shuffle_out
                } else {
                    bicubic_resize_chw_into(
                        &scratch.shuffle_out,
                        3,
                        sh,
                        sw,
                        oh,
                        ow,
                        &mut scratch.resize_tmp,
                        &mut scratch.resize_dst,
                    );
                    &scratch.resize_dst
                };

                let mut out_rgb = vec![0u8; ow * oh * 3];
                if oh >= 32 {
                    let band = 16usize;
                    let bands = oh.div_ceil(band);
                    let out_ptr = crate::media_pipeline::compute::SyncPtr(out_rgb.as_mut_ptr());
                    crate::media_pipeline::compute::parallel_for(bands, |b| {
                        let y0 = b * band;
                        let y1 = (y0 + band).min(oh);
                        for y in y0..y1 {
                            for ix in 0..ow {
                                let base = (y * ow + ix) * 3;
                                for ch in 0..3 {
                                    let v =
                                        (resized_slice[ch * oh * ow + y * ow + ix] * 255.0).round();
                                    // SAFETY: row bands [y0..y1) are disjoint across tasks.
                                    unsafe {
                                        *out_ptr.offset(base + ch) = v.clamp(0.0, 255.0) as u8;
                                    }
                                }
                            }
                        }
                    });
                } else {
                    for y in 0..oh {
                        for ix in 0..ow {
                            let base = (y * ow + ix) * 3;
                            for ch in 0..3 {
                                let v = (resized_slice[ch * oh * ow + y * ow + ix] * 255.0).round();
                                out_rgb[base + ch] = v.clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
                Ok(out_rgb)
            })?;

            if let Some(scope) = npu_scope {
                scope
                    .close()
                    .map_err(|e| format!("NPU session close failed: {e}"))?;
            }
            let device_dispatches = device_used.load(std::sync::atomic::Ordering::Relaxed);
            if pinned.is_some() {
                let errors = device_errors
                    .lock()
                    .map_err(|_| "model error receipt lock poisoned")?;
                if let Some(error) = errors.first() {
                    return Err(format!("selected model device failed convolution: {error}"));
                }
            }
            return Ok((
                out_rgb,
                ModelReceipt {
                    backend: if device_dispatches == 0 {
                        ModelBackend::Cpu
                    } else {
                        selected
                    },
                    device_dispatches,
                    cpu_precision: execution,
                    device_precision: if device_dispatches == 0 {
                        None
                    } else {
                        Some(match selected {
                            ModelBackend::Gpu if cfg!(target_os = "linux") => "FP32",
                            ModelBackend::Gpu | ModelBackend::Npu => "FP16",
                            ModelBackend::Dsp | ModelBackend::Cpu => "FP32",
                        })
                    },
                    cpu_dispatches: cpu_used.load(std::sync::atomic::Ordering::Relaxed),
                    errors: device_errors
                        .into_inner()
                        .map_err(|_| "model error receipt lock poisoned")?,
                },
            ));
        }

        let mut x = vec![0.0f32; 3 * h * w];
        for y in 0..h {
            for ix in 0..w {
                let base = (y * w + ix) * 3;
                x[y * w + ix] = rgb[base] as f32 / 255.0;
                x[h * w + y * w + ix] = rgb[base + 1] as f32 / 255.0;
                x[2 * h * w + y * w + ix] = rgb[base + 2] as f32 / 255.0;
            }
        }
        let mut y_out = vec![0.0f32; 3 * sh * sw];
        let tile = options.tile.max(1).min(w.max(h).max(1));
        let pad = options.halo.max(self.layers.len()).min(w.max(h));

        let mut tiles = Vec::new();
        let mut j = 0;
        while j < h {
            let mut i = 0;
            while i < w {
                tiles.push((j, i));
                i += tile;
            }
            j += tile;
        }

        // The worker count follows the cores the machine has and the
        // resident-memory ceiling the policy allows, measured against the
        // working set of one tile.
        let topology = SrTopology::discover();
        let patch_w = tile.saturating_add(pad.saturating_mul(2)).min(w);
        let patch_h = tile.saturating_add(pad.saturating_mul(2)).min(h);
        let bytes_per_tile = (3 + 2 * self.channels + self.out_channels * s * s)
            .saturating_mul(patch_w)
            .saturating_mul(patch_h)
            .saturating_mul(std::mem::size_of::<f32>());
        let max_workers = topology.workers(tiles.len(), bytes_per_tile).max(1);

        let device_used = std::sync::atomic::AtomicUsize::new(0);
        let cpu_used = std::sync::atomic::AtomicUsize::new(0);
        let device_errors = std::sync::Mutex::new(Vec::new());
        let process_tiles = |chunk: &[(usize, usize)], device: Option<String>| {
            disc_os_ffi::compute::JOB_DEVICE.set(device);
            let mut local = Vec::with_capacity(chunk.len());
            for &(j, i) in chunk {
                let a = j.saturating_sub(pad);
                let b = i.saturating_sub(pad);
                let c = (j + tile).min(h);
                let d = (i + tile).min(w);
                let c_pad = (c + pad).min(h);
                let d_pad = (d + pad).min(w);
                let th = c_pad - a;
                let tw = d_pad - b;
                let mut patch = vec![0.0f32; 3 * th * tw];
                for ch in 0..3 {
                    for py in 0..th {
                        let src_row = ch * h * w + (a + py) * w + b;
                        let dst_row = ch * th * tw + py * tw;
                        patch[dst_row..dst_row + tw].copy_from_slice(&x[src_row..src_row + tw]);
                    }
                }
                let out_patch = self.forward_chw(
                    &patch,
                    th,
                    tw,
                    execution,
                    selected,
                    &device_used,
                    &cpu_used,
                    &device_errors,
                );
                // Crop valid region
                let crop_h = (c - j) * s;
                let crop_w = (d - i) * s;
                let oy0 = (j - a) * s;
                let ox0 = (i - b) * s;
                let p_sw = tw * s;
                let p_sh = th * s;
                let mut cropped = vec![0.0f32; 3 * crop_h * crop_w];
                for ch in 0..3 {
                    for py in 0..crop_h {
                        let src_row = ch * p_sh * p_sw + (oy0 + py) * p_sw + ox0;
                        let dst_row = ch * crop_h * crop_w + py * crop_w;
                        cropped[dst_row..dst_row + crop_w]
                            .copy_from_slice(&out_patch[src_row..src_row + crop_w]);
                    }
                }
                local.push((j * s, i * s, crop_h, crop_w, cropped));
            }
            local
        };
        let results: R<Vec<(usize, usize, usize, usize, Vec<f32>)>> =
            if selected == ModelBackend::Npu {
                // The HTP provider serves one thread-local session and compiles a
                // graph per layer. Running the whole model on the calling thread
                // inside one session scope keeps those compiled layer graphs alive
                // across tiles and, when the engine holds its scope, across frames.
                let scope = disc_os_ffi::compute::npu_session_scope();
                let local = process_tiles(&tiles, pinned.clone());
                scope
                    .close()
                    .map_err(|e| format!("NPU session close failed: {e}"))?;
                Ok(local)
            } else {
                std::thread::scope(|scope| {
                    let chunk_size = (tiles.len() + max_workers - 1) / max_workers.max(1);
                    let mut handles = Vec::new();
                    for chunk in tiles.chunks(chunk_size.max(1)) {
                        let process_tiles = &process_tiles;
                        let device = pinned.clone();
                        handles.push(scope.spawn(move || process_tiles(chunk, device)));
                    }
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join()
                                .map_err(|_| "model upscale worker panicked".to_owned())
                        })
                        .collect::<R<Vec<_>>>()
                        .map(|parts| parts.into_iter().flatten().collect())
                })
            };

        for (y0, x0, ch_h, ch_w, patch) in results? {
            for ch in 0..3 {
                for py in 0..ch_h {
                    let src_row = ch * ch_h * ch_w + py * ch_w;
                    let dst_row = ch * sh * sw + (y0 + py) * sw + x0;
                    y_out[dst_row..dst_row + ch_w].copy_from_slice(&patch[src_row..src_row + ch_w]);
                }
            }
        }

        let resized = if sw == ow && sh == oh {
            y_out
        } else {
            bicubic_resize_chw(&y_out, 3, sh, sw, oh, ow)
        };

        let mut out_rgb = vec![0u8; ow * oh * 3];
        if oh >= 32 {
            let band = 16usize;
            let bands = oh.div_ceil(band);
            let out_ptr = crate::media_pipeline::compute::SyncPtr(out_rgb.as_mut_ptr());
            let resized_ref = &resized;
            crate::media_pipeline::compute::parallel_for(bands, |b| {
                let y0 = b * band;
                let y1 = (y0 + band).min(oh);
                for y in y0..y1 {
                    for ix in 0..ow {
                        let base = (y * ow + ix) * 3;
                        for ch in 0..3 {
                            let v = (resized_ref[ch * oh * ow + y * ow + ix] * 255.0).round();
                            // SAFETY: row bands [y0..y1) are disjoint across tasks.
                            unsafe {
                                *out_ptr.offset(base + ch) = v.clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
            });
        } else {
            for y in 0..oh {
                for ix in 0..ow {
                    let base = (y * ow + ix) * 3;
                    for ch in 0..3 {
                        let v = (resized[ch * oh * ow + y * ow + ix] * 255.0).round();
                        out_rgb[base + ch] = v.clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        let device_dispatches = device_used.load(std::sync::atomic::Ordering::Relaxed);
        if pinned.is_some() {
            let errors = device_errors
                .lock()
                .map_err(|_| "model error receipt lock poisoned")?;
            if let Some(error) = errors.first() {
                return Err(format!("selected model device failed convolution: {error}"));
            }
        }
        Ok((
            out_rgb,
            ModelReceipt {
                backend: if device_dispatches == 0 {
                    ModelBackend::Cpu
                } else {
                    selected
                },
                device_dispatches,
                cpu_precision: execution,
                device_precision: if device_dispatches == 0 {
                    None
                } else {
                    Some(match selected {
                        ModelBackend::Gpu if cfg!(target_os = "linux") => "FP32",
                        ModelBackend::Gpu | ModelBackend::Npu => "FP16",
                        ModelBackend::Dsp | ModelBackend::Cpu => "FP32",
                    })
                },
                cpu_dispatches: cpu_used.load(std::sync::atomic::Ordering::Relaxed),
                errors: device_errors
                    .into_inner()
                    .map_err(|_| "model error receipt lock poisoned")?,
            },
        ))
    }

    fn forward_chw(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        execution: Execution,
        selected: ModelBackend,
        device_used: &std::sync::atomic::AtomicUsize,
        cpu_used: &std::sync::atomic::AtomicUsize,
        device_errors: &std::sync::Mutex<Vec<String>>,
    ) -> Vec<f32> {
        let s = self.scale;
        let out_c = self.out_channels;
        let sh = h * s;
        let sw = w * s;
        let last_out = self
            .layers
            .last()
            .map(|l| l.out_c)
            .unwrap_or(self.out_channels);

        if selected == ModelBackend::Npu && !self.layers.is_empty() && last_out == out_c * s * s {
            let model_layers: Vec<disc_os_ffi::compute::ModelLayer<'_>> = self
                .layers
                .iter()
                .map(|layer| disc_os_ffi::compute::ModelLayer {
                    weights: &layer.weights,
                    bias: &layer.bias,
                    prelu: layer.prelu.as_deref(),
                    in_channels: layer.in_c,
                    out_channels: layer.out_c,
                })
                .collect();
            if let Ok(nhwc_f16) = disc_os_ffi::compute::convolve_model_nhwc_f16(
                input,
                w,
                h,
                &model_layers,
                self._in_channels,
                last_out,
                self.model_key,
            ) {
                device_used.fetch_add(self.layers.len(), std::sync::atomic::Ordering::Relaxed);
                // Fused NHWC FP16 LUT unpack + PixelShuffle(scale) + nearest-neighbor residual skip.
                // Each pixel's 48 channels sit contiguously in L1 cache and write directly into
                // the upscaled CHW planes with zero intermediate 66 MB CHW float buffer.
                let lut = disc_os_ffi::compute::f16_to_f32_lut();
                let mut out = vec![0.0f32; out_c * sh * sw];
                let hw = h * w;
                let s2 = s * s;
                let out_ptr = crate::media_pipeline::compute::SyncPtr(out.as_mut_ptr());
                let run_rows = |y0: usize, y1: usize| {
                    for y in y0..y1 {
                        let row_in = y * w;
                        for x in 0..w {
                            let px = row_in + x;
                            let base = px * last_out;
                            for oc in 0..out_c {
                                let skip = input[oc * hw + px];
                                let oc_off = oc * sh * sw;
                                let c_base = base + oc * s2;
                                for ry in 0..s {
                                    let dst_row = oc_off + (y * s + ry) * sw + x * s;
                                    let r_base = c_base + ry * s;
                                    for rx in 0..s {
                                        let v = lut[usize::from(nhwc_f16[r_base + rx])] + skip;
                                        // SAFETY: row bands [y0*s..y1*s) are disjoint across tasks.
                                        unsafe {
                                            *out_ptr.offset(dst_row + rx) = v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                };
                if h >= 32 {
                    let band = 16usize;
                    let bands = h.div_ceil(band);
                    crate::media_pipeline::compute::parallel_for(bands, |b| {
                        let y0 = b * band;
                        let y1 = (y0 + band).min(h);
                        run_rows(y0, y1);
                    });
                } else {
                    run_rows(0, h);
                }
                return out;
            }
        }

        // Fused GPU path (Windows GPU or Linux CUDA; discrete and integrated
        // GPUs): runs all 34 layers
        // in GPU VRAM with zero per-layer CPU round-trips.
        if selected == ModelBackend::Gpu && !self.layers.is_empty() {
            let model_layers: Vec<disc_os_ffi::compute::ModelLayer<'_>> = self
                .layers
                .iter()
                .map(|layer| disc_os_ffi::compute::ModelLayer {
                    weights: &layer.weights,
                    bias: &layer.bias,
                    prelu: layer.prelu.as_deref(),
                    in_channels: layer.in_c,
                    out_channels: layer.out_c,
                })
                .collect();
            if let Ok(gpu_out) = disc_os_ffi::compute::convolve_model_gpu(
                input,
                w,
                h,
                &model_layers,
                self._in_channels,
                last_out,
                self.model_key,
            ) {
                device_used.fetch_add(self.layers.len(), std::sync::atomic::Ordering::Relaxed);
                let mut out = vec![0.0f32; out_c * sh * sw];
                if h >= 32 {
                    let band = 16usize;
                    let bands = h.div_ceil(band);
                    let out_ptr = crate::media_pipeline::compute::SyncPtr(out.as_mut_ptr());
                    let cur_ref = &gpu_out;
                    crate::media_pipeline::compute::parallel_for(bands, |b| {
                        let y0 = b * band;
                        let y1 = (y0 + band).min(h);
                        for oc in 0..out_c {
                            let in_plane = &input[oc * h * w..(oc + 1) * h * w];
                            for ry in 0..s {
                                for rx in 0..s {
                                    let ic = oc * s * s + ry * s + rx;
                                    let ic_plane = &cur_ref[ic * h * w..(ic + 1) * h * w];
                                    for y in y0..y1 {
                                        let oy = y * s + ry;
                                        let row_off = oc * sh * sw + oy * sw;
                                        let in_row = y * w;
                                        for x in 0..w {
                                            let ox = x * s + rx;
                                            // SAFETY: row bands [y0*s..y1*s) are disjoint across tasks.
                                            unsafe {
                                                *out_ptr.offset(row_off + ox) =
                                                    ic_plane[in_row + x] + in_plane[in_row + x];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    });
                } else {
                    for oc in 0..out_c {
                        for ry in 0..s {
                            for rx in 0..s {
                                let ic = oc * s * s + ry * s + rx;
                                let ic_plane = &gpu_out[ic * h * w..(ic + 1) * h * w];
                                let in_plane = &input[oc * h * w..(oc + 1) * h * w];
                                for y in 0..h {
                                    let oy = y * s + ry;
                                    for x in 0..w {
                                        let ox = x * s + rx;
                                        out[oc * sh * sw + oy * sw + ox] =
                                            ic_plane[y * w + x] + in_plane[y * w + x];
                                    }
                                }
                            }
                        }
                    }
                }
                return out;
            }
        }

        let mut cur = input.to_vec();
        for layer in &self.layers {
            let cpu = || match execution {
                Execution::Float => conv3x3_winograd(&cur, layer, h, w),
                Execution::Integer => conv3x3_integer(&cur, layer, h, w),
            };
            cur = if selected != ModelBackend::Cpu {
                match model_convolution(&cur, layer, w, h, selected) {
                    Ok(mut output) => {
                        for (channel, plane) in output.chunks_exact_mut(h * w).enumerate() {
                            for value in plane {
                                *value += layer.bias[channel];
                            }
                        }
                        apply_prelu(&mut output, layer, h * w);
                        device_used.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        output
                    }
                    Err(error) => {
                        cpu_used.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if let Ok(mut errors) = device_errors.lock() {
                            if errors.is_empty() {
                                errors.push(error);
                            }
                        }
                        cpu()
                    }
                }
            } else {
                cpu_used.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                cpu()
            };
        }
        // PixelShuffle(scale) + nearest-neighbor residual skip from input
        let mut out = vec![0.0f32; out_c * sh * sw];
        if h >= 32 {
            let band = 16usize;
            let bands = h.div_ceil(band);
            let out_ptr = crate::media_pipeline::compute::SyncPtr(out.as_mut_ptr());
            let cur_ref = &cur;
            crate::media_pipeline::compute::parallel_for(bands, |b| {
                let y0 = b * band;
                let y1 = (y0 + band).min(h);
                for oc in 0..out_c {
                    let in_plane = &input[oc * h * w..(oc + 1) * h * w];
                    for ry in 0..s {
                        for rx in 0..s {
                            let ic = oc * s * s + ry * s + rx;
                            let ic_plane = &cur_ref[ic * h * w..(ic + 1) * h * w];
                            for y in y0..y1 {
                                let oy = y * s + ry;
                                let row_off = oc * sh * sw + oy * sw;
                                let in_row = y * w;
                                for x in 0..w {
                                    let ox = x * s + rx;
                                    // SAFETY: row ranges [y0*s..y1*s) are disjoint across tasks.
                                    unsafe {
                                        *out_ptr.offset(row_off + ox) =
                                            ic_plane[in_row + x] + in_plane[in_row + x];
                                    }
                                }
                            }
                        }
                    }
                }
            });
        } else {
            for oc in 0..out_c {
                for ry in 0..s {
                    for rx in 0..s {
                        let ic = oc * s * s + ry * s + rx;
                        let ic_plane = &cur[ic * h * w..(ic + 1) * h * w];
                        let in_plane = &input[oc * h * w..(oc + 1) * h * w];
                        for y in 0..h {
                            let oy = y * s + ry;
                            for x in 0..w {
                                let ox = x * s + rx;
                                out[oc * sh * sw + oy * sw + ox] =
                                    ic_plane[y * w + x] + in_plane[y * w + x];
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

/// Which convolution the engine runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Execution {
    /// The float weights.
    Float,
    /// The byte weights and the integer accumulation.
    Integer,
}

/// The Winograd transform of a 3x3 convolution over 2x2 output tiles.
///
/// The transform has four stages: the input window is multiplied by B
/// transposed on both sides, the kernel is multiplied by G and G
/// transposed, the sixteen products of every tile are accumulated across
/// the input channels, and the result is multiplied by A transposed on both
/// sides. The sixteen products of a tile replace the thirty-six products a
/// direct 3x3 convolution would need for the same tile.
const WINOGRAD_G: [[f32; 3]; 4] = [
    [1.0, 0.0, 0.0],
    [0.5, 0.5, 0.5],
    [0.5, -0.5, 0.5],
    [0.0, 0.0, 1.0],
];

const WINOGRAD_A_T: [[f32; 4]; 2] = [[1.0, 1.0, 1.0, 0.0], [0.0, 1.0, -1.0, -1.0]];

/// The number of tiles the convolution core keeps in flight. The
/// accumulators of one block are sixteen values per output channel per
/// tile, which keeps the block inside the cache of a core.
const WINOGRAD_BLOCK: usize = 64;

/// The Winograd input transform of one 4x4 window: B transposed, times the
/// window, times B. The sparse form of the transform costs thirty-two
/// additions per window.
fn winograd_transform_input(window: &[f32; 16], out: &mut [f32; 16]) {
    // The columns: B transposed stands on the left of the window, so every
    // column is read across the rows.
    let mut columns = [0.0f32; 16];
    for c in 0..4 {
        let first = window[c];
        let second = window[4 + c];
        let third = window[8 + c];
        let fourth = window[12 + c];
        columns[c] = first - third;
        columns[4 + c] = second + third;
        columns[8 + c] = third - second;
        columns[12 + c] = second - fourth;
    }
    // The rows: B stands on the right of the window, so every row is read
    // across the columns.
    for r in 0..4 {
        let row = &columns[r * 4..r * 4 + 4];
        out[r * 4] = row[0] - row[2];
        out[r * 4 + 1] = row[1] + row[2];
        out[r * 4 + 2] = row[2] - row[1];
        out[r * 4 + 3] = row[1] - row[3];
    }
}

/// The Winograd weight transform of one 3x3 kernel: G, times the kernel,
/// times G transposed.
fn winograd_transform_weight(kernel: &[f32; 9], out: &mut [f32; 16]) {
    let mut rows = [0.0f32; 12];
    for j in 0..3 {
        let first = kernel[j];
        let second = kernel[3 + j];
        let third = kernel[6 + j];
        rows[j] = first;
        rows[3 + j] = (first + second + third) * 0.5;
        rows[6 + j] = (first - second + third) * 0.5;
        rows[9 + j] = third;
    }
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0.0f32;
            for k in 0..3 {
                acc += rows[i * 3 + k] * WINOGRAD_G[j][k];
            }
            out[i * 4 + j] = acc;
        }
    }
}

/// The weights of every convolution in the Winograd domain.
fn winograd_weights(weight: &[f32], out_c: usize, in_c: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_c * in_c * 16];
    let mut kernel = [0.0f32; 9];
    let mut transformed = [0.0f32; 16];
    for oc in 0..out_c {
        for ic in 0..in_c {
            let base = (oc * in_c + ic) * 9;
            kernel.copy_from_slice(&weight[base..base + 9]);
            winograd_transform_weight(&kernel, &mut transformed);
            let dst = (oc * in_c + ic) * 16;
            out[dst..dst + 16].copy_from_slice(&transformed);
        }
    }
    out
}

/// The weights of every convolution as signed bytes, with one scale per
/// output channel.
fn quantize_weights(weight: &[f32], out_c: usize, in_c: usize) -> QuantizedLayer {
    let mut weights = vec![0i8; out_c * in_c * 9];
    let mut scales = vec![0.0f32; out_c];
    for oc in 0..out_c {
        let base = oc * in_c * 9;
        let mut peak = 0.0f32;
        for value in &weight[base..base + in_c * 9] {
            peak = peak.max(value.abs());
        }
        let scale = if peak > 0.0 { peak / 127.0 } else { 1.0 };
        scales[oc] = scale;
        for index in 0..in_c * 9 {
            let step = (weight[base + index] / scale).round().clamp(-127.0, 127.0);
            weights[base + index] = step as i8;
        }
    }
    QuantizedLayer { weights, scales }
}

/// SIMD-accelerated fused multiply-add row: `acc[i] += u * src[i]`.
/// Uses runtime-dispatched AVX2+FMA on x86_64 (Surface Pro 3 Haswell+ and
/// modern desktop CPUs) and NEON FMA on aarch64, with scalar fallback.
#[inline]
fn winograd_fma_row(acc: &mut [f32], src: &[f32], u: f32) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature detection above confirmed AVX2 + FMA support.
            unsafe { winograd_fma_row_avx2(acc, src, u) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { winograd_fma_row_neon(acc, src, u) };
        return;
    }
    #[allow(unreachable_code)]
    for (a, &v) in acc.iter_mut().zip(src.iter()) {
        *a += u * v;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn winograd_fma_row_avx2(acc: &mut [f32], src: &[f32], u: f32) {
    use std::arch::x86_64::*;
    let vu = _mm256_set1_ps(u);
    let len = acc.len();
    let mut i = 0usize;
    let a_ptr = acc.as_mut_ptr();
    let s_ptr = src.as_ptr();
    while i + 8 <= len {
        let va = _mm256_loadu_ps(a_ptr.add(i));
        let vs = _mm256_loadu_ps(s_ptr.add(i));
        let vr = _mm256_fmadd_ps(vu, vs, va);
        _mm256_storeu_ps(a_ptr.add(i), vr);
        i += 8;
    }
    while i < len {
        *a_ptr.add(i) += u * *s_ptr.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn winograd_fma_row_neon(acc: &mut [f32], src: &[f32], u: f32) {
    use std::arch::aarch64::*;
    let vu = vdupq_n_f32(u);
    let len = acc.len();
    let mut i = 0usize;
    let a_ptr = acc.as_mut_ptr();
    let s_ptr = src.as_ptr();
    while i + 4 <= len {
        let va = vld1q_f32(a_ptr.add(i));
        let vs = vld1q_f32(s_ptr.add(i));
        let vr = vfmaq_f32(va, vs, vu);
        vst1q_f32(a_ptr.add(i), vr);
        i += 4;
    }
    while i < len {
        *a_ptr.add(i) += u * *s_ptr.add(i);
        i += 1;
    }
}

/// The 3x3 convolution with one pixel of zero padding, computed with the
/// Winograd transform.
///
/// The tiles are blocked so the accumulators stay in the cache, and every
/// accumulation walks the tile axis in unit steps, so the compiler lays the
/// loop out for the vector units the processor has.
fn conv3x3_winograd(input: &[f32], layer: &ConvLayer, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; layer.out_c * hw];
    if hw == 0 {
        return out;
    }
    let tiles_x = w.div_ceil(2);
    let tiles_y = h.div_ceil(2);
    let tiles = tiles_x * tiles_y;
    let pw = 2 * tiles_x + 2;
    let ph = 2 * tiles_y + 2;

    // The padded planes the tiles read: a zero ring around every plane, so
    // the window of a tile never needs a bounds check.
    let mut padded = vec![0.0f32; layer.in_c * ph * pw];
    for ic in 0..layer.in_c {
        let src = &input[ic * hw..(ic + 1) * hw];
        let dst = &mut padded[ic * ph * pw..(ic + 1) * ph * pw];
        for y in 0..h {
            let row = (y + 1) * pw + 1;
            dst[row..row + w].copy_from_slice(&src[y * w..y * w + w]);
        }
    }

    let block = WINOGRAD_BLOCK.min(tiles);
    let mut acc = vec![0.0f32; layer.out_c * 16 * block];
    let mut transformed = vec![0.0f32; 16 * block];
    let mut carried = vec![0.0f32; 8 * block];
    let mut result = vec![0.0f32; 4 * block];

    let mut first = 0usize;
    while first < tiles {
        let len = (tiles - first).min(block);
        for value in acc.iter_mut() {
            *value = 0.0;
        }
        for ic in 0..layer.in_c {
            // The transformed input of the block: sixteen values per tile.
            let plane = &padded[ic * ph * pw..(ic + 1) * ph * pw];
            for slot in 0..len {
                let tile = first + slot;
                let ty = tile / tiles_x;
                let tx = tile % tiles_x;
                let mut window = [0.0f32; 16];
                for r in 0..4 {
                    let row = (2 * ty + r) * pw + 2 * tx;
                    window[r * 4..r * 4 + 4].copy_from_slice(&plane[row..row + 4]);
                }
                let mut v = [0.0f32; 16];
                winograd_transform_input(&window, &mut v);
                for k in 0..16 {
                    transformed[k * block + slot] = v[k];
                }
            }
            // The accumulation across the input channels (AVX2+FMA / NEON SIMD).
            for oc in 0..layer.out_c {
                let weights = &layer.winograd[(oc * layer.in_c + ic) * 16..][..16];
                for k in 0..16 {
                    let u = weights[k];
                    let acc_row = &mut acc[(oc * 16 + k) * block..][..len];
                    let v_row = &transformed[k * block..][..len];
                    winograd_fma_row(acc_row, v_row, u);
                }
            }
        }
        // The output transform: A transposed, times the products, times A.
        for oc in 0..layer.out_c {
            for value in carried.iter_mut() {
                *value = 0.0;
            }
            for i in 0..2 {
                for j in 0..4 {
                    let out_row = &mut carried[(i * 4 + j) * block..][..len];
                    for k in 0..4 {
                        let a = WINOGRAD_A_T[i][k];
                        let m_row = &acc[(oc * 16 + k * 4 + j) * block..][..len];
                        for (o, m) in out_row.iter_mut().zip(m_row.iter()) {
                            *o += a * *m;
                        }
                    }
                }
            }
            for value in result.iter_mut() {
                *value = 0.0;
            }
            for i in 0..2 {
                for j in 0..2 {
                    let out_row = &mut result[(i * 2 + j) * block..][..len];
                    for k in 0..4 {
                        let a = WINOGRAD_A_T[j][k];
                        let c_row = &carried[(i * 4 + k) * block..][..len];
                        for (o, c) in out_row.iter_mut().zip(c_row.iter()) {
                            *o += a * *c;
                        }
                    }
                }
            }
            // The tiles back into the plane of the output channel.
            let bias = layer.bias[oc];
            let out_plane = &mut out[oc * hw..(oc + 1) * hw];
            for slot in 0..len {
                let tile = first + slot;
                let ty = tile / tiles_x;
                let tx = tile % tiles_x;
                for i in 0..2 {
                    let y = 2 * ty + i;
                    if y >= h {
                        continue;
                    }
                    for j in 0..2 {
                        let x = 2 * tx + j;
                        if x >= w {
                            continue;
                        }
                        out_plane[y * w + x] = result[(i * 2 + j) * block + slot] + bias;
                    }
                }
            }
        }
        first += len;
    }

    apply_prelu(&mut out, layer, h * w);
    out
}

/// The 3x3 convolution with one pixel of zero padding, computed with the
/// byte weights: the activations are quantized to bytes, the products
/// accumulate in integers, and the result is scaled back into the float
/// domain. The weights are a quarter of the size of the float weights, so
/// the working set of a wide model stays inside the cache.
fn conv3x3_integer(input: &[f32], layer: &ConvLayer, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; layer.out_c * hw];
    if hw == 0 {
        return out;
    }
    // The activation scale: the largest magnitude in the tensor.
    let mut peak = 0.0f32;
    for value in input {
        peak = peak.max(value.abs());
    }
    let scale = if peak > 0.0 { peak / 127.0 } else { 1.0 };

    // The padded byte planes the taps read.
    let pw = w + 2;
    let ph = h + 2;
    let mut padded = vec![0i8; layer.in_c * ph * pw];
    for ic in 0..layer.in_c {
        let src = &input[ic * hw..(ic + 1) * hw];
        let dst = &mut padded[ic * ph * pw..(ic + 1) * ph * pw];
        for y in 0..h {
            let row = (y + 1) * pw + 1;
            for x in 0..w {
                dst[row + x] = (src[y * w + x] / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    // The accumulation: the nine taps of every channel pair, walked along a
    // row in unit steps.
    let mut acc = vec![0i32; layer.out_c * hw];
    for oc in 0..layer.out_c {
        for ic in 0..layer.in_c {
            let weights = &layer.quant.weights[(oc * layer.in_c + ic) * 9..][..9];
            let plane = &padded[ic * ph * pw..];
            for tap in 0..9 {
                let q = weights[tap] as i32;
                if q == 0 {
                    continue;
                }
                let up = tap / 3;
                let right = tap % 3;
                for y in 0..h {
                    let src = (y + up) * pw + right;
                    let out_row = &mut acc[oc * hw + y * w..][..w];
                    let plane_row = &plane[src..][..w];
                    for (a, p) in out_row.iter_mut().zip(plane_row.iter()) {
                        *a += q * (*p as i32);
                    }
                }
            }
        }
    }

    for oc in 0..layer.out_c {
        let factor = layer.quant.scales[oc] * scale;
        let bias = layer.bias[oc];
        let out_plane = &mut out[oc * hw..(oc + 1) * hw];
        let acc_plane = &acc[oc * hw..(oc + 1) * hw];
        for (o, a) in out_plane.iter_mut().zip(acc_plane.iter()) {
            *o = (*a as f32) * factor + bias;
        }
    }
    apply_prelu(&mut out, layer, hw);
    out
}

/// The activation the layer applies after its convolution.
fn apply_prelu(out: &mut [f32], layer: &ConvLayer, hw: usize) {
    let Some(alpha) = &layer.prelu else {
        return;
    };
    for oc in 0..layer.out_c {
        let a = if alpha.len() == 1 {
            alpha[0]
        } else {
            alpha[oc]
        };
        for value in out[oc * hw..(oc + 1) * hw].iter_mut() {
            if *value < 0.0 {
                *value *= a;
            }
        }
    }
}

fn cubic_weight(t: f32) -> f32 {
    let x = t.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

pub(crate) fn bicubic_tile_chw(
    plane: &[f32],
    sw: usize,
    sh: usize,
    scale: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    dst: &mut [f32],
    stride: usize,
) {
    let dw = sw * scale;
    let dh = sh * scale;
    let tile_w = tw * scale;
    let tile_h = th * scale;
    for y in 0..tile_h {
        let gy = ((y0 * scale + y) as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5;
        let iy = gy.floor() as isize;
        for x in 0..tile_w {
            let gx = ((x0 * scale + x) as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
            let ix = gx.floor() as isize;
            let mut sum = 0.0;
            let mut weights = 0.0;
            for ky in -1..=2 {
                let py = (iy + ky).clamp(0, sh as isize - 1) as usize;
                let wy = cubic_weight(gy - (iy + ky) as f32);
                for kx in -1..=2 {
                    let px = (ix + kx).clamp(0, sw as isize - 1) as usize;
                    let weight = wy * cubic_weight(gx - (ix + kx) as f32);
                    sum += plane[py * sw + px] * weight;
                    weights += weight;
                }
            }
            dst[y * stride + x] = if weights != 0.0 { sum / weights } else { sum };
        }
    }
}

#[derive(Default)]
struct SrFrameScratch {
    in_chw: Vec<f32>,
    npu_in_f16: Vec<u16>,
    npu_out_f16: Vec<u16>,
    shuffle_out: Vec<f32>,
    resize_tmp: Vec<f32>,
    resize_dst: Vec<f32>,
}

thread_local! {
    static SR_SCRATCH: std::cell::RefCell<SrFrameScratch> =
        std::cell::RefCell::new(SrFrameScratch::default());
}

fn ensure_f32_len(buf: &mut Vec<f32>, len: usize) {
    if buf.len() != len {
        buf.resize(len, 0.0);
    }
}

fn bicubic_resize_chw_into(
    src: &[f32],
    channels: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    tmp: &mut Vec<f32>,
    dst: &mut Vec<f32>,
) {
    ensure_f32_len(dst, channels * dh * dw);
    if channels == 0 || sh == 0 || sw == 0 || dh == 0 || dw == 0 {
        dst.fill(0.0);
        return;
    }
    let sx_ratio = sw as f32 / dw as f32;
    let sy_ratio = sh as f32 / dh as f32;
    let build_taps = |src_len: usize, dst_len: usize, ratio: f32| -> Vec<([usize; 4], [f32; 4])> {
        let max_idx = src_len as isize - 1;
        let mut taps = Vec::with_capacity(dst_len);
        for d in 0..dst_len {
            let g = (d as f32 + 0.5) * ratio - 0.5;
            let i = g.floor() as isize;
            let mut idx = [0usize; 4];
            let mut wt = [0.0f32; 4];
            let mut wsum = 0.0f32;
            for (slot, k) in (-1..=2).enumerate() {
                idx[slot] = (i + k).clamp(0, max_idx) as usize;
                let w = cubic_weight(g - (i + k) as f32);
                wt[slot] = w;
                wsum += w;
            }
            if wsum != 0.0 {
                let inv = 1.0 / wsum;
                for w in &mut wt {
                    *w *= inv;
                }
            }
            taps.push((idx, wt));
        }
        taps
    };
    let x_taps = build_taps(sw, dw, sx_ratio);
    let y_taps = build_taps(sh, dh, sy_ratio);

    ensure_f32_len(tmp, channels * sh * dw);
    if sh >= 32 {
        let band = 16usize;
        let bands = sh.div_ceil(band);
        let tmp_ptr = crate::media_pipeline::compute::SyncPtr(tmp.as_mut_ptr());
        crate::media_pipeline::compute::parallel_for(bands, |b| {
            let y0 = b * band;
            let y1 = (y0 + band).min(sh);
            for ch in 0..channels {
                let s_plane = &src[ch * sh * sw..(ch + 1) * sh * sw];
                let t_base = ch * sh * dw;
                for y in y0..y1 {
                    let s_row = &s_plane[y * sw..(y + 1) * sw];
                    let t_row = t_base + y * dw;
                    for (x, &(idx, wt)) in x_taps.iter().enumerate() {
                        let sum = s_row[idx[0]] * wt[0]
                            + s_row[idx[1]] * wt[1]
                            + s_row[idx[2]] * wt[2]
                            + s_row[idx[3]] * wt[3];
                        // SAFETY: row bands [y0..y1) are disjoint across tasks.
                        unsafe {
                            *tmp_ptr.offset(t_row + x) = sum;
                        }
                    }
                }
            }
        });
    } else {
        for ch in 0..channels {
            let s_plane = &src[ch * sh * sw..(ch + 1) * sh * sw];
            let t_plane = &mut tmp[ch * sh * dw..(ch + 1) * sh * dw];
            for y in 0..sh {
                let s_row = &s_plane[y * sw..(y + 1) * sw];
                let t_row = &mut t_plane[y * dw..(y + 1) * dw];
                for (x, &(idx, wt)) in x_taps.iter().enumerate() {
                    t_row[x] = s_row[idx[0]] * wt[0]
                        + s_row[idx[1]] * wt[1]
                        + s_row[idx[2]] * wt[2]
                        + s_row[idx[3]] * wt[3];
                }
            }
        }
    }

    if dh >= 32 {
        let band = 16usize;
        let bands = dh.div_ceil(band);
        let dst_ptr = crate::media_pipeline::compute::SyncPtr(dst.as_mut_ptr());
        let tmp_ref = tmp.as_slice();
        crate::media_pipeline::compute::parallel_for(bands, |b| {
            let y0 = b * band;
            let y1 = (y0 + band).min(dh);
            for ch in 0..channels {
                let t_plane = &tmp_ref[ch * sh * dw..(ch + 1) * sh * dw];
                let d_base = ch * dh * dw;
                for y in y0..y1 {
                    let (idx, wt) = y_taps[y];
                    let r0 = &t_plane[idx[0] * dw..(idx[0] + 1) * dw];
                    let r1 = &t_plane[idx[1] * dw..(idx[1] + 1) * dw];
                    let r2 = &t_plane[idx[2] * dw..(idx[2] + 1) * dw];
                    let r3 = &t_plane[idx[3] * dw..(idx[3] + 1) * dw];
                    let d_row = d_base + y * dw;
                    let (w0, w1, w2, w3) = (wt[0], wt[1], wt[2], wt[3]);
                    for x in 0..dw {
                        let sum = r0[x] * w0 + r1[x] * w1 + r2[x] * w2 + r3[x] * w3;
                        // SAFETY: row bands [y0..y1) are disjoint across tasks.
                        unsafe {
                            *dst_ptr.offset(d_row + x) = sum;
                        }
                    }
                }
            }
        });
    } else {
        for ch in 0..channels {
            let t_plane = &tmp[ch * sh * dw..(ch + 1) * sh * dw];
            let d_plane = &mut dst[ch * dh * dw..(ch + 1) * dh * dw];
            for y in 0..dh {
                let (idx, wt) = y_taps[y];
                let r0 = &t_plane[idx[0] * dw..(idx[0] + 1) * dw];
                let r1 = &t_plane[idx[1] * dw..(idx[1] + 1) * dw];
                let r2 = &t_plane[idx[2] * dw..(idx[2] + 1) * dw];
                let r3 = &t_plane[idx[3] * dw..(idx[3] + 1) * dw];
                let d_row = &mut d_plane[y * dw..(y + 1) * dw];
                let (w0, w1, w2, w3) = (wt[0], wt[1], wt[2], wt[3]);
                for x in 0..dw {
                    d_row[x] = r0[x] * w0 + r1[x] * w1 + r2[x] * w2 + r3[x] * w3;
                }
            }
        }
    }
}

pub fn bicubic_resize_chw(
    src: &[f32],
    channels: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
) -> Vec<f32> {
    let mut tmp = Vec::new();
    let mut dst = Vec::new();
    bicubic_resize_chw_into(src, channels, sh, sw, dh, dw, &mut tmp, &mut dst);
    dst
}

/// The difference, in levels, below which a pixel counts as still.
const STILL_LEVELS: f32 = 4.0;

/// The difference, in levels, above which a pixel counts as moving and is
/// passed through with zero temporal blending.
const MOVING_LEVELS: f32 = 16.0;

/// The temporal accumulator: what the engine remembers of the frames it has
/// already seen.
///
/// The accumulator carries the low-frequency band of the frame it produced
/// last. The new frame is folded into that band, so the flicker a single
/// frame cannot see is taken out, while the detail of the new frame is kept
/// as it is. A block that moves falls back to the frame it was given, so a
/// moving object never trails a ghost of itself.
#[derive(Clone, Debug)]
pub struct TemporalAccumulator {
    /// The low-frequency band carried forward, one plane per channel.
    band: Vec<u8>,
    /// Reusable scratch buffer for the current frame's low-frequency band so
    /// frames pay zero multi-megabyte allocator traffic.
    scratch: Vec<u8>,
    /// The width of the carried band.
    w: usize,
    /// The height of the carried band.
    h: usize,
    /// How strongly the carried band is trusted where nothing moves.
    strength: f32,
}

impl TemporalAccumulator {
    /// A new accumulator that trusts the carried band this strongly where
    /// nothing in the frame moves.
    pub fn new(strength: f32) -> Self {
        Self {
            band: Vec::new(),
            scratch: Vec::new(),
            w: 0,
            h: 0,
            strength: strength.clamp(0.0, 1.0),
        }
    }

    /// Fold one frame into the accumulator and return the stabilised frame.
    ///
    /// The first frame of a sequence comes back untouched: there is nothing
    /// to compare it with yet. A frame of a new geometry starts a new band.
    pub fn accumulate(&mut self, frame: &[u8], w: usize, h: usize) -> Vec<u8> {
        if w == 0 || h == 0 || frame.len() != w * h * 3 {
            return frame.to_vec();
        }
        let needed = w * h * 3;
        if self.w != w || self.h != h || self.band.len() != needed {
            self.w = w;
            self.h = h;
            low_band_into(frame, w, h, &mut self.band);
            return frame.to_vec();
        }
        low_band_into(frame, w, h, &mut self.scratch);
        let current = &self.scratch;
        let mut out = vec![0u8; needed];
        let plane = w * h;
        let span = (MOVING_LEVELS - STILL_LEVELS).max(1.0);
        let strength = self.strength;
        let band_ptr = crate::media_pipeline::compute::SyncPtr(self.band.as_mut_ptr());
        let out_ptr = crate::media_pipeline::compute::SyncPtr(out.as_mut_ptr());
        // Pure per-pixel smooth motion gating (no 16x16 block grid!) so moving
        // edges in dark scenes never create 16x16 block boundary tracers.
        const ROW_BAND: usize = 32;
        let row_bands = h.div_ceil(ROW_BAND);
        let run_band = |b: usize| {
            let y0 = b * ROW_BAND;
            let y1 = (y0 + ROW_BAND).min(h);
            for y in y0..y1 {
                let row = y * w;
                for x in 0..w {
                    let p = row + x;
                    // SAFETY: row bands [y0..y1) are disjoint across workers.
                    let (br, bg, bb) = unsafe {
                        (
                            *band_ptr.offset(p),
                            *band_ptr.offset(plane + p),
                            *band_ptr.offset(2 * plane + p),
                        )
                    };
                    let cr = current[p];
                    let cg = current[plane + p];
                    let cb = current[2 * plane + p];
                    let dr = (cr as f32 - br as f32).abs();
                    let dg = (cg as f32 - bg as f32).abs();
                    let db = (cb as f32 - bb as f32).abs();
                    let motion = dr.max(dg).max(db);
                    let factor = ((motion - STILL_LEVELS) / span).clamp(0.0, 1.0);
                    let alpha = strength * (1.0 - factor);
                    if alpha <= 0.001 {
                        unsafe {
                            *band_ptr.offset(p) = cr;
                            *band_ptr.offset(plane + p) = cg;
                            *band_ptr.offset(2 * plane + p) = cb;
                            *out_ptr.offset(p * 3) = frame[p * 3];
                            *out_ptr.offset(p * 3 + 1) = frame[p * 3 + 1];
                            *out_ptr.offset(p * 3 + 2) = frame[p * 3 + 2];
                        }
                    } else {
                        for ch in 0..3 {
                            let index = ch * plane + p;
                            let now = current[index] as f32;
                            // SAFETY: row bands [y0..y1) are disjoint across workers.
                            let before = unsafe { *band_ptr.offset(index) } as f32;
                            let level = (now + alpha * (before - now)).round().clamp(0.0, 255.0);
                            let value = frame[p * 3 + ch] as f32 + (level - now);
                            unsafe {
                                *band_ptr.offset(index) = level as u8;
                                *out_ptr.offset(p * 3 + ch) = value.round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
            }
        };
        if row_bands >= 2 {
            crate::media_pipeline::compute::parallel_for(row_bands, run_band);
        } else {
            for b in 0..row_bands {
                run_band(b);
            }
        }
        out
    }
}

/// The low-frequency band of a frame: the per-channel exact integer binomial
/// blur `[1,2,1] x [1,2,1] / 16`, written into a reusable planar buffer.
fn low_band_into(frame: &[u8], w: usize, h: usize, out: &mut Vec<u8>) {
    let plane = w * h;
    let total = 3 * plane;
    if out.len() != total {
        out.resize(total, 0);
    }
    const BAND: usize = 32;
    let bands = h.div_ceil(BAND);
    let out_ptr = crate::media_pipeline::compute::SyncPtr(out.as_mut_ptr());
    let run_band = |b: usize| {
        let y0 = b * BAND;
        let y1 = (y0 + BAND).min(h);
        let ha0 = y0.saturating_sub(1);
        let ha1 = (y1 + 1).min(h);
        let rows = ha1 - ha0;
        let mut tmp = vec![0u16; rows * w];
        for ch in 0..3 {
            for y in ha0..ha1 {
                let base = y * w;
                let dst_row = &mut tmp[(y - ha0) * w..(y - ha0 + 1) * w];
                if w == 1 {
                    dst_row[0] = (frame[base * 3 + ch] as u16) * 4;
                } else {
                    dst_row[0] =
                        (frame[base * 3 + ch] as u16) * 3 + frame[(base + 1) * 3 + ch] as u16;
                    for x in 1..w - 1 {
                        dst_row[x] = frame[(base + x - 1) * 3 + ch] as u16
                            + (frame[(base + x) * 3 + ch] as u16) * 2
                            + frame[(base + x + 1) * 3 + ch] as u16;
                    }
                    dst_row[w - 1] = frame[(base + w - 2) * 3 + ch] as u16
                        + (frame[(base + w - 1) * 3 + ch] as u16) * 3;
                }
            }
            for y in y0..y1 {
                let r = y - ha0;
                let above = r.saturating_sub(1) * w;
                let mid = r * w;
                let below = (r + 1).min(rows - 1) * w;
                let out_row = ch * plane + y * w;
                for x in 0..w {
                    let sum =
                        tmp[above + x] as u32 + (tmp[mid + x] as u32) * 2 + tmp[below + x] as u32;
                    // SAFETY: band `b` writes disjoint rows [y0..y1).
                    unsafe {
                        *out_ptr.offset(out_row + x) = ((sum + 8) >> 4) as u8;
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
}

/// The luma of a pixel, in levels.
#[inline]
fn luma(red: u8, green: u8, blue: u8) -> f32 {
    0.299 * red as f32 + 0.587 * green as f32 + 0.114 * blue as f32
}

// ---------------------------------------------------------------------------
// Recurrent multi-frame super-resolution
// ---------------------------------------------------------------------------

/// Clamp one configurable figure into its working range; a value the
/// platform cannot express falls back to the default.
fn clamp_figure(value: f32, low: f32, high: f32, fallback: f32) -> f32 {
    if value.is_nan() {
        fallback
    } else {
        value.clamp(low, high)
    }
}

/// The tunables of the recurrent engine.
///
/// Every figure is a share of the frame or a pixel count. The engine
/// clamps each one into its working range at construction, so an
/// out-of-range value changes the blend instead of breaking the fold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecurrentConfig {
    /// The share of the current frame that enters the feedback state where
    /// the carried state fully agrees with the frame. A smaller share keeps
    /// more of the temporal average, which is cleaner on static content; a
    /// larger share tracks lighting changes faster.
    pub temporal_weight: f32,
    /// The normalized residual between the warped state and the frame at
    /// which a pixel counts as fully occluded. A pixel at or above it is
    /// refreshed from the frame as it is; a pixel below it keeps the
    /// temporal average.
    pub occlusion_margin: f32,
    /// The motion block size in full-resolution pixels. The estimator runs
    /// at half resolution, so it measures a block of this size in
    /// half-resolution pixels.
    pub block: usize,
    /// The largest displacement the estimator searches, in half-resolution
    /// pixels. The full-resolution reach is twice this.
    pub max_shift: i32,
    /// The share of the current frame that enters the output frame; the
    /// rest comes from the folded state. A smaller share keeps more of the
    /// temporal estimate.
    pub output_blend: f32,
}

impl Default for RecurrentConfig {
    fn default() -> Self {
        Self {
            temporal_weight: 0.35,
            occlusion_margin: 0.25,
            block: 16,
            max_shift: 4,
            output_blend: 0.25,
        }
    }
}

impl RecurrentConfig {
    /// The configuration with every figure clamped into its working range.
    pub fn normalized(self) -> Self {
        let mut block = self.block.clamp(2, 256);
        if block % 2 != 0 {
            block += 1;
        }
        Self {
            temporal_weight: clamp_figure(self.temporal_weight, 0.01, 1.0, 0.35),
            occlusion_margin: clamp_figure(self.occlusion_margin, 0.01, 1.0, 0.25),
            block,
            max_shift: self.max_shift.clamp(0, 16),
            output_blend: clamp_figure(self.output_blend, 0.0, 1.0, 0.25),
        }
    }
}

/// The per-block integer displacement the motion estimator measured: for
/// every block of the current frame, where the block's content came from
/// in the previous frame, in full-resolution pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MotionField {
    block: usize,
    scale: usize,
    est_block: usize,
    columns: usize,
    rows: usize,
    dx: Vec<i32>,
    dy: Vec<i32>,
}

impl MotionField {
    /// A field of zero displacement over a frame of this geometry.
    pub fn zero(block: usize, width: usize, height: usize) -> Self {
        let scale = 2;
        let est_block = (block / 2).max(1);
        let columns = width.div_ceil(scale).div_ceil(est_block);
        let rows = height.div_ceil(scale).div_ceil(est_block);
        Self {
            block,
            scale,
            est_block,
            columns,
            rows,
            dx: vec![0; columns * rows],
            dy: vec![0; columns * rows],
        }
    }

    /// A field with one uniform displacement over a frame of this geometry.
    pub fn uniform(block: usize, width: usize, height: usize, dx: i32, dy: i32) -> Self {
        let mut field = Self::zero(block, width, height);
        for value in field.dx.iter_mut() {
            *value = dx;
        }
        for value in field.dy.iter_mut() {
            *value = dy;
        }
        field
    }

    /// The block size in full-resolution pixels.
    pub fn block(&self) -> usize {
        self.block
    }

    /// The estimator's resolution divisor: the estimator runs at one over
    /// this resolution.
    pub fn scale(&self) -> usize {
        self.scale
    }

    /// The number of block columns.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// The number of block rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The displacement of the block a pixel sits in, in full-resolution
    /// pixels. A pixel outside the measured grid takes the nearest block.
    pub fn at(&self, x: usize, y: usize) -> (i32, i32) {
        if self.columns == 0 || self.rows == 0 {
            return (0, 0);
        }
        let bx = (x / self.scale / self.est_block).min(self.columns - 1);
        let by = (y / self.scale / self.est_block).min(self.rows - 1);
        let index = by * self.columns + bx;
        (self.dx[index], self.dy[index])
    }

    /// Edge-aware bilinearly interpolated displacement across block centers:
    /// smoothly interpolates coherent motion fields (pans/zooms) while never
    /// bleeding a static background vector into a fast-moving foreground object.
    pub fn at_bilinear(&self, x: usize, y: usize) -> (f32, f32) {
        if self.columns == 0 || self.rows == 0 {
            return (0.0, 0.0);
        }
        let (cx, cy) = self.at(x, y);
        let step = (self.scale * self.est_block).max(1) as f32;
        let fx = ((x as f32 + 0.5) / step - 0.5).clamp(0.0, (self.columns - 1) as f32);
        let fy = ((y as f32 + 0.5) / step - 0.5).clamp(0.0, (self.rows - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.columns - 1);
        let y1 = (y0 + 1).min(self.rows - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let weights = [
            ((1.0 - ty) * (1.0 - tx), y0 * self.columns + x0),
            ((1.0 - ty) * tx, y0 * self.columns + x1),
            (ty * (1.0 - tx), y1 * self.columns + x0),
            (ty * tx, y1 * self.columns + x1),
        ];
        let mut wsum = 0.0f32;
        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        for (w, idx) in weights {
            let nx = self.dx[idx];
            let ny = self.dy[idx];
            if (nx - cx).abs() <= 2 && (ny - cy).abs() <= 2 {
                dx += nx as f32 * w;
                dy += ny as f32 * w;
                wsum += w;
            }
        }
        if wsum > 1e-5 {
            (dx / wsum, dy / wsum)
        } else {
            (cx as f32, cy as f32)
        }
    }

    /// Whether every block measured a zero displacement.
    pub fn is_zero(&self) -> bool {
        self.dx.iter().all(|&value| value == 0) && self.dy.iter().all(|&value| value == 0)
    }

    /// The largest displacement magnitude, in full-resolution pixels.
    pub fn magnitude(&self) -> i32 {
        let mut max = 0;
        for index in 0..self.dx.len() {
            max = max.max(self.dx[index].abs()).max(self.dy[index].abs());
        }
        max
    }

    /// The number of blocks that measured a displacement.
    pub fn moving_blocks(&self) -> usize {
        (0..self.dx.len())
            .filter(|&index| self.dx[index] != 0 || self.dy[index] != 0)
            .count()
    }
}

/// The temporal feedback state: the scene estimate the engine carries from
/// frame to frame, one normalized plane per channel, in CHW order.
#[derive(Clone, Debug)]
pub struct RecurrentState {
    channels: usize,
    width: usize,
    height: usize,
    planes: Vec<f32>,
    frames: u64,
}

impl RecurrentState {
    /// A fresh state of zeroed planes.
    pub fn new(channels: usize, width: usize, height: usize) -> R<Self> {
        Self::from_planes(vec![0.0; channels * width * height], width, height, 0)
    }

    /// A state from planes that already carry folded content.
    pub fn from_planes(planes: Vec<f32>, width: usize, height: usize, frames: u64) -> R<Self> {
        if width == 0 || height == 0 {
            return Err("a recurrent state needs at least one pixel".to_string());
        }
        let area = width * height;
        if planes.len() % area != 0 {
            return Err(format!(
                "{} plane samples do not tile a {width}x{height} state",
                planes.len()
            ));
        }
        let channels = planes.len() / area;
        if channels == 0 {
            return Err("a recurrent state needs at least one channel".to_string());
        }
        Ok(Self {
            channels,
            width,
            height,
            planes,
            frames,
        })
    }

    /// The channel count.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The frames folded into this state so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Whether no frame has been folded yet.
    pub fn is_fresh(&self) -> bool {
        self.frames == 0
    }

    /// The folded planes, CHW, normalized.
    pub fn planes(&self) -> &[f32] {
        &self.planes
    }

    /// One channel's plane.
    pub fn plane(&self, channel: usize) -> R<&[f32]> {
        if channel >= self.channels {
            return Err(format!(
                "channel {channel} is outside the {} channels",
                self.channels
            ));
        }
        let area = self.width * self.height;
        Ok(&self.planes[channel * area..(channel + 1) * area])
    }

    /// One sample of one channel, normalized.
    pub fn pixel(&self, channel: usize, x: usize, y: usize) -> R<f32> {
        let plane = self.plane(channel)?;
        if x >= self.width || y >= self.height {
            return Err(format!(
                "pixel ({x}, {y}) is outside the {}x{} state",
                self.width, self.height
            ));
        }
        Ok(plane[y * self.width + x])
    }

    /// Clear the state back to a fresh one, keeping its geometry.
    pub fn reset(&mut self) {
        for value in self.planes.iter_mut() {
            *value = 0.0;
        }
        self.frames = 0;
    }
}

/// What one recurrent step measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecurrentDiagnostics {
    /// The frames folded into the state so far, this frame included.
    pub frames_folded: u64,
    /// The mean temporal weight the fold applied: the share of the current
    /// frame that entered the state, averaged over every pixel.
    pub mean_weight: f32,
    /// The share of pixels the occlusion gate took off the carried state.
    pub occluded_fraction: f32,
    /// The mean normalized residual between the warped state and the frame.
    pub mean_residual: f32,
    /// The number of blocks the motion estimator measured.
    pub motion_blocks: usize,
    /// The share of blocks that measured a displacement.
    pub moving_fraction: f32,
    /// The largest displacement the estimator measured, in full-resolution
    /// pixels.
    pub max_shift: i32,
}

/// The fused frame a recurrent step produced, at input geometry, RGB24.
#[derive(Clone, Debug)]
pub struct RecurrentFrame {
    /// The fused frame.
    pub frame: Vec<u8>,
    /// The width in pixels.
    pub width: usize,
    /// The height in pixels.
    pub height: usize,
    /// What the step measured.
    pub diagnostics: RecurrentDiagnostics,
}

/// The tile geometry the recurrent jobs dispatch with.
const DISPATCH_TILE: TileShape = TileShape {
    width: 64,
    height: 64,
};

/// The halo the recurrent jobs carry: the full-resolution reach of the
/// motion field plus one pixel for the bilinear warp.
fn dispatch_halo(config: &RecurrentConfig) -> u32 {
    config.max_shift.max(0) as u32 * 2 + 1
}

/// Where the recurrent jobs dispatch: the scheduler that routes them and
/// the engine capabilities the accelerator path binds against.
pub struct RecurrentDispatch {
    scheduler: Scheduler,
    capabilities: Vec<EngineCapability>,
    tile: TileShape,
    halo: u32,
}

fn capability_for_plan<'a>(
    capabilities: &'a [EngineCapability],
    engine: Engine,
    device_id: Option<&str>,
) -> Option<&'a EngineCapability> {
    let id = device_id?;
    capabilities.iter().find(|capability| {
        capability.engine == engine && capability.device_id.as_deref() == Some(id)
    })
}

impl RecurrentDispatch {
    /// Build the dispatch from the machine's report: the router routes on
    /// the accelerators the operating system reports, and the capabilities
    /// come from the same devices.
    pub fn discover(config: &RecurrentConfig) -> Self {
        let policy = memory_budget::shared_policy();
        let tile = DISPATCH_TILE;
        let halo = dispatch_halo(config);
        let report = npu_scheduler::os_accelerators();
        let scheduler = Scheduler::from_os_report(&report, policy, tile, halo);
        let capabilities = accel_kernels::capability_scan(&report);
        Self {
            scheduler,
            capabilities,
            tile,
            halo,
        }
    }

    /// Build a dispatch over the CPU baseline alone: the deterministic
    /// path, with no accelerator in the route.
    pub fn cpu_only(config: &RecurrentConfig) -> Self {
        let policy = memory_budget::shared_policy();
        let tile = DISPATCH_TILE;
        let halo = dispatch_halo(config);
        let scheduler = Scheduler::from_os_report(&[], policy, tile, halo);
        Self {
            scheduler,
            capabilities: vec![EngineCapability::cpu()],
            tile,
            halo,
        }
    }

    /// The tile geometry the jobs dispatch with.
    pub fn tile(&self) -> TileShape {
        self.tile
    }

    /// The halo the jobs carry.
    pub fn halo(&self) -> u32 {
        self.halo
    }

    /// The compute graph the job dispatches: the resampling passes the job
    /// carries. The warp resamples the carried state bilinearly; when the
    /// job enlarges, the enlargement stage resamples the fused frame with
    /// the reference kernel.
    fn recurrent_graph(
        &self,
        width: usize,
        height: usize,
        enlarge: Option<usize>,
    ) -> R<ComputeGraph> {
        let mut stages = vec![GraphStage::new(
            KernelKind::Bilinear,
            width as u32,
            height as u32,
        )?];
        if let Some(factor) = enlarge {
            stages.push(GraphStage::new(
                KernelKind::Bicubic,
                width.saturating_mul(factor) as u32,
                height.saturating_mul(factor) as u32,
            )?);
        }
        ComputeGraph::new(stages)
    }

    /// Plan and run one recurrent job over a carried tensor. The route and
    /// the tile grid come from the scheduler. A selected accelerator may
    /// receive a graph binding; the deterministic CPU fallback produces the
    /// handoff buffer. A binding is a plan, not execution.
    fn run_job(
        &self,
        job_id: u64,
        width: usize,
        height: usize,
        carried: &[f32],
        enlarge: Option<usize>,
    ) -> R<RecurrentDispatchReport> {
        let shape = TensorShape::new(vec![3, height as u32, width as u32]);
        let input = TensorSpec::new(
            shape.clone(),
            QuantizationDescriptor::int8(1.0 / 127.0)
                .map_err(|e| format!("the carried tensor's quantization: {e}"))?,
        );
        let output = TensorSpec::new(shape, QuantizationDescriptor::float16());
        let request = ComputeRequest {
            id: job_id,
            input,
            output,
            max_batch: 1,
            preferred: None,
        };
        let decision = self
            .scheduler
            .router()
            .route(&request)
            .map_err(|e| format!("the fusion job's route: {e}"))?;
        let plan = self
            .scheduler
            .plan(&request)
            .map_err(|e| format!("the job's plan: {e}"))?;

        // The graph binding describes a possible accelerator execution.
        // This operation does not submit that binding to a device.
        let mut binding = None;
        let mut refusal = None;
        if plan.engine != Engine::Cpu {
            let graph = self.recurrent_graph(width, height, enlarge)?;
            match capability_for_plan(&self.capabilities, plan.engine, plan.device_id.as_deref()) {
                Some(capability) => {
                    match accel_kernels::bind(plan.engine, job_id, &graph, capability, self.tile) {
                        Ok(bound) => binding = Some(bound),
                        Err(error) => refusal = Some(error.to_string()),
                    }
                }
                None => {
                    refusal = Some(format!(
                        "no measured capability for {} on planned device {:?}",
                        plan.engine.label(),
                        plan.device_id
                    ));
                }
            }
        }

        // The handoff: the carried tensor quantized, then converted by the
        // deterministic CPU fallback over the plan's owned tiles.
        let quantized = quantize_planes(carried, width, height, &request.input.quant)?;
        let handoff = self.scheduler.run_cpu_fallback(
            &request,
            &[quantized],
            &QuantizationDescriptor::float16(),
        )?;
        let handoff_bytes = handoff.first().map_or(0, |sample| sample.len() as u64);

        Ok(RecurrentDispatchReport {
            job: job_id,
            engine: plan.engine,
            device_id: plan.device_id,
            batch: plan.batch,
            columns: plan.tiles.columns,
            rows: plan.tiles.rows,
            halo: plan.tiles.halo,
            total_dispatches: plan.total_dispatches,
            budget_bytes: plan.budget_bytes,
            skipped: decision.skipped,
            binding,
            binding_refusal: refusal,
            handoff_bytes,
        })
    }
}

/// What one recurrent job planned and executed. The graph binding is only a
/// plan; the tensor handoff is executed by the CPU fallback.
#[derive(Clone, Debug)]
pub struct RecurrentDispatchReport {
    job: u64,
    engine: Engine,
    device_id: Option<String>,
    batch: u32,
    columns: u32,
    rows: u32,
    halo: u32,
    total_dispatches: u64,
    budget_bytes: u64,
    skipped: Vec<Skipped>,
    binding: Option<GraphBinding>,
    binding_refusal: Option<String>,
    handoff_bytes: u64,
}

impl RecurrentDispatchReport {
    /// The job identifier.
    pub fn job(&self) -> u64 {
        self.job
    }

    /// The engine that executed the tensor handoff.
    pub fn engine(&self) -> Engine {
        Engine::Cpu
    }

    /// The engine selected by the scheduler for a possible graph execution.
    pub fn planned_engine(&self) -> Engine {
        self.engine
    }

    /// The selected device, when a device-specific route was planned.
    pub fn planned_device_id(&self) -> Option<&str> {
        self.device_id.as_deref()
    }

    /// The executed tensor handoff engine's label.
    pub fn engine_label(&self) -> &'static str {
        self.engine().label()
    }

    /// The batch the budget allows.
    pub fn batch(&self) -> u32 {
        self.batch
    }

    /// The tile grid columns.
    pub fn tile_columns(&self) -> u32 {
        self.columns
    }

    /// The tile grid rows.
    pub fn tile_rows(&self) -> u32 {
        self.rows
    }

    /// The halo the tiles carry.
    pub fn halo(&self) -> u32 {
        self.halo
    }

    /// The total tile dispatches.
    pub fn total_dispatches(&self) -> u64 {
        self.total_dispatches
    }

    /// The budget the batch was sized against.
    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// The engines the route passed over.
    pub fn skipped(&self) -> &[Skipped] {
        &self.skipped
    }

    /// Whether an accelerator graph plan was bound. This does not imply execution.
    pub fn bound(&self) -> bool {
        self.binding.is_some()
    }

    /// The number of stages the binding carries.
    pub fn bound_stages(&self) -> Option<usize> {
        self.binding.as_ref().map(|binding| binding.node_count())
    }

    /// Why a binding was refused, when one was attempted and failed.
    pub fn binding_refusal(&self) -> Option<&str> {
        self.binding_refusal.as_deref()
    }

    /// The bytes of the handoff buffer the CPU fallback produced.
    pub fn handoff_bytes(&self) -> u64 {
        self.handoff_bytes
    }

    /// A one-line truthful summary for logs.
    pub fn describe(&self) -> String {
        let route = format!(
            "job {} planned for {}{}; handoff executed on CPU",
            self.job,
            self.engine.label(),
            self.device_id
                .as_deref()
                .map_or(String::new(), |id| format!(" device {id}")),
        );
        let binding = match (&self.binding, &self.binding_refusal) {
            (Some(binding), _) => format!(", graph plan: {}", binding.describe()),
            (None, Some(refusal)) => format!(", binding refused ({refusal})"),
            (None, None) => String::new(),
        };
        format!(
            "{route}: batch {}, {} tile dispatches ({}x{} tiles, halo {}), {} bytes budget{binding}, handoff {} bytes",
            self.batch,
            self.total_dispatches,
            self.columns,
            self.rows,
            self.halo,
            self.budget_bytes,
            self.handoff_bytes,
        )
    }
}

/// The result of a recurrent multi-frame super-resolution pass.
#[derive(Clone, Debug)]
pub struct SrSequenceOutput {
    /// The enlarged frame, RGB24.
    pub frame: Vec<u8>,
    /// The output width in pixels.
    pub width: usize,
    /// The output height in pixels.
    pub height: usize,
    /// What the last frame's recurrent step measured.
    pub diagnostics: RecurrentDiagnostics,
    /// The dispatch report of the last fusion job.
    pub fusion: RecurrentDispatchReport,
    /// The dispatch report of the enlargement job.
    pub enlarge: RecurrentDispatchReport,
}

/// The recurrent multi-frame super-resolution engine.
///
/// Every frame is folded into one temporal feedback state through
/// occlusion-aware warping: the carried state is motion-compensated onto
/// the frame, pixels the motion cannot explain are taken off the state and
/// refreshed from the frame, and the rest keeps the temporal average. The
/// fusion job and the enlargement job both dispatch through the scheduler,
/// and the engine's own kernels stay the deterministic CPU reference.
pub struct RecurrentSrEngine {
    config: RecurrentConfig,
    dispatch: RecurrentDispatch,
    state: Option<RecurrentState>,
    previous_luma: Option<Vec<f32>>,
    fusion_report: Option<RecurrentDispatchReport>,
    enlarge_report: Option<RecurrentDispatchReport>,
    next_job: u64,
}

impl RecurrentSrEngine {
    /// A recurrent engine over the machine's report: the fusion and the
    /// enlargement jobs dispatch through the scheduler over whatever
    /// accelerators the operating system reports.
    pub fn new(config: RecurrentConfig) -> Self {
        let config = config.normalized();
        let dispatch = RecurrentDispatch::discover(&config);
        Self::with_dispatch(config, dispatch)
    }

    /// A recurrent engine over the CPU baseline alone: the deterministic
    /// path, with no accelerator in the route.
    pub fn with_cpu_dispatch(config: RecurrentConfig) -> Self {
        let config = config.normalized();
        let dispatch = RecurrentDispatch::cpu_only(&config);
        Self::with_dispatch(config, dispatch)
    }

    fn with_dispatch(config: RecurrentConfig, dispatch: RecurrentDispatch) -> Self {
        Self {
            config,
            dispatch,
            state: None,
            previous_luma: None,
            fusion_report: None,
            enlarge_report: None,
            next_job: 1,
        }
    }

    /// The configuration the engine runs with.
    pub fn config(&self) -> &RecurrentConfig {
        &self.config
    }

    /// The temporal feedback state, when a frame has been folded.
    pub fn state(&self) -> Option<&RecurrentState> {
        self.state.as_ref()
    }

    /// The frames folded into the state so far.
    pub fn frames_folded(&self) -> u64 {
        self.state.as_ref().map_or(0, |state| state.frames())
    }

    /// The dispatch report of the last fusion job.
    pub fn fusion_report(&self) -> Option<&RecurrentDispatchReport> {
        self.fusion_report.as_ref()
    }

    /// The dispatch report of the last enlargement job.
    pub fn enlarge_report(&self) -> Option<&RecurrentDispatchReport> {
        self.enlarge_report.as_ref()
    }

    /// Clear the state and start the sequence over.
    pub fn reset(&mut self) {
        self.state = None;
        self.previous_luma = None;
    }

    /// Fold one frame into the temporal feedback state and return the
    /// fused frame at input geometry.
    pub fn process(&mut self, frame: &[u8], width: usize, height: usize) -> R<RecurrentFrame> {
        if width == 0 || height == 0 {
            return Err("a frame needs at least one pixel".to_string());
        }
        let expected = width * height * 3;
        if frame.len() != expected {
            return Err(format!(
                "the frame holds {} bytes but a {width}x{height} RGB24 frame holds {expected}",
                frame.len()
            ));
        }
        // A geometry change starts the state over: the carried state no
        // longer describes the incoming frames.
        if let Some(state) = &self.state {
            if state.width() != width || state.height() != height {
                self.state = None;
                self.previous_luma = None;
            }
        }
        // The fusion job's input is the carried tensor: the state when one
        // is folded, the incoming frame when the sequence starts.
        let carried = match &self.state {
            Some(state) => state.planes().to_vec(),
            None => frame_planes(frame, width, height),
        };
        let job = self.next_job;
        self.next_job += 1;
        self.fusion_report = Some(self.dispatch.run_job(job, width, height, &carried, None)?);

        let prev = self
            .previous_luma
            .as_ref()
            .zip(self.state.as_ref())
            .map(|(luma, state)| (luma.as_slice(), state.planes()));
        let folded = fold_frame(prev, frame, width, height, &self.config);
        let blocks = folded.motion.columns() * folded.motion.rows();
        let diagnostics = RecurrentDiagnostics {
            frames_folded: self.frames_folded() + 1,
            mean_weight: folded.mean_weight,
            occluded_fraction: folded.occluded as f32 / (width * height) as f32,
            mean_residual: folded.mean_residual,
            motion_blocks: blocks,
            moving_fraction: if blocks == 0 {
                0.0
            } else {
                folded.motion.moving_blocks() as f32 / blocks as f32
            },
            max_shift: folded.motion.magnitude(),
        };
        self.state = Some(RecurrentState::from_planes(
            folded.planes,
            width,
            height,
            diagnostics.frames_folded,
        )?);
        self.previous_luma = Some(folded.curr_luma);
        Ok(RecurrentFrame {
            frame: folded.fused,
            width,
            height,
            diagnostics,
        })
    }

    /// Recurrent multi-frame super-resolution over a sequence of frames
    /// of one geometry: every frame is folded into the state, and the last
    /// fused frame is enlarged by `factor` - through the model when one is
    /// loaded, through the bicubic reference otherwise.
    pub fn upscale(
        &mut self,
        model: Option<&SrModel>,
        frames: &[&[u8]],
        width: usize,
        height: usize,
        factor: usize,
    ) -> R<SrSequenceOutput> {
        if factor == 0 {
            return Err("an enlargement needs a factor of at least one".to_string());
        }
        if frames.is_empty() {
            return Err("a sequence needs at least one frame".to_string());
        }
        let mut last: Option<RecurrentFrame> = None;
        for frame in frames {
            last = Some(self.process(frame, width, height)?);
        }
        let last = last.ok_or_else(|| "the sequence produced no frame".to_string())?;
        let fusion = self
            .fusion_report
            .clone()
            .ok_or_else(|| "the fusion job left no report".to_string())?;

        // The enlargement job's input is the last fused frame.
        let fused_planes = frame_planes(&last.frame, width, height);
        let job = self.next_job;
        self.next_job += 1;
        self.enlarge_report =
            Some(
                self.dispatch
                    .run_job(job, width, height, &fused_planes, Some(factor))?,
            );
        let enlarge = self
            .enlarge_report
            .clone()
            .ok_or_else(|| "the enlargement job left no report".to_string())?;

        let out_width = width * factor;
        let out_height = height * factor;
        let frame = match model {
            Some(model) => {
                if enlarge.planned_engine() == Engine::Cpu {
                    model.upscale_rgb24(&last.frame, width, height, out_width, out_height)?
                } else {
                    model
                        .upscale_rgb24_report(&last.frame, width, height, out_width, out_height)?
                        .0
                }
            }
            None => {
                if factor == 2 && enlarge.planned_engine() != Engine::Cpu {
                    match hardware_upscale_rgb24_report(&last.frame, width, height) {
                        Ok(Some((pixels, _))) => pixels,
                        _ => bicubic_enlarge(&last.frame, width, height, factor)?,
                    }
                } else {
                    bicubic_enlarge(&last.frame, width, height, factor)?
                }
            }
        };
        Ok(SrSequenceOutput {
            frame,
            width: out_width,
            height: out_height,
            diagnostics: last.diagnostics,
            fusion,
            enlarge,
        })
    }
}

/// The RGB24 frame as CHW normalized planes.
fn frame_planes(frame: &[u8], width: usize, height: usize) -> Vec<f32> {
    let pixels = width * height;
    let mut planes = vec![0.0f32; pixels * 3];
    for p in 0..pixels {
        for c in 0..3 {
            planes[c * pixels + p] = frame[p * 3 + c] as f32 / 255.0;
        }
    }
    planes
}

/// The carried tensor's integer codes, in the scheduler's CHW order: one
/// code per plane sample, encoded with the job's own quantization.
fn quantize_planes(
    planes: &[f32],
    width: usize,
    height: usize,
    quant: &QuantizationDescriptor,
) -> R<Vec<u8>> {
    let pixels = width * height;
    if planes.len() != pixels * 3 {
        return Err(format!(
            "{} plane samples do not tile a {width}x{height} three-channel state",
            planes.len()
        ));
    }
    let mut bytes = Vec::with_capacity(pixels * 3);
    for c in 0..3 {
        for p in 0..pixels {
            let code = quant
                .quantize(planes[c * pixels + p], 0)
                .map_err(|e| format!("the carried tensor's quantization: {e}"))?;
            bytes.push(code as u8);
        }
    }
    Ok(bytes)
}

/// A normalized value back to a byte level: round half away from zero,
/// clamped to the byte range.
fn quantize_u8(value: f32) -> u8 {
    (value * 255.0).round().clamp(0.0, 255.0) as u8
}

/// The normalized luma of one pixel: the same weight the motion blend
/// uses, over normalized planes.
fn luma_norm(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

/// The bicubic reference enlargement of a fused frame: the same cubic
/// weight the model-less path uses, quantized back to RGB24.
fn bicubic_enlarge(frame: &[u8], width: usize, height: usize, factor: usize) -> R<Vec<u8>> {
    let out_width = width * factor;
    let out_height = height * factor;
    let planes = frame_planes(frame, width, height);
    let enlarged = bicubic_resize_chw(&planes, 3, height, width, out_height, out_width);
    let mut rgb = Vec::with_capacity(out_width * out_height * 3);
    for y in 0..out_height {
        for x in 0..out_width {
            for c in 0..3 {
                rgb.push(quantize_u8(
                    enlarged[c * out_height * out_width + y * out_width + x],
                ));
            }
        }
    }
    Ok(rgb)
}

/// A plane downsampled by two: every output sample is the mean of the
/// source samples it covers, partial edge samples included.
fn downsample2(plane: &[f32], width: usize, height: usize) -> (Vec<f32>, usize, usize) {
    let ew = width.div_ceil(2);
    let eh = height.div_ceil(2);
    let mut out = vec![0.0f32; ew * eh];
    for y in 0..eh {
        for x in 0..ew {
            let mut sum = 0.0f32;
            let mut count = 0.0f32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let yy = y * 2 + dy;
                    let xx = x * 2 + dx;
                    if yy < height && xx < width {
                        sum += plane[yy * width + xx];
                        count += 1.0;
                    }
                }
            }
            out[y * ew + x] = if count > 0.0 { sum / count } else { 0.0 };
        }
    }
    (out, ew, eh)
}

/// The block-matching motion estimate: for every block of the current
/// frame, the displacement whose half-resolution source block matches the
/// current block best. The search is strict-improvement only, in a fixed
/// scan order, so the same frames always produce the same field.
fn estimate_motion(
    prev: &[f32],
    curr: &[f32],
    width: usize,
    height: usize,
    config: &RecurrentConfig,
) -> MotionField {
    let (prev_ds, pw, ph) = downsample2(prev, width, height);
    let (curr_ds, cw, ch) = downsample2(curr, width, height);
    let be = (config.block / 2).max(1);
    let columns = cw.div_ceil(be);
    let rows = ch.div_ceil(be);
    let mut field = MotionField {
        block: config.block,
        scale: 2,
        est_block: be,
        columns,
        rows,
        dx: vec![0; columns * rows],
        dy: vec![0; columns * rows],
    };
    let max_shift = config.max_shift;
    for by in 0..rows {
        for bx in 0..columns {
            let x0 = bx * be;
            let y0 = by * be;
            let bw = be.min(cw - x0);
            let bh = be.min(ch - y0);
            let mut best_sad = f32::MAX;
            let mut best_dx = 0;
            let mut best_dy = 0;
            let mut found = false;
            for sy in -max_shift..=max_shift {
                for sx in -max_shift..=max_shift {
                    let mut sad = 0.0f32;
                    let mut count = 0usize;
                    for yy in y0..y0 + bh {
                        let py = yy as i32 + sy;
                        if py < 0 || py as usize >= ph {
                            continue;
                        }
                        for xx in x0..x0 + bw {
                            let px = xx as i32 + sx;
                            if px < 0 || px as usize >= pw {
                                continue;
                            }
                            sad += (curr_ds[yy * cw + xx]
                                - prev_ds[py as usize * pw + px as usize])
                                .abs();
                            count += 1;
                        }
                    }
                    // A block whose window mostly leaves the frame carries
                    // too little signal to trust.
                    if count * 2 < bw * bh {
                        continue;
                    }
                    if sad < best_sad {
                        best_sad = sad;
                        best_dx = sx;
                        best_dy = sy;
                        found = true;
                    }
                }
            }
            if found {
                let index = by * columns + bx;
                field.dx[index] = best_dx * 2;
                field.dy[index] = best_dy * 2;
            }
        }
    }
    field
}

/// One source sample at an integer position, zero where it leaves the
/// frame.
fn sample_at(planes: &[f32], base: usize, width: usize, height: usize, x: i64, y: i64) -> f32 {
    if x < 0 || y < 0 || x >= width as i64 || y >= height as i64 {
        0.0
    } else {
        planes[base + y as usize * width + x as usize]
    }
}

/// The carried state warped onto the current frame: every output sample
/// reads the source at the position the motion field says the content came
/// from, bilinearly, and zero where the source leaves the frame.
fn warp_planes(
    planes: &[f32],
    channels: usize,
    width: usize,
    height: usize,
    field: &MotionField,
) -> Vec<f32> {
    let pixels = width * height;
    let mut out = vec![0.0f32; pixels * channels];
    for y in 0..height {
        for x in 0..width {
            let (dx, dy) = field.at_bilinear(x, y);
            let sx = x as f32 + dx;
            let sy = y as f32 + dy;
            let x0 = sx.floor();
            let y0 = sy.floor();
            let fx = sx - x0;
            let fy = sy - y0;
            let x1 = x0 + 1.0;
            let y1 = y0 + 1.0;
            let p = y * width + x;
            for c in 0..channels {
                let base = c * pixels;
                let p00 = sample_at(planes, base, width, height, x0 as i64, y0 as i64);
                let p10 = sample_at(planes, base, width, height, x1 as i64, y0 as i64);
                let p01 = sample_at(planes, base, width, height, x0 as i64, y1 as i64);
                let p11 = sample_at(planes, base, width, height, x1 as i64, y1 as i64);
                let top = p00 * (1.0 - fx) + p10 * fx;
                let bottom = p01 * (1.0 - fx) + p11 * fx;
                out[base + p] = top * (1.0 - fy) + bottom * fy;
            }
        }
    }
    out
}

/// The result of folding one frame into the state.
struct FoldedFrame {
    /// The updated state planes, CHW normalized.
    planes: Vec<f32>,
    /// The frame's normalized luma, for the next step's estimate.
    curr_luma: Vec<f32>,
    /// The fused frame, RGB24.
    fused: Vec<u8>,
    /// The mean temporal weight the fold applied.
    mean_weight: f32,
    /// The pixels the occlusion gate took off the carried state.
    occluded: usize,
    /// The mean normalized residual.
    mean_residual: f32,
    /// The motion field the estimate measured.
    motion: MotionField,
}

/// Fold one frame into the temporal feedback state. The carried state is
/// warped onto the frame by the motion estimate; every pixel's residual
/// against the warped state sets its occlusion gate; the gate's weight
/// blends the warped state and the frame into the new state; the output
/// frame blends the new state and the frame by the output blend.
///
/// `prev` carries the previous frame's luma and the carried state planes;
/// the engine keeps the two in step, so both are present or both absent.
fn fold_frame(
    prev: Option<(&[f32], &[f32])>,
    frame: &[u8],
    width: usize,
    height: usize,
    config: &RecurrentConfig,
) -> FoldedFrame {
    let pixels = width * height;
    let curr = frame_planes(frame, width, height);
    let mut curr_luma = vec![0.0f32; pixels];
    for p in 0..pixels {
        curr_luma[p] = luma_norm(curr[p], curr[pixels + p], curr[2 * pixels + p]);
    }

    let Some((prev_luma, prev_planes)) = prev else {
        // The first frame: the state starts from the frame itself, every
        // pixel fresh, and the output is the frame.
        return FoldedFrame {
            planes: curr,
            curr_luma,
            fused: frame.to_vec(),
            mean_weight: 1.0,
            occluded: pixels,
            mean_residual: 0.0,
            motion: MotionField::zero(config.block, width, height),
        };
    };

    let field = estimate_motion(prev_luma, &curr_luma, width, height, config);
    let warped = warp_planes(prev_planes, 3, width, height, &field);

    let mut planes = vec![0.0f32; pixels * 3];
    let mut fused = vec![0u8; pixels * 3];
    let mut weight_sum = 0.0f32;
    let mut residual_sum = 0.0f32;
    let mut occluded = 0usize;
    let margin = config.occlusion_margin;
    let base_weight = config.temporal_weight;
    let blend = config.output_blend;
    for p in 0..pixels {
        let wr = warped[p];
        let wg = warped[pixels + p];
        let wb = warped[2 * pixels + p];
        let cr = curr[p];
        let cg = curr[pixels + p];
        let cb = curr[2 * pixels + p];
        let warped_luma = luma_norm(wr, wg, wb);
        let residual = (warped_luma - curr_luma[p])
            .abs()
            .max((wr - cr).abs())
            .max((wg - cg).abs())
            .max((wb - cb).abs());
        // Tighten occlusion gate in dark scenes so dim moving objects never
        // smear stale warped frames under a high absolute margin.
        let eff_margin = margin
            .min(0.045 + 0.14 * curr_luma[p].max(warped_luma))
            .max(0.02);
        let lin = (1.0 - residual / eff_margin).clamp(0.0, 1.0);
        let consistency = lin * lin;
        if residual >= eff_margin {
            occluded += 1;
        }
        // The gate: a pixel the motion explains keeps the temporal average;
        // a pixel it cannot explain is refreshed from the frame.
        let weight = base_weight + (1.0 - base_weight) * (1.0 - consistency);
        weight_sum += weight;
        residual_sum += residual;
        for c in 0..3 {
            let i = c * pixels + p;
            let value = (1.0 - weight) * warped[i] + weight * curr[i];
            planes[i] = value;
            fused[p * 3 + c] = quantize_u8((1.0 - blend) * value + blend * curr[i]);
        }
    }
    FoldedFrame {
        planes,
        curr_luma,
        fused,
        mean_weight: weight_sum / pixels as f32,
        occluded,
        mean_residual: residual_sum / pixels as f32,
        motion: field,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    /// A model file with the given body weights.
    fn write_model(dir: &Path, name: &str, layers: &[(usize, usize)], weights: &[f32]) -> PathBuf {
        let mut blob = Vec::new();
        let mut header = serde_json::Map::new();
        for (index, (out_c, in_c)) in layers.iter().enumerate() {
            let count = out_c * in_c * 9;
            let start = blob.len();
            let values = &weights[index * count..(index + 1) * count];
            for value in values {
                blob.extend_from_slice(&value.to_le_bytes());
            }
            header.insert(
                format!("body.{index}.weight"),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": [out_c, in_c, 3, 3],
                    "data_offsets": [start, blob.len()],
                }),
            );
            let start = blob.len();
            for _ in 0..*out_c {
                blob.extend_from_slice(&0.0f32.to_le_bytes());
            }
            header.insert(
                format!("body.{index}.bias"),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": [out_c],
                    "data_offsets": [start, blob.len()],
                }),
            );
        }
        let text = serde_json::Value::Object(header).to_string();
        let mut file = (text.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(text.as_bytes());
        file.extend_from_slice(&blob);
        let path = dir.join(name);
        std::fs::write(&path, file).unwrap();
        path
    }

    /// The direct 3x3 convolution with one pixel of zero padding: the
    /// reference the Winograd core and the integer path are measured
    /// against.
    fn direct_conv3x3(
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        in_c: usize,
        out_c: usize,
        h: usize,
        w: usize,
    ) -> Vec<f32> {
        let hw = h * w;
        let mut out = vec![0.0f32; out_c * hw];
        for oc in 0..out_c {
            for ic in 0..in_c {
                let k = &weight[(oc * in_c + ic) * 9..][..9];
                let plane = &input[ic * hw..(ic + 1) * hw];
                for y in 0..h {
                    for x in 0..w {
                        let mut acc = 0.0f32;
                        for up in 0..3usize {
                            for right in 0..3usize {
                                let sy = y as isize + up as isize - 1;
                                let sx = x as isize + right as isize - 1;
                                if sy >= 0 && sy < h as isize && sx >= 0 && sx < w as isize {
                                    acc += plane[sy as usize * w + sx as usize] * k[up * 3 + right];
                                }
                            }
                        }
                        out[oc * hw + y * w + x] += acc;
                    }
                }
            }
            for value in out[oc * hw..(oc + 1) * hw].iter_mut() {
                *value += bias[oc];
            }
        }
        out
    }

    /// A layer with the given weights, in every domain the engine uses.
    fn layer(out_c: usize, in_c: usize, weight: Vec<f32>) -> ConvLayer {
        let bias = vec![0.25f32; out_c];
        let winograd = winograd_weights(&weight, out_c, in_c);
        let quant = quantize_weights(&weight, out_c, in_c);
        ConvLayer {
            out_c,
            in_c,
            bias,
            weights: weight,
            prelu: None,
            winograd,
            quant,
        }
    }

    /// A deterministic sequence of values in a range.
    fn values(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                ((state >> 8) % 2000) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn the_winograd_core_matches_the_direct_convolution() {
        let (in_c, out_c, h, w) = (4, 6, 17, 13);
        let weight = values(out_c * in_c * 9, 7);
        let input = values(in_c * h * w, 11);
        let layer = layer(out_c, in_c, weight.clone());
        let got = conv3x3_winograd(&input, &layer, h, w);
        let want = direct_conv3x3(&input, &weight, &layer.bias, in_c, out_c, h, w);
        assert_eq!(got.len(), want.len());
        let mut worst = 0.0f32;
        for (a, b) in got.iter().zip(want.iter()) {
            worst = worst.max((a - b).abs());
        }
        assert!(worst < 1.0e-4, "the Winograd core drifted by {worst}");
    }

    #[test]
    fn the_winograd_core_matches_the_direct_convolution_on_odd_and_even_geometry() {
        for (h, w) in [(1usize, 1usize), (2, 3), (3, 2), (8, 8), (9, 7)] {
            let (in_c, out_c) = (2, 3);
            let weight = values(out_c * in_c * 9, 3);
            let input = values(in_c * h * w, 5);
            let layer = layer(out_c, in_c, weight.clone());
            let got = conv3x3_winograd(&input, &layer, h, w);
            let want = direct_conv3x3(&input, &weight, &layer.bias, in_c, out_c, h, w);
            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(want.iter()) {
                worst = worst.max((a - b).abs());
            }
            assert!(worst < 1.0e-4, "{h}x{w} drifted by {worst}");
        }
    }

    #[test]
    fn the_integer_path_stays_close_to_the_float_path() {
        let (in_c, out_c, h, w) = (6, 8, 12, 10);
        let weight = values(out_c * in_c * 9, 21);
        let input = values(in_c * h * w, 23);
        let layer = layer(out_c, in_c, weight.clone());
        let reference = direct_conv3x3(&input, &weight, &layer.bias, in_c, out_c, h, w);
        let float = conv3x3_winograd(&input, &layer, h, w);
        let integer = conv3x3_integer(&input, &layer, h, w);
        // The error of the path, measured against the reference
        // convolution, and the signal it carries.
        let mut worst = 0.0f32;
        let mut total = 0.0f32;
        let mut signal = 0.0f32;
        let mut peak = 0.0f32;
        for (r, i) in reference.iter().zip(integer.iter()) {
            let error = (r - i).abs();
            worst = worst.max(error);
            total += error;
            signal += r.abs();
            peak = peak.max(r.abs());
        }
        let mean = total / reference.len() as f32;
        let mean_signal = signal / reference.len() as f32;
        // The byte weights and the byte activations each round once per
        // tap, so the error of the path is set by the step sizes of the
        // two quantizations and not by the shape of the picture. It stays
        // a small share of the signal it carries.
        assert!(
            mean < mean_signal * 0.01,
            "the integer path drifted by {mean} against a signal of {mean_signal}"
        );
        assert!(
            worst < peak * 0.05,
            "the integer path drifted by {worst} against a peak of {peak}"
        );
        // The two paths agree with each other.
        let mut path_worst = 0.0f32;
        for (f, i) in float.iter().zip(integer.iter()) {
            path_worst = path_worst.max((f - i).abs());
        }
        assert!(
            path_worst < peak * 0.05,
            "the two paths drifted apart by {path_worst} against a peak of {peak}"
        );
    }

    #[test]
    fn the_worker_count_follows_the_cores_and_the_memory_ceiling() {
        let topology = SrTopology {
            cores: 8,
            memory_ceiling_bytes: 1024 * 1024 * 1024,
        };
        // More work than cores: the count stops at the cores.
        assert_eq!(topology.workers(64, 1024), 8);
        // Less work than cores: the count follows the work.
        assert_eq!(topology.workers(3, 1024), 3);
        // One job: one worker.
        assert_eq!(topology.workers(1, 1024), 1);
        // No work: no worker.
        assert_eq!(topology.workers(0, 1024), 0);
        // A working set that does not fit: the ceiling decides.
        let tight = SrTopology {
            cores: 8,
            memory_ceiling_bytes: 4 * 1024 * 1024,
        };
        assert_eq!(tight.workers(64, 2 * 1024 * 1024), 2);
        // A working set that does not fit at all: one worker still runs.
        let tiny = SrTopology {
            cores: 8,
            memory_ceiling_bytes: 1024,
        };
        assert_eq!(tiny.workers(64, 4096), 1);
        // The machine itself reports at least one core.
        assert!(SrTopology::discover().cores >= 1);
    }

    #[test]
    fn sr_topology_discover_tracks_shared_budget_and_yolo_lifts_worker_cap() {
        let _lock = crate::overrides::test_env_lock();
        let saved = memory_budget::shared_config();
        struct Restore(memory_budget::BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);

        // Tight 4 MiB ceiling in Standard throttles 2 MiB-per-worker jobs to at most 2 workers.
        memory_budget::apply_shared_config(memory_budget::BudgetConfig {
            mode: memory_budget::ResourceMode::Standard,
            ceiling: memory_budget::Ceiling::Bytes(4 * 1024 * 1024),
            reserve: None,
        });
        let std_topo = SrTopology::discover();
        assert_eq!(std_topo.memory_ceiling_bytes, 4 * 1024 * 1024);
        assert_eq!(std_topo.workers(64, 2 * 1024 * 1024), std_topo.cores.min(2));

        // YOLO lifts the memory ceiling so all available CPU cores are used.
        memory_budget::apply_shared_config(memory_budget::BudgetConfig {
            mode: memory_budget::ResourceMode::Yolo,
            ceiling: memory_budget::Ceiling::Bytes(4 * 1024 * 1024),
            reserve: None,
        });
        let yolo_topo = SrTopology::discover();
        assert_eq!(
            yolo_topo.memory_ceiling_bytes,
            memory_budget::UNBOUNDED_CEILING
        );
        assert_eq!(
            yolo_topo.workers(64, 2 * 1024 * 1024),
            yolo_topo.cores.min(64)
        );

        // Switching back to Standard restores throttling.
        memory_budget::apply_shared_config(memory_budget::BudgetConfig {
            mode: memory_budget::ResourceMode::Standard,
            ceiling: memory_budget::Ceiling::Bytes(4 * 1024 * 1024),
            reserve: None,
        });
        let restored = SrTopology::discover();
        assert_eq!(restored.workers(64, 2 * 1024 * 1024), restored.cores.min(2));
    }

    #[test]
    fn the_temporal_accumulator_takes_the_flicker_out() {
        let (w, h) = (32usize, 24usize);
        let mut accumulator = TemporalAccumulator::new(0.75);
        let mut plain = Vec::new();
        let mut stable = Vec::new();
        for step in 0..12 {
            // The same scene, lit a little differently in every frame.
            let offset = [0i32, 4, -3, 2, -5, 6, -2, 3, -4, 1, -6, 5][step];
            let mut frame = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let base = (y * w + x) * 3;
                    let edge = if x < w / 2 { 40 } else { 190 };
                    frame[base] = (edge + offset).clamp(0, 255) as u8;
                    frame[base + 1] = (edge + offset).clamp(0, 255) as u8;
                    frame[base + 2] = (edge + offset).clamp(0, 255) as u8;
                }
            }
            let out = accumulator.accumulate(&frame, w, h);
            plain.push(frame);
            stable.push(out);
        }
        // The frame-to-frame change of the plain frames, and of the
        // stabilised frames.
        let plain_change = mean_change(&plain);
        let stable_change = mean_change(&stable);
        assert!(
            stable_change < plain_change * 0.5,
            "the flicker was not taken out: {stable_change} against {plain_change}"
        );
    }

    #[test]
    fn the_temporal_accumulator_keeps_the_detail_and_leaves_a_moving_object_alone() {
        let (w, h) = (32usize, 32usize);
        let mut accumulator = TemporalAccumulator::new(0.75);
        let mut frames = Vec::new();
        for step in 0..6 {
            let mut frame = vec![40u8; w * h * 3];
            // A sharp edge that never moves.
            for y in 0..h {
                for x in 0..w {
                    let base = (y * w + x) * 3;
                    if x >= w / 2 {
                        frame[base] = 210;
                        frame[base + 1] = 210;
                        frame[base + 2] = 210;
                    }
                }
            }
            // A bright square that walks across the frame.
            let left = 2 + step * 3;
            for y in 10..16 {
                for x in left..left + 5 {
                    let base = (y * w + x) * 3;
                    frame[base] = 250;
                    frame[base + 1] = 250;
                    frame[base + 2] = 250;
                }
            }
            frames.push(frame);
        }
        let mut out = Vec::new();
        for frame in &frames {
            out.push(accumulator.accumulate(frame, w, h));
        }
        // The detail of the standing edge survives: the contrast across the
        // edge stays.
        let edge = contrast(&out[5], w, h, w / 2);
        assert!(edge > 120.0, "the edge lost its contrast: {edge}");
        // The moving square leaves no trail: the frame behind it returns to
        // the background.
        let behind = out[5][(12 * w + 3) * 3] as i32;
        assert!(behind < 90, "the moving object left a ghost: {behind}");
        // And the square itself is where it was put.
        let on = out[5][(12 * w + 19) * 3] as i32;
        assert!(on > 200, "the moving object was lost: {on}");
    }

    #[test]
    fn temporal_accumulator_has_zero_16x16_block_boundaries_on_dark_motion() {
        let (w, h) = (64usize, 32usize);
        let mut acc = TemporalAccumulator::new(0.45);
        // Dark sci-fi scene: background = 18, moving silhouette = 38 (delta = 20,
        // right inside the old 8..32 16x16 block-gate trap!).
        let make_frame = |shift: usize| -> Vec<u8> {
            let mut f = vec![18u8; w * h * 3];
            for y in 4..28 {
                for x in shift..(shift + 20).min(w) {
                    let p = (y * w + x) * 3;
                    f[p] = 38;
                    f[p + 1] = 36;
                    f[p + 2] = 44;
                }
            }
            f
        };
        let f0 = make_frame(8);
        let f1 = make_frame(24);
        let _ = acc.accumulate(&f0, w, h);
        let out = acc.accumulate(&f1, w, h);
        // Behind the moving dark object (x = 8..22), pixels must return cleanly
        // to background 18 with zero 16x16 block ghosting.
        for y in 6..26 {
            for x in 8..22 {
                let v = out[(y * w + x) * 3];
                assert!(
                    v <= 20,
                    "dark-scene tracer left behind at ({x},{y}): got {v} (expected ~18)"
                );
            }
        }
    }

    /// The mean change between the frames of a sequence.
    fn mean_change(frames: &[Vec<u8>]) -> f32 {
        let mut total = 0.0f32;
        let mut count = 0.0f32;
        for pair in frames.windows(2) {
            for (a, b) in pair[0].iter().zip(pair[1].iter()) {
                total += (*a as f32 - *b as f32).abs();
                count += 1.0;
            }
        }
        total / count.max(1.0)
    }

    /// The contrast across a vertical edge.
    fn contrast(frame: &[u8], w: usize, h: usize, x: usize) -> f32 {
        let mut total = 0.0f32;
        for y in 0..h {
            let left = frame[(y * w + x - 1) * 3] as f32;
            let right = frame[(y * w + x) * 3] as f32;
            total += (right - left).abs();
        }
        total / h as f32
    }

    #[test]
    fn safetensors_roundtrip_and_identity_upscale() {
        // Build a minimal 2x SRVGGNetCompact (body.0: 3->12 conv with zero weights + zero bias)
        // Output equals nearest-neighbor 2x skip connection!
        let w_bytes = vec![0u8; 12 * 3 * 3 * 3 * 4];
        let b_bytes = vec![0u8; 12 * 4];
        let hdr = serde_json::json!({
            "body.0.weight": { "dtype": "F32", "shape": [12, 3, 3, 3], "data_offsets": [0, w_bytes.len()] },
            "body.0.bias": { "dtype": "F32", "shape": [12], "data_offsets": [w_bytes.len(), w_bytes.len() + b_bytes.len()] }
        })
        .to_string();
        let hdr_bytes = hdr.as_bytes();
        // Unique per process and call: the disc-library and disc-node test binaries
        // compile this test too, so a fixed directory lets a concurrent run delete
        // or race this one's model file.
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "disc_sr_engine_test-{}-{}-{}",
            std::process::id(),
            nonce,
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("mini.safetensors");
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
                .unwrap();
            f.write_all(hdr_bytes).unwrap();
            f.write_all(&w_bytes).unwrap();
            f.write_all(&b_bytes).unwrap();
        }
        let model = SrModel::load(&path).unwrap();
        assert_eq!(model.scale, 2);
        let rgb = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let up = model.upscale_rgb24(&rgb, 2, 2, 4, 4).unwrap();
        assert_eq!(up.len(), 4 * 4 * 3);
        // Top-left 2x2 block must match pixel (0,0) = (10,20,30)
        assert_eq!(&up[0..3], &[10, 20, 30]);
        assert_eq!(&up[3..6], &[10, 20, 30]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unavailable_device_preserves_integer_cpu_precision() {
        let dir = std::env::temp_dir().join(format!(
            "model-precision-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let weights: Vec<f32> = (0..12 * 3 * 9)
            .map(|i| ((i % 7) as f32 - 3.0) / 40.0)
            .collect();
        let model = SrModel::load(&write_model(
            &dir,
            "weights.safetensors",
            &[(12, 3)],
            &weights,
        ))
        .unwrap();
        let frame: Vec<u8> = (0..5 * 3 * 3).map(|i| (i * 5) as u8).collect();
        let cpu = model.upscale_rgb24_int8(&frame, 5, 3, 10, 6).unwrap();
        let (fallback, receipt) = model
            .upscale_with_report(&frame, 5, 3, 10, 6, Execution::Integer, ModelBackend::Dsp)
            .unwrap();
        assert_eq!(fallback, cpu);
        assert_eq!(receipt.backend, ModelBackend::Cpu);
        assert_eq!(receipt.device_dispatches, 0);
        assert!(receipt.cpu_dispatches > 0);
        assert!(!receipt.errors.is_empty());
        assert_eq!(receipt.cpu_precision, Execution::Integer);
        assert_eq!(receipt.device_precision, None);
    }

    #[test]
    fn the_model_runs_the_integer_path_and_describes_itself() {
        let dir = std::env::temp_dir().join(format!(
            "disc_sr_engine_plan-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        // One convolution with three input channels and twelve output
        // channels: the enlargement is two.
        let mut weight = vec![0.0f32; 12 * 3 * 9];
        for (index, value) in weight.iter_mut().enumerate() {
            *value = ((index % 7) as f32 - 3.0) / 40.0;
        }
        let path = write_model(&dir, "plan.safetensors", &[(12, 3)], &weight);
        let model = SrModel::load(&path).unwrap();
        let plan = model.kernel_plan();
        assert_eq!(plan.in_channels, 3);
        assert_eq!(plan.out_channels, 3);
        assert_eq!(plan.scale, 2);
        assert_eq!(plan.layers.len(), 1);
        assert_eq!(
            plan.layers[0].weight_layout,
            WeightLayout::SignedBytesChannels
        );
        assert_eq!(plan.layers[0].weight_scales.len(), 12);

        let frame: Vec<u8> = (0..12 * 10 * 3).map(|i| (i % 251) as u8).collect();
        let float = model.upscale_rgb24(&frame, 12, 10, 24, 20).unwrap();
        let integer = model.upscale_rgb24_int8(&frame, 12, 10, 24, 20).unwrap();
        assert_eq!(float.len(), 24 * 20 * 3);
        assert_eq!(integer.len(), 24 * 20 * 3);
        let mut worst = 0.0f32;
        for (a, b) in float.iter().zip(integer.iter()) {
            worst = worst.max((*a as f32 - *b as f32).abs());
        }
        assert!(worst < 8.0, "the integer path drifted by {worst} levels");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // Recurrent multi-frame super-resolution
    // -----------------------------------------------------------------------

    /// A deterministic grayscale patterned frame: a fixed texture whose
    /// every pixel differs from its neighbours, so the motion estimate has
    /// a unique answer. `base` shifts every level by the same amount.
    fn patterned_frame(width: usize, height: usize, base: i32) -> Vec<u8> {
        (0..width * height * 3)
            .map(|i| {
                let p = i / 3;
                let x = p % width;
                let y = p / width;
                (base + (x as i32 * 7 + y as i32 * 13) % 61).clamp(0, 255) as u8
            })
            .collect()
    }

    #[test]
    fn recurrent_config_clamps_every_figure_into_range() {
        let config = RecurrentConfig {
            temporal_weight: -1.0,
            occlusion_margin: 5.0,
            block: 1,
            max_shift: 100,
            output_blend: f32::NAN,
        }
        .normalized();
        assert!((config.temporal_weight - 0.01).abs() < f32::EPSILON);
        assert!((config.occlusion_margin - 1.0).abs() < f32::EPSILON);
        assert_eq!(config.block, 2);
        assert_eq!(config.max_shift, 16);
        assert!((config.output_blend - 0.25).abs() < f32::EPSILON);

        // An odd block rounds up to the even size the estimator needs.
        let config = RecurrentConfig {
            block: 17,
            ..RecurrentConfig::default()
        }
        .normalized();
        assert_eq!(config.block, 18);
    }

    #[test]
    fn motion_field_reports_its_grid_and_clamps_queries() {
        let field = MotionField::zero(16, 32, 32);
        assert_eq!(field.block(), 16);
        assert_eq!(field.scale(), 2);
        assert_eq!(field.columns(), 2);
        assert_eq!(field.rows(), 2);
        assert!(field.is_zero());
        assert_eq!(field.magnitude(), 0);
        assert_eq!(field.moving_blocks(), 0);
        // A pixel outside the measured grid takes the nearest block.
        assert_eq!(field.at(31, 31), field.at(0, 0));
        assert_eq!(field.at(1000, 1000), (0, 0));

        let field = MotionField::uniform(16, 32, 32, -8, 3);
        assert_eq!(field.at(0, 0), (-8, 3));
        assert_eq!(field.at(31, 31), (-8, 3));
        assert_eq!(field.magnitude(), 8);
        assert_eq!(field.moving_blocks(), 4);
        assert!(!field.is_zero());
    }

    #[test]
    fn estimate_motion_recovers_a_known_shift() {
        let width = 64usize;
        let height = 64usize;
        let config = RecurrentConfig::default();
        // A two-dimensional texture whose every block has a unique best
        // match; the second frame is the first moved eight pixels to the
        // right, so every block's content came from eight pixels to the
        // left.
        let texture = |x: usize, y: usize| ((x as i32 * 7 + y as i32 * 13) % 61) as f32 / 64.0;
        let prev: Vec<f32> = (0..width * height)
            .map(|p| texture(p % width, p / width))
            .collect();
        let curr: Vec<f32> = (0..width * height)
            .map(|p| {
                let x = p % width;
                let y = p / width;
                prev[y * width + (x + width - 8) % width]
            })
            .collect();
        let field = estimate_motion(&prev, &curr, width, height, &config);
        // The content moved right, so the field reads left.
        assert_eq!(field.at(32, 32), (-8, 0));
        assert!(!field.is_zero());

        // Identical frames measure no motion.
        let field = estimate_motion(&prev, &prev, width, height, &config);
        assert!(field.is_zero());
    }

    #[test]
    fn warp_moves_the_state_by_the_field() {
        let width = 8usize;
        let height = 8usize;
        let pixels = width * height;
        // Plane 0 ramps across x, planes 1 and 2 are constant.
        let mut planes = vec![0.0f32; pixels * 3];
        for y in 0..height {
            for x in 0..width {
                planes[y * width + x] = x as f32 / 64.0;
                planes[pixels + y * width + x] = 0.5;
                planes[2 * pixels + y * width + x] = 0.25;
            }
        }
        let field = MotionField::uniform(16, width, height, 2, 0);
        let warped = warp_planes(&planes, 3, width, height, &field);
        // Every sample reads two pixels to the right of itself.
        assert!((warped[0] - 2.0 / 64.0).abs() < 1e-6);
        assert!((warped[5] - 7.0 / 64.0).abs() < 1e-6);
        // The last two columns read past the frame and take zero.
        assert_eq!(warped[6], 0.0);
        assert_eq!(warped[7], 0.0);
        // The constant planes carry their value where the source is in
        // frame and zero where it leaves.
        assert!((warped[pixels] - 0.5).abs() < 1e-6);
        assert_eq!(warped[pixels + 6], 0.0);
        assert!((warped[2 * pixels] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn fold_compensates_motion_and_refreshes_occluded_pixels() {
        let width = 32usize;
        let height = 32usize;
        let mut engine = RecurrentSrEngine::with_cpu_dispatch(RecurrentConfig::default());
        // A background with a square, and the same frame with the square
        // moved eight pixels to the right.
        let mut first = vec![40u8; width * height * 3];
        for y in 8..16 {
            for x in 8..16 {
                let p = (y * width + x) * 3;
                first[p] = 200;
                first[p + 1] = 200;
                first[p + 2] = 200;
            }
        }
        // The same frame with the square moved eight pixels to the right,
        // and a second square appearing where no square was.
        let mut second = vec![40u8; width * height * 3];
        for y in 8..16 {
            for x in 16..24 {
                let p = (y * width + x) * 3;
                second[p] = 200;
                second[p + 1] = 200;
                second[p + 2] = 200;
            }
        }
        for y in 24..32 {
            for x in 0..8 {
                let p = (y * width + x) * 3;
                second[p] = 250;
                second[p + 1] = 250;
                second[p + 2] = 250;
            }
        }

        let first_result = engine.process(&first, width, height).unwrap();
        // The first frame passes through: the state starts from it and
        // every pixel is fresh.
        assert_eq!(first_result.frame, first);
        assert_eq!(first_result.diagnostics.frames_folded, 1);
        assert_eq!(first_result.diagnostics.mean_weight, 1.0);
        assert_eq!(first_result.diagnostics.occluded_fraction, 1.0);
        assert_eq!(first_result.diagnostics.max_shift, 0);

        let second_result = engine.process(&second, width, height).unwrap();
        // The square moved eight pixels: the estimate finds it.
        assert!(second_result.diagnostics.moving_fraction > 0.0);
        assert!(second_result.diagnostics.max_shift >= 8);
        // The moved square's new position holds the square.
        for y in 8..16 {
            for x in 16..24 {
                let p = (y * width + x) * 3;
                assert_eq!(second_result.frame[p], 200, "lost the square at ({x}, {y})");
            }
        }
        // The moved square's old position holds the background: the motion
        // compensated it, or the gate refreshed it - either way the old
        // square leaves no ghost.
        for y in 8..16 {
            for x in 8..16 {
                let p = (y * width + x) * 3;
                assert_eq!(
                    second_result.frame[p], 40,
                    "the square left a ghost at ({x}, {y})"
                );
            }
        }
        // The appearing square holds its own value: no motion explains it,
        // so the gate refreshed every one of its pixels.
        for y in 24..32 {
            for x in 0..8 {
                let p = (y * width + x) * 3;
                assert_eq!(
                    second_result.frame[p], 250,
                    "the appearing square was lost at ({x}, {y})"
                );
            }
        }
        // Pixels the motion could not explain were taken off the carried
        // state.
        assert!(second_result.diagnostics.occluded_fraction > 0.0);
        assert_eq!(engine.frames_folded(), 2);
    }

    #[test]
    fn fold_holds_static_content_and_reports_it() {
        let width = 16usize;
        let height = 16usize;
        let frame = patterned_frame(width, height, 40);
        let mut engine = RecurrentSrEngine::with_cpu_dispatch(RecurrentConfig::default());
        for index in 0..10 {
            let result = engine.process(&frame, width, height).unwrap();
            // The frame is identical every time: the estimate finds no
            // motion, every pixel stays explained, and the output is the
            // frame itself.
            assert_eq!(result.frame, frame, "frame {index} drifted");
            assert_eq!(result.diagnostics.frames_folded, index as u64 + 1);
            assert_eq!(result.diagnostics.max_shift, 0);
            if index > 0 {
                assert_eq!(result.diagnostics.occluded_fraction, 0.0);
                assert!((result.diagnostics.mean_weight - 0.35).abs() < 1e-6);
            }
        }
        assert_eq!(engine.frames_folded(), 10);
        let state = engine.state().expect("the state exists");
        // The state holds the frame's own content, normalized.
        let planes = state.planes();
        for c in 0..3 {
            for p in 0..width * height {
                let expected = frame[p * 3 + c] as f32 / 255.0;
                let value = planes[c * width * height + p];
                assert!(
                    (value - expected).abs() < 1e-4,
                    "the state drifted at channel {c}, sample {p}"
                );
            }
        }
    }

    #[test]
    fn recurrent_state_validates_and_resets() {
        let state = RecurrentState::new(3, 4, 4).unwrap();
        assert_eq!(state.channels(), 3);
        assert_eq!(state.width(), 4);
        assert_eq!(state.height(), 4);
        assert!(state.is_fresh());
        assert_eq!(state.frames(), 0);
        assert!(state.plane(3).is_err());
        assert!(state.pixel(0, 4, 0).is_err());
        assert!(state.pixel(0, 0, 9).is_err());
        assert_eq!(state.pixel(0, 0, 0).unwrap(), 0.0);

        let planes = vec![0.5f32; 3 * 4 * 4];
        let state = RecurrentState::from_planes(planes, 4, 4, 7).unwrap();
        assert_eq!(state.frames(), 7);
        assert!(!state.is_fresh());
        assert_eq!(state.pixel(1, 2, 3).unwrap(), 0.5);
        // A plane count that does not tile the geometry is refused.
        assert!(RecurrentState::from_planes(vec![0.0f32; 10], 4, 4, 0).is_err());
        // A geometry without pixels is refused.
        assert!(RecurrentState::new(3, 0, 4).is_err());
        assert!(RecurrentState::new(3, 4, 0).is_err());

        let mut state = RecurrentState::from_planes(vec![0.5f32; 48], 4, 4, 7).unwrap();
        state.reset();
        assert!(state.is_fresh());
        assert_eq!(state.pixel(0, 0, 0).unwrap(), 0.0);
        assert_eq!(state.width(), 4);
    }

    #[test]
    fn a_geometry_change_starts_the_state_over() {
        let mut engine = RecurrentSrEngine::with_cpu_dispatch(RecurrentConfig::default());
        let wide = patterned_frame(32, 32, 40);
        let narrow = patterned_frame(16, 16, 40);
        engine.process(&wide, 32, 32).unwrap();
        assert_eq!(engine.frames_folded(), 1);
        let result = engine.process(&narrow, 16, 16).unwrap();
        // The state no longer described the incoming frame: it starts over.
        assert_eq!(result.diagnostics.frames_folded, 1);
        assert_eq!(engine.frames_folded(), 1);
        let state = engine.state().expect("the state exists");
        assert_eq!(state.width(), 16);
        assert_eq!(state.height(), 16);
        // The first frame of the new geometry passes through.
        assert_eq!(result.frame, narrow);
    }

    #[test]
    fn reset_clears_the_state() {
        let mut engine = RecurrentSrEngine::with_cpu_dispatch(RecurrentConfig::default());
        let frame = patterned_frame(8, 8, 40);
        engine.process(&frame, 8, 8).unwrap();
        engine.process(&frame, 8, 8).unwrap();
        assert_eq!(engine.frames_folded(), 2);
        engine.reset();
        assert_eq!(engine.frames_folded(), 0);
        assert!(engine.state().is_none());
        let result = engine.process(&frame, 8, 8).unwrap();
        assert_eq!(result.diagnostics.frames_folded, 1);
        assert_eq!(result.frame, frame);
    }

    #[test]
    fn the_cpu_dispatch_reports_its_route_and_handoff() {
        let width = 32usize;
        let height = 32usize;
        let frame = patterned_frame(width, height, 40);
        let mut engine = RecurrentSrEngine::with_cpu_dispatch(RecurrentConfig::default());
        let result = engine.process(&frame, width, height).unwrap();
        assert_eq!(result.frame.len(), width * height * 3);
        let report = engine.fusion_report().expect("the fusion job reports");
        assert_eq!(report.engine(), Engine::Cpu);
        assert_eq!(report.planned_engine(), Engine::Cpu);
        assert_eq!(report.planned_device_id(), None);
        assert_eq!(report.engine_label(), "CPU");
        assert!(report.batch() >= 1);
        assert!(report.total_dispatches() >= 1);
        assert!(report.tile_columns() >= 1);
        assert!(report.tile_rows() >= 1);
        // The halo is the full-resolution reach of the motion field plus
        // one pixel for the bilinear warp.
        assert_eq!(report.halo(), 9);
        assert!(report.budget_bytes() > 0);
        // The CPU baseline carries no accelerator binding.
        assert!(!report.bound());
        assert_eq!(report.bound_stages(), None);
        assert_eq!(report.binding_refusal(), None);
        // No accelerator was reported: every accelerator engine is passed
        // over as not present.
        assert_eq!(report.skipped().len(), 3);
        assert!(report
            .skipped()
            .iter()
            .all(|skip| skip.engine != Engine::Cpu
                && skip.reason == npu_scheduler::SkipReason::NotPresent));
        // The handoff is the carried tensor at half precision: two bytes
        // per sample.
        assert_eq!(report.handoff_bytes(), (width * height * 3 * 2) as u64);
        let description = report.describe();
        assert!(description.contains("CPU"));
        assert!(description.contains("handoff"));
        assert!(description.contains("executed on CPU"));
    }

    #[test]
    fn a_planned_accelerator_does_not_become_an_execution_receipt() {
        let report = RecurrentDispatchReport {
            job: 7,
            engine: Engine::Gpu,
            device_id: Some("gpu/selected".into()),
            batch: 1,
            columns: 1,
            rows: 1,
            halo: 0,
            total_dispatches: 1,
            budget_bytes: 4096,
            skipped: Vec::new(),
            binding: None,
            binding_refusal: Some("device unavailable".into()),
            handoff_bytes: 128,
        };
        assert_eq!(report.planned_engine(), Engine::Gpu);
        assert_eq!(report.planned_device_id(), Some("gpu/selected"));
        assert_eq!(report.engine(), Engine::Cpu);
        assert_eq!(report.engine_label(), "CPU");
        assert!(!report.bound());
        assert!(report.describe().contains("handoff executed on CPU"));
        assert!(report.describe().contains("binding refused"));
    }

    #[test]
    fn graph_binding_requires_the_exact_planned_device() {
        let mut first = EngineCapability::gpu((8, 8, 1), 4096);
        first.device_id = Some("gpu/first".into());
        let mut second = EngineCapability::gpu((16, 16, 1), 8192);
        second.device_id = Some("gpu/second".into());
        let capabilities = [first, second];
        let selected = capability_for_plan(&capabilities, Engine::Gpu, Some("gpu/second"))
            .expect("the matching device is available");
        assert_eq!(selected.device_bytes, 8192);
        assert!(capability_for_plan(&capabilities, Engine::Gpu, Some("gpu/missing")).is_none());
        assert!(capability_for_plan(&capabilities, Engine::Gpu, None).is_none());
    }

    #[test]
    fn upscale_enlarges_the_fused_sequence() {
        let width = 16usize;
        let height = 16usize;
        let factor = 2usize;
        let frame = patterned_frame(width, height, 40);
        let frames: Vec<&[u8]> = vec![frame.as_slice(), frame.as_slice()];

        let mut engine = RecurrentSrEngine::with_cpu_dispatch(RecurrentConfig::default());
        let output = engine
            .upscale(None, &frames, width, height, factor)
            .unwrap();
        assert_eq!(output.width, width * factor);
        assert_eq!(output.height, height * factor);
        assert_eq!(output.frame.len(), width * factor * height * factor * 3);
        assert_eq!(output.diagnostics.frames_folded, 2);
        assert_eq!(output.fusion.engine(), Engine::Cpu);
        assert_eq!(output.enlarge.engine(), Engine::Cpu);
        assert_eq!(output.enlarge.job(), output.fusion.job() + 1);
        assert_eq!(
            output.enlarge.handoff_bytes(),
            (width * height * 3 * 2) as u64
        );
        assert_eq!(engine.frames_folded(), 2);

        // The same sequence produces the same bytes.
        let mut again = RecurrentSrEngine::with_cpu_dispatch(RecurrentConfig::default());
        let repeated = again.upscale(None, &frames, width, height, factor).unwrap();
        assert_eq!(output.frame, repeated.frame);
    }

    #[test]
    fn upscale_runs_the_sequence_through_a_model() {
        // Unique per process and call: the disc-library and disc-node test
        // binaries compile this test too, so a fixed directory lets a
        // concurrent run delete or race this one's model file.
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "disc_sr_engine_recurrent-{}-{}-{}",
            std::process::id(),
            nonce,
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        // One convolution with zero weights: the model's own arithmetic is
        // measured elsewhere; here the sequence path is what matters.
        let weight = vec![0.0f32; 12 * 3 * 9];
        let path = write_model(&dir, "recurrent.safetensors", &[(12, 3)], &weight);
        let model = SrModel::load(&path).unwrap();
        assert_eq!(model.scale, 2);

        let width = 16usize;
        let height = 16usize;
        let frame = patterned_frame(width, height, 40);
        let frames: Vec<&[u8]> = vec![frame.as_slice()];
        let mut engine = RecurrentSrEngine::with_cpu_dispatch(RecurrentConfig::default());
        let output = engine
            .upscale(Some(&model), &frames, width, height, 2)
            .unwrap();
        assert_eq!(output.width, 32);
        assert_eq!(output.height, 32);
        assert_eq!(output.frame.len(), 32 * 32 * 3);
        assert_eq!(output.enlarge.job(), output.fusion.job() + 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_discover_dispatch_routes_and_reports() {
        let width = 16usize;
        let height = 16usize;
        let frame = patterned_frame(width, height, 40);
        let mut engine = RecurrentSrEngine::new(RecurrentConfig::default());
        let result = engine.process(&frame, width, height).unwrap();
        // The first frame passes through whatever route the job took.
        assert_eq!(result.frame, frame);
        let report = engine.fusion_report().expect("the fusion job reports");
        assert!(report.batch() >= 1);
        assert!(report.total_dispatches() >= 1);
        assert!(report.tile_columns() >= 1);
        assert!(report.tile_rows() >= 1);
        assert_eq!(report.handoff_bytes(), (width * height * 3 * 2) as u64);
        // A binding, when one was attempted, is recorded with its stages;
        // a refusal is recorded as a refusal.
        if let Some(stages) = report.bound_stages() {
            assert!(stages >= 1);
        }
        assert!(!report.describe().is_empty());
    }

    #[test]
    fn the_engine_refuses_malformed_input() {
        let mut engine = RecurrentSrEngine::with_cpu_dispatch(RecurrentConfig::default());
        // A frame whose bytes do not match its geometry.
        assert!(engine.process(&[0u8; 10], 2, 2).is_err());
        // A zero extent.
        assert!(engine.process(&[], 0, 5).is_err());
        assert!(engine.process(&[], 5, 0).is_err());
        // An empty sequence.
        let frame = patterned_frame(4, 4, 40);
        assert!(engine.upscale(None, &[], 4, 4, 2).is_err());
        // A zero enlargement factor.
        let frames: Vec<&[u8]> = vec![frame.as_slice()];
        assert!(engine.upscale(None, &frames, 4, 4, 0).is_err());
    }

    #[test]
    #[ignore = "requires live NPU hardware and general.safetensors"]
    fn live_npu_fused_srvgg_matches_cpu_and_benchmarks_dvd_frame() {
        let weights = std::env::var_os("DISC_SR_WEIGHTS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                let local = std::env::var_os("LOCALAPPDATA")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                local
                    .join("Programs")
                    .join("Disc Library")
                    .join("general.safetensors")
            });
        let model = SrModel::load(&weights).expect("load general.safetensors");
        assert_eq!(model.layers.len(), 34);
        assert_eq!(model.scale, 4);

        let model_layers: Vec<disc_os_ffi::compute::ModelLayer<'_>> = model
            .layers
            .iter()
            .map(|layer| disc_os_ffi::compute::ModelLayer {
                weights: &layer.weights,
                bias: &layer.bias,
                prelu: layer.prelu.as_deref(),
                in_channels: layer.in_c,
                out_channels: layer.out_c,
            })
            .collect();
        let last_out = model.layers.last().unwrap().out_c;

        // 1. Accuracy check on 64x64 patterned patch: fused NPU vs CPU FP32.
        let (pw, ph) = (64usize, 64usize);
        let patch_rgb = patterned_frame(pw, ph, 40);
        let mut patch_chw = vec![0.0f32; 3 * pw * ph];
        for y in 0..ph {
            for x in 0..pw {
                let base = (y * pw + x) * 3;
                patch_chw[y * pw + x] = patch_rgb[base] as f32 / 255.0;
                patch_chw[pw * ph + y * pw + x] = patch_rgb[base + 1] as f32 / 255.0;
                patch_chw[2 * pw * ph + y * pw + x] = patch_rgb[base + 2] as f32 / 255.0;
            }
        }
        let cpu_t0 = std::time::Instant::now();
        let mut cpu_cur = patch_chw.clone();
        for layer in &model.layers {
            cpu_cur = conv3x3_winograd(&cpu_cur, layer, ph, pw);
        }
        let cpu_ms = cpu_t0.elapsed().as_secs_f64() * 1000.0;

        let scope = disc_os_ffi::compute::npu_session_scope();
        let npu_compile_t0 = std::time::Instant::now();
        let npu_cur = disc_os_ffi::compute::convolve_model(
            &patch_chw,
            pw,
            ph,
            &model_layers,
            model._in_channels,
            last_out,
            model.model_key,
        )
        .expect("fused QNN HTP 34-layer execution must succeed");
        let npu_compile_ms = npu_compile_t0.elapsed().as_secs_f64() * 1000.0;

        let npu_warm_t0 = std::time::Instant::now();
        let _ = disc_os_ffi::compute::convolve_model(
            &patch_chw,
            pw,
            ph,
            &model_layers,
            model._in_channels,
            last_out,
            model.model_key,
        )
        .expect("warm fused QNN HTP execution must succeed");
        let npu_warm_ms = npu_warm_t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(npu_cur.len(), cpu_cur.len());
        let mut max_abs = 0.0f32;
        let mut mse = 0.0f64;
        for (&a, &b) in cpu_cur.iter().zip(npu_cur.iter()) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            mse += f64::from(d) * f64::from(d);
        }
        mse /= cpu_cur.len() as f64;
        let psnr = if mse > 0.0 {
            10.0 * (1.0f64 / mse).log10()
        } else {
            f64::INFINITY
        };
        eprintln!(
            "[NPU 64x64] cpu_fp32={cpu_ms:.1}ms, npu_compile+run={npu_compile_ms:.1}ms, npu_warm={npu_warm_ms:.2}ms, max_abs={max_abs:.5}, psnr={psnr:.2}dB"
        );
        assert!(
            psnr >= 35.0 && max_abs < 0.05,
            "fused NPU diverged from CPU FP32: max_abs={max_abs}, psnr={psnr}"
        );

        // 2. Full 720x480 DVD frame benchmark: full-frame fused NPU vs tiled upscale_rgb24_report.
        let (dw, dh) = (720usize, 480usize);
        let dvd_rgb = patterned_frame(dw, dh, 40);
        let mut dvd_chw = vec![0.0f32; 3 * dw * dh];
        for y in 0..dh {
            for x in 0..dw {
                let base = (y * dw + x) * 3;
                dvd_chw[y * dw + x] = dvd_rgb[base] as f32 / 255.0;
                dvd_chw[dw * dh + y * dw + x] = dvd_rgb[base + 1] as f32 / 255.0;
                dvd_chw[2 * dw * dh + y * dw + x] = dvd_rgb[base + 2] as f32 / 255.0;
            }
        }
        let full_c0 = std::time::Instant::now();
        let full_res = disc_os_ffi::compute::convolve_model_nhwc_f16(
            &dvd_chw,
            dw,
            dh,
            &model_layers,
            model._in_channels,
            last_out,
            model.model_key,
        );
        let full_c_ms = full_c0.elapsed().as_secs_f64() * 1000.0;
        match full_res {
            Ok(_) => {
                let detail = disc_os_ffi::compute::last_npu_detail().unwrap_or_default();
                let full_w0 = std::time::Instant::now();
                let iters = 5usize;
                for _ in 0..iters {
                    let _ = disc_os_ffi::compute::convolve_model_nhwc_f16(
                        &dvd_chw,
                        dw,
                        dh,
                        &model_layers,
                        model._in_channels,
                        last_out,
                        model.model_key,
                    )
                    .unwrap();
                }
                let full_w_ms = full_w0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                eprintln!(
                    "[NPU 720x480 FULL-FRAME NHWC_F16] compile+run={full_c_ms:.1}ms, warm={full_w_ms:.2}ms ({:.1} fps)\n  detail={detail}",
                    1000.0 / full_w_ms
                );
            }
            Err(e) => {
                eprintln!("[NPU 720x480 FULL-FRAME] failed: {e}");
            }
        }

        // 3. End-to-end SrModel::upscale_rgb24_report (720x480 -> 1440x1080).
        let _ = crate::accelerator::configure("npu", 256, 16, 16.667);
        let e2e_c0 = std::time::Instant::now();
        let (out1, rec1) = model
            .upscale_rgb24_report(&dvd_rgb, dw, dh, 1440, 1080)
            .expect("e2e npu frame 1");
        let e2e_c_ms = e2e_c0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out1.len(), 1440 * 1080 * 3);
        assert_eq!(rec1.backend, ModelBackend::Npu);
        assert_eq!(rec1.cpu_dispatches, 0);
        assert!(rec1.errors.is_empty(), "errors: {:?}", rec1.errors);
        let e2e_w0 = std::time::Instant::now();
        let iters = 5usize;
        for _ in 0..iters {
            let (_, rec) = model
                .upscale_rgb24_report(&dvd_rgb, dw, dh, 1440, 1080)
                .expect("e2e npu warm frame");
            assert_eq!(rec.cpu_dispatches, 0);
        }
        let e2e_w_ms = e2e_w0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        eprintln!(
            "[E2E FULL-FRAME 720x480->1440x1080] frame1={e2e_c_ms:.1}ms, warm={e2e_w_ms:.2}ms ({:.1} fps), dispatches={}",
            1000.0 / e2e_w_ms,
            rec1.device_dispatches
        );

        // 4. End-to-end 4K proof: 720x480 -> 2880x2160 (4:3 4K active) + 3840x2160 H.264 encode/decode!
        let k4_t0 = std::time::Instant::now();
        let (out_4k, rec_4k) = model
            .upscale_rgb24_report(&dvd_rgb, dw, dh, 2880, 2160)
            .expect("e2e npu 4k frame 1");
        assert_eq!(out_4k.len(), 2880 * 2160 * 3);
        assert_eq!(rec_4k.backend, ModelBackend::Npu);
        assert_eq!(rec_4k.cpu_dispatches, 0);
        let k4_warm_t0 = std::time::Instant::now();
        let mut last_4k = out_4k;
        for _ in 0..3 {
            let (frame, rec) = model
                .upscale_rgb24_report(&dvd_rgb, dw, dh, 2880, 2160)
                .expect("e2e npu 4k warm");
            assert_eq!(rec.cpu_dispatches, 0);
            last_4k = frame;
        }
        let k4_sr_ms = k4_warm_t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let yuv_t0 = std::time::Instant::now();
        let (y4, u4, v4) =
            crate::media_pipeline::color::rgb24_to_yuv420p(&last_4k, 2880, 2160).expect("4k yuv");
        let yuv_ms = yuv_t0.elapsed().as_secs_f64() * 1000.0;

        // Encode padded 3840x2160 4K frame with owned H.264 Level 5.1 encoder and verify decode!
        let mut py = vec![16u8; 3840 * 2160];
        let mut pu = vec![128u8; 1920 * 1080];
        let mut pv = vec![128u8; 1920 * 1080];
        for row in 0..2160 {
            py[row * 3840 + 480..row * 3840 + 480 + 2880]
                .copy_from_slice(&y4[row * 2880..(row + 1) * 2880]);
        }
        for row in 0..1080 {
            pu[row * 1920 + 240..row * 1920 + 240 + 1440]
                .copy_from_slice(&u4[row * 1440..(row + 1) * 1440]);
            pv[row * 1920 + 240..row * 1920 + 240 + 1440]
                .copy_from_slice(&v4[row * 1440..(row + 1) * 1440]);
        }
        let topo = crate::media_pipeline::compute::ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Yolo,
            false,
        );
        let mut enc_4k = crate::media_pipeline::h264::RealH264Encoder::new(3840, 2160, 24, 60_000);
        let enc_t0 = std::time::Instant::now();
        let (idr_4k, _) = enc_4k.encode_yuv420p(&topo, &py, &pu, &pv, 0, true);
        let idr_ms = enc_t0.elapsed().as_secs_f64() * 1000.0;
        let enc_p0 = std::time::Instant::now();
        let (p_4k, _) = enc_4k.encode_yuv420p(&topo, &py, &pu, &pv, 41_708, false);
        let p_ms = enc_p0.elapsed().as_secs_f64() * 1000.0;
        let mut dec_4k =
            crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&enc_4k.avcc_record())
                .expect("configure 4K H.264 decoder");
        let dec_t0 = std::time::Instant::now();
        dec_4k
            .decode_avcc_sample_checked(&idr_4k.avcc_sample)
            .expect("decode 4K IDR");
        dec_4k
            .decode_avcc_sample_checked(&p_4k.avcc_sample)
            .expect("decode 4K P-frame");
        let dec_ms = dec_t0.elapsed().as_secs_f64() * 1000.0 / 2.0;
        eprintln!(
            "[4K 720x480->3840x2160] total_init={:.1}ms, npu_4k_sr={k4_sr_ms:.2}ms ({:.1} fps), yuv={yuv_ms:.2}ms, h264_4k_idr={idr_ms:.2}ms, h264_4k_p={p_ms:.2}ms, h264_4k_verify_dec={dec_ms:.2}ms, idr_bytes={}, p_bytes={}",
            k4_t0.elapsed().as_secs_f64() * 1000.0,
            1000.0 / k4_sr_ms,
            idr_4k.avcc_sample.len(),
            p_4k.avcc_sample.len()
        );
        scope.close().expect("close NPU session scope");
    }

    #[test]
    #[ignore = "requires live GPU hardware and general.safetensors"]
    fn live_gpu_fused_srvgg_matches_cpu_and_benchmarks_dvd_frame() {
        let model_path = std::env::var("DISC_TEST_MODEL").unwrap_or_else(|_| {
            let local = std::env::var("LOCALAPPDATA").unwrap_or_default();
            format!(r"{local}\Programs\Disc Library\general.safetensors")
        });
        let model =
            SrModel::load(std::path::Path::new(&model_path)).expect("load general.safetensors");
        let report = disc_os_ffi::compute::probe();
        eprintln!(
            "[GPU PROBE] devices={:?}, direct_ml={:?}, gpu={:?}",
            report
                .devices
                .iter()
                .map(|d| (&d.id, &d.backend, &d.name))
                .collect::<Vec<_>>(),
            report.direct_ml,
            report.gpu
        );
        let gpu_id = report
            .devices
            .into_iter()
            .find(|d| d.backend != "npu")
            .map(|d| format!("{}:{}", d.backend, d.id))
            .expect("no GPU device detected");

        // 1. Accuracy vs CPU FP32 Winograd on 64x64 synthetic pattern.
        let (w, h) = (64usize, 64usize);
        let mut input = vec![0.0f32; 3 * w * h];
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    input[c * h * w + y * w + x] = ((x * 7 + y * 13 + c * 53) % 256) as f32 / 255.0;
                }
            }
        }
        let mut cpu_cur = input.clone();
        let cpu_t0 = std::time::Instant::now();
        for layer in &model.layers {
            cpu_cur = conv3x3_winograd(&cpu_cur, layer, h, w);
        }
        let cpu_ms = cpu_t0.elapsed().as_secs_f64() * 1000.0;

        let model_layers: Vec<disc_os_ffi::compute::ModelLayer<'_>> = model
            .layers
            .iter()
            .map(|layer| disc_os_ffi::compute::ModelLayer {
                weights: &layer.weights,
                bias: &layer.bias,
                prelu: layer.prelu.as_deref(),
                in_channels: layer.in_c,
                out_channels: layer.out_c,
            })
            .collect();
        let last_out = model.layers.last().unwrap().out_c;
        disc_os_ffi::compute::JOB_DEVICE.set(Some(gpu_id.clone()));

        let g_t0 = std::time::Instant::now();
        let gpu_out = disc_os_ffi::compute::convolve_model_gpu(
            &input,
            w,
            h,
            &model_layers,
            model._in_channels,
            last_out,
            model.model_key,
        )
        .expect("fused GPU execution failed");
        let gpu_cold_ms = g_t0.elapsed().as_secs_f64() * 1000.0;
        let g_t1 = std::time::Instant::now();
        let _ = disc_os_ffi::compute::convolve_model_gpu(
            &input,
            w,
            h,
            &model_layers,
            model._in_channels,
            last_out,
            model.model_key,
        )
        .expect("fused GPU warm execution failed");
        let gpu_warm_ms = g_t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(gpu_out.len(), cpu_cur.len());
        let mut mse = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&a, &b) in gpu_out.iter().zip(cpu_cur.iter()) {
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            mse += (d as f64) * (d as f64);
        }
        mse /= cpu_cur.len() as f64;
        let psnr = if mse == 0.0 {
            99.0
        } else {
            -10.0 * mse.log10()
        };
        eprintln!(
            "[GPU 64x64 ({gpu_id})] cpu={cpu_ms:.1}ms, gpu_cold={gpu_cold_ms:.1}ms, gpu_warm={gpu_warm_ms:.2}ms, max_abs={max_abs:.5}, psnr={psnr:.2} dB"
        );
        assert!(
            psnr >= 35.0,
            "Fused GPU PSNR too low: {psnr:.2} dB (max_abs={max_abs})"
        );

        // 2. End-to-end 720x480 -> 1440x1080 on GPU pinned via upscale_rgb24_on_device_report.
        let (dw, dh) = (720usize, 480usize);
        let mut dvd_rgb = vec![0u8; dw * dh * 3];
        for y in 0..dh {
            for x in 0..dw {
                let p = (y * dw + x) * 3;
                dvd_rgb[p] = ((x * 5 + y * 3) % 256) as u8;
                dvd_rgb[p + 1] = ((x * 11 + y * 7) % 256) as u8;
                dvd_rgb[p + 2] = ((x * 17 + y * 13) % 256) as u8;
            }
        }
        let e0 = std::time::Instant::now();
        let (out1, rec1) = model
            .upscale_with_report(
                &dvd_rgb,
                dw,
                dh,
                1440,
                1080,
                Execution::Float,
                ModelBackend::Gpu,
            )
            .expect("gpu e2e frame 1");
        let cold_ms = e0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out1.len(), 1440 * 1080 * 3);
        assert_eq!(rec1.backend, ModelBackend::Gpu);
        assert_eq!(rec1.cpu_dispatches, 0);
        assert!(rec1.errors.is_empty(), "errors: {:?}", rec1.errors);
        let e1 = std::time::Instant::now();
        let iters = 3usize;
        for _ in 0..iters {
            let (_, rec) = model
                .upscale_with_report(
                    &dvd_rgb,
                    dw,
                    dh,
                    1440,
                    1080,
                    Execution::Float,
                    ModelBackend::Gpu,
                )
                .expect("gpu e2e warm");
            assert_eq!(rec.cpu_dispatches, 0);
        }
        let warm_ms = e1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        eprintln!(
            "[GPU E2E 720x480->1440x1080 ({gpu_id})] cold={cold_ms:.1}ms, warm={warm_ms:.2}ms ({:.1} fps), dispatches={}",
            1000.0 / warm_ms,
            rec1.device_dispatches
        );
    }

    #[test]
    #[ignore = "requires live NPU hardware and general.safetensors"]
    fn live_overlapped_npu_stage3_pipeline_throughput() {
        let model_path = std::env::var("DISC_TEST_MODEL").unwrap_or_else(|_| {
            let local = std::env::var("LOCALAPPDATA").unwrap_or_default();
            format!(r"{local}\Programs\Disc Library\general.safetensors")
        });
        let model = std::sync::Arc::new(
            SrModel::load(std::path::Path::new(&model_path)).expect("load general.safetensors"),
        );
        let _ = crate::accelerator::configure("auto", 256, 16, 16.667);
        let workers = ModelBackend::parallel_workers();
        eprintln!("[PIPELINE] discovered workers={workers:?}");
        assert!(!workers.is_empty(), "expected >= 1 hardware accelerator");
        let (dw, dh, ow, oh) = (720usize, 480usize, 1440usize, 1080usize);
        let mut frame = vec![0u8; dw * dh * 3];
        for y in 0..dh {
            for x in 0..dw {
                let p = (y * dw + x) * 3;
                frame[p] = ((x * 5 + y * 3) % 256) as u8;
                frame[p + 1] = ((x * 11 + y * 7) % 256) as u8;
                frame[p + 2] = ((x * 17 + y * 13) % 256) as u8;
            }
        }
        // Verify bit-exact parity between split NPU raw+finish and standard upscale_rgb24_report.
        let scope = disc_os_ffi::compute::npu_session_scope();
        let (ref_rgb, ref_rec) = model
            .upscale_rgb24_on_backend(&frame, dw, dh, ow, oh, ModelBackend::Npu, None)
            .expect("ref npu frame");
        assert_eq!(ref_rec.cpu_dispatches, 0);
        let raw0 = model
            .run_npu_raw_f16(&frame, dw, dh, None)
            .expect("split npu raw frame");
        let split_rgb = model
            .finish_npu_raw_f16(&raw0, ow, oh)
            .expect("split npu finish frame");
        assert_eq!(
            ref_rgb, split_rgb,
            "split NPU path must be bit-exact with standard path"
        );
        let _ = scope.close();

        // Benchmark 12 overlapped frames: Thread 1 = NPU raw_f16, Thread 2 = CPU finish + BT.709 + CAS + H.264!
        let total_frames = 12usize;
        let (tx, rx) = std::sync::mpsc::sync_channel::<NpuRawOutput>(2);
        let topo = crate::media_pipeline::compute::ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Yolo,
            false,
        );
        let mut enc = crate::media_pipeline::h264::RealH264Encoder::new(1920, 1080, 24, 14_000);
        let t0 = std::time::Instant::now();
        std::thread::scope(|s| {
            let m_npu = std::sync::Arc::clone(&model);
            let f_ref = &frame;
            let npu_h = s.spawn(move || {
                let sc = disc_os_ffi::compute::npu_session_scope();
                // Warm graph once before timing loop? No, already cached inside same process? Wait: new scope opens fresh session!
                let _ = m_npu.run_npu_raw_f16(f_ref, dw, dh, None).expect("warm");
                let wt0 = std::time::Instant::now();
                for _ in 0..total_frames {
                    let raw = m_npu
                        .run_npu_raw_f16(f_ref, dw, dh, None)
                        .expect("npu iter");
                    tx.send(raw).expect("send raw");
                }
                let npu_ms = wt0.elapsed().as_secs_f64() * 1000.0;
                drop(tx);
                let _ = sc.close();
                npu_ms
            });
            let mut idx = 0u64;
            while let Ok(raw) = rx.recv() {
                let rgb = model.finish_npu_raw_f16(&raw, ow, oh).expect("finish");
                let (mut y, u, v) =
                    crate::media_pipeline::color::rgb24_to_yuv420p_bt709(&rgb, ow, oh)
                        .expect("yuv");
                crate::media_pipeline::cleanup::cas_luma(&mut y, ow, oh, 0.24);
                let mut py = vec![16u8; 1920 * 1080];
                let mut pu = vec![128u8; 960 * 540];
                let mut pv = vec![128u8; 960 * 540];
                for r in 0..1080 {
                    py[r * 1920 + 240..r * 1920 + 240 + 1440]
                        .copy_from_slice(&y[r * 1440..(r + 1) * 1440]);
                }
                for r in 0..540 {
                    pu[r * 960 + 120..r * 960 + 120 + 720]
                        .copy_from_slice(&u[r * 720..(r + 1) * 720]);
                    pv[r * 960 + 120..r * 960 + 120 + 720]
                        .copy_from_slice(&v[r * 720..(r + 1) * 720]);
                }
                let _ = enc.encode_yuv420p(&topo, &py, &pu, &pv, idx * 41_708, idx == 0);
                idx += 1;
            }
            let npu_ms = npu_h.join().expect("join npu");
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[OVERLAPPED 3-STAGE 1080p E2E] {total_frames} frames: npu_steady={:.2}ms/frame ({:.2} fps), wall_incl_cold={total_ms:.1}ms",
                npu_ms / total_frames as f64,
                1000.0 * total_frames as f64 / npu_ms
            );
        });
    }
}
