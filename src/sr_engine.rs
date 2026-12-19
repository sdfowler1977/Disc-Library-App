//! Pure-Rust SafeTensors loader and SRVGGNetCompact super-resolution
//! engine.
//!
//! The engine has three parts that work together:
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
use serde_json::Value;
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::types::MemoryPolicy;

pub type R<T> = Result<T, String>;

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
                .map(|x| x.as_u64().ok_or_else(|| "Invalid dim".to_string()).map(|d| d as usize))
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
    /// Discover the topology. The core count comes from the scheduler, and
    /// the memory ceiling from the same policy the rest of the product
    /// runs under, so the engine never plans more work than the machine
    /// may hold.
    ///
    /// The machine does not change under a running engine, so the answer
    /// is kept: a frame may ask for the topology several times.
    pub fn discover() -> Self {
        static TOPOLOGY: std::sync::OnceLock<SrTopology> = std::sync::OnceLock::new();
        *TOPOLOGY.get_or_init(|| {
            let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
            Self {
                cores: topology.cpu_cores.max(1),
                memory_ceiling_bytes: topology.memory.resident_ceiling_bytes,
            }
        })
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
}

impl SrModel {
    pub fn load(path: &Path) -> R<Self> {
        let st = SafeTensors::load(path)?;
        let mut indices: Vec<usize> = st
            .tensors
            .keys()
            .filter_map(|k| k.strip_prefix("body.")?.strip_suffix(".weight")?.parse().ok())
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
            return Err(format!("Invalid output channels {last_out} for {out_channels}"));
        }
        let sq = last_out / out_channels;
        let scale = (sq as f64).sqrt().round() as usize;
        if scale == 0 || scale * scale != sq {
            return Err(format!("Invalid pixel shuffle factor {sq}"));
        }
        let channels = layers.iter().map(|l| l.out_c.max(l.in_c)).max().unwrap_or(1);
        Ok(Self {
            layers,
            scale,
            _in_channels: in_channels,
            out_channels,
            channels,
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
    pub fn upscale_rgb24(&self, rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> R<Vec<u8>> {
        self.upscale_with(rgb, w, h, ow, oh, Execution::Float)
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

    fn upscale_with(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        ow: usize,
        oh: usize,
        execution: Execution,
    ) -> R<Vec<u8>> {
        if rgb.len() != w * h * 3 {
            return Err(format!(
                "RGB24 buffer size mismatch: got {}, expected {}",
                rgb.len(),
                w * h * 3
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
        let s = self.scale;
        let sh = h * s;
        let sw = w * s;
        let mut y_out = vec![0.0f32; 3 * sh * sw];
        let tile = 192usize;
        let pad = 32usize;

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
        let patch = (tile + pad).max(1);
        let bytes_per_tile = (3 + self.channels) * patch * patch * std::mem::size_of::<f32>();
        let max_workers = topology.workers(tiles.len(), bytes_per_tile).max(1);

        let results: Vec<(usize, usize, usize, usize, Vec<f32>)> = std::thread::scope(|scope| {
            let chunk_size = (tiles.len() + max_workers - 1) / max_workers.max(1);
            let mut handles = Vec::new();
            for chunk in tiles.chunks(chunk_size.max(1)) {
                let x_ref = &x;
                handles.push(scope.spawn(move || {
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
                                patch[dst_row..dst_row + tw]
                                    .copy_from_slice(&x_ref[src_row..src_row + tw]);
                            }
                        }
                        let out_patch = self.forward_chw(&patch, th, tw, execution);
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
                }));
            }
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_default())
                .collect()
        });

        for (y0, x0, ch_h, ch_w, patch) in results {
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
        for y in 0..oh {
            for ix in 0..ow {
                let base = (y * ow + ix) * 3;
                for ch in 0..3 {
                    let v = (resized[ch * oh * ow + y * ow + ix] * 255.0).round();
                    out_rgb[base + ch] = v.clamp(0.0, 255.0) as u8;
                }
            }
        }
        Ok(out_rgb)
    }

    fn forward_chw(&self, input: &[f32], h: usize, w: usize, execution: Execution) -> Vec<f32> {
        let mut cur = input.to_vec();
        for layer in &self.layers {
            cur = match execution {
                Execution::Float => conv3x3_winograd(&cur, layer, h, w),
                Execution::Integer => conv3x3_integer(&cur, layer, h, w),
            };
        }
        // PixelShuffle(scale) + nearest-neighbor residual skip from input
        let s = self.scale;
        let out_c = self.out_channels;
        let sh = h * s;
        let sw = w * s;
        let mut out = vec![0.0f32; out_c * sh * sw];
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

const WINOGRAD_A_T: [[f32; 4]; 2] = [
    [1.0, 1.0, 1.0, 0.0],
    [0.0, 1.0, -1.0, -1.0],
];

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
            // The accumulation across the input channels.
            for oc in 0..layer.out_c {
                let weights = &layer.winograd[(oc * layer.in_c + ic) * 16..][..16];
                for k in 0..16 {
                    let u = weights[k];
                    let acc_row = &mut acc[(oc * 16 + k) * block..][..len];
                    let v_row = &transformed[k * block..][..len];
                    for (a, v) in acc_row.iter_mut().zip(v_row.iter()) {
                        *a += u * *v;
                    }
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
        let a = if alpha.len() == 1 { alpha[0] } else { alpha[oc] };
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

pub fn bicubic_resize_chw(
    src: &[f32],
    channels: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
) -> Vec<f32> {
    let mut tmp = vec![0.0f32; channels * sh * dw];
    let sx_ratio = sw as f32 / dw as f32;
    let sy_ratio = sh as f32 / dh as f32;
    for ch in 0..channels {
        let s_plane = &src[ch * sh * sw..(ch + 1) * sh * sw];
        let t_plane = &mut tmp[ch * sh * dw..(ch + 1) * sh * dw];
        for y in 0..sh {
            for x in 0..dw {
                let gx = (x as f32 + 0.5) * sx_ratio - 0.5;
                let ix = gx.floor() as isize;
                let mut sum = 0.0f32;
                let mut wsum = 0.0f32;
                for k in -1..=2 {
                    let px = (ix + k).clamp(0, sw as isize - 1) as usize;
                    let wt = cubic_weight(gx - (ix + k) as f32);
                    sum += s_plane[y * sw + px] * wt;
                    wsum += wt;
                }
                t_plane[y * dw + x] = if wsum != 0.0 { sum / wsum } else { sum };
            }
        }
    }
    let mut dst = vec![0.0f32; channels * dh * dw];
    for ch in 0..channels {
        let t_plane = &tmp[ch * sh * dw..(ch + 1) * sh * dw];
        let d_plane = &mut dst[ch * dh * dw..(ch + 1) * dh * dw];
        for y in 0..dh {
            let gy = (y as f32 + 0.5) * sy_ratio - 0.5;
            let iy = gy.floor() as isize;
            for x in 0..dw {
                let mut sum = 0.0f32;
                let mut wsum = 0.0f32;
                for k in -1..=2 {
                    let py = (iy + k).clamp(0, sh as isize - 1) as usize;
                    let wt = cubic_weight(gy - (iy + k) as f32);
                    sum += t_plane[py * dw + x] * wt;
                    wsum += wt;
                }
                d_plane[y * dw + x] = if wsum != 0.0 { sum / wsum } else { sum };
            }
        }
    }
    dst
}

/// The size of the block the motion gate measures, in pixels.
const MOTION_BLOCK: usize = 16;

/// The difference, in levels, below which a block counts as still.
const STILL_LEVELS: f32 = 8.0;

/// The difference, in levels, above which a block counts as moving.
const MOVING_LEVELS: f32 = 32.0;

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
        if self.w != w || self.h != h || self.band.len() != w * h * 3 {
            self.w = w;
            self.h = h;
            self.band = low_band(frame, w, h);
            return frame.to_vec();
        }
        let current = low_band(frame, w, h);
        let weights = motion_weights(&current, &self.band, w, h, self.strength);
        let blocks_x = w.div_ceil(MOTION_BLOCK);
        let mut out = vec![0u8; frame.len()];
        let mut carried = vec![0u8; frame.len()];
        for by in 0..h.div_ceil(MOTION_BLOCK) {
            for bx in 0..blocks_x {
                let alpha = weights[by * blocks_x + bx];
                let y0 = by * MOTION_BLOCK;
                let y1 = (y0 + MOTION_BLOCK).min(h);
                let x0 = bx * MOTION_BLOCK;
                let x1 = (x0 + MOTION_BLOCK).min(w);
                for y in y0..y1 {
                    for x in x0..x1 {
                        let p = y * w + x;
                        for ch in 0..3 {
                            let index = ch * w * h + p;
                            let now = current[index] as f32;
                            let before = self.band[index] as f32;
                            let level = (now + alpha * (before - now)).round().clamp(0.0, 255.0);
                            carried[index] = level as u8;
                            let value = frame[p * 3 + ch] as f32 + (level - now);
                            out[p * 3 + ch] = value.round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
        self.band = carried;
        out
    }
}

/// The low-frequency band of a frame: the per-channel binomial blur, one
/// plane per channel. The rows are walked in bands so the working set stays
/// small whatever the frame size is.
fn low_band(frame: &[u8], w: usize, h: usize) -> Vec<u8> {
    let plane = w * h;
    let mut out = vec![0u8; 3 * plane];
    const BAND: usize = 32;
    let mut y0 = 0usize;
    while y0 < h {
        let y1 = (y0 + BAND).min(h);
        for ch in 0..3 {
            // The horizontal pass over the band and the row above and below
            // it.
            let ha0 = y0.saturating_sub(1);
            let ha1 = (y1 + 1).min(h);
            let rows = ha1 - ha0;
            let mut tmp = vec![0.0f32; rows * w];
            for y in ha0..ha1 {
                let base = y * w;
                for x in 0..w {
                    let left = x.saturating_sub(1);
                    let right = (x + 1).min(w - 1);
                    tmp[(y - ha0) * w + x] = (frame[(base + left) * 3 + ch] as f32
                        + 2.0 * frame[(base + x) * 3 + ch] as f32
                        + frame[(base + right) * 3 + ch] as f32)
                        / 4.0;
                }
            }
            // The vertical pass over the band.
            for y in y0..y1 {
                let r = y - ha0;
                let above = r.saturating_sub(1);
                let below = (r + 1).min(rows - 1);
                for x in 0..w {
                    let blurred = (tmp[above * w + x] + 2.0 * tmp[r * w + x] + tmp[below * w + x])
                        / 4.0;
                    out[ch * plane + y * w + x] = blurred.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        y0 = y1;
    }
    out
}

/// The luma of a pixel, in levels.
fn luma(red: u8, green: u8, blue: u8) -> f32 {
    0.299 * red as f32 + 0.587 * green as f32 + 0.114 * blue as f32
}

/// The weight the carried band holds in every block: a block that does not
/// move trusts the band, a block that moves falls back to the frame.
fn motion_weights(current: &[u8], carried: &[u8], w: usize, h: usize, strength: f32) -> Vec<f32> {
    let plane = w * h;
    let blocks_x = w.div_ceil(MOTION_BLOCK);
    let mut weights = vec![strength; blocks_x * h.div_ceil(MOTION_BLOCK)];
    let span = (MOVING_LEVELS - STILL_LEVELS).max(1.0);
    for by in 0..h.div_ceil(MOTION_BLOCK) {
        for bx in 0..blocks_x {
            let x0 = bx * MOTION_BLOCK;
            let x1 = (x0 + MOTION_BLOCK).min(w);
            let y0 = by * MOTION_BLOCK;
            let y1 = (y0 + MOTION_BLOCK).min(h);
            let mut motion = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = y * w + x;
                    let now = luma(
                        current[p],
                        current[plane + p],
                        current[2 * plane + p],
                    );
                    let before = luma(
                        carried[p],
                        carried[plane + p],
                        carried[2 * plane + p],
                    );
                    motion = motion.max((now - before).abs());
                }
            }
            let factor = ((motion - STILL_LEVELS) / span).clamp(0.0, 1.0);
            weights[by * blocks_x + bx] = strength * (1.0 - factor);
        }
    }
    weights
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
        let want = direct_conv3x3(
            &input,
            &weight,
            &layer.bias,
            in_c,
            out_c,
            h,
            w,
        );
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
            f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hdr_bytes).unwrap();
            f.write_all(&w_bytes).unwrap();
            f.write_all(&b_bytes).unwrap();
        }
        let model = SrModel::load(&path).unwrap();
        assert_eq!(model.scale, 2);
        let rgb = vec![
            10, 20, 30, 40, 50, 60,
            70, 80, 90, 100, 110, 120,
        ];
        let up = model.upscale_rgb24(&rgb, 2, 2, 4, 4).unwrap();
        assert_eq!(up.len(), 4 * 4 * 3);
        // Top-left 2x2 block must match pixel (0,0) = (10,20,30)
        assert_eq!(&up[0..3], &[10, 20, 30]);
        assert_eq!(&up[3..6], &[10, 20, 30]);
        let _ = std::fs::remove_dir_all(&dir);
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
        assert_eq!(plan.layers[0].weight_layout, WeightLayout::SignedBytesChannels);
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
}
