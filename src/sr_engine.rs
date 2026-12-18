//! Pure-Rust SafeTensors loader and SRVGGNetCompact (Real-ESRGAN Compact)
//! super-resolution engine. Pure-Rust native super-resolution engine.
use serde_json::Value;
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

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

struct ConvLayer {
    out_c: usize,
    in_c: usize,
    weight: Vec<f32>, // [out_c, in_c, 3, 3]
    bias: Vec<f32>,   // [out_c]
    prelu: Option<Vec<f32>>,
}

/// Pure-Rust SRVGGNetCompact (Real-ESRGAN Compact) model.
pub struct SrModel {
    layers: Vec<ConvLayer>,
    pub scale: usize,
    pub _in_channels: usize,
    pub out_channels: usize,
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
            layers.push(ConvLayer {
                out_c: shape[0],
                in_c: shape[1],
                weight,
                bias,
                prelu,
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
        Ok(Self {
            layers,
            scale,
            _in_channels: in_channels,
            out_channels,
        })
    }

    /// Run tiled super-resolution on an RGB24 frame (w x h) and bicubic-resize to (ow x oh).
    pub fn upscale_rgb24(&self, rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> R<Vec<u8>> {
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

        let results: Vec<(usize, usize, usize, usize, Vec<f32>)> = std::thread::scope(|scope| {
            let max_workers = std::thread::available_parallelism()
                .map(|n| n.get().min(4))
                .unwrap_or(2);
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
                        let out_patch = self.forward_chw(&patch, th, tw);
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

    fn forward_chw(&self, input: &[f32], h: usize, w: usize) -> Vec<f32> {
        let mut cur = input.to_vec();
        for layer in &self.layers {
            cur = conv3x3_pad1(&cur, layer, h, w);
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

fn conv3x3_pad1(input: &[f32], layer: &ConvLayer, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; layer.out_c * hw];
    for oc in 0..layer.out_c {
        let bias = layer.bias[oc];
        let out_plane = &mut out[oc * hw..(oc + 1) * hw];
        out_plane.fill(bias);
        let w_oc = oc * layer.in_c * 9;
        for ic in 0..layer.in_c {
            let in_plane = &input[ic * hw..(ic + 1) * hw];
            let k = &layer.weight[w_oc + ic * 9..w_oc + ic * 9 + 9];
            for y in 0..h {
                let y0 = y.wrapping_sub(1);
                let y2 = y + 1;
                for x in 0..w {
                    let mut acc = 0.0f32;
                    let x0 = x.wrapping_sub(1);
                    let x2 = x + 1;
                    if y > 0 {
                        let r = y0 * w;
                        if x > 0 { acc += in_plane[r + x0] * k[0]; }
                        acc += in_plane[r + x] * k[1];
                        if x2 < w { acc += in_plane[r + x2] * k[2]; }
                    }
                    {
                        let r = y * w;
                        if x > 0 { acc += in_plane[r + x0] * k[3]; }
                        acc += in_plane[r + x] * k[4];
                        if x2 < w { acc += in_plane[r + x2] * k[5]; }
                    }
                    if y2 < h {
                        let r = y2 * w;
                        if x > 0 { acc += in_plane[r + x0] * k[6]; }
                        acc += in_plane[r + x] * k[7];
                        if x2 < w { acc += in_plane[r + x2] * k[8]; }
                    }
                    out_plane[y * w + x] += acc;
                }
            }
        }
        if let Some(alpha) = &layer.prelu {
            let a = if alpha.len() == 1 { alpha[0] } else { alpha[oc] };
            for v in out_plane.iter_mut() {
                if *v < 0.0 {
                    *v *= a;
                }
            }
        }
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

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
}
