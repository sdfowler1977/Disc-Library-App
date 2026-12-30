//! Pure-Rust neural inference primitives, quantized model loader, Umeyama 2D
//! similarity face alignment, and selective semantic region map rasterization.
//!
//! All operations execute locally in memory with zero external dependencies,
//! dispatching contiguous inner loops through runtime-selected CPU SIMD
//! kernels (`disc_os_ffi::simd_kernels::face_axpy_f32` and `face_dot_f32`).

use std::f32::consts::SQRT_2;

/// Canonical 5-point facial landmarks inside the aligned 128x128 face frame:
/// `[left_eye, right_eye, nose_tip, left_mouth, right_mouth]` in `[0, 1]`.
pub const CANONICAL_LMK_NORM: [[f32; 2]; 5] = [
    [0.34, 0.39],
    [0.66, 0.39],
    [0.50, 0.56],
    [0.38, 0.72],
    [0.62, 0.72],
];

/// Binary cursor for decoding embedded self-owned model weight tables.
pub struct ModelReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ModelReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "model cursor overflow".to_owned())?;
        if end > self.bytes.len() {
            return Err(format!(
                "truncated model table at offset {} (needed {n} bytes, have {})",
                self.pos,
                self.bytes.len() - self.pos
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn expect_magic(&mut self, magic: &[u8; 8]) -> Result<(), String> {
        let found = self.take(8)?;
        if found != magic {
            return Err("face model header magic mismatch".to_owned());
        }
        Ok(())
    }

    pub fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_f32_vec(&mut self, len: usize) -> Result<Vec<f32>, String> {
        let raw = self.take(len.checked_mul(4).ok_or("f32 count overflow")?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    pub fn read_conv2d(&mut self) -> Result<Conv2dLayer, String> {
        let out_c = self.read_u32()? as usize;
        let in_c = self.read_u32()? as usize;
        let kh = self.read_u32()? as usize;
        let kw = self.read_u32()? as usize;
        let groups = self.read_u32()? as usize;
        if groups == 0 || in_c % groups != 0 || out_c % groups != 0 {
            return Err(format!(
                "invalid conv2d groups={groups} for in_c={in_c} out_c={out_c}"
            ));
        }
        let scales = self.read_f32_vec(out_c)?;
        let bias = self.read_f32_vec(out_c)?;
        let in_pg = in_c / groups;
        let per_out = in_pg
            .checked_mul(kh)
            .and_then(|v| v.checked_mul(kw))
            .ok_or("conv2d weight count overflow")?;
        let total = out_c
            .checked_mul(per_out)
            .ok_or("conv2d total weights overflow")?;
        let q = self.take(total)?;
        let mut weights = Vec::with_capacity(total);
        for oc in 0..out_c {
            let s = scales[oc];
            let base = oc * per_out;
            for k in 0..per_out {
                weights.push(f32::from(q[base + k] as i8) * s);
            }
        }
        Ok(Conv2dLayer {
            out_c,
            in_c,
            kh,
            kw,
            groups,
            weights,
            bias,
        })
    }

    pub fn read_linear(&mut self) -> Result<LinearLayer, String> {
        let out_c = self.read_u32()? as usize;
        let in_c = self.read_u32()? as usize;
        let scales = self.read_f32_vec(out_c)?;
        let bias = self.read_f32_vec(out_c)?;
        let total = out_c.checked_mul(in_c).ok_or("linear weights overflow")?;
        let q = self.take(total)?;
        let mut weights = Vec::with_capacity(total);
        for oc in 0..out_c {
            let s = scales[oc];
            let base = oc * in_c;
            for ic in 0..in_c {
                weights.push(f32::from(q[base + ic] as i8) * s);
            }
        }
        Ok(LinearLayer {
            out_c,
            in_c,
            weights,
            bias,
        })
    }

    pub fn read_matrix(&mut self) -> Result<(usize, usize, Vec<f32>), String> {
        let rows = self.read_u32()? as usize;
        let cols = self.read_u32()? as usize;
        let scales = self.read_f32_vec(rows)?;
        let total = rows.checked_mul(cols).ok_or("matrix size overflow")?;
        let q = self.take(total)?;
        let mut weights = Vec::with_capacity(total);
        for r in 0..rows {
            let s = scales[r];
            let base = r * cols;
            for c in 0..cols {
                weights.push(f32::from(q[base + c] as i8) * s);
            }
        }
        Ok((rows, cols, weights))
    }
}

/// Planar CHW tensor `[c, h, w]`.
#[derive(Clone, Debug)]
pub struct Tensor3 {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Tensor3 {
    pub fn zeros(c: usize, h: usize, w: usize) -> Self {
        Self {
            c,
            h,
            w,
            data: vec![0.0; c * h * w],
        }
    }

    #[inline]
    pub fn silu_inplace(&mut self) {
        for v in &mut self.data {
            let x = *v;
            *v = x / (1.0 + (-x).exp());
        }
    }
}

#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Pre-dequantized 2D convolution layer.
pub struct Conv2dLayer {
    pub out_c: usize,
    pub in_c: usize,
    pub kh: usize,
    pub kw: usize,
    pub groups: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Conv2dLayer {
    /// Execute 2D convolution (full, pointwise 1x1, or depthwise 3x3) using
    /// runtime-dispatched SIMD AXPY across contiguous width rows.
    pub fn forward(
        &self,
        input: &Tensor3,
        stride: usize,
        pad: usize,
        allow_simd: bool,
    ) -> (Tensor3, &'static str) {
        let out_h = (input.h + 2 * pad - self.kh) / stride + 1;
        let out_w = (input.w + 2 * pad - self.kw) / stride + 1;
        let mut out = Tensor3::zeros(self.out_c, out_h, out_w);
        let mut backend = disc_os_ffi::simd_kernels::face_recovery_vector_backend(allow_simd);

        let in_plane = input.h * input.w;
        let out_plane = out_h * out_w;

        // Initialize every output channel plane with its bias.
        for oc in 0..self.out_c {
            let b = self.bias[oc];
            let slice = &mut out.data[oc * out_plane..(oc + 1) * out_plane];
            slice.fill(b);
        }

        // Fast path 1: 1x1 stride-1 pointwise convolution via contiguous plane AXPY.
        if self.kh == 1 && self.kw == 1 && stride == 1 && pad == 0 && self.groups == 1 {
            for oc in 0..self.out_c {
                let dst = &mut out.data[oc * out_plane..(oc + 1) * out_plane];
                let w_row = &self.weights[oc * self.in_c..(oc + 1) * self.in_c];
                for ic in 0..self.in_c {
                    let w = w_row[ic];
                    if w != 0.0 {
                        let src = &input.data[ic * in_plane..(ic + 1) * in_plane];
                        backend = disc_os_ffi::simd_kernels::face_axpy_f32(dst, src, w, allow_simd);
                    }
                }
            }
            return (out, backend);
        }

        // Fast path 2: Depthwise convolution (groups == in_c == out_c).
        if self.groups == self.in_c && self.groups == self.out_c {
            for c in 0..self.out_c {
                let src_base = c * in_plane;
                let dst_base = c * out_plane;
                let w_base = c * self.kh * self.kw;
                if stride == 1 {
                    for ky in 0..self.kh {
                        for kx in 0..self.kw {
                            let w = self.weights[w_base + ky * self.kw + kx];
                            if w == 0.0 {
                                continue;
                            }
                            for oy in 0..out_h {
                                let iy = oy as isize + ky as isize - pad as isize;
                                if iy < 0 || iy >= input.h as isize {
                                    continue;
                                }
                                let iy = iy as usize;
                                let ox_start = (pad as isize - kx as isize).max(0) as usize;
                                let ox_end = ((input.w as isize + pad as isize - kx as isize)
                                    .min(out_w as isize)
                                    .max(0)) as usize;
                                if ox_end <= ox_start {
                                    continue;
                                }
                                let ix_start = (ox_start as isize + kx as isize - pad as isize) as usize;
                                let len = ox_end - ox_start;
                                let dst_row =
                                    &mut out.data[dst_base + oy * out_w + ox_start..dst_base + oy * out_w + ox_start + len];
                                let src_row =
                                    &input.data[src_base + iy * input.w + ix_start..src_base + iy * input.w + ix_start + len];
                                backend =
                                    disc_os_ffi::simd_kernels::face_axpy_f32(dst_row, src_row, w, allow_simd);
                            }
                        }
                    }
                } else {
                    for oy in 0..out_h {
                        for ky in 0..self.kh {
                            let iy = (oy * stride) as isize + ky as isize - pad as isize;
                            if iy < 0 || iy >= input.h as isize {
                                continue;
                            }
                            let iy = iy as usize;
                            let dst_row = dst_base + oy * out_w;
                            let src_row = src_base + iy * input.w;
                            for kx in 0..self.kw {
                                let w = self.weights[w_base + ky * self.kw + kx];
                                if w == 0.0 {
                                    continue;
                                }
                                for ox in 0..out_w {
                                    let ix = (ox * stride) as isize + kx as isize - pad as isize;
                                    if ix >= 0 && ix < input.w as isize {
                                        out.data[dst_row + ox] +=
                                            input.data[src_row + ix as usize] * w;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return (out, backend);
        }

        // General convolution (e.g., 3x3 stride 1 or stride 2).
        let in_pg = self.in_c / self.groups;
        let out_pg = self.out_c / self.groups;
        let k_size = self.kh * self.kw;
        for g in 0..self.groups {
            for oc_local in 0..out_pg {
                let oc = g * out_pg + oc_local;
                let dst_base = oc * out_plane;
                let w_oc_base = oc * in_pg * k_size;
                for ic_local in 0..in_pg {
                    let ic = g * in_pg + ic_local;
                    let src_base = ic * in_plane;
                    let w_ic_base = w_oc_base + ic_local * k_size;
                    if stride == 1 {
                        for ky in 0..self.kh {
                            for kx in 0..self.kw {
                                let w = self.weights[w_ic_base + ky * self.kw + kx];
                                if w == 0.0 {
                                    continue;
                                }
                                for oy in 0..out_h {
                                    let iy = oy as isize + ky as isize - pad as isize;
                                    if iy < 0 || iy >= input.h as isize {
                                        continue;
                                    }
                                    let iy = iy as usize;
                                    let ox_start = (pad as isize - kx as isize).max(0) as usize;
                                    let ox_end = ((input.w as isize + pad as isize - kx as isize)
                                        .min(out_w as isize)
                                        .max(0)) as usize;
                                    if ox_end <= ox_start {
                                        continue;
                                    }
                                    let ix_start =
                                        (ox_start as isize + kx as isize - pad as isize) as usize;
                                    let len = ox_end - ox_start;
                                    let dst_row = &mut out.data[dst_base + oy * out_w + ox_start
                                        ..dst_base + oy * out_w + ox_start + len];
                                    let src_row = &input.data[src_base + iy * input.w + ix_start
                                        ..src_base + iy * input.w + ix_start + len];
                                    backend = disc_os_ffi::simd_kernels::face_axpy_f32(
                                        dst_row, src_row, w, allow_simd,
                                    );
                                }
                            }
                        }
                    } else {
                        for oy in 0..out_h {
                            for ky in 0..self.kh {
                                let iy = (oy * stride) as isize + ky as isize - pad as isize;
                                if iy < 0 || iy >= input.h as isize {
                                    continue;
                                }
                                let iy = iy as usize;
                                let dst_row = dst_base + oy * out_w;
                                let src_row = src_base + iy * input.w;
                                for kx in 0..self.kw {
                                    let w = self.weights[w_ic_base + ky * self.kw + kx];
                                    if w == 0.0 {
                                        continue;
                                    }
                                    for ox in 0..out_w {
                                        let ix =
                                            (ox * stride) as isize + kx as isize - pad as isize;
                                        if ix >= 0 && ix < input.w as isize {
                                            out.data[dst_row + ox] +=
                                                input.data[src_row + ix as usize] * w;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        (out, backend)
    }
}

/// Pre-dequantized fully-connected linear layer.
pub struct LinearLayer {
    pub out_c: usize,
    pub in_c: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LinearLayer {
    pub fn forward(&self, input: &[f32], allow_simd: bool) -> (Vec<f32>, &'static str) {
        let mut out = Vec::with_capacity(self.out_c);
        let mut backend = disc_os_ffi::simd_kernels::face_recovery_vector_backend(allow_simd);
        for oc in 0..self.out_c {
            let row = &self.weights[oc * self.in_c..(oc + 1) * self.in_c];
            let (dot, b) = disc_os_ffi::simd_kernels::face_dot_f32(row, input, allow_simd);
            backend = b;
            out.push(dot + self.bias[oc]);
        }
        (out, backend)
    }
}

/// Bilinear 2x upsample matching PyTorch `F.interpolate(..., scale_factor=2, mode="bilinear", align_corners=False)`.
pub fn upsample2x_bilinear(src: &Tensor3) -> Tensor3 {
    let oh = src.h * 2;
    let ow = src.w * 2;
    let mut dst = Tensor3::zeros(src.c, oh, ow);
    let in_plane = src.h * src.w;
    let out_plane = oh * ow;
    for c in 0..src.c {
        let sp = &src.data[c * in_plane..(c + 1) * in_plane];
        let dp = &mut dst.data[c * out_plane..(c + 1) * out_plane];
        for oy in 0..oh {
            let sy = ((oy as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (src.h.saturating_sub(1)) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(src.h - 1);
            let fy = sy - y0 as f32;
            for ox in 0..ow {
                let sx =
                    ((ox as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (src.w.saturating_sub(1)) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(src.w - 1);
                let fx = sx - x0 as f32;
                let v00 = sp[y0 * src.w + x0];
                let v10 = sp[y0 * src.w + x1];
                let v01 = sp[y1 * src.w + x0];
                let v11 = sp[y1 * src.w + x1];
                let top = v00 * (1.0 - fx) + v10 * fx;
                let bot = v01 * (1.0 - fx) + v11 * fx;
                dp[oy * ow + ox] = top * (1.0 - fy) + bot * fy;
            }
        }
    }
    dst
}

/// Concatenate two tensors along the channel axis (requires matching H and W).
pub fn concat_channels(a: &Tensor3, b: &Tensor3) -> Tensor3 {
    debug_assert_eq!(a.h, b.h);
    debug_assert_eq!(a.w, b.w);
    let mut data = Vec::with_capacity(a.data.len() + b.data.len());
    data.extend_from_slice(&a.data);
    data.extend_from_slice(&b.data);
    Tensor3 {
        c: a.c + b.c,
        h: a.h,
        w: a.w,
        data,
    }
}

/// 2D similarity transform mapping `(x, y)` as:
/// `x' = a * x - b * y + tx`, `y' = b * x + a * y + ty`.
#[derive(Clone, Copy, Debug)]
pub struct Similarity2D {
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity2D {
    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        )
    }

    pub fn inverse(&self) -> Option<Self> {
        let det = self.a * self.a + self.b * self.b;
        if det <= 1e-12 || !det.is_finite() {
            return None;
        }
        let ia = self.a / det;
        let ib = -self.b / det;
        let itx = -(ia * self.tx - ib * self.ty);
        let ity = -(ib * self.tx + ia * self.ty);
        Some(Self {
            a: ia,
            b: ib,
            tx: itx,
            ty: ity,
        })
    }

    /// Closed-form least-squares 2D similarity fit (Umeyama) mapping `src` -> `dst`.
    /// Clamps roll rotation within ±35° to stay stable under heavy degradation.
    pub fn fit(src: &[[f64; 2]; 5], dst: &[[f64; 2]; 5]) -> Option<Self> {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut dx = 0.0;
        let mut dy = 0.0;
        for i in 0..5 {
            sx += src[i][0];
            sy += src[i][1];
            dx += dst[i][0];
            dy += dst[i][1];
        }
        sx /= 5.0;
        sy /= 5.0;
        dx /= 5.0;
        dy /= 5.0;

        let mut denom = 0.0;
        let mut num_a = 0.0;
        let mut num_b = 0.0;
        for i in 0..5 {
            let ux = src[i][0] - sx;
            let uy = src[i][1] - sy;
            let vx = dst[i][0] - dx;
            let vy = dst[i][1] - dy;
            denom += ux * ux + uy * uy;
            num_a += ux * vx + uy * vy;
            num_b += ux * vy - uy * vx;
        }
        if denom <= 1e-6 {
            return None;
        }
        let a = num_a / denom;
        let b = num_b / denom;
        let scale = a.hypot(b);
        if !scale.is_finite() || scale <= 1e-4 {
            return None;
        }
        let angle = b.atan2(a).clamp(-0.62, 0.62);
        let ca = scale * angle.cos();
        let cb = scale * angle.sin();
        let tx = dx - (ca * sx - cb * sy);
        let ty = dy - (cb * sx + ca * sy);
        Some(Self {
            a: ca,
            b: cb,
            tx,
            ty,
        })
    }
}

/// Rasterize the 4 SSDiff-style selective semantic region guidance channels at
/// `size x size` from canonical 5-point landmarks (`[4, size, size]`).
pub fn make_semantic_region_maps(size: usize, lmks: &[[f32; 2]; 5]) -> Vec<f32> {
    let plane = size * size;
    let mut out = vec![0.0f32; 4 * plane];
    let le = lmks[0];
    let re = lmks[1];
    let ns = lmks[2];
    let lm = lmks[3];
    let rm = lmks[4];

    let eye_d = (re[0] - le[0]).hypot(re[1] - le[1]).max(0.12);
    let mid_eye = [0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1])];
    let nose_c = [
        0.35 * mid_eye[0] + 0.65 * ns[0],
        0.35 * mid_eye[1] + 0.65 * ns[1],
    ];
    let mc = [0.5 * (lm[0] + rm[0]), 0.5 * (lm[1] + rm[1])];
    let mw = (rm[0] - lm[0]).hypot(rm[1] - lm[1]).max(0.10);

    let inv_s = 1.0 / size as f32;
    for y in 0..size {
        let ny = (y as f32 + 0.5) * inv_s;
        for x in 0..size {
            let nx = (x as f32 + 0.5) * inv_s;
            let idx = y * size + x;

            let e0 = (-(((nx - le[0]) / (eye_d * 0.36)).powi(2)
                + ((ny - le[1]) / (eye_d * 0.26)).powi(2)))
            .exp();
            let e1 = (-(((nx - re[0]) / (eye_d * 0.36)).powi(2)
                + ((ny - re[1]) / (eye_d * 0.26)).powi(2)))
            .exp();
            let b0 = (-(((nx - le[0]) / (eye_d * 0.42)).powi(2)
                + ((ny - (le[1] - eye_d * 0.24)) / (eye_d * 0.14)).powi(2)))
            .exp();
            let b1 = (-(((nx - re[0]) / (eye_d * 0.42)).powi(2)
                + ((ny - (re[1] - eye_d * 0.24)) / (eye_d * 0.14)).powi(2)))
            .exp();
            out[idx] = e0.max(e1).max(0.85 * b0.max(b1)).clamp(0.0, 1.0);

            out[plane + idx] = (-(((nx - nose_c[0]) / (eye_d * 0.26)).powi(2)
                + ((ny - nose_c[1]) / (eye_d * 0.42)).powi(2)))
            .exp();

            out[2 * plane + idx] = (-(((nx - mc[0]) / (mw * 0.68)).powi(2)
                + ((ny - mc[1]) / (mw * 0.36)).powi(2)))
            .exp();

            out[3 * plane + idx] =
                (-(((nx - 0.50) / 0.38).powi(2) + ((ny - 0.52) / 0.43).powi(2))).exp();
        }
    }
    let _ = SQRT_2;
    out
}

/// Cosine similarity between two equal-length vectors in `[-1, 1]`.
pub fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let va = f64::from(a[i]);
        let vb = f64::from(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}
