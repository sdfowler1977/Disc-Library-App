//! Acoustic time-delay neural network inference for spoken-language identification.
//!
//! Runs a compact multi-scale dilated 1D convolutional encoder with channel-dependent
//! attentive statistics pooling and unit-sphere language prototypes completely in
//! memory using pure Rust, with zero external runtime dependencies.

use std::sync::OnceLock;

/// Magic header identifying the embedded acoustic model table.
const MODEL_MAGIC: &[u8; 8] = b"DLSLMODL";

/// Number of log-mel filterbank bands expected by the acoustic network.
pub const NETWORK_MEL_BANDS: usize = 32;

/// Minimum number of active speech frames required to run the acoustic encoder.
pub const MIN_NETWORK_FRAMES: usize = 40;

/// Calibration values carried alongside the embedded acoustic weights.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct ModelCalibration {
    /// Cosine logit scale factor.
    pub scale: f64,
    /// Softmax temperature calibrated on held-out speech.
    pub temperature: f64,
    /// Top-1 minus top-2 logit margin below which a reading is uncertain.
    pub confidence_margin: f64,
    /// Posterior probability threshold below which a reading is uncertain.
    pub confidence_threshold: f64,
    /// Maximum prototype cosine similarity below which speech is reported as
    /// an unsupported language rather than forced onto a known language.
    pub unsupported_cosine_threshold: f64,
}

/// Output of scoring one acoustic embedding against the language prototypes.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct NetworkScore {
    /// Unit-normalized acoustic embedding of the window.
    pub embedding: Vec<f32>,
    /// Un-tempered language logits (`scale * cosine + bias`), in model order.
    pub logits: Vec<f64>,
    /// Cosine similarities against each language prototype, in model order.
    pub cosines: Vec<f64>,
    /// Strongest open-set in-set probability (`sigmoid(max_lang_logit - oos_logit)`).
    pub in_set_score: f64,
}

struct Conv1dLayer {
    out_c: usize,
    in_c: usize,
    kernel: usize,
    /// Pre-dequantized weights laid out as `[kernel][out_c][in_c]` for
    /// contiguous dot products along `in_c`.
    weights: Vec<f32>,
    bias: Vec<f32>,
}

struct LinearLayer {
    out_c: usize,
    in_c: usize,
    /// Pre-dequantized weights laid out as `[out_c][in_c]`.
    weights: Vec<f32>,
    bias: Vec<f32>,
}

/// Loaded acoustic encoder and language prototypes.
pub struct AcousticNetwork {
    num_classes: usize,
    mel_bands: usize,
    hidden_c: usize,
    mfa_c: usize,
    att_c: usize,
    emb_c: usize,
    calibration: ModelCalibration,
    conv1: Conv1dLayer,
    conv2: Conv1dLayer,
    conv3: Conv1dLayer,
    conv4: Conv1dLayer,
    conv5: Conv1dLayer,
    mfa: LinearLayer,
    att1: LinearLayer,
    att2: LinearLayer,
    fc_emb: LinearLayer,
    /// Unit-normalized language prototypes laid out as `[num_classes][emb_c]`.
    prototypes: Vec<f32>,
    proto_bias: Vec<f32>,
    /// Open-set rejection prototype for languages outside the modeled catalog.
    oos_prototype: Vec<f32>,
    oos_bias: f32,
}

static LOADED_NETWORK: OnceLock<AcousticNetwork> = OnceLock::new();

/// Return the embedded acoustic network, unpacking quantized weights on first use.
pub fn network() -> &'static AcousticNetwork {
    LOADED_NETWORK.get_or_init(|| {
        AcousticNetwork::from_bytes(super::model_data::ACOUSTIC_MODEL_BYTES)
            .expect("embedded spoken-language acoustic model must decode cleanly")
    })
}

/// Return the calibration metadata stored in the embedded model header.
pub fn calibration() -> ModelCalibration {
    network().calibration
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "acoustic model offset overflow".to_string())?;
        if end > self.bytes.len() {
            return Err(format!(
                "acoustic model truncated at byte {} (needed {}, have {})",
                self.pos,
                n,
                self.bytes.len()
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let raw = self.take(4)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let raw = self.take(4)?;
        Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let raw = self.take(count * 4)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_conv1d(&mut self, expected_out: usize, expected_in: usize, kernel: usize) -> Result<Conv1dLayer, String> {
        let out_c = self.read_u32()? as usize;
        let in_total = self.read_u32()? as usize;
        if out_c != expected_out || in_total != expected_in * kernel {
            return Err(format!(
                "conv1d shape mismatch: got ({out_c}, {in_total}), expected ({expected_out}, {})",
                expected_in * kernel
            ));
        }
        let scales = self.read_f32_vec(out_c)?;
        let bias = self.read_f32_vec(out_c)?;
        let q_bytes = self.take(out_c * in_total)?;
        // Source layout is [out_c][in_c][kernel]; transpose to [kernel][out_c][in_c].
        let mut weights = vec![0.0f32; kernel * out_c * expected_in];
        for oc in 0..out_c {
            let scale = scales[oc];
            let src_oc = oc * in_total;
            for ic in 0..expected_in {
                let src_ic = src_oc + ic * kernel;
                for k in 0..kernel {
                    let q = q_bytes[src_ic + k] as i8;
                    weights[(k * out_c + oc) * expected_in + ic] = f32::from(q) * scale;
                }
            }
        }
        Ok(Conv1dLayer {
            out_c,
            in_c: expected_in,
            kernel,
            weights,
            bias,
        })
    }

    fn read_linear(&mut self, expected_out: usize, expected_in: usize) -> Result<LinearLayer, String> {
        let out_c = self.read_u32()? as usize;
        let in_total = self.read_u32()? as usize;
        if out_c != expected_out || in_total != expected_in {
            return Err(format!(
                "linear shape mismatch: got ({out_c}, {in_total}), expected ({expected_out}, {expected_in})"
            ));
        }
        let scales = self.read_f32_vec(out_c)?;
        let bias = self.read_f32_vec(out_c)?;
        let q_bytes = self.take(out_c * in_total)?;
        let mut weights = vec![0.0f32; out_c * expected_in];
        for oc in 0..out_c {
            let scale = scales[oc];
            let base = oc * expected_in;
            for ic in 0..expected_in {
                let q = q_bytes[base + ic] as i8;
                weights[base + ic] = f32::from(q) * scale;
            }
        }
        Ok(LinearLayer {
            out_c,
            in_c: expected_in,
            weights,
            bias,
        })
    }
}

impl AcousticNetwork {
    /// Decode a quantized acoustic model from its embedded byte buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut reader = Reader::new(bytes);
        let magic = reader.take(8)?;
        if magic != MODEL_MAGIC {
            return Err("invalid acoustic model magic header".to_string());
        }
        let num_classes = reader.read_u32()? as usize;
        let mel_bands = reader.read_u32()? as usize;
        let hidden_c = reader.read_u32()? as usize;
        let mfa_c = reader.read_u32()? as usize;
        let att_c = reader.read_u32()? as usize;
        let emb_c = reader.read_u32()? as usize;

        if mel_bands != NETWORK_MEL_BANDS {
            return Err(format!(
                "unexpected acoustic model mel bands: {mel_bands} (expected {NETWORK_MEL_BANDS})"
            ));
        }
        let scale = f64::from(reader.read_f32()?);
        let temperature = f64::from(reader.read_f32()?);
        let confidence_margin = f64::from(reader.read_f32()?);
        let confidence_threshold = f64::from(reader.read_f32()?);
        let unsupported_cosine_threshold = f64::from(reader.read_f32()?);

        let conv1 = reader.read_conv1d(hidden_c, mel_bands, 5)?;
        let conv2 = reader.read_conv1d(hidden_c, hidden_c, 3)?;
        let conv3 = reader.read_conv1d(hidden_c, hidden_c, 3)?;
        let conv4 = reader.read_conv1d(hidden_c, hidden_c, 3)?;
        let conv5 = reader.read_conv1d(hidden_c, hidden_c, 3)?;
        let mfa = reader.read_linear(mfa_c, hidden_c * 3)?;
        let att1 = reader.read_linear(att_c, mfa_c)?;
        let att2 = reader.read_linear(mfa_c, att_c)?;
        let fc_emb = reader.read_linear(emb_c, mfa_c * 2)?;
        let prototypes = reader.read_f32_vec(num_classes * emb_c)?;
        let proto_bias = reader.read_f32_vec(num_classes)?;
        let oos_prototype = reader.read_f32_vec(emb_c)?;
        let oos_bias = reader.read_f32()?;

        Ok(Self {
            num_classes,
            mel_bands,
            hidden_c,
            mfa_c,
            att_c,
            emb_c,
            calibration: ModelCalibration {
                scale,
                temperature: temperature.max(1e-3),
                confidence_margin,
                confidence_threshold,
                unsupported_cosine_threshold,
            },
            conv1,
            conv2,
            conv3,
            conv4,
            conv5,
            mfa,
            att1,
            att2,
            fc_emb,
            prototypes,
            proto_bias,
            oos_prototype,
            oos_bias,
        })
    }

    /// Number of languages represented by this model.
    #[allow(dead_code)]
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Extract a unit-normalized embedding from raw active-speech log-mel frames.
    pub fn embed(&self, mel_frames: &[[f32; NETWORK_MEL_BANDS]]) -> Option<Vec<f32>> {
        let t_in = mel_frames.len();
        if t_in < MIN_NETWORK_FRAMES {
            return None;
        }
        // Per-window cepstral / filterbank mean and variance normalization.
        let mut mean = [0.0f64; NETWORK_MEL_BANDS];
        for frame in mel_frames {
            for b in 0..NETWORK_MEL_BANDS {
                mean[b] += f64::from(frame[b]);
            }
        }
        let inv_t = 1.0 / t_in as f64;
        for m in &mut mean {
            *m *= inv_t;
        }
        let mut var = [0.0f64; NETWORK_MEL_BANDS];
        for frame in mel_frames {
            for b in 0..NETWORK_MEL_BANDS {
                let d = f64::from(frame[b]) - mean[b];
                var[b] += d * d;
            }
        }
        let mut inv_std = [0.0f32; NETWORK_MEL_BANDS];
        let mut mean_f32 = [0.0f32; NETWORK_MEL_BANDS];
        for b in 0..NETWORK_MEL_BANDS {
            mean_f32[b] = mean[b] as f32;
            inv_std[b] = (1.0 / (var[b] * inv_t).sqrt().max(0.1)) as f32;
        }

        let mut x0 = vec![0.0f32; t_in * self.mel_bands];
        for (t, frame) in mel_frames.iter().enumerate() {
            let dst = &mut x0[t * self.mel_bands..(t + 1) * self.mel_bands];
            for b in 0..NETWORK_MEL_BANDS {
                dst[b] = (frame[b] - mean_f32[b]) * inv_std[b];
            }
        }

        let (h1, t1) = conv1d_relu(&self.conv1, &x0, t_in, 2, 1, 2, None);
        if t1 == 0 {
            return None;
        }
        let (h2, _) = conv1d_relu(&self.conv2, &h1, t1, 1, 1, 1, Some(&h1));
        let (h3, _) = conv1d_relu(&self.conv3, &h2, t1, 1, 2, 2, Some(&h2));
        let (h4, _) = conv1d_relu(&self.conv4, &h3, t1, 1, 3, 3, Some(&h3));
        let (h5, _) = conv1d_relu(&self.conv5, &h4, t1, 1, 5, 5, Some(&h4));

        // Multi-layer feature aggregation (concat h3, h4, h5 -> 1x1 projection + ReLU).
        let c = self.hidden_c;
        let t2 = t1;
        let mut mfa_out = vec![0.0f32; t2 * self.mfa_c];
        let mut concat_frame = vec![0.0f32; c * 3];
        for t in 0..t2 {
            let base = t * c;
            concat_frame[..c].copy_from_slice(&h3[base..base + c]);
            concat_frame[c..2 * c].copy_from_slice(&h4[base..base + c]);
            concat_frame[2 * c..3 * c].copy_from_slice(&h5[base..base + c]);
            let dst = &mut mfa_out[t * self.mfa_c..(t + 1) * self.mfa_c];
            linear_into(&self.mfa, &concat_frame, dst, true);
        }

        // Channel-dependent attentive statistics pooling.
        let mut att_logits = vec![0.0f32; t2 * self.mfa_c];
        let mut att_hidden = vec![0.0f32; self.att_c];
        for t in 0..t2 {
            let frame = &mfa_out[t * self.mfa_c..(t + 1) * self.mfa_c];
            linear_into(&self.att1, frame, &mut att_hidden, false);
            for v in &mut att_hidden {
                *v = v.tanh();
            }
            let dst = &mut att_logits[t * self.mfa_c..(t + 1) * self.mfa_c];
            linear_into(&self.att2, &att_hidden, dst, false);
        }

        let mut pooled = vec![0.0f32; self.mfa_c * 2];
        let mut weights_t = vec![0.0f64; t2];
        for ch in 0..self.mfa_c {
            let mut max_a = f32::NEG_INFINITY;
            for t in 0..t2 {
                let v = att_logits[t * self.mfa_c + ch];
                if v > max_a {
                    max_a = v;
                }
            }
            let mut sum_w = 0.0f64;
            for t in 0..t2 {
                let w = f64::from(att_logits[t * self.mfa_c + ch] - max_a).exp();
                weights_t[t] = w;
                sum_w += w;
            }
            let inv_w = if sum_w > 0.0 { 1.0 / sum_w } else { 1.0 / t2 as f64 };
            let mut ch_mean = 0.0f64;
            for t in 0..t2 {
                ch_mean += (weights_t[t] * inv_w) * f64::from(mfa_out[t * self.mfa_c + ch]);
            }
            let mut ch_var = 0.0f64;
            for t in 0..t2 {
                let d = f64::from(mfa_out[t * self.mfa_c + ch]) - ch_mean;
                ch_var += (weights_t[t] * inv_w) * (d * d);
            }
            pooled[ch] = ch_mean as f32;
            pooled[self.mfa_c + ch] = ch_var.max(1e-5).sqrt() as f32;
        }

        let mut emb = vec![0.0f32; self.emb_c];
        linear_into(&self.fc_emb, &pooled, &mut emb, false);
        l2_normalize(&mut emb);
        Some(emb)
    }

    /// Score a unit-normalized embedding against every language prototype and
    /// the open-set rejection prototype.
    pub fn score_embedding(&self, embedding: &[f32]) -> NetworkScore {
        let mut cosines = Vec::with_capacity(self.num_classes);
        let mut logits = Vec::with_capacity(self.num_classes);
        let mut max_logit = f64::NEG_INFINITY;
        for class in 0..self.num_classes {
            let proto = &self.prototypes[class * self.emb_c..(class + 1) * self.emb_c];
            let cos = dot_f32(embedding, proto).clamp(-1.0, 1.0);
            let logit = self.calibration.scale * cos + f64::from(self.proto_bias[class]);
            if logit > max_logit {
                max_logit = logit;
            }
            cosines.push(cos);
            logits.push(logit);
        }
        let oos_cos = dot_f32(embedding, &self.oos_prototype).clamp(-1.0, 1.0);
        let oos_logit = self.calibration.scale * oos_cos + f64::from(self.oos_bias);
        let diff = (max_logit - oos_logit).clamp(-30.0, 30.0);
        let in_set_score = 1.0 / (1.0 + (-diff).exp());
        NetworkScore {
            embedding: embedding.to_vec(),
            logits,
            cosines,
            in_set_score,
        }
    }

    /// Score one window of active-speech log-mel frames directly.
    pub fn score_frames(&self, mel_frames: &[[f32; NETWORK_MEL_BANDS]]) -> Option<NetworkScore> {
        let emb = self.embed(mel_frames)?;
        Some(self.score_embedding(&emb))
    }

    /// Average multiple window embeddings on the unit hypersphere and score the
    /// combined utterance representation.
    pub fn score_averaged_embeddings(&self, embeddings: &[&[f32]]) -> Option<NetworkScore> {
        if embeddings.is_empty() {
            return None;
        }
        let mut acc = vec![0.0f32; self.emb_c];
        for emb in embeddings {
            for (slot, value) in acc.iter_mut().zip(emb.iter()) {
                *slot += *value;
            }
        }
        l2_normalize(&mut acc);
        Some(self.score_embedding(&acc))
    }
}

fn conv1d_relu(
    layer: &Conv1dLayer,
    input: &[f32],
    t_in: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
    residual: Option<&[f32]>,
) -> (Vec<f32>, usize) {
    let eff_k = dilation * (layer.kernel - 1) + 1;
    let padded = t_in + 2 * pad;
    if padded < eff_k {
        return (Vec::new(), 0);
    }
    let t_out = (padded - eff_k) / stride + 1;
    let out_c = layer.out_c;
    let in_c = layer.in_c;
    let mut output = vec![0.0f32; t_out * out_c];

    for t in 0..t_out {
        let out_slice = &mut output[t * out_c..(t + 1) * out_c];
        out_slice.copy_from_slice(&layer.bias);
        for k in 0..layer.kernel {
            let raw_t = (t * stride + k * dilation) as isize - pad as isize;
            if raw_t < 0 || (raw_t as usize) >= t_in {
                continue;
            }
            let in_frame = &input[(raw_t as usize) * in_c..(raw_t as usize + 1) * in_c];
            let w_k = &layer.weights[k * out_c * in_c..(k + 1) * out_c * in_c];
            for oc in 0..out_c {
                let w_row = &w_k[oc * in_c..(oc + 1) * in_c];
                out_slice[oc] += dot_f32_fast(w_row, in_frame);
            }
        }
        if let Some(res) = residual {
            let res_slice = &res[t * out_c..(t + 1) * out_c];
            for oc in 0..out_c {
                let activated = if out_slice[oc] > 0.0 {
                    out_slice[oc]
                } else {
                    0.0
                };
                out_slice[oc] = activated + res_slice[oc];
            }
        } else {
            for v in out_slice.iter_mut() {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
    }
    (output, t_out)
}

#[inline]
fn linear_into(layer: &LinearLayer, input: &[f32], output: &mut [f32], relu: bool) {
    let in_c = layer.in_c;
    for oc in 0..layer.out_c {
        let w_row = &layer.weights[oc * in_c..(oc + 1) * in_c];
        let mut sum = layer.bias[oc] + dot_f32_fast(w_row, input);
        if relu && sum < 0.0 {
            sum = 0.0;
        }
        output[oc] = sum;
    }
}

#[inline]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        sum0 += ca[0] * cb[0];
        sum1 += ca[1] * cb[1];
        sum2 += ca[2] * cb[2];
        sum3 += ca[3] * cb[3];
    }
    let mut sum = (sum0 + sum1) + (sum2 + sum3);
    for (xa, xb) in rem_a.iter().zip(rem_b.iter()) {
        sum += xa * xb;
    }
    sum
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        .sqrt()
        .max(1e-12) as f32;
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}
