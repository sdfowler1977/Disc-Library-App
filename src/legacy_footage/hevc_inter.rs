//! Bounded HEVC Main inter prediction syntax. Motion compensation and candidate
//! derivation belong to the picture decoder; this module only consumes bins.

use super::{cabac, coeff, intra, motion, tree, PicturePlanes, R};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PartMode {
    Full,
    Horizontal,
    Vertical,
    Quarter,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct MotionSyntax {
    pub(super) reference: u8,
    pub(super) difference: (i16, i16),
    pub(super) predictor: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PredictionSyntax {
    Merge(u8),
    Explicit(MotionSyntax),
    List1(MotionSyntax),
    Bi {
        list0: MotionSyntax,
        list1: MotionSyntax,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct MotionVector {
    pub(super) reference: u8,
    pub(super) x: i32,
    pub(super) y: i32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct MotionEntry {
    pub(super) l0: Option<MotionVector>,
    pub(super) l1: Option<MotionVector>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct BlockMetadata {
    pub(super) qp: i32,
    pub(super) intra: bool,
    pub(super) residual: bool,
    pub(super) prediction_id: u32,
    pub(super) transform_id: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ComponentWeight {
    pub(super) weight: i16,
    pub(super) offset: i16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ReferenceWeights {
    pub(super) y: ComponentWeight,
    pub(super) cb: ComponentWeight,
    pub(super) cr: ComponentWeight,
}

#[derive(Clone, Debug)]
pub(super) struct PredictionWeights {
    pub(super) luma_denom: u8,
    pub(super) chroma_denom: u8,
    pub(super) list0: Vec<ReferenceWeights>,
    pub(super) list1: Vec<ReferenceWeights>,
}

/// Motion state is stored at HEVC's four-sample minimum prediction granularity.
/// The picture decoder retains one instance across all coding-tree units.
#[derive(Clone)]
pub(super) struct InterState {
    pub(super) models: Models,
    grid: Vec<Option<MotionEntry>>,
    skip_grid: Vec<bool>,
    metadata: Vec<BlockMetadata>,
    prediction_serial: u32,
    transform_serial: u32,
    stride: usize,
    rows: usize,
    b_picture: bool,
    qp: i32,
    sign_data_hiding: bool,
    root_cbf: cabac::Context,
    transform: [cabac::Context; 3],
    cbf_chroma: [cabac::Context; 2],
    cbf_luma: [cabac::Context; 2],
    coefficients: coeff::Models,
    skip_context: [cabac::Context; 3],
    pred_mode: cabac::Context,
    qp_delta: [cabac::Context; 3],
    qp_delta_enabled: bool,
    qp_group_pending: bool,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
    min_tb_log2: u8,
    max_tb_log2: u8,
    max_transform_depth: u8,
    max_cb_log2: u8,
    amp_enabled: bool,
    reference_pocs: [Vec<i32>; 2],
    picture_poc: Option<i32>,
    temporal: Option<Temporal>,
    weights: Option<PredictionWeights>,
}

#[derive(Clone)]
struct Temporal {
    grid: Vec<Option<MotionEntry>>,
    stride: usize,
    rows: usize,
    collocated_poc: i32,
    collocated_refs: [Vec<i32>; 2],
    current_poc: i32,
}

impl InterState {
    /// Restore entropy adaptation at a WPP row start without replacing the
    /// destination picture's motion history or reference configuration.
    pub(super) fn copy_cabac_from(&mut self, source: &Self) {
        self.models = source.models.clone();
        self.root_cbf = source.root_cbf;
        self.transform = source.transform;
        self.cbf_chroma = source.cbf_chroma;
        self.cbf_luma = source.cbf_luma;
        self.coefficients = source.coefficients.clone();
        self.skip_context = source.skip_context;
        self.pred_mode = source.pred_mode;
        self.qp_delta = source.qp_delta;
    }
    pub(super) fn new(qp: i32, width: usize, height: usize, b_picture: bool) -> R<Self> {
        if width == 0 || height == 0 || width % 4 != 0 || height % 4 != 0 {
            return Err("invalid HEVC inter picture dimensions".into());
        }
        let stride = width / 4;
        let rows = height / 4;
        let length = stride
            .checked_mul(rows)
            .ok_or("HEVC motion grid overflow")?;
        Ok(Self {
            models: if b_picture {
                Models::b_slice(qp)
            } else {
                Models::p_slice(qp)
            },
            grid: vec![None; length],
            skip_grid: vec![false; length],
            metadata: vec![BlockMetadata::default(); length],
            prediction_serial: 0,
            transform_serial: 0,
            stride,
            rows,
            b_picture,
            qp,
            sign_data_hiding: false,
            root_cbf: cabac::Context::new(79, qp),
            transform: if b_picture {
                [224, 167, 122]
            } else {
                [124, 138, 94]
            }
            .map(|v| cabac::Context::new(v, qp)),
            cbf_chroma: if b_picture { [149, 92] } else { [149, 107] }
                .map(|v| cabac::Context::new(v, qp)),
            cbf_luma: [153, 111].map(|v| cabac::Context::new(v, qp)),
            coefficients: coeff::Models::for_slice(qp, if b_picture { 0 } else { 1 }),
            skip_context: [197, 185, 201].map(|v| cabac::Context::new(v, qp)),
            pred_mode: cabac::Context::new(if b_picture { 134 } else { 149 }, qp),
            qp_delta: [154, 154, 154].map(|v| cabac::Context::new(v, qp)),
            qp_delta_enabled: false,
            qp_group_pending: false,
            cb_qp_offset: 0,
            cr_qp_offset: 0,
            min_tb_log2: 3,
            max_tb_log2: 4,
            max_transform_depth: 0,
            max_cb_log2: 5,
            amp_enabled: false,
            reference_pocs: [Vec::new(), Vec::new()],
            picture_poc: None,
            temporal: None,
            weights: None,
        })
    }

    pub(super) fn set_reference_pocs(&mut self, list0: &[i32], list1: &[i32]) {
        self.reference_pocs = [list0.to_vec(), list1.to_vec()];
    }

    pub(super) fn set_picture_poc(&mut self, poc: i32) {
        self.picture_poc = Some(poc);
    }

    pub(super) fn set_prediction_weights(&mut self, weights: PredictionWeights) -> R<()> {
        if weights.luma_denom > 7 || weights.chroma_denom > 7 {
            return Err("invalid HEVC prediction weight denominator".into());
        }
        self.weights = Some(weights);
        Ok(())
    }

    pub(super) fn set_temporal(
        &mut self,
        collocated: &InterState,
        current_poc: i32,
        collocated_poc: i32,
        list0_pocs: &[i32],
        list1_pocs: &[i32],
    ) -> R<()> {
        if collocated.stride != self.stride || collocated.rows != self.rows {
            return Err("HEVC collocated picture dimensions differ".into());
        }
        self.set_reference_pocs(list0_pocs, list1_pocs);
        self.picture_poc = Some(current_poc);
        self.temporal = Some(Temporal {
            grid: collocated.grid.clone(),
            stride: collocated.stride,
            rows: collocated.rows,
            collocated_poc,
            collocated_refs: collocated.reference_pocs.clone(),
            current_poc,
        });
        Ok(())
    }

    fn temporal_candidate(
        &self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> Option<MotionEntry> {
        let temporal = self.temporal.as_ref()?;
        let bottom_right = ((x + width) / 4, (y + height) / 4);
        let center = ((x + width / 2) / 4, (y + height / 2) / 4);
        let source = [bottom_right, center].into_iter().find_map(|(cx, cy)| {
            if cx >= temporal.stride || cy >= temporal.rows {
                None
            } else {
                temporal.grid[cy * temporal.stride + cx]
            }
        })?;
        let collocated = source
            .l0
            .map(|v| (v, 0usize))
            .or_else(|| source.l1.map(|v| (v, 1usize)))?;
        let source_poc =
            *temporal.collocated_refs[collocated.1].get(usize::from(collocated.0.reference))?;
        let mut result = MotionEntry::default();
        for list in 0..if self.b_picture { 2 } else { 1 } {
            let target_poc = *self.reference_pocs[list].first()?;
            let vector = MotionVector {
                reference: 0,
                x: scale_motion(
                    collocated.0.x,
                    temporal.current_poc.saturating_sub(target_poc),
                    temporal.collocated_poc.saturating_sub(source_poc),
                ),
                y: scale_motion(
                    collocated.0.y,
                    temporal.current_poc.saturating_sub(target_poc),
                    temporal.collocated_poc.saturating_sub(source_poc),
                ),
            };
            if list == 0 {
                result.l0 = Some(vector);
            } else {
                result.l1 = Some(vector);
            }
        }
        Some(result)
    }

    pub(super) fn skip_flag(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        x: usize,
        y: usize,
    ) -> R<bool> {
        if x % 4 != 0 || y % 4 != 0 || x / 4 >= self.stride || y / 4 >= self.rows {
            return Err("invalid HEVC skip location".into());
        }
        let cx = x / 4;
        let cy = y / 4;
        let left = cx > 0 && self.skip_grid[cy * self.stride + cx - 1];
        let top = cy > 0 && self.skip_grid[(cy - 1) * self.stride + cx];
        let value = decoder.bin(&mut self.skip_context[usize::from(left) + usize::from(top)])?;
        Ok(value)
    }

    /// Returns true for MODE_INTRA and false for MODE_INTER.
    pub(super) fn pred_mode_flag(&mut self, decoder: &mut cabac::Decoder<'_, '_>) -> R<bool> {
        let value = decoder.bin(&mut self.pred_mode)?;
        Ok(value)
    }

    pub(super) fn set_sign_data_hiding(&mut self, enabled: bool) {
        self.sign_data_hiding = enabled;
    }

    pub(super) fn set_quantization(&mut self, delta_enabled: bool, cb_offset: i32, cr_offset: i32) {
        self.qp_delta_enabled = delta_enabled;
        self.cb_qp_offset = cb_offset;
        self.cr_qp_offset = cr_offset;
    }

    /// Called at the start of each PPS quantizer group (a CTU when
    /// diff_cu_qp_delta_depth is zero). The first coded transform consumes
    /// the group's delta, and subsequent leaves share the resulting QP.
    pub(super) fn begin_qp_group(&mut self) {
        self.qp_group_pending = self.qp_delta_enabled;
    }

    pub(super) fn begin_qp_group_with_predictor(&mut self, predictor: i32) -> R<()> {
        if !(0..=51).contains(&predictor) {
            return Err("HEVC quantizer group predictor exceeds range".into());
        }
        self.qp = predictor;
        self.begin_qp_group();
        Ok(())
    }

    pub(super) fn motion_at(&self, x: usize, y: usize) -> Option<MotionEntry> {
        self.at(x, y)
    }

    pub(super) fn reference_poc(&self, list: usize, index: u8) -> Option<i32> {
        self.reference_pocs
            .get(list)?
            .get(usize::from(index))
            .copied()
    }

    pub(super) fn current_qp(&self) -> i32 {
        self.qp
    }

    pub(super) fn block_metadata_at(&self, x: usize, y: usize) -> Option<BlockMetadata> {
        if x / 4 >= self.stride || y / 4 >= self.rows {
            return None;
        }
        Some(self.metadata[(y / 4) * self.stride + x / 4])
    }

    pub(super) fn mark_intra(&mut self, x: usize, y: usize, size: usize, qp: i32) -> R<()> {
        let transform_id = self.next_transform_id()?;
        self.fill_metadata(x, y, size, size, |meta| {
            meta.qp = qp;
            meta.intra = true;
            meta.residual = false;
            meta.prediction_id = 0;
            meta.transform_id = transform_id;
        })
    }

    fn next_transform_id(&mut self) -> R<u32> {
        self.transform_serial = self
            .transform_serial
            .checked_add(1)
            .ok_or("HEVC transform identifier overflow")?;
        Ok(self.transform_serial)
    }

    fn fill_metadata(
        &mut self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        mut update: impl FnMut(&mut BlockMetadata),
    ) -> R<()> {
        if x % 4 != 0
            || y % 4 != 0
            || width % 4 != 0
            || height % 4 != 0
            || x.checked_add(width).is_none_or(|v| v > self.stride * 4)
            || y.checked_add(height).is_none_or(|v| v > self.rows * 4)
        {
            return Err("HEVC metadata block exceeds picture".into());
        }
        for row in y / 4..(y + height) / 4 {
            for column in x / 4..(x + width) / 4 {
                update(&mut self.metadata[row * self.stride + column]);
            }
        }
        Ok(())
    }

    /// Intra and inter leaves in one slice adapt the same CABAC contexts.
    /// Move the live residual state into the intra decoder for the leaf, then
    /// carry its adapted state back before the next inter leaf.
    pub(super) fn enter_intra(&self, intra: &mut tree::IntraState) {
        intra.part = self.models.part[0];
        intra.transform = self.transform;
        intra.chroma_cbf = self.cbf_chroma;
        intra.luma_cbf = self.cbf_luma;
        intra.qp_delta.copy_from_slice(&self.qp_delta[..2]);
        intra.current_qp = self.qp;
        intra.qp_delta_coded = !self.qp_group_pending;
        intra.coefficients = self.coefficients.clone();
    }

    pub(super) fn leave_intra(&mut self, intra: &tree::IntraState) {
        self.models.part[0] = intra.part;
        self.transform = intra.transform;
        self.cbf_chroma = intra.chroma_cbf;
        self.cbf_luma = intra.luma_cbf;
        self.qp_delta[..2].copy_from_slice(&intra.qp_delta);
        self.qp = intra.current_qp;
        self.qp_group_pending = self.qp_delta_enabled && !intra.qp_delta_coded;
        self.coefficients = intra.coefficients.clone();
    }

    pub(super) fn set_transform_limits(
        &mut self,
        min_log2: u8,
        max_log2: u8,
        max_depth: u8,
    ) -> R<()> {
        if !(2..=4).contains(&min_log2) || !(min_log2..=5).contains(&max_log2) || max_depth > 3 {
            return Err("invalid HEVC inter transform limits".into());
        }
        self.min_tb_log2 = min_log2;
        self.max_tb_log2 = max_log2;
        self.max_transform_depth = max_depth;
        Ok(())
    }

    pub(super) fn set_amp_enabled(&mut self, enabled: bool) {
        self.amp_enabled = enabled;
    }

    pub(super) fn set_ctu_log2(&mut self, max_cb_log2: u8) -> R<()> {
        if !(3..=6).contains(&max_cb_log2) {
            return Err("invalid HEVC coding-tree unit size".into());
        }
        self.max_cb_log2 = max_cb_log2;
        Ok(())
    }

    fn at(&self, x: usize, y: usize) -> Option<MotionEntry> {
        if x / 4 >= self.stride || y / 4 >= self.rows {
            return None;
        }
        self.grid[(y / 4) * self.stride + x / 4]
    }

    fn candidates(&self, x: usize, y: usize, width: usize, height: usize) -> Vec<MotionEntry> {
        let mut found = Vec::with_capacity(5);
        let positions = [
            x.checked_sub(4).map(|px| (px, y + height - 4)),
            y.checked_sub(4).map(|py| (x + width - 4, py)),
            y.checked_sub(4).map(|py| (x + width, py)),
            x.checked_sub(4).map(|px| (px, y + height)),
            x.checked_sub(4)
                .and_then(|px| y.checked_sub(4).map(|py| (px, py))),
        ];
        for position in positions.into_iter().flatten() {
            if let Some(entry) = self.at(position.0, position.1) {
                if !found.contains(&entry) {
                    found.push(entry);
                }
            }
        }
        if let Some(entry) = self.temporal_candidate(x, y, width, height) {
            if !found.contains(&entry) {
                found.push(entry);
            }
        }
        if self.b_picture {
            let spatial_count = found.len();
            for a in 0..spatial_count {
                for b in 0..spatial_count {
                    if a == b || found.len() >= 5 {
                        break;
                    }
                    let entry = MotionEntry {
                        l0: found[a].l0,
                        l1: found[b].l1,
                    };
                    if entry.l0.is_some() && entry.l1.is_some() && !found.contains(&entry) {
                        found.push(entry);
                    }
                }
            }
        }
        found
    }

    fn explicit(
        &self,
        syntax: MotionSyntax,
        list: usize,
        candidates: &[MotionEntry],
    ) -> R<MotionVector> {
        let target_poc = self.reference_pocs[list]
            .get(usize::from(syntax.reference))
            .copied();
        let predictor = candidates
            .iter()
            .filter_map(|entry| {
                let vector = if list == 0 { entry.l0 } else { entry.l1 }?;
                if vector.reference == syntax.reference {
                    return Some(vector);
                }
                let current_poc = self.picture_poc?;
                let target_poc = target_poc?;
                let source_poc = *self.reference_pocs[list].get(usize::from(vector.reference))?;
                Some(MotionVector {
                    reference: syntax.reference,
                    x: scale_motion(
                        vector.x,
                        current_poc.saturating_sub(target_poc),
                        current_poc.saturating_sub(source_poc),
                    ),
                    y: scale_motion(
                        vector.y,
                        current_poc.saturating_sub(target_poc),
                        current_poc.saturating_sub(source_poc),
                    ),
                })
            })
            .nth(usize::from(syntax.predictor))
            .unwrap_or(MotionVector {
                reference: syntax.reference,
                x: 0,
                y: 0,
            });
        Ok(MotionVector {
            reference: syntax.reference,
            x: predictor
                .x
                .checked_add(i32::from(syntax.difference.0))
                .ok_or("HEVC motion vector overflow")?,
            y: predictor
                .y
                .checked_add(i32::from(syntax.difference.1))
                .ok_or("HEVC motion vector overflow")?,
        })
    }

    fn motion(&self, syntax: PredictionSyntax, candidates: &[MotionEntry]) -> R<MotionEntry> {
        match syntax {
            PredictionSyntax::Merge(index) => Ok(candidates
                .get(usize::from(index))
                .copied()
                .unwrap_or(MotionEntry {
                    l0: Some(MotionVector {
                        reference: 0,
                        x: 0,
                        y: 0,
                    }),
                    l1: if self.b_picture {
                        Some(MotionVector {
                            reference: 0,
                            x: 0,
                            y: 0,
                        })
                    } else {
                        None
                    },
                })),
            PredictionSyntax::Explicit(value) => Ok(MotionEntry {
                l0: Some(self.explicit(value, 0, candidates)?),
                l1: None,
            }),
            PredictionSyntax::List1(value) => Ok(MotionEntry {
                l0: None,
                l1: Some(self.explicit(value, 1, candidates)?),
            }),
            PredictionSyntax::Bi { list0, list1 } => Ok(MotionEntry {
                l0: Some(self.explicit(list0, 0, candidates)?),
                l1: Some(self.explicit(list1, 1, candidates)?),
            }),
        }
    }

    fn record(
        &mut self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        entry: MotionEntry,
        skip: bool,
    ) -> R<()> {
        if x % 4 != 0
            || y % 4 != 0
            || width % 4 != 0
            || height % 4 != 0
            || x.checked_add(width).is_none_or(|v| v > self.stride * 4)
            || y.checked_add(height).is_none_or(|v| v > self.rows * 4)
        {
            return Err("HEVC prediction unit exceeds motion grid".into());
        }
        for row in y / 4..(y + height) / 4 {
            for column in x / 4..(x + width) / 4 {
                self.grid[row * self.stride + column] = Some(entry);
                self.skip_grid[row * self.stride + column] = skip;
            }
        }
        self.prediction_serial = self
            .prediction_serial
            .checked_add(1)
            .ok_or("HEVC prediction identifier overflow")?;
        let prediction_id = self.prediction_serial;
        let qp = self.qp;
        self.fill_metadata(x, y, width, height, |meta| {
            meta.qp = qp;
            meta.intra = false;
            meta.prediction_id = prediction_id;
        })?;
        Ok(())
    }

    pub(super) fn decode_leaf(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        planes: &mut tree::Planes<'_>,
        list0: &[&PicturePlanes],
        list1: &[&PicturePlanes],
        x: usize,
        y: usize,
        log2_size: u8,
        min_cb_log2: u8,
        max_merge_candidates: u8,
        skip: bool,
        mvd_l1_zero: bool,
    ) -> R<()> {
        if !(3..=5).contains(&log2_size) || x % 4 != 0 || y % 4 != 0 {
            return Err("invalid HEVC inter coding block".into());
        }
        let size = 1usize << log2_size;
        let part = if skip {
            PartMode::Full
        } else {
            self.models
                .part_mode(decoder, log2_size, min_cb_log2, self.amp_enabled)?
        };
        let rectangles: &[(usize, usize, usize, usize)] = match part {
            PartMode::Full => &[(0, 0, 1, 1)],
            PartMode::Horizontal => &[(0, 0, 1, 2), (0, 1, 1, 2)],
            PartMode::Vertical => &[(0, 0, 2, 1), (1, 0, 2, 1)],
            PartMode::Quarter => &[(0, 0, 2, 2), (1, 0, 2, 2), (0, 1, 2, 2), (1, 1, 2, 2)],
        };
        let mut full_merge = false;
        for &(ix, iy, nx, ny) in rectangles {
            let px = x + ix * (size / nx);
            let py = y + iy * (size / ny);
            let pw = size / nx;
            let ph = size / ny;
            let candidates = self.candidates(px, py, pw, ph);
            let syntax = if skip {
                PredictionSyntax::Merge(self.models.merge_index(decoder, max_merge_candidates)?)
            } else if self.b_picture {
                self.models.prediction_b(
                    decoder,
                    max_merge_candidates,
                    list0
                        .len()
                        .try_into()
                        .map_err(|_| "too many HEVC references")?,
                    list1
                        .len()
                        .try_into()
                        .map_err(|_| "too many HEVC references")?,
                    pw,
                    ph,
                    usize::from(
                        self.max_cb_log2
                            .checked_sub(log2_size)
                            .ok_or("HEVC coding block exceeds coding-tree unit")?,
                    ),
                    mvd_l1_zero,
                )?
            } else {
                self.models.prediction(
                    decoder,
                    max_merge_candidates,
                    list0
                        .len()
                        .try_into()
                        .map_err(|_| "too many HEVC references")?,
                )?
            };
            full_merge = part == PartMode::Full && matches!(syntax, PredictionSyntax::Merge(_));
            let entry = self.motion(syntax, &candidates)?;
            predict_entry(
                planes,
                list0,
                list1,
                px,
                py,
                pw,
                ph,
                entry,
                self.weights.as_ref(),
            )?;
            self.record(px, py, pw, ph, entry, skip)?;
        }
        let base_transform = self.next_transform_id()?;
        self.fill_metadata(x, y, size, size, |meta| {
            meta.transform_id = base_transform;
            meta.residual = false;
        })?;
        if !skip && (full_merge || decoder.bin(&mut self.root_cbf)?) {
            let mut qp_pending = self.qp_group_pending;
            self.residual_node(
                decoder,
                planes,
                x,
                y,
                log2_size,
                0,
                true,
                true,
                true,
                &mut qp_pending,
            )?;
            self.qp_group_pending = qp_pending;
        }
        let qp = self.qp;
        self.fill_metadata(x, y, size, size, |meta| meta.qp = qp)?;
        Ok(())
    }

    fn residual_node(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        planes: &mut tree::Planes<'_>,
        x: usize,
        y: usize,
        log: u8,
        depth: u8,
        parent_cb: bool,
        parent_cr: bool,
        root: bool,
        qp_pending: &mut bool,
    ) -> R<()> {
        if !(2..=5).contains(&log) || depth > 3 {
            return Err("HEVC inter transform exceeds supported tree".into());
        }
        let split = if log > self.max_tb_log2 {
            true
        } else if log > self.min_tb_log2 && depth < self.max_transform_depth {
            decoder.bin(&mut self.transform[usize::from(5 - log)])?
        } else {
            false
        };
        let cb = parent_cb && decoder.bin(&mut self.cbf_chroma[usize::from(depth != 0)])?;
        let cr = parent_cr && decoder.bin(&mut self.cbf_chroma[usize::from(depth != 0)])?;
        if split {
            if log == 2 {
                return Err("HEVC inter transform cannot split further".into());
            }
            let half = 1usize << (log - 1);
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                self.residual_node(
                    decoder,
                    planes,
                    x + dx,
                    y + dy,
                    log - 1,
                    depth + 1,
                    cb,
                    cr,
                    false,
                    qp_pending,
                )?;
            }
            return Ok(());
        }
        if log == 2 {
            return Err("HEVC inter four-sample chroma transform is unsupported".into());
        }
        let luma = if root && !cb && !cr {
            true
        } else {
            decoder.bin(&mut self.cbf_luma[usize::from(depth == 0)])?
        };
        let transform_id = self.next_transform_id()?;
        self.fill_metadata(x, y, 1usize << log, 1usize << log, |meta| {
            meta.transform_id = transform_id;
            meta.residual = luma || cb || cr;
        })?;
        if *qp_pending && (luma || cb || cr) {
            *qp_pending = false;
            let mut magnitude = 0i32;
            while magnitude < 5 {
                if !decoder.bin(&mut self.qp_delta[usize::from(magnitude != 0)])? {
                    break;
                }
                magnitude += 1;
            }
            if magnitude == 5 {
                let mut order = 0u32;
                while decoder.bypass()? {
                    order += 1;
                    if order > 6 {
                        return Err("HEVC CU quantizer delta exceeds supported range".into());
                    }
                }
                let mut suffix = (1i32 << order) - 1;
                for shift in (0..order).rev() {
                    suffix += i32::from(decoder.bypass()?) << shift;
                }
                magnitude += suffix;
            }
            if magnitude > 51 {
                return Err("HEVC CU quantizer delta exceeds 8-bit range".into());
            }
            let delta = if magnitude > 0 && decoder.bypass()? {
                -magnitude
            } else {
                magnitude
            };
            self.qp = (self.qp + delta).rem_euclid(52);
        }
        for (plane, chroma, coded, qp) in [
            (&mut *planes.y, false, luma, self.qp),
            (
                &mut *planes.cb,
                true,
                cb,
                super::chroma_qp(self.qp + self.cb_qp_offset),
            ),
            (
                &mut *planes.cr,
                true,
                cr,
                super::chroma_qp(self.qp + self.cr_qp_offset),
            ),
        ] {
            if !coded {
                continue;
            }
            let scale = usize::from(chroma);
            let block_log = log - scale as u8;
            let block_size = 1usize << block_log;
            let stride = planes.width >> scale;
            let px = x >> scale;
            let py = y >> scale;
            if block_log < 2
                || px + block_size > stride
                || (py + block_size)
                    .checked_mul(stride)
                    .is_none_or(|n| n > plane.len())
            {
                return Err("HEVC inter residual exceeds destination plane".into());
            }
            let values = coeff::decode(
                decoder,
                &mut self.coefficients,
                block_log,
                chroma,
                qp,
                coeff::Scan::Diagonal,
                self.sign_data_hiding,
            )?;
            let residual = match block_log {
                2 => intra::inverse_transform_dct_4x4(
                    values
                        .as_slice()
                        .try_into()
                        .map_err(|_| "invalid HEVC four-sample residual")?,
                )
                .to_vec(),
                3 => intra::inverse_transform_8x8(
                    values
                        .as_slice()
                        .try_into()
                        .map_err(|_| "invalid HEVC eight-sample residual")?,
                )
                .to_vec(),
                4 => intra::inverse_transform_16x16(
                    values
                        .as_slice()
                        .try_into()
                        .map_err(|_| "invalid HEVC sixteen-sample residual")?,
                )
                .to_vec(),
                5 => intra::inverse_transform_32x32(
                    values
                        .as_slice()
                        .try_into()
                        .map_err(|_| "invalid HEVC thirty-two-sample residual")?,
                )
                .to_vec(),
                _ => return Err("HEVC inter transform size is unsupported".into()),
            };
            for row in 0..block_size {
                for column in 0..block_size {
                    let index = (py + row) * stride + px + column;
                    plane[index] = (i32::from(plane[index])
                        + i32::from(residual[row * block_size + column]))
                    .clamp(0, 255) as u8;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct Models {
    part: [cabac::Context; 4],
    merge: cabac::Context,
    merge_index: cabac::Context,
    reference: [cabac::Context; 2],
    direction: [cabac::Context; 5],
    mvd_zero: [cabac::Context; 2],
    mvd_one: [cabac::Context; 2],
    predictor: cabac::Context,
}

impl Models {
    /// P-slice initialization. B slices require their own CABAC initialization.
    pub(super) fn p_slice(qp: i32) -> Self {
        Self {
            part: [154, 139, 154, 154].map(|v| cabac::Context::new(v, qp)),
            merge: cabac::Context::new(110, qp),
            merge_index: cabac::Context::new(122, qp),
            reference: [153, 153].map(|v| cabac::Context::new(v, qp)),
            direction: [95, 79, 63, 31, 31].map(|v| cabac::Context::new(v, qp)),
            mvd_zero: [140, 198].map(|v| cabac::Context::new(v, qp)),
            mvd_one: [140, 198].map(|v| cabac::Context::new(v, qp)),
            predictor: cabac::Context::new(168, qp),
        }
    }

    pub(super) fn b_slice(qp: i32) -> Self {
        let mut models = Self::p_slice(qp);
        models.merge = cabac::Context::new(154, qp);
        models.merge_index = cabac::Context::new(137, qp);
        models.mvd_zero = [169, 198].map(|v| cabac::Context::new(v, qp));
        models.mvd_one = [169, 198].map(|v| cabac::Context::new(v, qp));
        models
    }

    /// Handles symmetric partitions. AMP requires separate partition syntax.
    pub(super) fn part_mode(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        log2_cb_size: u8,
        min_cb_log2: u8,
        amp_enabled: bool,
    ) -> R<PartMode> {
        if log2_cb_size < min_cb_log2 || !(3..=6).contains(&log2_cb_size) {
            return Err("invalid HEVC inter coding-block size".into());
        }
        if decoder.bin(&mut self.part[0])? {
            return Ok(PartMode::Full);
        }
        if log2_cb_size == min_cb_log2 {
            if log2_cb_size == 3 {
                return if decoder.bin(&mut self.part[1])? {
                    Ok(PartMode::Horizontal)
                } else {
                    Ok(PartMode::Vertical)
                };
            }
            if decoder.bin(&mut self.part[1])? {
                return Ok(PartMode::Horizontal);
            }
            if decoder.bin(&mut self.part[2])? {
                return Ok(PartMode::Vertical);
            }
            return Ok(PartMode::Quarter);
        }
        if amp_enabled {
            return Err("HEVC asymmetric inter partitions are unsupported".into());
        }
        if decoder.bin(&mut self.part[1])? {
            Ok(PartMode::Horizontal)
        } else {
            Ok(PartMode::Vertical)
        }
    }

    pub(super) fn prediction(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        max_merge_candidates: u8,
        active_references: u8,
    ) -> R<PredictionSyntax> {
        if !(1..=5).contains(&max_merge_candidates) || active_references == 0 {
            return Err("invalid HEVC inter candidate count".into());
        }
        if decoder.bin(&mut self.merge)? {
            return Ok(PredictionSyntax::Merge(
                self.merge_index(decoder, max_merge_candidates)?,
            ));
        }
        let reference = self.reference_index(decoder, active_references)?;
        let difference = self.motion_difference(decoder)?;
        let predictor = u8::from(decoder.bin(&mut self.predictor)?);
        Ok(PredictionSyntax::Explicit(MotionSyntax {
            reference,
            difference,
            predictor,
        }))
    }

    /// B-picture syntax. `depth` is the current coding-tree depth; the
    /// smallest 4x8/8x4 prediction units cannot signal bi prediction.
    pub(super) fn prediction_b(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        max_merge_candidates: u8,
        active_l0: u8,
        active_l1: u8,
        pu_width: usize,
        pu_height: usize,
        depth: usize,
        mvd_l1_zero: bool,
    ) -> R<PredictionSyntax> {
        if !(1..=5).contains(&max_merge_candidates)
            || active_l0 == 0
            || active_l1 == 0
            || pu_width < 4
            || pu_height < 4
            || depth > 3
        {
            return Err("invalid HEVC B prediction parameters".into());
        }
        if decoder.bin(&mut self.merge)? {
            return Ok(PredictionSyntax::Merge(
                self.merge_index(decoder, max_merge_candidates)?,
            ));
        }
        let small = pu_width + pu_height == 12;
        let direction = if small || !decoder.bin(&mut self.direction[depth])? {
            usize::from(decoder.bin(&mut self.direction[4])?)
        } else {
            2
        };
        let list0 = if direction != 1 {
            Some(MotionSyntax {
                reference: self.reference_index(decoder, active_l0)?,
                difference: self.motion_difference(decoder)?,
                predictor: u8::from(decoder.bin(&mut self.predictor)?),
            })
        } else {
            None
        };
        let list1 = if direction != 0 {
            let reference = self.reference_index_l1(decoder, active_l1)?;
            let difference = if direction == 2 && mvd_l1_zero {
                (0, 0)
            } else {
                self.motion_difference(decoder)?
            };
            Some(MotionSyntax {
                reference,
                difference,
                predictor: u8::from(decoder.bin(&mut self.predictor)?),
            })
        } else {
            None
        };
        match (list0, list1) {
            (Some(list0), Some(list1)) => Ok(PredictionSyntax::Bi { list0, list1 }),
            (Some(list0), None) => Ok(PredictionSyntax::Explicit(list0)),
            (None, Some(list1)) => Ok(PredictionSyntax::List1(list1)),
            _ => Err("invalid HEVC inter prediction direction".into()),
        }
    }

    pub(super) fn reference_index_l1(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        count: u8,
    ) -> R<u8> {
        reference_index(decoder, count, &mut self.reference)
    }

    pub(super) fn merge_index(&mut self, decoder: &mut cabac::Decoder<'_, '_>, count: u8) -> R<u8> {
        if !(1..=5).contains(&count) {
            return Err("invalid HEVC merge candidate count".into());
        }
        if count == 1 || !decoder.bin(&mut self.merge_index)? {
            return Ok(0);
        }
        let mut index = 1;
        while index < count - 1 && decoder.bypass()? {
            index += 1;
        }
        Ok(index)
    }

    pub(super) fn reference_index(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        count: u8,
    ) -> R<u8> {
        reference_index(decoder, count, &mut self.reference)
    }

    pub(super) fn motion_difference(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
    ) -> R<(i16, i16)> {
        let mut magnitude = [0u32; 2];
        for value in &mut magnitude {
            if decoder.bin(&mut self.mvd_zero[0])? {
                *value = 1;
            }
        }
        for value in &mut magnitude {
            if *value != 0 && decoder.bin(&mut self.mvd_one[1])? {
                *value = 2;
            }
        }
        let mut signed = [0i16; 2];
        for (out, mut magnitude) in signed.iter_mut().zip(magnitude) {
            if magnitude == 2 {
                magnitude = magnitude
                    .checked_add(exp_golomb_one(decoder)?)
                    .ok_or("HEVC motion vector overflow")?;
            }
            if magnitude > 32768 {
                return Err("HEVC motion vector difference exceeds supported range".into());
            }
            let negative = magnitude != 0 && decoder.bypass()?;
            let value = if negative {
                -(magnitude as i32)
            } else {
                magnitude as i32
            };
            *out = i16::try_from(value)
                .map_err(|_| "HEVC motion vector difference exceeds supported range")?;
        }
        Ok((signed[0], signed[1]))
    }
}

fn reference_index(
    decoder: &mut cabac::Decoder<'_, '_>,
    count: u8,
    contexts: &mut [cabac::Context; 2],
) -> R<u8> {
    if count == 0 {
        return Err("HEVC reference list is empty".into());
    }
    if count == 1 || !decoder.bin(&mut contexts[0])? {
        return Ok(0);
    }
    if count == 2 || !decoder.bin(&mut contexts[1])? {
        return Ok(1);
    }
    let mut index = 2;
    while index < count - 1 && decoder.bypass()? {
        index += 1;
    }
    Ok(index)
}

fn exp_golomb_one(decoder: &mut cabac::Decoder<'_, '_>) -> R<u32> {
    let mut prefix = 0u32;
    while decoder.bypass()? {
        prefix += 1;
        if prefix > 14 {
            return Err("HEVC motion vector difference exceeds supported range".into());
        }
    }
    let mut suffix = 0u32;
    for _ in 0..=prefix {
        suffix = (suffix << 1) | u32::from(decoder.bypass()?);
    }
    Ok(((1u32 << (prefix + 1)) - 2) + suffix)
}

fn scale_motion(value: i32, tb: i32, td: i32) -> i32 {
    let tb = tb.clamp(-128, 127);
    let td = td.clamp(-128, 127);
    if td == 0 || td == tb {
        return value;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    ((i64::from(factor) * i64::from(value) + 127) >> 8).clamp(-32768, 32767) as i32
}

fn predict_entry(
    planes: &mut tree::Planes<'_>,
    list0: &[&PicturePlanes],
    list1: &[&PicturePlanes],
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    entry: MotionEntry,
    weights: Option<&PredictionWeights>,
) -> R<()> {
    let frame_width = planes.width;
    if frame_width == 0
        || planes.y.len() % frame_width != 0
        || x.checked_add(width).is_none_or(|n| n > frame_width)
        || y.checked_add(height)
            .is_none_or(|n| n > planes.y.len() / frame_width)
    {
        return Err("invalid HEVC inter destination".into());
    }
    let frame_height = planes.y.len() / frame_width;
    for (dst, channel) in [
        (&mut *planes.y, 0usize),
        (&mut *planes.cb, 1),
        (&mut *planes.cr, 2),
    ] {
        let scale = usize::from(channel != 0);
        let stride = frame_width >> scale;
        let plane_height = frame_height >> scale;
        let bx = x >> scale;
        let by = y >> scale;
        let bw = width >> scale;
        let bh = height >> scale;
        if dst.len() < stride * plane_height || bw == 0 || bh == 0 {
            return Err("invalid HEVC inter plane".into());
        }
        if let (Some(left), Some(right), Some(table)) = (entry.l0, entry.l1, weights) {
            let references = [list0, list1];
            let vectors = [left, right];
            let tables = [&table.list0, &table.list1];
            let mut internal = Vec::with_capacity(2);
            let mut pair = Vec::with_capacity(2);
            for list in 0..2 {
                let vector = vectors[list];
                let frame = references[list]
                    .get(usize::from(vector.reference))
                    .ok_or("HEVC motion reference index is unavailable")?;
                let selected = tables[list]
                    .get(usize::from(vector.reference))
                    .ok_or("HEVC prediction weight reference is unavailable")?;
                let source = match channel {
                    0 => &frame.y,
                    1 => &frame.cb,
                    _ => &frame.cr,
                };
                internal.push(if scale == 0 {
                    motion::predict_luma_internal(
                        source,
                        stride,
                        stride,
                        plane_height,
                        bx,
                        by,
                        vector.x,
                        vector.y,
                        bw,
                        bh,
                    )?
                } else {
                    motion::predict_chroma_internal(
                        source,
                        stride,
                        stride,
                        plane_height,
                        bx,
                        by,
                        vector.x,
                        vector.y,
                        bw,
                        bh,
                    )?
                });
                pair.push(match channel {
                    0 => selected.y,
                    1 => selected.cb,
                    _ => selected.cr,
                });
            }
            let denom = if scale == 0 {
                table.luma_denom
            } else {
                table.chroma_denom
            };
            let block = motion::weighted_bi_prediction(
                &internal[0],
                &internal[1],
                pair[0].weight,
                pair[0].offset,
                pair[1].weight,
                pair[1].offset,
                denom,
            )?;
            for row in 0..bh {
                for column in 0..bw {
                    dst[(by + row) * stride + bx + column] = block[row * bw + column];
                }
            }
            continue;
        }
        let mut predictions = Vec::with_capacity(2);
        for (list, (vector, references)) in [(entry.l0, list0), (entry.l1, list1)]
            .into_iter()
            .enumerate()
        {
            if let Some(vector) = vector {
                let frame = references
                    .get(usize::from(vector.reference))
                    .ok_or("HEVC motion reference index is unavailable")?;
                let source = match channel {
                    0 => &frame.y,
                    1 => &frame.cb,
                    _ => &frame.cr,
                };
                let weight = weights
                    .map(|table| {
                        let entries = if list == 0 {
                            &table.list0
                        } else {
                            &table.list1
                        };
                        let entry = entries
                            .get(usize::from(vector.reference))
                            .ok_or("HEVC prediction weight reference is unavailable")?;
                        Ok::<_, String>((
                            match channel {
                                0 => entry.y,
                                1 => entry.cb,
                                _ => entry.cr,
                            },
                            if scale == 0 {
                                table.luma_denom
                            } else {
                                table.chroma_denom
                            },
                        ))
                    })
                    .transpose()?;
                let block = if let Some((weight, denom)) = weight {
                    if scale == 0 {
                        motion::predict_luma_weighted(
                            source,
                            stride,
                            stride,
                            plane_height,
                            bx,
                            by,
                            vector.x,
                            vector.y,
                            bw,
                            bh,
                            weight.weight,
                            weight.offset,
                            denom,
                        )?
                    } else {
                        motion::predict_chroma_weighted(
                            source,
                            stride,
                            stride,
                            plane_height,
                            bx,
                            by,
                            vector.x,
                            vector.y,
                            bw,
                            bh,
                            weight.weight,
                            weight.offset,
                            denom,
                        )?
                    }
                } else if scale == 0 {
                    motion::predict_luma(
                        source,
                        stride,
                        stride,
                        plane_height,
                        bx,
                        by,
                        vector.x,
                        vector.y,
                        bw,
                        bh,
                    )?
                } else {
                    motion::predict_chroma(
                        source,
                        stride,
                        stride,
                        plane_height,
                        bx,
                        by,
                        vector.x,
                        vector.y,
                        bw,
                        bh,
                    )?
                };
                predictions.push(block);
            }
        }
        if predictions.is_empty() {
            return Err("HEVC inter unit has no reference".into());
        }
        for row in 0..bh {
            for column in 0..bw {
                let index = row * bw + column;
                let sample = if predictions.len() == 2 {
                    ((u16::from(predictions[0][index]) + u16::from(predictions[1][index]) + 1) >> 1)
                        as u8
                } else {
                    predictions[0][index]
                };
                dst[(by + row) * stride + bx + column] = sample;
            }
        }
    }
    Ok(())
}
