//! Bounded HEVC coding and transform quadtrees.

use super::{cabac, coeff, filter, intra, R};

/// Read one coding tree unit in coding order. `split_context` returns the
/// neighbour-derived split context index for the current node.
pub(super) fn coding_tree(
    decoder: &mut cabac::Decoder<'_, '_>,
    contexts: &mut [cabac::Context; 3],
    x: usize,
    y: usize,
    log2_size: u8,
    min_log2_size: u8,
    width: usize,
    height: usize,
    split_context: &mut impl FnMut(usize, usize, u8) -> usize,
    leaf: &mut impl FnMut(&mut cabac::Decoder<'_, '_>, usize, usize, u8) -> R<()>,
) -> R<()> {
    if !(3..=6).contains(&log2_size) || !(3..=log2_size).contains(&min_log2_size) {
        return Err("Invalid HEVC coding tree size".into());
    }
    if x >= width || y >= height {
        return Ok(());
    }
    let size = 1usize << log2_size;
    let outside = x.checked_add(size).is_none_or(|end| end > width)
        || y.checked_add(size).is_none_or(|end| end > height);
    if log2_size == min_log2_size {
        if outside {
            return Err("HEVC picture edge cuts a minimum coding block".into());
        }
        return leaf(decoder, x, y, log2_size);
    }
    let split = if outside {
        true
    } else {
        let index = split_context(x, y, log2_size);
        let context = contexts
            .get_mut(index)
            .ok_or("Invalid HEVC split context")?;
        decoder.bin(context)?
    };
    if split {
        let half = size >> 1;
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            coding_tree(
                decoder,
                contexts,
                x + dx,
                y + dy,
                log2_size - 1,
                min_log2_size,
                width,
                height,
                split_context,
                leaf,
            )?;
        }
        Ok(())
    } else {
        leaf(decoder, x, y, log2_size)
    }
}

/// Traverse transform nodes in syntax order. The node callback parses syntax
/// that precedes its children (including chroma CBF) and can retain inherited
/// state in its closure; the leaf callback parses luma CBF and coefficients.
/// Contexts and neighbour modes shared by all intra leaves in a picture.
#[derive(Clone)]
pub(super) struct IntraState {
    pub(super) part: cabac::Context,
    prev: cabac::Context,
    chroma: cabac::Context,
    pub(super) transform: [cabac::Context; 3],
    pub(super) chroma_cbf: [cabac::Context; 2],
    pub(super) luma_cbf: [cabac::Context; 2],
    pub(super) qp_delta: [cabac::Context; 2],
    pub(super) current_qp: i32,
    pub(super) qp_delta_coded: bool,
    pub(super) coefficients: coeff::Models,
    modes: Vec<u8>,
    mode_stride: usize,
    ctu_size: usize,
    ready_y: Vec<bool>,
    ready_chroma: Vec<bool>,
    qp_group: Option<(usize, usize, usize)>,
    blocks: Vec<filter::Block>,
}

impl IntraState {
    pub(super) fn new(qp: i32, width: usize, height: usize) -> R<Self> {
        Self::for_slice(qp, width, height, 2)
    }

    pub(super) fn for_slice(qp: i32, width: usize, height: usize, slice_type: u32) -> R<Self> {
        let mode_stride = width.checked_add(3).ok_or("HEVC width overflow")? / 4;
        let mode_rows = height.checked_add(3).ok_or("HEVC height overflow")? / 4;
        let length = mode_stride
            .checked_mul(mode_rows)
            .ok_or("HEVC mode grid overflow")?;
        Ok(Self {
            part: cabac::Context::new(if slice_type == 2 { 184 } else { 154 }, qp),
            prev: cabac::Context::new(
                if slice_type == 0 {
                    183
                } else if slice_type == 1 {
                    154
                } else {
                    184
                },
                qp,
            ),
            chroma: cabac::Context::new(if slice_type == 2 { 63 } else { 152 }, qp),
            transform: [153, 138, 138].map(|v| cabac::Context::new(v, qp)),
            chroma_cbf: [94, 138].map(|v| cabac::Context::new(v, qp)),
            luma_cbf: [111, 141].map(|v| cabac::Context::new(v, qp)),
            qp_delta: [154; 2].map(|v| cabac::Context::new(v, qp)),
            current_qp: qp,
            qp_delta_coded: false,
            coefficients: coeff::Models::new(qp),
            modes: vec![1; length],
            mode_stride,
            ctu_size: 32,
            ready_y: vec![false; length],
            qp_group: None,
            blocks: vec![filter::Block::default(); length],
            ready_chroma: vec![
                false;
                width
                    .div_ceil(8)
                    .checked_mul(height.div_ceil(8))
                    .ok_or("HEVC chroma readiness overflow")?
            ],
        })
    }

    fn mode(&self, x: usize, y: usize) -> u8 {
        self.modes[(y / 4) * self.mode_stride + x / 4]
    }

    pub(super) fn current_qp(&self) -> i32 {
        self.current_qp
    }

    pub(super) fn begin_qp_group_with_predictor(&mut self, predictor: i32) -> R<()> {
        if !(0..=51).contains(&predictor) {
            return Err("Invalid HEVC quantizer predictor".into());
        }
        self.current_qp = predictor;
        self.qp_delta_coded = false;
        self.fill_qp_group();
        Ok(())
    }

    pub(super) fn filter_blocks(&self) -> (&[filter::Block], usize) {
        (&self.blocks, self.mode_stride)
    }

    fn record_luma_block(
        &mut self,
        x: usize,
        y: usize,
        size: usize,
        prediction_x: usize,
        prediction_y: usize,
        coded: bool,
    ) -> R<()> {
        let transform_id = u32::try_from((y / 4) * self.mode_stride + x / 4 + 1)
            .map_err(|_| "HEVC transform identifier overflow")?;
        let prediction_id =
            u32::try_from((prediction_y / 4) * self.mode_stride + prediction_x / 4 + 1)
                .map_err(|_| "HEVC prediction identifier overflow")?;
        for row in y / 4..(y + size) / 4 {
            for column in x / 4..(x + size) / 4 {
                let at = row * self.mode_stride + column;
                let block = self
                    .blocks
                    .get_mut(at)
                    .ok_or("HEVC block metadata exceeds picture")?;
                *block = filter::Block {
                    qp: self.current_qp,
                    intra: true,
                    residual: coded,
                    refs: [None; 2],
                    transform_id,
                    prediction_id,
                };
            }
        }
        Ok(())
    }

    pub(super) fn record_qp_group(&mut self, x: usize, y: usize, size: usize) -> R<()> {
        if size < 4
            || !size.is_power_of_two()
            || x % size != 0
            || y % size != 0
            || x / 4 >= self.mode_stride
            || y / 4 >= self.modes.len() / self.mode_stride
        {
            return Err("Invalid HEVC quantizer group geometry".into());
        }
        self.qp_group = Some((x, y, size));
        self.fill_qp_group();
        Ok(())
    }

    fn fill_qp_group(&mut self) {
        let Some((x, y, size)) = self.qp_group else {
            return;
        };
        let rows = self.modes.len() / self.mode_stride;
        for row in y / 4..((y + size) / 4).min(rows) {
            for column in x / 4..((x + size) / 4).min(self.mode_stride) {
                let at = row * self.mode_stride + column;
                if self.blocks[at].intra {
                    self.blocks[at].qp = self.current_qp;
                }
            }
        }
    }

    pub(super) fn copy_cabac_from(&mut self, source: &Self) {
        self.part = source.part;
        self.prev = source.prev;
        self.chroma = source.chroma;
        self.transform = source.transform;
        self.chroma_cbf = source.chroma_cbf;
        self.luma_cbf = source.luma_cbf;
        self.qp_delta = source.qp_delta;
        self.coefficients = source.coefficients.clone();
    }

    pub(super) fn set_ctu_size(&mut self, size: usize) -> R<()> {
        if !matches!(size, 8 | 16 | 32 | 64) {
            return Err("Invalid HEVC coding tree unit size".into());
        }
        self.ctu_size = size;
        Ok(())
    }

    fn read_qp_delta(&mut self, decoder: &mut cabac::Decoder<'_, '_>) -> R<()> {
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
                    return Err("HEVC coding-unit quantizer delta exceeds supported range".into());
                }
            }
            let mut suffix = (1i32 << order) - 1;
            for shift in (0..order).rev() {
                suffix += i32::from(decoder.bypass()?) << shift;
            }
            magnitude += suffix;
        }
        if magnitude > 51 {
            return Err("HEVC coding-unit quantizer delta exceeds 8-bit range".into());
        }
        let delta = if magnitude > 0 && decoder.bypass()? {
            -magnitude
        } else {
            magnitude
        };
        self.current_qp = (self.current_qp + delta).rem_euclid(52);
        self.qp_delta_coded = true;
        self.fill_qp_group();
        Ok(())
    }

    fn fill_mode(&mut self, x: usize, y: usize, size: usize, mode: u8) {
        for row in (y / 4)..((y + size) / 4) {
            for column in (x / 4)..((x + size) / 4) {
                self.modes[row * self.mode_stride + column] = mode;
            }
        }
    }

    fn neighbor_reach(
        &self,
        chroma: bool,
        stride: usize,
        height: usize,
        x: usize,
        y: usize,
        size: usize,
    ) -> (usize, usize) {
        let ready = if chroma {
            &self.ready_chroma
        } else {
            &self.ready_y
        };
        let grid_stride = stride.div_ceil(4);
        let mut top = 0;
        if y > 0 {
            for offset in 0..2 * size {
                if x + offset >= stride || !ready[((y - 1) / 4) * grid_stride + (x + offset) / 4] {
                    break;
                }
                top += 1;
            }
        }
        let mut left = 0;
        if x > 0 {
            for offset in 0..2 * size {
                if y + offset >= height || !ready[((y + offset) / 4) * grid_stride + (x - 1) / 4] {
                    break;
                }
                left += 1;
            }
        }
        (top, left)
    }

    fn mark_ready(&mut self, chroma: bool, stride: usize, x: usize, y: usize, size: usize) {
        let ready = if chroma {
            &mut self.ready_chroma
        } else {
            &mut self.ready_y
        };
        let grid_stride = stride.div_ceil(4);
        for row in y / 4..(y + size) / 4 {
            for column in x / 4..(x + size) / 4 {
                ready[row * grid_stride + column] = true;
            }
        }
    }

    pub(super) fn mark_inter_ready(&mut self, width: usize, x: usize, y: usize, size: usize) {
        self.mark_ready(false, width, x, y, size);
        self.mark_ready(true, width / 2, x / 2, y / 2, size / 2);
    }

    fn luma_mode(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        x: usize,
        y: usize,
        size: usize,
    ) -> R<u8> {
        let in_list = decoder.bin(&mut self.prev)?;
        self.luma_mode_with_flag(decoder, x, y, size, in_list)
    }

    fn luma_mode_with_flag(
        &mut self,
        decoder: &mut cabac::Decoder<'_, '_>,
        x: usize,
        y: usize,
        size: usize,
        in_list: bool,
    ) -> R<u8> {
        let left = if x == 0 { 1 } else { self.mode(x - 4, y) };
        let top = if y % self.ctu_size == 0 {
            1
        } else {
            self.mode(x, y - 4)
        };
        let candidates = if left == top {
            if left < 2 {
                [0, 1, 26]
            } else {
                [left, 2 + ((left + 29) % 32), 2 + ((left + 31) % 32)]
            }
        } else {
            [
                left,
                top,
                if left != 0 && top != 0 {
                    0
                } else if left + top < 2 {
                    26
                } else {
                    1
                },
            ]
        };
        let mode = if in_list {
            let selected = if !decoder.bypass()? {
                0
            } else if !decoder.bypass()? {
                1
            } else {
                2
            };
            candidates[selected]
        } else {
            let mut rem = 0u8;
            for _ in 0..5 {
                rem = (rem << 1) | u8::from(decoder.bypass()?);
            }
            let mut sorted = candidates;
            sorted.sort_unstable();
            let mut mode = rem;
            for excluded in sorted {
                if mode >= excluded {
                    mode += 1;
                }
            }
            mode
        };
        self.fill_mode(x, y, size, mode);
        Ok(mode)
    }
}

/// Reconstructed picture planes. Each plane is raster order, 8-bit 4:2:0.
pub(super) struct Planes<'a> {
    pub(super) y: &'a mut [u8],
    pub(super) cb: &'a mut [u8],
    pub(super) cr: &'a mut [u8],
    pub(super) width: usize,
}

fn reconstruct_block(
    decoder: &mut cabac::Decoder<'_, '_>,
    state: &mut IntraState,
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    log2_size: u8,
    mode: u8,
    chroma: bool,
    coded: bool,
    qp: i32,
    sign_data_hiding: bool,
) -> R<()> {
    let size = 1usize << log2_size;
    let (top_reach, left_reach) =
        state.neighbor_reach(chroma, stride, plane.len() / stride, x, y, size);
    intra::predict_with_availability(
        plane, stride, x, y, size, mode, !chroma, top_reach, left_reach,
    )?;
    if !coded {
        if !chroma {
            state.record_luma_block(x, y, size, x, y, false)?;
        }
        state.mark_ready(chroma, stride, x, y, size);
        return Ok(());
    }
    let scan = match (log2_size + u8::from(chroma), mode) {
        (..=3, 6..=14) => coeff::Scan::Vertical,
        (..=3, 22..=30) => coeff::Scan::Horizontal,
        _ => coeff::Scan::Diagonal,
    };
    let values = coeff::decode(
        decoder,
        &mut state.coefficients,
        log2_size,
        chroma,
        qp,
        scan,
        sign_data_hiding,
    )?;
    let residual: Vec<i16> = match log2_size {
        2 => {
            let block = values
                .as_slice()
                .try_into()
                .map_err(|_| "Invalid HEVC 4-sample block")?;
            (if chroma {
                intra::inverse_transform_dct_4x4(block)
            } else {
                intra::inverse_transform_dst_4x4(block)
            })
            .to_vec()
        }
        3 => intra::inverse_transform_8x8(
            values
                .as_slice()
                .try_into()
                .map_err(|_| "Invalid HEVC 8-sample block")?,
        )
        .to_vec(),
        4 => intra::inverse_transform_16x16(
            values
                .as_slice()
                .try_into()
                .map_err(|_| "Invalid HEVC 16-sample block")?,
        )
        .to_vec(),
        5 => intra::inverse_transform_32x32(
            values
                .as_slice()
                .try_into()
                .map_err(|_| "Invalid HEVC 32-sample block")?,
        )
        .to_vec(),
        _ => return Err("HEVC transform size is unsupported".into()),
    };
    super::add_residual_block(plane, stride, x, y, size, &residual);
    if !chroma {
        state.record_luma_block(x, y, size, x, y, true)?;
    }
    state.mark_ready(chroma, stride, x, y, size);
    Ok(())
}

fn decode_intra_nxn(
    decoder: &mut cabac::Decoder<'_, '_>,
    state: &mut IntraState,
    planes: &mut Planes<'_>,
    x: usize,
    y: usize,
    modes: [u8; 4],
    chroma_mode: u8,
    _qp: i32,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
    cu_qp_delta: bool,
    sign_data_hiding: bool,
) -> R<()> {
    // NxN partitions imply a split transform. The chroma block remains 4x4
    // and is coded once, after the fourth luma transform unit.
    let cbf_cb = decoder.bin(&mut state.chroma_cbf[0])?;
    let cbf_cr = decoder.bin(&mut state.chroma_cbf[0])?;
    let mut qp_pending = cu_qp_delta && !state.qp_delta_coded;
    for part in 0..4 {
        let bx = x + (part & 1) * 4;
        let by = y + (part >> 1) * 4;
        let cbf_y = decoder.bin(&mut state.luma_cbf[0])?;
        if qp_pending && (cbf_y || cbf_cb || cbf_cr) {
            qp_pending = false;
            state.read_qp_delta(decoder)?;
        }
        let current_qp = state.current_qp;
        reconstruct_block(
            decoder,
            state,
            planes.y,
            planes.width,
            bx,
            by,
            2,
            modes[part],
            false,
            cbf_y,
            current_qp,
            sign_data_hiding,
        )?;
        if part == 3 {
            let chroma_stride = planes.width / 2;
            reconstruct_block(
                decoder,
                state,
                planes.cb,
                chroma_stride,
                x / 2,
                y / 2,
                2,
                chroma_mode,
                true,
                cbf_cb,
                super::chroma_qp(current_qp + cb_qp_offset),
                sign_data_hiding,
            )?;
            reconstruct_block(
                decoder,
                state,
                planes.cr,
                chroma_stride,
                x / 2,
                y / 2,
                2,
                chroma_mode,
                true,
                cbf_cr,
                super::chroma_qp(current_qp + cr_qp_offset),
                sign_data_hiding,
            )?;
        }
    }
    Ok(())
}

/// Decode a 2Nx2N intra coding leaf. Oversized coding units split to the
/// largest supported transform, and smaller leaves may split once.
pub(super) fn decode_intra_leaf(
    decoder: &mut cabac::Decoder<'_, '_>,
    state: &mut IntraState,
    planes: &mut Planes<'_>,
    x: usize,
    y: usize,
    log2_size: u8,
    min_cb_log2: u8,
    min_tb_log2: u8,
    max_tb_log2: u8,
    max_transform_depth: u8,
    qp: i32,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
    cu_qp_delta: bool,
    sign_data_hiding: bool,
) -> R<()> {
    if !(3..=6).contains(&log2_size) || x % 4 != 0 || y % 4 != 0 {
        return Err("Unsupported HEVC intra coding leaf size or origin".into());
    }
    let partitioned = log2_size == min_cb_log2 && !decoder.bin(&mut state.part)?;
    if partitioned && log2_size != 3 {
        return Err("HEVC NxN partition requires an 8-sample coding unit".into());
    }
    let size = 1usize << log2_size;
    let mut partition_modes = [1u8; 4];
    let luma_mode = if partitioned {
        let mut flags = [false; 4];
        for flag in &mut flags {
            *flag = decoder.bin(&mut state.prev)?;
        }
        for part in 0..4 {
            let bx = x + (part & 1) * 4;
            let by = y + (part >> 1) * 4;
            partition_modes[part] = state.luma_mode_with_flag(decoder, bx, by, 4, flags[part])?;
        }
        partition_modes[0]
    } else {
        state.luma_mode(decoder, x, y, size)?
    };
    let chroma_mode = if !decoder.bin(&mut state.chroma)? {
        luma_mode
    } else {
        let selected = (u8::from(decoder.bypass()?) << 1) | u8::from(decoder.bypass()?);
        let selected = [0, 26, 10, 1][usize::from(selected)];
        if selected == luma_mode {
            34
        } else {
            selected
        }
    };
    if partitioned {
        return decode_intra_nxn(
            decoder,
            state,
            planes,
            x,
            y,
            partition_modes,
            chroma_mode,
            qp,
            cb_qp_offset,
            cr_qp_offset,
            cu_qp_delta,
            sign_data_hiding,
        );
    }
    let forced = log2_size > max_tb_log2;
    if forced && max_transform_depth > 1 && log2_size - 1 > min_tb_log2 {
        return Err("HEVC nested transform split is unsupported".into());
    }
    let split = if forced {
        true
    } else if log2_size > min_tb_log2 && max_transform_depth > 0 {
        decoder.bin(&mut state.transform[usize::from(5 - log2_size)])?
    } else {
        false
    };
    if split && log2_size <= 3 {
        return Err("Four-sample intra transform partitions require chroma sharing".into());
    }
    let cb_root = decoder.bin(&mut state.chroma_cbf[0])?;
    let cr_root = decoder.bin(&mut state.chroma_cbf[0])?;
    let leaf_log = log2_size - u8::from(split);
    let leaf_size = 1usize << leaf_log;
    let mut qp_pending = cu_qp_delta && !state.qp_delta_coded;
    for part in 0..if split { 4 } else { 1 } {
        let bx = x + (part & 1) * leaf_size;
        let by = y + (part >> 1) * leaf_size;
        let cbf_cb = cb_root && (!split || decoder.bin(&mut state.chroma_cbf[1])?);
        let cbf_cr = cr_root && (!split || decoder.bin(&mut state.chroma_cbf[1])?);
        let cbf_y = decoder.bin(&mut state.luma_cbf[usize::from(!split)])?;
        if qp_pending && (cbf_y || cbf_cb || cbf_cr) {
            qp_pending = false;
            state.read_qp_delta(decoder)?;
        }
        for (plane, chroma, mode, coded, channel_qp) in [
            (&mut *planes.y, false, luma_mode, cbf_y, state.current_qp),
            (
                &mut *planes.cb,
                true,
                chroma_mode,
                cbf_cb,
                super::chroma_qp(state.current_qp + cb_qp_offset),
            ),
            (
                &mut *planes.cr,
                true,
                chroma_mode,
                cbf_cr,
                super::chroma_qp(state.current_qp + cr_qp_offset),
            ),
        ] {
            let scale = usize::from(chroma);
            let block_log = leaf_log - scale as u8;
            let block_size = 1usize << block_log;
            let stride = planes.width >> scale;
            let px = bx >> scale;
            let py = by >> scale;
            let (top_reach, left_reach) =
                state.neighbor_reach(chroma, stride, plane.len() / stride, px, py, block_size);
            intra::predict_with_availability(
                plane, stride, px, py, block_size, mode, !chroma, top_reach, left_reach,
            )?;
            if !coded {
                if !chroma {
                    state.record_luma_block(px, py, block_size, x, y, false)?;
                }
                state.mark_ready(chroma, stride, px, py, block_size);
                continue;
            }
            let scan = match (leaf_log, mode) {
                (..=3, 6..=14) => coeff::Scan::Vertical,
                (..=3, 22..=30) => coeff::Scan::Horizontal,
                _ => coeff::Scan::Diagonal,
            };
            let values = coeff::decode(
                decoder,
                &mut state.coefficients,
                block_log,
                chroma,
                channel_qp,
                scan,
                sign_data_hiding,
            )?;
            let residual: Vec<i16> = match block_log {
                2 => {
                    let block = values
                        .as_slice()
                        .try_into()
                        .map_err(|_| "Invalid HEVC 4-sample block")?;
                    (if chroma {
                        intra::inverse_transform_dct_4x4(block)
                    } else {
                        intra::inverse_transform_dst_4x4(block)
                    })
                    .to_vec()
                }
                3 => intra::inverse_transform_8x8(
                    values
                        .as_slice()
                        .try_into()
                        .map_err(|_| "Invalid HEVC 8-sample block")?,
                )
                .to_vec(),
                4 => intra::inverse_transform_16x16(
                    values
                        .as_slice()
                        .try_into()
                        .map_err(|_| "Invalid HEVC 16-sample block")?,
                )
                .to_vec(),
                5 => intra::inverse_transform_32x32(
                    values
                        .as_slice()
                        .try_into()
                        .map_err(|_| "Invalid HEVC 32-sample block")?,
                )
                .to_vec(),
                _ => return Err("HEVC transform size is unsupported".into()),
            };
            super::add_residual_block(plane, stride, px, py, block_size, &residual);
            if !chroma {
                state.record_luma_block(px, py, block_size, x, y, true)?;
            }
            state.mark_ready(chroma, stride, px, py, block_size);
        }
    }
    Ok(())
}
