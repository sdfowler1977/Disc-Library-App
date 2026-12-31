use super::*;
use disc_library::media_pipeline::h264_cabac::{init_cabac_contexts, CabacEncoder, CabacSliceType};

#[derive(Default)]
pub struct Bits {
    pub bytes: Vec<u8>,
    used: u8,
}
impl Bits {
    pub fn put(&mut self, v: u32, n: usize) {
        for i in (0..n).rev() {
            if self.used == 0 {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= (((v >> i) & 1) as u8) << (7 - self.used);
            self.used = (self.used + 1) % 8;
        }
    }
    fn ue(&mut self, v: u32) {
        let n = 32 - (v + 1).leading_zeros() as usize;
        self.put(v + 1, n * 2 - 1);
    }
    fn align(&mut self, value: u32) {
        while self.used != 0 {
            self.put(value, 1);
        }
    }
    fn nal(mut self, header: u8) -> Vec<u8> {
        self.put(1, 1);
        let mut nal = vec![header];
        let mut zeros = 0;
        for b in self.bytes {
            if zeros >= 2 && b <= 3 {
                nal.push(3);
                zeros = 0;
            }
            nal.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        nal
    }
}

pub fn comb(w: usize, h: usize, i: usize, bottom: bool) -> PatternFrame {
    let y = (0..w * h)
        .map(|p| {
            let field = (p / w % 2) ^ usize::from(bottom);
            if (p % w + (2 * i + field) * 12) % 64 < 32 {
                220
            } else {
                36
            }
        })
        .collect();
    PatternFrame {
        width: w,
        height: h,
        y,
        u: vec![128; w * h / 4],
        v: vec![128; w * h / 4],
    }
}

// High profile CAVLC with transform_8x8_mode_flag and two non-reference B
// slices between anchors. Explicit zero motion vectors make both prediction
// lists independently checkable against the uncompressed anchor pictures.
pub fn cavlc_b_pictures() -> (H264Encode, Vec<Vec<u8>>) {
    let (width, height) = (320, 240);
    let mut s = Bits::default();
    s.put(100, 8);
    s.put(0, 8);
    s.put(31, 8);
    s.ue(0);
    s.ue(1);
    s.ue(0);
    s.ue(0);
    s.put(0, 2);
    s.ue(0);
    s.ue(0);
    s.ue(2);
    s.ue(2);
    s.put(0, 1);
    s.ue(19);
    s.ue(14);
    s.put(0b1100, 4);
    let sps = s.nal(0x67);
    let mut p = Bits::default();
    p.ue(0);
    p.ue(0);
    p.put(0, 2);
    p.ue(0);
    p.ue(0);
    p.ue(0);
    p.put(0, 3);
    p.ue(0);
    p.ue(0);
    p.ue(0);
    p.put(0b10010, 5);
    p.ue(0);
    let pps = p.nal(0x68);
    let mut avcc_record = vec![1, 100, 0, 31, 255, 225];
    avcc_record.extend((sps.len() as u16).to_be_bytes());
    avcc_record.extend(sps);
    avcc_record.push(1);
    avcc_record.extend((pps.len() as u16).to_be_bytes());
    avcc_record.extend(pps);
    avcc_record.extend([253, 248, 248, 0]);
    let mut video = H264Encode {
        avcc_record,
        samples: vec![],
        keyframes: vec![],
        offsets: vec![],
        width,
        height,
    };
    let mut reference = vec![Vec::new(); 20];
    let frames = pattern_frames(&PatternSpec::new(width, height, 20));
    let mut previous = 0;
    for (index, anchor) in [0usize, 3, 6, 9, 12, 15, 18, 19].into_iter().enumerate() {
        let frame = &frames[anchor];
        reference[anchor] = [&frame.y[..], &frame.u, &frame.v].concat();
        for t in std::iter::once(anchor).chain(previous + 1..anchor) {
            let inter = t != anchor;
            let mut slice = Bits::default();
            slice.ue(0);
            slice.ue(if inter { 1 } else { 2 });
            slice.ue(0);
            slice.put((index + usize::from(inter)) as u32, 4);
            if t == 0 {
                slice.ue(0);
            }
            slice.put((2 * t) as u32, 6);
            if inter {
                slice.put(0b1000, 4);
            }
            // spatial direct, default refs and lists
            else {
                slice.put(0, if t == 0 { 2 } else { 1 });
            }
            slice.ue(0);
            slice.ue(1); // qp delta, disable deblocking
            if inter {
                let bi = t == previous + 2;
                for _ in 0..300 {
                    slice.ue(0);
                    slice.ue(if bi { 3 } else { 1 });
                    slice.ue(0);
                    slice.ue(0);
                    if bi {
                        slice.ue(0);
                        slice.ue(0);
                    }
                    slice.ue(0);
                }
                reference[t] = reference[previous]
                    .iter()
                    .zip(&reference[anchor])
                    .map(|(&a, &b)| {
                        if bi {
                            (u16::from(a) + u16::from(b)).div_ceil(2) as u8
                        } else {
                            a
                        }
                    })
                    .collect();
            } else {
                for y in 0..15 {
                    for x in 0..20 {
                        slice.ue(25);
                        slice.align(0);
                        for (plane, n) in [(&frame.y, 16), (&frame.u, 8), (&frame.v, 8)] {
                            for row in y * n..(y + 1) * n {
                                let start = (row * 20 + x) * n;
                                slice.bytes.extend(&plane[start..start + n]);
                            }
                        }
                    }
                }
            }
            let nal = slice.nal(if t == 0 {
                0x65
            } else if inter {
                1
            } else {
                0x41
            });
            video.offsets.push(t as i32 - video.samples.len() as i32);
            video.keyframes.push(t == 0);
            video
                .samples
                .push([&(nal.len() as u32).to_be_bytes()[..], &nal].concat());
        }
        previous = anchor;
    }
    (video, reference)
}

pub fn progressive() -> H264Encode {
    let mut cfg = H264EncoderConfig::new(160, 120, 25, 4000);
    cfg.profile_idc = Some(66);
    cfg.use_cabac = false;
    cfg.b_frames = 0;
    encode_h264(
        &cfg,
        &(0..8).map(|i| comb(160, 120, i, false)).collect::<Vec<_>>(),
    )
}

// Frame-coded macroblock pairs in an MBAFF picture. PCM macroblocks keep
// both fields exact, including the strong displacement between scan lines.
pub fn mbaff(w: usize, h: usize, n: usize, profile: u8, cabac: bool, bottom: bool) -> H264Encode {
    let cols = w / 16;
    let rows = h.div_ceil(32);
    let mut s = Bits::default();
    s.put(profile.into(), 8);
    s.put(0, 8);
    s.put(31, 8);
    s.ue(0);
    if profile == 100 {
        s.ue(1);
        s.ue(0);
        s.ue(0);
        s.put(0, 2);
    }
    s.ue(0);
    s.ue(0);
    s.ue(0);
    s.ue(2);
    s.put(0, 1);
    s.ue(cols as u32 - 1);
    s.ue(rows as u32 - 1);
    s.put(0b0111, 4); // interlaced, MBAFF, direct inference, cropping
    s.ue(0);
    s.ue(0);
    s.ue(0);
    s.ue(((rows * 32 - h) / 4) as u32);
    s.put(1, 1);
    s.put(0, 7);
    s.put(1, 1);
    s.put(0, 1); // VUI pic_struct_present
    let sps = s.nal(0x67);
    let mut p = Bits::default();
    p.ue(0);
    p.ue(0);
    p.put(cabac.into(), 1);
    p.put(0, 1);
    p.ue(0);
    p.ue(0);
    p.ue(0);
    p.put(0, 3);
    p.ue(0);
    p.ue(0);
    p.ue(0);
    p.put(0, 3);
    let pps = p.nal(0x68);
    let mut avcc_record = vec![1, profile, 0, 31, 255, 225];
    avcc_record.extend((sps.len() as u16).to_be_bytes());
    avcc_record.extend(sps);
    avcc_record.push(1);
    avcc_record.extend((pps.len() as u16).to_be_bytes());
    avcc_record.extend(pps);
    if profile == 100 {
        avcc_record.extend([253, 248, 248, 0]);
    }
    let mut samples = vec![];
    for i in 0..n {
        let frame = comb(w, h, i, bottom);
        let mut b = Bits::default();
        b.ue(0);
        b.ue(2);
        b.ue(0);
        b.put(0, 5);
        b.ue((i % 2) as u32);
        b.put(0, 6);
        b.ue(0);
        let mut ctx = init_cabac_contexts(CabacSliceType::I, 26);
        let mut coder = CabacEncoder::new();
        if cabac {
            b.align(1);
        }
        for pair in 0..rows * cols {
            let x = pair % cols;
            let y = pair / cols;
            for half in 0..2 {
                if cabac {
                    if half == 0 {
                        coder.encode_decision(&mut ctx[70], 0);
                    }
                    let inc = usize::from(x != 0) + usize::from(y + half != 0);
                    coder.encode_decision(&mut ctx[3 + inc], 1);
                    coder.encode_terminate(1);
                    b.bytes.extend(coder.into_bytes());
                    coder = CabacEncoder::new();
                } else {
                    if half == 0 {
                        b.put(0, 1);
                    }
                    b.ue(25);
                    b.align(0);
                }
                for dy in 0..16 {
                    let pos = ((y * 2 + half) * 16 + dy).min(h - 1) * w + x * 16;
                    b.bytes.extend(&frame.y[pos..pos + 16]);
                }
                b.bytes.extend([128; 128]);
            }
            if cabac {
                coder.encode_terminate(u8::from(pair + 1 == rows * cols));
            }
        }
        if cabac {
            b.bytes.extend(coder.into_bytes());
        }
        let sei = [6, 1, 1, if bottom { 0x42 } else { 0x32 }, 128];
        let mut sample = 5u32.to_be_bytes().to_vec();
        sample.extend(sei);
        let slice = b.nal(0x65);
        sample.extend((slice.len() as u32).to_be_bytes());
        sample.extend(slice);
        samples.push(sample);
    }
    H264Encode {
        avcc_record,
        samples,
        keyframes: vec![true; n],
        offsets: vec![0; n],
        width: w,
        height: h,
    }
}
