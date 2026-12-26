//! Self-supervised, regularized luma restoration on a decoded movie.
//! Learn a 3x3 residual filter for each edge class from blurred/clear
//! pairs. Limit gains and individual pixel corrections to control ringing.
#[derive(Default)]
pub struct Filter {
    frame: usize,
    coeff: [[i32; 4]; 5],
    src: Vec<u8>,
}
fn features(p: &[u8], i: usize, w: usize) -> [i32; 4] {
    let mid = 2 * p[i] as i32;
    let f = |n: usize| mid - p[i - n] as i32 - p[i + n] as i32;
    [f(1), f(w), f(w + 1), f(w - 1)]
}
fn class(v: [i32; 4]) -> usize {
    let mut best = 8;
    let mut c = 4;
    for j in 0..4 {
        if v[j].abs() > best {
            best = v[j].abs();
            c = j
        }
    }
    c
}
impl Filter {
    fn learn(&mut self, w: usize, h: usize) {
        let src = &self.src;
        let mut b = src.to_vec();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                b[i] = ((4 * src[i] as u32
                    + src[i - 1] as u32
                    + src[i + 1] as u32
                    + src[i - w] as u32
                    + src[i + w] as u32
                    + 4)
                    / 8) as u8;
            }
        }
        let mut a = [[[0f64; 5]; 4]; 5];
        for y in (2..h - 2).step_by(3) {
            for x in (2..w - 2).step_by(3) {
                let i = y * w + x;
                let f = features(&b, i, w);
                let m = &mut a[class(f)];
                let target = src[i] as f64 - b[i] as f64;
                for j in 0..4 {
                    for k in 0..4 {
                        m[j][k] += f[j] as f64 * f[k] as f64
                    }
                    m[j][4] += f[j] as f64 * target;
                }
            }
        }
        for (idx, m) in a.iter_mut().enumerate() {
            for i in 0..4 {
                m[i][i] += 20000.0;
            }
            for i in 0..4 {
                let den = m[i][i];
                for j in i..5 {
                    m[i][j] /= den
                }
                for k in 0..4 {
                    if k != i {
                        let f = m[k][i];
                        for j in i..5 {
                            m[k][j] -= m[i][j] * f;
                        }
                    }
                }
            }
            for i in 0..4 {
                let f = (m[i][4].clamp(-0.08, 0.22) * 140.0).round() as i32;
                self.coeff[idx][i] = if self.frame == 0 {
                    f
                } else {
                    (3 * self.coeff[idx][i] + f) / 4
                };
            }
        }
    }
    fn process_row(s: &[u8], out_row: &mut [u8], w: usize, y: usize, coeff: &[[i32; 4]; 5]) {
        let base = y * w;
        for x in 1..w - 1 {
            let i = base + x;
            let v = features(s, i, w);
            if v[0].abs() + v[1].abs() < 6 {
                continue;
            }
            let c = coeff[class(v)];
            let change = (c[0] * v[0] + c[1] * v[1] + c[2] * v[2] + c[3] * v[3]) / 256;
            if (16..=235).contains(&s[i]) {
                out_row[x] = (s[i] as i32 + change.clamp(-6, 6)).clamp(16, 235) as u8
            }
        }
    }

    /// Restore a luma plane in place, parallel across row bands.
    ///
    /// The packed picture path above is kept for callers that hand over a
    /// full colour frame; the pipeline only carries luma through the filter
    /// and does not pay to assemble the chroma behind it.
    pub fn process_plane(&mut self, p: &mut [u8], w: usize, h: usize) -> Result<(), String> {
        if w < 8 || h < 8 || p.len() < w * h {
            return Err("Unsupported frame layout for detail filter".into());
        }
        self.src.resize(w * h, 0);
        self.src.copy_from_slice(&p[..w * h]);
        if self.frame % 48 == 0 || self.frame == 5 {
            self.learn(w, h)
        }
        self.frame += 1;
        let s = &self.src[..w * h];
        let coeff = self.coeff;
        if h <= 16 || w <= 16 {
            for y in 1..h - 1 {
                let base = y * w;
                Self::process_row(s, &mut p[base..base + w], w, y, &coeff);
            }
        } else {
            use crate::media_pipeline::compute::{parallel_for, SyncPtr};
            let out = SyncPtr(p.as_mut_ptr());
            let chunk = 8usize;
            let rows = h - 2;
            let tasks = (rows + chunk - 1) / chunk;
            parallel_for(tasks, move |task| {
                let y0 = 1 + task * chunk;
                let y1 = (y0 + chunk).min(h - 1);
                for y in y0..y1 {
                    let row = unsafe { std::slice::from_raw_parts_mut(out.offset(y * w), w) };
                    Self::process_row(s, row, w, y, &coeff);
                }
            });
        }
        Ok(())
    }

    pub fn process(&mut self, p: &mut [u8], w: usize, h: usize) -> Result<(), String> {
        if w < 8 || h < 8 || p.len() < w * h * 3 / 2 {
            return Err("Unsupported frame layout for detail filter".into());
        }
        self.src.resize(w * h, 0);
        self.src.copy_from_slice(&p[..w * h]);
        if self.frame % 48 == 0 || self.frame == 5 {
            self.learn(w, h)
        }
        self.frame += 1;
        let s = &self.src;
        let coeff = self.coeff;
        for y in 1..h - 1 {
            let base = y * w;
            Self::process_row(s, &mut p[base..base + w], w, y, &coeff);
        }
        Ok(())
    }
}
