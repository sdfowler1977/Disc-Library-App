use std::io::SeekFrom;

#[derive(Debug, Clone)]
struct Frame {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
    // Display quantization is independent of the samples used for measurement.
    precise: Option<Vec<[u16; 4]>>,
}
impl Frame {
    fn new(width: usize, height: usize, rgb: Vec<u8>) -> Self {
        Self {
            width,
            height,
            rgb,
            precise: None,
        }
    }
    fn sample(&self, i: usize) -> [u16; 4] {
        if let Some(samples) = &self.precise {
            return samples[i];
        }
        let p = &self.rgb[i * 3..];
        [
            p[0] as u16 * 257,
            p[1] as u16 * 257,
            p[2] as u16 * 257,
            u16::MAX,
        ]
    }
    fn resident(&self) -> u64 {
        self.rgb.capacity() as u64 + self.precise.as_ref().map_or(0, |v| v.capacity() as u64 * 8)
    }
}

#[derive(Clone)]
struct InputMeta {
    path: PathBuf,
    width: usize,
    height: usize,
    frames: usize,
    fps: Option<(u32, u32)>,
    presentation_end_ns: Option<u64>,
}
impl InputMeta {
    fn rgb_len(&self) -> R<usize> {
        self.width
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(3))
            .filter(|&n| n > 0)
            .ok_or_else(|| "Invalid picture size".into())
    }
    fn precise_bytes(&self) -> R<usize> {
        self.width
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(8))
            .filter(|&n| n > 0)
            .ok_or_else(|| "Invalid precise picture size".into())
    }
    fn frame_time(&self, index: usize) -> R<u64> {
        let (n, d) = self.fps.unwrap_or(STILL_VIDEO_FPS);
        if n == 0 || d == 0 {
            return Err("Invalid source cadence".into());
        }
        u64::try_from(index as u128 * d as u128 * 1_000_000_000u128 / n as u128)
            .map_err(|_| "Picture time overflows".into())
    }
}

enum Pictures {
    Still(Frame),
    // Each record contains an eight-byte presentation time followed by one
    // tightly packed RGB plane and (when `precise` is true) a 16-bit RGBA plane.
    // A seek doesn't need an in-memory frame index.
    Video {
        file: std::fs::File,
        _guard: TempFileGuard,
        precise: bool,
    },
}
struct LoadedInput {
    meta: InputMeta,
    pictures: Pictures,
}

impl LoadedInput {
    fn video(path: &Path, width: usize, height: usize, fps: (u32, u32)) -> R<Self> {
        Self::video_with_precision(path, width, height, fps, false)
    }
    fn video_precise(path: &Path, width: usize, height: usize, fps: (u32, u32)) -> R<Self> {
        Self::video_with_precision(path, width, height, fps, true)
    }
    fn video_with_precision(
        path: &Path,
        width: usize,
        height: usize,
        fps: (u32, u32),
        precise: bool,
    ) -> R<Self> {
        let meta = InputMeta {
            path: path.to_owned(),
            width,
            height,
            frames: 0,
            fps: Some(fps),
            presentation_end_ns: None,
        };
        meta.rgb_len()?;
        if precise {
            meta.precise_bytes()?;
        }
        meta.frame_time(1)?;
        let (guard, file) = reserve_temp_sibling(&std::env::temp_dir().join("pictures"))?;
        Ok(Self {
            meta,
            pictures: Pictures::Video {
                file,
                _guard: guard,
                precise,
            },
        })
    }
    fn push_picture(&mut self, rgb: &[u8], budget: &BudgetGuard) -> R<()> {
        self.push_timed_picture(rgb, self.meta.frame_time(self.meta.frames)?, budget)
    }
    fn push_picture_precise(
        &mut self,
        rgb: &[u8],
        rgba16: &[[u16; 4]],
        budget: &BudgetGuard,
    ) -> R<()> {
        self.push_timed_picture_precise(
            rgb,
            rgba16,
            self.meta.frame_time(self.meta.frames)?,
            budget,
        )
    }
    fn push_timed_picture(&mut self, rgb: &[u8], time_ns: u64, _budget: &BudgetGuard) -> R<()> {
        check_cancelled()?;
        if rgb.len() != self.meta.rgb_len()? {
            return Err("Decoded picture size mismatch".into());
        }
        let Pictures::Video { file, precise, .. } = &mut self.pictures else {
            return Err("Expected a clip".into());
        };
        if *precise {
            return Err("Precise video clip requires 16-bit samples".into());
        }
        file.write_all(&time_ns.to_le_bytes())
            .and_then(|_| file.write_all(rgb))
            .map_err(|e| format!("Cannot stage comparison picture: {e}"))?;
        self.meta.frames = self
            .meta
            .frames
            .checked_add(1)
            .ok_or("Picture count overflow")?;
        Ok(())
    }
    fn push_timed_picture_precise(
        &mut self,
        rgb: &[u8],
        rgba16: &[[u16; 4]],
        time_ns: u64,
        _budget: &BudgetGuard,
    ) -> R<()> {
        check_cancelled()?;
        let expected_px = self
            .meta
            .width
            .checked_mul(self.meta.height)
            .ok_or("Picture pixel count overflow")?;
        if rgb.len() != self.meta.rgb_len()? || rgba16.len() != expected_px {
            return Err("Decoded precise picture size mismatch".into());
        }
        let Pictures::Video { file, precise, .. } = &mut self.pictures else {
            return Err("Expected a clip".into());
        };
        if !*precise {
            return Err("Standard 8-bit video clip cannot store precise plane".into());
        }
        let mut raw = Vec::with_capacity(expected_px * 8);
        for &[r, g, b, a] in rgba16 {
            raw.extend_from_slice(&r.to_le_bytes());
            raw.extend_from_slice(&g.to_le_bytes());
            raw.extend_from_slice(&b.to_le_bytes());
            raw.extend_from_slice(&a.to_le_bytes());
        }
        file.write_all(&time_ns.to_le_bytes())
            .and_then(|_| file.write_all(rgb))
            .and_then(|_| file.write_all(&raw))
            .map_err(|e| format!("Cannot stage precise comparison picture: {e}"))?;
        self.meta.frames = self
            .meta
            .frames
            .checked_add(1)
            .ok_or("Picture count overflow")?;
        Ok(())
    }
    fn order_pictures(&mut self, order: &[(u64, usize)], budget: &BudgetGuard) -> R<()> {
        if order.len() != self.meta.frames {
            return Err("Picture order length mismatch".into());
        }
        let is_precise = matches!(self.pictures, Pictures::Video { precise: true, .. });
        let mut sorted = Self::video_with_precision(
            &self.meta.path,
            self.meta.width,
            self.meta.height,
            self.meta.fps.unwrap_or(STILL_VIDEO_FPS),
            is_precise,
        )?;
        let mut last = 0;
        for &(time, index) in order {
            if time < last {
                return Err("Invalid presentation order".into());
            }
            let frame = self.picture(index, budget)?;
            if let Some(exact) = &frame.precise {
                sorted.push_timed_picture_precise(&frame.rgb, exact, time, budget)?;
            } else {
                sorted.push_timed_picture(&frame.rgb, time, budget)?;
            }
            last = time;
        }
        *self = sorted;
        Ok(())
    }
    fn normalize_presentation_order(&mut self, budget: &BudgetGuard) -> R<()> {
        let mut last = 0;
        for i in 0..self.meta.frames {
            check_cancelled()?;
            let stamp = self.time(i)?;
            if stamp < last {
                let n = self.meta.frames;
                let bytes = n
                    .checked_mul(size_of::<(u64, usize)>())
                    .ok_or("Picture order overflow")?;
                let live = budget.with_reserved(bytes as u64, "presentation order index")?;
                let mut order = reserved_vec(n, "presentation order")?;
                for j in 0..n {
                    check_cancelled()?;
                    order.push((self.time(j)?, j));
                }
                order.sort_unstable();
                return self.order_pictures(&order, &live);
            }
            last = stamp;
        }
        Ok(())
    }
    fn resident(&self) -> u64 {
        match &self.pictures {
            Pictures::Still(frame) => frame.resident(),
            Pictures::Video { .. } => 0,
        }
    }
    fn offset(&self, index: usize) -> R<u64> {
        if index >= self.meta.frames {
            return Err("Picture index outside the source".into());
        }
        let extra = match self.pictures {
            Pictures::Video { precise: true, .. } => self.meta.precise_bytes()? as u64,
            _ => 0,
        };
        (self.meta.rgb_len()? as u64)
            .checked_add(8)
            .and_then(|n| n.checked_add(extra))
            .and_then(|stride| stride.checked_mul(index as u64))
            .ok_or_else(|| "Picture offset overflow".into())
    }
    fn time(&self, index: usize) -> R<u64> {
        let Pictures::Video { file, .. } = &self.pictures else {
            return Ok(0);
        };
        let mut stamp = [0u8; 8];
        let mut stream = file;
        stream
            .seek(SeekFrom::Start(self.offset(index)?))
            .and_then(|_| stream.read_exact(&mut stamp))
            .map_err(|e| e.to_string())?;
        Ok(u64::from_le_bytes(stamp))
    }
    fn picture(&self, index: usize, budget: &BudgetGuard) -> R<Cow<'_, Frame>> {
        check_cancelled()?;
        let offset = self.offset(index)?;
        match &self.pictures {
            Pictures::Still(frame) => Ok(Cow::Borrowed(frame)),
            Pictures::Video { file, precise, .. } => {
                let mut rgb = budget.alloc_zeroed(self.meta.rgb_len()?, "video picture")?;
                let mut stream = file;
                stream
                    .seek(SeekFrom::Start(offset + 8))
                    .and_then(|_| stream.read_exact(&mut rgb))
                    .map_err(|e| format!("Cannot read comparison picture: {e}"))?;
                let mut frame = Frame::new(self.meta.width, self.meta.height, rgb);
                if *precise {
                    let pbytes = self.meta.precise_bytes()?;
                    let pbudget = budget.with_reserved(frame.rgb.capacity() as u64, "video RGB")?;
                    let mut raw = pbudget.alloc_zeroed(pbytes, "precise video picture bytes")?;
                    stream
                        .read_exact(&mut raw)
                        .map_err(|e| format!("Cannot read precise comparison picture: {e}"))?;
                    let pixels = self.meta.width * self.meta.height;
                    let mut exact = reserved_vec(pixels, "precise video picture")?;
                    for chunk in raw.chunks_exact(8) {
                        exact.push([
                            u16::from_le_bytes([chunk[0], chunk[1]]),
                            u16::from_le_bytes([chunk[2], chunk[3]]),
                            u16::from_le_bytes([chunk[4], chunk[5]]),
                            u16::from_le_bytes([chunk[6], chunk[7]]),
                        ]);
                    }
                    frame.precise = Some(exact);
                }
                Ok(Cow::Owned(frame))
            }
        }
    }
    // Upper bound in presentation order, including repeated timestamps.
    fn through(&self, stamp: u64) -> R<usize> {
        let (mut lo, mut hi) = (0, self.meta.frames);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.time(mid)? <= stamp {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(lo)
    }
    fn end(&self) -> R<u64> {
        if let Some(end) = self.meta.presentation_end_ns {
            return Ok(end);
        }
        self.time(self.meta.frames - 1)?
            .checked_add(self.meta.frame_time(1)?)
            .ok_or_else(|| "Picture duration overflow".into())
    }
}

struct Sources {
    a: LoadedInput,
    b: LoadedInput,
    reverse: bool,
    timed: bool,
    count: usize,
    mismatch: bool,
}
impl Sources {
    fn open(input: &Value, budget: &BudgetGuard) -> R<Self> {
        let mut a_path = path_of(input, "source")?;
        let mut b_path = path_of(input, "second")?;
        reject_parent_dir(&a_path, "source")?;
        reject_parent_dir(&b_path, "second")?;
        let reverse = match input
            .get("reference")
            .and_then(Value::as_str)
            .unwrap_or("first")
        {
            "first" => false,
            "second" => true,
            _ => return Err("Invalid comparison reference".into()),
        };
        let timed = match input
            .get("alignment")
            .and_then(Value::as_str)
            .unwrap_or("frame")
        {
            "frame" => false,
            "time" => true,
            _ => return Err("Invalid comparison alignment".into()),
        };
        if reverse {
            std::mem::swap(&mut a_path, &mut b_path);
        }
        let a = load_input(&a_path, budget)?;
        let b = load_input(
            &b_path,
            &budget.with_reserved(a.resident(), "first comparison input")?,
        )?;
        if a.meta.frames == 0 || b.meta.frames == 0 {
            return Err("No common decodable pictures".into());
        }
        let timed = timed && a.meta.fps.is_some() && b.meta.fps.is_some();
        let count = if timed {
            let duration = b.end()?.saturating_sub(b.time(0)?);
            a.through(a.time(0)?.saturating_add(duration.saturating_sub(1)))?
        } else {
            a.meta.frames.min(b.meta.frames)
        };
        if count == 0 {
            return Err("No common presentation time".into());
        }
        let mismatch = a.meta.frames != b.meta.frames
            || match (a.meta.fps, b.meta.fps) {
                (Some((x, y)), Some((u, v))) => {
                    u64::from(x) * u64::from(v) != u64::from(u) * u64::from(y)
                        || a.end()?.saturating_sub(a.time(0)?)
                            != b.end()?.saturating_sub(b.time(0)?)
                }
                (None, None) => false,
                _ => true,
            };
        Ok(Self {
            a,
            b,
            reverse,
            timed,
            count,
            mismatch,
        })
    }
    fn paired_index(&self, index: usize) -> R<usize> {
        if !self.timed {
            return Ok(index);
        }
        let elapsed = self.a.time(index)?.saturating_sub(self.a.time(0)?);
        Ok(self
            .b
            .through(self.b.time(0)?.saturating_add(elapsed))?
            .saturating_sub(1))
    }
    fn reference_interval(&self, index: usize) -> R<(u64, u64)> {
        let origin = self.a.time(0)?;
        let start = self.a.time(index)?.saturating_sub(origin);
        let mut end = if index + 1 < self.a.meta.frames {
            self.a.time(index + 1)?
        } else {
            self.a.end()?
        }
        .saturating_sub(origin);
        if self.timed {
            end = end.min(self.b.end()?.saturating_sub(self.b.time(0)?));
        }
        Ok((start, end.saturating_sub(start)))
    }
    fn pair<T>(
        &self,
        index: usize,
        budget: &BudgetGuard,
        parallel: bool,
        run: impl FnOnce(&Frame, &Frame, usize, &BudgetGuard) -> R<T>,
    ) -> R<T> {
        let second_index = self.paired_index(index)?;
        let work = budget.with_reserved(
            self.a.resident() + self.b.resident(),
            "resident comparison inputs",
        )?;
        let a = self.a.picture(index, &work)?;
        let work = work.with_reserved(a.resident() - self.a.resident(), "first video frame")?;
        let b = self.b.picture(second_index, &work)?;
        let work = work.with_reserved(b.resident() - self.b.resident(), "second video frame")?;
        if (a.width, a.height) != (b.width, b.height) {
            let aligned = scale_frame(&b, a.width, a.height, &work, parallel)?;
            run(
                &a,
                &aligned,
                second_index,
                &work.with_reserved(aligned.resident(), "aligned frame")?,
            )
        } else {
            run(&a, &b, second_index, &work)
        }
    }
}

#[cfg(test)]
mod alignment_tests {
    use super::*;
    #[test]
    fn time_uses_the_displayed_picture_with_independent_clock_origins() {
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 128);
        let clip = |times: &[u64]| {
            let mut input = LoadedInput::video(Path::new("video"), 1, 1, (25, 1)).unwrap();
            for (i, &t) in times.iter().enumerate() {
                input.push_timed_picture(&[i as u8; 3], t, &budget).unwrap();
            }
            input
        };
        let mut disordered = clip(&[130, 110, 100, 120]);
        let tight = BudgetGuard::with_ceiling(ResourceMode::Standard, 32);
        assert!(disordered
            .normalize_presentation_order(&tight)
            .unwrap_err()
            .contains("presentation order index"));
        disordered.normalize_presentation_order(&budget).unwrap();
        assert_eq!(disordered.time(0).unwrap(), 100);
        assert_eq!(disordered.picture(0, &budget).unwrap().rgb[0], 2);
        let mut sources = Sources {
            a: clip(&[100, 110, 120, 130]),
            b: clip(&[700, 725, 760, 770]),
            reverse: false,
            timed: true,
            count: 4,
            mismatch: true,
        };
        for (i, expected) in [0, 0, 0, 1].into_iter().enumerate() {
            sources
                .pair(i, &budget, false, |a, b, pair, _| {
                    assert_eq!(a.rgb[0] as usize, i);
                    assert_eq!(b.rgb[0] as usize, expected);
                    assert_eq!(pair, expected);
                    Ok(())
                })
                .unwrap();
        }
        sources.timed = false;
        assert_eq!(sources.paired_index(3).unwrap(), 3);
    }
}
