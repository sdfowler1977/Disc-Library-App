pub(crate) struct PreviewPair {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub fps: (u32, u32),
    pub first: Vec<u32>,
    pub second: Vec<u32>,
    pub mismatch: bool,
    pub dimension_mismatch: bool,
    pub timing_mismatch: bool,
    pub first_dimensions: (usize, usize),
    pub second_dimensions: (usize, usize),
    pub index: usize,
    pub second_index: usize,
}

struct Inspection {
    sources: Sources,
    request: Value,
    budget: BudgetGuard,
    stamps: [(u64, std::time::SystemTime); 2],
}
thread_local! {
    static INSPECTION: std::cell::RefCell<Option<Inspection>> = const { std::cell::RefCell::new(None) };
}
pub(crate) fn clear_preview() {
    INSPECTION.with(|slot| slot.borrow_mut().take());
}
fn source_stamp(path: &Path) -> R<(u64, std::time::SystemTime)> {
    let m = std::fs::metadata(path).map_err(|e| e.to_string())?;
    Ok((m.len(), m.modified().map_err(|e| e.to_string())?))
}
pub(crate) fn preview(input: &Value, index: usize) -> R<PreviewPair> {
    let topo = active_topology();
    let budget = BudgetGuard::from_topology(&topo);
    let stamps = [
        source_stamp(&path_of(input, "source")?)?,
        source_stamp(&path_of(input, "second")?)?,
    ];
    INSPECTION.with(|slot| {
        let mut cache = slot.borrow_mut();
        if !cache.as_ref().is_some_and(|v| {
            v.request == *input
                && v.stamps == stamps
                && v.budget.mode == budget.mode
                && v.budget.ceiling_bytes == budget.ceiling_bytes
        }) {
            *cache = None;
            *cache = Some(Inspection {
                sources: Sources::open(input, &budget)?,
                request: input.clone(),
                budget,
                stamps,
            });
        }
        let sources = &cache.as_ref().unwrap().sources;
        let index = index.min(sources.count - 1);
        let meta = &sources.a.meta;
        let parallel = should_parallelize_rows(&topo, meta.width, meta.height, false);
        sources.pair(index, &budget, parallel, |a, b, second_index, work| {
            let pixels = a.rgb.len() / 3;
            // Both surfaces remain live during direct viewport sampling.
            work.check(
                (pixels as u64).saturating_mul(8),
                "comparison preview surfaces",
            )?;
            let display = |frame: &Frame| -> R<Vec<u32>> {
                let mut out = reserved_vec(pixels, "preview surface")?;
                out.resize(pixels, 0);
                rows_mut(&mut out, frame.width, parallel, |y, row| {
                    for (x, v) in row.iter_mut().enumerate() {
                        let [r, g, b, alpha] = frame.sample(y * frame.width + x);
                        let bg = if (x / 8 + y / 8) % 2 == 0 { 176 } else { 224 };
                        let matte = |v: u16| {
                            ((u64::from(v) * u64::from(alpha) / 257
                                + bg * u64::from(65535 - alpha)
                                + 32767)
                                / 65535) as u32
                        };
                        *v = 0xff00_0000 | matte(r) << 16 | matte(g) << 8 | matte(b);
                    }
                })?;
                Ok(out)
            };
            let (first_meta, second_meta) = if sources.reverse {
                (&sources.b.meta, &sources.a.meta)
            } else {
                (&sources.a.meta, &sources.b.meta)
            };
            Ok(PreviewPair {
                first: display(a)?,
                second: display(b)?,
                index,
                second_index,
                width: a.width,
                height: a.height,
                frames: sources.count,
                fps: input
                    .get("output_fps")
                    .map(parse_output_fps)
                    .transpose()?
                    .flatten()
                    .or(meta.fps)
                    .unwrap_or(STILL_VIDEO_FPS),
                mismatch: sources.mismatch,
                dimension_mismatch: sources.dimension_mismatch,
                timing_mismatch: sources.timing_mismatch,
                first_dimensions: (first_meta.width, first_meta.height),
                second_dimensions: (second_meta.width, second_meta.height),
            })
        })
    })
}
