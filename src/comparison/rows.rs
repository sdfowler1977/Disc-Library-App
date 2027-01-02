// A comparison has no concurrent decoder producer during pixel processing.
// Include the calling thread in the topology, even on a two-core machine.
thread_local! {
    static ROW_WORKERS: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
}

fn check_cancelled() -> R<()> {
    if crate::net::operation_cancelled() {
        return Err("A/B comparison cancelled".into());
    }
    Ok(())
}

fn rows_mut<T: Send>(
    output: &mut [T],
    stride: usize,
    parallel: bool,
    render: impl Fn(usize, &mut [T]) + Sync,
) -> R<()> {
    check_cancelled()?;
    let rows = output.len() / stride;
    let cores = if parallel {
        std::thread::available_parallelism().map_or(1, usize::from)
    } else {
        1
    };
    let workers = cores.min(rows).max(1);
    let band_rows = rows.div_ceil(workers).max(1);
    let token = crate::net::operation_token();
    let run = |band: usize, chunk: &mut [T]| {
        for (offset, row) in chunk.chunks_exact_mut(stride).enumerate() {
            if token
                .as_ref()
                .is_some_and(|stop| stop.load(Ordering::Relaxed))
            {
                break;
            }
            render(band * band_rows + offset, row);
        }
    };
    let mut used = 1usize;
    if workers == 1 {
        run(0, output);
    } else {
        std::thread::scope(|scope| -> R<()> {
            let mut bands = output.chunks_mut(band_rows * stride).enumerate();
            let caller = bands.next().unwrap();
            for (index, band) in bands {
                let job = &run;
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || job(index, band))
                    .map_err(|e| format!("Cannot start comparison worker: {e}"))?;
                used += 1;
            }
            run(caller.0, caller.1);
            Ok(())
        })?;
    }
    ROW_WORKERS.with(|n| n.set(used.max(n.get())));
    check_cancelled()
}

