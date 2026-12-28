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

#[cfg(test)]
mod row_tests {
    use super::*;

    #[test]
    fn row_work_uses_the_caller_and_a_second_core_when_available() {
        let caller = std::thread::current().id();
        let mut owners = [caller; 128];
        rows_mut(&mut owners, 1, true, |_, row| {
            row[0] = std::thread::current().id()
        })
        .unwrap();
        assert_eq!(owners[0], caller);
        if std::thread::available_parallelism().unwrap().get() > 1 {
            assert!(owners.iter().any(|owner| *owner != caller));
        }
    }

    #[test]
    fn cancellation_during_rows_does_not_poison_the_next_operation() {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut data = [0; 128];
        let result = crate::net::with_operation_token(&stop, || {
            rows_mut(&mut data, 1, false, |_, row| {
                row[0] = 1;
                stop.store(true, Ordering::Relaxed);
            })
        });
        assert!(result.unwrap_err().contains("cancelled"));
        assert_eq!(data.iter().sum::<i32>(), 1);
        rows_mut(&mut data, 1, true, |_, row| row[0] = 2).unwrap();
        assert_eq!(data, [2; 128]);
    }
}
