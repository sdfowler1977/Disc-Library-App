// Metadata parsers may run on several workers or concurrent server requests.
// Reserve from one pool, including retained buffers and the working copies
// needed for decoding, rebuilding and verification. Release a streaming window
// as soon as the corresponding copy finishes.
static RESIDENT: AtomicU64 = AtomicU64::new(0);
static ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);

struct Workspace {
    cancel: Arc<AtomicBool>,
    ceiling: u64,
    retained: AtomicU64,
    refused: AtomicBool,
}

impl Drop for Workspace {
    fn drop(&mut self) {
        RESIDENT.fetch_sub(*self.retained.get_mut(), Ordering::AcqRel);
    }
}

thread_local! {
    static CURRENT: std::cell::RefCell<Option<Arc<Workspace>>> = const { std::cell::RefCell::new(None) };
}

fn in_workspace<T>(space: Option<Arc<Workspace>>, task: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<Workspace>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.replace(self.0.take());
        }
    }
    let _restore = Restore(CURRENT.replace(space));
    task()
}

fn check_cancelled() -> R<()> {
    // Some optional legacy metadata parsers probe alternative layouts with
    // Option. A failed resource reservation must never look like missing tags.
    if CURRENT.with_borrow(|ctx| {
        ctx.as_ref()
            .is_some_and(|s| s.refused.load(Ordering::Acquire))
    }) {
        Err("Metadata allocation exceeded the active memory budget".into())
    } else if CURRENT.with_borrow(|ctx| {
        ctx.as_ref()
            .is_some_and(|s| s.cancel.load(Ordering::Acquire))
    }) {
        Err("Metadata operation cancelled".into())
    } else {
        Ok(())
    }
}

struct Reservation(u64);

impl Reservation {
    fn new(bytes: u64, label: &str) -> R<Self> {
        check_cancelled()?;
        let ceiling =
            CURRENT.with_borrow(|ctx| ctx.as_ref().map_or(UNBOUNDED_CEILING, |s| s.ceiling));
        if ceiling == UNBOUNDED_CEILING {
            return Ok(Self(0));
        }
        RESIDENT.try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            used.checked_add(bytes).filter(|total| *total <= ceiling)
        }).map_err(|used| {
            CURRENT.with_borrow(|ctx| {
                if let Some(space) = ctx { space.refused.store(true, Ordering::Release); }
            });
            format!(
            "The {label} needs {bytes} bytes with {used} reserved, exceeding the active memory budget ceiling ({ceiling} bytes)"
        )})?;
        Ok(Self(bytes))
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        RESIDENT.fetch_sub(self.0, Ordering::AcqRel);
    }
}

fn retain(bytes: u64, label: &str) -> R<()> {
    let mut charge = Reservation::new(bytes, label)?;
    CURRENT.with_borrow(|ctx| {
        if let Some(space) = ctx {
            space.retained.fetch_add(charge.0, Ordering::AcqRel);
            charge.0 = 0;
        }
    });
    Ok(())
}

fn reserve_entry<T>(entries: &mut Vec<T>, label: &str) -> R<()> {
    check_cancelled()?;
    if entries.len() == entries.capacity() {
        let extra = entries.len().max(1);
        let bytes = extra
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| format!("{label} size overflow"))?;
        retain(bytes as u64, label)?;
        entries
            .try_reserve_exact(extra)
            .map_err(|_| format!("Cannot allocate {label}"))?;
    }
    Ok(())
}

struct WorkerPermits(usize);

impl WorkerPermits {
    fn acquire(requested: usize) -> R<Self> {
        let cores = memory_budget::host_cpu_cores().max(1);
        loop {
            check_cancelled()?;
            let active = ACTIVE_WORKERS.load(Ordering::Acquire);
            let count = requested.min(cores.saturating_sub(active));
            if count == 0 {
                std::thread::park_timeout(std::time::Duration::from_millis(5));
            } else if ACTIVE_WORKERS
                .compare_exchange_weak(active, active + count, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(Self(count));
            }
        }
    }
}

impl Drop for WorkerPermits {
    fn drop(&mut self) {
        ACTIVE_WORKERS.fetch_sub(self.0, Ordering::Release);
    }
}

static MODULE_LEASE_SEQ: AtomicU64 = AtomicU64::new(0);

/// On-demand per-container metadata codec module loaded through R16
/// `memory_budget::ScopedModule` and unloaded when the operation completes.
struct ContainerCodecModule {
    family: &'static str,
    crc_table: Vec<u32>,
}

fn acquire_container_module(
    container: Container,
) -> R<memory_budget::ScopedModule<ContainerCodecModule>> {
    let family = container.family();
    let seq = MODULE_LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
    let key = format!("metadata_tag_editor::{family}::{seq}");
    let table_bytes = (256 * std::mem::size_of::<u32>()) as u64;
    memory_budget::ScopedModule::acquire(key, table_bytes, 0, || {
        let mut crc_table = Vec::with_capacity(256);
        for n in 0..256u32 {
            let mut c = n;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            crc_table.push(c);
        }
        ContainerCodecModule { family, crc_table }
    })
    .map_err(|failure| {
        format!(
            "Failed to load on-demand metadata module for {family}: needs {} bytes against active memory budget ceiling ({} bytes)",
            failure.system_bytes, failure.ceiling
        )
    })
}

// These are operator, device and encoding fields. Authored artist, title,
// copyright, comment and release date are content and remain editable.
fn identity_field(name: &str) -> bool {
    let name = name.rsplit([':', '.', '/']).next().unwrap_or(name);
    let mut key = [0; 64];
    let mut len = 0;
    for byte in name.bytes().filter(u8::is_ascii_alphanumeric) {
        if len == key.len() {
            return false;
        }
        key[len] = byte.to_ascii_uppercase();
        len += 1;
    }
    matches!(
        &key[..len],
        b"ENCODER"
            | b"ENCODEDBY"
            | b"ENCODINGTOOL"
            | b"ENCODERSETTINGS"
            | b"ENCODINGSETTINGS"
            | b"ENCODINGAPPLICATION"
            | b"ENCODINGLIBRARY"
            | b"ENCODINGTIME"
            | b"ENCODEROPTIONS"
            | b"WRITINGAPP"
            | b"MUXINGAPP"
            | b"SOFTWARE"
            | b"TOOL"
            | b"VENDOR"
            | b"CREATOR"
            | b"CREATORTOOL"
            | b"ORIGINATOR"
            | b"ORIGINATORREFERENCE"
            | b"OPERATOR"
            | b"USER"
            | b"USERNAME"
            | b"USERID"
            | b"OWNER"
            | b"HOST"
            | b"HOSTNAME"
            | b"DEVICE"
            | b"SERIAL"
            | b"SERIALNUMBER"
            | b"DEVICESERIALNUMBER"
            | b"LOCATION"
            | b"GPS"
            | b"CREATIONTIME"
            | b"MODIFICATIONTIME"
            | b"DATEENCODED"
            | b"TAGGINGTIME"
            | b"ENCODEDBYURL"
            | b"PROVENANCE"
            | b"CONTENTCREDENTIALS"
            | b"SIGNATURE"
            | b"WATERMARK"
            | b"C2PA"
            | b"AUTHOR"
            | b"ENGINEER"
            | b"RECORDEDBY"
    )
}
