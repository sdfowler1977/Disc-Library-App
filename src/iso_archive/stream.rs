//! Reading a disc stream in chunks, on more than one core when the machine
//! has more than one.
//!
//! A disc is read far more slowly than it is hashed, so the reads of the
//! chunks are spread over the cores of the machine while the results are
//! assembled in the order of the disc. Every worker owns one slot and takes
//! the chunks of that slot in turn, and every slot holds one chunk at a time,
//! so the memory a run uses stays bounded no matter how long the disc is.

use std::path::Path;
use std::sync::mpsc;

use super::layout::SectorLayout;
use super::source::{ReadPolicy, SectorSource};

/// One chunk of a disc stream.
pub struct Chunk {
    /// The number of the chunk in the stream.
    pub index: u64,
    /// The first sector address the chunk covers.
    pub first_lba: u64,
    /// The number of sectors the chunk covers.
    pub sectors: u64,
    /// The bytes of the chunk.
    pub data: Vec<u8>,
    /// Whether the chunk was read whole.
    pub readable: bool,
    /// Why the chunk could not be read whole.
    pub error: Option<String>,
}

/// How a stream is cut into chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkPlan {
    /// The number of sectors in the stream.
    pub sector_count: u64,
    /// The number of sectors in one chunk.
    pub chunk_sectors: u64,
}

impl ChunkPlan {
    /// The number of chunks the stream is cut into.
    pub fn chunk_count(&self) -> u64 {
        if self.chunk_sectors == 0 {
            0
        } else {
            self.sector_count.div_ceil(self.chunk_sectors)
        }
    }
}

/// The number of cores a run uses when the caller names none.
///
/// The run uses every core the machine has, because the work of a disc
/// archive is independent from chunk to chunk and the disc itself is the
/// slow part.
pub fn default_workers() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

/// Read a stream chunk by chunk and hand every chunk to `on_chunk`.
///
/// The chunks arrive in the order of the disc. A chunk that could not be read
/// whole is handed over with `readable` set to false, and the caller decides
/// what to do with it, so the fill policy stays in one place.
pub fn for_each_chunk<F>(
    source_path: &Path,
    layout: SectorLayout,
    plan: ChunkPlan,
    policy: &ReadPolicy,
    workers: usize,
    mut on_chunk: F,
) -> Result<(), String>
where
    F: FnMut(Chunk) -> Result<(), String>,
{
    if plan.sector_count == 0 {
        return Ok(());
    }
    let workers = workers.max(1);
    let chunk_sectors = plan.chunk_sectors.max(1);
    let chunk_count = plan.chunk_count();
    let sector_size = layout.sector_size();
    if workers == 1 {
        let mut source = SectorSource::open(source_path, Some(layout))?;
        for index in 0..chunk_count {
            let first_lba = index * chunk_sectors;
            let sectors = chunk_sectors.min(plan.sector_count - first_lba);
            let mut data = vec![0u8; sectors as usize * sector_size];
            let (readable, error) = match source.read(first_lba, sectors, &mut data, policy) {
                Ok(()) => (true, None),
                Err(reason) => (false, Some(reason)),
            };
            let chunk = Chunk {
                index,
                first_lba,
                sectors,
                data,
                readable,
                error,
            };
            on_chunk(chunk)?;
        }
        return Ok(());
    }
    let mut senders = Vec::with_capacity(workers);
    let mut receivers = Vec::with_capacity(workers);
    for _ in 0..workers {
        let (sender, receiver) = mpsc::sync_channel::<Chunk>(1);
        senders.push(sender);
        receivers.push(receiver);
    }
    std::thread::scope(|scope| {
        for slot in 0..workers {
            let sender = senders[slot].clone();
            let path = source_path.to_path_buf();
            scope.spawn(move || {
                let mut source = match SectorSource::open(&path, Some(layout)) {
                    Ok(source) => source,
                    Err(reason) => {
                        let _ = sender.send(Chunk {
                            index: slot as u64,
                            first_lba: slot as u64 * chunk_sectors,
                            sectors: 0,
                            data: Vec::new(),
                            readable: false,
                            error: Some(reason),
                        });
                        return;
                    }
                };
                let mut index = slot as u64;
                while index < chunk_count {
                    let first_lba = index * chunk_sectors;
                    let sectors = chunk_sectors.min(plan.sector_count - first_lba);
                    let mut data = vec![0u8; sectors as usize * sector_size];
                    let (readable, error) =
                        match source.read(first_lba, sectors, &mut data, policy) {
                            Ok(()) => (true, None),
                            Err(reason) => (false, Some(reason)),
                        };
                    let chunk = Chunk {
                        index,
                        first_lba,
                        sectors,
                        data,
                        readable,
                        error,
                    };
                    if sender.send(chunk).is_err() {
                        return;
                    }
                    index += workers as u64;
                }
            });
        }
        for index in 0..chunk_count {
            let slot = (index % workers as u64) as usize;
            let Ok(chunk) = receivers[slot].recv() else {
                return Err("The worker that reads the disc stopped early".to_owned());
            };
            on_chunk(chunk)?;
        }
        Ok(())
    })
}
