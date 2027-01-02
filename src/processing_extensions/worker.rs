//! Running every extension in its own worker process.
//!
//! The product never calls an extension directly. Each extension gets a
//! bounded pool of isolated worker processes that load it, and the product
//! talks to each worker over a length-prefixed pipe protocol. Workers stay
//! open across streaming batches and chunks so large media runs without
//! respawning processes per chunk. An extension that panics, hangs, refuses a
//! frame, or returns the wrong number of bytes terminates only its own worker
//! process: recording and preview keep running on the untouched input, and the
//! run reports what was applied or bypassed.

use super::abi::{
    DiscExtensionAudio, DiscExtensionFrame, DiscExtensionParameter, ExtensionTable,
    PARAMETER_FLOAT, PARAMETER_INTEGER, PIXEL_FORMAT_RGBA8, SAMPLE_FORMAT_FLOAT32, STATUS_OK,
    STATUS_UNSUPPORTED,
};
use super::{builtin, library, InstalledExtension, ParameterKind, Payload};
use crate::memory_budget::HostMemoryLease;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{BufReader, Read, Write};
use std::ops::Range;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// The argument the product re-invokes itself with to host one extension.
pub const WORKER_FLAG: &str = "--extension-worker";

/// The largest single message the protocol accepts, so a corrupt length
/// cannot make a reader allocate without bound.
pub const MAX_MESSAGE: usize = 512 * 1024 * 1024;

/// Conservative per-worker process and pipe scratch accounting in bytes
/// (matching `conversion_resources::WORKSPACE`).
pub const WORKER_OVERHEAD_BYTES: u64 = 512 << 10;

/// Maximum time the host waits for worker processes to exit after sending
/// `shutdown`, so a hang inside an extension's `close` callback cannot block
/// the host indefinitely.
const SHUTDOWN_DEADLINE_CAP: Duration = Duration::from_secs(2);

/// What went wrong with one extension during a run.
#[derive(Clone, Debug)]
pub struct WorkerFault {
    pub message: String,
    pub unsupported: bool,
}

impl WorkerFault {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            unsupported: false,
        }
    }

    fn unsupported(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            unsupported: true,
        }
    }
}

/// Summary of one extension after streaming all batches or chunks.
#[derive(Clone, Debug)]
pub struct PoolSummary {
    pub workers: usize,
    pub applied: usize,
    pub bypassed: usize,
    pub fault: Option<String>,
    pub unsupported: bool,
    pub abi_table_size: Option<usize>,
}

/// Writes one protocol message: a four-byte little-endian length, the JSON
/// header, a newline, and the binary payload the header describes.
fn write_message(out: &mut impl Write, mut header: Value, blob: &[u8]) -> std::io::Result<()> {
    if !blob.is_empty() {
        header["blob"] = json!(blob.len());
    }
    let mut encoded = header.to_string().into_bytes();
    encoded.push(b'\n');
    let total = encoded.len() + blob.len();
    let length = u32::try_from(total).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "Message is too large")
    })?;
    out.write_all(&length.to_le_bytes())?;
    out.write_all(&encoded)?;
    out.write_all(blob)?;
    out.flush()
}

/// Reads one protocol message written by [`write_message`].
fn read_message(input: &mut impl Read) -> std::io::Result<(Value, Vec<u8>)> {
    let mut length = [0u8; 4];
    input.read_exact(&mut length)?;
    let total = u32::from_le_bytes(length) as usize;
    if total == 0 || total > MAX_MESSAGE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "The worker sent a message of an unusable length",
        ));
    }
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(total).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            "Could not allocate worker message buffer",
        )
    })?;
    buffer.resize(total, 0);
    input.read_exact(&mut buffer)?;
    let split = buffer
        .iter()
        .position(|byte| *byte == b'\n')
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "The worker sent no header")
        })?;
    let header: Value = serde_json::from_slice(&buffer[..split])
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string()))?;
    let described = header.get("blob").and_then(Value::as_u64).unwrap_or(0) as usize;
    let payload = &buffer[split + 1..];
    if payload.len() != described {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "The worker sent fewer bytes than its header described",
        ));
    }
    Ok((header, payload.to_vec()))
}

/// One isolated worker process hosting one extension.
pub struct ExtensionWorker {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    inbox: Option<mpsc::Receiver<std::io::Result<(Value, Vec<u8>)>>>,
}

impl ExtensionWorker {
    /// Starts a worker process for the extension named `id`.
    pub fn spawn(id: &str) -> Result<Self, WorkerFault> {
        let executable = std::env::current_exe()
            .map_err(|error| WorkerFault::new(format!("Locate the product binary: {error}")))?;
        let mut command = Command::new(executable);
        command
            .arg(WORKER_FLAG)
            .arg(id)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // A worker is a pipe-bound helper, so it must not raise a console.
            command.creation_flags(0x0800_0000);
        }
        let mut child = command
            .spawn()
            .map_err(|error| WorkerFault::new(format!("Start the extension worker: {error}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| WorkerFault::new("The extension worker has no input pipe"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| WorkerFault::new("The extension worker has no output pipe"))?;
        let (sender, inbox) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                match read_message(&mut reader) {
                    Ok(message) => {
                        if sender.send(Ok(message)).is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        let _ = sender.send(Err(error));
                        break;
                    }
                }
            }
        });
        Ok(Self {
            child: Some(child),
            stdin: Some(stdin),
            inbox: Some(inbox),
        })
    }

    /// Sends one request and waits for the reply the worker writes.
    fn call(
        &mut self,
        header: Value,
        blob: &[u8],
        timeout: Duration,
    ) -> Result<(Value, Vec<u8>), WorkerFault> {
        {
            let stdin = self
                .stdin
                .as_mut()
                .ok_or_else(|| WorkerFault::new("The extension worker is gone"))?;
            write_message(stdin, header, blob).map_err(|error| {
                WorkerFault::new(format!("The extension worker stopped reading: {error}"))
            })?;
        }
        let inbox = self
            .inbox
            .as_mut()
            .ok_or_else(|| WorkerFault::new("The extension worker is gone"))?;
        match inbox.recv_timeout(timeout) {
            Ok(Ok(message)) => Ok(message),
            Ok(Err(error)) => Err(WorkerFault::new(format!(
                "The extension worker closed its output pipe: {error}"
            ))),
            Err(mpsc::RecvTimeoutError::Timeout) => Err(WorkerFault::new(format!(
                "The extension worker exceeded the {} ms budget",
                timeout.as_millis()
            ))),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err(WorkerFault::new("The extension worker exited"))
            }
        }
    }

    /// Signals the worker to close cleanly and returns the child handle so a
    /// pool can reap multiple workers under a single shared deadline.
    fn request_shutdown(&mut self) -> Option<Child> {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = write_message(&mut stdin, json!({"command":"shutdown"}), &[]);
        }
        self.inbox = None;
        self.child.take()
    }

    /// Stops the worker without waiting for it to finish.
    fn kill(&mut self) {
        self.stdin = None;
        self.inbox = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ExtensionWorker {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Reaps a set of shutting-down worker processes concurrently under a single
/// shared deadline, killing any that hang inside `close`.
fn reap_children_bounded(mut children: Vec<Child>, timeout: Duration) {
    if children.is_empty() {
        return;
    }
    let deadline = Instant::now() + timeout.min(SHUTDOWN_DEADLINE_CAP);
    while !children.is_empty() {
        let mut remaining = Vec::with_capacity(children.len());
        for mut child in children {
            match child.try_wait() {
                Ok(Some(_)) => {}
                Ok(None) => remaining.push(child),
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
        children = remaining;
        if children.is_empty() {
            return;
        }
        let now = Instant::now();
        if now >= deadline {
            for mut child in children {
                let _ = child.kill();
                let _ = child.wait();
            }
            return;
        }
        std::thread::sleep(Duration::from_millis(5).min(deadline - now));
    }
}

/// Unwraps a reply, turning an error or unsupported status into a fault.
fn ready_header(reply: (Value, Vec<u8>)) -> Result<(Value, Vec<u8>), WorkerFault> {
    let (header, blob) = reply;
    match header.get("status").and_then(Value::as_str) {
        Some("ready") => Ok((header, blob)),
        Some("unsupported") => Err(WorkerFault::unsupported(
            header
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("The extension does not support this operation"),
        )),
        Some("error") => Err(WorkerFault::new(
            header
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("The extension refused the call"),
        )),
        _ => Err(WorkerFault::new(
            "The extension worker replied without a status",
        )),
    }
}

/// Unwraps a reply payload, turning an error or unsupported status into a fault.
fn ready(reply: (Value, Vec<u8>)) -> Result<Vec<u8>, WorkerFault> {
    ready_header(reply).map(|(_, blob)| blob)
}

/// The runtime settings an extension is opened with, in interface order.
fn parameter_block(extension: &InstalledExtension, values: &BTreeMap<String, f64>) -> Vec<Value> {
    extension
        .manifest
        .parameters
        .iter()
        .map(|parameter| {
            let value = values
                .get(&parameter.name)
                .copied()
                .unwrap_or(parameter.default);
            json!({
                "name": parameter.name,
                "kind": match parameter.kind {
                    ParameterKind::Float => PARAMETER_FLOAT,
                    ParameterKind::Integer => PARAMETER_INTEGER,
                },
                "value": value,
            })
        })
        .collect()
}

/// Opens one extension inside a fresh worker and returns the reported ABI
/// table size in bytes.
fn open_worker(
    worker: &mut ExtensionWorker,
    extension: &InstalledExtension,
    values: &BTreeMap<String, f64>,
    timeout: Duration,
) -> Result<usize, WorkerFault> {
    let mut header = json!({
        "command": "open",
        "id": extension.manifest.id,
        "kind": extension.manifest.kind.as_u32(),
        "payload": match extension.manifest.payload {
            Payload::BuiltIn => "builtin",
            Payload::Library => "library",
        },
        "abi": extension.manifest.abi,
        "parameters": parameter_block(extension, values),
    });
    if let Payload::Library = extension.manifest.payload {
        let library = extension
            .manifest
            .library
            .as_deref()
            .map(str::trim)
            .unwrap_or("");
        if library.is_empty() {
            return Err(WorkerFault::new(format!(
                "{} names no library",
                extension.manifest.id
            )));
        }
        let installed = super::installed_library_path(library);
        header["library"] = json!(installed.to_string_lossy());
    }
    let (reply_header, _) = ready_header(worker.call(header, &[], timeout)?)?;
    Ok(reply_header
        .get("table_size")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize)
}

/// The frame header one picture request carries.
fn video_header(index: usize, width: u32, height: u32, size: usize) -> Value {
    json!({
        "command": "video",
        "index": index,
        "width": width,
        "height": height,
        "pts_nanos": i64::try_from(index).unwrap_or(i64::MAX),
        "blob": size,
    })
}

/// Computes presentation timestamp in nanoseconds for `start_frame` at
/// `sample_rate` using 128-bit rounded integer division so long audio streams
/// never overflow and frame positions remain invertible.
pub(crate) fn exact_pts_nanos(start_frame: u64, sample_rate: u32) -> i64 {
    let rate = u128::from(sample_rate.max(1));
    let nanos = (u128::from(start_frame) * 1_000_000_000 + rate / 2) / rate;
    i64::try_from(nanos).unwrap_or(i64::MAX)
}

/// Splits `count` items into at most `workers` contiguous, balanced, non-empty
/// ranges in O(`workers`) space.
pub(crate) fn split_ranges(count: usize, workers: usize) -> Vec<Range<usize>> {
    if count == 0 {
        return Vec::new();
    }
    let workers = workers.clamp(1, count);
    let base = count / workers;
    let extra = count % workers;
    let mut ranges = Vec::with_capacity(workers);
    let mut start = 0usize;
    for slot in 0..workers {
        let len = base + usize::from(slot < extra);
        ranges.push(start..start + len);
        start += len;
    }
    ranges
}

/// Splits a mutable slice into contiguous sub-slices matching `ranges` (which
/// must be contiguous, non-overlapping, and cover `0..slice.len()`).
fn split_mut_by_ranges<'a, T>(
    mut slice: &'a mut [T],
    ranges: &[Range<usize>],
    unit_stride: usize,
) -> Vec<&'a mut [T]> {
    let mut parts = Vec::with_capacity(ranges.len());
    for range in ranges {
        let len = range.len() * unit_stride;
        let (head, tail) = slice.split_at_mut(len);
        parts.push(head);
        slice = tail;
    }
    parts
}

enum WorkerSlot {
    Unopened,
    Ready(ExtensionWorker, usize),
    Faulted,
}

impl WorkerSlot {
    fn ensure_open(
        &mut self,
        extension: &InstalledExtension,
        values: &BTreeMap<String, f64>,
        timeout: Duration,
    ) -> Result<&mut ExtensionWorker, WorkerFault> {
        match self {
            WorkerSlot::Ready(worker, _) => Ok(worker),
            WorkerSlot::Faulted => Err(WorkerFault::new(
                "The extension worker already faulted earlier in this run",
            )),
            WorkerSlot::Unopened => {
                let mut worker = ExtensionWorker::spawn(&extension.manifest.id)?;
                let table_size = match open_worker(&mut worker, extension, values, timeout) {
                    Ok(size) => size,
                    Err(fault) => {
                        worker.kill();
                        *self = WorkerSlot::Faulted;
                        return Err(fault);
                    }
                };
                *self = WorkerSlot::Ready(worker, table_size);
                match self {
                    WorkerSlot::Ready(worker, _) => Ok(worker),
                    _ => unreachable!(),
                }
            }
        }
    }

    fn abi_table_size(&self) -> Option<usize> {
        match self {
            WorkerSlot::Ready(_, size) if *size > 0 => Some(*size),
            _ => None,
        }
    }

    fn fault(&mut self) {
        if let WorkerSlot::Ready(mut worker, _) = std::mem::replace(self, WorkerSlot::Faulted) {
            worker.kill();
        }
    }
}

/// Persistent pool of isolated worker processes hosting one extension across
/// all streaming batches or audio chunks of a run.
pub struct WorkerPool {
    extension: InstalledExtension,
    values: BTreeMap<String, f64>,
    timeout: Duration,
    slots: Vec<WorkerSlot>,
    applied: usize,
    bypassed: usize,
    fault: Option<String>,
    unsupported: bool,
    abi_table_size: Option<usize>,
    open_failed: bool,
    _lease: HostMemoryLease,
}

impl WorkerPool {
    /// Creates a worker pool sized to `workers` slots backed by `lease`.
    ///
    /// Stateful extensions (user-installed libraries unless explicitly marked
    /// `"stateless": true`) are always pinned to 1 persistent worker slot so
    /// stream-order recurrence state stays contiguous across streaming chunks.
    pub fn new(
        extension: InstalledExtension,
        values: BTreeMap<String, f64>,
        workers: usize,
        timeout: Duration,
        lease: HostMemoryLease,
    ) -> Self {
        let count = if extension.manifest.is_stateless() {
            workers.max(1)
        } else {
            1
        };
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(WorkerSlot::Unopened);
        }
        Self {
            extension,
            values,
            timeout,
            slots,
            applied: 0,
            bypassed: 0,
            fault: None,
            unsupported: false,
            abi_table_size: None,
            open_failed: false,
            _lease: lease,
        }
    }

    /// The extension this pool hosts.
    pub fn extension(&self) -> &InstalledExtension {
        &self.extension
    }

    /// Ensures the first slot opens before fanning out across additional slots,
    /// so a missing or invalid extension fails fast without spawning extra
    /// doomed worker processes.
    fn preflight_first_slot(&mut self) -> Result<(), WorkerFault> {
        if self.open_failed {
            return Err(WorkerFault {
                message: self
                    .fault
                    .clone()
                    .unwrap_or_else(|| "The extension failed to open".to_string()),
                unsupported: self.unsupported,
            });
        }
        if matches!(self.slots[0], WorkerSlot::Unopened) {
            if let Err(fault) =
                self.slots[0].ensure_open(&self.extension, &self.values, self.timeout)
            {
                self.open_failed = true;
                if self.fault.is_none() {
                    self.fault = Some(fault.message.clone());
                    self.unsupported = fault.unsupported;
                }
                for slot in &mut self.slots {
                    slot.fault();
                }
                return Err(fault);
            }
            if self.abi_table_size.is_none() {
                self.abi_table_size = self.slots[0].abi_table_size();
            }
        }
        Ok(())
    }

    /// Generates `count` frames starting at `batch_start` into `out_frames`.
    pub fn produce_batch(
        &mut self,
        batch_start: usize,
        count: usize,
        width: u32,
        height: u32,
        frame_rate: f64,
        out_frames: &mut Vec<Vec<u8>>,
    ) -> Result<(), WorkerFault> {
        if count == 0 {
            out_frames.clear();
            return Ok(());
        }
        self.preflight_first_slot()?;
        let expected = usize::try_from(width)
            .unwrap_or(0)
            .saturating_mul(usize::try_from(height).unwrap_or(0))
            .saturating_mul(4);
        out_frames.resize_with(count, Vec::new);
        let ranges = split_ranges(count, self.slots.len());
        let extension = &self.extension;
        let values = &self.values;
        let timeout = self.timeout;

        if ranges.len() == 1 {
            let slot = &mut self.slots[0];
            let worker = slot.ensure_open(extension, values, timeout)?;
            for (local, dest) in out_frames.iter_mut().enumerate() {
                match produce_one(
                    worker,
                    extension,
                    batch_start + local,
                    width,
                    height,
                    frame_rate,
                    expected,
                    timeout,
                ) {
                    Ok(blob) => *dest = blob,
                    Err(fault) => {
                        slot.fault();
                        return Err(fault);
                    }
                }
            }
            return Ok(());
        }

        let slices = split_mut_by_ranges(out_frames.as_mut_slice(), &ranges, 1);
        let mut results: Vec<Result<(), WorkerFault>> = Vec::with_capacity(ranges.len());
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(ranges.len());
            for ((slot, range), slice) in self
                .slots
                .iter_mut()
                .zip(ranges.iter())
                .zip(slices.into_iter())
            {
                let start = batch_start + range.start;
                handles.push(scope.spawn(move || -> Result<(), WorkerFault> {
                    let worker = slot.ensure_open(extension, values, timeout)?;
                    for (offset, dest) in slice.iter_mut().enumerate() {
                        match produce_one(
                            worker,
                            extension,
                            start + offset,
                            width,
                            height,
                            frame_rate,
                            expected,
                            timeout,
                        ) {
                            Ok(blob) => *dest = blob,
                            Err(fault) => {
                                slot.fault();
                                return Err(fault);
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(res) => results.push(res),
                    Err(_) => results.push(Err(WorkerFault::new(
                        "The frame-source worker thread terminated unexpectedly",
                    ))),
                }
            }
        });
        for res in results {
            res?;
        }
        Ok(())
    }

    /// Processes a streaming batch of picture frames in place across the pool.
    /// Faulted frames are left untouched and counted in `bypassed`.
    pub fn apply_video_batch(
        &mut self,
        batch_start: usize,
        width: u32,
        height: u32,
        frames: &mut [Vec<u8>],
    ) {
        if frames.is_empty() {
            return;
        }
        if self.preflight_first_slot().is_err() {
            self.bypassed += frames.len();
            return;
        }
        let ranges = split_ranges(frames.len(), self.slots.len());
        let extension = &self.extension;
        let values = &self.values;
        let timeout = self.timeout;

        if ranges.len() == 1 {
            let (applied, bypassed, fault) = run_video_slice(
                &mut self.slots[0],
                extension,
                values,
                batch_start,
                width,
                height,
                frames,
                timeout,
            );
            self.applied += applied;
            self.bypassed += bypassed;
            if let Some(fault) = fault {
                if self.fault.is_none() {
                    self.fault = Some(fault.message);
                    self.unsupported = fault.unsupported;
                }
            }
            return;
        }

        let slices = split_mut_by_ranges(frames, &ranges, 1);
        let mut outcomes: Vec<(usize, usize, Option<WorkerFault>)> =
            Vec::with_capacity(ranges.len());
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(ranges.len());
            for ((slot, range), slice) in self
                .slots
                .iter_mut()
                .zip(ranges.iter())
                .zip(slices.into_iter())
            {
                let start = batch_start + range.start;
                let count = range.len();
                handles.push(scope.spawn(move || {
                    let result = run_video_slice(
                        slot, extension, values, start, width, height, slice, timeout,
                    );
                    (count, result)
                }));
            }
            for (slot_idx, handle) in handles.into_iter().enumerate() {
                match handle.join() {
                    Ok((_, res)) => outcomes.push(res),
                    Err(_) => outcomes.push((
                        0,
                        ranges[slot_idx].len(),
                        Some(WorkerFault::new(format!(
                            "The worker carrying stripe {slot_idx} produced no result"
                        ))),
                    )),
                }
            }
        });
        for (applied, bypassed, fault) in outcomes {
            self.applied += applied;
            self.bypassed += bypassed;
            if let Some(fault) = fault {
                if self.fault.is_none() {
                    self.fault = Some(fault.message);
                    self.unsupported = fault.unsupported;
                }
            }
        }
    }

    /// Processes a streaming audio chunk in place across the pool. Stateless
    /// extensions stripe each chunk across workers with exact full-stream
    /// frame coordinates (`start_frame`, `total_frames`, and rounded
    /// `pts_nanos`); stateful extensions run sequentially on a single
    /// persistent worker slot so recurrence state stays continuous across
    /// chunks. Output is identical regardless of requested worker count.
    pub fn apply_audio_chunk(
        &mut self,
        chunk_start: u64,
        total_frames: u64,
        sample_rate: u32,
        channels: u16,
        samples: &mut [f32],
    ) {
        let channels_nz = usize::from(channels).max(1);
        let chunk_frames = samples.len() / channels_nz;
        if chunk_frames == 0 {
            return;
        }
        if self.preflight_first_slot().is_err() {
            self.bypassed += chunk_frames;
            return;
        }
        let ranges = split_ranges(chunk_frames, self.slots.len());
        let extension = &self.extension;
        let values = &self.values;
        let timeout = self.timeout;

        if ranges.len() == 1 {
            let (applied, bypassed, fault) = run_audio_slice(
                &mut self.slots[0],
                extension,
                values,
                chunk_start,
                total_frames,
                sample_rate,
                channels,
                samples,
                timeout,
            );
            self.applied += applied;
            self.bypassed += bypassed;
            if let Some(fault) = fault {
                if self.fault.is_none() {
                    self.fault = Some(fault.message);
                    self.unsupported = fault.unsupported;
                }
            }
            return;
        }

        let slices = split_mut_by_ranges(samples, &ranges, channels_nz);
        let mut outcomes: Vec<(usize, usize, Option<WorkerFault>)> =
            Vec::with_capacity(ranges.len());
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(ranges.len());
            for ((slot, range), slice) in self
                .slots
                .iter_mut()
                .zip(ranges.iter())
                .zip(slices.into_iter())
            {
                let start = chunk_start.saturating_add(range.start as u64);
                handles.push(scope.spawn(move || {
                    run_audio_slice(
                        slot,
                        extension,
                        values,
                        start,
                        total_frames,
                        sample_rate,
                        channels,
                        slice,
                        timeout,
                    )
                }));
            }
            for (slot_idx, handle) in handles.into_iter().enumerate() {
                match handle.join() {
                    Ok(res) => outcomes.push(res),
                    Err(_) => outcomes.push((
                        0,
                        ranges[slot_idx].len(),
                        Some(WorkerFault::new(format!(
                            "The worker carrying stripe {slot_idx} produced no result"
                        ))),
                    )),
                }
            }
        });
        for (applied, bypassed, fault) in outcomes {
            self.applied += applied;
            self.bypassed += bypassed;
            if let Some(fault) = fault {
                if self.fault.is_none() {
                    self.fault = Some(fault.message);
                    self.unsupported = fault.unsupported;
                }
            }
        }
    }

    /// Cleanly shuts down all open workers in parallel under one shared
    /// bounded deadline, releases the pool's R16 memory lease, and returns the
    /// accumulated run summary.
    pub fn finish(mut self) -> PoolSummary {
        let mut children = Vec::new();
        for slot in &mut self.slots {
            if self.abi_table_size.is_none() {
                self.abi_table_size = slot.abi_table_size();
            }
            if let WorkerSlot::Ready(mut worker, _) = std::mem::replace(slot, WorkerSlot::Faulted)
            {
                if let Some(child) = worker.request_shutdown() {
                    children.push(child);
                }
            }
        }
        reap_children_bounded(children, self.timeout);
        PoolSummary {
            workers: self.slots.len(),
            applied: self.applied,
            bypassed: self.bypassed,
            fault: self.fault.take(),
            unsupported: self.unsupported,
            abi_table_size: self.abi_table_size,
        }
    }
}

/// Runs one contiguous slice of picture frames through one worker slot.
#[allow(clippy::too_many_arguments)]
fn run_video_slice(
    slot: &mut WorkerSlot,
    extension: &InstalledExtension,
    values: &BTreeMap<String, f64>,
    start_index: usize,
    width: u32,
    height: u32,
    frames: &mut [Vec<u8>],
    timeout: Duration,
) -> (usize, usize, Option<WorkerFault>) {
    if matches!(slot, WorkerSlot::Faulted) {
        return (0, frames.len(), None);
    }
    let worker = match slot.ensure_open(extension, values, timeout) {
        Ok(worker) => worker,
        Err(fault) => return (0, frames.len(), Some(fault)),
    };
    let mut applied = 0usize;
    let mut fault_out = None;
    for (offset, frame) in frames.iter_mut().enumerate() {
        let index = start_index + offset;
        let header = video_header(index, width, height, frame.len());
        match worker.call(header, frame, timeout).and_then(ready) {
            Ok(blob) if blob.len() == frame.len() => {
                *frame = blob;
                applied += 1;
            }
            Ok(blob) => {
                fault_out = Some(WorkerFault::new(format!(
                    "The extension returned {} bytes for a {} byte frame",
                    blob.len(),
                    frame.len()
                )));
                break;
            }
            Err(fault) => {
                fault_out = Some(fault);
                break;
            }
        }
    }
    if fault_out.is_some() {
        slot.fault();
    }
    (applied, frames.len() - applied, fault_out)
}

/// Runs one contiguous slice of audio samples through one worker slot.
#[allow(clippy::too_many_arguments)]
fn run_audio_slice(
    slot: &mut WorkerSlot,
    extension: &InstalledExtension,
    values: &BTreeMap<String, f64>,
    start_frame: u64,
    total_frames: u64,
    sample_rate: u32,
    channels: u16,
    samples: &mut [f32],
    timeout: Duration,
) -> (usize, usize, Option<WorkerFault>) {
    let channels_nz = usize::from(channels).max(1);
    let frames = samples.len() / channels_nz;
    if matches!(slot, WorkerSlot::Faulted) {
        return (0, frames, None);
    }
    let worker = match slot.ensure_open(extension, values, timeout) {
        Ok(worker) => worker,
        Err(fault) => return (0, frames, Some(fault)),
    };
    let mut blob = Vec::new();
    let byte_len = samples.len().saturating_mul(4);
    if blob.try_reserve_exact(byte_len).is_err() {
        return (
            0,
            frames,
            Some(WorkerFault::new("Could not allocate audio IPC payload")),
        );
    }
    for &sample in samples.iter() {
        blob.extend_from_slice(&sample.to_le_bytes());
    }
    let header = json!({
        "command": "audio",
        "id": extension.manifest.id,
        "frames": frames,
        "channels": channels,
        "sample_rate": sample_rate,
        "start_frame": start_frame,
        "total_frames": total_frames,
        "pts_nanos": exact_pts_nanos(start_frame, sample_rate),
        "blob": blob.len(),
    });
    match worker.call(header, &blob, timeout).and_then(ready) {
        Ok(reply) if reply.len() == blob.len() => {
            for (dest, bytes) in samples.iter_mut().zip(reply.chunks_exact(4)) {
                *dest = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
            (frames, 0, None)
        }
        Ok(reply) => {
            let msg = format!(
                "The extension returned {} bytes for a {} byte block",
                reply.len(),
                blob.len()
            );
            slot.fault();
            (0, frames, Some(WorkerFault::new(msg)))
        }
        Err(fault) => {
            slot.fault();
            (0, frames, Some(fault))
        }
    }
}

/// Asks one worker for one produced frame.
#[allow(clippy::too_many_arguments)]
fn produce_one(
    worker: &mut ExtensionWorker,
    extension: &InstalledExtension,
    index: usize,
    width: u32,
    height: u32,
    frame_rate: f64,
    expected: usize,
    timeout: Duration,
) -> Result<Vec<u8>, WorkerFault> {
    let header = json!({
        "command": "produce",
        "id": extension.manifest.id,
        "index": index,
        "width": width,
        "height": height,
        "pts_nanos": (i64::try_from(index).unwrap_or(i64::MAX) as f64
            * 1_000_000_000.0
            / frame_rate.max(0.001)) as i64,
        "blob": 0,
    });
    let blob = ready(worker.call(header, &[], timeout)?)?;
    if blob.len() != expected {
        return Err(WorkerFault::new(format!(
            "The extension produced {} bytes for a {width}x{height} frame",
            blob.len()
        )));
    }
    Ok(blob)
}

/// Reads little-endian float32 samples out of a protocol payload.
fn unpack_samples(blob: &[u8]) -> Vec<f32> {
    blob.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

thread_local! {
    /// The instance this worker process opened, kept for the life of the
    /// process so a faulty extension cannot take the host down with it.
    static WORKER_INSTANCE: RefCell<Option<(*mut std::ffi::c_void, ExtensionTable)>> =
        const { RefCell::new(None) };
}

/// Hosts one extension inside this process, reading requests from standard
/// input and writing replies to standard output.
pub fn run_worker() -> i32 {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    loop {
        let (header, blob) = match read_message(&mut reader) {
            Ok(message) => message,
            Err(_) => break,
        };
        let command = header.get("command").and_then(Value::as_str).unwrap_or("");
        let (reply, payload) = match command {
            "open" => open_in_worker(&header),
            "video" => process_video_in_worker(&header, &blob),
            "audio" => process_audio_in_worker(&header, &blob),
            "produce" => produce_in_worker(&header),
            "shutdown" => (json!({"status":"ready"}), Vec::new()),
            _ => (
                json!({"status":"error","message":format!("The worker was asked to run {command}")}),
                Vec::new(),
            ),
        };
        if write_message(&mut writer, reply, &payload).is_err() {
            break;
        }
        if command == "shutdown" {
            break;
        }
    }
    WORKER_INSTANCE.with(|slot| {
        if let Some((handle, table)) = slot.borrow_mut().take() {
            // SAFETY: the instance was opened through the table this process holds.
            unsafe { table.close(handle) };
        }
    });
    0
}

/// Opens the extension a worker was told to host.
fn open_in_worker(header: &Value) -> (Value, Vec<u8>) {
    let id = header.get("id").and_then(Value::as_str).unwrap_or("");
    let table = match header.get("payload").and_then(Value::as_str).unwrap_or("") {
        "builtin" => builtin::table(id).and_then(|exported| {
            // SAFETY: the exported table is a static this process owns.
            unsafe { ExtensionTable::read(exported) }
        }),
        "library" => {
            let raw = header
                .get("library")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if raw.is_empty() {
                return (
                    json!({"status":"error","message":format!("{id} names no library")}),
                    Vec::new(),
                );
            }
            let path = super::installed_library_path(raw);
            match unsafe { library::load_table(&path) } {
                Ok(table) => Some(table),
                Err(error) => return (json!({"status":"error","message":error}), Vec::new()),
            }
        }
        other => {
            return (
                json!({"status":"error","message":format!("The extension carries the unknown payload {other}")}),
                Vec::new(),
            );
        }
    };
    let Some(table) = table else {
        return (
            json!({"status":"error","message":format!("{id} exports no usable extension table")}),
            Vec::new(),
        );
    };
    let table_size = table.table_size();
    if table_size < 12 {
        return (
            json!({"status":"error","message":format!("{id} exported a truncated ABI table ({table_size} bytes)")}),
            Vec::new(),
        );
    }
    let declared = header.get("kind").and_then(Value::as_u64).unwrap_or(0) as u32;
    if table.kind() != declared {
        return (
            json!({"status":"error","message":format!("{id} exports kind {} instead of {declared}", table.kind())}),
            Vec::new(),
        );
    }
    let mut names: Vec<Vec<u8>> = Vec::new();
    let mut parameters: Vec<DiscExtensionParameter> = Vec::new();
    for entry in header
        .get("parameters")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let name = entry.get("name").and_then(Value::as_str).unwrap_or("");
        let mut terminated = name.as_bytes().to_vec();
        terminated.push(0);
        names.push(terminated);
        parameters.push(DiscExtensionParameter {
            name: std::ptr::null(),
            kind: entry
                .get("kind")
                .and_then(Value::as_u64)
                .unwrap_or(u64::from(PARAMETER_FLOAT)) as u32,
            value: entry.get("value").and_then(Value::as_f64).unwrap_or(0.0),
        });
    }
    for (index, parameter) in parameters.iter_mut().enumerate() {
        parameter.name = names[index].as_ptr();
    }
    match table.open(&parameters) {
        Some(Ok(handle)) => {
            WORKER_INSTANCE.with(|slot| *slot.borrow_mut() = Some((handle, table)));
            (
                json!({"status":"ready","abi":super::abi::ABI_VERSION,"table_size":table_size}),
                Vec::new(),
            )
        }
        Some(Err(status)) if status == STATUS_UNSUPPORTED => (
            json!({"status":"unsupported","message":"The extension reported that open is unsupported"}),
            Vec::new(),
        ),
        Some(Err(status)) => (
            json!({"status":"error","message":format!("The extension refused to open with status {status}")}),
            Vec::new(),
        ),
        None => (
            json!({"status":"error","message":"The extension exports no open entry point"}),
            Vec::new(),
        ),
    }
}

/// Transforms one frame inside the worker.
fn process_video_in_worker(header: &Value, blob: &[u8]) -> (Value, Vec<u8>) {
    WORKER_INSTANCE.with(|slot| {
        let opened = slot.borrow();
        let Some((handle, table)) = opened.as_ref() else {
            return (
                json!({"status":"error","message":"The worker opened no extension"}),
                Vec::new(),
            );
        };
        let width = header.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
        let height = header.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
        let expected = usize::try_from(width)
            .unwrap_or(0)
            .saturating_mul(usize::try_from(height).unwrap_or(0))
            .saturating_mul(4);
        if blob.len() != expected {
            return (
                json!({"status":"error","message":format!("The worker was handed {} bytes for a {width}x{height} frame", blob.len())}),
                Vec::new(),
            );
        }
        let mut pixels = blob.to_vec();
        let frame = DiscExtensionFrame {
            width,
            height,
            format: PIXEL_FORMAT_RGBA8,
            index: header.get("index").and_then(Value::as_u64).unwrap_or(0),
            pts_nanos: header.get("pts_nanos").and_then(Value::as_i64).unwrap_or(0),
            pixels: pixels.as_mut_ptr().cast_const(),
        };
        // SAFETY: the instance was opened through the table this process holds
        // and the frame buffer outlives the call.
        let status = unsafe { table.process_video(*handle, &frame) };
        match status {
            Some(status) if status == STATUS_OK => {
                let index = frame.index;
                (
                    json!({"status":"ready","index":index}),
                    std::mem::take(&mut pixels),
                )
            }
            Some(status) if status == STATUS_UNSUPPORTED => (
                json!({"status":"unsupported","message":"The extension does not support this video operation (status 2)"}),
                Vec::new(),
            ),
            Some(status) => (
                json!({"status":"error","message":format!("The extension returned status {status}")}),
                Vec::new(),
            ),
            None => (
                json!({"status":"error","message":"The extension exports no video entry point"}),
                Vec::new(),
            ),
        }
    })
}

/// Transforms one block of sound inside the worker.
fn process_audio_in_worker(header: &Value, blob: &[u8]) -> (Value, Vec<u8>) {
    WORKER_INSTANCE.with(|slot| {
        let opened = slot.borrow();
        let Some((handle, table)) = opened.as_ref() else {
            return (
                json!({"status":"error","message":"The worker opened no extension"}),
                Vec::new(),
            );
        };
        let frames_u64 = header.get("frames").and_then(Value::as_u64).unwrap_or(0);
        let channels = header.get("channels").and_then(Value::as_u64).unwrap_or(0) as u32;
        let expected = usize::try_from(frames_u64)
            .ok()
            .and_then(|f| f.checked_mul((channels as usize).max(1)))
            .and_then(|s| s.checked_mul(4));
        if expected != Some(blob.len()) {
            return (
                json!({"status":"error","message":format!("The worker was handed {} bytes for a {frames_u64} frame block", blob.len())}),
                Vec::new(),
            );
        }
        let start_frame = header
            .get("start_frame")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let total_frames = header
            .get("total_frames")
            .and_then(Value::as_u64)
            .unwrap_or(frames_u64);
        let mut samples = unpack_samples(blob);
        let audio = DiscExtensionAudio {
            channels,
            sample_rate: header
                .get("sample_rate")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32,
            format: SAMPLE_FORMAT_FLOAT32,
            frames: frames_u64,
            pts_nanos: header.get("pts_nanos").and_then(Value::as_i64).unwrap_or(0),
            samples: samples.as_mut_ptr().cast_const(),
        };
        let _stream_guard = builtin::enter_audio_stream_context(start_frame, total_frames);
        // SAFETY: the instance was opened through the table this process holds
        // and the sample buffer outlives the call.
        let status = unsafe { table.process_audio(*handle, &audio) };
        match status {
            Some(status) if status == STATUS_OK => {
                let mut encoded = Vec::with_capacity(samples.len().saturating_mul(4));
                for sample in &samples {
                    encoded.extend_from_slice(&sample.to_le_bytes());
                }
                (json!({"status":"ready"}), encoded)
            }
            Some(status) if status == STATUS_UNSUPPORTED => (
                json!({"status":"unsupported","message":"The extension does not support this audio operation (status 2)"}),
                Vec::new(),
            ),
            Some(status) => (
                json!({"status":"error","message":format!("The extension returned status {status}")}),
                Vec::new(),
            ),
            None => (
                json!({"status":"error","message":"The extension exports no audio entry point"}),
                Vec::new(),
            ),
        }
    })
}

/// Produces one frame from a frame source extension inside the worker.
fn produce_in_worker(header: &Value) -> (Value, Vec<u8>) {
    WORKER_INSTANCE.with(|slot| {
        let opened = slot.borrow();
        let Some((handle, table)) = opened.as_ref() else {
            return (
                json!({"status":"error","message":"The worker opened no extension"}),
                Vec::new(),
            );
        };
        let width = header.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
        let height = header.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
        let expected = usize::try_from(width)
            .unwrap_or(0)
            .saturating_mul(usize::try_from(height).unwrap_or(0))
            .saturating_mul(4);
        let mut pixels = vec![0u8; expected];
        let mut frame = DiscExtensionFrame {
            width,
            height,
            format: PIXEL_FORMAT_RGBA8,
            index: header.get("index").and_then(Value::as_u64).unwrap_or(0),
            pts_nanos: header.get("pts_nanos").and_then(Value::as_i64).unwrap_or(0),
            pixels: pixels.as_mut_ptr().cast_const(),
        };
        // SAFETY: the instance was opened through the table this process holds
        // and the frame buffer outlives the call.
        let status = unsafe { table.produce_frame(*handle, &mut frame) };
        match status {
            Some(status) if status == STATUS_OK => {
                let index = frame.index;
                (
                    json!({"status":"ready","index":index}),
                    std::mem::take(&mut pixels),
                )
            }
            Some(status) if status == STATUS_UNSUPPORTED => (
                json!({"status":"unsupported","message":"The extension does not support frame generation (status 2)"}),
                Vec::new(),
            ),
            Some(status) => (
                json!({"status":"error","message":format!("The extension returned status {status}")}),
                Vec::new(),
            ),
            None => (
                json!({"status":"error","message":"The extension exports no frame source entry point"}),
                Vec::new(),
            ),
        }
    })
}
