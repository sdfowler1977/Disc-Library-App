//! Running every extension in its own worker process.
//!
//! The product never calls an extension directly. Each extension gets a
//! worker process that loads it, and the product talks to that process over a
//! length-prefixed pipe protocol. An extension that panics, hangs, refuses a
//! frame or returns the wrong number of bytes therefore takes its own process
//! down with it: recording and preview keep running on the frames the
//! extension did not manage to change, and the run reports what was bypassed.

use super::abi::{
    DiscExtensionAudio, DiscExtensionFrame, DiscExtensionParameter, ExtensionTable,
    PARAMETER_FLOAT, PARAMETER_INTEGER, PIXEL_FORMAT_RGBA8, SAMPLE_FORMAT_FLOAT32, STATUS_OK,
};
use super::media::{AudioBlock, FrameSequence};
use super::{builtin, library, InstalledExtension, Payload, ParameterKind};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// The argument the product re-invokes itself with to host one extension.
pub const WORKER_FLAG: &str = "--extension-worker";

/// The largest single message the protocol accepts, so a corrupt length
/// cannot make a reader allocate without bound.
const MAX_MESSAGE: usize = 512 * 1024 * 1024;

/// Maximum time the host waits for a worker process to exit after sending
/// `shutdown`, so a hang inside an extension's `close` callback cannot block
/// the host indefinitely.
const SHUTDOWN_DEADLINE_CAP: Duration = Duration::from_secs(2);

/// What went wrong with one extension during a run.
#[derive(Clone, Debug)]
pub struct WorkerFault {
    pub message: String,
}

impl WorkerFault {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// The result of pushing one extension over a picture sequence.
pub struct VideoOutcome {
    /// The frames after the extension ran, in order. A frame the extension
    /// did not change reaches the output untouched.
    pub frames: Vec<Vec<u8>>,
    /// Frames the extension changed.
    pub applied: usize,
    /// Frames that reached the output unchanged because the extension failed.
    pub bypassed: usize,
    /// The first fault the extension hit, when it hit one.
    pub fault: Option<String>,
}

/// The result of pushing one extension over a block of sound.
pub struct AudioOutcome {
    pub samples: Vec<f32>,
    /// Whether the extension changed the block.
    pub applied: usize,
    /// Samples that reached the output unchanged because the extension failed.
    pub bypassed: usize,
    /// The first fault the extension hit, when it hit one.
    pub fault: Option<String>,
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
    let length = u32::try_from(total)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "Message is too large"))?;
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
    let mut buffer = vec![0u8; total];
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
            write_message(stdin, header, blob)
                .map_err(|error| WorkerFault::new(format!("The extension worker stopped reading: {error}")))?;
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

    /// Stops the worker and reaps it within a bounded deadline, killing the
    /// child if it does not exit before the deadline expires.
    fn shutdown(&mut self, timeout: Duration) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = write_message(&mut stdin, json!({"command":"shutdown"}), &[]);
        }
        self.inbox = None;
        if let Some(mut child) = self.child.take() {
            let deadline = Instant::now() + timeout.min(SHUTDOWN_DEADLINE_CAP);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) => {
                        let now = Instant::now();
                        if now >= deadline {
                            let _ = child.kill();
                            let _ = child.wait();
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(5).min(deadline - now));
                    }
                    Err(_) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return;
                    }
                }
            }
        }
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

/// Unwraps a reply, turning an error status into a fault.
fn ready(reply: (Value, Vec<u8>)) -> Result<Vec<u8>, WorkerFault> {
    let (header, blob) = reply;
    match header.get("status").and_then(Value::as_str) {
        Some("ready") => Ok(blob),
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

/// The runtime settings an extension is opened with, in interface order.
fn parameter_block(extension: &InstalledExtension, values: &BTreeMap<String, f64>) -> Vec<Value> {
    extension
        .manifest
        .parameters
        .iter()
        .map(|parameter| {
            let value = values.get(&parameter.name).copied().unwrap_or(parameter.default);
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

/// Opens one extension inside a fresh worker and reports the reply.
fn open_worker(
    worker: &mut ExtensionWorker,
    extension: &InstalledExtension,
    values: &BTreeMap<String, f64>,
    timeout: Duration,
) -> Result<(), WorkerFault> {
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
    ready(worker.call(header, &[], timeout)?).map(|_| ())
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

/// Pushes one extension over a picture sequence.
///
/// `workers` is the number of worker processes the frames are split across;
/// one process carries the whole sequence when it is one.
pub fn apply_video(
    extension: &InstalledExtension,
    values: &BTreeMap<String, f64>,
    sequence: &FrameSequence,
    workers: usize,
    timeout: Duration,
) -> VideoOutcome {
    let mut outcome = VideoOutcome {
        frames: sequence.frames.clone(),
        applied: 0,
        bypassed: 0,
        fault: None,
    };
    if sequence.is_empty() {
        return outcome;
    }
    let stripes = split(sequence.len(), workers);
    if stripes.len() == 1 {
        let mut worker = match ExtensionWorker::spawn(&extension.manifest.id) {
            Ok(worker) => worker,
            Err(fault) => {
                outcome.fault = Some(fault.message);
                outcome.bypassed = outcome.frames.len();
                return outcome;
            }
        };
        if let Err(fault) = open_worker(&mut worker, extension, values, timeout) {
            worker.kill();
            outcome.fault = Some(fault.message);
            outcome.bypassed = outcome.frames.len();
            return outcome;
        }
        let mut processed = Vec::with_capacity(sequence.len());
        let mut applied = 0usize;
        for (index, frame) in sequence.frames.iter().enumerate() {
            let header = video_header(index, sequence.width, sequence.height, frame.len());
            match worker.call(header, frame, timeout).and_then(ready) {
                Ok(blob) if blob.len() == frame.len() => {
                    processed.push(blob);
                    applied += 1;
                }
                Ok(blob) => {
                    outcome.fault = Some(format!(
                        "The extension returned {} bytes for a {} byte frame",
                        blob.len(),
                        frame.len()
                    ));
                    processed.extend_from_slice(&sequence.frames[index..]);
                    break;
                }
                Err(fault) => {
                    outcome.fault = Some(fault.message);
                    processed.extend_from_slice(&sequence.frames[index..]);
                    break;
                }
            }
        }
        if outcome.fault.is_some() {
            worker.kill();
        } else {
            worker.shutdown(timeout);
        }
        outcome.frames = processed;
        outcome.applied = applied;
        outcome.bypassed = sequence.len() - applied;
        return outcome;
    }

    let (sender, receiver) = mpsc::channel();
    let mut collected: Vec<Option<VideoOutcome>> = (0..stripes.len()).map(|_| None).collect();
    std::thread::scope(|scope| {
        for (slot, range) in stripes.iter().enumerate() {
            let sender = sender.clone();
            scope.spawn(move || {
                let outcome = run_stripe(extension, values, sequence, range, timeout);
                let _ = sender.send((slot, outcome));
            });
        }
        drop(sender);
        while let Ok((slot, outcome)) = receiver.recv() {
            collected[slot] = Some(outcome);
        }
    });

    let mut applied = 0usize;
    for (slot, produced) in collected.into_iter().enumerate() {
        let Some(produced) = produced else {
            outcome
                .fault
                .get_or_insert(format!("The worker carrying stripe {slot} produced no result"));
            continue;
        };
        for (offset, index) in stripes[slot].iter().enumerate() {
            outcome.frames[*index] = produced.frames[offset].clone();
        }
        applied += produced.applied;
        if outcome.fault.is_none() {
            outcome.fault = produced.fault;
        }
    }
    outcome.applied = applied;
    outcome.bypassed = sequence.len() - applied;
    outcome
}

/// Runs one contiguous stripe of frames through one worker process.
fn run_stripe(
    extension: &InstalledExtension,
    values: &BTreeMap<String, f64>,
    sequence: &FrameSequence,
    range: &[usize],
    timeout: Duration,
) -> VideoOutcome {
    let mut outcome = VideoOutcome {
        frames: range.iter().map(|index| sequence.frames[*index].clone()).collect(),
        applied: 0,
        bypassed: 0,
        fault: None,
    };
    let mut worker = match ExtensionWorker::spawn(&extension.manifest.id) {
        Ok(worker) => worker,
        Err(fault) => {
            outcome.fault = Some(fault.message);
            return outcome;
        }
    };
    if let Err(fault) = open_worker(&mut worker, extension, values, timeout) {
        worker.kill();
        outcome.fault = Some(fault.message);
        return outcome;
    }
    let mut applied = 0usize;
    for (offset, index) in range.iter().enumerate() {
        let frame = &sequence.frames[*index];
        let header = video_header(*index, sequence.width, sequence.height, frame.len());
        match worker.call(header, frame, timeout).and_then(ready) {
            Ok(blob) if blob.len() == frame.len() => {
                outcome.frames[offset] = blob;
                applied += 1;
            }
            Ok(blob) => {
                outcome.fault = Some(format!(
                    "The extension returned {} bytes for a {} byte frame",
                    blob.len(),
                    frame.len()
                ));
                break;
            }
            Err(fault) => {
                outcome.fault = Some(fault.message);
                break;
            }
        }
    }
    if outcome.fault.is_some() {
        worker.kill();
    } else {
        worker.shutdown(timeout);
    }
    outcome.applied = applied;
    outcome
}

/// Splits `count` items into at most `workers` contiguous, non-empty stripes.
pub(crate) fn split(count: usize, workers: usize) -> Vec<Vec<usize>> {
    if count == 0 {
        return vec![Vec::new()];
    }
    let workers = workers.clamp(1, count);
    let mut stripes: Vec<Vec<usize>> = (0..workers).map(|_| Vec::new()).collect();
    for index in 0..count {
        stripes[index * workers / count].push(index);
    }
    stripes
}

/// Produces frames from a frame source extension.
pub fn produce_frames(
    extension: &InstalledExtension,
    values: &BTreeMap<String, f64>,
    width: u32,
    height: u32,
    count: usize,
    frame_rate: f64,
    workers: usize,
    timeout: Duration,
) -> Result<FrameSequence, WorkerFault> {
    if count == 0 {
        return Ok(FrameSequence {
            width,
            height,
            frames: Vec::new(),
        });
    }
    let expected = usize::try_from(width)
        .unwrap_or(0)
        .saturating_mul(usize::try_from(height).unwrap_or(0))
        .saturating_mul(4);
    let stripes = split(count, workers);
    let mut frames: Vec<Option<Vec<u8>>> = (0..count).map(|_| None).collect();
    if stripes.len() == 1 {
        let mut worker = ExtensionWorker::spawn(&extension.manifest.id)?;
        open_worker(&mut worker, extension, values, timeout)?;
        for index in 0..count {
            let blob = produce_one(&mut worker, extension, index, width, height, frame_rate, expected, timeout)?;
            frames[index] = Some(blob);
        }
        worker.shutdown(timeout);
        return Ok(FrameSequence {
            width,
            height,
            frames: frames.into_iter().map(Option::unwrap_or_default).collect(),
        });
    }
    let mut failure: Option<WorkerFault> = None;
    {
        let (sender, receiver) = mpsc::channel();
        std::thread::scope(|scope| {
            for (slot, range) in stripes.iter().enumerate() {
                let sender = sender.clone();
                scope.spawn(move || {
                    let mut worker = match ExtensionWorker::spawn(&extension.manifest.id) {
                        Ok(worker) => worker,
                        Err(fault) => {
                            let _ = sender.send((slot, Err(fault)));
                            return;
                        }
                    };
                    if let Err(fault) = open_worker(&mut worker, extension, values, timeout) {
                        worker.kill();
                        let _ = sender.send((slot, Err(fault)));
                        return;
                    }
                    let mut produced = Vec::with_capacity(range.len());
                    for index in range {
                        match produce_one(
                            &mut worker,
                            extension,
                            *index,
                            width,
                            height,
                            frame_rate,
                            expected,
                            timeout,
                        ) {
                            Ok(blob) => produced.push((*index, blob)),
                            Err(fault) => {
                                worker.kill();
                                let _ = sender.send((slot, Err(fault)));
                                return;
                            }
                        }
                    }
                    worker.shutdown(timeout);
                    let _ = sender.send((slot, Ok(produced)));
                });
            }
            drop(sender);
            let mut collected: Vec<Option<Result<Vec<(usize, Vec<u8>)>, WorkerFault>>> =
                (0..stripes.len()).map(|_| None).collect();
            while let Ok((slot, produced)) = receiver.recv() {
                collected[slot] = Some(produced);
            }
            for (slot, produced) in collected.into_iter().enumerate() {
                match produced {
                    Some(Ok(entries)) => {
                        for (index, blob) in entries {
                            frames[index] = Some(blob);
                        }
                    }
                    Some(Err(fault)) => {
                        if failure.is_none() {
                            failure = Some(fault);
                        }
                    }
                    None => {
                        if failure.is_none() {
                            failure = Some(WorkerFault::new(format!(
                                "The worker carrying stripe {slot} produced no result"
                            )));
                        }
                    }
                }
            }
        });
    }
    if let Some(fault) = failure {
        return Err(fault);
    }
    Ok(FrameSequence {
        width,
        height,
        frames: frames.into_iter().map(Option::unwrap_or_default).collect(),
    })
}

/// Asks one worker for one produced frame.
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
        worker.kill();
        return Err(WorkerFault::new(format!(
            "The extension produced {} bytes for a {width}x{height} frame",
            blob.len()
        )));
    }
    Ok(blob)
}

/// Pushes one extension over a block of sound.
///
/// A fault never ends the run: the block comes back carrying the samples the
/// extension did not reach, so the sound a faulty extension should have
/// changed is left exactly as the user recorded it.
pub fn apply_audio(
    extension: &InstalledExtension,
    values: &BTreeMap<String, f64>,
    block: &AudioBlock,
    workers: usize,
    timeout: Duration,
) -> AudioOutcome {
    if block.is_empty() {
        return AudioOutcome {
            samples: Vec::new(),
            applied: 0,
            bypassed: 0,
            fault: None,
        };
    }
    let frames = block.len();
    let stripes = split(frames, workers);
    if stripes.len() == 1 {
        return audio_stripe(extension, values, block, &stripes[0], timeout);
    }
    let (sender, receiver) = mpsc::channel();
    let mut collected: Vec<Option<AudioOutcome>> = (0..stripes.len()).map(|_| None).collect();
    std::thread::scope(|scope| {
        for (slot, range) in stripes.iter().enumerate() {
            let sender = sender.clone();
            scope.spawn(move || {
                let _ = sender.send((slot, audio_stripe(extension, values, block, range, timeout)));
            });
        }
        drop(sender);
        while let Ok((slot, produced)) = receiver.recv() {
            collected[slot] = Some(produced);
        }
    });
    let mut samples = block.samples.clone();
    let channels = usize::from(block.channels).max(1);
    let mut applied = 0usize;
    let mut bypassed = 0usize;
    let mut fault = None;
    for (slot, produced) in collected.into_iter().enumerate() {
        let Some(produced) = produced else {
            fault
                .get_or_insert(format!("The worker carrying stripe {slot} produced no result"));
            bypassed += stripes[slot].len();
            continue;
        };
        for (offset, index) in stripes[slot].iter().enumerate() {
            for channel in 0..channels {
                samples[index * channels + channel] = produced.samples[offset * channels + channel];
            }
        }
        applied += produced.applied;
        bypassed += produced.bypassed;
        if fault.is_none() {
            fault = produced.fault;
        }
    }
    AudioOutcome {
        samples,
        applied,
        bypassed,
        fault,
    }
}

/// Runs one contiguous stripe of samples through one worker process.
fn audio_stripe(
    extension: &InstalledExtension,
    values: &BTreeMap<String, f64>,
    block: &AudioBlock,
    range: &[usize],
    timeout: Duration,
) -> AudioOutcome {
    let channels = usize::from(block.channels).max(1);
    let mut samples = vec![0f32; range.len() * channels];
    for (offset, index) in range.iter().enumerate() {
        for channel in 0..channels {
            samples[offset * channels + channel] = block.samples[index * channels + channel];
        }
    }
    let mut outcome = AudioOutcome {
        samples,
        applied: 0,
        bypassed: 0,
        fault: None,
    };
    let mut worker = match ExtensionWorker::spawn(&extension.manifest.id) {
        Ok(worker) => worker,
        Err(fault) => {
            outcome.fault = Some(fault.message);
            outcome.bypassed = range.len();
            return outcome;
        }
    };
    if let Err(fault) = open_worker(&mut worker, extension, values, timeout) {
        worker.kill();
        outcome.fault = Some(fault.message);
        outcome.bypassed = range.len();
        return outcome;
    }
    let blob: Vec<u8> = outcome.samples.iter().flat_map(|value| value.to_le_bytes()).collect();
    let header = json!({
        "command": "audio",
        "id": extension.manifest.id,
        "frames": range.len(),
        "channels": block.channels,
        "sample_rate": block.sample_rate,
        "pts_nanos": i64::try_from(range[0]).unwrap_or(0)
            * 1_000_000_000
            / i64::from(block.sample_rate).max(1),
        "blob": blob.len(),
    });
    match worker.call(header, &blob, timeout).and_then(ready) {
        Ok(reply) if reply.len() == blob.len() => {
            outcome.samples = unpack_samples(&reply);
            outcome.applied = 1;
            worker.shutdown(timeout);
        }
        Ok(reply) => {
            outcome.fault = Some(format!(
                "The extension returned {} bytes for a {} byte block",
                reply.len(),
                blob.len()
            ));
            outcome.bypassed = range.len();
            worker.kill();
        }
        Err(fault) => {
            outcome.fault = Some(fault.message);
            outcome.bypassed = range.len();
            worker.kill();
        }
    }
    outcome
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
    let table = match header
        .get("payload")
        .and_then(Value::as_str)
        .unwrap_or("")
    {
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
            (json!({"status":"ready","abi":super::abi::ABI_VERSION}), Vec::new())
        }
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
                (json!({"status":"ready","index":index}), std::mem::take(&mut pixels))
            }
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
        let frames = header.get("frames").and_then(Value::as_u64).unwrap_or(0) as u32;
        let channels = header.get("channels").and_then(Value::as_u64).unwrap_or(0) as u32;
        let expected = (channels as usize).max(1) * frames as usize * 4;
        if blob.len() != expected {
            return (
                json!({"status":"error","message":format!("The worker was handed {} bytes for a {frames} frame block", blob.len())}),
                Vec::new(),
            );
        }
        let mut samples = unpack_samples(blob);
        let audio = DiscExtensionAudio {
            channels,
            sample_rate: header.get("sample_rate").and_then(Value::as_u64).unwrap_or(0) as u32,
            format: SAMPLE_FORMAT_FLOAT32,
            frames: u64::from(frames),
            pts_nanos: header.get("pts_nanos").and_then(Value::as_i64).unwrap_or(0),
            samples: samples.as_mut_ptr().cast_const(),
        };
        // SAFETY: the instance was opened through the table this process holds
        // and the sample buffer outlives the call.
        let status = unsafe { table.process_audio(*handle, &audio) };
        match status {
            Some(status) if status == STATUS_OK => {
                let encoded: Vec<u8> = samples.iter().flat_map(|value| value.to_le_bytes()).collect();
                (json!({"status":"ready"}), encoded)
            }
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
                (json!({"status":"ready","index":index}), std::mem::take(&mut pixels))
            }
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