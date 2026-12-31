# Parallel Disc Intake and Preview Audio

## Overview

`parallel_disc_intake` reads independent optical drives, mounted disc trees (`VIDEO_TS` / `BDMV`), and disc images (`.iso`, `.img`, `.udf`, `.iso9660`) concurrently using a shared disc worker scheduler and per-drive exclusive locks.

## Concurrency and Locking Guarantees

- **Per-drive reader lock (`queue::reader_lock`)**: Locks are keyed by canonicalized mount path so distinct physical drives progress in parallel while reads and ejects on the same physical drive are serialized.
- **Batch worker permits (`queue::JobScheduler`, `queue::JobPermit`)**:
  - Explicit `workers` counts (via request `workers` or `disc.parallel_workers`) are enforced per batch without clamping to host CPU parallelism on the default scheduler (`JobScheduler::unbounded`).
  - Worker permits remain held across every execution path in `Job::run`, including standard disc staging, bonus disc handling, English audio repair (`restore_sound`), donor recovery (`repair_from_folder`), and Queen DVD processing (`queen_dvd` / `queen_program`).
  - `queue::lock_reader_with_permit` releases the batch worker permit only while blocked waiting on an already-contended drive lock, and reacquires a permit for the same batch before returning so active work never exceeds the batch's worker bound.
- **Physical drive association for mounted disc folders (`disc::drive_for_path`)**:
  - Any `source` path that resolves inside an enumerated mounted optical drive (the mount root, `.../VIDEO_TS`, `.../BDMV`, `.../BDMV/{PLAYLIST,CLIPINF,STREAM}`, trailing slashes, or symlinks) is associated with that physical `Drive`.
  - Duplicate detection in `parallel_disc::prepare` canonicalizes both `drive_id` and `source` paths to the underlying disc root so submitting a drive by `drive_id` and the same disc by `.../VIDEO_TS` is rejected as a duplicate.
  - Both `parallel_disc::prepare`, `Job::new`, and `Job::run` attach the resolved `Drive` so folder-path submissions participate in `reader_lock(&drive)` serialization and `drives().contains(&drive)` media-change checks.

## Preview Audio (`src/preview_audio.rs`)

- Decodes MPEG-2 Program Stream audio (AC-3, MP2, and 16/20/24-bit DVD-Video LPCM at 48 kHz and 96 kHz) in pure Rust.
- Preview audio statistics duration is runtime-configurable via `--preview-audio-stats-ms` and `audio.preview_stats_duration_ms` (`0` = unlimited, no fixed 30,000 ms cutoff).

## Reference Values for Numeric Bounds and Format Constants

Every fixed numeric bound or format constant in this feature corresponds to an exact specification or data-type boundary:

| Location | Constant / Bound | Exact Reference |
| --- | --- | --- |
| `src/disc.rs` (`mounted_volume`) | `32 * 2048` (`65,536` bytes) | 32 × 2,048-byte logical sectors (DVD-Video Part 3 / ISO 9660 / UDF); matches `linux_volume` in `src/linux_drives.rs` for identical cross-platform drive keys. |
| `src/parallel_disc.rs` (`drive_hash` / `drive_tag`) | 64 hex chars (no truncation) | Full FIPS 180-4 256-bit SHA-256 digest (32 bytes = 64 hex digits); no path-component or hash truncation. |
| `src/parallel_disc.rs` (`update_config`) | `height` ∈ `{0, 1080, 2160}` | Supported disc output height enum (`0` = source, `1080` = 1080p HD, `2160` = 2160p UHD) matching `queue::Config::validate`. |
| `src/preview_audio.rs` (`db`, `norm_db`) | `-96.0` dBFS for exact zero | 16-bit PCM silence floor (≈ 6.02 dB/bit × 16 bits, AES17) matching existing `PreviewAudio::db(0)` compatibility behavior. |
| `src/preview_audio.rs` (`update_peak_norm`, `record_preview_f32`) | `min(1.0)` | Digital full-scale ceiling `1.0` = `0 dBFS` (AES17 / IEC 61606-3). |
| `src/preview_audio.rs` (`record_preview_f32`) | `clamp(-32768.0, 32767.0)` | Exact signed 16-bit two's-complement PCM range `i16::MIN..=i16::MAX` (`-2^15..=2^15 - 1`). |
| `src/preview_audio.rs` (`scaled_peak_u32`) | `clamp(1, 32768)` | Exact non-zero 16-bit full-scale magnitude range `1..=|i16::MIN|` (`2^15 = 32,768`). |
| `src/preview_audio.rs` (`measure_dvd_lpcm_batch`) | `32768.0`, `524_288.0`, `8_388_608.0` | Exact two's-complement full-scale denominators `2^15` (16-bit), `2^19` (20-bit), `2^23` (24-bit) per DVD-Video Part 3 §4.4.3.2. |
| `src/preview_audio.rs` (`preview_mpeg_ps_audio_with_options`) | `48_000` / `96_000` Hz, `1536` samples | DVD-Video Part 3 §4.4.3.2 LPCM sample rates (48 kHz, 96 kHz); ATSC A/52 §5.3 AC-3 syncframe length (6 blocks × 256 = 1,536 samples). |
| `src/queue.rs` (`JobScheduler::register_batch`) | `requested.max(1).min(limit)` | Enforces positive worker count (`>= 1`) and explicit pool capacity `limit` on bounded `JobScheduler::new(limit)` pools; `JobScheduler::unbounded` imposes no upper bound on explicit batch requests. |
| `src/queue.rs` (`lock_reader`, `acquire_inner`), `src/parallel_disc.rs` (`run_sync_with_scheduler`) | `Duration::from_millis(100)` | Cancellation-check wake cadence matching `Job::check` (`src/queue.rs`). |
