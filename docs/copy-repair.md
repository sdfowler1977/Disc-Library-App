# Copy Repair (`copy_repair` / `verified_copy_repair`)

Copy repair recovers damaged media files or disc folders from user-selected
candidate copies through the shared CLI, MCP/RPC, settings registry, and
Operations panel. Both `copy_repair` and its `verified_copy_repair` route
execute the same engine in `src/copy_repair.rs`.

## Repair Proof Rules

No differing region is ever overwritten without verifiable proof. A single
unproven candidate difference and a candidate's own self-asserted `.sha256`
sidecar never grant repair authority.

Every repaired region carries one of three explicit proofs:

1. `source_digest` — Whole-file 256-bit SHA-256 verification against an
   expected digest tied to the source (`expected_sha256` request field for a
   single file, or `<source>.sha256` beside the source file), per **NIST FIPS
   180-4** (§1, §6.2). If the source already matches its expected SHA-256
   digest, every comparison block is reported `intact` and no candidate may
   overwrite it.
   A candidate's adjacent `<copy>.sha256` file is never trusted because an
   arbitrary corrupted file can carry a self-consistent checksum.
2. `consensus` — Strict multi-copy majority voting where at least two distinct
   physical candidate files (deduplicated by OS file identity — `(dev, ino)` on
   Unix and `(volume_serial_number, file_index)` via
   `GetFileInformationByHandle` on Windows — so hard links, symlinks, or path
   aliases cannot double-vote, and excluding the source itself) agree on the
   replacement block's SHA-256 digest and strictly outvote both the source and
   every competing candidate value, with no ties (Triple/N-Modular Redundancy
   majority voting: von Neumann 1956; Lyons & Vanderkulk 1962, *IBM J. Res.
   Dev.* 6(2), 200–209).
3. `media_decode` — For MPEG-2 streams (`.mpg`, `.mpeg`, `.m2v`, `.m2p`,
   `.mpv`, `.vob`, `.evo`), per-region verification through the built-in
   **ISO/IEC 13818-2** resilient MPEG-2 decoder (`Mpeg2Reader::resilient()`).
   An already cleanly playable source is never altered. When the source has
   measured decode damage, each single-copy differing region is verified
   individually (with leave-one-out pruning for coupled regions) and accepted
   only if replacing it strictly improves measured decode integrity with zero
   regressions.

When `action` is `repair`, a file or folder run that verifies zero repairable
regions fails truthfully without creating or modifying the output.

## Numeric Bounds and Standards References

Every fixed numeric parameter bound and constant in `src/copy_repair.rs`,
`src/settings_registry.rs`, and `src/operation_contract.rs` derives from a
published standard or mathematical definition:

| Constant / Bound | Value | Reference |
| --- | --- | --- |
| `DEFAULT_BLOCK_SIZE` | `2048` bytes | **ECMA-119 (5th ed.) / ISO/IEC 9660:2023 §7.1.2** (optical disc logical sector size) |
| `MIN_BLOCK_SIZE` | `1` byte | Smallest positive integer byte count that partitions a file (`ceil(size / block_size)`; division by `0` is mathematically undefined). No upper cap. |
| `MIN_IO_CHUNK` | `1` byte | Smallest non-zero byte buffer required for `Read::read` to make forward streaming progress (paired comparison buffers require `2` bytes so each half is `>= 1` byte). |
| `MIN_MATCH_PERCENT`, `DEFAULT_MIN_MATCH_PERCENT` | `51`% | Smallest whole percentage strictly greater than `50%` (`> 1/2`), mathematical strict-majority quorum (von Neumann 1956, *Automata Studies*; Lyons & Vanderkulk 1962, *IBM J. Res. Dev.* 6(2), 200–209; Boyer & Moore 1991, *MJRTY*). Pre-filter only when no source SHA-256 digest matches. |
| `MAX_MATCH_PERCENT` | `100`% | **ISO 80000-1 §6.5.5** (`100% = 1`, unity) |
| `consensus` quorum | `>= 2` distinct physical copies | Strict majority over the source (`source_votes >= 1`) and every competing candidate value requires at least `2` agreeing distinct physical candidate copies (von Neumann 1956; Lyons & Vanderkulk 1962). |
| `workers` | `0` (auto) or `>= 1` (uncapped) | `0` selects measured host parallelism per R4/R16: Standard `(cores / 2).max(2).min(cores)`, Performance `cores.saturating_sub(1).max(1)`, YOLO `cores`. Any explicit `workers >= 1` is honoured verbatim without an upper cap. |
| `SHA256_BYTES` / `SHA256_HEX_CHARS` | `32` bytes / `64` hex chars | **NIST FIPS 180-4 §1, §6.2** (SHA-256 256-bit message digest) |
| `MAX_UTF8_CHAR_BYTES` | `4` bytes | **RFC 3629 §3**, **The Unicode Standard §3.9** (maximum UTF-8 codepoint sequence length) |
| `MAX_U64_DECIMAL_DIGITS` | `20` chars | Base-10 digit width of `u64::MAX` (`18446744073709551615`) |
| `REPORT_OBJECT` (`11` entries) | `11` entries/node | Rust standard library `alloc::collections::btree::node::CAPACITY` (`2 * B - 1 = 11` for `B = 6`) used by `serde_json::Map` (`BTreeMap`) |

Streaming I/O buffer sizes follow `BudgetPolicy::runtime_limits().io_chunk_bytes`
from `src/memory_budget.rs`, `.sha256` sidecar streaming uses Rust's standard
library `std::io::BufReader` (with no custom fixed chunk constant), and
explicit `block_size` and `workers` values carry no arbitrary upper caps.
`agreement_percent` is reported at full `f64` precision without decimal
rounding.

## Operations Panel Display

Both `copy_repair` and `verified_copy_repair` render structured, paginated
reports in the Operations panel (`src/ui_operation_tab.rs`):

- Headline summary with action, target kind, write state, block totals
  (`repaired`, `intact`, `unrecoverable` of `total`), bytes recovered, and
  repaired file count (for folder repairs).
- Source and output paths, plus a `Settings:` summary line reporting the
  comparison block size (`block_size` in bytes, displayed as
  `comparison block <N> B` in the panel), minimum match percentage, worker
  count, and resource mode.
- Warnings, notes, and media verification metrics.
- Every scanned candidate copy with agreement percentage, coverage, source
  digest status, and reason.
- Every region (and for folder repairs, every file and its regions) with byte
  range, state, proof (`source_digest`, `consensus`, `media_decode`), donor,
  and reason, navigable via the panel's `Back` / `Next` pagination controls.
