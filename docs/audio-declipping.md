# Audio declipping

Open **Operations → Audio declipping**. Use **Analyze** to inspect the number
of clipped runs of each polarity and the proposed attenuation. **Repair**
writes a separate recording. Start with a threshold just below the measured
flat tops. Raise sensitivity gradually if the tops are uneven. A lower
threshold and wider tolerance can also select undamaged peaks.

The same request works in the operations panel, through the served
`audio_declipping` tool and from the command line.

```sh
disc-library --audio-declipping '{"action":"analyze","source":"capture.wav"}'
disc-library --audio-declipping '{"source":"capture.wav","output":"repaired.wav","threshold":0.96,"negative_threshold":0.92,"sensitivity":0.15,"min_run":3,"headroom_db":2,"max_lift_db":9,"workers":4}'
disc-library --audio-declipping '{"source":"session.mp4","output":"repaired.mp4","track":0,"resource_mode":"performance"}'
disc-library --settings-set 'audio_declipping={"headroom_db":1.5,"min_run":3}'
```

| Field | Default | Meaning |
| --- | --- | --- |
| action | render | `analyze` predicts the result without writing a file. |
| source | required | Recording to read. |
| output | required for render | Destination file, distinct from the source. |
| track | all | Zero-based soundtrack in file order. Channels are always retained. |
| threshold | 0.99 | Positive full-scale magnitude. 1 includes the highest integer code. |
| negative_threshold | follows threshold | Magnitude for the negative side. Enter a positive number. |
| sensitivity | 0 | 0 selects identical local maxima, 1 includes the full above-threshold excursion. |
| min_run | 2 | Minimum consecutive samples in one channel. Set 1 to include isolated peaks. |
| headroom_db | 1 | Nonnegative margin below full scale after reconstruction, measured at sample instants. |
| max_lift_db | 12 | Positive soft limit on peak growth above the observed plateau. |
| workers | 0 | Automatic uses available logical CPUs. A positive value requests that many workers. |
| resource_mode | auto | Inherit the current budget or select standard, performance or yolo. |
| overwrite | false | Permit atomic replacement of a regular destination file for this render only. |

Save detector, headroom and resource preferences with `--settings-set`.
Paths, track selection, action and overwrite consent belong to each invocation.
Explicit values override saved preferences. The report includes per-track
frame counts, sample rates, channels, run counts, gain, pre-quantization
peaks, worker participation and the vector engine that executed the work.
In analysis mode the repair counts are estimates for a render with the same
settings.

## Signal and delivery

Within a same-polarity excursion from threshold T to maximum magnitude P,
the detector accepts consecutive magnitudes at least
`T + (P - T) × (1 - sensitivity)`. A worker owning the first sample follows
the excursion across partitions. Each run is then reconstructed from the
original channel on both sides. A cubic Hermite curve between the
neighboring samples is the baseline. When its parabolic lower envelope
dominates the run — more than half of the interpolated samples fall below
the observed plateau — the curve is replaced by a discrete minimum-
curvature smoothing spline anchored to the real shoulder samples. The
spline minimizes the summed squared second differences subject to the
clipping measurement box `[peak, peak + bound]`: pass 1 solves the
unconstrained pentadiagonal normal equations `H x = b` (`H = D_2^T D_2 +
sqrt(eps) I`) via banded LDL^T factorization in O(n) time, and if any sample
falls outside the box, Mehrotra's primal-dual predictor-corrector
interior-point method refines the exact convex box-constrained quadratic
program using one O(n) banded LDL^T factorization per Newton step and
reusable per-worker workspace arrays. Refinement carries no artificial
iteration cap and stops when both the complementarity gap and dual
stationarity residual reach `sqrt(eps)`, keeping every repaired sample
inside the measurement box in subquadratic time. The excess is compressed
smoothly toward the requested lift limit. File edges use a mirrored
shoulder. An entirely saturated channel supplies no shoulder and is
reported as unresolved. Long or severely damaged peaks are estimates and
listening remains important.

The Hermite, curvature and mapping kernels are dispatched at runtime among
scalar, SSE2, AVX2+FMA, AVX-512 and NEON variants, detected once per
process. No single instruction extension is a baseline requirement: a
kernel that is unavailable, incompatible or disabled falls back to
deterministic scalar arithmetic, and the per-track report records which
engine executed the work. Result assembly is deterministic as well: every
partition's changes merge in partition order, so one worker and many
workers produce the same file. The per-track `workers_used` field reports
actual thread participation from the shared scheduler or scoped pool —
including `1` when the scheduler falls back to serial execution or runs
nested — rather than echoing the requested count. Before processing a
track, the operation reserves the exact peak workspace upper bound
(`peak_workspace_bytes`: edit list capacity plus the 8 exact-reserved
per-run solver/curve `f64` arrays = 96 bytes/sample on 64-bit platforms)
alongside the sample buffer under the active R16 memory budget.

The gain for a changed track is the smaller of unity (`1.0`, 0 dB, so
headroom only attenuates and never amplifies) and
`10^(-headroom_db / 20) / reconstructed_peak`. This preserves the relative
levels of all channels and avoids clipping the reconstructed waveform at
the old ceiling. A track with no repair receives unity gain. The measurement
does not include intersample peaks.

For WAV and RF64, use a WAV destination to keep the sample encoding, channel
mask, cue points and other chunks. PCM AVI, MOV and Matroska recordings can
retain their original sound packet layout. Preserve the source movie
container. For compressed MP4 and MOV sound, changed tracks use lossless
24-bit ALAC. The picture, other streams, track edits, picture timing and
playback descriptors pass through the movie sample tables. Changed compressed
Matroska tracks use 32-bit floating-point PCM with the original block
timestamps. AAC and ALAC use the decoded sample count of each block, so a
pause in the recording remains a pause. For codecs decoded as a single
stream, block boundaries follow frame counts or the recorded clock.
Standalone audio decoded
by the shared readers can be delivered to WAV, FLAC, ALAC, AIFF, AIFC,
MKA or MOV subject to that format's channel and track support. Use a
lossless destination when the input was lossy.

The operation expects complete audio frames and seekable files. Fragmented
movies without a complete sample table, open-ended Matroska clusters that
need repacking, and segmented AVI files are outside the supported layouts.
Render stages a new file beside the destination. A cancelled render or a
format or timing error discards that file before publication.

## Default values and numeric bounds

The four numeric defaults come from in-house measurements, not from the cited
literature. The unit test `audio_declipping_documented_defaults_measure_as_intended`
in `src/audio_declipping.rs` reproduces each measurement on synthetic material
with the shipped defaults:

| Field | Default | In-house measurement |
| --- | --- | --- |
| threshold | 0.99 | A tone hard-clipped at 0.99 is detected as exactly its above-threshold samples, one run per polarity per period; unclipped material peaking at 0.98 produces no runs. |
| min_run | 2 | Isolated single-sample exceedances are excluded, while the same spikes are included at `min_run` 1 and true plateau runs are unaffected. |
| max_lift_db | 12 | The reconstruction stays inside the observed plateau times 10^(12/20), and its error meets the shipped cubic-Hermite baseline on the same material. |
| headroom_db | 1 | The delivered peak is held at 10^(-1/20), one decibel below full scale, whenever reconstruction exceeds it. |

Every fixed numeric bound, clamp, and truncation in the implementation cites
its exact standard or published source:

| Constant / Bound | Value | Reference |
| --- | --- | --- |
| Curvature ridge & KKT tolerance (`SQRT_EPSILON`) | `2^-26` (`1.4901161193847656e-8`) | IEEE 754-2019 binary64 `sqrt(f64::EPSILON)` (`eps = 2^-52`); bounds Hessian condition number below `16 / sqrt(eps)` and sets Schur-complement pivot lower bound and KKT residual tolerance. |
| Interior-point boundary factor (`MEHROTRA_TAU`) | `0.995` | Nocedal & Wright, *Numerical Optimization*, 2nd ed. (2006), §14.2 p. 409 & §16.6 Algorithm 16.4 (citing Mehrotra 1992); centering ratio `sigma = (mu_aff / mu)^3` clamped to `[0, 1]` per §14.2 p. 411. |
| Attenuation ceiling | `1.0` (0 dB) | Unity gain so headroom attenuation never amplifies a track whose reconstructed peak already fits below target headroom. |
| Sensitivity range | `[0.0, 1.0]` | Normalized plateau fraction from exact local maximum (`0`) to full above-threshold excursion (`1`). |
| Signed integer PCM quantization clamp | `[-2^(b-1), 2^(b-1) - 1]` | Two's-complement signed integer PCM range for `valid = b` bits (RIFF WAVE / ITU-T PCM). |
| Lossless 24-bit round-trip verification tolerance | `2 / 8388608` (`2 × 2^-23`) | 2 LSBs of signed 24-bit integer PCM (`1 LSB = 2^-23 = 1 / 8388608`) for ALAC / lossless audio verification. |
| Wave format header read limit | `40` bytes | `WAVEFORMATEXTENSIBLE` struct size (`16 + 2 + 22 = 40` bytes, RFC 2361 / Microsoft Multimedia specification). |
| MP4 `AudioSampleEntry` sample-rate ceiling | `65535` (`u16::MAX`) | ISO/IEC 14496-12 §12.2.3 16.16 unsigned fixed-point `samplerate`; higher rates are stored verbatim in the `alac` cookie. |
| MP4 decoded sample truncation | `round(duration_ticks × rate / timescale) × channels` | ISO/IEC 14496-12 `mdhd`/`stts` presentation duration; removes encoder priming/padding beyond the declared timeline. |
| Matroska fixed codec frame sizes | AC-3 `1536`, MPEG-1 L1 `384`, L2/L3 `1152`, MPEG-2 L3 (`<= 24 kHz`) `576` | ATSC A/52 (AC-3), ISO/IEC 11172-3 (MPEG-1), ISO/IEC 13818-3 (MPEG-2). |
| Matroska EBML finite element size limit | `< 2^56 - 1` | RFC 8794 (EBML): 8-octet VINT all-ones (`2^56 - 1`) is reserved for unknown size. |
| Matroska unlaced block header length | `1..=11` bytes | RFC 9559 (Matroska): TrackNumber VINT (`1..=8` B) + relative timestamp (`2` B) + flags (`1` B). |

Two further unit tests measure the reconstruction itself:
`audio_declipping_curvature_reconstruction_meets_the_hermite_baseline`
compares the refined spline against the shipped Hermite baseline on an
asymmetric clipped waveform, and
`audio_declipping_curvature_reconstruction_refines_long_damaged_runs`
measures box containment on a long damaged run.

## Research references

- [Clip Fix manual](https://manual.audacityteam.org/man/clip_fix.html)
  describes interpolating clipped regions and reserving amplitude for the
  restored peaks. This operation derives attenuation after reconstruction
  and allows asymmetric thresholds.
- [An Efficient Algorithm for Clipping Detection and Declipping Audio](https://musicinformatics.gatech.edu/wp-content_nondefault/uploads/2016/09/Laguna_Lerch_2016_An-Efficient-Algorithm-For-Clipping-Detection-And-Declipping-Audio.pdf)
  distinguishes hard and soft clipping and discusses the tradeoff between
  sample-level detection and false positives. The sensitivity and run-length
  controls expose that tradeoff.
- [A Constrained Matching Pursuit Approach to Audio Declipping](https://elad.cs.technion.ac.il/wp-content/uploads/2018/02/ICASSP_2011_Audio_Declipping.pdf)
  motivates retaining polarity and the lower bound on magnitude while
  preserving reliable samples. The implementation applies those constraints
  to local time-domain interpolation.
- [A Phase-Aware Audio Declipping Method Using BandSplit Recurrent Neural
  Networks](https://pure.seoultech.ac.kr/en/publications/a-phase-aware-audio-declipping-method-using-bandsplit-recurrent-n/)
  (2026) reports objective quality gains in DNSMOS P.835 OVRL from band-split
  recurrent processing. This operation addresses the same capability without
  a trained network: reconstruction moves beyond local interpolation to a
  global curvature-regularized spline refined against the clipping
  measurement model. The reference's network scores are not reproduced here
  and the two methods are not directly compared; the in-house measurements
  above quantify the spline against this operation's own Hermite baseline.
- [Learning to Reconstruct from Saturated Data: Audio Declipping and
  High-Dynamic-Range Imaging](https://arxiv.org/abs/2602.22279) fits a
  reconstruction to the clipped measurements themselves. The minimum-
  curvature spline and its box-constrained interior-point refinement apply
  the same principle deterministically: a smoothness prior fitted to the
  measurement model, with no trained parameters. Equivalence with the
  reference is not established or claimed; the measurements above cover this
  operation's own baseline only.
- S. Mehrotra (1992), "On the Implementation of a Primal-Dual Interior Point
  Method", *SIAM Journal on Optimization* 2(4):575–601; J. Nocedal & S. J.
  Wright (2006), *Numerical Optimization*, 2nd ed., Springer, §14.2 & §16.6
  (Algorithm 16.4): primal-dual predictor-corrector interior-point method
  applied to the banded pentadiagonal box-constrained curvature QP.
