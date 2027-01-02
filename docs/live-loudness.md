# Live loudness and recording timing

## Speaker positions

Open **Operations → Live voice chain** and choose a preset before editing
**Speaker positions (JSON)**. Enter one object per rendered PCM channel in
interleaved order. For example, a pair of side speakers uses

```json
[{"azimuth_degrees":-90,"elevation_degrees":0},{"azimuth_degrees":90,"elevation_degrees":0}]
```

The panel sends the array as `voice_loudness_channel_positions`. Leave it
blank to inherit the configured layout. Enter `[]` to use channel order
for this operation. The Studio filter uses `loudness_channel_positions` inside
each source. A missing position or an invalid angle gives a local error.

## Measurement references

| Quantity | Reference and exact value |
| --- | --- |
| Channel coordinates | A full turn is 360°. Listener-relative azimuth runs from −180° to +180° and elevation from the lower pole at −90° to the upper pole at +90°, inclusive. Each declared layout needs at least one position and exactly one per channel. |
| Speaker weights | ITU-R BS.1770-6 Annex 3 Table 7 gives 1.41 for absolute azimuth 60° through 120° inclusive and absolute elevation strictly below 30°. Other main speakers have weight 1.00. LFE has weight 0 for loudness and remains in peak measurement. Annex 4 records the rendering algorithm and loudspeaker configuration. |
| Implicit layouts | The Studio PCM order in `measurement_weights` covers 1–3 front channels, quad with two fronts, 5.0 with three fronts, and 5.1 through 7.1 (6–8 channels) with LFE at index 3 counting from zero. Remaining surrounds have weight 1.41. Further layouts require positions and have no fixed channel cap here. |
| Undocumented layouts | A channel mask a header declares always wins. Past the published 1–8 order an undeclared layout has no documented surround and no named LFE, so ReplayGain 2.0 and ITU-R BS.1770-4 Annex 1 weight every channel 1.0 and `undocumented_measurement_weights` returns one such weight per channel: nothing is down-weighted and no channel is dropped. Measuring a sum rather than a mean is why nine identical channels read 10 log10(9) ≈ 9.54 LU above the same tone on one channel. ReplayGain reports the treatment as `channel_weighting` beside the measurement; `undocumented_channels=require_layout` is the one setting that keeps refusing such a track. |
| Integration | EBU Tech 3341 (2023) §2.2 defines momentary loudness (`M`) as an ungated sliding 400 ms rectangular window. Live momentary windows count `round(rate × 400 / 1000)` complete PCM frames, at least one frame, the smallest nonempty processing unit. Momentary meter readings report every finite level including sub−70 LUFS signals and return `None` only before 400 ms accumulate or on digital silence (zero energy). BS.1770-6 Annex 1 applies the −70 LUFS absolute gate (and −10 LU relative gate) to integrated loudness; the live normalizer also retains the −70 LUFS programme gate for gain targeting so silence or sub-gate noise holds the last gain. Sample rate and channel count must both be positive, and partial PCM frames (`samples.len() % channels != 0`) are refused with a scoped error without mutating samples or state. Large buffers split at most at one 400 ms window boundary so true-peak limiting stays local. |
| Settings | EBU R 128 gives a −23 LUFS target, ±1 LU tolerance for live programmes and −1 dBTP maximum for production. The Studio starts with a 400 ms response. The registry accepts finite binary64 targets from `f64::MIN` through `20 log10(f64::MAX) − 70` LUFS, the representable linear gain at the absolute gate. The finite endpoints are ±1.7976931348623157 × 10³⁰⁸. The ceiling spans `f64::MIN` to digital full scale (0 dBTP). Response spans 0 ms (instantaneous) to `f64::MAX` ms. |
| Peaks | Signed PCM16 has −32768 through +32767 codes. A ceiling in codes is 32768 × 10^(dBTP/20). The lower enabled ceiling wins. The true-peak limiter targets `10^(ceiling_dbtp/20) × LIMITER_GUARD` (`LIMITER_GUARD = 0.985`, about −0.13 dB headroom) so inter-sample peaks stay below the ceiling. Common attenuation ranges from silence (0) to unity (1), taking the minimum allowed by every channel and phase. Maxima start at zero magnitude. A zero peak has no finite logarithm. |
| Interpolation | The shared true-peak kernel has 2 × 16 + 1 = 33 taps. Keep 32 previous samples and the current block. Remove only the temporary 32-sample zero extension. Four taps per unrolled iteration plus the scalar remainder cover all 33. |

## Capture timing

One second is 1000 ms or 1,000,000 µs. Backward timestamps advance the
elapsed clock by zero and elapsed microseconds saturate at the unsigned
64-bit maximum (18,446,744,073,709,551,615). After a cut, advance one
nominal frame. Round elapsed time to the nearest CFR slot, with a half
slot rounding up. A VFR sample runs until the next timestamp and the
last one gets one nominal period.

Live primary audio and stems use the unrounded elapsed compositor timestamp
for drift correction. A 48 kHz source contributes 48 samples per millisecond.
For example, intervals of 68, 87 and 4000 ms yield 199,440 samples at 4155 ms.
At 30 Hz the corresponding final picture is in slot 125, or 126 pictures
counting slot zero. Feeding rounded slots to the drift controller can cause
an incorrect rate adjustment on a long block.

For frame rate N/D and audio rate R, the last required CFR slot count is
`ceil(PCM frames × N / (R × D))`. Count the output of resampling, drift
correction and configured sync delay before packetization. ISO/IEC 14496-3
AAC-LC with frameLengthFlag zero carries 1024 samples per packet. At 48 kHz
and 30 Hz, 26 pictures cover 41,600 samples. Both 41,600 and 41,601 samples
occupy 41 packets (41,984 samples), but only the latter requires picture 27.
A ten-second soundtrack needs 300 slots even when capture supplied only 297.

## Mixer and panel geometry

Studio starts with four visible track slots. Program is track 1, microphone
2 and desktop 3. The first scene source follows at 4. With N application
inputs, track 2 remains microphone, tracks 3 through 2 + N are the
application inputs, and scene sources start at 3 + N. `audio_tracks[].track`,
`source_tracks[].track`, `loudness_meters` keys, GUI strips, and the mute,
solo, and gain controls all address this same mixer track ID space in every
configuration. The dock uses the existing 70 px
strip plus a 16 px reading line when meters are present. The name takes
the remaining nonnegative width after the 56 px gain badge and 6 px gap.
The LUFS button takes 54 px plus 4 px spacing beside the 116 px controls.
The Operations panel's three columns by three rows hold nine fields per page.
The step buttons change target by 0.5 LU, ceiling by 0.1 dB and response
by 50 ms. A decrease stops at 0 ms.

## Verification references

These are fixture sizes and comparison budgets. They impose no limits on recordings.

* The served capture fixture uses a 64 × 64, 25 Hz source, 48 kHz stereo,
  1 kHz tone at 1000 PCM16 codes and 5 s of media for a 3 s take with
  2 s of setup allowance. The capture runs until compositor `pts_ms`
  advances from the first observed recorded frame by 3 s plus one source
  picture period (1/25 s = 40 ms) and verifies both recorded track durations
  are at least 3 s. Stream duration skew is allowed one source picture
  (1/25 s) plus one AAC packet (1024/48000 s). Polls use half
  and quarter blocks (200 and 100 ms). Meter startup shares the Studio
  test RPC read timeout of 120 s, including media decoding. The test
  records the primary program bus with software encoding, monitoring off
  and no secondary speech or replay encodes.
* The quiet-source check requires at least 4 LU below target (−27 LUFS)
  and a peak below −20 dBTP (one tenth full scale). The live tolerance is
  1 LU. The encoded take allows 2 LU for startup and coding and 1 dB of
  peak headroom over −1 dBTP. Side weighting changes energy by 10 log10(1.41)
  LU. The live and rendered comparisons allow 0.7 and 0.8 LU respectively.
  The sub-gate momentary E2E check attenuates the −30.3 LUFS tone by 45 dB
  to ~−75.3 LUFS (within 2 LU, below −70 LUFS) and records lossless 16-bit
  PCM in MKV with `cap.pro.mic_effects=false` (`output.container=mkv`,
  `output.audio_encoder=pcm`, `audio.bit_depth=16`) so the signal survives
  into the recorded take as nonzero PCM rather than being zeroed by the
  default mic noise gate or the lossy AAC-LC MDCT floor. It verifies that
  live momentary readings stay finite, that the decoded MKV PCM carries
  nonzero signal (`max_abs > 1e-4` and true peak between −90 and −70 dBTP,
  not the −120 dBTP silence sentinel), and that the recorded take's
  BS.1770-6 integrated loudness remains gated (`None`).
* The unit fixtures exercise 9, 10 and 11 channels above the implicit 8.
  They compare exact positions at 60°, 120° and 30°, including the 29.999°
  interior and 121° exterior cases. Weight comparisons use 0.05 or 0.1 LU
  and the two-channel energy ratio 10 log10(2) ≈ 3.01 LU allows 0.2 LU.
* The ReplayGain fixtures use a real 48 kHz, 24 000-frame, 1 kHz tone at
  0.25 full scale inside a 16-byte non-extensible `fmt` WAV, so nine and ten
  channels really carry no channel mask. They allow 0.02 LU against the
  10 log10(9) ≈ 9.54 LU rise over the same tone on one channel, and require
  `channel_weighting` to name the mode, the channel count, the weight, the
  dropped-channel count and its reference. A declared nine-position mask
  keeps excluding its LFE channel, and `require_layout` keeps the scoped
  BS.1770 refusal with no output file.
  Sliding momentary tests verify sub-gate (`1e-4` amplitude, ~−83.7 LUFS;
  and 3 PCM16 codes, ~−81 LUFS stereo) ungated readings within 0.2 LU of
  offline momentary loudness, and 100 ms (4,800-frame) hop deltas matching
  exact 400 ms sliding energy ratios (`10 log10(4.75)` and `10 log10(8.5)`
  within 0.3 LU, full `20 log10(4)` within 0.2 LU). Partial-frame checks
  feed 1 and 3 interleaved samples into 2-channel inputs and verify scoped
  refusal with unchanged caller buffers and filter state.
  Tone tests allow 0.2 LU after settling, 0.5 or 0.6 LU offline, 1 LU
  while riding, and 0.5 dB peak error around a −6 dBTP ceiling. The
  application limiter regression test drives a 0.9 full-scale stereo tone
  (above 0.85) against a −6 dB ceiling (`10^(−6/20)` plus `f32::EPSILON` for
  binary32 application blocks and `1 / 32768` for PCM16 source chains). The
  pipeline's eight blocks require over 5 LU improvement, at most 2.5 LU
  target error and at most −0.9 dBTP (0.1 dB above the test ceiling).
* Shared media fixtures use RIFF 32-bit lengths, 56-byte AVI main and
  stream headers, 40-byte bitmap and 16-byte PCM headers, four bytes per
  stereo PCM16 frame, and FLV 24-bit tag sizes with 24 + 8 timestamp bits.
  ISO/IEC 13818-1 uses 90 kHz 33-bit PTS, 16-bit PES lengths (65,535 less
  three header bytes for the program stream), and 188-byte transport
  packets with a four-byte header, 13-bit PID, four-bit continuity and
  up to 184 payload bytes. Adaptation length and flags need two bytes.
  AVC samples have four-byte lengths. ISO/IEC 13818-7 ADTS has a four-bit
  rate index, three-bit channel configuration and 13-bit length including
  the seven-byte header without CRC.