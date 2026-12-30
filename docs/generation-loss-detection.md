# Generation loss detection

Open **Operations → Generation loss detection**, select a video and choose **Analyze video**. Start with the full range and the default sensitivity. Review the affected shots, especially those marked as possible double encodes. Use the shot pages to compare frame ranges, quantizers, severity and filter strengths.

The analysis reads the source without modifying video, audio, timing, colour information or other streams. It returns a report. To keep a separate copy, enter a JSON path in **Report**. **Replace report** applies only to that run. Cancellation and failed analysis leave an existing report unchanged.

## Command line and served requests

For example, to examine frames 240 through 599, run

```sh
disc-library --generation-loss-detection analyze '{"source":"transfer.mp4","frame_start":240,"frame_count":360,"sensitivity":60,"workers":4,"output":"transfer-shots.json"}'
```

The served tool `generation_loss_detection` accepts the same object directly or under `input`. The action `analyze` is optional. Use `--settings-set generation_loss_detection.sensitivity=60` for a standing preference. Explicit request values override saved values. The operation name, input and output paths, and overwrite consent stay out of saved defaults.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Video file. The first video track is inspected |
| `frame_start` | 0 | First displayed frame, counting from zero |
| `frame_count` | 0 | Zero means through the end. A longer range ends at the last available picture |
| `sensitivity` | 50 | 0–100. Larger values flag weaker evidence. Measurements stay the same |
| `cut_threshold` | 30 | 0–100. Minimum combined change in luma histogram and pixels to open another shot |
| `min_repetitions` | 3 | Minimum recurring prediction peaks. At least three peaks establish two intervals |
| `workers` | 0 | Automatic CPU parallelism. A positive count requests that many analysis workers |
| `yolo` | false | Use all available CPU resources and lift software memory limits. An explicit worker count still applies |
| `output` | Empty | Optional path ending in `.json` |
| `overwrite` | false | Allow atomic replacement of an existing report |

## Reading the result

Frame and tick intervals include their start and exclude their end. The array `affected_shots` holds zero-based indexes into `shots`. The panel numbers shots from one. Divide a tick by `timescale` to obtain seconds from the first video presentation. ISO media tracks use their composition timestamps, Matroska uses block timestamps in milliseconds, and elementary or disc MPEG-2 uses the sequence rate with field repeats. Decoding may begin earlier for references. Measurements only cover the selected range.

The scanner accepts AVC, HEVC and AV1 in MP4, MOV and Matroska, and MPEG-2 elementary, program and transport streams. Decoder support depends on the stream profile. Analysis of indexed movies requires a displayed picture per sample. Use the reported `quantizer_unit` when comparing shots. AVC counts coded macroblock QPs, HEVC counts minimum coding block QPs, AV1 reports the displayed frame header base index, and MPEG-2 counts coded macroblock quantizer scales, including scale changes within a slice. A missing distribution has a null mean. Quantizer numbers from different codecs have different meanings.

- **Prediction** records current keyframes and intervals and measures recurring peaks between them. The detector compares like picture types within a GOP, using coded sizes, decoded change and available skip, prediction, residual and motion data. A regular current keyframe interval alone provides no evidence of an earlier pass.
- **Quantization** includes the observed histogram and its mean and standard deviation. For AVC and MPEG-2 the scanner groups absolute luma AC levels by QP, prediction mode and transform size before inverse quantization. It looks for repeated peaks above the local background and counting noise. A second check measures directional AC terms in decoded 8×8 blocks. The reported periods describe histogram spacing or frame spacing, according to their section.
- **Damage** measures excess discontinuity across 4, 8 and 16 pixel grids relative to interior differences and oscillations near strong edges. Values are expressed in 8-bit-equivalent luma levels. Higher-depth pictures retain their native samples through measurement. Severity ranges from 0 to 100. A shot can have visible damage without evidence of a second encode.
- **Advice** always preserves an original stream copy. Filter percentages are starting points for a separate restoration preview. Compare edges and fine texture with the original before rendering. Recompression cannot recover discarded detail.

## How the scores work

Each shot starts at the selected range boundary, a change in geometry or sample depth, or a cut. The cut measure is 100 times the geometric mean of the normalized luma histogram distance and mean absolute pixel change. This suppresses cuts caused by small brightness shifts across histogram bins.

For a shot, let `E` be the largest of the three mean grid excesses, `T` the mean interior gradient and `R` the mean edge ripple. Blocking is `B = E / (E + 2 + T/2)` and ringing is `G = R / (R + 2)`. Severity is `100 × (1 − (1 − B)(1 − G))`. When a shot needs attention, the suggested filter percentages are the rounded values of `100B` and `100G`.

The coefficient test considers the first 63 nonzero magnitudes. It requires at least two regularly spaced peaks that exceed neighboring bins by more than the estimated counting noise. The prediction test looks for recurrent peaks in coded size accompanied by increased coding activity or decoded change. A shot needs at least one of these signals to receive a nonzero double compression score. The decoded AC histogram and measured damage can strengthen that score. In HEVC and AV1, which expose quantizers and decoded pixels without coded AC histograms here, the prediction test supplies this signal.

| Sensitivity | Minimum double compression score | Minimum severity |
| --- | ---: | ---: |
| 0 | 85 | 65 |
| 50 | 50 | 37.5 |
| 100 | 15 | 10 |

The thresholds vary linearly between these values. Either threshold marks the shot as affected. Only the first marks suspected double compression.

These are no-reference indicators. The double compression score is a heuristic index. It cannot establish the exact number of generations or certify edit history. Similar quantizers, aligned GOPs, frequent cuts, resizing and short samples can hide evidence. Repeated motion, graphics with a regular grid, textured edges and animation can imitate it. Check the measurements and neighboring shots before acting.

## Research references

[Prediction Residue Analysis in MPEG-2 Double Compressed Video Sequences](https://arxiv.org/abs/1906.07003) explains the effects of prior picture type and quantization dead zones on prediction residuals. [Generalized Variation of Prediction Footprint](https://doi.org/10.1109/TIFS.2019.2951313) motivates separating B pictures and including motion. [Detection of Double-Compressed H.264/AVC Video](https://www.mdpi.com/2073-8994/9/12/313) examines periodic coded sizes and skip counts.

[Localization through GOP Size and Double Quantization Analysis](https://iris.polito.it/bitstream/11583/2519718/1/2519718.pdf) motivates separate quantizer populations and local analysis. [Statistical H.264 Double Compression Detection Based on DCT Coefficients](https://ieeexplore.ieee.org/abstract/document/9672136) discusses conditioning coefficient statistics on QP. The scanner uses its own peak comparison and evidence combination. The papers' accuracy figures do not transfer to these scores.

[A No-Reference Blocking Artifact Measure for Adaptive Video Processing](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2005/defevent/papers/cr1042.pdf) motivates comparing boundary energy with intervening positions. [No-Reference Image and Video Quality Assessment](https://doi.org/10.1186/1687-5281-2014-40) surveys edge ringing, texture masking and the limits of blind quality measures.
