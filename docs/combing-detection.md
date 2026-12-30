# Combing detection

Open **Operations → Combing detection** and choose a video. **Analyze** returns a list of affected frames. **Preview** also writes a full-length movie. Red outlines mark combing and cyan outlines mark blended fields. A clean movie has no outlines. Both actions can save the same results as a JSON file.

Use the second controls page for the remaining region and detector settings. Select **Cancel analysis** to stop a run. Replacement applies only to the current run. Keep the source, preview and report at distinct paths.

## Command line and served operations

```sh
disc-library --combing-detection analyze '{"source":"capture.mov","sensitivity":0.75,"min_duration_ms":60,"report":"fields.json"}'
disc-library --combing-detection preview '{"source":"capture.mov","output":"field-review.mp4","artifacts":"both","region_x":40,"region_y":24,"region_width":640,"region_height":400,"outline_width":2,"workers":4}'
disc-library --settings-set combing_detection.min_pixels=12
```

The served tool is `combing_detection`. Supply the same JSON object with `"action":"analyze"` or `"action":"preview"` in `tools/call` arguments. Omitting the action selects preview if an output is supplied and analysis otherwise. A running served request observes `notifications/cancelled` for its request ID.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Local video path |
| `report` | Omitted | Optional JSON destination |
| `output` | Preview only | Annotated MP4 or MOV destination |
| `overwrite` | false | Permit replacement of existing regular files |
| `artifacts` | both | both, combing, or blended_fields |
| `sensitivity` | 0.6 | 0 to 1. Higher values admit weaker contrast and more unequal exposure mixtures. |
| `motion_threshold` | 0 | Minimum temporal change as a fraction of the luma range. Set above zero to suppress stationary line patterns. |
| `region_x`, `region_y` | 0 | Left and top offsets in source pixels |
| `region_width`, `region_height` | 0 | Analysis extent in pixels. Zero extends to the corresponding picture edge. |
| `min_pixels` | 8 | Minimum connected samples in each region, at least one |
| `tracking_radius` | 4 | Maximum distance between nearest pixel coordinates on each axis when matching like regions across adjacent frames. Zero requires overlapping boxes. |
| `min_duration_ms` | 0 | Minimum continuous duration in whole milliseconds, including the final frame interval |
| `outline_width` | 2 | Width of the inward preview outlines in pixels, at least one |
| `workers` | 0 | Zero uses all available logical CPUs. A positive count sets the worker pool size. |

The settings registry stores the tuning fields individually under `combing_detection.` and as an operation defaults document. Explicit requests override saved settings. Paths, action and replacement consent belong to each request.

## Reading the results

Frames and pixel coordinates start at zero. Each item in `findings` gives its display frame number, presentation timestamp and frame duration in milliseconds. For exact comparisons, `pts_ticks` is relative to the first displayed picture, `duration_ticks` is the interval length and `timescale` is ticks per second. `first_timestamp_ms` accounts for initial movie edits. The region list uses absolute source coordinates and includes the artifact class, connected sample count, peak normalized contrast and the matching run's start, exclusive end and duration. Multiple independent regions can occur in the same frame.

The comb test compares opposite-field extrema with same-field continuity over five rows. The blend test estimates an exposure mixture between distinct neighboring pictures and looks for spatially displaced edges or both flanks of an intermediate plateau. Repeated exposures retain every source timestamp. The analysis window stays inside the selected region. The comb test needs five rows and a temporal blend needs distinct pictures on both sides. Fine horizontal textures can resemble stationary combs. Intentional dissolves and multiple exposures can resemble field blends. Review the boxes before deciding whether to restore the source.

The preview uses independent pictures at source dimensions. Lossless intra encoding can produce large files. The ISO movie path copies sound packets and preserves display timing, edit lists, track languages, colour information and aperture. Other input containers use the shared precision reader and movie writer. Compatible Matroska audio packets pass through and decoded audio is written as PCM. The preview is a review copy. It does not deinterlace the source.

## Research references

- [Detecting and Mapping Video Impairments](https://live.ece.utexas.edu/research/VIDMAP/VIDMAP.html) describes spatial maps of interlacing artifacts without a reference movie. This operation retains source-resolution connected regions and reports evidence per frame.
- [Field matching and local comb metrics](https://github.com/pinterf/TIVTC/blob/master/Doc_TIVTC/TFM%20-%20READ%20ME.txt) separates pixel contrast from the amount of localized evidence required for a decision. The detector exposes sensitivity and a connected pixel minimum independently.
- [Semi-automatic Registration of Videos](https://madoc.bib.uni-mannheim.de/31079/1/Schaber_2010a.pdf) discusses estimating blending ratios and testing on constructed blends. The detector uses unequal as well as equal temporal mixtures without requiring a reference movie.
- [A Metric for Video Blending Quality Assessment](https://pubmed.ncbi.nlm.nih.gov/31796407/) considers ghosting and temporal coherence. Spatial edge checks distinguish ghost contours from simple brightness changes.
