# Speaker diarization

In **Operations**, choose **Speaker diarization** and select a recording or movie. Run once with just a source to review the detected voices and turn times. Speaker numbers start at one in order of first appearance and apply only to that recording. Choose the speakers to export and run again. The source file stays intact.

The command accepts the same fields as the panel. For example, this request labels existing subtitles and exports tracks for the first and third speakers.

```sh
disc-library --speaker-diarization '{"source":"interview.mkv","track":0,"subtitles":"interview.vtt","output":"labeled.vtt","report":"turns.json","tracks_dir":"voices","speakers":"1,3"}'
```

For served RPC, call the `speaker_diarization` tool with the same object as `arguments`. The result includes the total speaker count, selected IDs, segments in sample frames and milliseconds, attributed cues, audio format, clock offsets, files and effective settings. End frames are exclusive. Silence can give an empty analysis. A request for a missing speaker or for new tracks from silence returns an error.

## Files and settings

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Audio or movie file supported by the built-in media readers |
| `track` | 0 | Audio index in file order, starting at zero |
| `subtitles` | Omitted | UTF-8 SubRip or WebVTT file to label |
| `output` | Omitted | Destination ending in `.srt` or `.vtt` |
| `tracks_dir` | Omitted | Directory for one full-length `speaker-N.wav` per selected speaker |
| `report` | Omitted | JSON copy of the returned analysis |
| `speakers` | `all` | All voices or a comma-separated list such as `1,3` |
| `speaker_count` | 0 | Estimate the roster automatically, or enter a known count |
| `sensitivity` | 0.5 | From 0 to 1. Increase to include quieter, less periodic speech |
| `threshold_db` | −58 | Absolute lower bound for the adaptive activity threshold in dBFS |
| `min_speech_ms` | 180 | Minimum duration of a speech region |
| `gap_ms` | 260 | Longest pause to bridge within a region |
| `window_ms` | 1500 | Voice comparison interval. Shorter windows follow quicker exchanges |
| `cluster_threshold` | 1 | In automatic mode, increase to merge voices more readily |
| `switch_penalty` | 0.45 | Increase to discourage brief speaker changes within speech |
| `workers` | 0 | Available CPU cores or an explicit worker count. Each active worker needs at least one analysis frame |
| `resource_mode` | `auto` | Inherit the current policy or choose `standard`, `performance` or `yolo` |
| `overwrite` | false | Allow replacement of regular output files after all exports are staged |
| `ai_assist` | true | Ask configured providers to propose, critique and refine parameter changes. With no provider, report that AI is unavailable and run the deterministic analyzer |
| `ai_proposal_acceptance` | false | Accept a valid refined proposal and rerun the deterministic analyzer with those parameters |

Save non-path defaults with Settings or `--settings-set speaker_diarization.sensitivity=0.65`. A saved JSON object at `speaker_diarization` overrides individual defaults for the keys it contains. Explicit operation fields take precedence. Provide file paths with the operation.

## Interpreting results

Each cue gets the voice with the greatest total overlap. The earliest matching turn breaks a tie. Unmatched cues and those won by an unselected speaker retain their text. Same-format edits preserve timing, cue identifiers, positioning and style blocks. Format conversion uses the destination format's conventions. Without a subtitle input, the output contains timed speaker labels only.

Tracks retain the soundtrack clock and channels. Each contains the original mix during its speaker's turns and silence elsewhere. WAVE inputs retain their sample representation and playback metadata. Other inputs use decoded floating-point samples. Movie audio start offsets are reflected in turn times and track alignment. Outputs are staged together. An error or cancellation rolls back replacements. Overwriting requires a filesystem that supports hard links for recovery.

The result can list more than one active speaker on a turn. Stereo recordings are measured per channel so distinct channel voices can be attributed concurrently; mono recordings use secondary periodicity evidence when it separates from the primary voice. Closely matched pitches, more than two simultaneous voices, music under dialogue and very short replies can still cause errors. Speaker tracks retain the original channel mix during every assigned turn, so an overlapping voice remains audible. Review the timeline before using the tracks as dialogue edits.

The returned `execution` object records the CPU vector backend and the number of scalar and vector distance kernels that actually ran. The `ai` object reports provider availability, proposal, critique, refinement and acceptance. AI receives only parameter and measurement summaries, not recording samples or subtitle text. AI output never writes files or issues output commands; only the deterministic analyzer and staged publisher produce the operation result.

## Research references

The detector combines short-time energy, periodicity and spectral concentration. Overlapping windows pool pitch quartiles and the means and spreads of mel-frequency cepstral coefficients. The choice of complementary acoustic features and a separate cost for changing speakers follows [research on transition cost and model parameters in meetings](https://link.springer.com/article/10.1186/s13636-021-00196-6).

The engine chooses distant initial voice profiles, refines the lowest-cost sequence of assignments, and merges nearby pooled profiles in automatic mode. The separation of speech detection, clustering and sequence refinement follows [research on diarization resegmentation](https://hltcoe.jhu.edu/wp-content/uploads/2016/10/Sell_Garcia-Romero_2015A.pdf). The [WebVTT specification](https://www.w3.org/TR/webvtt1/) defines the cue settings and document blocks retained when adding labels.
