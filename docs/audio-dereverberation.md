# Audio dereverberation

Open **Operations → Audio dereverberation**. Choose **File** to process a
recording or **Studio** to attach the filter to one input. Use **Status**
and **Disable** with the same source ID to inspect or remove that filter.

The CLI accepts a JSON object. The served `audio_dereverberation` tool accepts
the same fields.

```sh
disc-library --audio-dereverberation '{"source":"room.wav","output":"speech.wav","strength":0.8,"mix":0.9}'
disc-library --audio-dereverberation '{"source":"session.mp4","output":"dialogue.mp4","track":1,"decay_mode":"manual","decay_s":0.85}'
disc-library --audio-dereverberation '{"action":"live","source_id":"mic","early_ms":50,"workers":4}'
disc-library --audio-dereverberation '{"action":"status","source_id":"mic"}'
disc-library --audio-dereverberation '{"action":"disable","source_id":"mic"}'
```

The default action is `render`. Track numbers start at zero in container
order. Choose a matching container to retain the original playback layout.
WAVE keeps its sample packing and cue chunks. Finalized MP4 and MOV files
retain their video packets, track selection, presentation edits and chapters.
The edited track uses lossless compression by default or floating-point PCM
for floating-point MOV audio. Matroska uses floating-point PCM for the edited
track. A different output format requests conversion through the media writer.
A video input requires video output.

For files, `format` defaults to `auto` from the output extension.
`bitrate_kbps` selects an encoded audio bitrate where supported. Leave it
at zero for automatic delivery. Choose a separate destination. The operation
stages and verifies the new file beside the destination before publication.
Replacing an existing file requires `overwrite: true` for that run.

Studio IDs include `mic`, `desktop`, a scene source ID, an application input
such as `app_audio:Dialogue` (using the configured label), or a `track:N` routing
key. A source setting takes precedence over a track setting. Each input has
its own history. The filter runs before gain, dynamics and mixing. An update
reaches active studio sessions in the same process on the next audio block.
Other processes read the saved configuration when starting a session.
The source lives in `audio.source_filters_json`. Operation defaults live in
`audio_dereverberation`. Request values override those defaults.

## Controls

| Field | Default | Effect |
| --- | --- | --- |
| `strength` | 0.9 | Fraction of estimated late power to suppress, from 0 to 1 |
| `mix` | 1 | Fraction of processed sound, from 0 for dry to 1 for wet |
| `decay_mode` | auto | Estimate RT60 from falling energy or choose `manual` to hold it fixed |
| `decay_s` | 0.6 | Seconds for room energy to fall 60 dB, also the initial estimate in automatic mode |
| `early_ms` | 45 | Time reserved for direct sound and early reflections |
| `analysis_ms` | 10 | Power integration time and interval between decay observations |
| `smoothing_ms` | 5 | Gain smoothing time, with zero for immediate changes |
| `bands` | 32 | Number of frequency bands with independent attenuation |
| `workers` | 0 | Zero uses available CPU cores. A positive count sets the worker pool size |
| `resource_mode` | auto | Inherit the current budget or choose `standard`, `performance` or `yolo` |

Start with automatic decay. If sustained sounds mask the decay, use a
manual RT60 measured after a short sound in the room. Reduce strength or
blend in dry sound if word endings sound too thin. Either zero strength
or zero mix bypasses suppression.

The processor estimates one decay slope from falling log power and
propagates a delayed power envelope in each band. Gains are shared between
channels to maintain the stereo image. Attacks reopen each band, and the
filter needs no lookahead. The result reports the measured decay when a
usable slope was observed. A null estimate means the configured decay was
used. The model targets diffuse tails. Distinct repeated echoes and steady
background noise can remain.

## Research references

The [broadcast release notes](https://obsproject.com/blog/obs-studio-28-release-notes)
describe Room Echo Removal in the source suppression filter. The
[source filters guide](https://obsproject.com/kb/filters-guide) and
[suppression controls](https://obsproject.com/kb/noise-suppression-filter)
explain source placement and the tradeoff between suppression and voice
quality. The exponential late-power model and decay observations draw on
[A New Method Based on Spectral Subtraction for Speech Dereverberation](https://www.ee.columbia.edu/~dpwe/papers/LebBD01-ssdereverv.pdf).
The filter bank, online estimator and gain control run locally in Rust.
