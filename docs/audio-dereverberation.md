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
The edited track uses lossless compression by default. For MOV PCM, the
default keeps the source sample depth. Matroska uses floating-point PCM for
the edited track. A different format requests conversion through the media writer.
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
| `early_ms` | 50 | Time reserved for direct sound and early reflections |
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

Per-source placement runs dereverberation ahead of dynamics and mixing so each
input maintains an independent decay history, balancing late-tail suppression
against voice naturalness. The filter bank, online decay estimator and gain
control are authored from first principles and run locally in Rust:

- **Early reflection boundary (`early_ms = 50` ms):** Speech early reflections
  generally arrive within 50 ms of the direct sound and reinforce clarity and
  naturalness rather than degrading intelligibility; see S. Venkatesh et al.,
  [*How much to Dereverberate? Low-Latency Single-Channel Speech Enhancement in
  Distant Microphone Scenarios*](https://arxiv.org/html/2505.01338v1)
  (arXiv:2505.01338v1, §1, 2025), ISO 3382-1:2009 (speech clarity index $C_{50}$
  50 ms early/late split), and K. Lebart, J. M. Boucher, and P. N. Denbigh,
  [*A New Method Based on Spectral Subtraction for Speech
  Dereverberation*](https://www.ee.columbia.edu/~dpwe/papers/LebBD01-ssdereverv.pdf)
  (*Acta Acustica united with Acustica* 87(3), pp. 359–366, 2001).
- **Suppression strength (`strength = 0.9`):** Under power-domain spectral
  subtraction ($g = \sqrt{1 - s \cdot f}$), a default strength of 0.9 enforces
  a residual power floor of $1 - 0.9 = 0.1$ ($-10\text{ dB}$, amplitude floor
  $\sqrt{0.1} \approx 0.316$) to curb musical noise and formant hollowing; see
  M. Berouti, R. Schwartz, and J. Makhoul, *Enhancement of Speech Corrupted by
  Acoustic Noise* (Proc. IEEE ICASSP, pp. 208–211, 1979), Lebart et al. (2001),
  and E. A. P. Habets, *Single- and Multi-Microphone Speech Dereverberation
  using Spectral Enhancement* (Ph.D. dissertation, TU Eindhoven, 2007).
- **Initial reverberation time (`decay_s = 0.6` s):** ANSI/ASA S12.60-2010/Part 1
  specifies a 0.6 s maximum unoccupied $RT_{60}$ for core speech spaces up to
  $283\text{ m}^3$, matching the medium-room speech benchmark range
  ($T_{60} \approx 0.5\text{–}0.7\text{ s}$) in K. Kinoshita et al., *A Summary
  of the REVERB Challenge: State-of-the-Art and Remaining Challenges in
  Reverberant Speech Processing Research* (*EURASIP J. Adv. Signal Process.*
  2016:7, 2016).
- **Auditory band count (`bands = 32`) and analysis interval (`analysis_ms = 10` ms):**
  Crossover edges follow the Equivalent Rectangular Bandwidth (ERB) scale
  ($228.7\text{ Hz}$ scaling corner) from B. R. Glasberg and B. C. J. Moore,
  *Derivation of auditory filter shapes from notched-noise data* (*Hearing
  Research* 47(1–2), pp. 103–138, 1990). Using 32 ERB bands with a 10 ms
  short-time analysis interval follows low-latency full-band speech enhancement
  practice in H. Schröter et al.,
  [*DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band
  Audio based on Deep Filtering*](https://arxiv.org/abs/2110.05588) (Proc. IEEE
  ICASSP 2022, arXiv:2110.05588) and J.-M. Valin et al.,
  [*A Perceptually-Motivated Approach for Low-Complexity, Real-Time Enhancement
  of Fullband Speech*](https://arxiv.org/abs/2008.04259) (Interspeech 2020,
  arXiv:2008.04259).
- **Gain smoothing (`smoothing_ms = 5` ms):** One-pole exponential gain
  smoothing ($\alpha = 1 - e^{-1/(\tau f_s)}$) with a fast 5 ms time constant
  tracks speech transients while suppressing abrupt gain modulation; see
  D. Giannoulis, M. Massberg, and J. D. Reiss, *Digital Dynamic Range
  Compressor Design—A Tutorial and Analysis* (*J. Audio Eng. Soc.* 60(6),
  pp. 399–408, 2012) and ITU-T Recommendation G.722.2 (5 ms subframe gain
  smoothing).
- **Online decay segmentation (`3.0 dB`) and fit quality ($R^2 \ge 0.9$):**
  Log-energy decay segmentation isolates free diffuse tails from vocal offsets
  and new onsets where per-interval energy changes exceed one half/double-power
  step ($10\log_{10} 2 \approx 3.01\text{ dB}$); see Lebart et al. (2001),
  R. Ratnam et al., *Blind estimation of reverberation time* (*J. Acoust. Soc.
  Am.* 114(5), pp. 2877–2892, 2003), and J. Y. C. Wen, E. A. P. Habets, and
  P. A. Naylor, *Blind estimation of reverberation time based on the
  distribution of signal decay rates* (Proc. IEEE ICASSP, pp. 329–332, 2008).
  Least-squares decay linearity is gated on the squared correlation coefficient
  $R^2 \ge 0.9$ following ISO 3382-2:2008 Annex B (non-linearity parameter
  $\xi = 1000(1 - r^2)$) relaxed from controlled impulse measurements to accept
  blind speech-pause decays while rejecting non-exponential segments.
