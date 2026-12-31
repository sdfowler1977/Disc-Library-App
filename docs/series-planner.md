# Series planner

Open **Series planner** from the main page (or choose **Operations → Series
planner**) to load a disc title inventory JSON file, order the discs of a
series, cluster regular, two-part, and extended episodes, read intro/recap/credits
chapter boundary hints, name every planned episode for a media library, and
price the box set against the destination volume's free space and configured
`network_delivery.reserve_bytes` reserve.

On the **Series planner** page, all declared widget actions are interactive:

- **Build Plan** plans the current request and updates the live program plan status.
- **Suggest Names** asks a configured AI provider (when available) to propose titles; when no provider is configured, it reports a scoped refusal without altering the deterministic plan.
- **Set Identity** validates and updates the plan's season, starting episode, and disc identity.
- **Report** renders the plain-text plan report on the page.

## Command line and served operations

```sh
disc-library --series-plan series-request.json
disc-library --series-planner '{"request_file":"series-request.json","show":"Example Show","year":2024}'
```

The served RPC tool is `series_planner` and accepts either an inline request
(`show`, optional `year`, `season`, `destination`, `extension`, `episode_titles`,
`discs`) or a `request_file` path with optional field overrides, or the same
object wrapped in `input`.

### Input validation contract

Invalid request fields are refused with a local error rather than silently
coerced or dropped:

- `show` must be a non-empty string.
- `year`, when supplied, must be a positive whole number in `1..=65535` (`u16`).
- `season`, when supplied, must be a whole number in `0..=999` (`Season 00` for specials through `Season 999`).
- `disc` and `first`, when supplied, must be non-negative `i32` integers (`first + titles.len()` must fit in `i32`).
- Every title in `discs[].titles` must be a JSON object carrying a valid non-negative integer `expected_ms` duration (in milliseconds). Optional `title` must be a non-negative `i32`, and optional `start_ms` must be an array of non-negative millisecond timestamps (`u64`).
- `extension`, when supplied, must be ASCII alphanumeric and fit with its leading dot inside the 255-byte path component cap (default `mp4`).

## Clustering, boundary hints, and numeric bounds

Independent per-disc clustering runs in parallel across available CPU cores
(`std::thread::available_parallelism()`, bounded by the number of input discs)
and reassembles disc results in deterministic input order. All runtime band,
ratio, compilation, and tolerance calculations use 128-bit integer arithmetic
so any `u64` millisecond duration executes without overflow.

Every fixed numeric bound in `src/series_planner.rs` has an explicit reference:

| Parameter | Value | Reference |
| --- | --- | --- |
| Path component cap (`COMPONENT_CAP`) | `255` bytes | IEEE Std 1003.1 (POSIX `NAME_MAX = 255`) and Win32/NTFS `MAX_COMPONENT_LENGTH = 255`; truncated on UTF-8 floor boundary |
| Season range (`0..=SEASON_MAX`) | `0..=999` | 3-digit numeric cap matching `src/series.rs` (`series::parse` `999`); `0` reserved for specials (`Season 00`) |
| Year range | `1..=65535` | Positive Gregorian calendar year fitting in `PlannerRequest::year: Option<u16>` |
| Minimum episode candidate (`min_title_ms`) | `60_000` ms (1 min) | `src/series.rs` forced/short program floor (`60_000` ms) |
| Regular episode band (`band_low / band_high`) | `5/6` to `6/5` | `src/series.rs` `cluster_in_band` 1/6 runtime window around anchor |
| Two-part episode expansion | `1.7×`–`2.35×` median, median `>= 1_080_000` ms (18 min), duration `<= 6_600_000` ms (110 min) | `src/series.rs` `expand_tv_episodes` and `BUILD_PLAN.md` two-part TV episode support |
| Extended drama episode expansion | `> 7/6×` to `<= 1.5×` median, median `>= 1_800_000` ms (30 min), duration `<= 5_400_000` ms (90 min) | `src/series.rs` `expand_tv_episodes` and `BUILD_PLAN.md` extended TV episode support |
| Compilation ("Play All") tolerance | `max(2% of sum, 2_000 ms)` | `BUILD_PLAN.md` 2% timing tolerance budget and `src/series.rs` `episode_partition` `2_000` ms exit-cell tolerance |
| Excluded title roles | `< 1/4` promo, `< 2/3` or below band featurette, `> 3/2` or above band extended | Rational anchor bands for non-episode titles left outside the regular, two-part, and extended episode ranges |
| Chapter agreement tolerance (`tolerance_ms`, `tolerance_pct`) | `max(1_500 ms, 2% of longer segment)` | `src/series.rs` `1_500` ms DVD edition/chapter match tolerance and `BUILD_PLAN.md` 2% timing budget |
| Minimum chapter segment (`segment_min_ms`) | `5_000` ms (5 s) | Discards DVD layer-break and exit-cell sub-5-second markers |
| Boundary-hint duration windows | Opening `<= 300_000` ms (5 min), recap `<= 180_000` ms (3 min), credits `30_000..=600_000` ms (30 s–10 min) | Broadcast television opening theme, recap summary, and end-credits segment duration windows |
