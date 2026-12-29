//! File backed edit operations for the command bridge.

use crate::audio_mastering::{write_wave, Soundtrack, WaveFormat};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Mutex;

fn media_source(x: &Value) -> Result<crate::footage::Clip, String> {
    let path = x
        .get("source_path")
        .and_then(Value::as_str)
        .or_else(|| x.get("source").and_then(Value::as_str))
        .ok_or("Missing source_path")?;
    crate::footage::read(Path::new(path))
}

fn media_output(x: &Value, clip: &crate::footage::Clip) -> Result<Value, String> {
    media_output_with_tags(x, clip, None)
}

fn first_source_path(x: &Value) -> Option<&str> {
    x.get("source_path")
        .and_then(Value::as_str)
        .or_else(|| x.get("source").and_then(Value::as_str))
        .or_else(|| {
            x.get("sources").and_then(|v| {
                v.as_object()
                    .and_then(|m| m.values().next().and_then(Value::as_str))
                    .or_else(|| {
                        v.as_array().and_then(|arr| {
                            arr.iter()
                                .find_map(|item| item.get("path").and_then(Value::as_str))
                        })
                    })
            })
        })
}

fn read_reel_sources(
    x: &Value,
) -> Result<std::collections::BTreeMap<String, crate::footage::Clip>, String> {
    let mut sources = std::collections::BTreeMap::new();
    let Some(raw) = x.get("sources") else {
        return Ok(sources);
    };
    if let Some(reels) = raw.as_object() {
        for (reel, path) in reels {
            let path = path.as_str().ok_or("Invalid reel path")?;
            sources.insert(reel.clone(), crate::footage::read(Path::new(path))?);
        }
        return Ok(sources);
    }
    if let Some(rows) = raw.as_array() {
        for row in rows {
            let reel = row
                .get("reel")
                .and_then(Value::as_str)
                .ok_or("Invalid reel name")?;
            let path = row
                .get("path")
                .and_then(Value::as_str)
                .ok_or("Invalid reel path")?;
            sources.insert(reel.to_owned(), crate::footage::read(Path::new(path))?);
        }
        return Ok(sources);
    }
    Err("Invalid sources".into())
}

fn primary_cut_media(
    x: &Value,
    sources: &std::collections::BTreeMap<String, crate::footage::Clip>,
) -> Result<crate::footage::Clip, String> {
    if let (Some(a), Some(b)) = (
        x.get("source").and_then(Value::as_str),
        x.get("source_path").and_then(Value::as_str),
    ) {
        if a != b {
            return Err("Conflicting source and source_path".into());
        }
    }
    if x.get("source_path").is_some() || x.get("source").is_some() {
        return media_source(x);
    }
    if let Some(video) = sources.values().find(|clip| !clip.frames.is_empty()) {
        return Ok(video.clone());
    }
    if let Some(any) = sources.values().next() {
        return Ok(any.clone());
    }
    Err("Missing source_path".into())
}

fn media_output_with_tags(
    x: &Value,
    clip: &crate::footage::Clip,
    tags: Option<&crate::media_pipeline::types::MediaTags>,
) -> Result<Value, String> {
    if clip.frames.is_empty() && clip.audio.iter().all(|a| a.frames() == 0) {
        return Err("Edit produced no media".into());
    }
    let path = field(x, "output")?;
    let expected = if clip.frames.is_empty() { "wav" } else { "mp4" };
    if !Path::new(path)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case(expected))
    {
        return Err(format!("Media output must be a {expected} file"));
    }
    let src = first_source_path(x).ok_or("Missing source_path")?;
    if Path::new(path).exists() || Path::new(path) == Path::new(src) {
        return Err("Output already exists or matches source".into());
    }
    let bitrate = x
        .get("bitrate_kbps")
        .and_then(Value::as_u64)
        .unwrap_or(4000);
    let bitrate = u32::try_from(bitrate).map_err(|_| "Invalid bitrate_kbps")?;
    match tags {
        Some(tags) => crate::footage::write_with_tags(Path::new(path), clip, bitrate, tags)?,
        None => crate::footage::write(Path::new(path), clip, bitrate)?,
    }
    Ok(
        json!({"output":path,"frames":if clip.frames.is_empty() {clip.audio.first().map_or(0, Soundtrack::frames)} else {clip.frames.len()},"width":clip.width,"height":clip.height,
        "fps":[clip.fps.0,clip.fps.1],"audio_frames":clip.audio.first().map_or(0, Soundtrack::frames),"audio_tracks":clip.audio.len()}),
    )
}

/// The frame a media time falls on.
pub(crate) fn position(
    time: crate::timeline_edl::Rational,
    rate: u32,
    den: u32,
) -> Result<usize, String> {
    if time.is_negative() || rate == 0 || den == 0 {
        return Err("Invalid media time".into());
    }
    let n = i128::from(time.num())
        .checked_mul(i128::from(rate))
        .ok_or("Media time overflow")?;
    let d = i128::from(time.den())
        .checked_mul(i128::from(den))
        .ok_or("Media time overflow")?;
    usize::try_from(n / d).map_err(|_| "Media time overflow".into())
}

fn add_wave_tags(path: &Path, tags: &crate::media_organizer::MediaTags) -> Result<(), String> {
    let mut data = std::fs::read(path).map_err(|e| e.to_string())?;
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("WAV metadata requires a RIFF wave".into());
    }
    let mut body = Vec::new();
    for (id, value) in [
        (*b"INAM", tags.title.as_deref()),
        (*b"IART", tags.artist.as_deref()),
        (*b"IPRD", tags.album.as_deref()),
    ] {
        if let Some(value) = value {
            let bytes = value.as_bytes();
            let len = u32::try_from(bytes.len() + 1).map_err(|_| "Metadata too large")?;
            body.extend_from_slice(&id);
            body.extend_from_slice(&len.to_le_bytes());
            body.extend_from_slice(bytes);
            body.push(0);
            if len % 2 != 0 {
                body.push(0);
            }
        }
    }
    if body.is_empty() {
        return Ok(());
    }
    let list_len = u32::try_from(body.len() + 4).map_err(|_| "Metadata too large")?;
    data.extend_from_slice(b"LIST");
    data.extend_from_slice(&list_len.to_le_bytes());
    data.extend_from_slice(b"INFO");
    data.extend_from_slice(&body);
    let riff_len = u32::try_from(data.len() - 8).map_err(|_| "WAV too large")?;
    data[4..8].copy_from_slice(&riff_len.to_le_bytes());
    std::fs::write(path, data).map_err(|e| e.to_string())
}

fn field<'a>(x: &'a Value, key: &str) -> Result<&'a str, String> {
    x.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("Missing {key}"))
}
fn integer(x: &Value, key: &str) -> Result<u64, String> {
    x.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("Invalid {key}"))
}

/// The time a request carries, held on the frame grid of the rate.
fn request_time(
    base: &crate::timeline_edl::Timebase,
    value: &Value,
    key: &str,
) -> Result<crate::timeline_edl::Rational, String> {
    let number = value.get(key).ok_or_else(|| format!("Missing {key}"))?;
    let seconds = number.as_f64().ok_or_else(|| format!("Invalid {key}"))?;
    if !seconds.is_finite() || seconds < 0.0 || seconds > 1e12 {
        return Err(format!("Invalid {key}"));
    }
    let exact =
        crate::timeline_edl::Rational::new((seconds * 1_000_000.0).round() as i64, 1_000_000);
    Ok(base.seconds_of_index(base.media_index(exact)))
}

/// The cut a sequence carries: the edit list itself, the path of an edit
/// list, or the interchange document that holds the same cut with its notes
/// and its curves.
fn sequence_timeline(
    name: &str,
    value: &Value,
    rate: crate::timeline_edl::Rational,
) -> Result<crate::timeline_edl::Timeline, String> {
    let text = value.as_str().ok_or("A sequence holds edit list text")?;
    let trimmed = text.trim_start_matches('\u{feff}');
    let body = if trimmed.contains('\n') || trimmed.trim_start().starts_with('<') {
        trimmed.to_owned()
    } else {
        std::fs::read_to_string(text)
            .map_err(|e| format!("The edit list of {name} cannot be read: {e}"))?
    };
    let clean = body.trim_start_matches('\u{feff}');
    if clean.trim_start().starts_with('<') {
        return crate::timeline_edl::Timeline::from_xml(clean).map_err(|e| e.to_string());
    }
    crate::timeline_edl::Timeline::from_edl_text(clean, rate).map_err(|e| e.to_string())
}

/// The options a nested cut resolves with: the request first, then the
/// environment, then the saved settings, then the built-in defaults.
fn nested_options(x: &Value) -> Result<disc_library::nested_sequences::FlattenOptions, String> {
    use disc_library::nested_sequences::FlattenOptions;
    let defaults = FlattenOptions::default();
    let registry = crate::engine_cli::runtime_settings()?;
    Ok(FlattenOptions {
        carry_markers: nested_flag(
            x,
            &registry,
            "nested_sequences.carry_markers",
            defaults.carry_markers,
        )?,
        carry_effects: nested_flag(
            x,
            &registry,
            "nested_sequences.carry_effects",
            defaults.carry_effects,
        )?,
        mix_audio: nested_flag(
            x,
            &registry,
            "nested_sequences.mix_audio",
            defaults.mix_audio,
        )?,
        follow_source_length: nested_flag(
            x,
            &registry,
            "nested_sequences.follow_source_length",
            defaults.follow_source_length,
        )?,
    })
}

/// One switch of a nested cut: the request wins, then the environment
/// override, then the saved setting, then the built-in default.
fn nested_flag(
    x: &Value,
    registry: &crate::settings_registry::SettingsRegistry,
    key: &str,
    fallback: bool,
) -> Result<bool, String> {
    let field = key.strip_prefix("nested_sequences.").unwrap_or(key);
    if let Some(value) = x.get(field) {
        return value.as_bool().ok_or_else(|| format!("Invalid {field}"));
    }
    if let Some((variable, raw)) = crate::overrides::studio_environment(key)? {
        let kind = registry
            .descriptors()
            .into_iter()
            .find(|descriptor| descriptor.key == key)
            .map_or(disc_library::settings_registry::ValueType::Bool, |d| d.kind);
        let value = disc_library::settings_registry::parse_text_value(kind, &raw)
            .map_err(|e| format!("{variable}: {e}"))?;
        return Ok(value.as_bool().unwrap_or(fallback));
    }
    match registry.get(key) {
        Ok(value) => Ok(value.as_bool().unwrap_or(fallback)),
        Err(_) => Ok(fallback),
    }
}

/// Writes the first frame of a cut as a picture, the way the editor shows
/// it before the export is written.
fn write_preview(path: &Path, clip: &crate::footage::Clip) -> Result<(), String> {
    if !path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
    {
        return Err("The preview must be a png file".into());
    }
    let frame = clip
        .frames
        .first()
        .ok_or("The cut holds no picture to preview")?;
    let pixels: Vec<u32> = frame
        .chunks_exact(3)
        .map(|pixel| (u32::from(pixel[0]) << 16) | (u32::from(pixel[1]) << 8) | u32::from(pixel[2]))
        .collect();
    let bytes =
        crate::snapshot_png::encode(clip.width as usize, clip.height as usize, &pixels, &[]);
    std::fs::write(path, bytes)
        .map_err(|e| format!("The preview cannot be written to {}: {e}", path.display()))
}
fn source(x: &Value) -> Result<Soundtrack, String> {
    let path = x
        .get("source_path")
        .and_then(Value::as_str)
        .or_else(|| x.get("source").and_then(Value::as_str))
        .ok_or("Missing source_path")?;
    crate::footage::read(Path::new(path))?
        .audio
        .into_iter()
        .next()
        .ok_or_else(|| "Source contains no sound".into())
}
fn output(x: &Value, track: &Soundtrack) -> Result<Value, String> {
    if track.frames() == 0 {
        return Err("Edit produced no frames".into());
    }
    let path = field(x, "output")?;
    if !Path::new(path)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("wav"))
    {
        return Err("Sound output must be a WAV file".into());
    }
    let source_path = x
        .get("source_path")
        .and_then(Value::as_str)
        .or_else(|| x.get("source").and_then(Value::as_str))
        .ok_or("Missing source")?;
    if Path::new(path).exists() || Path::new(source_path) == Path::new(path) {
        return Err("Output already exists or matches source".into());
    }
    write_wave(Path::new(path), track, WaveFormat::Float32)?;
    Ok(
        json!({"output":path,"frames":track.frames(),"sample_rate":track.sample_rate,"channels":track.channels}),
    )
}
fn cut(track: &Soundtrack, start: usize, end: usize) -> Result<Soundtrack, String> {
    if start >= end || end > track.frames() {
        return Err("Invalid cut range".into());
    }
    let mut result = Soundtrack::new(
        track.sample_rate,
        track.channels,
        track.samples[start * track.channels..end * track.channels].to_vec(),
    );
    result.language = track.language;
    result.name = track.name.clone();
    Ok(result)
}
/// How the sound of a clip meets the sound that is already there.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Overlap {
    /// The sound overlaps: the cut is broken.
    Refuse,
    /// The sound overlaps: the two are dissolved into one another.
    Dissolve,
    /// The sound overlaps: the two are mixed together.
    Mix,
}

/// Mixes the sound of one reel into the sound of the cut.
///
/// The sound is cut from the source and laid at the place the clip holds.
/// A clip that opens with a dissolve mixes its head with the tail of what
/// is already there.
fn mix_sound(
    audio: &mut Vec<Soundtrack>,
    media: &crate::footage::Clip,
    source_in: crate::timeline_edl::Rational,
    source_out: crate::timeline_edl::Rational,
    timeline_in: crate::timeline_edl::Rational,
    overlap: Overlap,
) -> Result<(), String> {
    let span = source_out
        .checked_sub(&source_in)
        .ok_or("EDL source range is empty")?;
    for (source_index, track) in media.audio.iter().enumerate() {
        let occurrence = media.audio[..source_index]
            .iter()
            .filter(|a| a.language == track.language && a.name == track.name)
            .count();
        if audio
            .iter()
            .filter(|a| a.language == track.language && a.name == track.name)
            .count()
            <= occurrence
        {
            let mut blank = track.clone();
            blank.samples.clear();
            audio.push(blank);
        }
    }
    let tracks = audio.len();
    for dest_index in 0..tracks {
        let occurrence = audio[..dest_index]
            .iter()
            .filter(|a| {
                a.language == audio[dest_index].language && a.name == audio[dest_index].name
            })
            .count();
        let dest = &mut audio[dest_index];
        let source = media
            .audio
            .iter()
            .filter(|track| track.language == dest.language && track.name == dest.name)
            .nth(occurrence);
        if let Some(track) = source {
            if dest.sample_rate != track.sample_rate || dest.channels != track.channels {
                return Err("Reel sound formats differ".into());
            }
        }
        let ap = time_to_sample(timeline_in, dest.sample_rate)?;
        let samples = match source {
            Some(track) => {
                let a = time_to_sample(source_in, track.sample_rate)?;
                let b = time_to_sample(source_out, track.sample_rate)?;
                cut(track, a, b)?.samples
            }
            None => Vec::new(),
        };
        let channels = dest.channels.max(1);
        let incoming = samples.len() / channels;
        let held = dest.frames();
        if ap < held {
            let crossing = held - ap;
            let shared = crossing.min(incoming);
            match overlap {
                Overlap::Refuse => return Err("Overlapping EDL audio".into()),
                Overlap::Dissolve => {
                    if incoming < crossing {
                        return Err("The dissolve reaches past the clip".into());
                    }
                    for index in 0..crossing {
                        let share = (index as f32 + 1.0) / crossing as f32;
                        for channel in 0..channels {
                            let previous = dest.samples[(ap + index) * channels + channel];
                            let next = samples[index * channels + channel];
                            dest.samples[(ap + index) * channels + channel] =
                                previous * (1.0 - share) + next * share;
                        }
                    }
                    dest.samples.truncate((ap + crossing) * channels);
                    dest.samples
                        .extend_from_slice(&samples[crossing * channels..]);
                }
                Overlap::Mix => {
                    for index in 0..shared {
                        for channel in 0..channels {
                            let summed = dest.samples[(ap + index) * channels + channel]
                                + samples[index * channels + channel];
                            dest.samples[(ap + index) * channels + channel] =
                                summed.clamp(-1.0, 1.0);
                        }
                    }
                    dest.samples.truncate((ap + crossing) * channels);
                    dest.samples
                        .extend_from_slice(&samples[shared * channels..]);
                }
            }
            continue;
        }
        dest.samples
            .resize(ap.checked_mul(channels).ok_or("EDL audio overflow")?, 0.0);
        if samples.is_empty() {
            let end = timeline_in.checked_add(&span).ok_or("EDL time overflow")?;
            let end = time_to_sample(end, dest.sample_rate)?;
            dest.samples
                .resize(end.checked_mul(channels).ok_or("EDL audio overflow")?, 0.0);
        } else {
            dest.samples.extend_from_slice(&samples);
        }
    }
    Ok(())
}

/// Blends one frame with the incoming frame using the given dissolve weight.
fn blend_frame_into(dst: &mut [u8], next: &[u8], weight: u32, total: u32) -> Result<(), String> {
    if dst.len() != next.len() {
        return Err("The dissolve reaches past the frames".into());
    }
    for byte in 0..dst.len() {
        let previous = u32::from(dst[byte]);
        let incoming = u32::from(next[byte]);
        let mixed = (previous * (total - weight) + incoming * weight) / total;
        dst[byte] = u8::try_from(mixed).unwrap_or(0);
    }
    Ok(())
}

/// Mixes the frames of a dissolve into the frames already laid on a track.
///
/// The frames already there are mixed with the head of the frames that come,
/// each giving way to the other across the span of the dissolve.
fn blend_track_frames(
    rendered: &mut [Option<Vec<u8>>],
    place: usize,
    incoming: &[Vec<u8>],
    overlap: usize,
) -> Result<(), String> {
    for index in 0..overlap {
        let source = incoming
            .get(index)
            .ok_or("The dissolve reaches past the frames")?;
        let weight = index as u32 + 1;
        let total = overlap as u32;
        let slot = rendered
            .get_mut(place + index)
            .ok_or("The dissolve reaches past the frames")?;
        match slot {
            Some(frame) => blend_frame_into(frame, source, weight, total)?,
            None => *slot = Some(source.clone()),
        }
    }
    Ok(())
}

/// Mixes one track's already-rendered sound layers into the master sound mix.
fn mix_soundtrack_layers(
    master: &mut Vec<Soundtrack>,
    layer: Vec<Soundtrack>,
) -> Result<(), String> {
    let mut prior: Vec<([u8; 3], String)> = Vec::new();
    for track in layer {
        let occurrence = prior
            .iter()
            .filter(|(language, name)| *language == track.language && *name == track.name)
            .count();
        prior.push((track.language, track.name.clone()));
        let dest_index = master
            .iter()
            .enumerate()
            .filter(|(_, existing)| {
                existing.language == track.language && existing.name == track.name
            })
            .nth(occurrence)
            .map(|(index, _)| index);
        match dest_index {
            Some(index) => {
                let dest = &mut master[index];
                if dest.sample_rate != track.sample_rate || dest.channels != track.channels {
                    return Err("Reel sound formats differ".into());
                }
                if track.samples.len() > dest.samples.len() {
                    dest.samples.resize(track.samples.len(), 0.0);
                }
                for (dst, src) in dest.samples.iter_mut().zip(track.samples.iter()) {
                    *dst = (*dst + *src).clamp(-1.0, 1.0);
                }
            }
            None => master.push(track),
        }
    }
    Ok(())
}

fn frame_to_sample(frame: u64, fps: u64, denominator: u64, rate: u32) -> Result<usize, String> {
    if fps == 0 || denominator == 0 {
        return Err("Invalid frame rate".into());
    }
    let n = u128::from(frame)
        .checked_mul(u128::from(denominator))
        .and_then(|v| v.checked_mul(u128::from(rate)))
        .ok_or("Frame position overflow")?;
    usize::try_from(n / u128::from(fps)).map_err(|_| "Frame position overflow".into())
}
fn time_to_sample(time: crate::timeline_edl::Rational, rate: u32) -> Result<usize, String> {
    if time.is_negative() {
        return Err("Negative EDL time".into());
    }
    let n = i128::from(time.num())
        .checked_mul(i128::from(rate))
        .ok_or("EDL position overflow")?;
    usize::try_from(n / i128::from(time.den())).map_err(|_| "EDL position overflow".into())
}

/// Remux cuts whose boundaries can be represented by complete coded samples.
/// A partial audio packet, picture reordering or a predictive start falls
/// through to the decoded edit path, where these cuts are frame accurate.
fn copy_spans(x: &Value, spans: &[Value]) -> Result<Option<Value>, String> {
    use crate::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
    use crate::proxy_smartrender::GopPlan;
    let source = Path::new(
        x["source_path"]
            .as_str()
            .or_else(|| x["source"].as_str())
            .ok_or("Missing source")?,
    );
    let output = Path::new(field(x, "output")?);
    if spans.is_empty()
        || !output
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
        || !source.extension().is_some_and(|e| {
            ["mp4", "m4v", "mov"]
                .iter()
                .any(|ext| e.eq_ignore_ascii_case(ext))
        })
    {
        return Ok(None);
    }
    if output.try_exists().map_err(|e| e.to_string())? {
        return Err("Output already exists".into());
    }
    let tracks = mp4::read_tracks(source)?;
    let Some(video) = tracks.iter().find(|v| v.is_video()) else {
        return Ok(None);
    };
    if video.codec != "avc1"
        || video.composition_offsets.iter().any(|&offset| offset != 0)
        || video.timescale == 0
        || video.sample_delta == 0
        || video
            .sample_durations
            .iter()
            .any(|&d| d != video.sample_delta)
    {
        return Ok(None);
    }
    let keys = if video.sync_samples.is_empty() {
        GopPlan::new_regular(1, 0)?
    } else {
        GopPlan::new_explicit(
            video
                .sync_samples
                .iter()
                .map(|&s| u64::from(s.saturating_sub(1)))
                .collect(),
        )?
    };
    keys.validate_against(video.sizes.len() as u64)?;
    let mut ranges = Vec::new();
    for span in spans {
        let start = usize::try_from(integer(span, "start")?).map_err(|_| "Frame index overflow")?;
        let end = usize::try_from(integer(span, "end")?).map_err(|_| "Frame index overflow")?;
        if start >= end || end > video.sizes.len() {
            return Err("Span exceeds source".into());
        }
        if !keys.is_keyframe(start as u64) {
            return Ok(None);
        }
        ranges.push(start..end);
    }
    let mut audio = Vec::new();
    for sound in tracks.iter().filter(|t| t.handler == *b"soun") {
        if !matches!(sound.codec.as_str(), "mp4a" | "ac-3")
            || (sound.codec == "mp4a"
                && crate::media_pipeline::aac_lc::validate_aac_lc_config(sound.aac_config())
                    .is_err())
            || sound.sample_delta == 0
            || sound.timescale == 0
            || sound
                .sample_durations
                .iter()
                .any(|&d| d != sound.sample_delta)
        {
            return Ok(None);
        }
        let boundary = |frame: usize| {
            let ticks = frame as u128 * video.sample_delta as u128 * sound.timescale as u128;
            let period = video.timescale as u128 * sound.sample_delta as u128;
            if ticks % period != 0 {
                return None;
            }
            usize::try_from(ticks / period)
                .ok()
                .filter(|&i| i <= sound.sizes.len())
        };
        let mut samples = Vec::new();
        for range in &ranges {
            let (Some(lo), Some(hi)) = (boundary(range.start), boundary(range.end)) else {
                return Ok(None);
            };
            samples.push(lo..hi);
        }
        audio.push((sound, samples));
    }
    let mut input = std::fs::File::open(source).map_err(|e| e.to_string())?;
    let mut writer = Mp4Writer::create(
        output,
        video.width,
        video.height,
        (video.timescale / video.sample_delta).max(1),
        &Default::default(),
        &[],
    )?;
    writer.set_picture_rate(video.timescale, video.sample_delta)?;
    writer.set_video_config(video.avcc_record.clone());
    let mut frames = 0u64;
    for range in ranges {
        for index in range {
            writer.write_video_sample(
                &mp4::read_sample(&mut input, video, index)?,
                keys.is_keyframe(index as u64),
            )?;
            frames += 1;
        }
    }
    for (track, ranges) in audio {
        let spec = if track.is_ac3 {
            AudioTrackSpec::ac3(
                &track.name,
                track.language,
                track.sample_rate,
                track.channels,
            )
        } else {
            AudioTrackSpec::aac(
                &track.name,
                track.language,
                track.sample_rate,
                track.channels,
                track.audio_specific_config,
            )
        };
        let id = writer.add_audio(spec);
        writer.set_audio_frame_samples(id, track.sample_delta);
        for range in ranges {
            for index in range {
                writer.write_audio_sample(id, &mp4::read_sample(&mut input, track, index)?)?;
            }
        }
    }
    writer.finish()?;
    Ok(Some(
        json!({"mode":"render","output":output,"copied_frames":frames,"frames":frames,"spans":spans.len(),"width":video.width,"height":video.height}),
    ))
}

/// Renders a cut to media: every picture track composited in bottom-to-top
/// track order and the sound of every track mixed beside it.
///
/// Lower video tracks provide the base picture; higher video tracks composite
/// on top wherever they carry clips, while gaps on higher tracks remain
/// transparent so lower tracks show through. The sound of all video tracks,
/// the root cut's audio tracks, and the sound carried out of any nested
/// sequences are mixed in as well, without double-mixing audio already
/// embedded in a rendered picture clip.
fn render_cut(
    timeline: &crate::timeline_edl::Timeline,
    sources: &mut std::collections::BTreeMap<String, crate::footage::Clip>,
    primary: &crate::footage::Clip,
    sound: &[disc_library::nested_sequences::CarriedSound],
) -> Result<(crate::footage::Clip, usize), String> {
    let video_tracks: Vec<usize> = timeline
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, t)| t.kind == crate::timeline_edl::TrackKind::Video)
        .map(|(idx, _)| idx)
        .collect();
    let audio_tracks: Vec<usize> = timeline
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, t)| matches!(t.kind, crate::timeline_edl::TrackKind::Audio(_)))
        .map(|(idx, _)| idx)
        .collect();

    let video_reference = if !primary.frames.is_empty() {
        Some((primary.width, primary.height, primary.fps))
    } else {
        video_tracks.iter().find_map(|&idx| {
            timeline.tracks[idx].clips.iter().find_map(|clip| {
                sources
                    .get(&clip.reel)
                    .filter(|media| !media.frames.is_empty())
                    .map(|media| (media.width, media.height, media.fps))
            })
        })
    };
    let render_video = !video_tracks.is_empty() && video_reference.is_some();
    if !render_video && audio_tracks.is_empty() && sound.is_empty() {
        return Err("EDL has no media track".into());
    }

    let ensure_reel = |reel: &str,
                       sources: &mut std::collections::BTreeMap<String, crate::footage::Clip>|
     -> Result<(), String> {
        if !sources.contains_key(reel) {
            if sources.is_empty() || reel == "AX" {
                sources.insert(reel.to_owned(), primary.clone());
            } else {
                return Err(format!("Missing source for reel {reel}"));
            }
        }
        Ok(())
    };
    if render_video {
        for &idx in &video_tracks {
            for clip in &timeline.tracks[idx].clips {
                ensure_reel(&clip.reel, sources)?;
            }
        }
    }
    for &idx in &audio_tracks {
        for clip in &timeline.tracks[idx].clips {
            ensure_reel(&clip.reel, sources)?;
        }
    }
    for placement in sound {
        ensure_reel(&placement.reel, sources)?;
    }

    let mut rendered: Vec<Vec<u8>> = Vec::new();
    let mut audio: Vec<Soundtrack> = Vec::new();
    let mut mixed_audio_keys = Vec::new();
    let mut out_width = primary.width;
    let mut out_height = primary.height;
    let mut out_fps = primary.fps;
    let clips: usize;

    if render_video {
        let (ref_width, ref_height, ref_fps) = video_reference.ok_or("EDL has no media track")?;
        out_width = ref_width;
        out_height = ref_height;
        out_fps = ref_fps;
        clips = video_tracks
            .iter()
            .map(|&idx| timeline.tracks[idx].clips.len())
            .sum();

        let mut composite: Vec<Option<Vec<u8>>> = Vec::new();
        for &track_idx in &video_tracks {
            let track = &timeline.tracks[track_idx];
            if track.clips.is_empty() {
                continue;
            }
            let mut track_frames: Vec<Option<Vec<u8>>> = Vec::new();
            let mut track_audio: Vec<Soundtrack> = Vec::new();
            let mut track_cursor = 0usize;
            let mut cross_track_dissolves: Vec<(usize, usize)> = Vec::new();

            for clip in &track.clips {
                let media = sources.get(&clip.reel).ok_or("Missing reel")?;
                if media.width != ref_width || media.height != ref_height || media.fps != ref_fps {
                    return Err("Reel picture formats differ".into());
                }
                if !media.frames.is_empty() {
                    let place = position(clip.timeline_in, media.fps.0, media.fps.1)?;
                    let start = position(clip.source_in, media.fps.0, media.fps.1)?;
                    let end = position(clip.source_out, media.fps.0, media.fps.1)?;
                    if start >= end || end > media.frames.len() {
                        return Err("EDL source range exceeds media".into());
                    }
                    if place < track_cursor {
                        if clip.transition != "D" {
                            return Err("Overlapping EDL clips".into());
                        }
                        let overlap = track_cursor - place;
                        if overlap > end - start {
                            return Err("The dissolve reaches past the clip".into());
                        }
                        blend_track_frames(
                            &mut track_frames,
                            place,
                            &media.frames[start..start + overlap],
                            overlap,
                        )?;
                        track_frames
                            .extend(media.frames[start + overlap..end].iter().cloned().map(Some));
                        track_cursor = track_cursor
                            .checked_add(end - start - overlap)
                            .ok_or("EDL output overflow")?;
                    } else {
                        track_frames.resize(place, None);
                        track_frames.extend(media.frames[start..end].iter().cloned().map(Some));
                        if clip.transition == "D" {
                            cross_track_dissolves.push((place, end - start));
                        }
                        track_cursor = place
                            .checked_add(end - start)
                            .ok_or("EDL output overflow")?;
                    }
                }
                let overlap = if clip.transition == "D" {
                    Overlap::Dissolve
                } else {
                    Overlap::Refuse
                };
                mix_sound(
                    &mut track_audio,
                    media,
                    clip.source_in,
                    clip.source_out,
                    clip.timeline_in,
                    overlap,
                )?;
                if !media.audio.is_empty() {
                    mixed_audio_keys.push((
                        clip.reel.clone(),
                        clip.source_in,
                        clip.source_out,
                        clip.timeline_in,
                    ));
                }
            }

            if track_frames.len() > composite.len() {
                composite.resize(track_frames.len(), None);
            }
            for (place, len) in cross_track_dissolves {
                let mut overlap = 0usize;
                while overlap < len
                    && composite.get(place + overlap).is_some_and(Option::is_some)
                    && track_frames
                        .get(place + overlap)
                        .is_some_and(Option::is_some)
                {
                    overlap += 1;
                }
                if overlap > 0 {
                    let total = overlap as u32;
                    for offset in 0..overlap {
                        let weight = offset as u32 + 1;
                        if let (Some(lower), Some(upper)) = (
                            composite[place + offset].as_ref(),
                            track_frames[place + offset].as_mut(),
                        ) {
                            let mut blended = lower.clone();
                            blend_frame_into(&mut blended, upper, weight, total)?;
                            *upper = blended;
                        }
                    }
                }
            }
            for (idx, frame_opt) in track_frames.into_iter().enumerate() {
                if let Some(frame) = frame_opt {
                    composite[idx] = Some(frame);
                }
            }
            mix_soundtrack_layers(&mut audio, track_audio)?;
        }

        let frame_bytes = ref_width
            .checked_mul(ref_height)
            .and_then(|n| n.checked_mul(3))
            .ok_or("Frame size overflow")?;
        rendered = composite
            .into_iter()
            .map(|frame| frame.unwrap_or_else(|| vec![0u8; frame_bytes]))
            .collect();

        for &idx in &audio_tracks {
            for clip in &timeline.tracks[idx].clips {
                let key = (
                    clip.reel.clone(),
                    clip.source_in,
                    clip.source_out,
                    clip.timeline_in,
                );
                if mixed_audio_keys.contains(&key) {
                    continue;
                }
                let media = sources
                    .get(&clip.reel)
                    .ok_or_else(|| format!("Missing source for reel {}", clip.reel))?;
                mix_sound(
                    &mut audio,
                    media,
                    clip.source_in,
                    clip.source_out,
                    clip.timeline_in,
                    Overlap::Mix,
                )?;
                mixed_audio_keys.push(key);
            }
        }
    } else {
        clips = audio_tracks
            .iter()
            .map(|&idx| timeline.tracks[idx].clips.len())
            .sum();
        for (order, &idx) in audio_tracks.iter().enumerate() {
            let mut track_audio: Vec<Soundtrack> = Vec::new();
            for clip in &timeline.tracks[idx].clips {
                let media = sources
                    .get(&clip.reel)
                    .ok_or_else(|| format!("Missing source for reel {}", clip.reel))?;
                let overlap = if order == 0 {
                    if clip.transition == "D" {
                        Overlap::Dissolve
                    } else {
                        Overlap::Refuse
                    }
                } else {
                    Overlap::Mix
                };
                if order == 0 {
                    mix_sound(
                        &mut track_audio,
                        media,
                        clip.source_in,
                        clip.source_out,
                        clip.timeline_in,
                        overlap,
                    )?;
                } else {
                    mix_sound(
                        &mut audio,
                        media,
                        clip.source_in,
                        clip.source_out,
                        clip.timeline_in,
                        overlap,
                    )?;
                }
                mixed_audio_keys.push((
                    clip.reel.clone(),
                    clip.source_in,
                    clip.source_out,
                    clip.timeline_in,
                ));
            }
            if order == 0 {
                mix_soundtrack_layers(&mut audio, track_audio)?;
            }
        }
    }

    for placement in sound {
        let key = (
            placement.reel.clone(),
            placement.source_in,
            placement.source_out,
            placement.timeline_in,
        );
        if mixed_audio_keys.contains(&key) {
            continue;
        }
        let media = sources
            .get(&placement.reel)
            .ok_or_else(|| format!("Missing source for reel {}", placement.reel))?;
        mix_sound(
            &mut audio,
            media,
            placement.source_in,
            placement.source_out,
            placement.timeline_in,
            Overlap::Mix,
        )?;
        mixed_audio_keys.push(key);
    }
    Ok((
        crate::footage::Clip {
            width: out_width,
            height: out_height,
            fps: out_fps,
            frames: rendered,
            audio,
        },
        clips,
    ))
}

pub fn operation(name: &str, x: &Value) -> Result<Value, String> {
    match name {
        "timeline_edl" => {
            let mut sources = read_reel_sources(x)?;
            let primary = primary_cut_media(x, &sources)?;
            let fps = integer(x, "fps")?;
            let den = integer(x, "denominator")?;
            let rate = crate::timeline_edl::Rational::checked_new(
                i64::try_from(fps).map_err(|_| "Invalid fps")?,
                i64::try_from(den).map_err(|_| "Invalid denominator")?,
            )
            .filter(|v| v.is_positive())
            .ok_or("Invalid frame rate")?;
            let timeline = crate::timeline_edl::Timeline::from_edl_text(field(x, "text")?, rate)
                .map_err(|e| e.to_string())?;
            let (result, clips) = render_cut(&timeline, &mut sources, &primary, &[])?;
            let mut receipt = media_output(x, &result)?;
            receipt["source_frames"] = json!(if primary.frames.is_empty() {
                primary.audio.first().map_or(0, Soundtrack::frames)
            } else {
                primary.frames.len()
            });
            receipt["clips"] = json!(clips);
            receipt["reels"] = json!(sources.len());
            let xml = timeline.to_xml().map_err(|e| e.to_string())?;
            receipt["xml"] = json!(xml);
            Ok(receipt)
        }
        "nested_sequences" => {
            let fps = match x.get("fps") {
                Some(v) => v.as_u64().ok_or("Invalid fps")?,
                None => 25,
            };
            let den = match x.get("denominator") {
                Some(v) => v.as_u64().ok_or("Invalid denominator")?,
                None => 1,
            };
            let rate = crate::timeline_edl::Rational::checked_new(
                i64::try_from(fps).map_err(|_| "Invalid fps")?,
                i64::try_from(den).map_err(|_| "Invalid denominator")?,
            )
            .filter(|v| v.is_positive())
            .ok_or("Invalid frame rate")?;
            let base = crate::timeline_edl::Timebase::new(rate);
            let mut library = disc_library::nested_sequences::SequenceLibrary::new();
            let sequences = x["sequences"].as_object().ok_or("Provide the sequences")?;
            for (name, text) in sequences {
                let timeline = sequence_timeline(name, text, rate)?;
                library.insert(name, timeline).map_err(|e| e.to_string())?;
            }
            let empty_placements = Vec::new();
            let placements = match x.get("placements") {
                Some(v) => v.as_array().ok_or("Provide the placements")?,
                None => &empty_placements,
            };
            for placement in placements {
                let parent = placement["parent"]
                    .as_str()
                    .ok_or("A placement names the sequence that holds it")?;
                let sequence = placement["sequence"]
                    .as_str()
                    .ok_or("A placement names the sequence it holds")?;
                let track = match placement.get("track") {
                    Some(v) => v.as_u64().ok_or("Invalid track")?,
                    None => 0,
                };
                let track = usize::try_from(track).map_err(|_| "Invalid track")?;
                let at = request_time(&base, placement, "at")?;
                let source_in = match placement.get("source_in") {
                    Some(_) => request_time(&base, placement, "source_in")?,
                    None => crate::timeline_edl::Rational::from_int(0),
                };
                let source_out = match placement.get("source_out") {
                    Some(_) => Some(request_time(&base, placement, "source_out")?),
                    None => None,
                };
                let transition = match placement.get("transition") {
                    Some(v) => v.as_str().ok_or("Invalid transition")?,
                    None => "C",
                };
                library
                    .place_with_transition(
                        parent, track, sequence, at, source_in, source_out, transition,
                    )
                    .map_err(|e| e.to_string())?;
            }
            let options = nested_options(x)?;
            let mut changed_names = Vec::new();
            if let Some(changes_val) = x.get("changes") {
                let changes = changes_val.as_object().ok_or("Invalid changes")?;
                for (name, text) in changes {
                    let timeline = sequence_timeline(name, text, rate)?;
                    library
                        .update_with_options(name, timeline, &options)
                        .map_err(|e| e.to_string())?;
                    changed_names.push(name.clone());
                }
            }
            let updated: Vec<Value> = changed_names
                .iter()
                .map(|name| {
                    let touched = library.instances_of_with_options(name, &options);
                    json!({
                        "sequence": name,
                        "instances": touched.iter().map(|instance| json!({
                            "parent": instance.parent,
                            "track": instance.track,
                            "source_in": instance.source_in.to_f64(),
                            "source_out": instance.source_out.to_f64(),
                            "timeline_in": instance.timeline_in.to_f64(),
                            "duration": instance.duration.to_f64(),
                        })).collect::<Vec<Value>>(),
                    })
                })
                .collect();
            let root = field(x, "root")?;
            let preview_path = match x.get("preview") {
                Some(v) => {
                    let path = v.as_str().ok_or("Invalid preview")?;
                    if !Path::new(path)
                        .extension()
                        .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
                    {
                        return Err("The preview must be a png file".into());
                    }
                    Some(path)
                }
                None => None,
            };
            let flat = library.flatten(root, &options).map_err(|e| e.to_string())?;
            let mut sources = read_reel_sources(x)?;
            let primary = primary_cut_media(x, &sources)?;
            let (result, clips) = render_cut(&flat.timeline, &mut sources, &primary, &flat.sound)?;
            if preview_path.is_some() && result.frames.is_empty() {
                return Err("The cut holds no picture to preview".into());
            }
            let mut receipt = media_output(x, &result)?;
            if let Some(preview) = preview_path {
                write_preview(Path::new(preview), &result)?;
                receipt["preview"] = json!(preview);
            }
            receipt["sequences"] = json!(library.names());
            receipt["instances"] = json!(flat.instances.len());
            receipt["updated"] = json!(updated);
            receipt["markers"] = json!(flat.markers.len());
            receipt["curves"] = json!(flat.curves.len());
            receipt["clips"] = json!(clips);
            receipt["reels"] = json!(sources.len());
            receipt["text"] = json!(flat.timeline.to_edl_text().map_err(|e| e.to_string())?);
            receipt["xml"] = json!(flat.timeline.to_xml().map_err(|e| e.to_string())?);
            Ok(receipt)
        }
        "capture_playbooks" => {
            use crate::capture_playbooks::{Action, ActionExecutor, Playbook, VariableTable};
            let media = media_source(x)?;
            if !media.frames.is_empty() {
                struct VideoExecutor(Mutex<crate::footage::Clip>);
                impl ActionExecutor for VideoExecutor {
                    fn execute(
                        &self,
                        action: &Action,
                        _vars: &VariableTable,
                    ) -> Result<(), String> {
                        let mut media = self.0.lock().map_err(|_| "Capture lock poisoned")?;
                        let arg = |key: &str| {
                            action
                                .arguments
                                .iter()
                                .find(|(k, _)| k == key)
                                .map(|(_, v)| v.as_str())
                                .ok_or_else(|| format!("Missing {key}"))
                        };
                        match action.command.as_str() {
                            "trim" | "silence" => {
                                let start: u64 =
                                    arg("start_ms")?.parse().map_err(|_| "Invalid start_ms")?;
                                let end: u64 =
                                    arg("end_ms")?.parse().map_err(|_| "Invalid end_ms")?;
                                let a = usize::try_from(
                                    u128::from(start) * u128::from(media.fps.0)
                                        / (1000 * u128::from(media.fps.1)),
                                )
                                .map_err(|_| "Range overflow")?;
                                let b = usize::try_from(
                                    u128::from(end) * u128::from(media.fps.0)
                                        / (1000 * u128::from(media.fps.1)),
                                )
                                .map_err(|_| "Range overflow")?;
                                if a >= b || b > media.frames.len() {
                                    return Err("Invalid playbook range".into());
                                }
                                if action.command == "trim" {
                                    media.frames = media.frames[a..b].to_vec();
                                }
                                for track in &mut media.audio {
                                    let first = usize::try_from(
                                        u128::from(start) * u128::from(track.sample_rate) / 1000,
                                    )
                                    .map_err(|_| "Range overflow")?;
                                    let last = usize::try_from(
                                        u128::from(end) * u128::from(track.sample_rate) / 1000,
                                    )
                                    .map_err(|_| "Range overflow")?;
                                    if action.command == "trim" {
                                        *track = cut(track, first, last)?;
                                    } else if last <= track.frames() {
                                        let channels = track.channels;
                                        track.samples[first * channels..last * channels].fill(0.0);
                                    }
                                }
                                Ok(())
                            }
                            "reverse" => {
                                media.frames.reverse();
                                for track in &mut media.audio {
                                    let channels = track.channels;
                                    for i in 0..track.frames() / 2 {
                                        for c in 0..channels {
                                            let j = track.frames() - 1 - i;
                                            track.samples.swap(i * channels + c, j * channels + c);
                                        }
                                    }
                                }
                                Ok(())
                            }
                            "gain" | "normalize" => {
                                if media.audio.is_empty() {
                                    return Err("Source has no audio".into());
                                }
                                let level = if action.command == "gain" {
                                    let v: f32 =
                                        arg("level")?.parse().map_err(|_| "Invalid level")?;
                                    if !v.is_finite() || v < 0.0 {
                                        return Err("Invalid level".into());
                                    }
                                    v
                                } else {
                                    let peak = media
                                        .audio
                                        .iter()
                                        .flat_map(|t| t.samples.iter())
                                        .fold(0.0_f32, |p, s| p.max(s.abs()));
                                    if peak > 0.0 {
                                        1.0 / peak
                                    } else {
                                        1.0
                                    }
                                };
                                for track in &mut media.audio {
                                    for sample in &mut track.samples {
                                        *sample = (*sample * level).clamp(-1.0, 1.0);
                                    }
                                }
                                Ok(())
                            }
                            _ => Err(format!("Unsupported action {}", action.command)),
                        }
                    }
                }
                let playbook = Playbook::parse(field(x, "text")?).map_err(|e| e.to_string())?;
                let executor = VideoExecutor(Mutex::new(media));
                let report =
                    crate::capture_playbooks::run(&playbook, &VariableTable::new(), &executor)
                        .map_err(|e| e.to_string())?;
                if !report.failures.is_empty() {
                    return Err(format!("Playbook action failed: {:?}", report.failures));
                }
                if report.actions_run == 0 {
                    return Err("Playbook executed no actions".into());
                }
                let media = executor
                    .0
                    .into_inner()
                    .map_err(|_| "Capture lock poisoned")?;
                let mut receipt = media_output(x, &media)?;
                receipt["actions_run"] = json!(report.actions_run);
                receipt["triggers_fired"] = json!(report.triggers_fired);
                return Ok(receipt);
            }
            struct Executor(Mutex<Vec<Soundtrack>>);
            impl ActionExecutor for Executor {
                fn execute(&self, action: &Action, _vars: &VariableTable) -> Result<(), String> {
                    let mut tracks = self.0.lock().map_err(|_| "Capture lock poisoned")?;
                    let arg = |key: &str| {
                        action
                            .arguments
                            .iter()
                            .find(|(k, _)| k == key)
                            .map(|(_, v)| v.as_str())
                            .ok_or_else(|| format!("Missing {key}"))
                    };
                    for track in tracks.iter_mut() {
                        match action.command.as_str() {
                            "trim" => {
                                let start: u64 =
                                    arg("start_ms")?.parse().map_err(|_| "Invalid start_ms")?;
                                let end: u64 =
                                    arg("end_ms")?.parse().map_err(|_| "Invalid end_ms")?;
                                let a = usize::try_from(
                                    u128::from(start) * u128::from(track.sample_rate) / 1000,
                                )
                                .map_err(|_| "Range overflow")?;
                                let b = usize::try_from(
                                    u128::from(end) * u128::from(track.sample_rate) / 1000,
                                )
                                .map_err(|_| "Range overflow")?;
                                *track = cut(&track, a, b)?;
                                Ok(())
                            }
                            "gain" => {
                                let level: f32 =
                                    arg("level")?.parse().map_err(|_| "Invalid level")?;
                                if !level.is_finite() || level < 0.0 {
                                    return Err("Invalid level".into());
                                }
                                for sample in &mut track.samples {
                                    *sample = (*sample * level).clamp(-1.0, 1.0);
                                }
                                Ok(())
                            }
                            "normalize" => {
                                let peak =
                                    track.samples.iter().fold(0.0_f32, |v, s| v.max(s.abs()));
                                if peak > 0.0 {
                                    for sample in &mut track.samples {
                                        *sample /= peak;
                                    }
                                }
                                Ok(())
                            }
                            "reverse" => {
                                let channels = track.channels;
                                for channel in 0..channels {
                                    let count = track.frames();
                                    for i in 0..count / 2 {
                                        track.samples.swap(
                                            i * channels + channel,
                                            (count - 1 - i) * channels + channel,
                                        );
                                    }
                                }
                                Ok(())
                            }
                            "silence" => {
                                let start: u64 =
                                    arg("start_ms")?.parse().map_err(|_| "Invalid start_ms")?;
                                let end: u64 =
                                    arg("end_ms")?.parse().map_err(|_| "Invalid end_ms")?;
                                let a = usize::try_from(
                                    u128::from(start) * u128::from(track.sample_rate) / 1000,
                                )
                                .map_err(|_| "Range overflow")?;
                                let b = usize::try_from(
                                    u128::from(end) * u128::from(track.sample_rate) / 1000,
                                )
                                .map_err(|_| "Range overflow")?;
                                if a >= b || b > track.frames() {
                                    return Err("Invalid silence range".into());
                                }
                                let channels = track.channels;
                                track.samples[a * channels..b * channels].fill(0.0);
                                Ok(())
                            }
                            _ => Err(format!("Unsupported action {}", action.command)),
                        }?
                    }
                    Ok(())
                }
            }
            let playbook = Playbook::parse(field(x, "text")?).map_err(|e| e.to_string())?;
            if media.audio.is_empty() {
                return Err("No captured audio".into());
            }
            let executor = Executor(Mutex::new(media.audio));
            let report = crate::capture_playbooks::run(&playbook, &VariableTable::new(), &executor)
                .map_err(|e| e.to_string())?;
            if !report.failures.is_empty() {
                return Err(format!("Playbook action failed: {:?}", report.failures));
            }
            if report.actions_run == 0 {
                return Err("Playbook executed no actions".into());
            }
            let tracks = executor
                .0
                .into_inner()
                .map_err(|_| "Capture lock poisoned")?;
            let mut receipt = media_output(
                x,
                &crate::footage::Clip {
                    width: media.width,
                    height: media.height,
                    fps: media.fps,
                    frames: media.frames,
                    audio: tracks,
                },
            )?;
            receipt["actions_run"] = json!(report.actions_run);
            receipt["triggers_fired"] = json!(report.triggers_fired);
            Ok(receipt)
        }
        "hotkey_macros" => {
            if let Some(connection) = x.get("connection_file").and_then(Value::as_str) {
                let mut request = x.clone();
                let object = request.as_object_mut().ok_or("Invalid hotkey input")?;
                object.remove("connection_file");
                object.remove("source_path");
                object.remove("source");
                object.remove("output");
                return crate::net::Client::load(Path::new(connection))?
                    .call("hotkey_macros", request);
            }
            let mut media = media_source(x)?;
            let mut muted = false;
            let actions = crate::dispatch_shortcut(x, |op| {
                if !matches!(op, crate::hotkey_macros::ExpandedAction::ToggleSourceMute) {
                    return Err(
                        "Use a live studio session for recording, replay or scene actions".into(),
                    );
                }
                muted = !muted;
                Ok(op.to_json())
            })?;
            if actions.is_empty() {
                return Err("Unbound stroke".into());
            }
            if media.audio.is_empty() {
                return Err("Source has no sound to mute".into());
            }
            if muted {
                for audio in &mut media.audio {
                    audio.samples.fill(0.0);
                }
            }
            let mut receipt = media_output(x, &media)?;
            receipt["dispatched"] = actions[0].clone();
            receipt["actions_run"] = json!(actions.len());
            Ok(receipt)
        }
        "proxy_smartrender" => {
            if let Some(mode) = x.get("mode").and_then(Value::as_str) {
                if mode == "render" {
                    let spans = x["spans"].as_array().ok_or("Missing spans")?;
                    if let Some(result) = copy_spans(x, spans)? {
                        return Ok(result);
                    }
                }
                let media = media_source(x)?;
                if media.frames.is_empty() {
                    return Err("Video source required".into());
                }
                if mode == "proxy" {
                    let width =
                        usize::try_from(integer(x, "width")?).map_err(|_| "Invalid width")?;
                    let height =
                        usize::try_from(integer(x, "height")?).map_err(|_| "Invalid height")?;
                    if width < 16
                        || height < 16
                        || width % 2 != 0
                        || height % 2 != 0
                        || width > media.width
                        || height > media.height
                    {
                        return Err(
                            "Proxy dimensions must be even, at least 16, and no larger than source"
                                .into(),
                        );
                    }
                    let mut frames = Vec::with_capacity(media.frames.len());
                    for frame in &media.frames {
                        let mut small = vec![
                            0u8;
                            width
                                .checked_mul(height)
                                .and_then(|n| n.checked_mul(3))
                                .ok_or("Proxy size overflow")?
                        ];
                        for y in 0..height {
                            for xx in 0..width {
                                let sy = y * media.height / height;
                                let sx = xx * media.width / width;
                                let src = (sy * media.width + sx) * 3;
                                let dst = (y * width + xx) * 3;
                                small[dst..dst + 3].copy_from_slice(&frame[src..src + 3]);
                            }
                        }
                        frames.push(small);
                    }
                    let proxy = crate::footage::Clip {
                        width,
                        height,
                        fps: media.fps,
                        frames,
                        audio: media.audio,
                    };
                    let mut receipt = media_output(x, &proxy)?;
                    receipt["mode"] = json!("proxy");
                    return Ok(receipt);
                }
                if mode == "render" {
                    let spans = x
                        .get("spans")
                        .and_then(Value::as_array)
                        .ok_or("Missing spans")?;
                    let mut frames = Vec::new();
                    let mut audio = media.audio.clone();
                    for track in &mut audio {
                        track.samples.clear();
                    }
                    for span in spans {
                        let start = usize::try_from(
                            span.get("start")
                                .and_then(Value::as_u64)
                                .ok_or("Invalid span start")?,
                        )
                        .map_err(|_| "Invalid span start")?;
                        let end = usize::try_from(
                            span.get("end")
                                .and_then(Value::as_u64)
                                .ok_or("Invalid span end")?,
                        )
                        .map_err(|_| "Invalid span end")?;
                        if start >= end || end > media.frames.len() {
                            return Err("Span exceeds source".into());
                        }
                        frames.extend_from_slice(&media.frames[start..end]);
                        for (index, a) in media.audio.iter().enumerate() {
                            let first = frame_to_sample(
                                start as u64,
                                media.fps.0.into(),
                                media.fps.1.into(),
                                a.sample_rate,
                            )?;
                            let last = frame_to_sample(
                                end as u64,
                                media.fps.0.into(),
                                media.fps.1.into(),
                                a.sample_rate,
                            )?
                            .min(a.frames());
                            if last > first {
                                audio[index].samples.extend_from_slice(
                                    &a.samples[first * a.channels..last * a.channels],
                                );
                            }
                        }
                    }
                    let rendered = crate::footage::Clip {
                        width: media.width,
                        height: media.height,
                        fps: media.fps,
                        frames,
                        audio,
                    };
                    let mut receipt = media_output(x, &rendered)?;
                    receipt["mode"] = json!("render");
                    receipt["spans"] = json!(spans.len());
                    return Ok(receipt);
                }
                if mode == "toggle" {
                    let proxy_path = field(x, "proxy_path")?;
                    let proxy = crate::footage::read(Path::new(proxy_path))?;
                    if proxy.frames.is_empty() || proxy.fps.0 == 0 || proxy.fps.1 == 0 {
                        return Err("Invalid proxy video".into());
                    }
                    let switches = x
                        .get("switches")
                        .and_then(Value::as_array)
                        .ok_or("Missing switches")?;
                    let mut transitions = Vec::with_capacity(switches.len());
                    for change in switches {
                        let frame = usize::try_from(
                            change
                                .get("frame")
                                .and_then(Value::as_u64)
                                .ok_or("Invalid switch frame")?,
                        )
                        .map_err(|_| "Invalid switch frame")?;
                        if frame >= media.frames.len() {
                            return Err("Switch exceeds source".into());
                        }
                        let use_proxy = change
                            .get("proxy")
                            .and_then(Value::as_bool)
                            .ok_or("Invalid switch proxy flag")?;
                        transitions.push((frame, use_proxy));
                    }
                    transitions.sort_by_key(|(frame, _)| *frame);
                    let mut use_proxy = x
                        .get("initial_proxy")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let mut next = 0;
                    let mut frames = Vec::with_capacity(media.frames.len());
                    for index in 0..media.frames.len() {
                        while next < transitions.len() && transitions[next].0 <= index {
                            use_proxy = transitions[next].1;
                            next += 1;
                        }
                        if !use_proxy {
                            frames.push(media.frames[index].clone());
                            continue;
                        }
                        let source_time = u128::from(index as u64) * u128::from(media.fps.1);
                        let proxy_index = source_time * u128::from(proxy.fps.0)
                            / (u128::from(media.fps.0) * u128::from(proxy.fps.1));
                        let proxy_index =
                            usize::try_from(proxy_index).map_err(|_| "Proxy frame overflow")?;
                        let frame = proxy
                            .frames
                            .get(proxy_index)
                            .ok_or("Proxy ends before source")?;
                        let mut restored = vec![
                            0;
                            media
                                .width
                                .checked_mul(media.height)
                                .and_then(|n| n.checked_mul(3))
                                .ok_or("Frame size overflow")?
                        ];
                        for y in 0..media.height {
                            for xx in 0..media.width {
                                let sy = y * proxy.height / media.height;
                                let sx = xx * proxy.width / media.width;
                                let src = (sy * proxy.width + sx) * 3;
                                let dst = (y * media.width + xx) * 3;
                                restored[dst..dst + 3].copy_from_slice(&frame[src..src + 3]);
                            }
                        }
                        frames.push(restored);
                    }
                    let rendered = crate::footage::Clip {
                        width: media.width,
                        height: media.height,
                        fps: media.fps,
                        frames,
                        audio: media.audio,
                    };
                    let mut receipt = media_output(x, &rendered)?;
                    receipt["mode"] = json!("toggle");
                    receipt["switches"] = json!(switches.len());
                    return Ok(receipt);
                }
                return Err("Unknown proxy mode".into());
            }
            let track = source(x)?;
            let rate = |key| u32::try_from(integer(x, key)?).map_err(|_| format!("Invalid {key}"));
            let source_rate = crate::proxy_smartrender::FrameRate::new(
                rate("source_rate")?,
                rate("source_den")?,
            )?;
            let proxy_rate =
                crate::proxy_smartrender::FrameRate::new(rate("proxy_rate")?, rate("proxy_den")?)?;
            let requested = integer(x, "frame")?;
            let mapped = source_rate.containing_frame(&proxy_rate, requested)?;
            let start = frame_to_sample(
                mapped,
                integer(x, "source_rate")?,
                integer(x, "source_den")?,
                track.sample_rate,
            )?;
            let end = frame_to_sample(
                mapped.checked_add(1).ok_or("Frame overflow")?,
                integer(x, "source_rate")?,
                integer(x, "source_den")?,
                track.sample_rate,
            )?
            .min(track.frames());
            let segment = cut(&track, start, end)?;
            let mut receipt = output(x, &segment)?;
            receipt["frame"] = json!(mapped);
            receipt["source_frames"] = json!(track.frames());
            Ok(receipt)
        }
        "media_organizer" => {
            if let Some(folder) = x.get("source_folder").and_then(Value::as_str) {
                let extensions = match x.get("extensions") {
                    Some(Value::String(spec)) => crate::media_organizer::parse_extensions(spec),
                    Some(Value::Array(list)) => list
                        .iter()
                        .filter_map(Value::as_str)
                        .flat_map(crate::media_organizer::parse_extensions)
                        .collect(),
                    _ => crate::library::configured_extensions(),
                };
                let probe_content = x
                    .get("probe_content")
                    .and_then(Value::as_bool)
                    .unwrap_or_else(crate::library::configured_probe_content);
                let mut files = crate::media_organizer::media_in_folder_with(
                    Path::new(folder),
                    &extensions,
                    probe_content,
                )?;
                files.sort();
                if files.is_empty() {
                    return Err("No supported media in source folder".into());
                }
                let destination = Path::new(field(x, "output")?);
                if !destination.is_dir() {
                    return Err("Batch output must be a folder".into());
                }
                let mut results = Vec::with_capacity(files.len());
                for file in files {
                    let mut item = x.clone();
                    item.as_object_mut()
                        .ok_or("Invalid batch input")?
                        .remove("source_folder");
                    item["source_path"] = json!(file);
                    results.push(operation(name, &item)?);
                }
                let default_catalog = crate::queue::home().join("recordings.json");
                let catalog_path = x
                    .get("catalog_path")
                    .and_then(Value::as_str)
                    .map(Path::new)
                    .unwrap_or(&default_catalog);
                let catalog = crate::media_organizer::MediaCatalog::load(catalog_path)?;
                let duplicates: Vec<Value> = catalog
                    .duplicate_groups()
                    .iter()
                    .map(|group| {
                        json!({
                            "title":group.keeper().tags.title,
                            "keeper":group.keeper().file_name,
                            "copies":group.entries.iter().map(|entry| json!({
                                "file":entry.file_name,
                                "size_bytes":entry.facts.map(|f| f.size_bytes),
                                "height":entry.facts.and_then(|f| f.height),
                                "audio_channels":entry.facts.and_then(|f| f.audio_channels)
                            })).collect::<Vec<_>>()
                        })
                    })
                    .collect();
                return Ok(
                    json!({"files":results,"count":results.len(),"duplicate_groups":duplicates,"catalog_entries":catalog.len()}),
                );
            }
            let media = media_source(x)?;
            let path = x
                .get("source_path")
                .and_then(Value::as_str)
                .or_else(|| x.get("source").and_then(Value::as_str))
                .ok_or("Missing source_path")?;
            let mut tags = crate::media_organizer::auto_tag(Path::new(
                x["tag_source"].as_str().unwrap_or(path),
            ));
            if let Some(title) = x["title"].as_str() {
                if title.trim().is_empty() || title.chars().any(char::is_control) {
                    return Err("Invalid title".into());
                }
                tags.title = Some(title.trim().to_owned());
            }
            let stem = crate::media_organizer::canonical_stem(&tags);
            let mut options = x.clone();
            let destination = Path::new(field(x, "output")?);
            if destination.is_dir() {
                let extension = if media.frames.is_empty() {
                    "wav"
                } else {
                    "mp4"
                };
                let mut name = format!("{stem}.{extension}");
                if stem.is_empty() || name.contains(['/', '\\']) {
                    return Err("Invalid recording name".into());
                }
                if destination.join(&name).exists() {
                    let original = Path::new(path)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .ok_or("Invalid source name")?;
                    if original.contains(['/', '\\']) || original.chars().any(char::is_control) {
                        return Err("Invalid source name".into());
                    }
                    name = format!("{stem} - {original}.{extension}");
                }
                options["output"] = json!(destination.join(name));
            }
            let x = &options;
            let container_tags = crate::media_pipeline::types::MediaTags {
                title: tags.title.clone().unwrap_or_default(),
                show: None,
                season: tags.season,
                episode: tags.episode,
                episode_title: None,
                year: tags.year,
                genre: None,
                description: None,
                source_service: None,
            };
            let mut receipt = media_output_with_tags(x, &media, Some(&container_tags))?;
            let output_path = Path::new(field(x, "output")?);
            if output_path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("wav"))
            {
                add_wave_tags(output_path, &tags)?;
            }
            {
                let default_catalog = crate::queue::home().join("recordings.json");
                let path = x
                    .get("catalog_path")
                    .and_then(Value::as_str)
                    .map(Path::new)
                    .unwrap_or(&default_catalog);
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                let lock = std::fs::File::options()
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(path.with_added_extension("lock"))
                    .map_err(|e| e.to_string())?;
                lock.lock().map_err(|e| e.to_string())?;
                let mut catalog = if path.exists() {
                    crate::media_organizer::MediaCatalog::load(path)?
                } else {
                    crate::media_organizer::MediaCatalog::new()
                };
                let facts = crate::media_organizer::QualityFacts {
                    size_bytes: std::fs::metadata(output_path)
                        .map_err(|e| e.to_string())?
                        .len(),
                    height: u32::try_from(media.height).ok().filter(|v| *v > 0),
                    bitrate_kbps: None,
                    video_codec: if media.frames.is_empty() {
                        None
                    } else {
                        Some(crate::media_organizer::VideoCodec::H264)
                    },
                    audio_channels: media
                        .audio
                        .first()
                        .and_then(|a| u32::try_from(a.channels).ok()),
                    hdr: None,
                };
                catalog.add_path(output_path, tags.clone(), Some(facts))?;
                catalog.save(path)?;
                receipt["catalog_path"] = json!(path);
                receipt["canonical_name"] = json!(format!(
                    "{stem}.{}",
                    output_path
                        .extension()
                        .unwrap_or_default()
                        .to_string_lossy()
                ));
            }
            receipt["title"] = json!(tags.title);
            receipt["artist"] = json!(tags.artist);
            receipt["album"] = json!(tags.album);
            receipt["track"] = json!(tags.track);
            Ok(receipt)
        }
        _ => Err(format!("Unknown edit operation {name}")),
    }
}
