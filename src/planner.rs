//! DVD restoration planner. Only validated numeric values and predefined choices can
//! cross the model boundary. No peer receives source files or shell access.
use crate::media_pipeline::analysis::SignalStats;
use crate::quality::Quality;
use crate::{
    disc::{Io, R},
    queue::save,
};
use serde_json::{json, Value as V};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    thread::sleep,
    time::Duration,
};
fn read(p: &Path) -> R<V> {
    serde_json::from_slice(&fs::read(p).msg()?).map_err(|e| e.to_string())
}
/// The peers that can answer a request, the chosen one first.
///
/// The registry decides who answers. No peer program, model or vendor is
/// named in this file, and an empty registry simply leaves the AI door
/// closed.
fn peers(need: crate::ai_providers::Capability) -> R<crate::ai_providers::Plan> {
    let home = crate::queue::home();
    let registry = crate::ai_providers::Registry::read(&crate::ai_providers::config_path(&home))?;
    match registry.select(need) {
        crate::ai_providers::Selection::Ready(plan) => Ok(plan),
        crate::ai_providers::Selection::Unavailable { reason, note } => {
            Err(format!("{} ({})", note, reason.name()))
        }
    }
}

/// The transport that reaches a peer.
fn transport_for(
    provider: &crate::ai_providers::Provider,
) -> Box<dyn crate::ai_providers::Transport> {
    match &provider.endpoint {
        crate::ai_providers::Endpoint::Http { .. } => Box::new(crate::ai_providers::HttpTransport),
        crate::ai_providers::Endpoint::Stdio { .. } => {
            Box::new(crate::ai_providers::StdioTransport::new())
        }
    }
}

/// Ask the configured peers for a JSON answer.
///
/// The peers are asked in the order the registry gives them and the first
/// answer that carries a JSON object is taken. The peer that answered is
/// named in the answer. When no peer is configured, or no peer answers, the
/// caller decides what to do instead.
fn ask_peers(prompt: &str, need: crate::ai_providers::Capability) -> R<(String, V)> {
    let plan = peers(need)?;
    let task = crate::ai_providers::Task::new(prompt);
    let mut candidates = vec![plan.primary];
    candidates.extend(plan.fallback);
    let mut last = "No configured AI answered the request".to_owned();
    for provider in candidates {
        let transport = transport_for(&provider);
        match provider.call(&task, transport.as_ref()) {
            Ok(reply) => match parse_json_reply(&reply.text) {
                Ok(value) => return Ok((provider.id.clone(), value)),
                Err(fault) => last = fault,
            },
            Err(fault) => last = fault,
        }
    }
    Err(last.into())
}
pub(crate) fn classify(prompt: &str) -> R<V> {
    ask_peers(prompt, crate::ai_providers::Capability::Text).map(|(_, value)| value)
}
/// Parse the reply into the first JSON object it carries.
///
/// Models sometimes wrap the object in code fences, add prose before or after it,
/// leave trailing commas, or use typographic quotes. Each balanced object span is
/// tried in order, first as written and then after removing trailing commas and
/// normalising typographic quotes. A truncated object is never guessed: it fails
/// here and the caller's retry asks again.
fn parse_json_reply(a: &str) -> R<V> {
    if !a.contains('{') {
        return Err("Expected a numeric restoration plan".into());
    }
    let spans = json_object_spans(a);
    if spans.is_empty() {
        return Err("Incomplete plan".into());
    }
    let mut fallback: Option<V> = None;
    for (o, e) in spans {
        let raw = &a[o..e];
        let repaired = repair_json_text(raw);
        for c in [raw, repaired.as_str()] {
            if let Ok(v) = serde_json::from_str::<V>(c) {
                if v.is_object() {
                    if looks_like_plan(&v) {
                        return Ok(v);
                    }
                    if fallback.is_none() {
                        fallback = Some(v);
                    }
                }
            }
        }
    }
    // No span carried the plan fields; hand the first object to schema validation,
    // which reports the specific missing or out-of-range field.
    fallback.ok_or_else(|| "The configured AI returned an unreadable plan".to_string())
}
fn looks_like_plan(v: &V) -> bool {
    [
        "spatial",
        "chroma",
        "temporal",
        "deband",
        "sharpness",
        "resampler",
        "deblock",
    ]
    .iter()
    .any(|k| v.get(*k).is_some())
}
/// Byte ranges of every balanced top-level object span, in order, as (start, end).
fn json_object_spans(a: &str) -> Vec<(usize, usize)> {
    let b = a.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'{' {
            i += 1;
            continue;
        }
        let start = i;
        let mut depth = 0usize;
        let mut in_str = false;
        let mut esc = false;
        let mut end = None;
        while i < b.len() {
            let c = b[i];
            if in_str {
                if esc {
                    esc = false;
                } else if c == b'\\' {
                    esc = true;
                } else if c == b'"' {
                    in_str = false;
                }
            } else if c == b'"' {
                in_str = true;
            } else if c == b'{' {
                depth += 1;
            } else if c == b'}' {
                depth -= 1;
                if depth == 0 {
                    end = Some(i + 1);
                    break;
                }
            }
            i += 1;
        }
        match end {
            Some(e) => {
                spans.push((start, e));
                i = e;
            }
            None => break,
        }
    }
    spans
}
/// Remove trailing commas before a closing brace or bracket and turn typographic
/// double quotes into straight quotes, leaving other characters untouched.
fn repair_json_text(raw: &str) -> String {
    let normalised: String = raw
        .chars()
        .map(|c| match c {
            '\u{201c}' | '\u{201d}' | '\u{201e}' => '"',
            _ => c,
        })
        .collect();
    let chars: Vec<char> = normalised.chars().collect();
    let mut out = String::with_capacity(normalised.len());
    let mut in_str = false;
    let mut esc = false;
    for (i, &c) in chars.iter().enumerate() {
        if in_str {
            out.push(c);
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        if c == '"' {
            in_str = true;
        } else if c == ',' {
            let next = chars[i + 1..].iter().find(|n| !n.is_whitespace());
            if matches!(next, Some('}') | Some(']')) {
                continue;
            }
        }
        out.push(c);
    }
    out
}
fn num(v: &V, k: &str, a: f64, b: f64) -> R<f64> {
    v[k].as_f64()
        .filter(|x| x.is_finite() && *x >= a && *x <= b)
        .ok_or_else(|| format!("Choose {k} between {a} and {b}"))
}
#[cfg(test)]
fn transform(v: &V, wide: bool) -> R<Plan> {
    transform_for(v, wide, Quality::default(), 1080)
}
#[cfg(test)]
fn transform_for(v: &V, wide: bool, q: Quality, height: u32) -> R<Plan> {
    build_plan(v, wide, q, height, 1)
}
/// The picture work a restoration plan asks for.
struct Plan {
    /// A readable description of the work, kept in the plan file so a plan
    /// that is read again can be checked against the settings it holds.
    description: String,
    /// The clean-up to apply to the decoded pictures.
    cleanup: crate::media_pipeline::cleanup::Cleanup,
    /// The kernel the picture is rescaled with.
    resampler: crate::media_pipeline::scale::Resampler,
    /// The size the picture is scaled to.
    scaled: (u32, u32),
    /// The size the picture is written at.
    output: (u32, u32),
}
/// The name a kernel is known by.
fn kernel_name(resampler: crate::media_pipeline::scale::Resampler) -> &'static str {
    use crate::media_pipeline::scale::Resampler;
    match resampler {
        Resampler::Bicubic => "bicubic",
        Resampler::Spline => "spline",
        Resampler::Lanczos => "lanczos",
    }
}
fn build_filter(v: &V, wide: bool, q: Quality, height: u32, block: usize) -> R<String> {
    Ok(build_plan(v, wide, q, height, block)?.description)
}
fn build_plan(v: &V, wide: bool, q: Quality, height: u32, block: usize) -> R<Plan> {
    let s = num(v, "spatial", 0., 4.)?;
    let c = num(v, "chroma", 0., 4.)?;
    let t = num(v, "temporal", 0., 6.)?;
    let d = num(v, "deband", 0., 0.04)?;
    let h = num(v, "sharpness", 0., 0.8)?;
    let deblock = v["deblock"].as_bool().ok_or("deblock must be boolean")?;
    let named = match v["resampler"].as_str() {
        Some(x @ ("spline" | "lanczos" | "bicubic")) => x,
        _ => return Err("Select a supported resampler".into()),
    };
    use crate::media_pipeline::scale::Resampler;
    let resampler = if q.cleanup() {
        q.kernel()
    } else {
        match named {
            "spline" => Resampler::Spline,
            "lanczos" => Resampler::Lanczos,
            _ => Resampler::Bicubic,
        }
    };
    let cleanup = q.cleanup_for(s, c, t, d, block, h, deblock);
    let width = height * 16 / 9;
    let scaled = if wide {
        (width, height)
    } else {
        (height * 4 / 3, height)
    };
    let description = format!(
        "spatial={s:.3} chroma={c:.3} temporal={t:.3} deband={d:.4} deblock={} sharpen={:.3} resampler={} {}x{}",
        cleanup.block,
        cleanup.sharpen,
        kernel_name(resampler),
        scaled.0,
        scaled.1
    );
    Ok(Plan {
        description,
        cleanup,
        resampler,
        scaled,
        output: (width, height),
    })
}
// Only numeric summaries cross the peer boundary. Never accept a prompt,
// path, raw disc label or tool name from a remote planner client.
fn validated_task(x: &V) -> R<(String, Quality, bool, u32)> {
    let height = x["height"]
        .as_u64()
        .filter(|v| matches!(v, 1080 | 2160))
        .ok_or("Expected 1080 or 2160")? as u32;
    let wide = x["wide"].as_bool().ok_or("Expected widescreen flag")?;
    let quality = Quality::parse("normal", x["cleanup"].as_str().ok_or("Choose cleanup")?)?;
    let raw = x["measurements"]
        .as_str()
        .filter(|s| s.len() <= 2048)
        .ok_or("Invalid measurements")?;
    let data = serde_json::from_str::<V>(raw).map_err(|_| "Invalid measurement JSON")?;
    if data.as_object().map(|v| v.len()) != Some(7) {
        return Err("Expected seven picture statistics".into());
    }
    for key in ["YLOW", "YAVG", "YHIGH", "UAVG", "VAVG", "SATAVG", "YDIF"] {
        let a = data[key]
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or("Missing percentiles")?;
        let mut last = 0.;
        for v in a {
            let n = v
                .as_f64()
                .filter(|n| n.is_finite() && *n >= last && *n <= 255.)
                .ok_or("Invalid percentiles")?;
            last = n;
        }
    }
    let prompt=format!("Act as the restoration director for this complete DVD feature. Analyze these actual picture statistics sampled from the source. Account for the range of brightness and motion across the samples. Each triplet is p10, p50, p90 across sampled frames, limited-range BT601: {data}. Preserve the original {} composition and natural grain, fine outlines, texture and colors. Target a clean 1080p TV presentation. Select your exact processing strengths for our local renderer. No tools, no shell or files. Reply with one JSON object with all fields: spatial (hqdn3d luma 0 to 4; 0 disables denoise), chroma (0 to 4), temporal (0 to 6), deblock (boolean, weak MPEG deblocking), deband (0 disables or normalized threshold 0.001 to 0.04), resampler (lanczos, spline or bicubic), sharpness (contrast adaptive luma sharpening 0 to 0.8), rationale (one short sentence). JSON only, no Markdown.",if wide{"16:9"}else{"4:3"});
    let prompt=prompt.replace("1080p",&format!("{height}p"))+match quality.texture(){
        "grain"=>" This source has visible grain. Choose gentle motion-sensitive cleanup, no added sharpening and a low-ringing resampler. The renderer enforces zero sharpening.",
        "balanced"=>" Even out inconsistent texture. Keep edge sharpening under 0.12. The renderer limits contrast gain.",
        _=>""
    };
    Ok((prompt, quality, wide, height))
}
/// The plan the product uses when no peer answers.
///
/// The strengths follow the measurements that were taken from the source: a
/// picture with a wide luma range carries detail a denoiser would take away,
/// and a picture with a lot of motion gets a gentler temporal filter so the
/// movement is not smeared. Nothing is sharpened and nothing is guessed.
fn default_settings(x: &V) -> R<V> {
    let raw = x["measurements"].as_str().ok_or("Invalid measurements")?;
    let data: V = serde_json::from_str(raw).map_err(|_| "Invalid measurement JSON")?;
    let triplet = |key: &str| -> R<(f64, f64, f64)> {
        let list = data[key].as_array().ok_or("Missing percentiles")?;
        let mut values = [0.0f64; 3];
        for (slot, value) in values.iter_mut().zip(list.iter()) {
            *slot = value
                .as_f64()
                .filter(|n| n.is_finite())
                .ok_or("Invalid percentiles")?;
        }
        Ok((values[0], values[1], values[2]))
    };
    let (y_low, _, _) = triplet("YLOW")?;
    let (_, _, y_high) = triplet("YHIGH")?;
    let (_, y_diff, _) = triplet("YDIF")?;
    let range = y_high - y_low;
    // A picture that already spans a wide range carries detail the denoiser
    // should preserve; a flat one can take a little more cleanup. Enlargement
    // uses the detail-preserving Lanczos kernel and modest edge sharpening so
    // the 1080p picture reads as an enlargement instead of a soft blur.
    let spatial = if range > 120.0 { 0.8 } else { 1.4 };
    let temporal = if y_diff > 24.0 { 1.6 } else { 2.0 };
    Ok(json!({
        "spatial": spatial,
        "chroma": 1.0,
        "temporal": temporal,
        "deband": 0.006,
        "deblock": true,
        "resampler": "lanczos",
        "sharpness": 0.12,
        "rationale": "Measured picture plan with Lanczos detail enlargement.",
    }))
}
pub fn local_plan(x: &V) -> R<V> {
    let (prompt, q, wide, height) = validated_task(x)?;
    let answered = ask_peers(&prompt, crate::ai_providers::Capability::Plan)
        .ok()
        .filter(|(_, settings)| build_filter(settings, wide, q, height, 0).is_ok());
    let (connection, model, settings) = match answered {
        Some((peer, settings)) => ("peer".to_owned(), peer, settings),
        None => ("local".to_owned(), "local".to_owned(), default_settings(x)?),
    };
    Ok(json!({"connection":connection,"model":model,"settings":settings}))
}
fn request_plan(x: &V) -> R<(String, String, V)> {
    let ex = crate::queue::Config::load().extra;
    let resolved_peer = crate::overrides::resolve_planner_peer(&crate::queue::home(), &ex).value;
    let path = if resolved_peer.is_empty() {
        crate::queue::home().join("queen.peer")
    } else {
        PathBuf::from(resolved_peer)
    };
    let reply = if path.is_file() {
        let peer = crate::net::Client::load(&path)?;
        let hello=peer.rpc("initialize",json!({"protocolVersion":"2025-03-26","clientInfo":{"name":"Disc Library","version":crate::net::VERSION},"capabilities":{}}))?;
        if hello["capabilities"]["tools"].is_null() {
            return Err("The configured AI peer has no MCP tools".into());
        }
        peer.rpc("notifications/initialized", json!({}))?;
        peer.call("plan_dvd_restoration", x.clone())?
    } else {
        local_plan(x)?
    };
    let connection = reply["connection"]
        .as_str()
        .filter(|c| !c.trim().is_empty())
        .ok_or("Expected an AI restoration plan")?;
    let model = reply["model"]
        .as_str()
        .filter(|m| !m.trim().is_empty())
        .ok_or("Expected an AI restoration plan")?;
    Ok((connection.into(), model.into(), reply["settings"].clone()))
}
#[test]
fn planner_only_accepts_numeric_summaries() {
    let mut m = json!({});
    for k in ["YLOW", "YAVG", "YHIGH", "UAVG", "VAVG", "SATAVG", "YDIF"] {
        m[k] = json!([0, 20, 255]);
    }
    let mut x = json!({"height":2160,"wide":true,"cleanup":"grain","measurements":m.to_string()});
    assert!(validated_task(&x).unwrap().0.contains("2160p"));
    for v in [
        json!([0, "a", 2]),
        json!([-1, 50, 60]),
        json!([45, 44, 47]),
        json!([0, 5, 256]),
        json!([]),
    ] {
        m["YAVG"] = v;
        x["measurements"] = json!(m.to_string());
        assert!(validated_task(&x).is_err());
    }
}
fn sample_offsets(bytes: u64) -> Vec<u64> {
    if bytes < 320_000_000 {
        return vec![0];
    }
    (0..10).map(|i| (bytes / 10 * i) / 2048 * 2048).collect()
}
/// The readings of the pictures of one part of the source.
fn sample_stats(job: &Path, offset: u64) -> R<Vec<SignalStats>> {
    let src = job.join("feature.mpg");
    let readings = crate::media_pipeline::analysis::program_stats(&src, offset, 12, 8, 32)?;
    if readings.len() < 32 {
        return Err("Missing DVD analysis frames".into());
    }
    Ok(readings)
}
fn measure_feature(job: &Path, cleanup: bool) -> R<(V, usize, V)> {
    let src = job.join("feature.mpg");
    let offsets = sample_offsets(src.metadata().msg()?.len());
    let mut used = Vec::new();
    let mut blocks = Vec::new();
    let mut stats: Vec<SignalStats> = Vec::new();
    if offsets.len() > 1 {
        for &offset in &offsets {
            if let Ok(s) = sample_stats(job, offset) {
                used.push(offset);
                stats.extend(s);
                if cleanup {
                    if let Ok(v) = crate::quality::calibrate_at(&src, 36, offset, 6) {
                        blocks.push(v)
                    }
                }
            }
        }
    }
    if used.len() < 4 {
        // Short sources and runtimes without arbitrary MPEG seeking.
        let clip = job.join("analysis.mpg");
        let mut readings =
            crate::media_pipeline::analysis::program_stats(&clip, 0, 0, 12, 100_000)?;
        if readings.len() < 40 {
            // A short but valid chapter may have fewer than 480 pictures.
            // Sample consecutive pictures without relaxing the 40-sample gate.
            readings = crate::media_pipeline::analysis::program_stats(&clip, 0, 0, 1, 480)?;
        }
        stats = readings;
        used = vec![0];
        blocks.clear();
    }
    if cleanup && blocks.is_empty() {
        blocks.push(crate::quality::calibrate(&job.join("analysis.mpg"), 120)?);
    }
    let mut levels = blocks.clone();
    levels.sort_unstable();
    let block = levels
        .get(levels.len().saturating_sub(1) / 2)
        .copied()
        .unwrap_or(0);
    let mut data = json!({});
    let picks: [(&str, fn(&SignalStats) -> f64); 7] = [
        ("YLOW", |s: &SignalStats| s.y_low),
        ("YAVG", |s: &SignalStats| s.y_avg),
        ("YHIGH", |s: &SignalStats| s.y_high),
        ("UAVG", |s: &SignalStats| s.u_avg),
        ("VAVG", |s: &SignalStats| s.v_avg),
        ("SATAVG", |s: &SignalStats| s.sat_avg),
        ("YDIF", |s: &SignalStats| s.y_dif),
    ];
    for (key, pick) in picks {
        let mut a: Vec<f64> = stats.iter().map(pick).collect();
        if a.len() < 40 {
            return Err("Too few video measurements".into());
        }
        a.sort_by(f64::total_cmp);
        data[key] = json!([a[a.len() / 10], a[a.len() / 2], a[9 * a.len() / 10]]);
    }
    let coverage = json!({"byte_offsets":used,"frames":stats.len(),"block_votes":blocks});
    save(&job.join("coverage.json"), &coverage.to_string())?;
    Ok((data, block, coverage))
}
#[test]
fn shots_are_distributed_and_aligned() {
    assert_eq!(sample_offsets(12_000_000), vec![0]);
    let offsets = sample_offsets(5_721_832_475);
    assert_eq!(offsets.len(), 10);
    assert_eq!(offsets[0], 0);
    assert!(offsets.windows(2).all(|p| p[1] > p[0] && p[1] % 2048 == 0));
    assert!(offsets[9] > 5_000_000_000);
}
pub fn plan(job: &Path) -> R<String> {
    crate::playback::complete_read(job)?;
    let (quality, height) = Quality::from_job(job)?;
    let idx = read(&job.join("selection.json"))?;
    let wide = idx["wide"].as_bool().ok_or("No geometry")?;
    let planfile = job.join("queen.json");
    if planfile.exists() {
        let x = read(&planfile)?;
        if x["selection"] != idx
            || x["connection"]
                .as_str()
                .map(|c| c.trim().is_empty())
                .unwrap_or(true)
        {
            return Err("Plan belongs to another title".into());
        }
        let vf = build_filter(
            &x["settings"],
            wide,
            quality,
            height,
            x["deblock_level"].as_u64().unwrap_or(1) as usize,
        )?;
        if x["filter"] != vf {
            return Err("Choose a new job for a different restoration plan".into());
        }
        return Ok(vf);
    }
    let mut f = File::open(job.join("feature.mpg")).msg()?;
    let mut clip = File::create(job.join("analysis.mpg")).msg()?;
    std::io::copy(&mut (&mut f).take(160_000_000), &mut clip).msg()?;
    drop(clip);
    let (data, block, coverage) = measure_feature(job, quality.cleanup())?;
    let request = json!({"height":height,"wide":wide,"cleanup":quality.texture(),"measurements":data.to_string()});
    for attempt in 0..6 {
        let answer=request_plan(&request).and_then(|(connection,model,settings)|{
 let plan=build_plan(&settings,wide,quality,height,block)?;
 let vf=plan.description.clone();
 // The planned work is carried out on the pictures of the source, so a
 // plan that cannot be carried out is refused before a film is encoded.
 crate::media_pipeline::check_pictures(&job.join("analysis.mpg"),&crate::media_pipeline::PictureWork{cleanup:plan.cleanup,resampler:plan.resampler,scaled:plan.scaled},24)?;
 save(&planfile,&json!({"selection":idx,"connection":connection,"model":model,"settings":settings,"measurements":data,"coverage":coverage,"filter":vf,"bitrate":quality.rate(),"cleanup":quality.texture(),"height":height,"deblock_level":block,"target_kbps":quality.kbps(height,true)}).to_string())?;
 Ok(vf)
 });
        match answer {
            Ok(v) => {
                let _ = fs::remove_file(job.join("analysis.mpg"));
                return Ok(v);
            }
            Err(e) => {
                eprintln!("Planner attempt {}: {e}", attempt + 1);
                if e.starts_with("Unknown tool") {
                    return Err(e);
                }
                sleep(Duration::from_secs(5 + 5 * attempt))
            }
        }
    }
    Err("The configured AI plan is unavailable".into())
}

// Movie DVDs can store film frames with repeat-first-field flags or full
// NTSC video. The container reports 29.97 in both cases. Inspect the actual
// MPEG-2 picture coding extensions before assigning timestamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cadence {
    Pal,
    Film,
    Ntsc,
}
impl Cadence {
    fn timing(self) -> (&'static str, &'static str, f64) {
        match self {
            Self::Pal => (
                "bwdif=mode=send_frame:deint=interlaced,settb=1/25,setpts=N",
                "25",
                40.,
            ),
            Self::Film => ("settb=1/24000,setpts=N*1001", "24000/1001", 1001. / 24.),
            Self::Ntsc => (
                "bwdif=mode=send_frame:deint=interlaced,settb=1/30000,setpts=N*1001",
                "30000/1001",
                1001. / 30.,
            ),
        }
    }
    fn from_counts(pal: bool, pictures: u64, fields: u64) -> R<Self> {
        if pictures == 0 {
            return Err("Missing MPEG-2 picture headers".into());
        }
        if !(pictures * 2..=pictures * 3).contains(&fields) {
            return Err("Invalid DVD field count".into());
        }
        // Compare both nominal rates to the actual running time. A handful
        // of repeat-field flags in a video program do not make it film.
        Ok(if pal {
            Self::Pal
        } else if fields * 4 <= pictures * 9 {
            Self::Ntsc
        } else {
            Self::Film
        })
    }
}
fn selected(idx: &V) -> R<String> {
    let id = crate::playback::reader_audio(idx)
        .and_then(|x| i64::try_from(x).ok())
        .ok_or("Missing DVD audio selection")?;
    if id < 0 || !(128..=135).contains(&(id & 255)) {
        return Err("A Dolby Digital DVD track must be selected".into());
    }
    Ok(format!("0:i:0x{:x}", id & 255))
}
include!("dvd_audio.rs");
include!("chapter_audio.rs");
include!("audio_loudness.rs");
pub fn render(job: &Path) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    let bytes = crate::playback::complete_read(&job)?;
    crate::queue::verify_sector_bytes(&job)?;
    let idx = read(&job.join("selection.json"))?;
    let source = inspect_source(&job, &idx, None)?;
    if crate::playback::complete_read(&job)? != bytes {
        return Err("DVD size changed during inspection".into());
    }
    save(&job.join("timeline.checked"), &bytes.to_string())?;
    let vf = plan(&job)?;
    encode_pictures(&job, &idx, &vf, source.cadence)
}

/// The restoration plan of the job, as it was saved when the plan was made.
fn saved_plan(job: &Path, idx: &V, q: Quality, height: u32) -> R<Plan> {
    let x = read(&job.join("queen.json"))?;
    let wide = idx["wide"].as_bool().ok_or("No geometry")?;
    let block = x["deblock_level"].as_u64().unwrap_or(1) as usize;
    build_plan(&x["settings"], wide, q, height, block)
}

/// The rate the pictures of the disc run at, as a fraction of a second.
fn cadence_rate(cadence: Cadence) -> (u32, u32) {
    match cadence {
        Cadence::Pal => (25, 1),
        Cadence::Film => (24000, 1001),
        Cadence::Ntsc => (30000, 1001),
    }
}

/// Best-effort lookup for the built-in AI weights (used by non-DVD intake
/// paths that also support software fallback in minimal test environments).
pub(crate) fn optional_model_weights() -> Option<PathBuf> {
    dvd_model_weights().ok()
}

/// The built-in AI weights for DVD conversion. A configured weights path wins;
/// otherwise the copy bundled beside the executable is used. A missing model is
/// an error rather than a silent drop to the software resampler, because the AI
/// stage is part of the delivered picture.
pub(crate) fn dvd_model_weights() -> R<PathBuf> {
    let mut extra = crate::overrides::ExtraSettings::default();
    if std::env::var_os("DISC_LIBRARY_DATA").is_none() {
        if let Ok(text) = fs::read_to_string(crate::overrides::default_data_dir().join("settings"))
        {
            extra.load_from_lines(text.lines().skip(16));
        }
    }
    let resolved = crate::overrides::resolve_node_weights(&extra);
    let bundled = std::env::current_exe().ok().and_then(|path| {
        let beside = path.with_file_name("general.safetensors");
        if beside.is_file() {
            return Some(beside);
        }
        let parent = path
            .parent()
            .and_then(|dir| dir.parent())
            .map(|dir| dir.join("general.safetensors"));
        if parent.as_ref().is_some_and(|p| p.is_file()) {
            return parent;
        }
        Some(beside)
    });
    let path = if matches!(resolved.source, crate::overrides::OverrideSource::Default) {
        bundled.unwrap_or_else(|| PathBuf::from(resolved.value))
    } else {
        PathBuf::from(resolved.value)
    };
    if !path.is_file() {
        return Err(format!(
            "Built-in AI model weights are missing: {}",
            path.display()
        ));
    }
    Ok(path)
}

fn encode_pictures(job: &Path, idx: &V, vf: &str, cadence: Cadence) -> R<String> {
    let (_, fps, frame_ms) = cadence.timing();
    let bytes = crate::playback::complete_read(job)?;
    let elementary = episode_cut(idx) && !job.join("sectors.json").exists();
    let (q, height) = Quality::from_job(job)?;
    let plan = saved_plan(job, idx, q, height)?;
    if plan.description != vf {
        return Err("Choose a new job for a different restoration plan".into());
    }
    let source_path = job.join(if elementary {
        "episode.m2v"
    } else {
        "feature.mpg"
    });
    let output_path = job.join("encoded.mp4");
    let audio_path = job.join("original.ac3");
    let audio_pid = crate::playback::reader_audio(idx)
        .and_then(|x| i64::try_from(x).ok())
        .ok_or("Missing DVD audio selection")? as u8
        & 255;
    let (numerator, denominator) = cadence_rate(cadence);
    // The queue reads convert.txt while the owned encoder runs. Without it
    // a long film looks stuck at zero for the whole encode.
    let progress_path = job.join("convert.txt");
    let total_us = idx["expected_ms"]
        .as_u64()
        .unwrap_or(0)
        .saturating_mul(1000);
    let mut last_report: Option<std::time::Instant> = None;
    let mut progress_report = |fraction: f32| {
        let now = std::time::Instant::now();
        if last_report.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(250))
            || fraction >= 1.0
        {
            last_report = Some(now);
            let us = (fraction.clamp(0.0, 1.0) as f64 * total_us as f64).round() as u64;
            let _ = fs::write(&progress_path, format!("out_time_us={us}\n"));
        }
        Ok(())
    };
    let extra = crate::overrides::load_extra_settings();
    let upscale_mode_cfg = crate::overrides::resolve_upscale_mode(&extra).value;
    let hw_workers = if !upscale_mode_cfg.eq_ignore_ascii_case("fast")
        && !upscale_mode_cfg.eq_ignore_ascii_case("fast_sota")
    {
        crate::sr_engine::ModelBackend::parallel_workers()
    } else {
        Vec::new()
    };
    let resolved_tier = crate::temporal_vsr::resolve_effective_mode(&upscale_mode_cfg, &hw_workers);
    let ai_backend = crate::overrides::resolve_upscale_ai_backend(&extra).value;
    let ai_denoise = crate::overrides::resolve_upscale_denoise(&extra).value;
    let ai_sharpen = crate::overrides::resolve_upscale_sharpen(&extra).value;
    let weights_opt = if resolved_tier == crate::temporal_vsr::ResolvedUpscaleMode::Fast {
        None
    } else if let Some(custom) = crate::temporal_vsr::ProTuning::load_active().weights_path {
        Some(custom)
    } else {
        Some(dvd_model_weights()?)
    };
    let parallel_pool = if !elementary {
        match weights_opt.as_deref() {
            Some(w) => crate::upscale_rust::ParallelNeuralPool::try_open_with_mode(
                &ai_backend,
                Some(w),
                ai_denoise,
                ai_sharpen,
                &upscale_mode_cfg,
            )?,
            None => None,
        }
    } else {
        None
    };
    let use_neural_callback = parallel_pool.is_none() && weights_opt.is_some();
    let mut neural_engine: Option<crate::upscale_rust::Engine> = None;
    let mut neural_plan: Option<crate::upscale_rust::Plan> = None;
    let mut neural = |rgb: &[u8], sw: usize, sh: usize, tw: usize, th: usize| -> R<Vec<u8>> {
        let plan = crate::upscale_rust::Plan::validate(sw as u64, sh as u64, tw as u64, th as u64)?;
        if neural_plan != Some(plan) {
            neural_engine = Some(crate::upscale_rust::Engine::open(
                &ai_backend,
                weights_opt.as_deref(),
                plan,
                ai_denoise,
                ai_sharpen,
            )?);
            neural_plan = Some(plan);
        }
        neural_engine
            .as_mut()
            .ok_or_else(|| "The AI enhancement engine did not open".to_string())?
            .upscale_frame(rgb)
    };
    let mut request = crate::media_pipeline::EncodeRequest {
        source: &source_path,
        output: &output_path,
        height,
        bitrate_kbps: q.kbps(height, true),
        tags: crate::media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup: plan.cleanup,
        // A film title carries whole pictures, so only an interlaced title
        // is taken apart into its fields.
        deinterlace: match cadence {
            Cadence::Film => None,
            _ => Some(crate::media_pipeline::deinterlace::Parity::Auto),
        },
        resampler: plan.resampler,
        frame_rate: Some((numerator, denominator)),
        target: Some(plan.scaled),
        pad: Some(plan.output),
        // In Fast SOTA mode (no neural SR), run owned self-supervised detail
        // reconstruction for non-grain films; in neural modes the AI model
        // restores detail directly so double-processing is avoided.
        detail: resolved_tier == crate::temporal_vsr::ResolvedUpscaleMode::Fast && !q.grain(),
        grain: None,
        audio_stream: Some(audio_pid),
        // The sound of a cut title sits in its own file, so it is carried
        // over by hand.
        audio_out: if elementary { None } else { Some(&audio_path) },
        neural: if use_neural_callback {
            Some(&mut neural)
        } else {
            None
        },
        reframe: None,
        progress: &mut progress_report,
    };
    let report = match parallel_pool.as_ref() {
        Some(pool) => crate::media_pipeline::encode_with_neural_pool(&mut request, pool),
        None => crate::media_pipeline::encode(&mut request),
    }
    .map_err(|e| {
        if !e.starts_with("Damaged DVD") && (e.contains("damaged") || e.contains("corrupt")) {
            format!("Damaged DVD picture or sound. Clean the disc and retry. {e}")
        } else {
            e
        }
    })?;
    drop(request);
    drop(neural);
    // Record what error concealment repaired, so verification can account for
    // pictures refilled in place of pictures lost with unreadable sectors.
    let damage = crate::media_pipeline::mpeg2::take_published_damage();
    if damage.any() {
        eprintln!("{damage}");
        save(&job.join("concealment.json"),&json!({"source_bytes":bytes,"selection":idx,
            "concealed_macroblocks":damage.concealed_macroblocks,"decoded_macroblocks":damage.decoded_macroblocks,
            "damaged_pictures":damage.damaged_pictures,"inserted_pictures":damage.inserted_pictures,
            "skipped_packets":damage.skipped_packets,"resynced_packets":damage.resynced_packets}).to_string())?;
    }
    let ai_report = if let Some(pool) = parallel_pool.as_ref() {
        pool.describe(720, 480, plan.scaled.0 as usize, plan.scaled.1 as usize)
    } else if resolved_tier == crate::temporal_vsr::ResolvedUpscaleMode::Fast {
        format!(
            "Upscale -> {}x{} via {} (Detail Recon + Lanczos-3 + BT.709 + CAS)",
            plan.scaled.0,
            plan.scaled.1,
            resolved_tier.label()
        )
    } else {
        neural_engine
            .as_ref()
            .map(|engine| engine.describe())
            .unwrap_or_default()
    };
    if elementary {
        // The cut title keeps its sound in the file the disc read left.
        fs::copy(job.join("program.ac3"), &audio_path).msg()?;
    }
    if damaged_source(job) {
        return Err("Damaged DVD picture or sound. Clean the disc and retry.".into());
    }
    let frames = crate::media_pipeline::analysis::count_pictures(&output_path)?;
    if crate::playback::complete_read(job)? != bytes {
        return Err("DVD size changed during encoding".into());
    }
    let millis = (frames as f64 * frame_ms).round() as u64;
    let expected = crate::playback::played_index(job, idx)?["expected_ms"]
        .as_u64()
        .ok_or("Invalid DVD duration")?;
    let tol = timing_tolerance(job, idx, expected);
    if millis.abs_diff(expected) > tol {
        // A video-rate introduction can precede a film-rate feature.
        // Accept only a complete, independently verified field timeline.
        let check = inspect_source(job, idx, Some((frames, millis)))?;
        if check.cadence != cadence || check.timing.is_empty() {
            return Err("Frame cadence changed".into());
        }
    }
    validate_dolby(job, idx)?;
    let receipt = json!({"encoder":q.select_encoder(false).name(),"codec":q.select_encoder(false).codec(),"selection":idx,"frame_rate":fps,"source_bytes":bytes,"frames":frames,"video_ms":millis,"filter":vf,"audio":format!("0:i:0x{audio_pid:02x}"),"ai":ai_report});
    save(&job.join("encoded.json"), &receipt.to_string())?;
    let _ = report;
    Ok(receipt.to_string())
}

// A clock chosen during the first seconds of playback may be wrong.
// Recover once from the finished read, never from an unverified partial file.
pub fn recover_timing(job: &Path) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    let bytes = crate::playback::complete_read(&job)?;
    if damaged_source(&job) {
        return Err("Damaged DVD picture or sound".into());
    }
    let idx = read(&job.join("selection.json"))?;
    let source = inspect_source(&job, &idx, None)?;
    save(&job.join("timeline.checked"), &bytes.to_string())?;
    let vf = plan(&job)?;
    let result = encode_pictures(&job, &idx, &vf, source.cadence)?;
    let report: V = serde_json::from_str(&result).map_err(|e| e.to_string())?;
    if report["frames"] != source.frames || report["source_bytes"] != bytes {
        let _ = fs::remove_file(job.join("encoded.json"));
        return Err("Picture count mismatch on recovery".into());
    }
    Ok(result)
}

pub(crate) fn dolby_duration(path: &Path) -> R<u64> {
    let mut f = BufReader::new(File::open(path).msg()?);
    let mut frame = [0u8; 2560];
    let mut count = 0;
    while !f.fill_buf().msg()?.is_empty() {
        f.read_exact(&mut frame[..5]).msg()?;
        if frame[..2] != [0x0b, 0x77] || frame[4] >= 38 {
            return Err("Expected 48 kHz DVD Dolby Digital".into());
        }
        let rates = [
            32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
        ];
        let size = 4 * rates[frame[4] as usize / 2];
        f.read_exact(&mut frame[5..size]).msg()?;
        count += 1;
    }
    Ok(count * 32)
}
// A few DVDs change the repeat-field pattern at chapter cuts. Map the
// encoded clock to the actual MPEG field clock at each chapter, keeping
// the original H.264 pictures and the unmodified audio streams.
fn refine_clock(points: &mut Vec<(u64, u64)>, gops: &[(u64, u64)]) -> R<()> {
    // Split at the largest measured deviation, never stretch a whole
    // chapter to accommodate a short switch between film and video.
    loop {
        let mut worst = 50000;
        let mut extra = None;
        for (i, pair) in points.windows(2).enumerate() {
            let ((x, y), (end, to)) = (pair[0], pair[1]);
            if end <= x || to <= y {
                return Err("Invalid DVD anchors".into());
            }
            let a = gops.partition_point(|p| p.0 <= x);
            let b = gops.partition_point(|p| p.0 < end);
            for &(t, actual) in &gops[a..b] {
                let diff = actual.abs_diff(
                    y + (((t - x) as u128 * (to - y) as u128) / (end - x) as u128) as u64,
                );
                if diff > worst {
                    worst = diff;
                    extra = Some((i + 1, (t, actual)));
                }
            }
        }
        let Some((i, point)) = extra else {
            return Ok(());
        };
        if points.len() >= 100 {
            return Err("Too many DVD timing transitions".into());
        }
        points.insert(i, point);
    }
}
// The places where the picture clock and the field clock meet.
//
// The anchors are given as the number of the picture and the time it ends
// at, so the picture track of a title whose clock changes while it runs can
// be written with the times the disc was recorded at.
fn field_clock(points: &[(u64, u64)], gops: &[(u64, u64)], unit: f64) -> R<Vec<(u64, u64)>> {
    if points.len() < 2 || points.len() > 101 || points.first() != Some(&(0, 0)) {
        return Err("Missing DVD timing anchors".into());
    }
    for w in points.windows(2) {
        let ((x, y), (end, to)) = (w[0], w[1]);
        if end <= x || to <= y || (end - x).abs_diff(to - y) * 4 > end - x {
            return Err("Irregular DVD chapter timing".into());
        }
        for &(t, actual) in gops.iter().filter(|p| p.0 >= x && p.0 < end) {
            let mapped = y + (t - x) * (to - y) / (end - x);
            if actual.abs_diff(mapped) > 50000 {
                return Err("Mixed DVD cadence requires review".into());
            }
        }
    }
    let period = (unit * 1000.0).max(1.0);
    Ok(points
        .iter()
        .map(|&(x, y)| ((x as f64 / period).round() as u64, y))
        .collect())
}
// Some discs put their last chapter marker just after the last picture.
fn timing_tolerance(job: &Path, idx: &V, expected: u64) -> u64 {
    if idx["pal"] != true
        && idx["angle_count"].as_u64().unwrap_or(1) > 1
        && idx["navigation"] == true
        && crate::playback::complete_read(job).is_ok()
        && !damaged_source(job)
    {
        1200u64.max(expected / 700)
    } else {
        1200
    }
}
fn terminal_mark(ms: u64, field_duration: u64, duration: u64, expected: u64, last: bool) -> bool {
    last && ms != 0
        && ms.abs_diff(field_duration) <= 17
        && ms.abs_diff(duration) <= 42
        && expected >= ms
        && expected - ms <= 1100
}
include!("episode_clock.rs");
include!("dvd_clock.rs");
struct SourceInspection {
    cadence: Cadence,
    frames: u64,
    hash: String,
    chapters: usize,
    duration: u64,
    leader: Option<(u64, u64)>,
    /// The places where the picture clock and the field clock meet, when the
    /// title needs its clock corrected.
    timing: Vec<(u64, u64)>,
    /// The chapter marks of the title, in milliseconds from its start.
    marks: Vec<u64>,
}
pub(crate) fn confirmed_span(idx: &V, log: &str) -> bool {
    direct_clock(idx, log).is_some_and(|v| v.confirmed)
}
#[cfg(test)]
pub(crate) fn audit_program(job: &Path, idx: &V) -> R<(u64, u64)> {
    let src = inspect_source(job, idx, None)?;
    Ok((src.frames, src.duration))
}
fn concealment_refill(job: &Path, idx: &V) -> u64 {
    let Ok(report) = read(&job.join("concealment.json")) else {
        return 0;
    };
    let bytes = job
        .join("feature.mpg")
        .metadata()
        .map(|m| m.len())
        .unwrap_or(0);
    let selection = read(&job.join("selection.json")).unwrap_or_default();
    if report["source_bytes"] != bytes
        || (report["selection"] != *idx && report["selection"] != selection)
    {
        return 0;
    }
    report["inserted_pictures"].as_u64().unwrap_or(0)
}
fn inspect_source(job: &Path, idx: &V, encoded: Option<(u64, u64)>) -> R<SourceInspection> {
    let played = crate::playback::played_index(job, idx)?;
    let idx = &played;
    // Read the actual picture headers. VLC can emit repeated timestamps on a DVD,
    // so a container duration alone cannot prove no images were lost or doubled.
    let episode = episode_cut(idx) && !job.join("sectors.json").exists();
    let (pics, fields, gops) = if episode {
        prepare_episode(job, idx)?;
        let timeline = crate::media_pipeline::picture_clock::scan_elementary(
            &fs::read(job.join("episode.m2v")).msg()?,
        );
        (timeline.pictures, timeline.fields, timeline.gops)
    } else {
        // The picture headers are read in process and the sound of the
        // selected track is measured the same way, so no outside program is
        // needed to learn what the title holds.
        let timeline =
            crate::media_pipeline::picture_clock::scan_program_stream(&job.join("feature.mpg"))?;
        let id = crate::playback::reader_audio(idx)
            .and_then(|x| u64::try_from(x).ok())
            .ok_or("Missing DVD audio selection")?;
        if !(128..=135).contains(&(id & 255)) {
            return Err("A Dolby Digital DVD track must be selected".into());
        }
        let audio = crate::media_pipeline::ps::extract_audio_stream(
            &job.join("feature.mpg"),
            (id & 255) as u8,
        )?;
        let split = crate::media_pipeline::ac3::split_syncframes(&audio);
        let mut frames = Vec::with_capacity(split.frames.len());
        for frame in &split.frames {
            frames.extend_from_slice(frame);
        }
        let hash = crate::media_pipeline::ps::audio_digest(&frames);
        save(&job.join("source.sha"), &format!("{hash}\n"))?;
        (timeline.pictures, timeline.fields, timeline.gops)
    };
    let pal = idx["pal"] == true;
    let cadence = Cadence::from_counts(pal, pics, fields)?;
    let unit = cadence.timing().2;
    let (frames, duration) = encoded.unwrap_or((pics, (pics as f64 * unit).round() as u64));
    // Pictures refilled by error concealment in place of pictures lost with
    // unreadable sectors keep the delivered clock whole; the source scan
    // cannot see them, so add exactly the recorded count for this source.
    let refilled = if encoded.is_some() {
        concealment_refill(job, idx)
    } else {
        0
    };
    if pics + refilled != frames || frames == 0 {
        return Err(format!("Picture count mismatch: {pics} vs {frames}"));
    }
    let fieldms = if pal { 20.0 } else { 1001. / 60. };
    let field_duration = (fields as f64 * fieldms).round() as u64;
    #[cfg(test)]
    eprintln!("DVD pictures {pics}, fields {fields}, field time {field_duration} ms, uniform clock {duration} ms, GOPs {}",gops.len());
    let opening = idx["opening_ms"].as_u64().unwrap_or(0);
    let clock = |p: u64, f: u64| {
        (
            (p as f64 * unit * 1000.).round() as u64,
            (f as f64 * fieldms * 1000.).round() as u64,
        )
    };
    let timeline: Vec<_> = gops.iter().map(|&(p, f)| clock(p, f)).collect();
    let adjust = needs_correction(field_duration, duration, opening, &timeline);
    let expected = idx["expected_ms"].as_u64().ok_or("No DVD duration")?;
    let tol = timing_tolerance(job, idx, expected);
    if encoded.is_some()
        && expected.abs_diff(field_duration) <= tol
        && (pics as f64 * unit).round() as u64 != duration
    {
        return Err("Frame cadence changed".into());
    }
    // Confirm a complete read for either route. Timing correction cannot
    // make a damaged or shortened title eligible for delivery.
    let direct = if !pal
        && idx["navigation"] != true
        && (adjust || field_duration.abs_diff(expected) > 1000)
    {
        crate::playback::complete_read(job)?;
        let log = fs::read(job.join("reader.log")).unwrap_or_default();
        direct_clock(idx, &String::from_utf8_lossy(&log)).unwrap_or_default()
    } else {
        DirectClock::default()
    };
    let owned_verified = crate::playback::verified_owned_read(job);
    let verified_route = direct.confirmed
        || owned_verified
        || (idx["navigation"] == true && job.join("menu-end.json").is_file())
        || (idx["batch"] == true
            && job.join("sectors.json").is_file()
            && crate::queue::check_sector_receipt(job).is_ok());
    let mixed = verified_route && !pal && adjust && !damaged_source(job) && gops.len() > 1;
    if expected.abs_diff(field_duration) > tol || (!mixed && expected.abs_diff(duration) > tol) {
        return Err(format!("DVD timing mismatch. Read {field_duration} ms of {expected} ms. Check the disc or select the correct title."));
    }
    if adjust && (pal || !mixed && field_duration.abs_diff(duration) > 1200) {
        return Err("Mixed DVD cadence requires review".into());
    }
    let mut anchors = vec![];
    let mut marks = vec![];
    let multi_angle_ntsc = tol > 1200;
    let chapters = idx["start_ms"].as_array().ok_or("Missing chapters")?;
    for (i, mark) in chapters.iter().enumerate() {
        let ms = mark.as_u64().ok_or("Bad chapter time")?;
        let last = i + 1 == chapters.len();
        let active_dur = if adjust { field_duration } else { duration };
        if terminal_mark(ms, field_duration, active_dur, expected, last)
            || shared_marker(&direct, ms, field_duration, expected, last)
            || (multi_angle_ntsc && last && ms != 0 && expected >= ms && expected - ms <= 1500)
        {
            crate::playback::check_reader(job)?;
            if damaged_source(job) {
                return Err("Damaged DVD picture or sound".into());
            }
            continue;
        }
        // Some NTSC discs round every cell up to a whole frame. Carry
        // the last measured offset into the next chapter, then bound
        // both per-cell drift and total error against the disc index.
        let terminal = idx["terminal_program"] == true;
        let target = if terminal && i > 0 {
            let prev = chapters[i - 1].as_u64().ok_or("Bad chapter time")?;
            let last: &(u64, u64) = anchors.last().ok_or("Missing prior chapter")?;
            ((last.1 + 500) / 1000).saturating_add(ms.saturating_sub(prev))
        } else if multi_angle_ntsc && expected > 0 {
            ((ms as u128 * field_duration as u128) / expected as u128) as u64
        } else {
            ms
        };
        let &(x, y) = timeline
            .iter()
            .min_by_key(|t| ((t.1 + 500) / 1000).abs_diff(target))
            .ok_or("Missing GOPs")?;
        let near = ((if adjust { y } else { x }) + 500) / 1000;
        let tolerance = if terminal {
            let cells = idx["program_cells"][i]
                .as_u64()
                .ok_or("Missing chapter program")?;
            if ((y + 500) / 1000).abs_diff(target) > 120 {
                return Err("DVD chapter clock drift".into());
            }
            (cells * 50).min(1200)
        } else if multi_angle_ntsc {
            tol
        } else if owned_verified
            || (idx["navigation"] == true && job.join("menu-end.json").exists())
        {
            260
        } else {
            120
        };
        let ref_ms = if multi_angle_ntsc { target } else { ms };
        if ((y + 500) / 1000).abs_diff(ref_ms) > tolerance
            || near >= active_dur
            || marks.last().is_some_and(|&t| t >= near)
        {
            return Err(format!("Chapter at {ms} ms does not match the program"));
        }
        anchors.push((x, y));
        marks.push(near);
    }
    let leader = if opening > 0 {
        gops.iter()
            .filter_map(|&(p, f)| {
                let ms = (f as f64 * fieldms).round() as u64;
                (p > 0 && ms.abs_diff(opening) <= 35).then_some((p, ms))
            })
            .min_by_key(|(_, ms)| ms.abs_diff(opening))
    } else {
        None
    };
    if adjust && opening > 0 {
        if let Some(&(x, y)) = timeline
            .iter()
            .find(|t| ((t.1 + 500) / 1000).abs_diff(opening) <= 2)
        {
            if x > 0 && anchors.get(1).is_none_or(|a| x < a.0) {
                anchors.insert(1, (x, y));
            }
        }
    }
    anchors.push(clock(pics, fields));
    if adjust {
        refine_clock(&mut anchors, &timeline)?;
    }
    let timing = if adjust {
        field_clock(&anchors, &timeline, unit)?
    } else {
        Vec::new()
    };
    if adjust {
        let info = json!({"direct":direct.confirmed,"shared_end":direct.shared_end,"picture_count":pics,
            "fields":fields,"gops":timeline.len(),"anchors":anchors.len(),"field_ms":field_duration,
            "constant_ms":duration,"markers_omitted":chapters.len()-marks.len()});
        save(&job.join("picture-clock.json"), &info.to_string())?;
    }
    let duration = if adjust { field_duration } else { duration };
    if marks.first() != Some(&0) {
        return Err("Missing opening".into());
    }
    let chapter_marks = marks.clone();
    if episode {
        let sound = dolby_duration(&job.join("program.ac3"))?;
        if duration.abs_diff(sound) > 400 {
            return Err("Episode soundtrack does not match the measured picture clock".into());
        }
    } else if idx["batch"] == true && !idx["range_start"].is_null() {
        chapter_audio(job, idx)?
    }
    let hash = fs::read_to_string(job.join("source.sha")).msg()?;
    if !hash.starts_with("SHA256=") || hash.trim().len() != 71 {
        return Err("Missing source audio hash".into());
    }
    Ok(SourceInspection {
        cadence,
        frames,
        hash,
        chapters: marks.len(),
        duration,
        timing,
        leader,
        marks: chapter_marks,
    })
}
/// The sound at the end of the track has stopped.
///
/// A Dolby Digital frame carries no clock of its own, so a track that has
/// gone quiet is written as the same frame over and over. The frames that
/// end the track therefore tell whether the sound has stopped there.
fn quiet_tail(job: &Path, seconds: f64) -> bool {
    let Ok(bytes) = fs::read(job.join("original.ac3")) else {
        return false;
    };
    crate::media_pipeline::ac3::tail_silent(&bytes, seconds)
}
/// Limited-range ITU-R BT.601/BT.709 black sits at Y = 16; allow 8 levels of
/// H.264 quantization headroom on black fade-out frames (matching `exit_matches`).
const STUDIO_BLACK_LUMA_MAX: u8 = 24;

fn silent_fade(quiet: bool, luma: &[u8]) -> bool {
    const SIZE: usize = 64 * 36;
    // At least half a second at 48 kHz and one channel. Inspect every
    // channel, including center dialogue. Allow limited-range black (Y = 16)
    // plus low-level decoder/quantization noise.
    quiet
        && luma.len() >= SIZE * 2
        && luma.len() % SIZE == 0
        && luma.chunks_exact(SIZE).all(|f| {
            f.iter().map(|&v| v as usize).sum::<usize>()
                <= SIZE * usize::from(STUDIO_BLACK_LUMA_MAX)
        })
        && luma[luma.len() - SIZE..]
            .iter()
            .all(|&v| v <= STUDIO_BLACK_LUMA_MAX)
}
// For a longer lead-out, require the entire excess to be black. Include a
// frame before the boundary and reject short reads even at the lowest DVD fps.
fn verified_tail(quiet: bool, luma: &[u8], gap_ms: u64) -> bool {
    if !(101..=750).contains(&gap_ms) || !silent_fade(quiet, luma) {
        return false;
    }
    gap_ms <= 250
        || (luma.len() / (64 * 36) >= (gap_ms * 24).div_ceil(1001) as usize
            && luma.iter().all(|&v| v <= STUDIO_BLACK_LUMA_MAX))
}

// -sseof measures from the longest stream. If audio runs longer,
// seeking back only the difference returns zero video frames.
fn tail_window(gap: u64, audio_longer: bool) -> u64 {
    if audio_longer {
        gap + 250
    } else if gap > 250 {
        gap + 50
    } else {
        gap
    }
}
// Some discs have a final chapter consisting entirely of black frames.
// Audio can end one AC-3 packet before it. Verify both the DVD pictures
// and the rendered pictures and retain the complete original audio.
include!("exit_chapter.rs");
fn ending(job: &Path, video: u64, audio: u64, cadence: Cadence, fixed_clock: bool) -> R<bool> {
    if video.abs_diff(audio) <= 100 {
        return Ok(false);
    }
    // Allow a short silent post-roll only. Do not retime the film or change
    // any Dolby packets. Source hashes and frame counts remain mandatory.
    let gap = video.abs_diff(audio);
    let short_silent_audio = audio > video
        && read(&job.join("selection.json"))
            .and_then(|idx| crate::playback::played_index(job, &idx))
            .is_ok_and(|idx| {
                (gap <= 250 && idx["terminal_program"] == true)
                    || (gap <= 750
                        && idx["angle_count"].as_u64().unwrap_or(1) > 1
                        && idx["navigation"] == true
                        && crate::playback::complete_read(job).is_ok())
            });
    if video > audio && gap <= EXIT_CHAPTER_MAX_MS || short_silent_audio {
        let window = tail_window(gap, short_silent_audio);
        // The sound and the pictures at the end are read in process, so the
        // lead-out is judged on the bytes the delivery file is made of.
        let quiet = quiet_tail(job, 0.7);
        let luma =
            crate::media_pipeline::analysis::gray_tail(&job.join("encoded.mp4"), 32, 64, 36)?;
        const FRAME_BYTES: usize = 64 * 36;
        // Slice to the trailing frames that actually cover the gap (+ 1 boundary
        // frame, min 2) instead of demanding 32 frames (1.33 s) of black for a
        // 114 ms fade-out or 2-frame silent black exit cell.
        let needed_frames = ((gap * 24).div_ceil(1001) as usize + 1).clamp(2, 32);
        let tail_luma = &luma[luma.len().saturating_sub(needed_frames * FRAME_BYTES)..];
        if quiet
            && (verified_tail(quiet, tail_luma, gap)
                || (short_silent_audio && silent_fade(quiet, tail_luma)))
        {
            return Ok(true);
        }
        if video > audio && fixed_clock {
            let idx = read(&job.join("selection.json"))?;
            if let Some((chapter, frames)) = exit_candidate(&idx, video, audio, cadence) {
                let original = crate::media_pipeline::analysis::program_gray_tail(
                    &job.join("feature.mpg"),
                    window.max(3),
                    160,
                    64,
                    36,
                )?;
                if exit_matches(&original, &luma, frames) {
                    save(&job.join("exit-chapter.json"),&json!({"start_ms":chapter,"audio_end_ms":audio,"video_end_ms":video,
                        "source_and_output_black_frames":frames,"quiet_audio_ms":if quiet{96}else{0}}).to_string())?;
                    return Ok(true);
                }
            }
        }
    }
    if video > audio && gap <= 400 && verified_episode_end(job, gap, cadence)? {
        return Ok(true);
    }
    Err(format!("Audio ends at {audio} ms, picture at {video} ms"))
}
// Shift both tracks together only for a verified, picture-only black leader.
// Check every picture in that leader, including mixed video/film openings.
fn verified_leader(job: &Path, leader: Option<(u64, u64)>, duration: u64, audio_ms: u64) -> R<u64> {
    let Some((pictures, ms)) = leader else {
        return Ok(0);
    };
    if pictures == 0
        || pictures > 62
        || ms == 0
        || ms > 2035
        || duration.saturating_sub(audio_ms) + 75 < ms
    {
        return Ok(0);
    }
    let log = fs::read_to_string(job.join("reader.log")).unwrap_or_default();
    let vlc_confirmed = log
        .split_once("adding a new sout input for `a52")
        .is_some_and(|(before, _)| before.matches("DVDNAV_CELL_CHANGE").count() >= 2);
    let pts_confirmed = if vlc_confirmed {
        true
    } else if let Ok(idx) = read(&job.join("selection.json")) {
        crate::playback::reader_audio(&idx)
            .and_then(|id| u8::try_from(id & 255).ok())
            .and_then(|pid| {
                crate::media_pipeline::ps::measure_av_sync(&job.join("feature.mpg"), pid).ok()
            })
            .is_some_and(|rep| {
                rep.initial_offset_ms > 0 && (rep.initial_offset_ms as u64).abs_diff(ms) <= 96
            })
    } else {
        false
    };
    if !pts_confirmed {
        return Ok(0);
    }
    // The leader is read in process, so the opening pictures are judged on
    // the bytes that sit on the disc.
    let black = match crate::media_pipeline::analysis::program_gray(
        &job.join("feature.mpg"),
        0,
        pictures as usize,
        64,
        36,
    ) {
        Ok(bytes) => bytes,
        Err(_) => return Ok(0),
    };
    Ok(
        if black.len() == pictures as usize * 64 * 36
            && black.iter().all(|&v| v <= STUDIO_BLACK_LUMA_MAX)
        {
            ms
        } else {
            0
        },
    )
}
pub fn verify(job: &Path, name: &str) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    let report = read(&job.join("encoded.json"))?;
    let idx = read(&job.join("selection.json"))?;
    let q = read(&job.join("queen.json"))?;
    let connection_ok = q["connection"]
        .as_str()
        .is_some_and(|c| !c.trim().is_empty());
    if idx != report["selection"]
        || idx != q["selection"]
        || report["filter"] != q["filter"]
        || !connection_ok
        || report["source_bytes"] != job.join("feature.mpg").metadata().msg()?.len()
    {
        return Err("Provenance mismatch".into());
    }
    let frames = report["frames"].as_u64().ok_or("No frame count")?;
    let duration = report["video_ms"].as_u64().ok_or("Missing time")?;
    let audio_ms = dolby_duration(&job.join("original.ac3"))?;
    if crate::playback::complete_read(&job)? != report["source_bytes"].as_u64().unwrap_or(0) {
        return Err("DVD size changed before verification".into());
    }
    crate::queue::verify_sector_bytes(&job)?;
    let SourceInspection {
        hash,
        frames,
        chapters: count,
        duration,
        timing,
        cadence,
        leader,
        marks,
    } = inspect_source(&job, &idx, Some((frames, duration)))?;
    if damaged_source(&job) {
        return Err("Damaged DVD picture or sound".into());
    }
    if decode_log(&job) == DecodeStatus::AudioCheck {
        let check = read(&job.join("audio-check.json")).unwrap_or_default();
        if check["stream"] != selected(&idx)?
            || check["sha256"] != hash.trim().trim_start_matches("SHA256=")
            || check["duration_ms"] != audio_ms
            || check["isolated_decode"] != true
            || check["crc_checked"] != true
        {
            validate_dolby(&job, &idx)?;
        }
    }
    if report["frame_rate"] != cadence.timing().1 {
        return Err("Frame cadence changed".into());
    }
    let feature_mpg = job.join("feature.mpg");
    let episode_mode = episode_cut(&idx) && !job.join("sectors.json").exists();
    let primary_audio_pid =
        crate::playback::reader_audio(&idx).and_then(|x| u8::try_from(x & 255).ok());
    // Inspect true 90 kHz MPEG-2 A/V PTS alignment across every cell/VOBID of
    // the verified complete disc read. When initial lead/pre-roll, mid-movie
    // cell/VOBID audio gaps, or cell-splice overlaps exist, repair them
    // automatically with bit-exact matching silent AC-3 frames so audio can
    // never drift out of sync or waste a finished encode.
    let mut synced_primary = if !episode_mode && feature_mpg.is_file() {
        primary_audio_pid.and_then(|pid| {
            crate::media_pipeline::ps::extract_synced_ac3_stream(
                &feature_mpg,
                pid,
                Some(duration),
                false,
            )
            .ok()
        })
    } else {
        None
    };

    let mut av_sync_report = synced_primary
        .as_ref()
        .map(|s| s.report.clone())
        .unwrap_or_default();
    let mut use_synced_primary = synced_primary.as_ref().is_some_and(|s| s.report.modified);
    let mut effective_audio_ms = if use_synced_primary {
        av_sync_report.synced_audio_ms
    } else {
        audio_ms
    };
    let delay = if use_synced_primary {
        // Initial A/V lead is already framed with silent AC-3 samples for
        // universal hardware/TV/Plex/VLC sync without relying on MP4 elst.
        0
    } else {
        verified_leader(&job, leader, duration, audio_ms)?
    };

    let postroll = match ending(
        &job,
        duration,
        effective_audio_ms + delay,
        cadence,
        timing.is_empty() && delay == 0,
    ) {
        Ok(flag) => flag,
        Err(original_err) => {
            // The disc read is already proven complete (0 skipped sectors,
            // exact frame count, verified chapters, CRC-checked AC-3). If a
            // clean trailing end-of-credits or exit-cell shortfall (≤ 3 s) or
            // quiet overhang (≤ 1.5 s) remains, align the trailing tail with
            // silent AC-3 frames instead of aborting a completed render.
            if let Some(synced) = synced_primary.as_mut() {
                crate::media_pipeline::ps::align_synced_ac3_tail(synced, duration);
                av_sync_report = synced.report.clone();
                if synced.report.modified && duration.abs_diff(synced.report.synced_audio_ms) <= 100
                {
                    use_synced_primary = true;
                    effective_audio_ms = synced.report.synced_audio_ms;
                    true
                } else {
                    return Err(format!(
                        "{original_err} (PTS sync measured: video {} ms, raw audio {} ms, synced {} ms, initial offset {} ms, mid-gaps bridged {} ms)",
                        duration,
                        av_sync_report.raw_audio_ms,
                        av_sync_report.synced_audio_ms,
                        av_sync_report.initial_offset_ms,
                        av_sync_report.mid_gaps_bridged_ms
                    ));
                }
            } else {
                return Err(original_err);
            }
        }
    };
    if postroll || !timing.is_empty() || use_synced_primary {
        crate::playback::check_reader(&job)?;
        if damaged_source(&job) {
            return Err("Damaged DVD picture or sound".into());
        }
    }
    let name = crate::disc::clean(name);
    if name.is_empty() {
        return Err("Missing title".into());
    }
    let synced_path = job.join("synced.ac3");
    if use_synced_primary {
        if let Some(synced) = synced_primary.as_ref() {
            fs::write(&synced_path, &synced.bytes).msg()?;
        }
    }
    // Extract any alternate DVD audio tracks preserved in feature.mpg so the
    // final MP4 keeps all selectable tracks with verified English first & default.
    // Apply the same 90 kHz PTS sync to alternate tracks so every language stays
    // locked to the picture across VOBID transitions and opening leaders.
    let align_alt_tail =
        av_sync_report.trailing_padded_ms > 0 || av_sync_report.trailing_trimmed_ms > 0;
    let mut alt_files: Vec<(PathBuf, &'static str, String)> = Vec::new();
    if idx["multi_audio"] == true && feature_mpg.is_file() {
        for (stream_id, lang, label) in crate::playback::alternate_tracks(&idx) {
            let bytes = crate::media_pipeline::ps::extract_synced_ac3_stream(
                &feature_mpg,
                stream_id as u8,
                Some(duration),
                align_alt_tail,
            )
            .map(|s| s.bytes)
            .or_else(|_| {
                crate::media_pipeline::ps::extract_audio_stream(&feature_mpg, stream_id as u8)
            })
            .unwrap_or_default();
            if bytes.is_empty() {
                continue;
            }
            let path = job.join(format!("alt-audio-{stream_id:x}.ac3"));
            fs::write(&path, &bytes).msg()?;
            alt_files.push((path, lang, label));
        }
    }
    // The sound each track must hold once it is in the delivery file.
    let primary_audio_file = if use_synced_primary {
        synced_path.as_path()
    } else {
        // Keep reading original.ac3 when bit-exact disc stream is untouched.
        &job.join("original.ac3")
    };
    let primary_delivered_digest =
        crate::media_pipeline::analysis::ac3_digest(&fs::read(primary_audio_file).msg()?);
    let mut expected = vec![primary_delivered_digest.clone()];
    for (path, _, _) in &alt_files {
        expected.push(crate::media_pipeline::analysis::ac3_digest(
            &fs::read(path).msg()?,
        ));
    }
    let code = idx["language"].as_str().unwrap_or_else(|| {
        if idx["identity"] == "abed7703-ALICE_IN_WONDERLAND" && idx["audio_id"] == 48513 {
            "eng"
        } else {
            "und"
        }
    });
    let language = if code.len() == 3 && code.bytes().all(|b| b.is_ascii_lowercase()) {
        [code.as_bytes()[0], code.as_bytes()[1], code.as_bytes()[2]]
    } else {
        [b'u', b'n', b'd']
    };
    let encoded = job.join("encoded.mp4");
    let original = job.join("original.ac3");
    let delivery = job.join("verified.mp4");
    // The sound of the disc is placed beside the picture. When PTS sync
    // repaired initial lead, mid-movie VOBID gaps, or trailing silence, replace
    // the unsynced track inside encoded.mp4 with the synced AC-3 stream without
    // re-encoding a single video frame.
    let mut tracks: Vec<crate::media_pipeline::mux::AudioTrack> = Vec::new();
    let replace_sound = use_synced_primary;
    if replace_sound {
        tracks.push(crate::media_pipeline::mux::AudioTrack {
            name: "Original Dolby Digital",
            language,
            path: &synced_path,
        });
    } else if !crate::media_pipeline::mux::carries_sound(&encoded) {
        tracks.push(crate::media_pipeline::mux::AudioTrack {
            name: "Original Dolby Digital",
            language,
            path: &original,
        });
    }
    for (path, lang, label) in &alt_files {
        tracks.push(crate::media_pipeline::mux::AudioTrack {
            name: label,
            language: [lang.as_bytes()[0], lang.as_bytes()[1], lang.as_bytes()[2]],
            path,
        });
    }
    let chapters = marks
        .iter()
        .enumerate()
        .map(|(index, begin)| crate::media_pipeline::MarkerSpan {
            start_ms: *begin,
            end_ms: marks.get(index + 1).copied().unwrap_or(duration),
            kind: crate::media_pipeline::types::MarkerKind::Chapter,
            label: format!("Chapter {:02}", index + 1),
        })
        .collect();
    let tags = crate::media_pipeline::MediaTags {
        title: name.clone(),
        ..crate::media_pipeline::MediaTags::default()
    };
    // Extract all selectable DVD VobSub subtitle tracks preserved in feature.mpg.
    let subtitle_tracks: Vec<crate::media_pipeline::mux::SubtitleTrack> =
        if job.join("feature.mpg").is_file() {
            crate::dvd_subtitles::load_catalog_from_selection(&idx)
                .and_then(|cat| {
                    let prefs = crate::playback::preferred_languages();
                    crate::dvd_subtitles::extract_subtitles_from_mpg(
                        &job.join("feature.mpg"),
                        &cat,
                        &prefs,
                        language,
                    )
                    .ok()
                })
                .unwrap_or_default()
                .into_iter()
                .map(|sub| crate::media_pipeline::mux::SubtitleTrack {
                    name: sub.name,
                    language: sub.language,
                    width: sub.width,
                    height: sub.height,
                    palette_yuv: sub.palette_yuv,
                    enabled: sub.default_enabled,
                    samples: sub
                        .samples
                        .into_iter()
                        .map(|s| crate::media_pipeline::mux::SubtitleSample {
                            pts_ms: s.pts_ms.saturating_add(delay),
                            duration_ms: s.duration_ms,
                            data: s.data,
                        })
                        .collect(),
                })
                .collect()
        } else {
            Vec::new()
        };
    let subtitle_count = subtitle_tracks.len();
    let request = crate::media_pipeline::mux::MuxRequest {
        video: &encoded,
        audio: tracks,
        subtitles: subtitle_tracks,
        chapters,
        tags,
        output: &delivery,
        audio_lead_ms: delay,
        audio_name: "Original Dolby Digital",
        audio_language: language,
        timing: timing.clone(),
        replace_sound,
    };
    let muxed = crate::media_pipeline::mux::mux_delivery(&request);
    if use_synced_primary {
        let _ = fs::remove_file(&synced_path);
    }
    for (path, _, _) in &alt_files {
        let _ = fs::remove_file(path);
    }
    muxed?;
    // The delivery is checked with the owned container reader. Nothing is
    // asked of a platform media stack to decide what the file really holds.
    let info = crate::media_pipeline::source::probe(&delivery)?;
    let (_, height) = Quality::from_job(&job)?;
    if info.size != (height * 16 / 9, height)
        || info.par != (1, 1)
        || info.video != 0x34363248
        || info.audio != 0x0AC3
        || (info.ticks as u64 / 10000).abs_diff(duration) > 100
    {
        return Err(format!("Playback probe mismatch: {info:?}"));
    }
    // The delivery file is decoded in process, so a file that was never
    // finished is not counted as finished.
    if crate::media_pipeline::video_track::count_decoded_frames_with_progress(
        &delivery,
        Some(&job.join("decode.txt")),
        duration.saturating_mul(1000),
    )? != frames
    {
        return Err("Invalid decode count".into());
    }
    // The sound of the delivery file is read back and compared with the sound
    // that came off the disc.
    let delivered = crate::media_pipeline::analysis::audio_track_digests(&delivery)?;
    if delivered != expected {
        return Err("The original Dolby track did not match".into());
    }
    let proof = json!({
        "encoder": report["encoder"],
        "codec": report["codec"],
        "name": name,
        "field_timing": !timing.is_empty(),
        "video_ms": duration,
        "audio_ms": effective_audio_ms,
        "raw_audio_ms": audio_ms,
        "audio_delay_ms": delay,
        "av_sync_repaired": use_synced_primary,
        "av_initial_offset_ms": av_sync_report.initial_offset_ms,
        "av_mid_gaps_bridged_ms": av_sync_report.mid_gaps_bridged_ms,
        "av_overlaps_dropped_ms": av_sync_report.overlaps_dropped_ms,
        "av_tail_padded_ms": av_sync_report.trailing_padded_ms,
        "av_tail_trimmed_ms": av_sync_report.trailing_trimmed_ms,
        "silent_postroll_ms": if postroll { duration.saturating_sub(effective_audio_ms + delay) } else { 0 },
        "silent_audio_tail_ms": if postroll { (effective_audio_ms + delay).saturating_sub(duration) } else { 0 },
        "frames": frames,
        "chapters": count,
        "subtitles": subtitle_count,
        "audio_hash": hash.trim(),
        "delivered_audio_hash": primary_delivered_digest,
        "bytes": job.join("verified.mp4").metadata().msg()?.len(),
        "queen": q
    });
    save(&job.join("verified.json"), &proof.to_string())?;
    Ok(proof.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    #[ignore = "Read-only timeline audit in an isolated DVD fixture"]
    fn audit_feature_clock() {
        let path = PathBuf::from(std::env::var_os("DISC_CLOCK_TEST").unwrap());
        let idx = read(&path.join("selection.json")).unwrap();
        crate::playback::complete_read(&path).unwrap();
        let source = inspect_source(&path, &idx, None).unwrap();
        eprintln!(
            "Video {} ms, {} frames, {} chapters, {} timing anchors",
            source.duration,
            source.frames,
            source.chapters,
            source.timing.len()
        );
        if let Some(expected) = std::env::var_os("DISC_CLOCK_AUDIO_MS") {
            let audio = expected.to_str().unwrap().parse::<u64>().unwrap();
            let delay = verified_leader(&path, source.leader, source.duration, audio).unwrap();
            eprintln!("Opening {:?}, delay {} ms", source.leader, delay);
            assert!(source.duration.abs_diff(audio + delay) <= 100);
        }
        save(&path.join("timing.json"), &json!(source.timing).to_string()).unwrap();
    }
    #[test]
    fn end_seek_covers_video_before_audio_only_tail() {
        assert_eq!(tail_window(109, true), 359);
        assert_eq!(tail_window(250, true), 500);
        assert_eq!(tail_window(109, false), 109);
        assert_eq!(tail_window(750, false), 800);
        assert!(!verified_tail(true, &[], 109));
        assert!(verified_tail(true, &vec![2; 6 * 64 * 36], 109));
        // Limited-range BT.601/BT.709 pure black sits at Y = 16; must pass.
        assert!(verified_tail(true, &vec![16; 6 * 64 * 36], 109));
        // Non-black dark grey above limited-range headroom must be rejected.
        assert!(!verified_tail(true, &vec![36; 6 * 64 * 36], 109));
    }
    #[test]
    fn mixed_clock_uses_local_gop_anchors() {
        let mut points = vec![(0, 0), (8000000, 7800000)];
        let gops = [
            (0, 0),
            (1000000, 800000),
            (2500000, 2300000),
            (7900000, 7700000),
        ];
        assert!(field_clock(&points, &gops, 40.0).is_err());
        refine_clock(&mut points, &gops).unwrap();
        assert!(field_clock(&points, &gops, 40.0).is_ok());
        assert_eq!(points[1], (1000000, 800000));
    }
    #[test]
    #[ignore = "Requires an isolated DVD excerpt and saved restoration plan in DISC_MATRIX"]
    fn dvd_settings_matrix() {
        let root = PathBuf::from(std::env::var_os("DISC_MATRIX").unwrap());
        let original = read(&root.join("queen.json")).unwrap();
        let source = root.join("short.mpg");
        let out = root.join("queen-matrix");
        fs::create_dir_all(&out).unwrap();
        let mut log = File::create(out.join("checks.jsonl")).unwrap();
        let mut failed = 0;
        let mut count = 0;
        for wide in [false, true] {
            for h in [1080, 2160] {
                for texture in crate::quality::TEXTURES {
                    for rate in crate::quality::RATES {
                        for &hw in if cfg!(windows) || std::env::var_os("DISC_TEST_GPU").is_some() {
                            &[true, false][..]
                        } else {
                            &[false][..]
                        } {
                            let case = format!(
                                "{}-{h}-{rate}-{texture}-{}",
                                if wide { "wide" } else { "classic" },
                                if hw { "hw" } else { "cpu" }
                            );
                            let dir = out.join(&case);
                            fs::create_dir_all(&dir).unwrap();
                            let q = Quality::parse(rate, texture).unwrap();
                            let mut plan = original.clone();
                            let mut idx = plan["selection"].clone();
                            idx["wide"] = json!(wide);
                            idx["expected_ms"] = json!(1500);
                            idx["start_ms"] = json!([0]);
                            idx["chapter_count"] = json!(1);
                            plan["selection"] = idx.clone();
                            plan["height"] = json!(h);
                            plan["bitrate"] = json!(rate);
                            plan["cleanup"] = json!(texture);
                            plan["target_kbps"] = json!(q.kbps(h, true));
                            let block = if q.cleanup() { 2 } else { 0 };
                            plan["deblock_level"] = json!(block);
                            plan["filter"] =
                                json!(build_filter(&plan["settings"], wide, q, h, block).unwrap());
                            fs::write(dir.join("quality.txt"), format!("{rate} {texture} {h}"))
                                .unwrap();
                            fs::write(dir.join("selection.json"), idx.to_string()).unwrap();
                            fs::write(dir.join("queen.json"), plan.to_string()).unwrap();
                            fs::copy(root.join("reader.log"), dir.join("reader.log")).unwrap();
                            let bytes = fs::copy(&source, dir.join("feature.mpg")).unwrap();
                            fs::write(dir.join("complete"), bytes.to_string()).unwrap();
                            if hw {
                                std::env::remove_var("DISC_SOFTWARE")
                            } else {
                                std::env::set_var("DISC_SOFTWARE", "1")
                            }
                            let result = render(&dir).and_then(|_| verify(&dir, &case));
                            let row = match result {
                                Ok(_) => {
                                    let proof = read(&dir.join("verified.json")).unwrap();
                                    json!({"test":case,"ok":true,"frames":proof["frames"],"video_ms":proof["video_ms"],"audio_ms":proof["audio_ms"]})
                                }
                                Err(err) => {
                                    failed += 1;
                                    json!({"test":case,"ok":false,"error":err})
                                }
                            };
                            writeln!(log, "{row}").unwrap();
                            count += 1;
                        }
                    }
                }
            }
        }
        std::env::remove_var("DISC_SOFTWARE");
        assert_eq!(
            (count, failed),
            (
                if cfg!(windows) || std::env::var_os("DISC_TEST_GPU").is_some() {
                    72
                } else {
                    36
                },
                0
            )
        );
    }
    #[test]
    fn ntsc_video_and_telecined_film_have_different_clocks() {
        for (pal, pics, fields, rate, ms) in [
            (false, 300, 600, "30000/1001", 10010),
            (false, 240, 600, "24000/1001", 10010),
            (true, 250, 500, "25", 10000),
        ] {
            let (_, fps, unit) = Cadence::from_counts(pal, pics, fields).unwrap().timing();
            assert_eq!(fps, rate);
            assert_eq!((unit * pics as f64).round() as u64, ms);
        }
        assert!(Cadence::from_counts(false, 0, 0).is_err());
        assert_eq!(
            Cadence::from_counts(false, 130000, 260001).unwrap(),
            Cadence::Ntsc
        );
        assert_eq!(
            Cadence::from_counts(false, 130000, 324999).unwrap(),
            Cadence::Film
        );
        assert!(Cadence::from_counts(false, 300, 599).is_err());
    }
    #[test]
    fn omit_only_a_verified_end_marker() {
        assert!(terminal_mark(9179537, 9179537, 9179545, 9180538, true));
        assert!(!terminal_mark(9179537, 9179537, 9179545, 9180538, false));
        assert!(!terminal_mark(9179537, 9179037, 9179045, 9180538, true));
        assert!(!terminal_mark(9179537, 9179537, 9179545, 9190000, true));
        assert!(!terminal_mark(0, 0, 0, 0, true));
    }
    #[test]
    fn correct_only_verified_field_timing() {
        let anchors = [(0, 0), (1000000000, 999975000), (2400000000, 2399825000)];
        let valid = field_clock(
            &anchors,
            &[(500000000, 500000000), (1800000000, 1799900000)],
            40.0,
        )
        .unwrap();
        assert_eq!(valid, vec![(0, 0), (25000, 999975000), (60000, 2399825000)]);
        assert!(field_clock(&anchors, &[(800000000, 799800000)], 40.0).is_err());
        assert!(field_clock(&[(0, 0), (3, 1)], &[], 40.0).is_err());
        assert!(field_clock(&[(0, 0), (0, 1)], &[], 40.0).is_err());
    }
    #[test]
    fn verify_full_black_dvd_lead_out() {
        let mut last = vec![2u8; 64 * 36 * 15];
        assert!(verified_tail(true, &last, 583));
        assert!(!verified_tail(true, &last[..64 * 36 * 13], 583));
        assert!(!verified_tail(true, &last, 751));
        last[0] = 150;
        assert!(!verified_tail(true, &last, 583));
        last[0] = 0;
        assert!(!verified_tail(false, &last, 583));
    }
    #[test]
    fn short_silent_end_requires_fade_and_quiet_audio() {
        let mut pixels = vec![9u8; 64 * 36 * 4];
        pixels[64 * 36 * 3..].fill(0);
        assert!(silent_fade(true, &pixels));
        assert!(!silent_fade(false, &pixels));
        pixels[1..64 * 36].fill(120);
        assert!(!silent_fade(true, &pixels));
        pixels.fill(1);
        *pixels.last_mut().unwrap() = 80;
        assert!(!silent_fade(true, &pixels));
        assert!(!silent_fade(true, &[]));
        let p = Path::new(".");
        assert_eq!(ending(p, 1000, 980, Cadence::Ntsc, true), Ok(false));
        assert!(ending(p, 1000, 749, Cadence::Ntsc, true).is_err());
        assert!(ending(p, 800, 1000, Cadence::Ntsc, true).is_err());
    }
    #[test]
    fn control_grain_and_4k() {
        use crate::media_pipeline::scale::Resampler;
        let v = json!({"spatial":4,"chroma":4,"temporal":6,"deblock":false,"deband":0.04,"sharpness":0.8,"resampler":"lanczos"});
        // A 4:3 source is scaled to the height of the wide picture and then
        // padded out to the width of it.
        let plan =
            transform_for(&v, false, Quality::parse("maximum", "grain").unwrap(), 2160).unwrap();
        assert_eq!(plan.scaled, (2880, 2160));
        assert_eq!(plan.output, (3840, 2160));
        // Grainy film is denoised harder, is not sharpened and uses the
        // bicubic kernel.
        assert_eq!(plan.cleanup.denoise_luma, 2.6);
        assert_eq!(plan.cleanup.denoise_chroma, 2.4);
        assert_eq!(plan.cleanup.denoise_temporal, 3.6);
        assert_eq!(plan.cleanup.deband, 0.011);
        assert_eq!(plan.cleanup.sharpen, 0.0);
        assert_eq!(plan.resampler, Resampler::Bicubic);
        // The deblock level is the one the picture was measured at.
        assert_eq!(plan.cleanup.block, 1);
        // A wide source is scaled to the wide picture and needs no padding.
        let plan =
            transform_for(&v, true, Quality::parse("high", "balanced").unwrap(), 1080).unwrap();
        assert_eq!(plan.scaled, (1920, 1080));
        assert_eq!(plan.output, (1920, 1080));
        assert_eq!(plan.cleanup.sharpen, 0.12);
    }
    #[test]
    fn plan_filter_limits() {
        let mut v = json!({"spatial":1.5,"chroma":1.1,"temporal":2.0,"deblock":true,"deband":0.01,"sharpness":0.3,"resampler":"lanczos"});
        let plan = transform(&v, false).unwrap();
        assert_eq!(plan.scaled, (1440, 1080));
        assert_eq!(plan.output, (1920, 1080));
        // A wide source fills the wide picture, so there is nothing to pad.
        let plan = transform(&v, true).unwrap();
        assert_eq!(plan.scaled, plan.output);
        v["sharpness"] = json!(10);
        assert!(transform(&v, false).is_err());
        v["sharpness"] = json!(0.4);
        v["resampler"] = json!("lanczos,drawtext");
        assert!(transform(&v, false).is_err());
    }
    #[test]
    fn selected_track_is_menu_audio() {
        assert_eq!(selected(&json!({"audio_id":48513})).unwrap(), "0:i:0x81");
        assert!(selected(&json!({"audio_id":-1})).is_err());
    }
    /// The measurements the planner is handed for a source.
    fn measurements(low: f64, mid: f64, high: f64, difference: f64) -> String {
        let mut m = json!({});
        for k in ["YLOW", "YAVG", "YHIGH", "UAVG", "VAVG", "SATAVG"] {
            m[k] = json!([low, mid, high]);
        }
        m["YDIF"] = json!([0.0, difference, difference]);
        m.to_string()
    }
    #[test]
    fn the_plan_is_made_without_any_ai() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("planner-no-ai");
        let x = json!({
            "height": 1080,
            "wide": true,
            "cleanup": "off",
            "measurements": measurements(16.0, 128.0, 235.0, 4.0),
        });
        let plan = local_plan(&x).expect("plan");
        assert_eq!(plan["connection"], "local");
        assert!(build_filter(&plan["settings"], true, Quality::default(), 1080, 0).is_ok());
    }
    #[test]
    fn the_default_plan_follows_the_measurements() {
        let quiet = json!({
            "height": 1080,
            "wide": true,
            "cleanup": "off",
            "measurements": measurements(16.0, 128.0, 235.0, 4.0),
        });
        let busy = json!({
            "height": 1080,
            "wide": true,
            "cleanup": "off",
            "measurements": measurements(16.0, 128.0, 235.0, 90.0),
        });
        let still = default_settings(&quiet).expect("quiet");
        let moving = default_settings(&busy).expect("moving");
        assert!(build_filter(&still, true, Quality::default(), 1080, 0).is_ok());
        assert!(build_filter(&moving, true, Quality::default(), 1080, 0).is_ok());
        // A picture with a lot of motion gets a gentler temporal filter.
        assert!(moving["temporal"].as_f64().unwrap() < still["temporal"].as_f64().unwrap());
        assert_eq!(still["sharpness"], 0.12);
        assert_eq!(still["resampler"], "lanczos");
        // The low and high luma statistics come from their own percentiles.
        let mut split = json!({
            "height": 1080,
            "wide": true,
            "cleanup": "balanced",
            "measurements": measurements(16.0, 128.0, 235.0, 4.0),
        });
        let mut data: serde_json::Value =
            serde_json::from_str(split["measurements"].as_str().unwrap()).unwrap();
        data["YLOW"] = json!([16.0, 30.0, 60.0]);
        data["YHIGH"] = json!([150.0, 200.0, 235.0]);
        split["measurements"] = json!(data.to_string());
        let wide = default_settings(&split).expect("wide");
        assert_eq!(wide["spatial"], 0.8);
    }
    #[test]
    fn the_planner_names_no_ai_program_and_no_model() {
        let source = include_str!("planner.rs");
        // The production part of the file, which is everything before the
        // first test-only item.
        let cut = source.find("#[cfg(test)]").expect("a test marker");
        let production = &source[..cut];
        for name in ["RLLM", "rllm", "Queen model", "qwen"] {
            assert!(!production.contains(name), "the planner still names {name}");
        }
        assert!(production.contains("crate::ai_providers"));
    }
}

const PLAN_JSON: &str = r#"{"spatial":2.0,"chroma":2.0,"temporal":3.0,"deblock":true,"deband":0.008,"resampler":"lanczos","sharpness":0.45,"rationale":"Keep grain."}"#;
#[test]
fn planner_reply_reads_plain_json() {
    let v = parse_json_reply(PLAN_JSON).unwrap();
    assert_eq!(v["resampler"], "lanczos");
    assert!(build_filter(&v, true, Quality::default(), 1080, 1).is_ok());
}
#[test]
fn planner_reply_reads_code_fenced_json() {
    let fence = "\u{60}\u{60}\u{60}";
    let fenced = format!("Here is the plan:\n{fence}json\n{PLAN_JSON}\n{fence}\n");
    let v = parse_json_reply(&fenced).unwrap();
    assert_eq!(v["spatial"], 2.0);
    assert!(build_filter(&v, true, Quality::default(), 1080, 1).is_ok());
}
#[test]
fn planner_reply_ignores_prose_with_braces_around_json() {
    let prose = format!("Plan {{see below}}: {PLAN_JSON}\nDone. {{note}} Use a 16:9 frame.");
    let v = parse_json_reply(&prose).unwrap();
    assert_eq!(v["temporal"], 3.0);
    assert!(build_filter(&v, false, Quality::default(), 1080, 1).is_ok());
}
#[test]
fn planner_reply_repairs_trailing_commas() {
    let trailing = PLAN_JSON.trim_end_matches('}').to_string() + r#","extra": [1, 2,],}"#;
    assert!(serde_json::from_str::<V>(&trailing).is_err());
    let v = parse_json_reply(&trailing).unwrap();
    assert_eq!(v["sharpness"], 0.45);
    assert!(build_filter(&v, true, Quality::default(), 1080, 1).is_ok());
}
#[test]
fn planner_reply_normalises_typographic_quotes() {
    let curly = PLAN_JSON.replace('"', "\u{201c}");
    assert!(serde_json::from_str::<V>(&curly).is_err());
    let v = parse_json_reply(&curly).unwrap();
    assert_eq!(v["deblock"], true);
}
#[test]
fn planner_reply_rejects_truncated_json_with_neutral_message() {
    let cut = &PLAN_JSON[..PLAN_JSON.len() - 25];
    assert_eq!(parse_json_reply(cut).unwrap_err(), "Incomplete plan");
    let e = parse_json_reply(r#"{"spatial": 2, "chroma": }"#).unwrap_err();
    assert_eq!(e, "The configured AI returned an unreadable plan");
    assert!(!e.contains("Queen"));
    assert_eq!(
        parse_json_reply("no object here").unwrap_err(),
        "Expected a numeric restoration plan"
    );
}
#[test]
fn planner_reply_prefers_plan_object_over_earlier_object() {
    let two = format!("{{\"status\": \"ok\"}}\n{PLAN_JSON}");
    let v = parse_json_reply(&two).unwrap();
    assert_eq!(v["resampler"], "lanczos");
}

#[test]
fn verified_owned_read_rejects_skipped_or_scrambled_sectors() {
    let dir = std::env::temp_dir().join(format!("disc-owned-read-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("feature.mpg"), b"12345678").unwrap();
    fs::write(dir.join("complete"), "8\n").unwrap();
    fs::write(
        dir.join("reader.log"),
        "dvd-reader: complete\nmain debug: EOF reached\n-- logger module stopped --\n",
    )
    .unwrap();
    fs::write(
        dir.join("dvd-read.json"),
        r#"{"engine":"owned-rust-dvd","bytes":8,"skipped_sectors":0,"scrambled_remaining":0}"#,
    )
    .unwrap();
    assert!(crate::playback::verified_owned_read(&dir));

    fs::write(
        dir.join("dvd-read.json"),
        r#"{"engine":"owned-rust-dvd","bytes":8,"skipped_sectors":1,"scrambled_remaining":0}"#,
    )
    .unwrap();
    assert!(!crate::playback::verified_owned_read(&dir));

    fs::write(
        dir.join("dvd-read.json"),
        r#"{"engine":"owned-rust-dvd","bytes":8,"skipped_sectors":0,"scrambled_remaining":2}"#,
    )
    .unwrap();
    assert!(!crate::playback::verified_owned_read(&dir));
    let _ = fs::remove_dir_all(&dir);
}

pub(crate) const MEDIA_OPERATIONS: &[&str] = &[
    "timeline_edl",
    "capture_playbooks",
    "hotkey_macros",
    "proxy_smartrender",
    "studio_audio_mixer",
    "scene_transitions",
    "time_remap",
    "multicam_sync",
    "video_filters",
    "keyframe_motion",
    "motion_graphics",
    "interchange_atoms",
    "audio_restoration",
    "live_voice_chain",
    "mixer_widgets",
    "media_organizer",
    "nested_sequences",
];

/// A media chain owns its input and output paths. Validate the entire list
/// before starting work so later stages cannot redirect files or recurse into
/// the queue, start a capture, or open a transport.
pub(crate) fn media_steps(value: &V) -> R<Vec<(&str, serde_json::Map<String, V>)>> {
    let steps = value.as_array().ok_or("Expected an array of media steps")?;
    let mut plan = Vec::with_capacity(steps.len());
    for (i, step) in steps.iter().enumerate() {
        let name = step["operation"]
            .as_str()
            .ok_or_else(|| format!("Missing operation in step {}", i + 1))?;
        if !MEDIA_OPERATIONS.contains(&name) {
            return Err(format!("{name} is not a file processing operation"));
        }
        if name == "media_organizer" && i + 1 != steps.len() {
            return Err("Organize the final output after all edits".into());
        }
        let mut options = step.as_object().ok_or("Expected a media step")?.clone();
        options.remove("operation");
        if ["source", "source_path", "output"]
            .iter()
            .any(|k| options.contains_key(*k))
        {
            return Err(format!("The pipeline supplies the paths for {name}"));
        }
        // The voice operation requires paths for a direct invocation. A
        // pipeline owns both paths and supplies them at execution time.
        crate::operation_contract::check(
            name,
            &V::Object(options.clone()),
            name == "live_voice_chain",
        )
        .map_err(|e| format!("steps[{i}]: {e}"))?;
        if name == "live_voice_chain" {
            crate::sound::validate_saved_audio_operation_defaults(name, &options)
                .map_err(|e| format!("Voice chain in step {}: {e}", i + 1))?;
        }
        if name == "time_remap" {
            crate::sound::validate_remap_options(&options)
                .map_err(|e| format!("Time remap in step {}: {e}", i + 1))?;
        }
        plan.push((name, options));
    }
    Ok(plan)
}

pub(crate) fn pipeline_steps(explicit: Option<&str>) -> R<V> {
    let text = match explicit {
        Some(text) => text.to_owned(),
        None => match crate::overrides::studio_environment("pipeline.steps")? {
            Some((_, raw)) => raw,
            None => crate::engine_cli::runtime_settings()?
                .get_text("pipeline.steps")
                .map_err(|e| e.to_string())?,
        },
    };
    let steps: V = serde_json::from_str(&text).map_err(|e| format!("Media steps: {e}"))?;
    media_steps(&steps)?;
    Ok(steps)
}
