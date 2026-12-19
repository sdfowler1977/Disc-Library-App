//! DVD restoration planner. Only validated numeric values and predefined choices can
//! cross the model boundary. RLLM does not receive source files or shell access.
use crate::quality::Quality;
use crate::{
    disc::{Io, R},
    queue::{id, save},
};
use serde_json::{json, Value as V};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread::sleep,
    time::Duration,
};
fn read(p: &Path) -> R<V> {
    serde_json::from_slice(&fs::read(p).msg()?).map_err(|e| e.to_string())
}
fn ff(exe: &Path, dir: &Path) -> Command {
    let mut c = Command::new(exe);
    #[cfg(windows)]
    c.creation_flags(0x08000000);
    c.current_dir(dir)
        .args(["-nostdin", "-v", "error", "-nostats", "-y"]);
    c
}
fn run(c: &mut Command) -> R<()> {
    let result = c.output().msg()?;
    if result.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&result.stderr)
            .chars()
            .take(500)
            .collect())
    }
}
fn rpc(
    out: &mut impl Write,
    input: &mut impl BufRead,
    seq: usize,
    method: &str,
    params: V,
) -> R<V> {
    let mut msg = json!({"jsonrpc":"2.0","method":method,"params":params});
    if seq > 0 {
        msg["id"] = json!(seq)
    }
    writeln!(out, "{msg}").msg()?;
    out.flush().msg()?;
    if seq == 0 {
        return Ok(V::Null);
    }
    loop {
        let mut line = String::new();
        if input.read_line(&mut line).msg()? == 0 {
            return Err("The configured AI closed its connection".into());
        }
        let row: V = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if row["id"] == seq {
            if !row["error"].is_null() || row["result"]["isError"] == true {
                return Err("The configured AI could not complete this task".into());
            }
            return Ok(row["result"].clone());
        }
    }
}
fn ask(prompt: &str) -> R<(String, V)> { ask_timeout(prompt,900) }
pub(crate) fn classify(prompt:&str)->R<V>{ask_timeout(prompt,60).map(|a|a.1)}
fn ask_timeout(prompt: &str,timeout:u64) -> R<(String, V)> {
    #[cfg(windows)]
    let home = PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or("No local account")?);
    #[cfg(windows)]
    let (r,runner)={
        let ex = crate::queue::Config::load().extra;
        let rr = crate::overrides::resolve_planner_runner(&ex).value;
        let rh = crate::overrides::resolve_planner_home(&ex).value;
        (
            if rh.is_empty() { home.join("rllm") } else { PathBuf::from(rh) },
            if rr.is_empty() { home.join("Programs/RLLM/RLLM.exe") } else { PathBuf::from(rr) },
        )
    };
    #[cfg(target_os="linux")]
    let (r,runner)={
        let home=PathBuf::from(std::env::var_os("HOME").ok_or("No Linux home directory")?);
        let data=std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(||home.join(".local/share"));
        let runner=std::env::var_os("DISC_RLLM").map(PathBuf::from).or_else(||
            [".local/bin/rllm",".local/bin/RLLM","RLLM/RLLM-Desktop-linux-x86_64",".local/bin/RLLM-Desktop-linux-x86_64"].iter().map(|p|home.join(p)).find(|p|p.is_file()))
            .unwrap_or_else(||PathBuf::from("/usr/local/bin/rllm"));
        (std::env::var_os("DISC_RLLM_HOME").map(PathBuf::from).unwrap_or_else(||data.join("rllm")),runner)
    };
    if !runner.is_file() || !r.join("state.bin").is_file(){return Err("Set up the local AI connection before processing a DVD".into());}
    let sandbox = r.join(format!("disc-{}", id()));
    fs::create_dir(&sandbox).msg()?;
    struct Session(PathBuf);
    impl Drop for Session {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _guard = Session(sandbox.clone());
    let root = sandbox.join("input");
    fs::create_dir(&root).msg()?;
    let state = sandbox.join("state.bin");
    fs::copy(r.join("state.bin"), &state).msg()?;
    let mut cmd=Command::new(runner);
    #[cfg(windows)] cmd.creation_flags(0x08000000);
    #[cfg(target_os="linux")] cmd.arg("--key").arg(r.join("key"));
    let mut proc = cmd
        .arg("--mcp")
        .arg("--state")
        .arg(&state)
        .arg("--root")
        .arg(&root)
        .current_dir(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .msg()?;
    let mut out = proc.stdin.take().unwrap();
    let mut input = BufReader::new(proc.stdout.take().unwrap());
    let task = prompt.to_string();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let result = (|| -> R<(String, V)> {
            rpc(
                &mut out,
                &mut input,
                1,
                "initialize",
                json!({"protocolVersion":"2025-03-26","clientInfo":{"name":"Disc Library","version":env!("CARGO_PKG_VERSION")},"capabilities":{}}),
            )?;
            rpc(
                &mut out,
                &mut input,
                0,
                "notifications/initialized",
                json!({}),
            )?;
            let list = rpc(
                &mut out,
                &mut input,
                2,
                "tools/call",
                json!({"name":"connections","arguments":{}}),
            )?;
            let model = list["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .lines()
                .filter_map(|l| l.split_once(' '))
                .find_map(|(_, s)| s.strip_prefix("Queen model "))
                .filter(|s| s.to_lowercase().contains("qwen"))
                .ok_or("The configured AI connection must point to a supported model")?
                .to_string();
            eprintln!("Connected to the configured AI / {model}");
            let reply = rpc(
                &mut out,
                &mut input,
                3,
                "tools/call",
                json!({"name":"agent_task","arguments":{"name":"Queen","mode":"review","task":task}}),
            )?;
            let a = reply["content"][0]["text"]
                .as_str()
                .ok_or("No answer from the configured AI")?;
            let v = parse_plan_reply(a)?;
            Ok((model, v))
        })();
        drop(out);
        let _ = tx.send(result);
    });
    let result = rx.recv_timeout(Duration::from_secs(timeout));
    if result.is_err() {
        let _ = proc.kill();
    }
    let _ = proc.wait();
    result.map_err(|_| "The configured AI timed out")?
}
/// Parse the planner reply into the first JSON object that is a restoration plan.
///
/// Models sometimes wrap the object in code fences, add prose before or after it,
/// leave trailing commas, or use typographic quotes. Each balanced object span is
/// tried in order, first as written and then after removing trailing commas and
/// normalising typographic quotes. A truncated object is never guessed: it fails
/// here and the caller's retry asks again.
fn parse_plan_reply(a: &str) -> R<V> {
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
fn transform(v: &V, wide: bool) -> R<String> {
    transform_for(v, wide, Quality::default(), 1080)
}
#[cfg(test)]
fn transform_for(v: &V, wide: bool, q: Quality, height: u32) -> R<String> {
    build_filter(v, wide, q, height, 1)
}
fn build_filter(v: &V, wide: bool, q: Quality, height: u32, block: usize) -> R<String> {
    let s = num(v, "spatial", 0., 4.)?;
    let c = num(v, "chroma", 0., 4.)?;
    let t = num(v, "temporal", 0., 6.)?;
    let d = num(v, "deband", 0., 0.04)?;
    let h = num(v, "sharpness", 0., 0.8)?;
    let sc = match v["resampler"].as_str() {
        Some(x @ ("spline" | "lanczos" | "bicubic")) => x,
        _ => return Err("Select a supported resampler".into()),
    };
    let mut f = String::new();
    if q.cleanup() {
        f = q.prefilter(s, c, t, d, block);
    } else {
        if s > 0. {
            f += &format!("hqdn3d={s}:{c}:{t}:{t},")
        }
        if v["deblock"].as_bool().ok_or("deblock must be boolean")? {
            f += "deblock=filter=weak:block=8,"
        }
        if d > 0. {
            f += &format!("deband={d}:{d}:{d}:{d}:8,")
        }
    }
    let width = height * 16 / 9;
    let w = if wide { width } else { height * 4 / 3 };
    let sc = if q.cleanup() { q.kernel() } else { sc };
    f += &format!(
        "scale={w}:{height}:flags={sc}:in_color_matrix=bt601:out_color_matrix=bt709,setsar=1"
    );
    let h = if q.grain() {
        0.
    } else if q.cleanup() {
        h.min(0.12)
    } else {
        h
    };
    if h > 0. {
        f += &format!(",cas=strength={h}:planes=1")
    }
    if !wide {
        f += &format!(",pad={width}:{height}:{}:0:black", (width - w) / 2)
    }
    Ok(f + ",format=nv12")
}
// Only numeric summaries cross the peer boundary. Never accept a prompt,
// path, raw disc label or tool name from a remote planner client.
fn validated_task(x:&V)->R<(String,Quality,bool,u32)>{
    let height=x["height"].as_u64().filter(|v|matches!(v,1080|2160)).ok_or("Expected 1080 or 2160")? as u32;
    let wide=x["wide"].as_bool().ok_or("Expected widescreen flag")?;
    let quality=Quality::parse("normal",x["cleanup"].as_str().ok_or("Choose cleanup")?)?;
    let raw=x["measurements"].as_str().filter(|s|s.len()<=2048).ok_or("Invalid measurements")?;
    let data=serde_json::from_str::<V>(raw).map_err(|_|"Invalid measurement JSON")?;
    if data.as_object().map(|v|v.len())!=Some(7){return Err("Expected seven picture statistics".into())}
    for key in ["YLOW","YAVG","YHIGH","UAVG","VAVG","SATAVG","YDIF"]{
        let a=data[key].as_array().filter(|a|a.len()==3).ok_or("Missing percentiles")?;
        let mut last=0.;
        for v in a{
            let n=v.as_f64().filter(|n|n.is_finite() && *n>=last && *n<=255.).ok_or("Invalid percentiles")?;
            last=n;
        }
    }
    let prompt=format!("Act as the restoration director for this complete DVD feature. Analyze these actual picture statistics sampled from the source. Account for the range of brightness and motion across the samples. Each triplet is p10, p50, p90 across sampled frames, limited-range BT601: {data}. Preserve the original {} composition and natural grain, fine outlines, texture and colors. Target a clean 1080p TV presentation. Select your exact processing strengths for our local renderer. No tools, no shell or files. Reply with one JSON object with all fields: spatial (hqdn3d luma 0 to 4; 0 disables denoise), chroma (0 to 4), temporal (0 to 6), deblock (boolean, weak MPEG deblocking), deband (0 disables or normalized threshold 0.001 to 0.04), resampler (lanczos, spline or bicubic), sharpness (contrast adaptive luma sharpening 0 to 0.8), rationale (one short sentence). JSON only, no Markdown.",if wide{"16:9"}else{"4:3"});
    let prompt=prompt.replace("1080p",&format!("{height}p"))+match quality.texture(){
        "grain"=>" This source has visible grain. Choose gentle motion-sensitive cleanup, no added sharpening and a low-ringing resampler. The renderer enforces zero sharpening.",
        "balanced"=>" Even out inconsistent texture. Keep edge sharpening under 0.12. The renderer limits contrast gain.",
        _=>""
    };
    Ok((prompt,quality,wide,height))
}
pub fn local_plan(x:&V)->R<V>{
    let (prompt,q,wide,height)=validated_task(x)?;
    let (model,settings)=ask(&prompt)?;
    build_filter(&settings,wide,q,height,0)?;
    Ok(json!({"connection":"Queen","model":model,"settings":settings}))
}
fn request_plan(x:&V)->R<(String,V)>{
    let ex = crate::queue::Config::load().extra;
    let resolved_peer = crate::overrides::resolve_planner_peer(&crate::queue::home(), &ex).value;
    let path = if resolved_peer.is_empty() {
        crate::queue::home().join("queen.peer")
    } else {
        PathBuf::from(resolved_peer)
    };
    let reply=if path.is_file(){
        let peer=crate::net::Client::load(&path)?;
        let hello=peer.rpc("initialize",json!({"protocolVersion":"2025-03-26","clientInfo":{"name":"Disc Library","version":env!("CARGO_PKG_VERSION")},"capabilities":{}}))?;
        if hello["capabilities"]["tools"].is_null(){return Err("The configured AI peer has no MCP tools".into())}
        peer.rpc("notifications/initialized",json!({}))?;
        peer.call("plan_dvd_restoration",x.clone())?
    }else{local_plan(x)?};
    let model=reply["model"].as_str().filter(|m|m.to_lowercase().contains("qwen")).ok_or("The configured AI must use a supported model")?;
    if reply["connection"]!="Queen"{return Err("Expected an AI restoration plan".into())}
    Ok((model.into(),reply["settings"].clone()))
}
#[test]
fn planner_only_accepts_numeric_summaries(){
    let mut m=json!({});
    for k in ["YLOW","YAVG","YHIGH","UAVG","VAVG","SATAVG","YDIF"]{m[k]=json!([0,20,255]);}
    let mut x=json!({"height":2160,"wide":true,"cleanup":"grain","measurements":m.to_string()});
    assert!(validated_task(&x).unwrap().0.contains("2160p"));
    for v in [json!([0,"a",2]),json!([-1,50,60]),json!([45,44,47]),json!([0,5,256]),json!([])]{
        m["YAVG"]=v;x["measurements"]=json!(m.to_string());assert!(validated_task(&x).is_err());
    }
}
fn sample_offsets(bytes:u64)->Vec<u64>{
    if bytes<320_000_000 {return vec![0]}
    (0..10).map(|i|(bytes/10*i)/2048*2048).collect()
}
fn sample_stats(exe:&Path,job:&Path,offset:u64)->R<String>{
    let r=ff(exe,job).args(["-skip_initial_bytes",&offset.to_string(),"-f","mpeg","-i","feature.mpg",
        "-map","0:v:0","-an","-vf","signalstats,select=gt(n\\,12)*not(mod(n\\,8)),metadata=mode=print:file=-",
        "-frames:v","32","-fps_mode","passthrough","-f","null","-"]).output().msg()?;
    let s=String::from_utf8_lossy(&r.stdout);
    if !r.status.success() || s.matches("lavfi.signalstats.YAVG=").count()<32 {
        return Err("Missing DVD analysis frames".into())
    }
    Ok(s.split("frame:").skip(1).take(32).map(|x|format!("frame:{x}")).collect())
}
fn measure_feature(exe:&Path,job:&Path,cleanup:bool)->R<(V,usize,V)> {
    let src=job.join("feature.mpg");
    let offsets=sample_offsets(src.metadata().msg()?.len());
    let mut used=Vec::new();
    let mut blocks=Vec::new();
    let mut stats=String::new();
    if offsets.len()>1{
        for &offset in &offsets{
            if let Ok(s)=sample_stats(exe,job,offset){
                used.push(offset);
                stats.push_str(&s);
                if cleanup {
                    if let Ok(v)=crate::quality::calibrate_at(exe,&src,36,offset,6){blocks.push(v)}
                }
            }
        }
    }
    if used.len()<4 {
        // Short sources and runtimes without arbitrary MPEG seeking.
        run(ff(exe,job).args(["-i","analysis.mpg","-map","0:v:0","-vf",
            "select=not(mod(n\\,12)),signalstats,metadata=mode=print:file=measurements.txt",
            "-an","-fps_mode","passthrough","-f","null","-"]))?;
        stats=fs::read_to_string(job.join("measurements.txt")).msg()?;
        if stats.matches("lavfi.signalstats.YAVG=").count()<40{
            // A short but valid chapter may have fewer than 480 pictures.
            // Sample consecutive pictures without relaxing the 40-sample gate.
            run(ff(exe,job).args(["-i","analysis.mpg","-map","0:v:0","-vf",
                "signalstats,metadata=mode=print:file=measurements-dense.txt",
                "-frames:v","480","-an","-fps_mode","passthrough","-f","null","-"]))?;
            stats=fs::read_to_string(job.join("measurements-dense.txt")).msg()?;
        }
        used=vec![0];
        blocks.clear();
    }else{fs::write(job.join("measurements.txt"),&stats).msg()?;}
    if cleanup && blocks.is_empty(){blocks.push(crate::quality::calibrate(exe,&job.join("analysis.mpg"),120)?);}
    let mut levels=blocks.clone();
    levels.sort_unstable();
    let block=levels.get(levels.len().saturating_sub(1)/2).copied().unwrap_or(0);
    let mut data = json!({});
    for key in ["YLOW", "YAVG", "YHIGH", "UAVG", "VAVG", "SATAVG", "YDIF"] {
        let mut a: Vec<f64> = stats
            .lines()
            .filter_map(|l| {
                l.strip_prefix(&format!("lavfi.signalstats.{key}="))?
                    .parse()
                    .ok()
            })
            .collect();
        if a.len() < 40 {
            return Err("Too few video measurements".into());
        }
        a.sort_by(f64::total_cmp);
        data[key] = json!([a[a.len() / 10], a[a.len() / 2], a[9 * a.len() / 10]]);
    }
    let coverage=json!({"byte_offsets":used,"frames":stats.matches("lavfi.signalstats.YAVG=").count(),"block_votes":blocks});
    save(&job.join("coverage.json"),&coverage.to_string())?;
    Ok((data,block,coverage))
}
#[test]
fn shots_are_distributed_and_aligned(){
    assert_eq!(sample_offsets(12_000_000),vec![0]);
    let offsets=sample_offsets(5_721_832_475);
    assert_eq!(offsets.len(),10);
    assert_eq!(offsets[0],0);
    assert!(offsets.windows(2).all(|p|p[1]>p[0] && p[1]%2048==0));
    assert!(offsets[9]>5_000_000_000);
}
pub fn plan(job: &Path, exe: &Path) -> R<String> {
    crate::playback::complete_read(job)?;
    let (quality, height) = Quality::from_job(job)?;
    let idx = read(&job.join("selection.json"))?;
    let wide = idx["wide"].as_bool().ok_or("No geometry")?;
    let planfile = job.join("queen.json");
    if planfile.exists() {
        let x = read(&planfile)?;
        if x["selection"] != idx
            || x["connection"] != "Queen"
            || !x["model"]
                .as_str()
                .is_some_and(|m| m.to_lowercase().contains("qwen"))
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
    let (data,block,coverage)=measure_feature(exe,job,quality.cleanup())?;
    let request=json!({"height":height,"wide":wide,"cleanup":quality.texture(),"measurements":data.to_string()});
    for attempt in 0..6 {
        let answer=request_plan(&request).and_then(|(model,settings)|{
 let vf=build_filter(&settings,wide,quality,height,block)?;
 run(ff(exe,job).args(["-xerror","-i","analysis.mpg","-map","0:v:0","-vf",&vf,"-frames:v","24","-an","-f","null","-"]))?;
 save(&planfile,&json!({"selection":idx,"connection":"Queen","model":model,"settings":settings,"measurements":data,"coverage":coverage,"filter":vf,"bitrate":quality.rate(),"cleanup":quality.texture(),"height":height,"deblock_level":block,"target_kbps":quality.kbps(height,true)}).to_string())?;
 Ok(vf)
 });
        match answer {
            Ok(v) => {
                let _ = fs::remove_file(job.join("analysis.mpg"));
                return Ok(v);
            }
            Err(e) => {
                eprintln!("Planner attempt {}: {e}", attempt + 1);
                if e.starts_with("Set up RLLM") || e.starts_with("Set up the local AI") || e.starts_with("Unknown tool"){ return Err(e); }
                sleep(Duration::from_secs(5 + 5 * attempt))
            }
        }
    }
    Err("The configured AI plan is unavailable".into())
}

fn progress(p: &Path, key: &str) -> R<u64> {
    let log = fs::read_to_string(p).msg()?;
    if !log.trim_end().ends_with("progress=end") {
        return Err("Incomplete media pass".into());
    }
    log.lines()
        .rev()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|s| s.trim().parse().ok())
        .ok_or("Missing media counters".into())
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
            Self::Pal => ("bwdif=mode=send_frame:deint=interlaced,settb=1/25,setpts=N", "25", 40.),
            Self::Film => ("settb=1/24000,setpts=N*1001", "24000/1001", 1001. / 24.),
            Self::Ntsc => ("bwdif=mode=send_frame:deint=interlaced,settb=1/30000,setpts=N*1001", "30000/1001", 1001. / 30.),
        }
    }
    fn from_counts(pal: bool, pictures: u64, fields: u64) -> R<Self> {
        if pictures == 0 { return Err("Missing MPEG-2 picture headers".into()); }
        if !(pictures * 2..=pictures * 3).contains(&fields) {
            return Err("Invalid DVD field count".into());
        }
        // Compare both nominal rates to the actual running time. A handful
        // of repeat-field flags in a video program do not make it film.
        Ok(if pal { Self::Pal } else if fields * 4 <= pictures * 9 { Self::Ntsc } else { Self::Film })
    }
}
fn selected(idx: &V) -> R<String> {
    let id = crate::playback::reader_audio(idx).and_then(|x|i64::try_from(x).ok())
        .ok_or("Missing DVD audio selection")?;
    if id < 0 || !(128..=135).contains(&(id & 255)) {
        return Err("A Dolby Digital DVD track must be selected".into());
    }
    Ok(format!("0:i:0x{:x}", id & 255))
}
include!("dvd_audio.rs");
include!("chapter_audio.rs");
include!("audio_loudness.rs");
pub fn render(job: &Path, exe: &Path) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    let bytes=crate::playback::complete_read(&job)?;
    crate::queue::verify_sector_bytes(&job)?;
    let idx=read(&job.join("selection.json"))?;
    let source=inspect_source(exe,&job,&idx,None)?;
    if crate::playback::complete_read(&job)?!=bytes { return Err("DVD size changed during inspection".into()); }
    save(&job.join("timeline.checked"), &bytes.to_string())?;
    let vf=plan(&job,exe)?;
    encode_pictures(&job,exe,&idx,&vf,source.cadence)
}

// The delivery loudness target and the true-peak ceiling the processed
// soundtrack is held under. The ceiling sits below the encoder's safety
// limiter so the processed samples arrive already inside it.
const LOUDNESS_TARGET: f64 = -23.0;
const DELIVERY_CEILING: f64 = -1.5;

// The soundtrack is measured and processed in this process before the
// encoder sees it: brought to the delivery target, the dialogue lifted and
// the true peak held under the ceiling. The processed samples are written as
// raw sixteen-bit input for the encoder and the run reports what it measured
// and applied. A soundtrack that cannot be decoded or processed reads None,
// and the encode keeps its standing chain.
fn process_soundtrack(exe: &Path, job: &Path, audio: &str, cut: bool, elementary: bool) -> Option<NormalizationReport> {
    let mut proc = ff(exe, job);
    if cut {
        proc.args(["-f","ac3","-i","program.ac3","-map","0:a:0"]);
    } else if elementary {
        proc.args(["-f","mpegvideo","-i","episode.m2v","-map",audio]);
    } else {
        proc.args(["-f","mpeg","-i","feature.mpg","-map",audio]);
    }
    proc.args(["-ac","2","-ar","48000","-acodec","pcm_s16le","-f","s16le","pipe:1"]);
    let result = proc.output().ok()?;
    if !result.status.success() {
        return None;
    }
    let stdout = result.stdout;
    let samples = from_pcm16(&stdout).ok()?;
    drop(stdout);
    let settings = NormalizationSettings {
        target_lufs: LOUDNESS_TARGET,
        ceiling_db: DELIVERY_CEILING,
        dialogue: Some(CompressionSettings::legacy_dialogue()),
    };
    let (processed, report) = normalize_soundtrack(&samples, 2, 48000, &settings).ok()?;
    let bytes = to_pcm16(&processed);
    drop(processed);
    fs::write(job.join("processed.pcm"), &bytes).ok()?;
    Some(report)
}

fn encode_pictures(job: &Path, exe: &Path, idx: &V, vf: &str, cadence: Cadence) -> R<String> {
    let (time, fps, frame_ms) = cadence.timing();
    let cut=idx["batch"]==true && !idx["range_start"].is_null();
    let audio = if cut{"1:a:0".to_string()}else{selected(idx)?};
    let bytes=crate::playback::complete_read(job)?;
    let elementary=episode_cut(idx) && !job.join("sectors.json").exists();
    let source = File::open(job.join(if elementary{"episode.m2v"}else{"feature.mpg"})).msg()?;
    let (q,height)=Quality::from_job(job)?;
    let allow_hw = !crate::overrides::resolve_force_software(&crate::queue::Config::load().extra).value;
    let encoder=q.select_encoder(exe,allow_hw,height*16/9,height,true,fps);
    save(&job.join("encoder.txt"),encoder.name())?;
    let mut proc = ff(exe, &job);
    encoder.input(&mut proc);
    proc.args([
        "-xerror",
        "-progress",
        "convert.txt",
        "-stats_period",
        "5",
        "-f",
        if elementary{"mpegvideo"}else{"mpeg"},
        "-i",
        "pipe:0",
    ]);
    if cut{proc.args(["-f","ac3","-i","program.ac3"]);}
    // The processed soundtrack enters the encoder as a raw sample input; its
    // timestamps are rebuilt and the safety limiter stays in the chain. A
    // soundtrack that could not be processed keeps the standing chain.
    let processed = process_soundtrack(exe, job, &audio, cut, elementary);
    if let Some(report) = &processed {
        save(&job.join("audio-loudness.json"), &json!({
            "measured_lufs": report.measured_lufs,
            "target_lufs": report.target_lufs,
            "applied_gain_db": report.applied_gain_db,
            "true_peak_before": report.true_peak_before,
            "true_peak_after": report.true_peak_after,
            "compressed": report.compressed,
        }).to_string())?;
    }
    let processed_input = processed.is_some();
    let (sound_map, af) = if processed_input {
        let index = if cut { "2:a:0" } else { "1:a:0" };
        (index.to_string(), "asetpts=N/SR/TB,aformat=channel_layouts=stereo,alimiter=limit=0.87:attack=5:release=140:level=0:latency=1".to_string())
    } else {
        (audio.clone(), "asetpts=N/SR/TB,aformat=channel_layouts=stereo,volume=9dB,alimiter=limit=0.87:attack=5:release=140:level=0:latency=1".to_string())
    };
    if processed_input {
        proc.args(["-f","s16le","-ar","48000","-ac","2","-i","processed.pcm"]);
    }
    proc.args([
        "-map",
        "0:v:0",
        "-map",
        &sound_map,
        "-vf",
        &format!("{time},{vf}{}",encoder.upload()),
        "-fps_mode",
        "cfr",
        "-r",
        fps,
    ]);
    q.apply_encoder(&mut proc,encoder,height,true);
    proc.args(["-g","48","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709","-af",&af,"-c:a","aac","-ar","48000","-b:a","224k","encoded.mp4","-map",&audio,"-c:a","copy","-bsf:a","setts=pts=N*2880:dts=N*2880:duration=2880","-f","ac3","original.ac3"]);
    // The committed local recording is immutable during this pass.
    // A file handle supplies the same MPEG input without a growing-file pipe.
    let status=proc.stdin(Stdio::from(source))
        .stderr(File::create(job.join("encode.log")).msg()?)
        .status().msg()?;
    if damaged_source(job) {
        return Err("Damaged DVD picture or sound. Clean the disc and retry.".into());
    }
    if !status.success() {
        return Err("Encoder did not complete".into());
    }
    if processed_input {
        let _ = fs::remove_file(job.join("processed.pcm"));
    }
    if cut || decode_log(job)==DecodeStatus::AudioCheck {
        validate_dolby(job,exe,idx)?;
    }
    let p = job.join("convert.txt");
    let frames = progress(&p, "frame=")?;
    if progress(&p, "dup_frames=")? != 0 || progress(&p, "drop_frames=")? != 0 {
        return Err("Frame cadence changed".into());
    }
    if crate::playback::complete_read(job)? != bytes {
        return Err("DVD size changed during encoding".into());
    }
    let millis = (frames as f64 * frame_ms).round() as u64;
    let expected=crate::playback::played_index(job,idx)?["expected_ms"].as_u64().ok_or("Invalid DVD duration")?;
    let tol = timing_tolerance(job, idx, expected);
    if millis.abs_diff(expected) > tol {
        // A video-rate introduction can precede a film-rate feature.
        // Accept only a complete, independently verified field timeline.
        let check=inspect_source(exe,job,idx,Some((frames,millis)))?;
        if check.cadence!=cadence || check.timing.is_empty() {
            return Err("Frame cadence changed".into());
        }
    }
    let receipt = json!({"encoder":encoder.name(),"codec":encoder.codec(),"selection":idx,"frame_rate":fps,"source_bytes":bytes,"frames":frames,"video_ms":millis,"filter":vf,"audio":audio});
    save(&job.join("encoded.json"), &receipt.to_string())?;
    Ok(receipt.to_string())
}

// A clock chosen during the first seconds of playback may be wrong.
// Recover once from the finished read, never from an unverified partial file.
pub fn recover_timing(job: &Path, exe: &Path) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    let bytes = crate::playback::complete_read(&job)?;
    if damaged_source(&job) { return Err("Damaged DVD picture or sound".into()); }
    let idx = read(&job.join("selection.json"))?;
    let source = inspect_source(exe, &job, &idx, None)?;
    save(&job.join("timeline.checked"), &bytes.to_string())?;
    let vf = plan(&job, exe)?;
    let result = encode_pictures(&job, exe, &idx, &vf, source.cadence)?;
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
fn refine_clock(points:&mut Vec<(u64,u64)>,gops:&[(u64,u64)])->R<()>{
    // Split at the largest measured deviation, never stretch a whole
    // chapter to accommodate a short switch between film and video.
    loop {
        let mut worst=50000;let mut extra=None;
        for (i,pair) in points.windows(2).enumerate(){
            let ((x,y),(end,to))=(pair[0],pair[1]);
            if end<=x || to<=y{return Err("Invalid DVD anchors".into())}
            let a=gops.partition_point(|p|p.0<=x);
            let b=gops.partition_point(|p|p.0<end);
            for &(t,actual) in &gops[a..b]{
                let diff=actual.abs_diff(y+(((t-x) as u128*(to-y) as u128)/(end-x) as u128) as u64);
                if diff>worst{worst=diff;extra=Some((i+1,(t,actual)));}
            }
        }
        let Some((i,point))=extra else{return Ok(())};
        if points.len()>=100 {return Err("Too many DVD timing transitions".into())}
        points.insert(i,point);
    }
}
fn field_clock(points: &[(u64,u64)], gops: &[(u64,u64)]) -> R<String> {
    if points.len()<2 || points.len()>101 || points.first()!=Some(&(0,0)) {
        return Err("Missing DVD timing anchors".into());
    }
    let mut curve=String::new();
    for w in points.windows(2) {
        let ((x,y),(end,to))=(w[0],w[1]);
        if end<=x || to<=y || (end-x).abs_diff(to-y)*4 > end-x {
            return Err("Irregular DVD chapter timing".into());
        }
        for &(t,actual) in gops.iter().filter(|p|p.0>=x && p.0<end) {
            let mapped=y+(t-x)*(to-y)/(end-x);
            if actual.abs_diff(mapped)>50000 {
                return Err("Mixed DVD cadence requires review".into());
            }
        }
        let correction=(to-y) as i64-(end-x) as i64;
        if correction!=0 {
            curve+=&format!("+({correction})*clip((@*TB*1000000-{x})/{},0,1)",end-x);
        }
    }
    let offset=|key:&str|format!("round({key}+({})/(1000000*TB))",curve.replace('@',key));
    Ok(format!("setts=pts='{}':dts='{}':duration=DURATION,",offset("PTS"),offset("DTS")))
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
fn terminal_mark(ms:u64, field_duration:u64, duration:u64, expected:u64, last:bool)->bool{
    last && ms!=0 && ms.abs_diff(field_duration)<=17 && ms.abs_diff(duration)<=42
        && expected>=ms && expected-ms<=1100
}
include!("episode_clock.rs");
include!("dvd_clock.rs");
struct SourceInspection {
    cadence: Cadence,
    frames: u64,
    hash: String,
    chapters: usize,
    duration: u64,
    leader: Option<(u64,u64)>,
    timing: String,
}
pub(crate) fn confirmed_span(idx:&V,log:&str)->bool{direct_clock(idx,log).is_some_and(|v|v.confirmed)}
#[cfg(test)]
pub(crate) fn audit_program(exe:&Path,job:&Path,idx:&V)->R<(u64,u64)>{
    let src=inspect_source(exe,job,idx,None)?;
    Ok((src.frames,src.duration))
}
fn inspect_source(exe: &Path, job: &Path, idx: &V, encoded: Option<(u64,u64)>) -> R<SourceInspection> {
    let played=crate::playback::played_index(job,idx)?;
    let idx=&played;
    // Read the actual picture headers. VLC can emit repeated timestamps on a DVD,
    // so a container duration alone cannot prove no images were lost or doubled.
    let episode=episode_cut(idx) && !job.join("sectors.json").exists();
    let (pics,fields,gops)=if episode {
        prepare_episode(exe,job,idx)?;
        let timeline=crate::media_pipeline::picture_clock::scan_elementary(&fs::read(job.join("episode.m2v")).msg()?);
        (timeline.pictures,timeline.fields,timeline.gops)
    }else{
        // The picture headers are read in process and the sound of the
        // selected track is measured the same way, so no outside program is
        // needed to learn what the title holds.
        let timeline=crate::media_pipeline::picture_clock::scan_program_stream(&job.join("feature.mpg"))?;
        let id=crate::playback::reader_audio(idx).and_then(|x|u64::try_from(x).ok())
            .ok_or("Missing DVD audio selection")?;
        if !(128..=135).contains(&(id&255)) {
            return Err("A Dolby Digital DVD track must be selected".into());
        }
        let audio=crate::media_pipeline::ps::extract_audio_stream(&job.join("feature.mpg"),(id&255) as u8)?;
        let split=crate::media_pipeline::ac3::split_syncframes(&audio);
        let mut frames=Vec::with_capacity(split.frames.len());
        for frame in &split.frames { frames.extend_from_slice(frame); }
        let hash=crate::media_pipeline::ps::audio_digest(&frames);
        save(&job.join("source.sha"),&format!("{hash}\n"))?;
        (timeline.pictures,timeline.fields,timeline.gops)
    };
    let pal = idx["pal"] == true;
    let cadence = Cadence::from_counts(pal, pics, fields)?;
    let unit = cadence.timing().2;
    let (frames, duration) = encoded.unwrap_or((pics, (pics as f64 * unit).round() as u64));
    if pics != frames || frames == 0 {
        return Err(format!("Picture count mismatch: {pics} vs {frames}"));
    }
    let fieldms = if pal { 20.0 } else { 1001. / 60. };
    let field_duration = (fields as f64 * fieldms).round() as u64;
    #[cfg(test)]
    eprintln!("DVD pictures {pics}, fields {fields}, field time {field_duration} ms, uniform clock {duration} ms, GOPs {}",gops.len());
    let opening=idx["opening_ms"].as_u64().unwrap_or(0);
    let clock=|p:u64,f:u64| ((p as f64*unit*1000.).round() as u64,(f as f64*fieldms*1000.).round() as u64);
    let timeline:Vec<_>=gops.iter().map(|&(p,f)|clock(p,f)).collect();
    let adjust = needs_correction(field_duration,duration,opening,&timeline);
    let expected = idx["expected_ms"].as_u64().ok_or("No DVD duration")?;
    let tol = timing_tolerance(job, idx, expected);
    if encoded.is_some() && expected.abs_diff(field_duration) <= tol
        && (pics as f64 * unit).round() as u64 != duration {
        return Err("Frame cadence changed".into());
    }
    // Confirm a complete read for either route. Timing correction cannot
    // make a damaged or shortened title eligible for delivery.
    let direct=if !pal && idx["navigation"]!=true && (adjust || field_duration.abs_diff(expected)>1000) {
        crate::playback::complete_read(job)?;
        let log=fs::read(job.join("reader.log")).unwrap_or_default();
        direct_clock(idx,&String::from_utf8_lossy(&log)).unwrap_or_default()
    }else{DirectClock::default()};
    let verified_route=direct.confirmed || idx["navigation"]==true && job.join("menu-end.json").is_file()
        || idx["batch"]==true && job.join("sectors.json").is_file() && crate::queue::check_sector_receipt(job).is_ok();
    let mixed=verified_route && !pal && adjust && !damaged_source(job) && gops.len()>1;
    if expected.abs_diff(field_duration) > tol || (!mixed && expected.abs_diff(duration) > tol) {
        return Err(format!("DVD timing mismatch. Read {field_duration} ms of {expected} ms. Check the disc or select the correct title."));
    }
    if adjust && (pal || !mixed && field_duration.abs_diff(duration)>1200) {
        return Err("Mixed DVD cadence requires review".into());
    }
    let mut anchors=vec![];
    let mut marks = vec![];
    let multi_angle_ntsc = tol > 1200;
    let chapters=idx["start_ms"].as_array().ok_or("Missing chapters")?;
    for (i,mark) in chapters.iter().enumerate() {
        let ms = mark.as_u64().ok_or("Bad chapter time")?;
        let last=i+1==chapters.len();
        let active_dur = if adjust {field_duration} else {duration};
        if terminal_mark(ms,field_duration,active_dur,expected,last)
            || shared_marker(&direct,ms,field_duration,expected,last)
            || (multi_angle_ntsc && last && ms != 0 && expected >= ms && expected - ms <= 1500) {
            crate::playback::check_reader(job)?;
            if damaged_source(job) { return Err("Damaged DVD picture or sound".into()); }
            continue;
        }
        // Some NTSC discs round every cell up to a whole frame. Carry
        // the last measured offset into the next chapter, then bound
        // both per-cell drift and total error against the disc index.
        let terminal=idx["terminal_program"]==true;
        let target=if terminal && i>0 {
            let prev=chapters[i-1].as_u64().ok_or("Bad chapter time")?;
            let last: &(u64,u64)=anchors.last().ok_or("Missing prior chapter")?;
            ((last.1+500)/1000).saturating_add(ms.saturating_sub(prev))
        }else if multi_angle_ntsc && expected > 0 {
            ((ms as u128 * field_duration as u128) / expected as u128) as u64
        }else{ms};
        let &(x,y)=timeline.iter().min_by_key(|t| ((t.1+500)/1000).abs_diff(target)).ok_or("Missing GOPs")?;
        let near=((if adjust {y} else {x})+500)/1000;
        let tolerance=if terminal {
            let cells=idx["program_cells"][i].as_u64().ok_or("Missing chapter program")?;
            if ((y+500)/1000).abs_diff(target)>120{return Err("DVD chapter clock drift".into())}
            (cells*50).min(1200)
        }else if multi_angle_ntsc {
            tol
        }else if idx["navigation"]==true && job.join("menu-end.json").exists(){260}else{120};
        let ref_ms = if multi_angle_ntsc { target } else { ms };
        if ((y+500)/1000).abs_diff(ref_ms)>tolerance || near>=active_dur
            || marks.last().is_some_and(|&t| t>=near) {
            return Err(format!("Chapter at {ms} ms does not match the program"));
        }
        anchors.push((x,y));
        marks.push(near);
    }
    let leader=if opening>0 {
        gops.iter().filter_map(|&(p,f)| {
            let ms=(f as f64*fieldms).round() as u64;
            (p>0 && ms.abs_diff(opening)<=35).then_some((p,ms))
        }).min_by_key(|(_,ms)|ms.abs_diff(opening))
    }else{None};
    if adjust && opening>0 {
        if let Some(&(x,y))=timeline.iter().find(|t|((t.1+500)/1000).abs_diff(opening)<=2) {
            if x>0 && anchors.get(1).is_none_or(|a| x<a.0){anchors.insert(1,(x,y));}
        }
    }
    anchors.push(clock(pics,fields));
    if adjust { refine_clock(&mut anchors,&timeline)?; }
    let timing=if adjust {field_clock(&anchors,&timeline)?} else {String::new()};
    if adjust{
        let info=json!({"direct":direct.confirmed,"shared_end":direct.shared_end,"picture_count":pics,
            "fields":fields,"gops":timeline.len(),"anchors":anchors.len(),"field_ms":field_duration,
            "constant_ms":duration,"markers_omitted":chapters.len()-marks.len()});
        save(&job.join("picture-clock.json"),&info.to_string())?;
    }
    let duration=if adjust {field_duration} else {duration};
    if marks.first() != Some(&0) {
        return Err("Missing opening".into());
    }
    let mut meta = String::from(";FFMETADATA1\n");
    for (i, begin) in marks.iter().enumerate() {
        let end = marks.get(i + 1).copied().unwrap_or(duration);
        meta += &format!(
            "[CHAPTER]\nTIMEBASE=1/1000\nSTART={begin}\nEND={end}\ntitle=Chapter {:02}\n",
            i + 1
        )
    }
    fs::write(job.join("chapters.ffmeta"), meta).msg()?;
    if episode {
        let sound=dolby_duration(&job.join("program.ac3"))?;
        if duration.abs_diff(sound)>400 {return Err("Episode soundtrack does not match the measured picture clock".into())}
    } else if idx["batch"]==true && !idx["range_start"].is_null(){chapter_audio(exe,job,idx)?}
    let hash = fs::read_to_string(job.join("source.sha")).msg()?;
    if !hash.starts_with("SHA256=") || hash.trim().len() != 71 {
        return Err("Missing source audio hash".into());
    }
    Ok(SourceInspection { cadence, frames, hash, chapters: marks.len(), duration, timing, leader })
}
fn silent_fade(pcm: &[u8], luma: &[u8]) -> bool {
    const SIZE: usize = 64 * 36;
    // At least half a second at 48 kHz and one channel. Inspect every
    // channel, including center dialogue. Allow only low-level decoder noise.
    pcm.len() >= 48_000
        && pcm.len() % 2 == 0
        && pcm
            .chunks_exact(2)
            .all(|s| i16::from_le_bytes([s[0], s[1]]).unsigned_abs() <= 32)
        && luma.len() >= SIZE * 2
        && luma.len() % SIZE == 0
        && luma
            .chunks_exact(SIZE)
            .all(|f| f.iter().map(|&v| v as usize).sum::<usize>() <= SIZE * 12)
        && luma[luma.len() - SIZE..].iter().all(|&v| v <= 12)
}
// For a longer lead-out, require the entire excess to be black. Include a
// frame before the boundary and reject short reads even at the lowest DVD fps.
fn verified_tail(pcm: &[u8], luma: &[u8], gap_ms: u64) -> bool {
    if !(101..=750).contains(&gap_ms) || !silent_fade(pcm, luma) {
        return false;
    }
    gap_ms <= 250 || (luma.len() / (64 * 36) >= (gap_ms * 24).div_ceil(1001) as usize
        && luma.iter().all(|&v| v <= 12))
}

// -sseof measures from the longest stream. If audio runs longer,
// seeking back only the difference returns zero video frames.
fn tail_window(gap:u64,audio_longer:bool)->u64 {
    if audio_longer {gap+250} else if gap>250 {gap+50} else {gap}
}
// Some discs have a final chapter consisting entirely of black frames.
// Audio can end one AC-3 packet before it. Verify both the DVD pictures
// and the rendered pictures and retain the complete original audio.
include!("exit_chapter.rs");
fn ending(exe: &Path, job: &Path, video: u64, audio: u64, cadence:Cadence, fixed_clock:bool) -> R<bool> {
    if video.abs_diff(audio) <= 100 {
        return Ok(false);
    }
    // Allow a short silent post-roll only. Do not retime the film or change
    // any Dolby packets. Source hashes and frame counts remain mandatory.
    let gap=video.abs_diff(audio);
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
    if video > audio && gap<=750 || short_silent_audio {
        let window=tail_window(gap,short_silent_audio);
        let pcm = ff(exe, job)
            .args([
                "-xerror",
                "-sseof",
                "-0.6",
                "-i",
                "original.ac3",
                "-map",
                "0:a:0",
                "-t",
                "0.7",
                "-c:a",
                "pcm_s16le",
                "-f",
                "s16le",
                "pipe:1",
            ])
            .output()
            .msg()?;
        let luma = ff(exe, job)
            .args([
                "-xerror",
                "-sseof",
                &format!("-0.{window:03}"),
                "-i",
                "encoded.mp4",
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                "scale=64:36:flags=area,format=gray",
                "-fps_mode",
                "passthrough",
                "-frames:v",
                "32",
                "-f",
                "rawvideo",
                "pipe:1",
            ])
            .output()
            .msg()?;
        if pcm.status.success() && luma.status.success() {
            if verified_tail(&pcm.stdout, &luma.stdout, gap) || (short_silent_audio && silent_fade(&pcm.stdout, &luma.stdout)) { return Ok(true); }
            if video>audio && fixed_clock {
                let idx=read(&job.join("selection.json"))?;
                if let Some((chapter,frames))=exit_candidate(&idx,video,audio,cadence) {
                    let original=ff(exe,job).args(["-xerror","-sseof","-3","-i","feature.mpg","-map","0:v:0","-an",
                        "-vf","scale=64:36:flags=area,format=gray","-fps_mode","passthrough","-frames:v","160","-f","rawvideo","pipe:1"]).output().msg()?;
                    if original.status.success() && exit_matches(&pcm.stdout,&original.stdout,&luma.stdout,frames) {
                        save(&job.join("exit-chapter.json"),&json!({"start_ms":chapter,"audio_end_ms":audio,"video_end_ms":video,
                            "source_and_output_black_frames":frames,"quiet_audio_ms":96}).to_string())?;
                        return Ok(true)
                    }
                }
            }
        }
    }
    if video>audio && gap<=400 && verified_episode_end(exe,job,gap,cadence)? {return Ok(true)}
    Err(format!("Audio ends at {audio} ms, picture at {video} ms"))
}
// Shift both tracks together only for a verified, picture-only black leader.
// Check every picture in that leader, including mixed video/film openings.
fn verified_leader(exe:&Path,job:&Path,leader:Option<(u64,u64)>,duration:u64,audio_ms:u64)->R<u64>{
    let Some((pictures,ms))=leader else{return Ok(0)};
    if pictures==0 || pictures>62 || ms==0 || ms>2035 || duration.saturating_sub(audio_ms)+75<ms {
        return Ok(0);
    }
    let log=fs::read_to_string(job.join("reader.log")).msg()?;
    let before_audio=log.split_once("adding a new sout input for `a52").map(|x|x.0).unwrap_or("");
    if before_audio.matches("DVDNAV_CELL_CHANGE").count()<2{return Ok(0)}
    let black=ff(exe,job).args(["-xerror","-i","feature.mpg","-map","0:v:0","-an","-vf",
        "scale=64:36:flags=area,format=gray,settb=1/30,setpts=N","-fps_mode","passthrough","-frames:v",
        &pictures.to_string(),"-f","rawvideo","pipe:1"]).output().msg()?;
    Ok(if black.status.success() && black.stdout.len()==pictures as usize*64*36
        && black.stdout.iter().all(|&v|v<=12){ms}else{0})
}
pub fn verify(job: &Path, exe: &Path, name: &str) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    let report = read(&job.join("encoded.json"))?;
    let idx = read(&job.join("selection.json"))?;
    let q = read(&job.join("queen.json"))?;
    if idx != report["selection"]
        || idx != q["selection"]
        || report["filter"] != q["filter"]
        || q["connection"] != "Queen"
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
    let SourceInspection { hash, chapters: count, duration, timing, cadence, leader, .. } =
        inspect_source(exe, &job, &idx, Some((frames, duration)))?;
    if damaged_source(&job) {return Err("Damaged DVD picture or sound".into())}
    if decode_log(&job)==DecodeStatus::AudioCheck {
        let check=read(&job.join("audio-check.json")).unwrap_or_default();
        if check["stream"]!=selected(&idx)? || check["sha256"]!=hash.trim().trim_start_matches("SHA256=")
            || check["duration_ms"]!=audio_ms || check["isolated_decode"]!=true || check["crc_checked"]!=true {
            validate_dolby(&job,exe,&idx)?;
        }
    }
    if report["frame_rate"] != cadence.timing().1 {
        return Err("Frame cadence changed".into());
    }
    let delay=verified_leader(exe,&job,leader,duration,audio_ms)?;
    let postroll = ending(exe, &job, duration, audio_ms+delay, cadence,timing.is_empty() && delay==0)?;
    if postroll || !timing.is_empty() {
        crate::playback::check_reader(&job)?;
        if damaged_source(&job) {
            return Err("Damaged DVD picture or sound".into());
        }
    }
    let name = crate::disc::clean(name);
    if name.is_empty() {
        return Err("Missing title".into());
    }
    // Extract any alternate DVD audio tracks preserved in feature.mpg so the
    // final MP4 keeps all selectable tracks with verified English first & default.
    let mut alt_files: Vec<(String, &'static str, String)> = Vec::new();
    if idx["multi_audio"] == true && job.join("feature.mpg").is_file() {
        for (stream_id, lang, label) in crate::playback::alternate_tracks(&idx) {
            let fname = format!("alt-audio-{stream_id:x}.ac3");
            let mut ext = ff(exe, &job);
            ext.args([
                "-i",
                "feature.mpg",
                "-map",
                &format!("0:i:0x{stream_id:x}"),
                "-c:a",
                "copy",
                "-f",
                "ac3",
                &fname,
            ]);
            if ext.output().is_ok_and(|o| o.status.success())
                && job.join(&fname).metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
            {
                alt_files.push((fname, lang, label));
            } else {
                let _ = fs::remove_file(job.join(&fname));
            }
        }
    }
    let mut mux = ff(exe, &job);
    mux.args([
        "-xerror",
        "-i",
        "encoded.mp4",
    ]);
    let stereo=if delay>0 {
        let offset=format!("{:.3}",delay as f64/1000.);
        mux.args(["-itsoffset",&offset,"-i","encoded.mp4","-itsoffset",&offset]);
        "1:a:0"
    }else{"0:a:0"};
    let ac3_idx: usize = if delay>0 { 2 } else { 1 };
    let meta_idx: usize = ac3_idx + 1;
    mux.args([
        "-i","original.ac3",
        "-f",
        "ffmetadata",
        "-i",
        "chapters.ffmeta",
    ]);
    for (fname, _, _) in &alt_files {
        if delay > 0 {
            let offset = format!("{:.3}", delay as f64 / 1000.);
            mux.args(["-itsoffset", &offset]);
        }
        mux.args(["-i", fname]);
    }
    let meta_idx_s = meta_idx.to_string();
    let ac3_map = format!("{ac3_idx}:a:0");
    mux.args([
        "-map",
        "0:v:0",
        "-map",
        stereo,
        "-map",
        &ac3_map,
    ]);
    for i in 0..alt_files.len() {
        mux.args(["-map", &format!("{}:a:0", meta_idx + 1 + i)]);
    }
    mux.args([
        "-map_metadata",
        &meta_idx_s,
        "-map_chapters",
        &meta_idx_s,
        "-metadata",
        &format!("title={name}"),
        "-metadata:s:a:0",
        "handler_name=Stereo for TV",
        "-metadata:s:a:1",
        "handler_name=Original Dolby Digital",
        "-disposition:a:0",
        "default",
        "-disposition:a:1",
        "0",
    ]);
    for (i, (_, lang, label)) in alt_files.iter().enumerate() {
        let out_a = i + 2;
        mux.args([
            &format!("-metadata:s:a:{out_a}"),
            &format!("language={lang}"),
            &format!("-metadata:s:a:{out_a}"),
            &format!("handler_name={label}"),
            &format!("-disposition:a:{out_a}"),
            "0",
        ]);
    }
    mux.args([
        "-c",
        "copy",
        "-bsf:v",
        &format!("{timing}h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"),
        "-movflags",
        "+faststart",
    ]);
    let language = idx["language"].as_str().unwrap_or_else(|| {
        if idx["identity"] == "abed7703-ALICE_IN_WONDERLAND" && idx["audio_id"] == 48513 {
            "eng"
        } else {
            "und"
        }
    });
    if language.len() == 3 && language.bytes().all(|b| b.is_ascii_lowercase()) {
        mux.args([
            "-metadata:s:a:0",
            &format!("language={language}"),
            "-metadata:s:a:1",
            &format!("language={language}"),
        ]);
    }
    let mux_res = run(mux.arg("verified.mp4"));
    for (fname, _, _) in &alt_files {
        let _ = fs::remove_file(job.join(fname));
    }
    mux_res?;
    let info = crate::media::probe(&job.join("verified.mp4"))?;
    let (_, height) = Quality::from_job(&job)?;
    if info.size != (height * 16 / 9, height)
        || info.par != (1, 1)
        || info.video != 0x34363248
        || info.audio != 0x1610
        || (info.ticks as u64 / 10000).abs_diff(if postroll {duration.max(audio_ms+delay)} else {duration}) > 100
    {
        return Err(format!("Playback probe mismatch: {info:?}"));
    }
    run(ff(exe, &job).args([
        "-xerror",
        "-progress",
        "decode.txt",
        "-i",
        "verified.mp4",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-map",
        "0:a:1",
        "-fps_mode",
        "passthrough",
        "-f",
        "null",
        "-",
        "-map",
        "0:a:1",
        "-c",
        "copy",
        "-f",
        "hash",
        "-hash",
        "sha256",
        "output.sha",
    ]))?;
    let check = job.join("decode.txt");
    if progress(&check, "frame=")? != frames
        || progress(&check, "drop_frames=")? != 0
        || progress(&check, "dup_frames=")? != 0
    {
        return Err("Invalid decode count".into());
    }
    if fs::read_to_string(job.join("output.sha")).msg()? != hash {
        return Err("The original Dolby track did not match".into());
    }
    let proof = json!({"encoder":report["encoder"],"codec":report["codec"],"name":name,"field_timing":!timing.is_empty(),"video_ms":duration,"audio_ms":audio_ms,"audio_delay_ms":delay,"silent_postroll_ms":if postroll{duration.saturating_sub(audio_ms+delay)}else{0},"silent_audio_tail_ms":if postroll{(audio_ms+delay).saturating_sub(duration)}else{0},"frames":frames,"chapters":count,"audio_hash":hash.trim(),"bytes":job.join("verified.mp4").metadata().msg()?.len(),"queen":q});
    save(&job.join("verified.json"), &proof.to_string())?;
    Ok(proof.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore="Read-only timeline audit in an isolated DVD fixture"]
    fn audit_feature_clock(){
        let path=PathBuf::from(std::env::var_os("DISC_CLOCK_TEST").unwrap());
        let ff=PathBuf::from(std::env::var_os("DISC_FFMPEG").unwrap());
        let idx=read(&path.join("selection.json")).unwrap();
        crate::playback::complete_read(&path).unwrap();
        let source=inspect_source(&ff,&path,&idx,None).unwrap();
        eprintln!("Video {} ms, {} frames, {} chapters, {} byte timestamp filter",source.duration,source.frames,source.chapters,source.timing.len());
        if let Some(expected)=std::env::var_os("DISC_CLOCK_AUDIO_MS"){
            let audio=expected.to_str().unwrap().parse::<u64>().unwrap();
            let delay=verified_leader(&ff,&path,source.leader,source.duration,audio).unwrap();
            eprintln!("Opening {:?}, delay {} ms",source.leader,delay);
            assert!(source.duration.abs_diff(audio+delay)<=100);
        }
        fs::write(path.join("timing.txt"),source.timing).unwrap();
    }
    #[test]
    fn end_seek_covers_video_before_audio_only_tail(){
        assert_eq!(tail_window(109,true),359);
        assert_eq!(tail_window(250,true),500);
        assert_eq!(tail_window(109,false),109);
        assert_eq!(tail_window(750,false),800);
        assert!(!verified_tail(&vec![0;57600], &[],109));
        assert!(verified_tail(&vec![0;57600], &vec![2;6*64*36],109));
        assert!(!verified_tail(&vec![0;57600], &vec![16;6*64*36],109));
    }
    #[test]
    fn mixed_clock_uses_local_gop_anchors(){
        let mut points=vec![(0,0),(8000000,7800000)];
        let gops=[(0,0),(1000000,800000),(2500000,2300000),(7900000,7700000)];
        assert!(field_clock(&points,&gops).is_err());
        refine_clock(&mut points,&gops).unwrap();
        assert!(field_clock(&points,&gops).is_ok());
        assert_eq!(points[1],(1000000,800000));
    }
    #[test]
    #[ignore = "Requires an isolated DVD excerpt and saved restoration plan in DISC_MATRIX"]
    fn dvd_settings_matrix() {
        let root=PathBuf::from(std::env::var_os("DISC_MATRIX").unwrap());
        let exe=PathBuf::from(std::env::var_os("DISC_FFMPEG").unwrap());
        let original=read(&root.join("queen.json")).unwrap();
        let source=root.join("short.mpg");
        let out=root.join("queen-matrix");
        fs::create_dir_all(&out).unwrap();
        let mut log=File::create(out.join("checks.jsonl")).unwrap();
        let mut failed=0;
        let mut count=0;
        for wide in [false,true] {
            for h in [1080,2160] {
                for texture in crate::quality::TEXTURES {
                    for rate in crate::quality::RATES {
                        for &hw in if cfg!(windows) || std::env::var_os("DISC_TEST_GPU").is_some(){&[true,false][..]}else{&[false][..]} {
                            let case=format!("{}-{h}-{rate}-{texture}-{}",if wide{"wide"}else{"classic"},if hw{"hw"}else{"cpu"});
                            let dir=out.join(&case);
                            fs::create_dir_all(&dir).unwrap();
                            let q=Quality::parse(rate,texture).unwrap();
                            let mut plan=original.clone();
                            let mut idx=plan["selection"].clone();
                            idx["wide"]=json!(wide);
                            idx["expected_ms"]=json!(1500);
                            idx["start_ms"]=json!([0]);
                            idx["chapter_count"]=json!(1);
                            plan["selection"]=idx.clone();
                            plan["height"]=json!(h);
                            plan["bitrate"]=json!(rate);
                            plan["cleanup"]=json!(texture);
                            plan["target_kbps"]=json!(q.kbps(h,true));
                            let block=if q.cleanup(){2}else{0};
                            plan["deblock_level"]=json!(block);
                            plan["filter"]=json!(build_filter(&plan["settings"],wide,q,h,block).unwrap());
                            fs::write(dir.join("quality.txt"),format!("{rate} {texture} {h}")).unwrap();
                            fs::write(dir.join("selection.json"),idx.to_string()).unwrap();
                            fs::write(dir.join("queen.json"),plan.to_string()).unwrap();
                            fs::copy(root.join("reader.log"),dir.join("reader.log")).unwrap();
                            let bytes=fs::copy(&source,dir.join("feature.mpg")).unwrap();
                            fs::write(dir.join("complete"),bytes.to_string()).unwrap();
                            if hw {std::env::remove_var("DISC_SOFTWARE")}else{std::env::set_var("DISC_SOFTWARE","1")}
                            let result=render(&dir,&exe).and_then(|_|verify(&dir,&exe,&case));
                            let row=match result {
                                Ok(_) => {
                                    let proof=read(&dir.join("verified.json")).unwrap();
                                    json!({"test":case,"ok":true,"frames":proof["frames"],"video_ms":proof["video_ms"],"audio_ms":proof["audio_ms"]})
                                }
                                Err(err)=> {failed+=1;json!({"test":case,"ok":false,"error":err})}
                            };
                            writeln!(log,"{row}").unwrap();
                            count+=1;
                        }
                    }
                }
            }
        }
        std::env::remove_var("DISC_SOFTWARE");
        assert_eq!((count,failed),(if cfg!(windows)||std::env::var_os("DISC_TEST_GPU").is_some(){72}else{36},0));
    }
    #[test]
    fn ntsc_video_and_telecined_film_have_different_clocks() {
        for (pal,pics,fields,rate,ms) in [
            (false,300,600,"30000/1001",10010),
            (false,240,600,"24000/1001",10010),
            (true,250,500,"25",10000)
        ] {
            let (_,fps,unit)=Cadence::from_counts(pal,pics,fields).unwrap().timing();
            assert_eq!(fps,rate);
            assert_eq!((unit*pics as f64).round() as u64,ms);
        }
        assert!(Cadence::from_counts(false,0,0).is_err());
        assert_eq!(Cadence::from_counts(false, 130000, 260001).unwrap(), Cadence::Ntsc);
        assert_eq!(Cadence::from_counts(false, 130000, 324999).unwrap(), Cadence::Film);
        assert!(Cadence::from_counts(false, 300, 599).is_err());
    }
    #[test]
    fn omit_only_a_verified_end_marker(){
        assert!(terminal_mark(9179537,9179537,9179545,9180538,true));
        assert!(!terminal_mark(9179537,9179537,9179545,9180538,false));
        assert!(!terminal_mark(9179537,9179037,9179045,9180538,true));
        assert!(!terminal_mark(9179537,9179537,9179545,9190000,true));
        assert!(!terminal_mark(0,0,0,0,true));
    }
    #[test]
    fn correct_only_verified_field_timing() {
        let anchors=[(0,0),(1000000000,999975000),(2400000000,2399825000)];
        let valid=field_clock(&anchors,&[(500000000,500000000),(1800000000,1799900000)]).unwrap();
        assert!(valid.contains("PTS") && valid.contains("DTS"));
        assert!(field_clock(&anchors,&[(800000000,799800000)]).is_err());
        assert!(field_clock(&[(0,0),(3,1)],&[]).is_err());
        assert!(field_clock(&[(0,0),(0,1)],&[]).is_err());
    }
    #[test]
    fn verify_full_black_dvd_lead_out() {
        let mut last = vec![2u8; 64 * 36 * 15];
        let mut silence = vec![0u8; 48_000];
        assert!(verified_tail(&silence, &last, 583));
        assert!(!verified_tail(&silence, &last[..64 * 36 * 13], 583));
        assert!(!verified_tail(&silence, &last, 751));
        last[0] = 150;
        assert!(!verified_tail(&silence, &last, 583));
        last[0] = 0;
        silence[1100] = 90;
        assert!(!verified_tail(&silence, &last, 583));
    }
    #[test]
    fn short_silent_end_requires_fade_and_quiet_audio() {
        let mut pcm = vec![0u8; 48_000];
        let mut pixels = vec![9u8; 64 * 36 * 4];
        pixels[64 * 36 * 3..].fill(0);
        assert!(silent_fade(&pcm, &pixels));
        pcm[1100] = 100;
        assert!(!silent_fade(&pcm, &pixels));
        pcm[1100] = 0;
        pixels[1..64 * 36].fill(120);
        assert!(!silent_fade(&pcm, &pixels));
        pixels.fill(1);
        *pixels.last_mut().unwrap() = 80;
        assert!(!silent_fade(&pcm, &pixels));
        assert!(!silent_fade(&[], &[]));
        let p = Path::new(".");
        assert_eq!(ending(p, p, 1000, 980,Cadence::Ntsc,true), Ok(false));
        assert!(ending(p, p, 1000, 749,Cadence::Ntsc,true).is_err());
        assert!(ending(p, p, 800, 1000,Cadence::Ntsc,true).is_err());
    }
    #[test]
    fn control_grain_and_4k() {
        let v = json!({"spatial":4,"chroma":4,"temporal":6,"deblock":false,"deband":0.04,"sharpness":0.8,"resampler":"lanczos"});
        let f =
            transform_for(&v, false, Quality::parse("maximum", "grain").unwrap(), 2160).unwrap();
        assert!(
            f.contains("scale=2880:2160")
                && f.contains("pad=3840:2160:480:0")
                && !f.contains("cas=")
        );
        assert!(f.find("deblock").unwrap() < f.find("scale").unwrap());
        assert!(f.contains("hqdn3d=2.6:2.4:3.6:3.6"));
        let f = transform_for(&v, true, Quality::parse("high", "balanced").unwrap(), 1080).unwrap();
        assert!(f.contains("cas=strength=0.12") && !f.contains("pad="));
    }
    #[test]
    fn plan_filter_limits() {
        let mut v = json!({"spatial":1.5,"chroma":1.1,"temporal":2.0,"deblock":true,"deband":0.01,"sharpness":0.3,"resampler":"lanczos"});
        let f = transform(&v, false).unwrap();
        assert!(f.contains("scale=1440:1080") && f.contains("pad=1920:1080:240:0"));
        assert!(!transform(&v, true).unwrap().contains("pad="));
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
}

const PLAN_JSON: &str = r#"{"spatial":2.0,"chroma":2.0,"temporal":3.0,"deblock":true,"deband":0.008,"resampler":"lanczos","sharpness":0.45,"rationale":"Keep grain."}"#;
#[test]
fn planner_reply_reads_plain_json() {
    let v = parse_plan_reply(PLAN_JSON).unwrap();
    assert_eq!(v["resampler"], "lanczos");
    assert!(build_filter(&v, true, Quality::default(), 1080, 1).is_ok());
}
#[test]
fn planner_reply_reads_code_fenced_json() {
    let fence = "\u{60}\u{60}\u{60}";
    let fenced = format!("Here is the plan:\n{fence}json\n{PLAN_JSON}\n{fence}\n");
    let v = parse_plan_reply(&fenced).unwrap();
    assert_eq!(v["spatial"], 2.0);
    assert!(build_filter(&v, true, Quality::default(), 1080, 1).is_ok());
}
#[test]
fn planner_reply_ignores_prose_with_braces_around_json() {
    let prose = format!("Plan {{see below}}: {PLAN_JSON}\nDone. {{note}} Use a 16:9 frame.");
    let v = parse_plan_reply(&prose).unwrap();
    assert_eq!(v["temporal"], 3.0);
    assert!(build_filter(&v, false, Quality::default(), 1080, 1).is_ok());
}
#[test]
fn planner_reply_repairs_trailing_commas() {
    let trailing = PLAN_JSON.trim_end_matches('}').to_string() + r#","extra": [1, 2,],}"#;
    assert!(serde_json::from_str::<V>(&trailing).is_err());
    let v = parse_plan_reply(&trailing).unwrap();
    assert_eq!(v["sharpness"], 0.45);
    assert!(build_filter(&v, true, Quality::default(), 1080, 1).is_ok());
}
#[test]
fn planner_reply_normalises_typographic_quotes() {
    let curly = PLAN_JSON.replace('"', "\u{201c}");
    assert!(serde_json::from_str::<V>(&curly).is_err());
    let v = parse_plan_reply(&curly).unwrap();
    assert_eq!(v["deblock"], true);
}
#[test]
fn planner_reply_rejects_truncated_json_with_neutral_message() {
    let cut = &PLAN_JSON[..PLAN_JSON.len() - 25];
    assert_eq!(parse_plan_reply(cut).unwrap_err(), "Incomplete plan");
    let e = parse_plan_reply(r#"{"spatial": 2, "chroma": }"#).unwrap_err();
    assert_eq!(e, "The configured AI returned an unreadable plan");
    assert!(!e.contains("Queen"));
    assert_eq!(
        parse_plan_reply("no object here").unwrap_err(),
        "Expected a numeric restoration plan"
    );
}
#[test]
fn planner_reply_prefers_plan_object_over_earlier_object() {
    let two = format!("{{\"status\": \"ok\"}}\n{PLAN_JSON}");
    let v = parse_plan_reply(&two).unwrap();
    assert_eq!(v["resampler"], "lanczos");
}
