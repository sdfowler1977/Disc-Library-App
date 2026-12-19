#[allow(dead_code)] mod disc_optical;
#[allow(dead_code)] mod overrides;
#[allow(dead_code)] mod disc;
#[allow(dead_code)] mod bdmv_reader;
#[allow(dead_code)] mod restoration;
use restoration::Quality;
mod detail;
#[allow(dead_code)] mod mp4_mux;
mod sr_engine;
#[allow(dead_code)] mod upscale_rust;
#[cfg(windows)] #[allow(dead_code)] mod media;
#[cfg(windows)] #[allow(dead_code)] mod hw_encoder_tuning;
#[cfg(windows)] use restoration as quality;
mod net;
use net::{field, number, tool, uid, App, Io, R};
use serde_json::{json, Value as V};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering::Relaxed},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
#[derive(Clone, Default)]
struct Task {
    state: Arc<Mutex<V>>,
    pause: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
}
impl Task {
    fn update(&self, phase: &str, progress: f64, note: &str) {
        let mut s = self.state.lock().unwrap();
        s["phase"] = json!(phase);
        s["progress"] = json!(progress.clamp(0., 1.));
        s["message"] = json!(note)
    }
    fn check(&self) -> R<()> {
        while self.pause.load(Relaxed) && !self.stop.load(Relaxed) {
            thread::sleep(Duration::from_millis(100))
        }
        if self.stop.load(Relaxed) {
            Err("Cancelled".into())
        } else {
            Ok(())
        }
    }
}
struct Node {
    root: PathBuf,
    tasks: Mutex<BTreeMap<String, Task>>,
    weights: PathBuf,
}
fn load_node_extra() -> overrides::ExtraSettings {
    let mut ex = overrides::ExtraSettings::default();
    if let Ok(s) = fs::read_to_string(overrides::default_data_dir().join("settings")) {
        ex.load_from_lines(s.lines().skip(16));
    }
    ex
}
/// True when the user configured an AI backend command for upscaling.
fn ai_backend_configured() -> bool {
    !overrides::resolve_upscale_ai_backend(&load_node_extra())
        .value
        .trim()
        .is_empty()
}
fn engine(key:&str,default:&str)->PathBuf {
    let ex = load_node_extra();
    let r = overrides::resolve_engine(key, &ex);
    if !r.value.is_empty() {
        let p = PathBuf::from(&r.value);
        if p.is_absolute() { return p; }
    }
    if let Ok(exe)=env::current_exe(){
        if let Ok(data)=fs::read_to_string(exe.with_file_name("DVD engines.txt")){
            let lines: Vec<String> = data.lines().map(str::to_owned).collect();
            if let Some(p)=overrides::engines_alias_value(&lines, key).map(|(_, v)|PathBuf::from(v)).filter(|p|p.is_absolute()){return p}
        }
        if cfg!(windows) {return exe.with_file_name(format!("{default}.exe"))}
    }
    PathBuf::from("/usr/bin").join(default)
}
fn codec(path:&Path)->Command{
    #[cfg(windows)] {
        use std::os::windows::process::CommandExt;
        let mut cmd=Command::new(path);
        cmd.creation_flags(0x08000000);
        cmd
    }
    #[cfg(not(windows))] { Command::new(path) }
}
fn probe(p: &Path) -> R<V> {
    let tool=engine("DISC_FFPROBE","ffprobe");
    #[cfg(windows)]
    if !tool.is_file(){
        let i=media::probe(p)?;
        let duration=i.ticks as f64/1e7;
        if duration<=0. || duration>86400. || i.fps.1==0{return Err("Invalid media clock".into())}
        let mut x=i.size.0 as u64*i.par.0 as u64;
        let mut y=i.size.1 as u64*i.par.1 as u64;
        let (mut a,mut b)=(x,y);
        while b!=0{(a,b)=(b,a%b)}
        x/=a.max(1);y/=a.max(1);
        return Ok(json!({"width":i.size.0,"height":i.size.1,"duration":duration,
            "frame_rate":format!("{}/{}",i.fps.0,i.fps.1),"aspect":format!("{x}:{y}"),
            "video":if i.video==0x34363248{"h264".to_owned()}else{format!("{:08x}",i.video)},
            "audio":if i.audio==0x1610{"aac".to_owned()}else{format!("{:04x}",i.audio)}}))
    }
    let r = codec(&tool)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-format_whitelist",
            "mov,matroska,webm,mpeg,mpegts,avi,asf",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
        ])
        .arg(p)
        .output()
        .s()?;
    if !r.status.success() {
        return Err("Cannot probe uploaded movie".into());
    }
    let v: V = serde_json::from_slice(&r.stdout).s()?;
    let streams = v["streams"].as_array().ok_or("Missing streams")?;
    let find = |k: &str| streams.iter().find(|v| v["codec_type"] == k);
    let video = find("video").ok_or("No video")?;
    let audio = find("audio").ok_or("No audio")?;
    let dur = field(&v["format"], "duration")?.parse::<f64>().s()?;
    if !dur.is_finite() || dur <= 0. || dur > 86400. {
        return Err("Invalid duration".into());
    }
    Ok(
        json!({"width":video["width"],"height":video["height"],"video":video["codec_name"],"audio":audio["codec_name"],"duration":dur,"frame_rate":video["avg_frame_rate"],"aspect":video["display_aspect_ratio"]}),
    )
}
struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
static LANES: [Mutex<()>; 3] = [Mutex::new(()), Mutex::new(()), Mutex::new(())];
fn process(
    task: &Task,
    input: &Path,
    dir: &Path,
    params: &V,
    weights: &Path,
) -> R<()> {
    let mode = field(params, "engine")?;
    let quality=quality_request(params)?;
    let device = field(params, "device")?;
    let lane = match device {
        "cuda:0" => 1,
        "cuda:1" => 2,
        _ => 0,
    };
    let _permit = loop {
        task.check()?;
        if let Ok(g) = LANES[lane].try_lock() {
            break g;
        }
        thread::sleep(Duration::from_millis(250))
    };
    let ffmpeg=engine("DISC_FFMPEG","ffmpeg");
    if !ffmpeg.is_file(){return Err("Configure DISC_FFMPEG on the worker".into())}
    let i = probe(input)?;
    let w = number(&i, "width")?;
    let h = number(&i, "height")?;
    let ow = number(params, "width")?;
    let oh = number(params, "height")?;
    let neural = mode == "realesrgan";
    if w * h > if neural { 2304000 } else { 9000000 } {
        return Err("Input exceeds this engine's memory limit".into());
    }
    let fps = field(&i, "frame_rate")?;
    let (n, d) = fps.split_once('/').ok_or("Frame rate")?;
    let rate = n.parse::<f64>().s()? / d.parse::<f64>().s()?;
    if !(1.0..=120.0).contains(&rate) {
        return Err("Unsupported frame rate".into());
    }
    let duration = i["duration"].as_f64().unwrap();
    let dest = dir.join("pending.mp4");
    let mut log = fs::File::create_new(dir.join("engine.log")).s()?;
    let pix = if neural { "rgb24" } else { "yuv420p" };
    let mut vf = format!("fps={fps}");
    if quality.cleanup() {
        let block=if w>=320 && h>=240 {restoration::calibrate(&ffmpeg,input,24)?}else{0};
        task.check()?;
        vf=format!("bwdif=mode=send_frame:parity=auto:deint=interlaced,{}{vf}",quality.prefilter(1.25,1.1,1.8,0.007,block));
    }
    if !neural{
        let kernel=if quality.cleanup(){quality.kernel()}else{"lanczos"};
        vf+=&format!(",scale={ow}:{oh}:flags={kernel},setsar=1");
        if mode=="adaptive" && quality.cleanup() && !quality.grain(){vf+=",cas=strength=0.12:planes=1";}
    }
    let mut dec = codec(&ffmpeg);
    dec.arg("-xerror");
    dec.args([
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "3",
        "-filter_threads",
        "3",
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        "mov,matroska,webm,mpeg,mpegts,avi,asf",
        "-i",
    ])
    .arg(input)
    .args([
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        &vf,
        "-threads",
        "2",
        "-pix_fmt",
        pix,
        "-f",
        "rawvideo",
        "pipe:1",
    ]);
    let mut decoder = Process(
        dec.stdin(Stdio::null())
            .stderr(log.try_clone().s()?)
            .stdout(Stdio::piped())
            .spawn()
            .s()?,
    );
    let mut sr = if neural {
        let ex = load_node_extra();
        let plan = upscale_rust::Plan::validate(w, h, ow, oh)?;
        let engine = upscale_rust::Engine::open(
            &overrides::resolve_upscale_ai_backend(&ex).value,
            Some(weights),
            plan,
            overrides::resolve_upscale_denoise(&ex).value,
            overrides::resolve_upscale_sharpen(&ex).value,
        )?;
        let _ = writeln!(log, "{}", engine.describe());
        Some(engine)
    } else {
        None
    };
    let mut frame_in = decoder.0.stdout.take().unwrap();
    let mut enc = codec(&ffmpeg);
    enc.args([
        "-nostdin",
        "-loglevel",
        "error",
        "-filter_threads",
        "3",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix,
        "-s",
        &format!("{ow}x{oh}"),
        "-r",
        fps,
        "-i",
        "pipe:0",
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        "mov,matroska,webm,mpeg,mpegts,avi,asf",
        "-i",
    ])
    .arg(input)
    .args(["-map", "0:v:0", "-map", "1:a:0", "-pix_fmt", "yuv420p"]);
    if params.get("bitrate").is_some(){
        quality.apply_encoder(&mut enc,restoration::Encoder::Cpu,oh as u32,false);
    }else{enc.args(["-c:v","libx264","-preset","fast","-crf","17"]);}
    enc.args([
        "-threads",
        "4",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-n",
    ])
    .arg(&dest);
    let mut encoder = Process(
        enc.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(log)
            .spawn()
            .s()?,
    );
    let mut pipe = encoder.0.stdin.take().unwrap();
    let mut buf = vec![0u8; if neural { (w * h * 3) as usize } else { (ow * oh * 3 / 2) as usize }];
    let mut f = detail::Filter::default();
    let mut count = 0usize;
    let mut last = Instant::now();
    task.update("Converting", 0., mode);
    loop {
        task.check()?;
        let n = frame_in.read(&mut buf).s()?;
        if n == 0 {
            break;
        }
        frame_in.read_exact(&mut buf[n..]).s()?;
        if let Some(sr) = sr.as_mut() {
            let upscaled = sr.upscale_frame(&buf)?;
            pipe.write_all(&upscaled).s()?;
        } else {
            if mode == "adaptive" && !quality.cleanup() {
                f.process(&mut buf, ow as usize, oh as usize)?
            }
            pipe.write_all(&buf).s()?;
        }
        count += 1;
        if last.elapsed().as_millis() > 200 {
            task.update("Converting", count as f64 / (duration * rate), mode);
            last = Instant::now()
        }
    }
    drop(pipe);
    drop(frame_in);
    if !decoder.0.wait().s()?.success() || !encoder.0.wait().s()?.success() || count == 0 {
        return Err("Check the job's engine.log. Video pipeline failed.".into());
    }
    task.check()?;
    task.update("Verifying", 0.995, mode);
    let out = probe(&dest)?;
    if out["width"] != ow
        || out["height"] != oh
        || out["audio"] != "aac"
        || out["video"] != "h264"
        || (out["duration"].as_f64().unwrap_or(0.) - duration).abs() > 1.0
        || ((count as f64 / rate) - duration).abs() > 1.0
    {
        return Err("Result failed validation".into());
    }
    let progress=dir.join("decode.txt");
    let mut check=Process(codec(&ffmpeg)
        .args(["-nostdin","-v","error","-xerror","-threads","3","-progress"]).arg(&progress)
        .arg("-i").arg(&dest).args(["-map","0:v:0","-map","0:a:0","-fps_mode","passthrough","-f","null","-"])
        .stderr(fs::OpenOptions::new().append(true).open(dir.join("engine.log")).s()?).spawn().s()?);
    loop{task.check()?;if let Some(exit)=check.0.try_wait().s()?{
        if !exit.success(){return Err("Full movie decode failed".into())}break
    }thread::sleep(Duration::from_millis(150))}
    let log=fs::read_to_string(&progress).s()?;
    if !log.trim_end().ends_with("progress=end") || log.lines().rev().find_map(|l|l.strip_prefix("frame=")?.trim().parse::<u64>().ok())!=Some(count as u64){
        return Err("Output picture count mismatch".into())
    }
    task.check()?;
    let _ = mp4_mux::probe_mp4(&dest)?;
    fs::rename(dest, dir.join("result.mp4")).s()
}
fn quality_request(x:&V)->R<Quality>{
    let value=|k:&str,d:&'static str|match x.get(k){None=>Ok(d),Some(v)=>v.as_str().ok_or("Expected a quality name")};
    Quality::parse(value("bitrate","normal")?,value("cleanup","off")?)
}
#[test] fn worker_quality_options(){
    for b in restoration::RATES{for c in restoration::TEXTURES{
        let q=quality_request(&json!({"bitrate":b,"cleanup":c})).unwrap();
        assert_eq!((q.rate(),q.texture()),(b,c));
    }}
    assert!(quality_request(&json!({"cleanup":false})).is_err());
    assert!(quality_request(&json!({"bitrate":"invalid"})).is_err());
}
impl Node {
    fn neural(&self) -> bool {
        self.weights.is_file()
    }
    fn begin(&self, x: &V) -> R<V> {
        let input = net::input(&self.root, field(x, "upload_id")?)?;
        let mode = field(x, "engine")?;
        let quality=quality_request(x)?;
        if !matches!(mode,"standard"|"adaptive"|"realesrgan"){return Err("Unknown engine".into())}
        if mode == "realesrgan" && !self.neural() && !ai_backend_configured() {
            return Err(
                "Install general.safetensors beside disc-node or configure an AI backend".into(),
            );
        }
        for k in ["width", "height"] {
            let v = number(x, k)?;
            if v < 16 || v % 2 != 0 || v > if k == "width" { 3840 } else { 2160 } {
                return Err(format!("Invalid {k}"));
            }
        }
        let device = x["device"].as_str().unwrap_or("cpu");
        if !matches!(device,"cpu"|"cuda:0"|"cuda:1"){return Err("Unknown device".into())}
        if mode != "realesrgan" && device != "cpu" {
            return Err("Choose CPU for non-neural scaling".into());
        }
        let id = net::random();
        let dir = self.root.join("jobs").join(&id);
        fs::create_dir_all(&dir).s()?;
        let job = Task::default();
        let mut params = x.clone();
        params["device"] = json!(device);
        let initial = json!({"job_id":id,"phase":"Queued","progress":0.0,"engine":mode,"device":device,"bitrate":if x.get("bitrate").is_some(){quality.rate()}else{"crf17"},"cleanup":quality.texture(),"upload_id":x["upload_id"],"timestamp":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis()as u64});
        *job.state.lock().unwrap() = initial.clone();
        let mut tasks = self.tasks.lock().unwrap();
        if tasks
            .values()
            .filter(|t| {
                matches!(
                    t.state.lock().unwrap()["phase"].as_str(),
                    Some("Queued" | "Converting" | "Verifying")
                )
            })
            .count()
            >= 32
        {
            return Err("Queue full".into());
        }
        fs::write(dir.join("status"), initial.to_string()).s()?;
        tasks.insert(id, job.clone());
        drop(tasks);
        let weights = self.weights.clone();
        thread::spawn(move || {
            let res = process(&job, &input, &dir, &params, &weights);
            match res {
                Ok(()) => job.update("Saved", 1., "Verified MP4"),
                Err(e) => job.update(
                    if job.stop.load(Relaxed) {
                        "Stopped"
                    } else {
                        "Attention"
                    },
                    0.,
                    &e,
                ),
            }
            let _ = fs::write(dir.join("status"), job.state.lock().unwrap().to_string());
        });
        Ok(initial)
    }
}
impl App for Node {
    fn name(&self) -> &str {
        "disc-node"
    }
    fn root(&self) -> PathBuf {
        self.root.clone()
    }
    fn queue(&self) -> V {
        let mut list: Vec<_> = self
            .tasks
            .lock()
            .unwrap()
            .values()
            .map(|j| {
                let mut x = j.state.lock().unwrap().clone();
                x["paused"] = json!(j.pause.load(Relaxed));
                x
            })
            .collect();
        list.sort_by_key(|x| std::cmp::Reverse(x["timestamp"].as_u64().unwrap_or(0)));
        V::Array(list)
    }
    fn tools(&self) -> Vec<V> {
        vec![
 tool("request_upscale","Start a verified MP4 render. Width and height are even pixel counts. Choose adaptive or standard on CPU. RealESRGAN supports CPU and configured CUDA slots.","upload_id width:n height:n engine:standard|adaptive|realesrgan device?:cpu|cuda:0|cuda:1 bitrate?:normal|high|maximum cleanup?:off|balanced|grain"),
 tool("start_conversion","Convert an uploaded movie to H.264/AAC using the requested dimensions.","upload_id width:n height:n bitrate?:normal|high|maximum cleanup?:off|balanced|grain"),
 tool("get_configuration","Inspect processing limits and available engines.",""),
 tool("discover_services","Browse local DNS-SD for three seconds. Pair a trusted endpoint explicitly.","")
 ]
    }
    fn output(&self, id: &str) -> R<PathBuf> {
        let p = self.root.join("jobs").join(uid(id)?).join("result.mp4");
        if !p.is_file() {
            return Err("No verified output".into());
        }
        Ok(p)
    }
    fn dispatch(&self, k: &str, x: &V) -> R<V> {
        match k {
            "get_movie_info" => probe(&net::input(&self.root, field(x, "upload_id")?)?),
            "validate_output" => probe(&self.output(field(x, "job_id")?)?),
            "list_upscalers" | "get_configuration" => {
                let neural = self.neural() || ai_backend_configured();
                Ok(
                    json!({"engines":if neural {vec!["standard","adaptive","realesrgan"]}else{vec!["standard","adaptive"]},"bitrate":restoration::RATES,"cleanup":restoration::TEXTURES,"full_decode":true,"max_width":3840,"max_height":2160,"device_default":"cpu","optional_devices":["cuda:0","cuda:1"],"gpu_status":"Only accessed for explicitly requested GPU jobs","neural_input_pixel_limit":2304000,"ai_backend":ai_backend_configured()}),
                )
            }
            "request_upscale" => self.begin(x),
            "start_conversion" => {
                let mut q = x.clone();
                q["engine"] = json!("standard");
                self.begin(&q)
            }
            "discover_services" => net::discover(),
            "pause_job" | "resume_job" | "cancel_job" => {
                let jobs = self.tasks.lock().unwrap();
                let j = jobs.get(field(x, "job_id")?).ok_or("Unknown job")?;
                if !matches!(
                    j.state.lock().unwrap()["phase"].as_str(),
                    Some("Queued" | "Converting" | "Verifying")
                ) {
                    return Err("Job already ended".into());
                }
                j.pause.store(k == "pause_job", Relaxed);
                if k == "cancel_job" {
                    j.stop.store(true, Relaxed)
                }
                Ok(json!({"accepted":true}))
            }
            _ => Err("Unsupported operation".into()),
        }
    }
}
#[test]
#[ignore="Use an isolated directory and an actual movie sample"]
fn worker_roundtrip(){
    let root=PathBuf::from(env::var_os("DISC_NODE_HOME").unwrap());
    fs::create_dir_all(root.join("jobs")).unwrap();
    let node=Node{root:root.clone(),tasks:Mutex::new(BTreeMap::new()),weights:root.join("missing")};
    let key=net::secret(&root.join("node.key")).unwrap();
    let port=std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let _server=net::listen(Arc::new(node),&key,port,None,false).unwrap();
    let peer=root.join("local.peer");
    fs::write(&peer,format!("127.0.0.1:{port}\n{key}\n")).unwrap();
    let c=net::Client::load(&peer).unwrap();
    let sample=PathBuf::from(env::var_os("DISC_LIBRARY_SAMPLE").unwrap());
    let stop=AtomicBool::new(false);
    for mode in ["standard","adaptive"]{
        let out=root.join(format!("{mode}.mp4"));
        c.render(&sample,&out,(640,360),mode,"cpu",Some(("high","balanced")),|_,_,_|Ok(()),&stop,&stop).unwrap();
        let info=probe(&out).unwrap();
        assert_eq!(info["width"],640);
        assert_eq!(info["height"],360);
        assert_eq!(info["audio"],"aac");
        assert_eq!(info["video"],"h264");
    }
}
fn main() -> R<()> {
    overrides::apply_env_aliases();
    let extra = load_node_extra();
    let root = PathBuf::from(overrides::resolve_node_home(&extra).value);
    fs::create_dir_all(root.join("jobs")).s()?;
    let k = net::secret(&root.join("node.key"))?;
    let mut tasks = BTreeMap::new();
    for dir in fs::read_dir(root.join("jobs")).s()?.flatten() {
        if let Ok(mut x) =
            serde_json::from_slice::<V>(&fs::read(dir.path().join("status")).unwrap_or_default())
        {
            if !matches!(x["phase"].as_str(), Some("Saved" | "Stopped" | "Attention")) {
                x["phase"] = json!("Stopped");
                x["message"] = json!("Worker restarted. Submit the retained upload again.")
            }
            let j = Task::default();
            let id = field(&x, "job_id")?.to_string();
            *j.state.lock().unwrap() = x;
            tasks.insert(id, j);
        }
    }
    let bundled = env::current_exe().s()?.with_file_name("general.safetensors");
    let node = Node {
        root,
        tasks: Mutex::new(tasks),
        weights: {
            let w = overrides::resolve_node_weights(&extra);
            if matches!(w.source, overrides::OverrideSource::Default) && bundled.is_file() {
                bundled
            } else {
                PathBuf::from(w.value)
            }
        },
    };
    let ip_str = overrides::resolve_node_ip(&extra).value;
    let ip = if ip_str.is_empty() { None } else { Some(ip_str.parse().s()?) };
    let _server = net::listen(
        Arc::new(node),
        &k,
        18768,
        ip,
        overrides::resolve_node_advertise(&extra).value,
    )?;
    println!("Disc node listening on loopback and {ip:?}");
    loop {
        thread::park()
    }
}

#[cfg(test)]
mod node_alias_tests {
    use super::*;

    #[test]
    fn engines_txt_with_only_neutral_keys_resolves_in_node_fallback() {
        let lines: Vec<String> = "DISC_VIDEO_ENGINE=C:\\neutral\\enc.exe\nDISC_PLAYBACK_ENGINE=C:\\neutral\\reader.exe\nDISC_MEDIA_PROBE=C:\\neutral\\probe.exe\n"
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(overrides::engines_alias_value(&lines, "DISC_FFMPEG").map(|(_, v)| v), Some("C:\\neutral\\enc.exe".to_string()));
        assert_eq!(overrides::engines_alias_value(&lines, "DISC_VLC").map(|(_, v)| v), Some("C:\\neutral\\reader.exe".to_string()));
        assert_eq!(overrides::engines_alias_value(&lines, "DISC_FFPROBE").map(|(_, v)| v), Some("C:\\neutral\\probe.exe".to_string()));
        // Legacy-only files keep working.
        let legacy: Vec<String> = vec!["DISC_FFMPEG=C:\\legacy\\enc.exe".into()];
        assert_eq!(overrides::engines_alias_value(&legacy, "DISC_FFMPEG"), Some(("DISC_FFMPEG", "C:\\legacy\\enc.exe".to_string())));
    }
}
