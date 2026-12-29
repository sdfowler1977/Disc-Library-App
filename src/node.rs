#[allow(dead_code)]
mod disc_optical;
pub use disc_library::overrides;
#[allow(dead_code)]
mod aacs;
pub use disc_library::pgs_subtitles;
#[allow(dead_code)]
mod bdmv_reader;
#[allow(dead_code)]
mod disc;
#[allow(dead_code)]
mod restoration;
use restoration::Quality;
mod accelerator;
mod detail;
mod frame_bench;
#[allow(dead_code)]
mod mp4_mux;
mod sr_engine;
#[allow(dead_code)]
mod temporal_vsr;
#[allow(dead_code)]
mod vsr_engine;
// sr_engine's recurrent dispatch resolves the scheduler, budget and kernel
// modules at this root; the worker itself does not call them.
#[allow(dead_code)]
mod accel_kernels;
#[allow(dead_code)]
mod grain_dither;
#[allow(dead_code)]
mod memory_budget;
#[allow(dead_code)]
mod npu_scheduler;
use disc_library::denoise_grain;
#[cfg(windows)]
#[allow(dead_code)]
mod hw_encoder_tuning;
#[allow(dead_code)]
mod media_pipeline;
#[allow(dead_code)]
mod upscale_rust;
#[cfg(windows)]
use restoration as quality;
mod net;
use net::{field, number, tool, uid, App, Io, R};
use serde_json::{json, Value as V};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering::Relaxed},
        Arc, Mutex,
    },
    thread,
    time::Duration,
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

/// Read what an uploaded movie holds.
///
/// The container and the elementary stream headers are read directly, so no
/// external program is started and no format is refused by name. Every
/// container the library holds is recognised, the older ones included.
fn probe(p: &Path) -> R<V> {
    let i = crate::media_pipeline::probe(p)?;
    if i.video == 0 {
        return Err("No video".into());
    }
    if i.audio == 0 {
        return Err("No audio".into());
    }
    let duration = i.ticks as f64 / 1e7;
    if !duration.is_finite() || duration <= 0. || duration > 86400. {
        return Err("Invalid duration".into());
    }
    let mut x = i.par.0 as u64;
    let mut y = i.par.1 as u64;
    let (mut a, mut b) = (x, y);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    x /= a.max(1);
    y /= a.max(1);
    let video = crate::media_pipeline::source::codec_name(i.video);
    let audio = crate::media_pipeline::source::codec_name(i.audio);
    if video.is_empty() || audio.is_empty() {
        return Err("Unsupported source format".into());
    }
    Ok(
        json!({"width":i.size.0,"height":i.size.1,"video":video,"audio":audio,"duration":duration,
            "frame_rate":format!("{}/{}",i.fps.0,i.fps.1),"aspect":format!("{x}:{y}")}),
    )
}
fn worker_devices() -> Vec<V> {
    accelerator::devices()
        .into_iter()
        .filter(|d| d["available"] == true)
        .collect()
}

static LANES: Mutex<BTreeMap<String, Arc<Mutex<()>>>> = Mutex::new(BTreeMap::new());
fn process(task: &Task, input: &Path, dir: &Path, params: &V, weights: &Path) -> R<()> {
    let mode = field(params, "engine")?;
    let quality = quality_request(params)?;
    let device = field(params, "device")?;
    // This thread handles one job. Its tile workers inherit the same device
    // without changing another job's settings or the process-wide defaults.
    disc_os_ffi::compute::JOB_DEVICE.set(Some(device.to_owned()));
    let lane = LANES
        .lock()
        .map_err(|_| "worker device lock unavailable")?
        .entry(device.to_owned())
        .or_default()
        .clone();
    let _permit = loop {
        task.check()?;
        if let Ok(g) = lane.try_lock() {
            break g;
        }
        thread::sleep(Duration::from_millis(250))
    };
    let info = crate::media_pipeline::probe(input)?;
    let w = info.size.0;
    let h = info.size.1;
    let ow = number(params, "width")? as u32;
    let oh = number(params, "height")? as u32;
    let neural = mode == "realesrgan";
    if w * h > if neural { 2304000 } else { 9000000 } {
        return Err("Input exceeds this engine's memory limit".into());
    }
    let rate = f64::from(info.fps.0) / f64::from(info.fps.1.max(1));
    if !(1.0..=120.0).contains(&rate) {
        return Err("Unsupported frame rate".into());
    }
    let duration = info.ticks as f64 / 1e7;
    let dest = dir.join("pending.mp4");

    // The strength of the deblocker is measured on the source itself, so the
    // clean-up matches the picture it is applied to.
    let block = if quality.cleanup() && w >= 320 && h >= 240 {
        task.check()?;
        crate::media_pipeline::calibrate_block(input)?
    } else {
        0
    };
    let cleanup = quality.cleanup_for(1.25, 1.1, 1.8, 0.007, block, 0.12, true);

    // The neural engine raises the picture before it is encoded. The engine
    // takes the configured AI backend first, the built-in weights next and
    // the software baseline last, so the picture is raised either way.
    let mut model: Option<upscale_rust::Engine> = None;
    let mut model_plan: Option<upscale_rust::Plan> = None;
    let mut raise = |rgb: &[u8], sw: usize, sh: usize, tw: usize, th: usize| -> R<Vec<u8>> {
        // The plan follows the picture that was decoded, because a picture
        // that was cropped is not the size that was probed.
        let plan = upscale_rust::Plan::validate(sw as u64, sh as u64, tw as u64, th as u64)?;
        if model_plan != Some(plan) {
            let ex = load_node_extra();
            model = Some(upscale_rust::Engine::open(
                &overrides::resolve_upscale_ai_backend(&ex).value,
                Some(weights),
                plan,
                overrides::resolve_upscale_denoise(&ex).value,
                overrides::resolve_upscale_sharpen(&ex).value,
            )?);
            model_plan = Some(plan);
        }
        match model.as_mut() {
            Some(model) => model.upscale_frame(rgb),
            None => Ok(rgb.to_vec()),
        }
    };
    let mut progress = |fraction: f32| -> R<()> {
        task.check()?;
        task.update("Converting", (fraction as f64 * 0.98).min(0.98), mode);
        Ok(())
    };
    let parallel_pool = if neural {
        let ex = load_node_extra();
        let mode_cfg = overrides::resolve_upscale_mode(&ex).value;
        upscale_rust::ParallelNeuralPool::try_open_with_mode(
            &overrides::resolve_upscale_ai_backend(&ex).value,
            Some(weights),
            overrides::resolve_upscale_denoise(&ex).value,
            overrides::resolve_upscale_sharpen(&ex).value,
            &mode_cfg,
        )?
    } else {
        None
    };
    let mut request = crate::media_pipeline::EncodeRequest {
        source: input,
        output: &dest,
        height: 0,
        bitrate_kbps: quality.kbps(oh as u32, false),
        tags: crate::media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup,
        deinterlace: Some(crate::media_pipeline::deinterlace::Parity::Auto),
        resampler: quality.kernel(),
        frame_rate: Some((info.fps.0.max(1), info.fps.1.max(1))),
        target: Some((ow, oh)),
        detail: mode == "adaptive" && !quality.cleanup(),
        grain: None,
        audio_stream: None,
        audio_out: None,
        pad: None,
        neural: if neural { Some(&mut raise) } else { None },
        reframe: None,
        progress: &mut progress,
    };
    task.update("Converting", 0., mode);
    match parallel_pool.as_ref() {
        Some(pool) => crate::media_pipeline::transcode_with_neural_pool(&mut request, pool)?,
        None => crate::media_pipeline::transcode(&mut request)?,
    };
    task.check()?;
    task.update("Verifying", 0.995, mode);
    let out = probe(&dest)?;
    if out["width"] != ow
        || out["height"] != oh
        || out["audio"] != crate::media_pipeline::source::codec_name(info.audio)
        || out["video"] != "h264"
        || (out["duration"].as_f64().unwrap_or(0.) - duration).abs() > 1.0
    {
        return Err("Result failed validation".into());
    }
    // The whole picture is decoded again, so a file that holds only a part of
    // the film is refused.
    let pictures = crate::media_pipeline::video_track::count_decoded_frames(&dest)?;
    if pictures == 0 || ((pictures as f64 / rate) - duration).abs() > 1.0 {
        return Err("Output picture count mismatch".into());
    }
    task.check()?;
    let _ = mp4_mux::probe_mp4(&dest)?;
    fs::rename(dest, dir.join("result.mp4")).s()
}
fn quality_request(x: &V) -> R<Quality> {
    let value = |k: &str, d: &'static str| match x.get(k) {
        None => Ok(d),
        Some(v) => v.as_str().ok_or("Expected a quality name"),
    };
    Quality::parse(value("bitrate", "normal")?, value("cleanup", "off")?)
}
#[test]
fn worker_quality_options() {
    for b in restoration::RATES {
        for c in restoration::TEXTURES {
            let q = quality_request(&json!({"bitrate":b,"cleanup":c})).unwrap();
            assert_eq!((q.rate(), q.texture()), (b, c));
        }
    }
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
        let quality = quality_request(x)?;
        if !matches!(mode, "standard" | "adaptive" | "realesrgan") {
            return Err("Unknown engine".into());
        }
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
        if !worker_devices().iter().any(|d| d["id"] == device) {
            return Err("Requested worker device unavailable".into());
        }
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
        let mut tools = vec![
 tool("accelerator.probe","Inspect the worker picture accelerator and measured execution.",""),
 tool("request_upscale","Start a verified MP4 render. Width and height are even pixel counts. Choose adaptive or standard on CPU. Choose an available worker device for neural scaling.","upload_id width:n height:n engine device? bitrate?:normal|high|maximum cleanup?:off|balanced|grain"),
 tool("start_conversion","Convert an uploaded movie to H.264/AAC using the requested dimensions.","upload_id width:n height:n bitrate?:normal|high|maximum cleanup?:off|balanced|grain"),
 tool("get_configuration","Inspect processing limits and available engines.",""),
 tool("discover_services","Browse local DNS-SD for three seconds. Pair a trusted endpoint explicitly.","")
 ];
        for item in &mut tools {
            if let Some(field) = item["inputSchema"]["properties"].get_mut("device") {
                field["enum"] = V::Array(
                    worker_devices()
                        .into_iter()
                        .map(|d| d["id"].clone())
                        .collect(),
                );
                item["inputSchema"]["properties"]["engine"]["enum"] =
                    json!(["standard", "adaptive", "realesrgan"]);
            }
        }
        tools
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
            "accelerator.probe" => frame_bench::rpc(k, x),
            "get_movie_info" => probe(&net::input(&self.root, field(x, "upload_id")?)?),
            "validate_output" => probe(&self.output(field(x, "job_id")?)?),
            "list_upscalers" | "get_configuration" => {
                let neural = self.neural() || ai_backend_configured();
                let devices = worker_devices();
                let optional: Vec<_> = devices
                    .iter()
                    .filter(|d| d["backend"] != "cpu")
                    .map(|d| &d["id"])
                    .collect();
                Ok(
                    json!({"engines":if neural {vec!["standard","adaptive","realesrgan"]}else{vec!["standard","adaptive"]},"bitrate":restoration::RATES,"cleanup":restoration::TEXTURES,"full_decode":true,"max_width":3840,"max_height":2160,"device_default":"cpu","devices":devices,"optional_devices":optional,"gpu_status":"See verified worker devices","neural_input_pixel_limit":2304000,"ai_backend":ai_backend_configured()}),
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
#[ignore = "Use an isolated directory and an actual movie sample"]
fn worker_roundtrip() {
    let root = PathBuf::from(env::var_os("DISC_NODE_HOME").unwrap());
    fs::create_dir_all(root.join("jobs")).unwrap();
    let node = Node {
        root: root.clone(),
        tasks: Mutex::new(BTreeMap::new()),
        weights: root.join("missing"),
    };
    let key = net::secret(&root.join("node.key")).unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let _server = net::listen(Arc::new(node), &key, port, None, false).unwrap();
    let peer = root.join("local.peer");
    fs::write(&peer, format!("127.0.0.1:{port}\n{key}\n")).unwrap();
    let c = net::Client::load(&peer).unwrap();
    let sample = PathBuf::from(env::var_os("DISC_LIBRARY_SAMPLE").unwrap());
    let stop = AtomicBool::new(false);
    for mode in ["standard", "adaptive"] {
        let out = root.join(format!("{mode}.mp4"));
        c.render(
            &sample,
            &out,
            (640, 360),
            mode,
            "cpu",
            Some(("high", "balanced")),
            |_, _, _| Ok(()),
            &stop,
            &stop,
        )
        .unwrap();
        let info = probe(&out).unwrap();
        assert_eq!(info["width"], 640);
        assert_eq!(info["height"], 360);
        assert_eq!(info["audio"], "aac");
        assert_eq!(info["video"], "h264");
    }
}
fn main() -> R<()> {
    overrides::apply_env_aliases();
    let args: Vec<_> = env::args().collect();
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "--accel-probe" | "--accel-bench"))
    {
        println!("{}", frame_bench::cli(&args)?);
        return Ok(());
    }
    frame_bench::configure_and_strip(&args)?;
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
    let bundled = env::current_exe()
        .s()?
        .with_file_name("general.safetensors");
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
    let ip = if ip_str.is_empty() {
        None
    } else {
        Some(ip_str.parse().s()?)
    };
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
        assert_eq!(
            overrides::engines_alias_value(&lines, "DISC_FFMPEG").map(|(_, v)| v),
            Some("C:\\neutral\\enc.exe".to_string())
        );
        assert_eq!(
            overrides::engines_alias_value(&lines, "DISC_VLC").map(|(_, v)| v),
            Some("C:\\neutral\\reader.exe".to_string())
        );
        assert_eq!(
            overrides::engines_alias_value(&lines, "DISC_FFPROBE").map(|(_, v)| v),
            Some("C:\\neutral\\probe.exe".to_string())
        );
        // Legacy-only files keep working.
        let legacy: Vec<String> = vec!["DISC_FFMPEG=C:\\legacy\\enc.exe".into()];
        assert_eq!(
            overrides::engines_alias_value(&legacy, "DISC_FFMPEG"),
            Some(("DISC_FFMPEG", "C:\\legacy\\enc.exe".to_string()))
        );
    }
}
