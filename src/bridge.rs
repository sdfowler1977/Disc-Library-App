use crate::queue::{home, Job};
use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
pub fn watch(root: String, live: Arc<AtomicBool>) -> Receiver<PathBuf> {

    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut seen = HashMap::new();
        let mut first = true;
        loop {
            if !live.load(Ordering::Relaxed) {
                break;
            }
            if let Ok(dir) = fs::read_dir(&root) {
                for e in dir.flatten() {
                    let p = e.path();
                    if !matches!(
                        p.extension()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_lowercase()
                            .as_str(),
                        "mp4" | "m4v" | "mkv" | "mov" | "vob" | "m2ts" | "ts" | "avi" | "wmv"
                    ) {
                        continue;
                    }
                    let Ok(m) = p.symlink_metadata() else {
                        continue;
                    };
                    if !m.file_type().is_file() {
                        continue;
                    }
                    let stamp = (m.len(), m.modified().ok());
                    let entry = seen
                        .entry(p.clone())
                        .or_insert((stamp, Instant::now(), first));
                    if entry.0 != stamp {
                        *entry = (stamp, Instant::now(), false)
                    }
                    if !entry.2
                        && m.len() > 1024
                        && entry.1.elapsed().as_secs() >= 15
                        && {
                            let mut o=fs::File::options();o.read(true);
                            #[cfg(windows)] std::os::windows::fs::OpenOptionsExt::share_mode(&mut o,0);
                            o.open(&p).is_ok_and(|f|{
                                #[cfg(unix)] {f.try_lock().is_ok()}
                                #[cfg(windows)] {let _=f;true}
                            })
                        }
                    {
                        if tx.send(p).is_err() {
                            return;
                        }
                        entry.2 = true;
                    }
                }
                first = false;
            }
            thread::sleep(Duration::from_secs(3))
        }
    });
    rx
}

use crate::{
    disc::{self, R},
    media,
    net::{self, field, number, tool, App, Io},
    queue::Config,
};
use serde_json::{json, Value as V};
use std::path::Path;
#[derive(Default)]
pub struct State {
    pub key: String,
    server: Option<net::Server>,
    shared: Arc<Desktop>,
    bind: String,
    /// Port chosen for the headless server (--serve [port] or the Connections Serve button).
    bind_port: Option<u16>,
}
#[derive(Default)]
struct Desktop {
    jobs: Mutex<Vec<Job>>,
    cfg: Mutex<Option<Config>>,
    tx: Mutex<Option<mpsc::Sender<Job>>>,
    changed: Mutex<Option<Config>>,
}
impl State {
    /// Start the headless server on the given port (None keeps 18767) and return its state and job channel.
    /// Uses the same setup as --serve; dropping the returned state stops the server.
    pub fn start_headless(port: Option<u16>) -> R<(State, mpsc::Receiver<Job>)> {
        let c = Config::load();
        if !c.mcp {
            return Err("Enable MCP in Connections first".into());
        }
        let mut s = State::default();
        s.bind_port = port;
        s.update(&crate::queue::history());
        let (tx, rx) = mpsc::channel();
        let address = s.configure(&c, tx);
        if !address.starts_with("http") {
            return Err(address);
        }
        Ok((s, rx))
    }
    pub fn address(&self) -> String {
        self.bind.split(' ').next().unwrap_or("").to_owned()
    }
    pub fn busy(&self) -> bool {
        self.shared.jobs.lock().unwrap().iter().any(Job::active)
    }
    pub fn update(&self, jobs: &[Job]) {
        *self.shared.jobs.lock().unwrap() = jobs.to_vec()
    }
    pub fn changed(&self) -> Option<Config> {
        self.shared.changed.lock().unwrap().take()
    }
    pub fn configure(&mut self, cfg: &Config, tx: mpsc::Sender<Job>) -> String {
        *self.shared.tx.lock().unwrap() = Some(tx);
        *self.shared.cfg.lock().unwrap() = Some(cfg.clone());
        self.set(cfg.mcp)
    }
    pub fn set(&mut self, on: bool) -> String {
        let cfg = self
            .shared
            .cfg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(Config::load);
        if !on {
            self.server = None;
            self.bind.clear();
            self.key.clear();
            return "Off   /   Enable MCP and apply to start".into();
        }
        let ip = if cfg.share {
            match net::overlay() {
                Some(i) => Some(i),
                None => {
                    self.server = None;
                    return "Tailscale unavailable. Disable remote access and retry.".into();
                }
            }
        } else {
            None
        };
        let host = ip.unwrap_or(std::net::Ipv4Addr::LOCALHOST);
        let port = if cfg!(test) {
            match std::net::TcpListener::bind((host, 0)).and_then(|s|s.local_addr()) {
                Ok(s) => s.port(),
                Err(e) => return format!("MCP unavailable. {e}"),
            }
        } else {
            self.bind_port.unwrap_or(18767)
        };
        let address = format!("http://{host}:{port}/mcp");
        let tag = format!("{address} {}", cfg.advertise);
        if self.server.is_some() && self.bind == tag {
            return address;
        }
        self.server = None;
        if let Err(e) = fs::create_dir_all(home()) {
            return e.to_string();
        }
        match net::secret(&home().join("harness-v2.key")).and_then(|key| {
            self.key = key;
            net::listen(
                self.shared.clone(),
                &self.key,
                port,
                ip,
                cfg.advertise && cfg.share,
            )
        }) {
            Ok(s) => {
                self.server = Some(s);
                self.bind = tag;
                address
            }
            Err(e) => format!("MCP unavailable. {e}"),
        }
    }
}
fn inspect(p: &Path) -> R<V> {
    let i = match media::probe(p) {
        Ok(i)=>i,
        Err(e)=>return crate::queue::source_metadata(p).map_err(|_|e),
    };
    Ok(
        json!({"width":i.size.0,"height":i.size.1,"duration":i.ticks as f64/1e7,"frame_rate":[i.fps.0,i.fps.1],"pixel_aspect":[i.par.0,i.par.1],"video":if i.video==0x34363248{"h264".into()}else{format!("{:08x}",i.video)},"audio":if i.audio==0x1610{"aac".into()}else{format!("{:08x}",i.audio)}}),
    )
}
fn settings(c: &Config) -> V {
    json!({"movie_folder_selected":!c.dest.is_empty(),"height":c.height,"bitrate":c.quality.rate(),"cleanup":c.quality.texture(),"hardware":c.hw,"auto_start":c.auto,"eject":c.eject,"engine":if c.queen{"queen"}else if c.remote{if c.ai=="@paired"{"realesrgan"}else{"exchange"}}else if c.detail{"adaptive"}else{"standard"},"device":c.device,"intake":!c.watch.is_empty(),"tailscale":c.share,"discovery":c.advertise,"worker_paired":home().join("worker.peer").is_file()})
}
fn change(c: &mut Config, x: &V) -> R<()> {
    c.quality = crate::quality::Quality::parse(
        x["bitrate"].as_str().unwrap_or(c.quality.rate()),
        x["cleanup"].as_str().unwrap_or(c.quality.texture()),
    )?;
    if !x["height"].is_null() {
        c.height = match number(x, "height")? {
            0 => 0,
            1080 => 1080,
            2160 => 2160,
            _ => return Err("Height must be 0, 1080 or 2160".into()),
        }
    }
    if let Some(v) = x["hardware"].as_bool() {
        c.hw = v
    }
    if let Some(mode) = x["engine"].as_str() {
        if !matches!(mode, "queen" | "standard" | "adaptive" | "exchange" | "realesrgan") {
            return Err("Unknown processing mode".into());
        }
        c.queen = mode == "queen";
        if c.queen && x["height"].is_null() && c.height == 0 {
            c.height = 1080;
        }
        c.detail = mode == "adaptive";
        c.remote = matches!(mode, "realesrgan" | "exchange");
        if mode == "realesrgan" {
            net::Client::load(&home().join("worker.peer"))?;
            c.ai = "@paired".into()
        }
        if mode == "exchange" && (c.ai.is_empty() || c.ai == "@paired") {
            return Err("Choose an exchange folder in Connections".into());
        }
    }
    if let Some(device) = x["device"].as_str() {
        if !matches!(device, "cpu" | "cuda:0" | "cuda:1") {
            return Err("Choose CPU, CUDA 0 or CUDA 1".into());
        }
        c.device = device.into()
    }
    c.validate()
}
fn drive(x: &V) -> R<disc::Drive> {
    let id = field(x, "drive_id")?;
    disc::drives()
        .into_iter()
        .find(|d| d.root.to_string_lossy() == id && !d.key.is_empty())
        .ok_or("Drive has no recognized movie".into())
}
fn record(j: &Job) -> V {
    json!({"job_id":j.id,"name":j.title(),"phase":j.phase,"paused":j.paused.load(Ordering::Relaxed),"progress":j.pct,"message":j.note,"feature_count":j.options.len(),"feature":j.pick+1,"exchange_job":j.remote_id,"output_available":j.phase=="Saved","recovery_preview":j.recovery_preview().is_some()})
}
impl Desktop {
    fn start(&self, mut job: Job, c: Config, approved: bool) -> R<V> {
        c.validate()?;
        let tx = self
            .tx
            .lock()
            .unwrap()
            .clone()
            .ok_or("Open Disc Library to process movies")?;
        let mut jobs = self.jobs.lock().unwrap();
        if jobs.iter().filter(|j| j.active()).count() >= 24 {
            return Err("Queue full".into());
        }
        if jobs
            .iter()
            .any(|j| j.active() && j.source == job.source && j.ready.as_os_str().is_empty())
        {
            return Err("Source already queued".into());
        }
          job.trigger=if approved {"harness_retry"} else {"harness"};
        job.manual = Arc::new(AtomicBool::new(false));
        job.stop = Arc::new(AtomicBool::new(false));
        job.paused = Arc::new(AtomicBool::new(false));
        job.phase = "Scanning".into();
        job.note = "Requested through MCP".into();
        let result = record(&job);
        jobs.retain(|j| j.id != job.id);
        jobs.insert(0, job.clone());
        tx.send(job.clone()).s()?;
        job.spawn(tx, c, approved);
        Ok(result)
    }
}
impl App for Desktop {
    fn name(&self) -> &str {
        "disc-library"
    }
    fn root(&self) -> PathBuf {
        home().join("mcp")
    }
    fn queue(&self) -> V {
        let jobs = self.jobs.lock().unwrap();
        V::Array(jobs.iter().map(|j| {
            let mut value = record(j);
            value["needs_review"] = json!(j.needs_review(&jobs));
            if let Some(done) = j.resolved_menu(&jobs) { value["resolved_by"] = json!(done.id); }
            value
        }).collect())
    }
    fn tools(&self) -> Vec<V> {
        vec![tool("movie_queue","Read totals and IDs of pending exchange jobs.",""),
 tool("list_drives","List optical drives and recognized movie labels.",""),
 tool("scan_disc","Read DVD program chains or Blu-ray playlists. Features are numbered from one.","drive_id"),
 tool("start_conversion","Give exactly one upload_id or drive_id. Optional 1-based feature for known disc layouts. Height 0, 1080 or 2160. Saves only inside the user's chosen movie folder.","upload_id? drive_id? title? feature?:n height?:n engine?:standard|adaptive|queen|realesrgan|exchange bitrate?:normal|high|maximum cleanup?:off|balanced|grain device?:cpu|cuda:0|cuda:1 hardware?:b"),
 tool("request_upscale","Render a finalized upload via the paired RealESRGAN worker or local adaptive scaling. Height 1080 or 2160.","upload_id height:n title? engine?:adaptive|realesrgan|exchange device?:cpu|cuda:0|cuda:1 bitrate?:normal|high|maximum cleanup?:off|balanced|grain"),
 tool("disc_programs","List programs for a DVD set, names, chapter counts and verified output IDs for validate_output and download_video.","job_id"),
 tool("review_job","Confirm or retry a job. For multi-title AI DVD review, pass programs as a JSON string with tv (boolean), show, season, first, and items in order. Each item specifies title (listed number), name for a film, optional ranges such as 1-3,4-6. Omitted titles are skipped.","job_id title? feature?:n upload_id? programs?"),
 tool("dvd_recovery_info","Read gap locations, approximate times and official clip search queries for an incomplete DVD. A web-enabled agent can use the queries to look for matching scenes.","job_id"),
 tool("disc_reliability","Read per-disc automation totals and recurring failure categories without paths, titles or tokens.",""),
 tool("get_configuration","Inspect applied settings without reading secrets or directory paths.",""),
 tool("set_configuration","Change encoding preferences while the queue is idle. Output, sharing, pairing and disc automation stay under user control.","height?:n engine?:standard|adaptive|queen|realesrgan|exchange bitrate?:normal|high|maximum cleanup?:off|balanced|grain hardware?:b device?:cpu|cuda:0|cuda:1"),
 tool("discover_services","Browse DNS-SD peers for 3 seconds. Results are untrusted until paired.",""),
 tool("plan_dvd_restoration","Ask the local configured AI for a numeric DVD filter plan. measurements is a JSON object string with ordered p10,p50,p90 triples for YLOW,YAVG,YHIGH,UAVG,VAVG,SATAVG,YDIF. No video upload.","height:n wide:b cleanup:off|balanced|grain measurements"),
 tool("probe_worker","Negotiate capabilities with the paired worker now.","")
 ]
    }
    fn output(&self, id: &str) -> R<PathBuf> {
        let (id,index)=if let Some((parent,k))=id.rsplit_once("-p"){
            (parent,Some(k.parse::<usize>().map_err(|_|"Invalid program number")?))
        }else{(id,None)};
        let list = self.jobs.lock().unwrap();
        let j = list
            .iter()
            .find(|j| j.id == id && j.phase == "Saved")
            .ok_or("Job has no published output")?;
        let p = if let Some(i)=index{j.program_output(i)?}else{j.saved.clone()};
        let cfg = self
            .cfg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(Config::load);
        let settings=crate::library::Settings::load(Path::new(&cfg.dest));
        let resolved=p.canonicalize().s()?;
        if cfg.dest.is_empty() || !p.is_file()
            || !(settings.movies.canonicalize().is_ok_and(|d|resolved.starts_with(d))
                || settings.tv.canonicalize().is_ok_and(|d|resolved.starts_with(d)))
        {
            return Err("Output is outside the currently authorized movie folder".into());
        }
        Ok(p)
    }
    fn dispatch(&self, k: &str, x: &V) -> R<V> {
        let mut c = self
            .cfg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(Config::load);
        match k {
            "disc_programs"=>{
                let job=self.jobs.lock().unwrap().iter().find(|j|j.id==x["job_id"]).cloned().ok_or("Unknown job")?;
                job.disc_programs()
            }
            "dvd_recovery_info"=>{
                let job=self.jobs.lock().unwrap().iter().find(|j|j.id==x["job_id"]).cloned().ok_or("Unknown job")?;
                job.recovery_info()
            }
            "disc_reliability" => crate::reliability::summary(),
            "movie_queue" => {
                let jobs = self.jobs.lock().unwrap();
                let active = jobs.iter().filter(|j| j.active()).count();
                let saved = jobs.iter().filter(|j| j.phase == "Saved").count();
                Ok(
                    json!({"summary":format!("Active {active}, saved {saved}"),"active":active,"saved":saved,"pending":jobs.iter().filter(|j|j.phase=="Waiting"&&!j.remote_id.is_empty()).map(|j|&j.remote_id).collect::<Vec<_>>()}),
                )
            }
            "list_drives" => Ok(
                json!({"drives":disc::drives().into_iter().map(|d|json!({"drive_id":d.root,"kind":d.kind,"title":crate::queue::lookup(&d.label)})).collect::<Vec<_>>()}),
            ),
            "scan_disc" => {
                let d = drive(x)?;
                let list = disc::scan(&d.root)?;
                Ok(
                    json!({"title":crate::queue::lookup(&d.label),"review":disc::review(&list),"features":list.iter().enumerate().map(|(n,t)|json!({"number":n+1,"label":t.label,"seconds":t.secs,"bytes":t.len(),"manual":t.manual,"aspect":t.edition.as_ref().map(|e|e.aspect())})).collect::<Vec<_>>()}),
                )
            }
            "get_configuration" => {
                let mut v = settings(&c);
                v["settings_locked"] = json!(self.jobs.lock().unwrap().iter().any(Job::active));
                Ok(v)
            }
            "set_configuration" => {
                let jobs = self.jobs.lock().unwrap();
                if jobs.iter().any(Job::active) {
                    return Err("Settings unlock when all jobs finish or stop.".into());
                }
                let mut guard = self.cfg.lock().unwrap();
                let mut c = guard.clone().ok_or("No settings")?;
                change(&mut c, x)?;
                crate::queue::save(&home().join("settings"), &c.data())?;
                *guard = Some(c.clone());
                *self.changed.lock().unwrap() = Some(c.clone());
                Ok(settings(&c))
            }
            "discover_services" => net::discover(),
            "plan_dvd_restoration" => crate::planner::local_plan(x),
            "probe_worker" => net::Client::load(&home().join("worker.peer"))?.negotiate(),
            "list_upscalers" => Ok(
                json!({"local":["standard","adaptive"],"dvd_only":["queen"],"paired":home().join("worker.peer").is_file(),"exchange_configured":!c.ai.is_empty()&&c.ai!="@paired","check_availability":"probe_worker"}),
            ),
            "get_movie_info" => inspect(&net::input(&self.root(), field(x, "upload_id")?)?),
            "validate_output" => inspect(&self.output(field(x, "job_id")?)?),
            "pause_job" | "resume_job" | "cancel_job" => {
                let jobs = self.jobs.lock().unwrap();
                let j = jobs
                    .iter()
                    .find(|j| j.id == x["job_id"] && j.active())
                    .ok_or("No active job with this ID")?;
                j.control(k=="cancel_job",k=="pause_job")?;
                Ok(record(j))
            }
            "start_conversion" | "request_upscale" | "review_job" => {
                let mut x = x.clone();
                if k == "request_upscale" {
                    if x["engine"].is_null() {
                        x["engine"] = json!("realesrgan")
                    }
                    if x["height"] == 0 {
                        return Err("Select HD or 4K".into());
                    }
                }
                change(&mut c, &x)?;
                let mut j = if k == "review_job" {
                    self.jobs
                        .lock()
                        .unwrap()
                        .iter()
                        .find(|j| j.id == x["job_id"] && !j.active() && j.phase != "Saved")
                        .cloned()
                        .ok_or("Choose a review job")?
                } else if !x["drive_id"].is_null() && x["upload_id"].is_null() {
                    let d = drive(&x)?;
                    Job::new(d.root.clone(), Some(d))
                } else if x["drive_id"].is_null() {
                    let mut j = Job::new(net::input(&self.root(), field(&x, "upload_id")?)?, None);
                    j.name.clear();
                    j.label = "Uploaded video".into();
                    j
                } else {
                    return Err("Provide only one source".into());
                };
                if k == "review_job" && x["upload_id"].is_string() {
                    j.source = net::input(&self.root(), field(&x, "upload_id")?)?;
                    j.ready.clear();
                    j.drive = None;
                    j.options.clear();
                    j.pick = 0
                }
                if let Some(title) = x["title"].as_str() {
                    j.name = disc::clean(title);
                    if j.name.is_empty() {
                        return Err("Invalid title".into());
                    }
                }
                if let Some(feature) = x["feature"].as_u64() {
                    j.pick = feature.checked_sub(1).ok_or("First feature is 1")? as usize
                }
                let approved = !j.name.is_empty() && (k == "review_job" || !x["feature"].is_null());
                if c.queen && j.drive.as_ref().is_some_and(|d|d.kind=="DVD") && !x["feature"].is_null()
                {
                    return Err(
                        "The AI DVD mode follows Play on a mounted DVD. Omit the feature override.".into(),
                    );
                }
                if k=="review_job" && j.batch_file().is_file(){
                    if !c.queen||j.drive.is_none(){return Err("DVD sets require the AI DVD mode and the original drive.".into())}
                    if let Some(spec)=x["programs"].as_str(){j.review_programs(spec,&c)?}
                    else if j.pending_batch().is_some(){return Err("Use disc_programs first. Include programs when reviewing this disc.".into())}
                }
                self.start(j, c, approved)
            }
            _ => Err("Unknown action".into()),
        }
    }
}

pub fn headless(port: Option<u64>) -> R<()> {
    let (s, rx) = State::start_headless(port.map(|p| p as u16))?;
    let mut queue = crate::queue::history();
    println!("{}", s.address());
    let mut sync=Instant::now();
    loop {
        if sync.elapsed()>=Duration::from_secs(2){
            sync=Instant::now();
            if crate::queue::sync_saved(&mut queue){s.update(&queue)}
        }
        if let Ok(j) = rx.recv_timeout(Duration::from_millis(100)) {
            if let Some(previous) = queue.iter_mut().find(|x| x.id == j.id) {
                *previous = j
            } else {
                queue.insert(0, j)
            }
            s.update(&queue)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Needs dedicated DISC_LIBRARY_DATA for settings"]
    fn settings_grid() {
        assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
        fs::create_dir_all(home()).unwrap();
        let mut base=Config::load();
        base.dest=home().join("Movies").display().to_string();
        base.ai=home().join("Exchange").display().to_string();
        base.watch=home().join("Inbox").display().to_string();
        let mut count=0;
        for engine in ["standard","adaptive","queen","exchange"] {
            for height in [0,1080,2160] {
                for bitrate in crate::quality::RATES {
                    for cleanup in crate::quality::TEXTURES {
                        for hardware in [true,false] {
                            for device in ["cpu","cuda:0","cuda:1"] {
                                let mut c=base.clone();
                                let args=json!({ "engine":engine, "height":height, "bitrate":bitrate,
                                    "cleanup":cleanup, "hardware":hardware, "device":device });
                                let result=change(&mut c,&args);
                                if height==0 && matches!(engine,"queen"|"exchange"){
                                    assert!(result.is_err());
                                    continue;
                                }
                                result.unwrap();
                                for (key,value) in args.as_object().unwrap(){
                                    assert_eq!(&settings(&c)[key], value);
                                }
                                count+=1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(count,540);
        for mask in 0..32 {
            let mut c=base.clone();
            c.auto=mask&1!=0;
            c.eject=mask&2!=0;
            c.mcp=mask&4!=0;
            c.share=mask&8!=0;
            c.advertise=mask&16!=0;
            crate::queue::save(&home().join("settings"), &c.data()).unwrap();
            assert_eq!(Config::load(),c);
        }
        crate::queue::save(&home().join("settings"),"").unwrap();
        for x in [json!({"height":720}),json!({"device":"gpu"}),json!({"engine":"other"}),
                  json!({"bitrate":"ultra"}),json!({"cleanup":"ultra"})] {
            assert!(change(&mut base.clone(),&x).is_err());
        }
        let d=Desktop::default();
        *d.cfg.lock().unwrap()=Some(base.clone());
        for phase in ["Queued","Scanning","Selecting","DVD menu","Reading","Recovering","Converting","Verifying","Saving","Sending","Checking","Waiting"] {
            *d.jobs.lock().unwrap()=vec![Job{phase:phase.into(),..Default::default()}];
            assert!(d.dispatch("set_configuration",&json!({"height":2160})).is_err());
            assert_eq!(d.cfg.lock().unwrap().as_ref(),Some(&base));
        }
    }
}
