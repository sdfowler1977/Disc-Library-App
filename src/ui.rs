mod design {
    include!(concat!(env!("OUT_DIR"), "/design.rs"));
}
use crate::{bridge, disc::*, media, native::*, paint::*, queue::*};
use std::{
    collections::HashSet,
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};
#[derive(PartialEq, Clone, Copy)]
enum Page {
    Library, Batch, Main,
    Details,
    Connections,
    Quality,
    Preview,
    Capture,
    Settings,
    Operations,
}
#[derive(Default)]
struct Hit {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    action: String,
}
type Video = Receiver<Result<(Vec<u32>, (u32, u32), i64), String>>;
struct App {
    lib:Librarian,
    win: H,
    cfg: Config,
    edit: Config,
    drives: Vec<Drive>,
    di: usize,
    seen: HashSet<String>,
    jobs: Vec<Job>,
    last_sync: Instant,
    menu_next: bool,
    rx: Receiver<Job>,
    tx: Sender<Job>,
    page: Page,
    tab: usize,
    offset: usize,
    selected: String,
    title: String,
    all: bool,
    hover: (i32, i32),
    hits: Vec<Hit>,
    focus: usize,
    status: String,
    stream: Option<Video>,
    viewport: crate::dazzle_viewport::ViewportBridge,
    /// The crop a peer proposed for the picture on the surface.
    crop: Option<Receiver<crate::smart_crop::CaptureBounds>>,
    paused: bool,
    ms: i64,
    prev_error: String,
    /// Levels of the audio decoded for the current preview.
    preview_audio: std::sync::Arc<media::PreviewAudio>,
    watch_live: Arc<AtomicBool>,
    inbox: Option<Receiver<PathBuf>>,
    mcp: bridge::State,
    network: String,
    peer_status: String,
    notice_tx: Sender<String>,
    notice_rx: Receiver<String>,
    search: String,
    capture: Option<crate::capture::ActiveCapture>,
    cap_sources: Vec<crate::capture::CaptureSource>,
    cap_idx: usize,
    cap_title: String,
    cap_is_tv: bool,
    cap_mode: crate::capture::CaptureMode,
    /// Which capture-workspace text field keyboard input routes to. Empty edits the capture
    /// title; "scene"/"layers"/"stream"/"card" edit the matching Advanced capture setting;
    /// "region" edits the monitor picker's manual capture region.
    cap_editing: String,
    /// The displays the monitor picker enumerated, each with the physical facts the capture
    /// resolves against.
    cap_displays: Vec<crate::capture_select::DisplayRecord>,
    /// The windows the monitor picker enumerated, each with the display that carries it.
    cap_windows: Vec<crate::capture_select::WindowRecord>,
    /// Which display the monitor picker carries, by enumeration index.
    cap_picks: Vec<bool>,
    /// The index of the window the monitor picker points at, when a window is chosen.
    cap_win_idx: Option<usize>,
    /// The manual capture region the monitor picker draws, as x,y,w,h in physical pixels.
    cap_region_text: String,
    /// The region the assistant proposed for the chosen source, as scope-relative x,y,w,h text.
    cap_ai_text: String,
    /// Validated declaration bound from `dazzle_monitor_picker::validate()`.
    cap_picker_decl: Option<crate::dazzle_monitor_picker::Declaration>,
    /// Live monitor picker widget state (`focus`, `crop`, `assist`).
    cap_picker: crate::dazzle_monitor_picker::PickerState,
    /// Whether DPI-aware physical-pixel framing is enabled in the Capture tab.
    cap_dpi_framing: bool,
    /// Capture region mode (`Manual` or `Ai`) in the Capture tab.
    cap_region_mode: crate::capture_select::RegionMode,
    /// Current display list page index so >= 6 displays paginate cleanly without overlap.
    cap_display_page: usize,
    /// Current capture source list page index for `cap_src:i` pagination.
    cap_src_page: usize,
    accelerator_editing: Option<(&'static str, String)>,
    adv_open: bool,
    accel_probe_started: HashSet<String>,
    /// Headless server started by the Connections Advanced Serve button, with its job channel.
    serve: Option<(bridge::State, Receiver<Job>)>,
    operation: OperationPanel,
}
impl App {
    fn new(win: H) -> Self {
        let cfg = Config::load();
        let (tx, rx) = mpsc::channel();
        let (notice_tx, notice_rx) = mpsc::channel();
        let cap_displays = crate::capture_select::list_displays();
        let cap_picks = vec![false; cap_displays.len()];
        let cap_windows = crate::capture_select::list_windows();
        let cap_picker_decl = crate::dazzle_monitor_picker::validate().ok();
        let mut a = Self {
            lib:Default::default(),
            win,
            edit: cfg.clone(),
            cfg,
            drives: vec![],
            di: 0,
            seen: Default::default(),
            jobs: history(),
            last_sync: Instant::now(),
            menu_next: false,
            rx,
            tx,
            page: Page::Main,
            tab: 0,
            offset: 0,
            selected: String::new(),
            title: String::new(),
            all: false,
            hover: (-1, -1),
            hits: vec![],
            focus: usize::MAX,
            status: "Select a movie folder to get started.".into(),
            stream: None,
            viewport: crate::dazzle_viewport::ViewportBridge::new(),
            crop: None,
            paused: false,
            ms: 0,
            prev_error: String::new(),
            preview_audio: Default::default(),
            watch_live: Arc::new(AtomicBool::new(true)),
            inbox: None,
            mcp: Default::default(),
            network: String::new(),
            notice_tx,
            notice_rx,
            peer_status: crate::net::Client::load(&home().join("worker.peer"))
                .map(|p| {
                    format!(
                        "Paired with {}   /   Test link to check availability.",
                        p.addr
                    )
                })
                .unwrap_or_else(|_| "Choose a paired worker or a shared exchange folder.".into()),
            search: String::new(),
            capture: None,
            cap_sources: crate::capture::list_sources(),
            cap_idx: 0,
            cap_title: "Stream Capture".into(),
            cap_is_tv: false,
            cap_mode: crate::capture::CaptureMode::Window,
            cap_editing: String::new(),
            cap_displays,
            cap_windows,
            cap_picks,
            cap_win_idx: None,
            cap_region_text: String::new(),
            cap_ai_text: String::new(),
            cap_picker_decl,
            cap_picker: crate::dazzle_monitor_picker::PickerState::default(),
            cap_dpi_framing: true,
            cap_region_mode: crate::capture_select::RegionMode::Manual,
            cap_display_page: 0,
            cap_src_page: 0,
            accelerator_editing: None,
            adv_open: false,
            accel_probe_started: HashSet::new(),
            serve: None,
            operation: OperationPanel::default(),
        };
        if !a.cfg.dest.is_empty() {
            a.status = "Settings loaded. Ready for a movie.".into()
        }
        a.load_cap_selection();
        a.mcp.update(&a.jobs);
        a.connect();
        a
    }
    fn connect(&mut self) {
        if self.search != self.cfg.watch {
            self.watch_live.store(false, Ordering::Relaxed);
            self.watch_live = Arc::new(AtomicBool::new(true));
            self.search = self.cfg.watch.clone();
            self.inbox = if self.search.is_empty() {
                None
            } else {
                Some(bridge::watch(self.search.clone(), self.watch_live.clone()))
            }
        }
        self.network = self.mcp.configure(&self.cfg, self.tx.clone());
    }
    fn add(&mut self, p: PathBuf, d: Option<Drive>) {
        self.add_from(p,d,"button")
    }
    fn add_from(&mut self,p:PathBuf,d:Option<Drive>,trigger:&'static str) {
        if self.cfg.validate().is_err() || self.cfg != self.edit {
            self.status = "Apply Settings and choose a movie folder first.".into();
            return;
        }
        if self
            .jobs
            .iter()
            .any(|j| j.source == p && j.active() && j.ready.as_os_str().is_empty())
        {
            self.status = "That source is already in the queue.".into();
            return;
        }
        // Reinserting the same DVD should continue its previous automatic
        // job instead of leaving another failed entry in the review list.
        if self.cfg.queen && !self.menu_next && !d.as_ref().is_some_and(crate::queue::sound_pending) {
            if let Some(disc) = d.as_ref().filter(|v| v.kind == "DVD" && !v.key.is_empty()) {
                if let Some(i) = self.jobs.iter().position(|j| j.drive.as_ref() == Some(disc)
                    && (matches!(j.phase.as_str(), "Attention" | "Needs selection" | "Stopped" | "Bonus disc") || j.phase=="Review"&&j.batch_file().is_file()) && j.ready.as_os_str().is_empty()
                    && (!j.name.is_empty() || j.batch_file().is_file()) && j.source == p) {
                    let mut job = self.jobs.remove(i);
                    job.trigger=trigger;
                    job.stop = Arc::new(AtomicBool::new(false));
                    job.paused = Arc::new(AtomicBool::new(false));
                    job.manual = Arc::new(AtomicBool::new(false));
                    job.phase = "Scanning".into();
                    job.note = "Checking previous DVD progress".into();
                    job.pct = 0.;
                    job.clone().spawn(self.tx.clone(), self.cfg.clone(), true);
                    self.jobs.insert(0, job);
                    self.mcp.update(&self.jobs);
                    self.tab = 0;
                    self.offset = 0;
                    return;
                }
            }
        }
        let mut job = Job::new(p, d);
        job.trigger=trigger;
        if self.menu_next && self.cfg.queen && job.drive.as_ref().is_some_and(|d|d.kind=="DVD") {
            job.manual.store(true,Ordering::Relaxed);
            self.menu_next=false;
        }
        job.clone().spawn(self.tx.clone(), self.cfg.clone(), false);
        self.jobs.insert(0, job);
        self.mcp.update(&self.jobs);
        self.status = "Checking feature, title and movie folder…".into();
        self.tab = 0;
        self.offset = 0;
    }
    fn menu_job(&self,d:&Drive)->Option<usize>{
        self.jobs.iter().position(|j|j.active() && j.drive.as_ref()==Some(d))
    }
    fn can_take_over(j:&Job)->bool{
        if j.external {return false;}
        matches!(j.phase.as_str(),"Queued"|"Scanning") ||
        (j.phase=="Selecting" && (j.note.starts_with("Opening DVD menu") ||
            j.note.starts_with("Checking main feature and Play") || j.note.starts_with("Reopening DVD")))
    }
    fn open_dvd_menu(&mut self, details:bool)->R<()>{
        if !self.cfg.queen || self.cfg!=self.edit {
            return Err("Choose the AI DVD mode and apply your settings to use the DVD menu.".into());
        }
        self.cfg.validate()?;
        let d=if details {
            let j=&self.jobs[self.index().ok_or("Select a job")?];
            let d=j.drive.clone().ok_or("Select a DVD job")?;
            if !self.drives.contains(&d){return Err("Insert the original DVD and select DVD menu.".into());}
            Some(d)
        }else{self.drive().cloned()};
        if let Some(d)=d.filter(|d|d.kind=="DVD"){
            if let Some(i)=self.menu_job(&d){
                let j=&self.jobs[i];
                if Self::can_take_over(j) {
                    j.manual.store(true,Ordering::Relaxed);
                    self.status="Opening DVD menu controls…".into();
                    self.close();
                    return Ok(());
                }
                if details {return Err("This title has already started. Stop the job before changing titles.".into());}
            }else{
                self.seen.insert(d.root.display().to_string()+&d.key);
                if details {
                    let i=self.index().ok_or("Select a job")?;
                    let name=clean(&self.title);
                    if name.is_empty(){return Err("Enter a movie name first.".into());}
                    let j=&mut self.jobs[i];
                    if j.active() || j.phase=="Saved" {return Err("Choose a stopped DVD job.".into());}
                    j.name=name;
                    j.stop=Arc::new(AtomicBool::new(false));
                    j.paused=Arc::new(AtomicBool::new(false));
                    j.manual=Arc::new(AtomicBool::new(true));
                    j.trigger="menu";
                    j.phase="Scanning".into();
                    j.clone().spawn(self.tx.clone(),self.cfg.clone(),true);
                    self.mcp.update(&self.jobs);
                    self.tab=0;self.offset=0;
                }else{
                    self.menu_next=true;
                    self.add(d.root.clone(),Some(d));
                }
                self.close();
                return Ok(());
            }
        }
        self.menu_next=!self.menu_next;
        self.status=if self.menu_next {"The next DVD will open its menu for you."}else{"Automatic Play selection restored."}.into();
        Ok(())
    }
    fn index(&self) -> Option<usize> {
        self.jobs.iter().position(|j| j.id == self.selected)
    }
    fn drive(&self) -> Option<&Drive> {
        self.drives.get(self.di)
    }
    fn poll(&mut self) -> bool {
        let mut change = self.poll_library();
        if let Ok(m) = self.notice_rx.try_recv() {
            self.peer_status = m;
            change = true
        }
        if let Some(c) = self.mcp.changed() {
            self.cfg = c.clone();
            self.edit = c;
            self.status = "Encoding preferences updated by paired harness.".into();
            change = true
        }
        while let Ok(j) = self.rx.try_recv() {
            if let Some(old) = self.jobs.iter_mut().find(|x| x.id == j.id) {
                if old.phase != j.phase {
                    self.status = format!("{}    /    {}    •    {}", j.title(), j.phase, j.note)
                }
                *old = j;
                change = true
            } else {
                self.jobs.insert(0, j);
                change = true
            }
        }
        if self.last_sync.elapsed() >= Duration::from_secs(2) {
            self.last_sync=Instant::now();
            if sync_saved(&mut self.jobs){
                if let Some(i)=self.index().filter(|&i|self.jobs[i].phase=="Saved" || self.jobs[i].external){
                    self.title=self.jobs[i].title();
                }
                self.status=if let Some(j)=self.jobs.iter().find(|j|j.external) {
                    format!("{}    /    {}    •    {}",j.title(),j.phase,j.note)
                }else{"Background job updated. The queue has been refreshed.".into()};
                change=true;
            }
        }
        if self.lib.waiting.is_none() && self.cfg.auto && self.edit == self.cfg && self.cfg.validate().is_ok() {
            for d in self.drives.clone() {
                if self.jobs.iter().any(|j| j.active() && j.source==d.root && j.ready.as_os_str().is_empty()) {
                    // Keep a replacement disc eligible after the previous job releases the drive.
                    continue;
                }
                if !d.key.is_empty()
                    && self
                        .seen
                        .insert((d.root.display().to_string() + &d.key).to_owned())
                {
                    if !crate::queue::sound_pending(&d) && self.jobs.iter().any(|j|j.phase=="Saved"
                        && j.drive.as_ref().is_some_and(|disc|disc.key==d.key)
                        && j.completed_here(&Shelves::load(std::path::Path::new(&self.cfg.dest)))) {
                        self.status = "This disc is already saved in your movie folder.".into();
                        crate::reliability::drive(&d,"already_saved");
                        change=true;
                        continue;
                    }
                    self.add_from(d.root.clone(), Some(d),"auto");
                    change = true
                }
            }
        }
        if self.cfg == self.edit && self.cfg.validate().is_ok() {
            if let Some(Ok(p)) = self.inbox.as_ref().map(|r| r.try_recv()) {
                let candidates: Vec<_> = self
                    .jobs
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| j.phase == "Needs file")
                    .map(|(i, _)| i)
                    .collect();
                if candidates.len() == 1 {
                    self.pair(candidates[0], p)
                } else {
                    self.add(p, None)
                }
                change = true
            }
        }
        if change {
            self.mcp.update(&self.jobs)
        }
        if self.page == Page::Preview && !self.paused {
            if let Some(rx) = &self.stream {
                match rx.try_recv() {
                    Ok(Ok((buf, size, ms))) => {
                        self.viewport.publish_program(
                            buf,
                            crate::preview_viewport::Size::new(size.0, size.1),
                            ms,
                        );
                        self.ms = ms;
                        change = true
                    }
                    Ok(Err(e)) => {
                        self.prev_error = e;
                        self.stream = None;
                        change = true
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        self.stream = None;
                        change = true
                    }
                    _ => {}
                }
            }
        }
        // A peer that tightened the crop of the picture hands its proposal
        // here, and the bridge applies it when it only tightens the
        // measurement.
        if let Some(rx) = &self.crop {
            while let Ok(proposal) = rx.try_recv() {
                self.viewport.refine_crop(&proposal);
                change = true;
            }
        }
        change
    }
    fn pair(&mut self, i: usize, p: PathBuf) {
        let job = &mut self.jobs[i];
        if job.active() || job.phase == "Saved" {
            return;
        }
        job.source = p;
        job.drive = None;
        job.ready = PathBuf::new();
        job.options.clear();
        job.pick = 0;
        job.stop = Arc::new(AtomicBool::new(false));
        job.phase = "Scanning".into();
        job.note = "Checking the paired recording".into();
        job.clone().spawn(self.tx.clone(), self.cfg.clone(), false);
        self.mcp.update(&self.jobs);
        self.tab = 0;
        self.page = Page::Main
    }
    fn preview(&mut self) {
        let path = if self.operation.previewing {
            let Some(path) = self.operation.preview.clone() else {return};
            path
        } else {
            let Some(i) = self.index() else {return};
            self.jobs[i].playable()
        };
        self.prev_error.clear();
        self.viewport.clear();
        self.paused = false;
        self.ms = 0;
        // The picture carries the colour of the source it was made with and
        // the surface shows the range it can reach, so the preview measures
        // the tone map it needs before the first picture arrives.
        self.viewport.configure_preview(&path, Self::display_targets());
        let (tx, rx) = mpsc::sync_channel(1);
        self.stream = Some(rx);
        // The framing is measured on the picture itself, so the guide is
        // there with no peer configured at all. A peer may tighten it, and
        // the answer is asked for away from the surface, so the surface
        // never waits for a peer.
        let (crop_tx, crop_rx) = mpsc::channel();
        self.crop = Some(crop_rx);
        self.page = Page::Preview;
        let stats = std::sync::Arc::new(media::PreviewAudio::default());
        self.preview_audio = stats.clone();
        let audio_path = path.clone();
        thread::spawn(move || {
            if let Err(e) = media::preview_audio(&audio_path, &stats) {
                eprintln!("Preview audio: {e}");
            }
        });
        thread::spawn(move || {
            let mut prev = 0;
            let mut last = Instant::now();
            let mut asked = false;
            let result = media::preview(&path, |p, size, ms| {
                let target = Duration::from_millis((ms - prev).clamp(0, 150) as u64);
                thread::sleep(target.saturating_sub(last.elapsed()));
                prev = ms;
                if !asked {
                    asked = true;
                    let luma = crate::dazzle_viewport::luma_plane(&p);
                    let sender = crop_tx.clone();
                    thread::spawn(move || {
                        let proposal = crate::smart_crop::Frame::new(size.0, size.1, &luma)
                            .ok()
                            .map(|frame| {
                                crate::smart_crop::frame(&frame, &crate::smart_crop::Settings::default())
                            });
                        if let Some(proposal) = proposal {
                            if proposal.source == crate::autopilot::DecisionSource::Refined {
                                let _ = sender.send(proposal.proposal.content);
                            }
                        }
                    });
                }
                let ok = tx.send(Ok((p, size, ms))).is_ok();
                last = Instant::now();
                ok
            });
            if let Err(e) = result {
                let _ = tx.send(Err(e));
            }
        });
    }
    /// The displays the desktop is made of.
    ///
    /// The bounds a monitor reports are logical on a desktop that scales,
    /// so the density travels with them and the picture is placed with the
    /// size it has on that display.
    fn display_targets() -> Vec<crate::dazzle_viewport::DisplayTarget> {
        use disc_os_ffi::capture_devices as cd;
        cd::enumerate_monitors()
            .into_iter()
            .map(|monitor| crate::dazzle_viewport::DisplayTarget {
                index: monitor.index,
                bounds: crate::smart_crop::CaptureBounds {
                    x: monitor.bounds.x,
                    y: monitor.bounds.y,
                    width: monitor.bounds.width,
                    height: monitor.bounds.height,
                },
                scale_percent: monitor.scale_percent,
                physical_bounds: crate::native::display_bounds_are_physical(),
            })
            .collect()
    }
    fn at(&self) -> Option<usize> {
        let (a, b) = self.hover;
        self.hits
            .iter()
            .position(|r| a >= r.x && a < r.x + r.w && b >= r.y && b < r.y + r.h)
    }
    fn locked(&self, key: &str) -> bool {
        if key.starts_with("lib:")&&key!="lib:open"&&(self.lib.waiting.is_some()||self.lib.queen.is_some()){return true}
        let setting = matches!(key, "lib:group"|"lib:tv"|"lib:review"|"lib:apply"|"lib:undo"|"lib:import"| "dest" | "auto" | "eject" | "hw" | "setup" | "apply" | "reset"
            | "quality" | "quality_reset" | "quality_done" | "watch" | "unwatch" | "ai" | "unai"
            | "mcp" | "share" | "announce" | "usepeer" | "loadpeer" | "rekey" | "cpu" | "cuda:0" | "cuda:1"
            | "capautorec" | "aifx" | "cap_camfx" | "cap_micfx")
            || ["size", "mode", "rate", "texture", "tune", "capmode", "capedit", "accel:", "grain:", "tile:", "halo:", "budget:"]
                .iter()
                .any(|s| key.starts_with(s));
        setting && self.jobs.iter().any(Job::active)
    }
    fn hit(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, h: i32, key: &str) -> bool {
        if key.is_empty() || self.locked(key) {
            return false;
        }
        let n = self.hits.len();
        self.hits.push(Hit {
            x,
            y,
            w,
            h,
            action: key.into(),
        });
        if self.focus == n {
            c.panel(x - 3, y - 3, w + 6, h + 6, 10, 0x142539, CYAN)
        }
        self.at() == Some(n) || self.focus == n
    }
    fn btn(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        key: &str,
        label: &str,
        style: i32,
    ) {
        let on = self.hit(c, x, y, w, h, key);
        let (mut bg, mut fg, mut edge) = match style {
            1 => (CYAN, DARK, CYAN),
            2 => (0x13303e, CYAN, 0x275567),
            3 => (PANEL, SOFT, PANEL),
            _ => (FIELD, WHITE, 0x2b4056),
        };
        if on {
            bg = mix(bg, 0x99fbff, 0.15);
            edge = CYAN
        }
        if key.is_empty() {
            bg = 0x142031;
            fg = 0x72859b;
            edge = LINE
        } else if self.locked(key) {
            bg = mix(bg, PANEL, 0.62);
            fg = if style == 2 { CYAN } else { MUTED };
            edge = if style == 2 { 0x275567 } else { LINE };
        }
        c.panel(x, y, w, h, 8, bg, edge);
        if label.starts_with('@') {
            c.icon(x + w / 2, y + h / 2, &label[1..], fg)
        } else {
            c.center(
                x + 4,
                y,
                w - 8,
                h,
                label,
                if h > 40 { 16 } else { 14 },
                true,
                fg,
            )
        }
    }
    fn toggle(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, key: &str, s: &str, on: bool) {
        let hover = self.hit(c, x, y, w, 38, key);
        c.txt(
            x,
            y + 7,
            w - 60,
            s,
            15,
            true,
            if self.locked(key) { MUTED } else if hover { CYAN } else { WHITE },
        );
        let bg = if on { CYAN } else { 0x2b4056 };
        c.panel(x + w - 42, y + 8, 42, 23, 11, bg, bg);
        c.dot(
            x + w - if on { 12 } else { 30 },
            y + 19,
            8,
            if on { DARK } else { 0xb7c6da },
        )
    }
    fn draw(&mut self, c: &mut Canvas) {
        let w = (c.w as f32 / c.scale) as i32;
        let h = (c.h as f32 / c.scale) as i32;
        let left = 24;
        let side = 386;
        let right = w - 24 - side;
        // The Settings / Live Config panel moved off the main page into its own Settings tab, so
        // the main body (drive + import queue) now uses the full width instead of leaving a gap.
        let wide = w - left - 24;
        let top = 88;
        let bottom = h - 56;
        // Settings and Capture are full-page tabs; every other non-Main page stays a dialog
        // layered over the dimmed main body.
        let is_full_page = matches!(self.page, Page::Settings | Page::Capture | Page::Operations);
        let page_id = match self.page {
            Page::Main | Page::Quality => design::PAGE_IMPORT,
            Page::Connections => design::PAGE_CONNECTIONS,
            Page::Details | Page::Library | Page::Batch => design::PAGE_REVIEW,
            Page::Preview => design::PAGE_PREVIEW,
            Page::Capture => design::PAGE_PREVIEW,
            Page::Settings => design::PAGE_SETTINGS,
            Page::Operations => design::PAGE_OPERATIONS,
        };
        debug_assert!(page_id.starts_with("page.disc-library."));
        self.hits.clear();
        c.data().fill(0x080f1a);
        c.disc(44, 43, 20, false);
        c.txt(78, 24, 240, "Disc Library", 25, true, WHITE);
        c.line(246, 29, 246, 57, 1., LINE);
        self.btn(c,261,24,92,38,"disc_log","Disc log",0);
        self.btn(c,361,24,92,38,"lib:open","Library",if self.page==Page::Library{2}else{0});
        self.btn(c,461,24,100,38,"capture_page",if self.capture.is_some(){"Capture ●"}else{"Capture"},if self.capture.is_some(){1}else{if self.page==Page::Capture{2}else{0}});
        self.btn(c,569,24,92,38,"settings_page","Settings",if self.page==Page::Settings{2}else{0});
        if right >= 790 { self.btn(c, right - 120, 24, 110, 38, "operations_page", "Operations", if self.page==Page::Operations{2}else{0}); }
        let saved = self.jobs.iter().filter(|j| j.phase == "Saved").count();
        let active = self.jobs.iter().filter(|j| j.active()).count();
        let changes = {
            let a = self.cfg.data();
            let b = self.edit.data();
            a.lines().zip(b.lines()).filter(|(x, y)| x != y).count()
        };
        if right>=610 && right<790 {c.dot(right - 112, 43, 4, if active > 0 { CYAN } else { GREEN });
        c.txt(
            right - 101,
            32,
            100,
            &if active > 0 {
                format!("{active} active")
            } else {
                "Local engine".into()
            },
            14,
            true,
            SOFT,
        );
        }
        self.btn(c, right, 24, 185, 38, "connections", design::CONNECTIONS, 0);
        self.btn(
            c,
            right + 195,
            24,
            191,
            38,
            "destination",
            "Open movie folder",
            if self.cfg.dest.is_empty() { 3 } else { 0 },
        );
        // Full-page tabs (Settings, Capture) replace the drive + import queue body.
        if !is_full_page {
        c.panel(left, top, wide, 248, 19, 0x101f30, 0x2a425b);
        let cx = left + wide - 153;
        let cy = top + 124;
        for i in 0..9 {
            let d = 120 - i * 10;
            c.line(
                cx - d,
                cy + i * 11 - 46,
                cx + d,
                cy + i * 11 - 46,
                0.6,
                0x19334b,
            )
        }
        c.disc(cx, cy, 97, true);
        let drive = self.drive().cloned().unwrap_or_default();
        let loaded = !drive.key.is_empty();
        let heading = if self.drives.is_empty() {
            "NO OPTICAL DRIVE".into()
        } else {
            format!(
                "DRIVE {}    /    {}",
                drive.root.display().to_string().trim_end_matches('\\'),
                if loaded || !drive.kind.is_empty() {
                    drive.kind.to_uppercase()
                } else {
                    "WAITING".into()
                }
            )
        };
        let ax = left + 27;
        c.dot(ax + 5, top + 34, 4, if loaded { GREEN } else { MUTED });
        c.txt(
            ax + 20,
            top + 23,
            if self.drives.len()>1 {155}else{260},
            &heading,
            14,
            true,
            if loaded { GREEN } else { SOFT },
        );
        if self.drives.len() > 1 {
            self.btn(c, ax + 179, top + 17, 100, 32, "nextdrive", "Next drive", 2)
        }
        if self.cfg.queen {
            let busy=self.menu_job(&drive).map(|i|&self.jobs[i]);
            let taking=busy.is_some_and(|j|j.manual.load(Ordering::Relaxed) && matches!(j.phase.as_str(),"Selecting"|"DVD menu"));
            let next=drive.kind!="DVD" || busy.is_some_and(|j|!Self::can_take_over(j));
            let label=if taking {"Menu open"}else if next && self.menu_next {"Next DVD  ✓"}else if next {"Menu next DVD"}else{"DVD menu"};
            self.btn(c,ax+288,top+17,134,34,if taking{""}else{"dvd_menu"},label,if next && !self.menu_next{0}else{2});
        }
        let title = if loaded {
            let t = lookup(&drive.label);
            if t.is_empty() {
                "Untitled disc".into()
            } else {
                t
            }
        } else if !drive.kind.is_empty() {
            "No movie structure found".into()
        } else {
            "Insert a movie disc".into()
        };
        let max = wide - 302;
        c.txt(
            ax,
            top + 59,
            max,
            &title,
            if title.chars().count() > 25 { 21 } else { 31 },
            true,
            WHITE,
        );
        let caption = if loaded && drive.kind == "DVD" {
            "Prefer widescreen when available."
        } else if loaded {
            "Auto-select the main feature and skip menus."
        } else if !drive.kind.is_empty() {
            "Check for readable VIDEO_TS or BDMV files."
        } else {
            "DVD or Blu-ray  •  Automatic drive speed"
        };
        c.txt(ax, top + 106, max, caption, 16, false, SOFT);
        c.txt(
            ax,
            top + 134,
            max,
            &if self.menu_next && self.cfg.queen {
                "Manual menu selected for the next DVD."
            } else if self.cfg.dest.is_empty() {
                "Choose a movie folder in Settings."
            } else if self.cfg.auto {
                "Auto-start is on for new discs."
            } else {
                "Ready for manual import."
            },
            14,
            false,
            MUTED,
        );
        let enabled = self.cfg.validate().is_ok() && self.cfg == self.edit;
        self.btn(
            c,
            ax,
            top + 178,
            139,
            44,
            if enabled && loaded {
                "disc"
            } else if !enabled {
                "setup"
            } else {
                ""
            },
            if !enabled {
                if self.edit.dest.is_empty() {
                    "Set folder"
                } else {
                    "Apply setup"
                }
            } else {
                design::READ_DISC
            },
            1,
        );
        self.btn(
            c,
            ax + 151,
            top + 178,
            127,
            44,
            "file",
            design::ADD_VIDEO,
            0,
        );
        self.btn(
            c,
            ax + 290,
            top + 178,
            127,
            44,
            "folder",
            design::DISC_FOLDER,
            0,
        );
        let yy = 354;
        c.panel(left, yy, wide, bottom - yy, 17, PANEL, LINE);
        c.icon(ax + 8, yy + 34, "queue", CYAN);
        c.txt(ax + 31, yy + 17, 162, "Import queue", 21, true, WHITE);
        let review = self
            .jobs
            .iter()
            .filter(|j| j.needs_review(&self.jobs))
            .count();
        for (i, label) in [
            format!("All   {}", self.jobs.len()),
            format!("Review   {review}"),
            format!("Saved   {saved}"),
        ]
        .iter()
        .enumerate()
        {
            self.btn(
                c,
                left + wide - 332 + i as i32 * 103,
                yy + 16,
                99,
                36,
                &format!("tab{i}"),
                label,
                if self.tab == i { 2 } else { 3 },
            )
        }
        c.line(ax, yy + 68, left + wide - 25, yy + 68, 1., LINE);
        let list: Vec<_> = self
            .jobs
            .iter()
            .filter(|j| match self.tab {
                1 => j.needs_review(&self.jobs),
                2 => j.phase == "Saved",
                _ => true,
            })
            .cloned()
            .collect();
        let rows = ((bottom - yy - 126) / 68).max(1) as usize;
        let pages = list.len().div_ceil(rows).max(1);
        self.offset = self.offset.min(pages - 1);
        if list.is_empty() {
            let center = left + wide / 2;
            let y = (yy + 68 + bottom) / 2 - 31;
            c.panel(center - 29, y - 41, 58, 49, 12, 0x13283a, 0x254157);
            for i in 0..3 {
                c.line(
                    center - 12,
                    y - 25 + 8 * i,
                    center + 12 - 4 * i,
                    y - 25 + 8 * i,
                    2.,
                    CYAN,
                )
            }
            c.center(
                ax,
                y + 23,
                wide - 54,
                28,
                [
                    "Your queue is empty",
                    "Nothing needs review",
                    "No movies saved yet",
                ][self.tab],
                19,
                true,
                WHITE,
            );
            c.center(
                ax,
                y + 55,
                wide - 54,
                26,
                [
                    "Read a disc or add a video to start your library.",
                    "Ambiguous titles and interrupted jobs will appear here.",
                    "Finished movies will be listed here with a preview.",
                ][self.tab],
                15,
                false,
                SOFT,
            )
        } else {
            for (n, j) in list.iter().skip(self.offset * rows).take(rows).enumerate() {
                let y = yy + 78 + n as i32 * 68;
                let resolved = j.resolved_menu(&self.jobs).map(|s| format!("Saved later as {}", s.title()));
                let color = if resolved.is_some() || j.phase=="Bonus disc" { SOFT } else if j.phase == "Saved" {
                    GREEN
                } else if j.active() {
                    CYAN
                } else {
                    AMBER
                };
                let hot = self.hit(c, ax - 9, y, wide - 36, 62, &format!("job{}", &j.id));
                c.panel(
                    ax - 9,
                    y,
                    wide - 36,
                    62,
                    9,
                    if hot { 0x192c41 } else { 0x101e2e },
                    if hot { 0x345778 } else { 0x152738 },
                );
                c.dot(ax + 9, y + 31, 5, color);
                c.txt(ax + 27, y + 4, wide - 237, &j.title(), 16, true, WHITE);
                c.txt(ax + 27, y + 30, wide - 226, resolved.as_deref().unwrap_or(&j.note), 13, false, SOFT);
                c.text(
                    left + wide - 180,
                    y + 15,
                    126,
                    30,
                    &if resolved.is_some() {
                        "Resolved".into()
                    } else if j.paused.load(Ordering::Relaxed) && j.active() {
                        "Paused".into()
                    } else if j.active() && j.pct > 0. {
                        format!("{}  {:.0}%", j.phase, 100. * j.pct)
                    } else {
                        j.phase.clone()
                    },
                    14,
                    true,
                    color,
                    2,
                );
                c.icon(left + wide - 35, y + 31, "go", SOFT);
                if j.active() {
                    c.panel(
                        ax + 27,
                        y + 54,
                        ((wide - 238) as f32 * j.pct) as i32,
                        2,
                        0,
                        CYAN,
                        CYAN,
                    )
                }
            }
            c.txt(
                ax,
                bottom - 42,
                220,
                &format!("Page {} of {}", self.offset + 1, pages),
                14,
                false,
                MUTED,
            );
            self.btn(
                c,
                left + wide - 109,
                bottom - 45,
                37,
                32,
                if self.offset > 0 { "prev" } else { "" },
                "@back",
                0,
            );
            self.btn(
                c,
                left + wide - 65,
                bottom - 45,
                37,
                32,
                if self.offset + 1 < pages { "next" } else { "" },
                "@go",
                0,
            );
        }
        }
        if self.page == Page::Settings {
            self.draw_settings_tab(c, w, h);
        } else if self.page == Page::Operations {
            self.draw_operations_tab(c, w, h);
        } else if self.page == Page::Capture {
            self.draw_capture_workspace(c, w, h);
        }
        c.dot(34, h - 27, 4, if changes > 0 { AMBER } else { CYAN });
        c.txt(51, h - 39, w - 220, &self.status, 14, false, SOFT);
        c.text(
            w - 175,
            h - 43,
            146,
            30,
            "DISC LIBRARY",
            12,
            true,
            MUTED,
            2,
        );
        if !is_full_page && self.page != Page::Main {
            self.overlay(c, w, h)
        }
        if self.adv_open {
            self.draw_advanced(c, w, h)
        }
    }
}
include!("dialogs.rs");
include!("overrides_ui.rs");
include!("ui_settings_tab.rs");
include!("ui_operation_tab.rs");
include!("ui_capture_tab.rs");
include!("events.rs");

#[cfg(test)]
mod ui_tests {
    use super::*;
    #[test]
    #[ignore="Isolated desktop, release binary and short DVD recording"]
    fn automatic_disc_resume_and_transfer(){
        let fixture=PathBuf::from(std::env::var_os("DISC_AUTOMATION_FIXTURE").unwrap());
        assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
        let mut app=App::new(start(true));
        let out=home().join(id());
        let idx:serde_json::Value=serde_json::from_slice(&fs::read(fixture.join("selection.json")).unwrap()).unwrap();
        // The fake root is never an optical device. An eject request must skip it.
        let d=Drive{root:home().join(id()),key:idx["identity"].as_str().unwrap().into(),
            label:"AUTOMATIC_TEST".into(),kind:"DVD".into()};
        let mut j=Job::new(d.root.clone(),Some(d.clone()));
        j.phase="Attention".into();
        j.name="Test movie".into();
        let dir=j.local().join("play-1");
        fs::create_dir_all(&dir).unwrap();
        for f in ["selection.json","quality.txt","reader.log","queen.json","feature.mpg","complete"]{
            fs::copy(fixture.join(f),dir.join(f)).unwrap();
        }
        j.persist().unwrap();
        app.jobs=vec![j.clone()];
        app.drives=vec![d];
        app.cfg=Config{auto:true,eject:true,queen:true,remote:false,detail:false,hw:false,
            dest:out.display().to_string(),height:1080,quality:crate::quality::Quality::parse("maximum","balanced").unwrap(),..Config::load()};
        app.edit=app.cfg.clone();
        app.poll();
        assert!(app.jobs[0].active());
        let start=Instant::now();
        let mut missing=false;
        let mut tried_eject=false;
        loop{
            assert!(start.elapsed().as_secs()<80,"timed out at {}",app.jobs[0].note);
            let job=app.rx.recv_timeout(Duration::from_secs(30)).unwrap();
            assert_eq!(job.id,j.id);
            if job.phase=="Waiting" && !missing{
                missing=true;
                fs::create_dir_all(&out).unwrap();
            }
            tried_eject|=job.note.contains("Ejecting the original");
            if !job.active(){
                assert_eq!(job.phase,"Saved","{}",job.note);
                let file=out.join("Test movie.mp4");
                assert_eq!(file,job.saved);
                assert!(file.metadata().unwrap().len()>10000);
                assert_eq!(fs::read_dir(&out).unwrap().count(),1);
                app.jobs[0]=job;
                break;
            }
        }
        assert!(missing && tried_eject);
        assert!(j.local().join("queen-proof.json").exists());
        app.seen.clear();
        app.poll();
        assert_eq!(app.jobs.iter().filter(|job|job.drive==j.drive).count(),1);
        assert!(app.status.contains("already saved"));
    }

    #[test]
    #[ignore = "Needs dedicated DISC_LIBRARY_DATA for settings"]
    fn hit_regions_and_settings() {
        assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
        let w = start(true);
        let mut app = App::new(w);
        app.edit.dest = std::env::temp_dir().to_string_lossy().to_string();
        app.edit.auto = false;
        for (width, height) in [(1200, 750), (920, 610), (1920, 1080), (1600, 1100)] {
            let mut c = Canvas::new(width, height);
            app.draw(&mut c);
            for (n, r) in app.hits.iter().enumerate() {
                assert!(r.w >= 24 && r.h >= 24);
                assert!(c.px(r.x + r.w) <= width && c.px(r.y + r.h) <= height);
                for s in &app.hits[n + 1..] {
                    assert!(
                        r.x + r.w <= s.x
                            || s.x + s.w <= r.x
                            || r.y + r.h <= s.y
                            || s.y + s.h <= r.y,
                        "{} vs {}",
                        r.action,
                        s.action
                    )
                }
            }
        }
        app.action("size2160").unwrap();
        app.action("mode1").unwrap();
        app.action("apply").unwrap();
        let read = Config::load();
        assert_eq!(read.height, 2160);
        assert!(read.detail);
        app.action("mode3").unwrap();
        app.action("apply").unwrap();
        let read = Config::load();
        assert!(read.queen && !read.detail && !read.remote);
        app.action("dvd_menu").unwrap();
        assert!(app.menu_next);
        app.action("dvd_menu").unwrap();
        assert!(!app.menu_next);
        let d=Drive{root:home().join("dvd"),kind:"DVD".into(),label:"FILM".into(),key:"key".into()};
        app.drives=vec![d.clone()];
        app.jobs.insert(0,Job::new(d.root.clone(),Some(d.clone())));
        app.jobs[0].phase="Selecting".into();
        app.jobs[0].note="Opening DVD menu and selecting Play".into();
        let size=app.jobs.len();
        app.action("dvd_menu").unwrap();
        assert_eq!(app.jobs.len(),size);
        assert!(app.jobs[0].manual.load(Ordering::Relaxed));
        app.jobs[0].note="Checking main feature and Play · 38s".into();
        assert!(App::can_take_over(&app.jobs[0]));
        app.jobs[0].phase="DVD menu".into();
        assert!(app.jobs[0].active());
        assert!(!App::can_take_over(&app.jobs[0]));
        app.jobs[0].phase="Reading".into();
        app.jobs[0].note="16:9 widescreen".into();
        app.jobs[0].pct=0.1;
        app.action("dvd_menu").unwrap();
        assert!(app.menu_next);
        app.action("dvd_menu").unwrap();
        app.jobs[0].phase="Needs selection".into();
        assert!(!app.jobs[0].active());
        assert!(app.jobs[0].needs_review(&app.jobs));
        app.drives.push(Drive::default());
        for (w,h) in [(920,610),(1200,750),(1920,1080)] {
            for page in [Page::Main,Page::Details] {
                app.page=page;
                app.selected=app.jobs[0].id.clone();
                let mut c=Canvas::new(w,h);
                app.draw(&mut c);
                let button=app.hits.iter().find(|r|r.action==if page==Page::Main{"dvd_menu"}else{"job_menu"}).unwrap();
                for r in app.hits.iter().filter(|r|r.action!=button.action){
                    assert!(button.x+button.w<=r.x || r.x+r.w<=button.x || button.y+button.h<=r.y || r.y+r.h<=button.y);
                }
            }
        }
        app.jobs.remove(0);
        app.drives.clear();app.close();
        assert!(app.action("size0").is_err());
        assert_eq!(app.edit,read);
        assert_eq!(read.height,2160);
        assert_eq!(read.quality,crate::quality::Quality::default());
        app.action("quality").unwrap();
        app.action("rate2").unwrap();
        app.action("texture2").unwrap();
        app.action("quality_done").unwrap();
        app.action("apply").unwrap();
        let read=Config::load();
        assert_eq!(read.quality.rate(),"maximum");
        assert!(read.quality.grain());
        app.action("quality").unwrap();
        app.action("quality_reset").unwrap();
        app.action("quality_done").unwrap();
        assert_eq!(app.edit.quality,crate::quality::Quality::default());
        app.action("mode0").unwrap();
        assert!(!app.edit.queen);
        app.action("apply").unwrap();
        app.action("connections").unwrap();
        assert!(app.page == Page::Connections);
        app.action("close").unwrap();
        assert!(app.page == Page::Main);
        let before = app.cfg.clone();
        app.jobs.push(Job {phase:"Reading".into(), ..Default::default()});
        for phase in ["Scanning","Queued","Reading","Recovering","Converting","Verifying","Saving","Waiting","Sending","Checking"] {
            app.jobs.last_mut().unwrap().phase = phase.into();
            app.draw(&mut Canvas::new(1200,750));
            for key in ["mode3","size1080","rate0","texture2","apply","auto","eject","hw","watch","mcp","dest","quality","reset"] {
                assert!(!app.hits.iter().any(|h|h.action == key));
                assert!(app.action(key).is_err());
            }
            assert!(!app.locked("stop") && !app.locked("pause_job"));
            assert_eq!(app.edit,before);
            assert_eq!(Config::load(),before);
        }
        app.jobs.last_mut().unwrap().phase="Attention".into();
        app.action("size1080").unwrap();
        assert_eq!(app.edit.height,1080);

        let mut j = Job::new(home().join("feature.mpg"), None);
        j.persist().unwrap();
        assert!(history().iter().any(|old| old.id==j.id && old.phase=="Stopped"));
        j.phase = "Attention".into();
        j.note = "Old failure".into();
        j.persist().unwrap();
        let stale = j.clone();
        app.jobs = vec![stale.clone()];
        app.selected = j.id.clone();
        j.phase = "Saved".into();
        j.name = "Recovered movie".into();
        j.saved = home().join("recovered.mp4");
        j.persist().unwrap();
        let mut active = vec![Job { id:j.id.clone(),phase:"Reading".into(),..Default::default() }];
        sync_saved(&mut active);
        assert_eq!(active[0].phase,"Reading");
        assert!(stale.persist().is_err());
        app.last_sync = Instant::now() - Duration::from_secs(4);
        assert!(app.poll());
        assert_eq!(app.jobs[app.index().unwrap()].phase,"Saved");
        assert_eq!(app.title,"Recovered movie");
        assert!(!sync_saved(&mut app.jobs));
        assert_eq!(app.jobs.iter().filter(|v| v.id==j.id).count(),1);
        let (tx,rx)=mpsc::channel();
        stale.spawn(tx,app.cfg.clone(),true);
        assert_eq!(rx.recv_timeout(Duration::from_secs(4)).unwrap().phase,"Saved");

        // Polling may observe a replacement disc before the previous worker
        // releases the drive. Do not consume its auto-start event in that gap.
        let d = Drive {root:home().join("drive"),key:"second".into(),
            label:"NEW_DISC".into(),kind:"DVD".into()};
        app.drives=vec![d.clone()];
        app.cfg.auto=true;
        app.cfg.dest=home().display().to_string();
        app.edit=app.cfg.clone();
        app.jobs=vec![Job::new(d.root.clone(),Some(Drive{key:"first".into(),..d.clone()}))];
        app.poll();
        assert!(app.seen.is_empty());
        app.jobs[0].phase="Stopped".into();
        app.poll();
        assert_eq!(app.jobs.len(),2);
        assert_eq!(app.jobs[0].drive.as_ref(),Some(&d));
        let result=app.rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(result.phase,"Attention");
        assert!(result.note.contains("Reinsert"));
        app.jobs[0]=result;
        app.poll();
        assert_eq!(app.jobs.len(),2);
        let path=home().join("Saved film/movie.mp4");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"already saved").unwrap();
        app.jobs[0].phase="Saved".into();
        app.jobs[0].saved=path;
        app.seen.clear();
        app.poll();
        assert_eq!(app.jobs.len(),2);
        assert!(app.status.contains("already saved"));
        let flat = home().join("Saved film.mp4");
        fs::rename(&app.jobs[0].saved, &flat).unwrap();
        app.jobs[0].saved = flat;
        app.status.clear();
        app.seen.clear();
        app.poll();
        assert_eq!(app.jobs.len(), 2);
        assert!(app.status.contains("already saved"));
    }

    #[test]
    fn settings_tab_hosts_the_live_config_controls() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("settings-tab");
        let mut a = App::new(start(true));
        let mut c = Canvas::new(1200, 750);
        a.page = Page::Settings;
        a.draw(&mut c);
        let keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        for k in [
            "adv:open",
            "dest",
            "size0",
            "size1080",
            "size2160",
            "quality",
            "accel:auto",
            "accel:npu",
            "accel:gpu",
            "accel:cpu",
            "accel:dsp",
            "grain:off",
            "grain:remove",
            "grain:preserve",
            "grain:synthesize",
            "tile:less",
            "tile:more",
            "halo:less",
            "halo:more",
            "budget:less",
            "budget:more",
            "auto",
            "eject",
            "hw",
            "mode0",
            "mode1",
            "mode2",
            "mode3",
            "reset",
            "export",
            "apply",
        ] {
            assert!(keys.contains(&k), "Settings tab missing control {k}");
        }
        // The Live Config panel moved off the main page.
        a.page = Page::Main;
        a.draw(&mut c);
        let keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        for k in ["adv:open", "size1080", "mode1", "export"] {
            assert!(
                !keys.contains(&k),
                "Main page still hosts the Live Config control {k}"
            );
        }
    }

    #[test]
    fn accelerator_choice_saves_and_reloads() {
        if std::env::var_os("DISC_ACCELERATOR_UI_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("--exact")
                .arg("ui::ui_tests::accelerator_choice_saves_and_reloads")
                .arg("--nocapture")
                .env("DISC_ACCELERATOR_UI_CHILD", "1")
                .output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stdout));
            assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed"));
            return;
        }
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("accelerator-choice");
        let mut app = App::new(start(true));
        app.page = Page::Settings;
        app.edit.dest.clear();
        app.edit.auto = !app.cfg.auto;
        assert!(app.action("apply").is_err());
        app.edit.auto = app.cfg.auto;
        app.action("accel:cpu").unwrap();
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        for key in ["tile:more", "halo:more", "budget:more", "grain:preserve"] {
            let hit = app.hits.iter().find(|hit| hit.action == key).expect("missing visible control");
            app.hover = (hit.x + hit.w / 2, hit.y + hit.h / 2);
            let selected = app.at().map(|index| app.hits[index].action.clone()).expect("control has no pointer target");
            assert_eq!(selected, key);
            app.action(&selected).unwrap();
        }
        assert_eq!(app.edit.extra.accelerator, "cpu");
        assert_eq!(app.edit.extra.accelerator_tile, 512);
        assert_eq!(app.edit.extra.accelerator_halo, 17);
        assert!((app.edit.extra.accelerator_budget_ms - 17.667).abs() < 0.0001);
        assert_eq!(app.edit.extra.denoise_grain_mode, "preserve");
        for (less, more) in [("tile:less", "tile:more"), ("halo:less", "halo:more"), ("budget:less", "budget:more")] {
            app.action(less).unwrap();
            app.action(more).unwrap();
        }
        assert_eq!(app.edit.extra.accelerator_tile, 512);
        assert_eq!(app.edit.extra.accelerator_halo, 17);
        assert!((app.edit.extra.accelerator_budget_ms - 17.667).abs() < 0.0001);
        app.action("apply").unwrap();
        let saved = crate::queue::Config::load().extra;
        assert_eq!(saved.accelerator, "cpu");
        assert_eq!(saved.accelerator_tile, 512);
        assert_eq!(saved.accelerator_halo, 17);
        assert!((saved.accelerator_budget_ms - 17.667).abs() < 0.0001);
        assert_eq!(saved.denoise_grain_mode, "preserve");
        assert_eq!(crate::accelerator::options().accelerator, "cpu");
        assert_eq!(crate::overrides::accelerator_options().unwrap(), ("cpu".into(), 512, 17, 17.667));
        assert_eq!(crate::overrides::denoise_grain_mode().unwrap(), "preserve");
        app.page = Page::Settings;
        app.draw(&mut canvas);
        let budget = 8.25_f64.to_string();
        for (field, replacement) in [("tile", "192"), ("halo", "12"), ("budget", budget.as_str())] {
            let key = format!("{field}:edit");
            let hit = app.hits.iter().find(|hit| hit.action == key).expect("missing numeric entry");
            assert!(hit.w >= 24 && hit.h >= 24);
            app.hover = (hit.x + hit.w / 2, hit.y + hit.h / 2);
            let selected = app.at().map(|index| app.hits[index].action.clone()).expect("entry has no pointer target");
            assert_eq!(selected, key);
            app.action(&selected).unwrap();
            let original_len = app.accelerator_editing.as_ref().unwrap().1.len();
            for _ in 0..original_len { app.input("\u{8}"); }
            app.input(replacement);
            app.action(&key).unwrap();
        }
        assert_eq!(app.edit.extra.accelerator_tile, 192);
        assert_eq!(app.edit.extra.accelerator_halo, 12);
        assert_eq!(app.edit.extra.accelerator_budget_ms, 8.25);
        app.action("apply").unwrap();
        let saved = crate::queue::Config::load().extra;
        assert_eq!(saved.accelerator, "cpu");
        assert_eq!(saved.accelerator_tile, 192);
        assert_eq!(saved.accelerator_halo, 12);
        assert_eq!(saved.accelerator_budget_ms, 8.25);
        assert_eq!(saved.denoise_grain_mode, "preserve");
        assert_eq!(crate::accelerator::options().accelerator, "cpu");
        assert_eq!(crate::overrides::accelerator_options().unwrap(), ("cpu".into(), 192, 12, 8.25));
        assert_eq!(crate::overrides::denoise_grain_mode().unwrap(), "preserve");
    }

    #[test]
    fn basic_and_advanced_capture_modes_share_controls() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("capture-modes");
        let mut a = App::new(start(true));
        let mut c = Canvas::new(1200, 750);
        a.page = Page::Capture;
        a.cap_sources = crate::capture::list_sources();
        a.draw(&mut c);
        let keys: Vec<String> = a.hits.iter().map(|h| h.action.clone()).collect();
        // The mode switch is present in both modes.
        assert!(keys.iter().any(|k| k == "capmode:basic"));
        assert!(keys.iter().any(|k| k == "capmode:professional"));
        // Shared controls: automation, AI assistance and the upscaling pipeline.
        for k in [
            "capautorec",
            "auto",
            "eject",
            "aifx",
            "mode0",
            "mode1",
            "mode2",
            "mode3",
            "size0",
            "size1080",
            "size2160",
            "hw",
            "capture_toggle",
            "capture_refresh",
        ] {
            assert!(
                keys.iter().any(|x| x == k),
                "Basic capture missing shared control {k}"
            );
        }
        // The studio controls belong to Advanced mode only.
        for k in [
            "capedit:scene",
            "capedit:layers",
            "capedit:stream",
            "capedit:card",
            "cap_camfx",
            "cap_micfx",
            "tune0",
            "tune1",
            "tune2",
            "tune3",
        ] {
            assert!(
                !keys.iter().any(|x| x == k),
                "Basic capture shows the Advanced-only control {k}"
            );
        }
        // Switch to Advanced mode and back.
        a.action("capmode:professional").unwrap();
        assert_eq!(a.edit.extra.capture_mode, "professional");
        a.draw(&mut c);
        let keys: Vec<String> = a.hits.iter().map(|h| h.action.clone()).collect();
        for k in [
            "capedit:scene",
            "capedit:layers",
            "capedit:stream",
            "capedit:card",
            "cap_camfx",
            "cap_micfx",
            "tune0",
            "tune1",
            "tune2",
            "tune3",
            "capmode:basic",
        ] {
            assert!(
                keys.iter().any(|x| x == k),
                "Advanced capture missing studio control {k}"
            );
        }
        // The shared controls remain in Advanced mode.
        for k in ["capautorec", "aifx", "mode1", "size1080", "hw", "capture_toggle"] {
            assert!(
                keys.iter().any(|x| x == k),
                "Advanced capture missing shared control {k}"
            );
        }
        // The shared toggles write the pending settings.
        a.action("capautorec").unwrap();
        assert!(a.edit.extra.capture_auto_record);
        a.action("aifx").unwrap();
        assert!(a.edit.extra.ai_assist);
        a.action("cap_camfx").unwrap();
        assert!(a.edit.extra.capture_camera_fx);
        a.action("cap_micfx").unwrap();
        assert!(a.edit.extra.capture_mic_fx);
        a.action("tune2").unwrap();
        assert_eq!(a.edit.extra.capture_encoder_tune, "quality");
        // Clicking a field routes keyboard input into the matching setting.
        a.action("capedit:scene").unwrap();
        a.input("Main scene");
        assert_eq!(a.edit.extra.capture_scene, "Main scene");
        a.action("capedit:").unwrap();
        // Backspace clears the default title, then the typed name replaces it.
        for _ in 0.."Stream Capture".chars().count() {
            a.input("\u{8}");
        }
        a.input("My capture");
        assert_eq!(a.cap_title, "My capture");
        // Back to Basic: the mode text and the studio fields stay independent.
        a.action("capmode:basic").unwrap();
        assert_eq!(a.edit.extra.capture_mode, "basic");
        assert_eq!(a.edit.extra.capture_scene, "Main scene");
    }

    #[test]
    fn capture_tab_picker_wiring_controls_coordinates_and_six_plus_displays_no_overlap() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("capture-picker-gui");
        let mut a = App::new(start(true));
        let mut c = Canvas::new(1200, 750);
        a.page = Page::Capture;

        // Bound declaration from dazzle_monitor_picker::validate().
        assert!(
            a.cap_picker_decl.is_some(),
            "Capture tab must validate and bind monitor picker declaration"
        );

        // Populate 8 displays (including negative origin and mixed DPI) + 5 capture sources.
        a.cap_displays = (0..8)
            .map(|i| crate::capture_select::DisplayRecord {
                index: i,
                id: format!("monitor:DP-{i}"),
                name: format!("DP-{i}"),
                x: if i == 0 { -1920 } else { ((i - 1) as i32) * 1920 },
                y: 0,
                width: if i == 2 { 1280 } else { 1920 },
                height: if i == 2 { 720 } else { 1080 },
                scale_percent: if i == 2 { 150 } else { 100 },
                dpi_x1000: if i == 2 { 144_000 } else { 96_000 },
                primary: i == 1,
                bounds_are_logical: i == 2,
            })
            .collect();
        a.cap_picks = vec![false; 8];
        a.cap_sources = (0..5)
            .map(|i| crate::capture::CaptureSource {
                id: format!("monitor:{i}"),
                label: format!("Display {i}"),
                hwnd: if i == 0 { 0 } else { -(i as isize) },
            })
            .collect();

        // Check zero pairwise hitbox overlap across all display pages in both Basic and Professional mode.
        let assert_no_hitbox_overlap = |hits: &[Hit], ctx: &str| {
            for i in 0..hits.len() {
                for j in (i + 1)..hits.len() {
                    let a_hit = &hits[i];
                    let b_hit = &hits[j];
                    let overlap_x = a_hit.x < b_hit.x + b_hit.w && b_hit.x < a_hit.x + a_hit.w;
                    let overlap_y = a_hit.y < b_hit.y + b_hit.h && b_hit.y < a_hit.y + a_hit.h;
                    assert!(
                        !(overlap_x && overlap_y),
                        "{ctx}: overlapping hitboxes '{}' ({},{},{}x{}) and '{}' ({},{},{}x{})",
                        a_hit.action, a_hit.x, a_hit.y, a_hit.w, a_hit.h,
                        b_hit.action, b_hit.x, b_hit.y, b_hit.w, b_hit.h
                    );
                }
            }
        };

        for mode_action in ["capmode:basic", "capmode:professional"] {
            a.action(mode_action).unwrap();
            a.cap_display_page = 0;
            for page in 0..3 {
                a.draw(&mut c);
                assert_no_hitbox_overlap(&a.hits, &format!("{mode_action} page {page}"));
                let keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
                if page == 0 {
                    for required in [
                        "cap_src:0",
                        "cap_src:1",
                        "cap_src_next",
                        "cap_mon:0",
                        "cap_mon:1",
                        "cap_mon:2",
                        "cap_mon_next",
                        "cap_mon_all",
                        "cap_dpi_framing",
                        "cap_region_mode:manual",
                        "cap_region_mode:ai",
                        "cap_ai_detect",
                        "cap_ai_accept",
                        "cap_crop_apply",
                        "cap_region_clear",
                    ] {
                        assert!(keys.contains(&required), "{mode_action} missing {required}");
                    }
                    assert!(
                        !keys.contains(&"cap_mon:5"),
                        "display 5 must paginate cleanly rather than overflowing onto Mode row"
                    );
                }
                a.action("cap_mon_next").unwrap();
            }
        }

        // Restored cap_src:i selects display 2 (mixed-DPI 150%) and drives PickerState::focus.
        a.action("cap_src:2").unwrap();
        assert_eq!(a.cap_idx, 2);
        assert!(a.cap_picks[2]);
        assert_eq!(
            a.cap_picker.focus,
            crate::dazzle_monitor_picker::Focus::Single(2)
        );
        // DPI framing toggle changes physical readout (1920x1080 -> 1280x720) and persists to studio.json.
        assert!(a.cap_crop_line().contains("1920x1080"), "{}", a.cap_crop_line());
        a.action("cap_dpi_framing").unwrap();
        assert!(!a.cap_dpi_framing);
        assert!(a.cap_crop_line().contains("1280x720"), "{}", a.cap_crop_line());
        a.action("cap_dpi_framing").unwrap();
        assert!(a.cap_dpi_framing);

        // Live region mode switch updates PickerState::assist and persists to studio.json.
        a.action("cap_region_mode:ai").unwrap();
        assert_eq!(a.cap_region_mode, crate::capture_select::RegionMode::Ai);
        assert!(a.cap_picker.assist);
        let reg = crate::capture_select::load_registry().unwrap();
        let saved = crate::capture_select::load_capture_settings(&reg).unwrap();
        assert_eq!(saved.source.serialize(), "monitor:DP-2");
        assert_eq!(saved.region_mode, crate::capture_select::RegionMode::Ai);
        assert!(saved.dpi_framing);
        assert!(home().join("studio.json").is_file());
        assert!(!home().join("capture-settings.json").exists());

        // Apply crop & Reset crop wire directly through dazzle_monitor_picker::{set_crop, reset_crop}.
        a.cap_region_text = "11,21,401,301".into();
        a.action("cap_crop_apply").unwrap();
        let applied_crop = a.cap_picker.crop.expect("set_crop populated PickerState::crop");
        assert!(applied_crop.even());
        assert_eq!(a.cap_region_text, crate::capture_select::format_region(&applied_crop));
        a.action("cap_region_clear").unwrap();
        assert_eq!(a.cap_picker.crop, None);
        assert!(a.cap_region_text.is_empty());

        // "Use proposed" coordinate math on BOTH positive-offset secondary display (x=1920)
        // and negative-offset left display (x=-1920) with a letterboxed 400x300 synthetic frame.
        let make_letterboxed_frame = |w: u32, h: u32, bar_x: u32, bar_y: u32| {
            let mut bgra = vec![0u8; (w * h * 4) as usize];
            for y in bar_y..(h - bar_y) {
                for x in bar_x..(w - bar_x) {
                    let p = ((y * w + x) * 4) as usize;
                    bgra[p] = 180;
                    bgra[p + 1] = 180;
                    bgra[p + 2] = 180;
                    bgra[p + 3] = 255;
                }
            }
            crate::capture_select::GrabbedFrame { width: w, height: h, bgra }
        };

        for (mon_idx, expected_origin_x) in [(2usize, 1920i32), (0usize, -1920i32)] {
            a.cap_picks = vec![false; 8];
            a.cap_picks[mon_idx] = true;
            a.cap_region_text.clear();
            a.cap_ai_text.clear();
            a.sync_cap_picker_state();
            let sel = a.cap_selection();
            let resolved = crate::capture_select::resolve_selection(
                &sel,
                &a.cap_displays,
                &a.cap_windows,
                None,
                a.cap_dpi_framing,
            )
            .unwrap();
            assert_eq!(resolved.scope.x, expected_origin_x);
            let frame = make_letterboxed_frame(resolved.width, resolved.height, 80, 60);
            let (proposed, _) = a.propose_crop_for_frame(&resolved, &frame).unwrap();
            // Scope-relative: left=80, top=60 (NOT 1920+80 or -1920+80!).
            assert_eq!(proposed.left, 80);
            assert_eq!(proposed.top, 60);
            assert_eq!(proposed.width(), resolved.width - 160);
            assert_eq!(proposed.height(), resolved.height - 120);
            a.cap_ai_text = crate::capture_select::format_region(&proposed);
            a.action("cap_ai_accept").unwrap();
            let accepted = crate::capture_select::parse_region(&a.cap_region_text).unwrap();
            let re_resolved = crate::capture_select::resolve_selection(
                &sel,
                &a.cap_displays,
                &a.cap_windows,
                Some(accepted),
                a.cap_dpi_framing,
            )
            .unwrap();
            assert_eq!(re_resolved.grab.x, expected_origin_x + 80);
            assert_eq!(re_resolved.grab.y, 60);
            assert_eq!(re_resolved.width, resolved.width - 160);
            assert_eq!(re_resolved.height, resolved.height - 120);
        }
    }

    /// True when s contains a digit.digit run that is not an IPv4 dotted quad.
    fn has_version_like_number(s: &str) -> bool {
        let chars: Vec<char> = s.chars().collect();
        for i in 1..chars.len().saturating_sub(1) {
            if chars[i] == '.' && chars[i - 1].is_ascii_digit() && chars[i + 1].is_ascii_digit() {
                let parts: Vec<&str> = s.split('.').collect();
                let ipv4 = parts.len() == 4
                    && parts.iter().all(|p| {
                        !p.is_empty()
                            && p.len() <= 3
                            && p.chars().all(|ch| ch.is_ascii_digit())
                            && p.parse::<u8>().is_ok()
                    });
                return !ipv4;
            }
        }
        false
    }

    #[test]
    fn no_version_number_renders_in_ui_text() {
        // No version number is displayed until the product is complete. Scan every string
        // literal in the UI sources; only IPv4 dotted quads are addresses, not versions.
        let files: [(&str, &str); 7] = [
            ("ui.rs", include_str!("ui.rs")),
            ("dialogs.rs", include_str!("dialogs.rs")),
            ("overrides_ui.rs", include_str!("overrides_ui.rs")),
            ("ui_settings_tab.rs", include_str!("ui_settings_tab.rs")),
            ("ui_capture_tab.rs", include_str!("ui_capture_tab.rs")),
            ("events.rs", include_str!("events.rs")),
            ("library_ui.rs", include_str!("library_ui.rs")),
        ];
        for (name, src) in files {
            let mut literals: Vec<String> = Vec::new();
            let mut current = String::new();
            let mut in_str = false;
            let mut escape = false;
            for ch in src.chars() {
                if in_str {
                    if escape {
                        escape = false;
                        current.push(ch);
                    } else if ch == '\\' {
                        escape = true;
                    } else if ch == '"' {
                        in_str = false;
                        literals.push(std::mem::take(&mut current));
                    } else {
                        current.push(ch);
                    }
                } else if ch == '"' {
                    in_str = true;
                }
            }
            for lit in &literals {
                assert!(
                    !has_version_like_number(lit),
                    "{name}: UI text {lit:?} contains a version number"
                );
            }
        }
    }
}

include!("library_ui.rs");
