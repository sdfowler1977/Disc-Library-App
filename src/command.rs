use crate::{disc::*, media, queue::*};
use std::{fs, path::Path, sync::mpsc};
pub fn cli(a: &[String]) -> R<String> {
    let guided_dvd = a.get(1).is_some_and(|s| s == "--guided-dvd");
    let mut a: Vec<String> = a.to_vec();
    if guided_dvd {
        a[1] = "--queen-dvd".into();
    }
    let a = &a[..];
    let arg = |n: usize| {
        a.get(n)
            .map(String::as_str)
            .ok_or("Missing argument".to_string())
    };
    match arg(1)?{
    "--retry-disc"=>{
        let mut j=history().into_iter().find(|j|j.id==arg(2).unwrap_or("") && matches!(j.phase.as_str(),"Attention"|"Needs selection"|"Stopped")).ok_or("Select a stopped disc job")?;
        let cfg=Config::load();cfg.validate()?;
        if !cfg.queen || !j.drive.as_ref().is_some_and(|d|d.kind=="DVD" && !d.key.is_empty() && drives().contains(d)){return Err("Insert the original DVD in the AI DVD mode".into())}
        j.trigger="retry";
        let(tx,rx)=mpsc::channel();j.spawn(tx,cfg,true);
        let mut last=None;
        for x in rx{eprintln!("{} {:.0}% {}",x.phase,x.pct*100.,x.note);last=Some(x)}
        let end=last.ok_or("Missing job")?;
        if end.phase=="Saved"{Ok(end.saved.display().to_string())}else{Err(end.note)}
    },
    "--library-scan"=>{
        let use_guided = a.iter().any(|v|v=="--guided");
        let use_q = use_guided || a.iter().any(|v|v=="--queen");
        if use_q { crate::overrides::set_cli_override("library_scan_queen", if use_guided { "--library-scan --guided" } else { "--library-scan --queen" }, "true"); }
        let s=crate::library::Settings::load(&std::path::absolute(arg(2)?).msg()?);
        let plan=crate::library::scan(&s,None,use_q || crate::overrides::resolve_library_scan_queen(&Config::load().extra).value)?;
        Ok(serde_json::json!({"root":s.movies,"network":s.network,"tv":s.tv,"files":plan.count,"issues":plan.issues,"moves":plan.changes.iter().map(|m|serde_json::json!({"from":m.from,"to":m.to,"queen":m.ai})).collect::<Vec<_>>()}).to_string())
    },
    "--disc-plan"=>crate::series::inspect(Path::new(arg(2)?),arg(3)?),
    "--disc-log"=>crate::reliability::export().map(|p|p.display().to_string()),
 "--resume-chapters"=>crate::queue::resume_chapters(arg(2)?),
 "--resume-queen"=>crate::queue::resume_queen(arg(2)?,arg(3)?),
 "--dvd-selection"=>crate::playback::preferred(Path::new(arg(2)?),arg(3)?.parse().map_err(|_|"Invalid title")?,arg(4)?.parse().map_err(|_|"Invalid track")?).map(|v|v.to_string()),
 "--check-dvd-read"=>crate::playback::check_reader(Path::new(arg(2)?)).map(|_|"DVD reader confirmed end of title".into()),
 "--dvd-play"=>crate::playback::capture(Path::new(arg(2)?),Path::new(arg(3)?),Path::new(a.get(4).map(String::as_str).unwrap_or(""))),
 "--dvd-nav"=>crate::dvd_nav::Navigator::open(Path::new(arg(2)?)).map(|nav|nav.summary().to_string()),
 "--queen-plan"=>crate::planner::plan(Path::new(arg(2)?)),
 "--queen-recover-timing"=>crate::planner::recover_timing(Path::new(arg(2)?)),
 "--queen-recheck-audio"=>crate::planner::recheck_audio(Path::new(arg(2)?)),
 "--queen-render"=>crate::planner::render(Path::new(arg(2)?)),
 "--queen-verify"=>crate::planner::verify(Path::new(arg(2)?),arg(3)?),
 "--queen-collect"=>crate::queue::collect_queen(Path::new(arg(2)?),Path::new(arg(3)?),arg(4)?),
 "--queen-dvd"=>{
 let src=std::path::absolute(arg(2)?).msg()?;
 let mut cfg=Config::load();cfg.dest=std::path::absolute(arg(3)?).msg()?.display().to_string();
 crate::overrides::set_cli_override("queen_dvd_source", if guided_dvd { "--guided-dvd" } else { "--queen-dvd" }, &src.display().to_string());
 cfg.queen=true;if a.iter().any(|s|s=="--cpu"){cfg.hw=false;crate::overrides::set_cli_override("force_software", "--cpu", "true");}cfg.remote=false;cfg.detail=false;cfg.height=if a.iter().any(|x|x=="--4k"){2160}else{1080};if a.iter().any(|s|s=="--no-eject"){cfg.eject=false;}
 cfg.quality.cli(a)?;
 let drive=drives().into_iter().find(|d|d.root==src&&d.kind=="DVD").ok_or("Choose a mounted DVD drive")?;
 let mut j=Job::new(src,Some(drive));if a.iter().any(|s|s=="--menu"){j.manual.store(true,std::sync::atomic::Ordering::Relaxed);}if let Some(title)=a.get(4).filter(|v|!v.starts_with("--")){j.name=clean(title)}
 let(tx,rx)=mpsc::channel();j.spawn(tx,cfg,false);
 let mut last=None;for x in rx{eprintln!("{} {:.0}% {}",x.phase,x.pct*100.,x.note);last=Some(x)}
 let end=last.ok_or("Missing DVD job")?;if end.phase=="Saved"{Ok(end.saved.display().to_string())}else{Err(end.note)}
 },
 "--drives"=>Ok(drives().iter().map(|d|format!("{} {} {}",d.root.display(),d.kind,lookup(&d.label))).collect::<Vec<_>>().join("\n")),
 "--probe"=>{
     let path=Path::new(arg(2)?);
     match media::probe(path){
         Ok(info)=>Ok(format!("{info:?}")),
         Err(e)=>crate::queue::source_metadata(path).map(|v|v.to_string()).map_err(|_|e)
     }
 },
 "--scan"=>Ok(scan(Path::new(arg(2)?))?.iter().map(|j|j.summary()).collect::<Vec<_>>().join("\n")),
 "--import"=>{
 let src=std::path::absolute(arg(2)?).msg()?;let dest=std::path::absolute(arg(3)?).msg()?;
 let mut cfg=Config::load();cfg.dest=dest.display().to_string();cfg.height=match a.get(4).map(String::as_str){Some("2160")=>2160,Some("source")=>0,_=>1080};cfg.eject=false;
 cfg.queen=false;cfg.hw=!a.iter().any(|s|s=="--cpu");cfg.detail=a.iter().any(|s|s=="--detail");cfg.quality.cli(a)?;
 cfg.remote=false;if let Some(i)=a.iter().position(|s|s=="--exchange"){cfg.remote=true;cfg.ai=arg(i+1)?.to_owned()}
 let mut j=Job::new(src,None);if let Some(i)=a.iter().position(|s|s=="--name"){j.name=arg(i+1)?.to_owned()}
 let approve=if let Some(i)=a.iter().position(|s|s=="--title"){j.pick=arg(i+1)?.parse::<usize>().map_err(|_|"Invalid title number")?.checked_sub(1).ok_or("Start from title 1")?;true}else{false};
 let(tx,rx)=mpsc::channel();j.spawn(tx,cfg,approve);
 let mut last=None;for x in rx{last=Some(x)}let r=last.ok_or("The worker was interrupted")?;
 if r.phase=="Saved"{Ok(format!("{}   {}",r.saved.display(),r.note))}else{Err(format!("{}   {}",r.phase,r.note))}
 },
 "--capture-test"=>{
     let out = std::path::absolute(arg(2)?).msg()?;
     let secs: u64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2).clamp(1, 30);
     let src = crate::capture::list_sources().into_iter().next().ok_or("No capture source")?;
     let handle = crate::capture::start_capture(&src, out, 15)?;
     std::thread::sleep(std::time::Duration::from_secs(secs));
     let summary = handle.stop()?;
     let probe = crate::mp4_mux::probe_mp4(&summary.output)?;
     Ok(format!("Captured {} ({} frames, {}ms, backend={}, moov={}, mdat={}, tracks={})",
         summary.output.display(), summary.frames, summary.duration_ms, summary.backend,
         probe.has_moov, probe.has_mdat, probe.tracks.len()))
 },
 "--export"=>{let p=Path::new(arg(2)?);let mut f=fs::File::create_new(p).msg()?;std::io::Write::write_all(&mut f,Config::load().data().as_bytes()).msg()?;Ok("Exported".into())},
 "--upscale"=>{
     let cfg=Config::load();let ex=&cfg.extra;
     let input=std::path::absolute(arg(2)?).msg()?;
     let output=std::path::absolute(arg(3)?).msg()?;
     let(sw,sh)=crate::upscale_rust::parse_size(arg(4)?)?;
     let(ow,oh)=crate::upscale_rust::parse_size(arg(5)?)?;
     let plan=crate::upscale_rust::Plan::validate(sw,sh,ow,oh)?;
     let mut backend=crate::overrides::resolve_upscale_ai_backend(ex).value;
     let mut denoise=crate::overrides::resolve_upscale_denoise(ex).value;
     let mut sharpen=crate::overrides::resolve_upscale_sharpen(ex).value;
     if let Some(i)=a.iter().position(|s|s=="--backend"){backend=arg(i+1)?.to_owned()}
     for s in a.iter(){match s.as_str(){"--denoise"=>denoise=true,"--no-denoise"=>denoise=false,"--sharpen"=>sharpen=true,"--no-sharpen"=>sharpen=false,_=>{}}}
     let weights=std::path::PathBuf::from(crate::overrides::resolve_node_weights(ex).value);
     crate::upscale_rust::run_file(&input,&output,plan,&backend,Some(&weights),denoise,sharpen)
 },
 "--drive-health"=>crate::engine_cli::drive_health(&a[2..]),
 "--verify-delivery"=>crate::engine_cli::verify_delivery(&a[2..]),
 "--disc-fingerprint"=>crate::engine_cli::disc_fingerprint(&a[2..]),
 "--preset-list"=>crate::engine_cli::preset_list(&a[2..]),
 "--hevc-av1-inspect"=>crate::engine_cli::hevc_av1_inspect(&a[2..]),
 "--audio-master-check"=>crate::engine_cli::audio_master_check(&a[2..]),
 "--batch-queue-status"=>crate::engine_cli::batch_queue_status(&a[2..]),
 "--scene-qc-summary"=>crate::engine_cli::scene_qc_summary(&a[2..]),
 "--bdmv-scan"=>crate::engine_cli::bdmv_scan(&a[2..]),
 _=>Err("Use --drives, --probe FILE, --scan ROOT, --import SOURCE MOVIES [source|1080|2160] [--name TITLE] [--title N] [--cpu] [--detail] [--exchange DIR], or --export FILE. DVD: --guided-dvd SOURCE MOVIES (alias --queen-dvd). Navigation: --dvd-nav ROOT. Library scan: --library-scan ROOT [--guided] (alias --queen). Upscale: --upscale INPUT OUTPUT WxH OWxOH [--backend COMMAND] [--denoise|--no-denoise] [--sharpen|--no-sharpen]. Engine commands: --drive-health FILE, --verify-delivery SOURCE DESTINATION [FILE-NAME], --disc-fingerprint ROOT [VOLUME-LABEL], --preset-list [ID], --hevc-av1-inspect FILE, --audio-master-check FILE, --batch-queue-status [CHECKPOINT], --scene-qc-summary SOURCE, --bdmv-scan ROOT.".into())
 }
}
