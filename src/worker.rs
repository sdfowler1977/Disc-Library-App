//! Stand-alone Rust Linux companion. Mounted optical media, plus an optional
//! bridge to an existing local AI workflow. No shell, uploads or installers.
#![allow(dead_code)]
#[path = "../crates/disc-os-ffi/src/disc.rs"]
mod disc;
use disc::*;
use std::{
    fs::{self, File},
    io::{Read, Write},
    net::TcpStream,
    path::Path,
    thread,
    time::{Duration, Instant},
};
fn call(port: u16, path: &str, payload: Option<&str>) -> R<String> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).msg()?;
    s.set_read_timeout(Some(Duration::from_secs(30))).msg()?;
    s.set_write_timeout(Some(Duration::from_secs(30))).msg()?;
    let method = if payload.is_some() { "POST" } else { "GET" };
    let val = payload.unwrap_or("");
    write!(s,"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{val}",val.len()).msg()?;
    let mut raw = String::new();
    s.take(4 * 1024 * 1024).read_to_string(&mut raw).msg()?;
    let (head, b) = raw
        .split_once("\r\n\r\n")
        .ok_or("Incomplete local HTTP response")?;
    if !head.lines().next().unwrap_or("").contains(" 200 ") {
        return Err(format!(
            "Workflow request failed: {}",
            head.lines().next().unwrap_or("")
        ));
    }
    Ok(b.to_owned())
}
fn token<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let rest = s
        .split_once(&format!("\"{key}\""))?
        .1
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    if let Some(quoted) = rest.strip_prefix('"') {
        quoted.split('"').next()
    } else {
        rest.split([',', '}', ']']).next().map(str::trim)
    }
}
fn mark(p: &Path, msg: &str) -> R<()> {
    let mut f = File::create_new(p).msg()?;
    f.write_all(msg.as_bytes()).msg()?;
    f.sync_all().msg()
}
fn escape(path: &Path) -> R<String> {
    let s = path.to_str().ok_or("Use UTF-8 paths")?;
    if s.chars().any(char::is_control) {
        return Err("Invalid path".into());
    }
    Ok(s.replace('\\', "\\\\").replace('"', "\\\""))
}
fn submit(job: &Path, workflow: &str, port: u16) -> R<()> {
    let config = fs::read_to_string(job.join("request.json")).msg()?;
    let read = |k| {
        token(&config, k)
            .and_then(|x| x.parse::<u32>().ok())
            .filter(|v| (16..=4096).contains(v))
            .ok_or("Bad frame size")
    };
    let (w, h) = (read("width")?, read("height")?);
    let input = job.join("input.mp4");
    let output = job.join("result.mp4");
    if !input.symlink_metadata().msg()?.is_file() || output.exists() {
        return Err("Missing input or output already exists".into());
    }
    let graph = workflow
        .replace("{{input}}", &escape(&input)?)
        .replace("{{output}}", &escape(&output)?)
        .replace("\"{{width}}\"", &w.to_string())
        .replace("\"{{height}}\"", &h.to_string());
    let resp = call(port, "/prompt", Some(&format!("{{\"prompt\":{graph}}}")))?;
    let id = token(&resp, "prompt_id")
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 128
                && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
        .ok_or("Workflow server returned no prompt ID")?;
    mark(&job.join("running"), id)?;
    let start = Instant::now();
    while start.elapsed().as_secs() < 7 * 86400 {
        thread::sleep(Duration::from_secs(3));
        if job.join("cancel").exists() {
            return Err("Stopped waiting. The already submitted workflow may continue.".into());
        }
        let history = call(port, &format!("/history/{id}"), None)?;
        match token(&history, "status_str") {
            Some("success") => {
                if !output.symlink_metadata().msg()?.is_file()
                    || output.metadata().msg()?.len() <= 1024
                {
                    return Err("No result.mp4 written by the workflow".into());
                }
                return mark(&job.join("complete"), id);
            }
            Some("error") => {
                return Err("Workflow failed. Inspect the local workflow server.".into())
            }
            _ => {}
        }
    }
    Err("Workflow timed out".into())
}
fn serve(root: &Path, workflow: &Path, port: u16, once: bool) -> R<()> {
    let root = root.canonicalize().msg()?;
    let graph = fs::read_to_string(workflow).msg()?;
    if !graph.contains("{{input}}") || !graph.contains("{{output}}") {
        return Err(
            "Use an API-format graph with {{input}} and {{output}} path placeholders.".into(),
        );
    }
    loop {
        for entry in fs::read_dir(&root).msg()?.flatten() {
            let id = entry.file_name().to_string_lossy().to_string();
            if !entry.file_type().msg()?.is_dir()
                || !id.bytes().all(|c| c.is_ascii_digit() || c == b'-')
            {
                continue;
            }
            let p = entry.path();
            if !p.join("request.json").is_file()
                || ["cancel", "complete", "failed", "running"]
                    .iter()
                    .any(|s| p.join(s).exists())
                || fs::create_dir(p.join("claim")).is_err()
            {
                continue;
            }
            println!("Processing {id} on local port {port}");
            if let Err(e) = submit(&p, &graph, port) {
                let _ = mark(&p.join("failed"), &e);
                if once {
                    return Err(e);
                }
                eprintln!("{e}")
            } else {
                println!("Completed {id}")
            }
            if once {
                return Ok(());
            }
        }
        if once {
            return Err("No pending requests".into());
        }
        thread::sleep(Duration::from_secs(4))
    }
}
fn run() -> R<()> {
    let a = std::env::args().collect::<Vec<_>>();
    let arg = |i: usize| a.get(i).map(String::as_str).ok_or("Missing argument");
    match arg(1).unwrap_or("help"){
 "--scan"=>{for(i,t)in scan(Path::new(arg(2)?))?.iter().enumerate(){println!("{}  {}",i+1,t.summary())}},
 "--stage"=>{let list=scan(Path::new(arg(2)?))?;if review(&list)&&a.len()<6{return Err("Check --scan and specify a feature number.".into())}
 let index=a.get(5).map(|v|v.parse::<usize>().unwrap_or(0)).unwrap_or(1);let t=list.get(index.checked_sub(1).ok_or("Feature numbers start at 1")?).ok_or("Unknown feature")?;
 if t.ext=="m2ts"&&t.parts.len()!=1{return Err("Requires a joined video file".into())}
 let name=clean(arg(4)?);if name.is_empty(){return Err("Provide a movie title".into())}
 let dir=Path::new(arg(3)?);let part=dir.join(format!(".{name}.part"));let end=dir.join(format!("{name}.{}",t.ext));if end.exists(){return Err("Recording already exists".into())}
 let mut now=Instant::now();stage(t,&part,|_,v|{if now.elapsed().as_secs()>=1{println!("{v}");now=Instant::now()}Ok(())})?;
 // Publish without replacing even if another machine wins the race.
 #[cfg(target_os="linux")]{
 use std::os::unix::ffi::OsStrExt;use std::ffi::CString;
 extern "C"{fn syscall(n:i64,...)->i64;}
 let c=|p:&Path|CString::new(p.as_os_str().as_bytes()).map_err(|e|e.to_string());
 let (a,b)=(c(&part)?,c(&end)?);if unsafe{syscall(316,-100i64,a.as_ptr(),-100i64,b.as_ptr(),1i64)}!=0{return Err(std::io::Error::last_os_error().to_string())}
 }
 #[cfg(not(target_os="linux"))]fs::rename(part,&end).msg()?;
 println!("{}",end.display())},
 "--worker"|"--once"=>serve(Path::new(arg(2)?),Path::new(arg(3)?),arg(4)?.parse().map_err(|_|"Invalid local port")?,a[1]=="--once")?,
 _=>println!("Disc Library companion\n--scan MOUNT\n--stage MOUNT INTAKE 'Movie (Year)' [FEATURE]\n--worker EXCHANGE API_GRAPH.json LOCAL_PORT\n--once EXCHANGE API_GRAPH.json LOCAL_PORT")
 }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workflow_api_round_trip() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        // Unique per call: PID plus a timestamp and a process-wide counter, so
        // two calls in one process or concurrent processes never share a root.
        static WORKER_TEST_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "movie-worker-test-{}-{}-{}",
            std::process::id(),
            nonce,
            WORKER_TEST_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let job = root.join("12345-1");
        fs::create_dir(&job).unwrap();
        fs::write(job.join("input.mp4"), [3; 4096]).unwrap();
        mark(&job.join("request.json"), r#"{"width":1920,"height":1080}"#).unwrap();
        let graph = root.join("graph.json");
        mark(&graph,r#"{"1":{"inputs":{"in":"{{input}}","out":"{{output}}","w":"{{width}}","h":"{{height}}"}}}"#).unwrap();
        let movie = job.clone();
        let fake = thread::spawn(move || {
            for i in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let mut msg = String::new();
                let mut b = [0; 1024];
                loop {
                    let n = s.read(&mut b).unwrap();
                    if n == 0 {
                        break;
                    }
                    msg += std::str::from_utf8(&b[..n]).unwrap();
                    if msg.contains("\r\n\r\n") && (i == 1 || msg.ends_with('}')) {
                        break;
                    }
                }
                let reply = if i == 0 {
                    assert!(msg.contains("POST /prompt "));
                    assert!(msg.contains("input.mp4") && msg.contains("\"w\":1920"));
                    r#"{"prompt_id":"fake-id"}"#
                } else {
                    assert!(msg.contains("GET /history/fake-id "));
                    fs::write(movie.join("result.mp4"), [0; 4096]).unwrap();
                    r#"{"fake-id":{"status":{"status_str":"success"}}}"#
                };
                write!(
                    s,
                    "HTTP/1.0 200 OK\r\nContent-Length: {}\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
            }
        });
        serve(&root, &graph, port, true).unwrap();
        fake.join().unwrap();
        assert!(job.join("complete").is_file());
        fs::remove_dir_all(&root).unwrap();
    }
}
