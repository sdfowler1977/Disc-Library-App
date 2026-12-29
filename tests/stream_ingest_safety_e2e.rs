//! Deterministic E2E regression tests verifying collision-safe, symlink-safe,
//! traversal-safe atomic writes across `stream_ingest` radio track, podcast
//! feed episode, and podcast subscription sync writers.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use disc_library::stream_ingest::{
    capture_podcast_feed, capture_radio_stream, PodcastSubscription, PodcastSubscriptions,
};

struct TempRoot(PathBuf);

impl TempRoot {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "stream-ingest-safe-{tag}-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp root");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn spawn_http_routes(
    routes: HashMap<String, Vec<u8>>,
    max_requests: usize,
) -> (u16, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let path = req
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("/");
            if let Some(body) = routes.get(path) {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(body);
            } else {
                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
            }
        }
    });
    (port, handle)
}

fn build_icy_block(stream_title: &str) -> Vec<u8> {
    let raw = format!("StreamTitle='{stream_title}';");
    let blocks = raw.len().div_ceil(16);
    let mut out = vec![blocks as u8];
    out.extend_from_slice(raw.as_bytes());
    out.resize(1 + blocks * 16, 0);
    out
}

fn spawn_icy_radio_server(max_requests: usize) -> (u16, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut req = [0u8; 1024];
            let _ = stream.read(&mut req);
            let mut resp = Vec::new();
            resp.extend_from_slice(
                b"ICY 200 OK\r\nicy-name: Safe Radio FM\r\nicy-genre: Jazz\r\nicy-br: 192\r\nicy-metaint: 16\r\ncontent-type: audio/mpeg\r\n\r\n",
            );
            resp.extend_from_slice(&[0x11u8; 16]);
            resp.extend_from_slice(&build_icy_block("Miles Davis - So What"));
            resp.extend_from_slice(&[0xAAu8; 16]);
            resp.push(0);
            let _ = stream.write_all(&resp);
        }
    });
    (port, handle)
}

#[test]
fn radio_track_writer_rejects_parent_traversal_existing_files_hardlinks_and_symlinks() {
    let tmp = TempRoot::new("radio");
    let stop = AtomicBool::new(false);

    // 1. '..' traversal in library_root is rejected immediately before connecting.
    let bad_root = tmp.path().join("nested").join("..").join("escaped");
    let err = capture_radio_stream(
        "http://127.0.0.1:9/radio.mp3",
        &bad_root,
        "Safe Radio FM",
        None,
        None,
        Duration::from_secs(2),
        &[],
        &stop,
    )
    .expect_err("radio writer must reject '..' library_root");
    assert!(err.contains(".."), "error must mention '..': {err}");
    assert!(!tmp.path().join("escaped").exists());

    // 2. Pre-existing target file MUST NOT be overwritten.
    let station_dir = tmp.path().join("Radio").join("Safe Radio FM");
    fs::create_dir_all(&station_dir).expect("create station dir");
    let existing = station_dir.join("01 - Safe Radio FM.mp3");
    let sentinel = b"EXISTING_RADIO_TRACK_SENTINEL";
    fs::write(&existing, sentinel).expect("write sentinel");

    let (port, srv) = spawn_icy_radio_server(2);
    let err = capture_radio_stream(
        &format!("http://127.0.0.1:{port}/radio.mp3"),
        tmp.path(),
        "Fallback FM",
        None,
        None,
        Duration::from_secs(5),
        &[],
        &stop,
    )
    .expect_err("radio writer must refuse existing track file");
    assert!(
        err.to_ascii_lowercase().contains("overwrite")
            || err.to_ascii_lowercase().contains("exist"),
        "unexpected error: {err}"
    );
    assert_eq!(
        fs::read(&existing).unwrap(),
        sentinel,
        "existing radio track bytes must remain untouched"
    );

    // 3. Hardlinked target file MUST NOT be overwritten.
    fs::remove_file(&existing).expect("remove sentinel");
    let origin = tmp.path().join("radio-hardlink-origin.mp3");
    let hl_sentinel = b"HARDLINK_RADIO_SENTINEL";
    fs::write(&origin, hl_sentinel).expect("write hardlink origin");
    fs::hard_link(&origin, &existing).expect("create hardlink");

    let err = capture_radio_stream(
        &format!("http://127.0.0.1:{port}/radio.mp3"),
        tmp.path(),
        "Fallback FM",
        None,
        None,
        Duration::from_secs(5),
        &[],
        &stop,
    )
    .expect_err("radio writer must refuse hardlink target");
    assert!(
        err.to_ascii_lowercase().contains("overwrite")
            || err.to_ascii_lowercase().contains("hardlink")
            || err.to_ascii_lowercase().contains("exist"),
        "unexpected error: {err}"
    );
    assert_eq!(fs::read(&origin).unwrap(), hl_sentinel);
    srv.join().unwrap();

    // 4. Symlink target MUST NOT be followed when OS permits symlinks.
    fs::remove_file(&existing).expect("remove hardlink");
    let victim = tmp.path().join("radio-symlink-victim.mp3");
    let sym_sentinel = b"SYMLINK_RADIO_VICTIM";
    fs::write(&victim, sym_sentinel).expect("write victim");
    #[cfg(unix)]
    let sym_ok = std::os::unix::fs::symlink(&victim, &existing).is_ok();
    #[cfg(windows)]
    let sym_ok = std::os::windows::fs::symlink_file(&victim, &existing).is_ok();
    if sym_ok {
        let (port2, srv2) = spawn_icy_radio_server(1);
        let err = capture_radio_stream(
            &format!("http://127.0.0.1:{port2}/radio.mp3"),
            tmp.path(),
            "Fallback FM",
            None,
            None,
            Duration::from_secs(5),
            &[],
            &stop,
        )
        .expect_err("radio writer must refuse symlink target");
        assert!(
            err.to_ascii_lowercase().contains("symbolic link")
                || err.to_ascii_lowercase().contains("symlink"),
            "unexpected symlink error: {err}"
        );
        assert_eq!(fs::read(&victim).unwrap(), sym_sentinel);
        srv2.join().unwrap();
    }
}

#[test]
fn podcast_feed_and_subscription_sync_reject_parent_traversal_existing_files_hardlinks_and_symlinks(
) {
    let tmp = TempRoot::new("podcast");
    let stop = AtomicBool::new(false);

    let rss = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Safe Podcast</title>
    <item>
      <title>Episode One</title>
      <enclosure url="/ep1.mp3" type="audio/mpeg" length="10"/>
    </item>
  </channel>
</rss>"#;

    // 1. '..' traversal rejected immediately on both capture_podcast_feed and sync_one.
    let bad_root = tmp.path().join("nested").join("..").join("escaped-pod");
    let err = capture_podcast_feed(
        "http://127.0.0.1:9/feed.rss",
        &bad_root,
        None,
        Duration::from_secs(2),
        &[],
        &stop,
    )
    .expect_err("capture_podcast_feed must reject '..' library_root");
    assert!(err.contains(".."), "error must mention '..': {err}");
    assert!(!tmp.path().join("escaped-pod").exists());

    let mut bad_subs = PodcastSubscriptions::default();
    bad_subs
        .subscribe(PodcastSubscription {
            id: "bad-sub".into(),
            title: "Safe Podcast".into(),
            feed_url: "http://127.0.0.1:9/feed.rss".into(),
            library_root: bad_root,
            auto_download: true,
            max_episodes_per_sync: 5,
            sync_interval_secs: 60,
            seen_enclosures: Vec::new(),
            last_sync_epoch_secs: None,
        })
        .unwrap();
    let sync_trav_err = bad_subs
        .sync_one("bad-sub", 1000, Duration::from_secs(2), &stop, None)
        .expect_err("sync_one must reject '..' library_root");
    assert!(
        sync_trav_err.contains(".."),
        "sync_one error must mention '..': {sync_trav_err}"
    );
    assert!(!tmp.path().join("escaped-pod").exists());

    // 2. Existing episode file refused by both capture_podcast_feed and PodcastSubscriptions::sync_one.
    let show_dir = tmp.path().join("Podcasts").join("Safe Podcast");
    fs::create_dir_all(&show_dir).expect("create show dir");
    let ep_path = show_dir.join("01 - Episode One.mp3");
    let sentinel = b"EXISTING_PODCAST_EPISODE_SENTINEL";
    fs::write(&ep_path, sentinel).expect("write existing episode sentinel");

    let mut routes = HashMap::new();
    routes.insert("/feed.rss".into(), rss.as_bytes().to_vec());
    routes.insert("/ep1.mp3".into(), b"NEW_DATA_0".to_vec());
    let (port, srv) = spawn_http_routes(routes.clone(), 4);
    let feed_url = format!("http://127.0.0.1:{port}/feed.rss");

    let feed_err = capture_podcast_feed(
        &feed_url,
        tmp.path(),
        None,
        Duration::from_secs(5),
        &[],
        &stop,
    )
    .expect_err("capture_podcast_feed must refuse existing episode file");
    assert!(
        feed_err.to_ascii_lowercase().contains("overwrite")
            || feed_err.to_ascii_lowercase().contains("exist"),
        "unexpected error: {feed_err}"
    );
    assert_eq!(fs::read(&ep_path).unwrap(), sentinel);

    let mut subs = PodcastSubscriptions::default();
    subs.subscribe(PodcastSubscription {
        id: "safe-pod".into(),
        title: "Safe Podcast".into(),
        feed_url: feed_url.clone(),
        library_root: tmp.path().to_path_buf(),
        auto_download: true,
        max_episodes_per_sync: 5,
        sync_interval_secs: 60,
        seen_enclosures: Vec::new(),
        last_sync_epoch_secs: None,
    })
    .unwrap();
    let sync_err = subs
        .sync_one("safe-pod", 1000, Duration::from_secs(5), &stop, None)
        .expect_err("sync_one must refuse existing episode file");
    assert!(
        sync_err.to_ascii_lowercase().contains("overwrite")
            || sync_err.to_ascii_lowercase().contains("exist"),
        "unexpected sync_one error: {sync_err}"
    );
    assert_eq!(fs::read(&ep_path).unwrap(), sentinel);
    assert!(
        subs.subscriptions[0].seen_enclosures.is_empty(),
        "failed sync must not mark enclosure as seen"
    );

    // 3. Hardlink target refused by both capture_podcast_feed and sync_one.
    fs::remove_file(&ep_path).expect("remove sentinel");
    let hl_origin = tmp.path().join("pod-hardlink-origin.mp3");
    let hl_sentinel = b"HARDLINK_PODCAST_SENTINEL";
    fs::write(&hl_origin, hl_sentinel).expect("write hardlink origin");
    fs::hard_link(&hl_origin, &ep_path).expect("create hardlink");

    let _ = capture_podcast_feed(
        &feed_url,
        tmp.path(),
        None,
        Duration::from_secs(5),
        &[],
        &stop,
    )
    .expect_err("capture_podcast_feed must refuse hardlink target");
    assert_eq!(fs::read(&hl_origin).unwrap(), hl_sentinel);

    let _ = subs
        .sync_one("safe-pod", 1001, Duration::from_secs(5), &stop, None)
        .expect_err("sync_one must refuse hardlink target");
    assert_eq!(fs::read(&hl_origin).unwrap(), hl_sentinel);
    srv.join().unwrap();

    // 4. Symlink target refused by both writers when OS permits symlinks.
    fs::remove_file(&ep_path).expect("remove hardlink");
    let victim = tmp.path().join("pod-symlink-victim.mp3");
    let sym_sentinel = b"SYMLINK_PODCAST_VICTIM";
    fs::write(&victim, sym_sentinel).expect("write victim");
    #[cfg(unix)]
    let sym_ok = std::os::unix::fs::symlink(&victim, &ep_path).is_ok();
    #[cfg(windows)]
    let sym_ok = std::os::windows::fs::symlink_file(&victim, &ep_path).is_ok();
    if sym_ok {
        let (port2, srv2) = spawn_http_routes(routes, 2);
        let feed_url2 = format!("http://127.0.0.1:{port2}/feed.rss");
        let _ = capture_podcast_feed(
            &feed_url2,
            tmp.path(),
            None,
            Duration::from_secs(5),
            &[],
            &stop,
        )
        .expect_err("capture_podcast_feed must refuse symlink target");
        assert_eq!(fs::read(&victim).unwrap(), sym_sentinel);

        subs.subscriptions[0].feed_url = feed_url2;
        let _ = subs
            .sync_one("safe-pod", 1002, Duration::from_secs(5), &stop, None)
            .expect_err("sync_one must refuse symlink target");
        assert_eq!(fs::read(&victim).unwrap(), sym_sentinel);
        srv2.join().unwrap();
    }
}
