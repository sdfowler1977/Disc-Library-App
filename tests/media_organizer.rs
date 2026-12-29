//! Checks for the media library organizer: the rule-based auto-tagger, the
//! canonical name normalizer, duplicate grouping and quality ranking, the
//! watch-folder stability gate, the batch transcode matrix and the catalog
//! round trip.
//!
//! The checks prove: movie, series and music names auto-tag into the
//! identity and delivery facts they state; the canonical name rebuilds the
//! identity and drops every delivery fact, and is idempotent; copies of one
//! identity group across containers and letter case and rank by measured
//! facts, so the higher quality copy is the upgrade; the watch scheduler
//! enqueues a file only after it is unchanged across the stability window,
//! honours the poll interval, drops changed and gone files, and caps
//! nothing; the batch matrix plans one job per keeper per unmet preset; and
//! the catalog round-trips through a readable format marker while carrying
//! no host, user, machine, author or clock field and no path at all.
//!
//! The module is included by path so it is tested standalone, exactly as it
//! ships, without the product's module tree.

#[path = "../src/media_organizer.rs"]
mod media_organizer;

use media_organizer::{
    auto_tag, auto_tag_stem, canonical_stem, compare_quality, identity_key, is_media,
    is_reserved_disc_structure, is_upgrade, normalized_file_name, plan_batch, preset_satisfies,
    HdrFormat, IngestScheduler, MediaCatalog, MediaKind, ObservedFile, Preset, QualityFacts,
    VideoCodec, WatchFolder, WatchPolicy, CATALOG_FORMAT,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn seconds(value: u64) -> u64 {
    value * 1_000_000_000
}

fn duration_seconds(value: u64) -> Duration {
    Duration::from_secs(value)
}

fn preset(
    name: &str,
    height: u32,
    codec: VideoCodec,
    bitrate: u32,
    channels: u32,
    hdr: HdrFormat,
) -> Preset {
    Preset {
        name: name.to_owned(),
        height,
        video_codec: codec,
        bitrate_kbps: bitrate,
        audio_channels: channels,
        hdr,
    }
}

fn policy(poll: u64, window: u64, target: Preset) -> WatchPolicy {
    WatchPolicy {
        poll_interval: duration_seconds(poll),
        stability_window: duration_seconds(window),
        target,
    }
}

fn folder(root: &str, watch_policy: WatchPolicy) -> WatchFolder {
    WatchFolder {
        root: PathBuf::from(root),
        policy: watch_policy,
    }
}

fn observed(path: &str, size: u64, modified: u64) -> ObservedFile {
    ObservedFile {
        path: PathBuf::from(path),
        size_bytes: size,
        modified_ns: modified,
    }
}

fn facts(
    size: u64,
    height: Option<u32>,
    bitrate: Option<u64>,
    codec: Option<VideoCodec>,
    channels: Option<u32>,
    hdr: Option<HdrFormat>,
) -> QualityFacts {
    QualityFacts {
        size_bytes: size,
        height,
        bitrate_kbps: bitrate,
        video_codec: codec,
        audio_channels: channels,
        hdr,
    }
}

struct TempDir {
    path: PathBuf,
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

impl TempDir {
    fn new(label: &str) -> TempDir {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("media-organizer-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// The auto-tagger
// ---------------------------------------------------------------------------

#[test]
fn movie_names_auto_tag_title_year_resolution_hdr_codec_and_channels() {
    // The full statement: title, year, resolution, Dolby Vision (the
    // highest specific HDR marker in the name), codec and five point one.
    let tags = auto_tag_stem("Movie.Name.2019.2160p.DV.HDR10+.x265.DDP5.1-GROUP");
    assert_eq!(tags.kind, MediaKind::Movie);
    assert_eq!(tags.title.as_deref(), Some("Movie Name"));
    assert_eq!(tags.year, Some(2019));
    assert_eq!(tags.resolution, Some(2160));
    assert_eq!(tags.hdr, Some(HdrFormat::DolbyVision));
    assert_eq!(tags.video_codec, Some(VideoCodec::Hevc));
    assert_eq!(tags.audio_channels, Some(6));
    assert_eq!(tags.season, None);
    assert_eq!(tags.episode, None);
    assert_eq!(tags.artist, None);
    assert_eq!(tags.album, None);
    assert_eq!(tags.track, None);

    // HDR10, H.264 and two point zero.
    let tags = auto_tag_stem("Some.Movie.2020.1080p.HDR.x264.AC3.2.0");
    assert_eq!(tags.kind, MediaKind::Movie);
    assert_eq!(tags.title.as_deref(), Some("Some Movie"));
    assert_eq!(tags.year, Some(2020));
    assert_eq!(tags.resolution, Some(1080));
    assert_eq!(tags.hdr, Some(HdrFormat::Hdr10));
    assert_eq!(tags.video_codec, Some(VideoCodec::H264));
    assert_eq!(tags.audio_channels, Some(2));

    // The bare `1080` of a resolution is not a year, and the `HDR10+`
    // marker wins over the plain `HDR` marker beside it.
    let tags = auto_tag_stem("Another.Movie.1080p.HDR10.x265");
    assert_eq!(tags.year, None);
    assert_eq!(tags.resolution, Some(1080));
    assert_eq!(tags.hdr, Some(HdrFormat::Hdr10));
    let tags = auto_tag_stem("Yet.Another.Movie.1080p.HDR10+.x265");
    assert_eq!(tags.hdr, Some(HdrFormat::Hdr10Plus));

    // A name that states nothing but a title.
    let tags = auto_tag_stem("Film.With.No.Tags");
    assert_eq!(tags.kind, MediaKind::Movie);
    assert_eq!(tags.title.as_deref(), Some("Film With No Tags"));
    assert_eq!(tags.year, None);
    assert_eq!(tags.resolution, None);
    assert_eq!(tags.hdr, None);
    assert_eq!(tags.video_codec, None);
    assert_eq!(tags.audio_channels, None);

    // The `4k` marker is 2160, and the audio marker words do not leak into
    // the title.
    let tags = auto_tag_stem("Big.Movie.4k.TrueHD.Atmos.7.1.x265");
    assert_eq!(tags.resolution, Some(2160));
    assert_eq!(tags.audio_channels, Some(8));
    assert_eq!(tags.title.as_deref(), Some("Big Movie"));

    // The auto-tagger reads a path by its file name.
    let tags = auto_tag(Path::new("/some/folder/Movie.Name.2019.1080p.x264.mkv"));
    assert_eq!(tags.title.as_deref(), Some("Movie Name"));
    assert_eq!(tags.year, Some(2019));
    assert_eq!(tags.resolution, Some(1080));
    assert_eq!(tags.video_codec, Some(VideoCodec::H264));

    // The media extension rule.
    assert!(is_media(Path::new("a.mkv")));
    assert!(is_media(Path::new("A.MP4")));
    assert!(is_media(Path::new("a.flac")));
    assert!(!is_media(Path::new("notes.txt")));
    assert!(!is_media(Path::new("a.exe")));
}

#[test]
fn series_names_auto_tag_show_season_episode() {
    // The standard marker.
    let tags = auto_tag_stem("Show.Name.S02E05.1080p.BluRay.x264-GROUP");
    assert_eq!(tags.kind, MediaKind::Series);
    assert_eq!(tags.title.as_deref(), Some("Show Name"));
    assert_eq!(tags.season, Some(2));
    assert_eq!(tags.episode, Some(5));
    assert_eq!(tags.resolution, Some(1080));
    assert_eq!(tags.video_codec, Some(VideoCodec::H264));

    // The split marker form and the `1x05` form.
    let tags = auto_tag_stem("show-name_s02_e05_720p_x265");
    assert_eq!(tags.kind, MediaKind::Series);
    assert_eq!(tags.title.as_deref(), Some("show name"));
    assert_eq!(tags.season, Some(2));
    assert_eq!(tags.episode, Some(5));
    assert_eq!(tags.resolution, Some(720));
    assert_eq!(tags.video_codec, Some(VideoCodec::Hevc));

    let tags = auto_tag_stem("Show.Name.1x02.720p.WEB-DL.x264");
    assert_eq!(tags.kind, MediaKind::Series);
    assert_eq!(tags.title.as_deref(), Some("Show Name"));
    assert_eq!(tags.season, Some(1));
    assert_eq!(tags.episode, Some(2));

    // A dash before the marker is a separator, not a music segment.
    let tags = auto_tag_stem("Show - S01E02");
    assert_eq!(tags.kind, MediaKind::Series);
    assert_eq!(tags.title.as_deref(), Some("Show"));
    assert_eq!(tags.season, Some(1));
    assert_eq!(tags.episode, Some(2));

    // A resolution token before the show name does not enter the title.
    let tags = auto_tag_stem("1080p.Show.Name.S02E05.x264");
    assert_eq!(tags.title.as_deref(), Some("Show Name"));
    assert_eq!(tags.season, Some(2));
    assert_eq!(tags.episode, Some(5));
}

#[test]
fn music_names_auto_tag_artist_album_track() {
    // The full statement: artist, album, track and title.
    let tags = auto_tag_stem("Artist.Name - Album.Title - 05 - Track.Title");
    assert_eq!(tags.kind, MediaKind::Music);
    assert_eq!(tags.artist.as_deref(), Some("Artist Name"));
    assert_eq!(tags.album.as_deref(), Some("Album Title"));
    assert_eq!(tags.track, Some(5));
    assert_eq!(tags.title.as_deref(), Some("Track Title"));
    assert_eq!(tags.season, None);
    assert_eq!(tags.episode, None);

    // No album.
    let tags = auto_tag_stem("Artist - 03 - Song");
    assert_eq!(tags.kind, MediaKind::Music);
    assert_eq!(tags.artist.as_deref(), Some("Artist"));
    assert_eq!(tags.album, None);
    assert_eq!(tags.track, Some(3));
    assert_eq!(tags.title.as_deref(), Some("Song"));

    // No artist.
    let tags = auto_tag_stem("07 - Song");
    assert_eq!(tags.kind, MediaKind::Music);
    assert_eq!(tags.artist, None);
    assert_eq!(tags.track, Some(7));
    assert_eq!(tags.title.as_deref(), Some("Song"));

    // The track number shares its segment with the title.
    let tags = auto_tag_stem("07 Song");
    assert_eq!(tags.kind, MediaKind::Music);
    assert_eq!(tags.artist, None);
    assert_eq!(tags.track, Some(7));
    assert_eq!(tags.title.as_deref(), Some("Song"));

    // A bracketed format tag does not enter the identity.
    let tags = auto_tag_stem("[FLAC] Artist - Album - 05 - Track");
    assert_eq!(tags.kind, MediaKind::Music);
    assert_eq!(tags.artist.as_deref(), Some("Artist"));
    assert_eq!(tags.album.as_deref(), Some("Album"));
    assert_eq!(tags.track, Some(5));
    assert_eq!(tags.title.as_deref(), Some("Track"));

    // A four digit number is a year, not a track: the name stays a movie.
    let tags = auto_tag_stem("Documentary - 2019");
    assert_eq!(tags.kind, MediaKind::Movie);
    assert_eq!(tags.year, Some(2019));
}

// ---------------------------------------------------------------------------
// The path normalizer
// ---------------------------------------------------------------------------

#[test]
fn the_normalizer_rebuilds_canonical_names_and_is_idempotent() {
    // A movie name keeps its identity and loses every delivery fact.
    let messy = Path::new("Movie.Name.2019.2160p.DV.HDR10+.x265.DDP5.1-GROUP.MKV");
    assert_eq!(normalized_file_name(messy), "Movie Name - (2019).mkv");

    // A series name carries the season-episode marker.
    let messy = Path::new("Show.Name.S02E05.1080p.BluRay.x264-GROUP.mkv");
    assert_eq!(normalized_file_name(messy), "Show Name - S02E05.mkv");

    // A music name carries artist, album and track.
    let messy = Path::new("Artist.Name - Album.Title - 05 - Track.Title.flac");
    assert_eq!(
        normalized_file_name(messy),
        "Artist Name - Album Title - 05 - Track Title.flac"
    );

    // A name without an extension keeps no extension.
    let tags = auto_tag_stem("Plain.Movie.1080p.x264");
    assert_eq!(canonical_stem(&tags), "Plain Movie");

    // The normalizer is idempotent: normalizing a canonical name gives the
    // same name back.
    for name in [
        "Movie Name - (2019).mkv",
        "Show Name - S02E05.mkv",
        "Artist Name - Album Title - 05 - Track Title.flac",
        "Plain Movie.mkv",
    ] {
        let once = normalized_file_name(Path::new(name));
        let twice = normalized_file_name(Path::new(&once));
        assert_eq!(once, twice, "the normalizer is not idempotent for {name:?}");
    }

    // The canonical stem carries the identity and no delivery fact.
    let tags = auto_tag_stem("Show.Name.S02E05.1080p.BluRay.x264-GROUP");
    assert_eq!(canonical_stem(&tags), "Show Name - S02E05");
    let tags = auto_tag_stem("Artist - 03 - Song");
    assert_eq!(canonical_stem(&tags), "Artist - 03 - Song");
}

// ---------------------------------------------------------------------------
// Duplicate grouping and quality ranking
// ---------------------------------------------------------------------------

#[test]
fn identity_keys_are_stable_and_identity_bound() {
    let tags = auto_tag_stem("Show.Name.S01E02.1080p.x264");
    let same = auto_tag_stem("SHOW.NAME.S01E02.2160p.x265");
    let other_season = auto_tag_stem("Show.Name.S01E03.1080p.x264");
    let other_year = auto_tag_stem("Movie.Name.2020.1080p.x264");
    let this_year = auto_tag_stem("Movie.Name.2019.1080p.x264");

    assert_eq!(identity_key(&tags), identity_key(&same));
    assert_ne!(identity_key(&tags), identity_key(&other_season));
    assert_ne!(identity_key(&this_year), identity_key(&other_year));

    // The delivery facts are not the identity: two names that differ only
    // in resolution, codec, HDR and channels carry one key.
    let a = auto_tag_stem("Movie.Name.1080p.x264");
    let b = auto_tag_stem("Movie.Name.2160p.x265.DV.5.1");
    assert_eq!(identity_key(&a), identity_key(&b));

    // The key is stable across runs.
    for _ in 0..10 {
        assert_eq!(
            identity_key(&tags),
            identity_key(&auto_tag_stem("Show.Name.S01E02.1080p.x264"))
        );
    }
}

#[test]
fn duplicate_detection_groups_copies_of_one_identity() {
    let mut catalog = MediaCatalog::new();
    catalog
        .add(
            "Show.Name.S01E02.1080p.x264.mkv",
            auto_tag_stem("Show.Name.S01E02.1080p.x264"),
            Some(facts(
                4_000_000_000,
                Some(1080),
                Some(4_000),
                Some(VideoCodec::H264),
                Some(2),
                None,
            )),
        )
        .unwrap();
    // The same identity in another container, another letter case and
    // another resolution: one duplicate group.
    catalog
        .add(
            "show_name_s01e02_2160p_x265.mkv",
            auto_tag_stem("show_name_s01e02_2160p_x265"),
            Some(facts(
                8_000_000_000,
                Some(2160),
                Some(8_000),
                Some(VideoCodec::Hevc),
                Some(6),
                Some(HdrFormat::Hdr10),
            )),
        )
        .unwrap();
    // An unrelated movie: its own group of one.
    catalog
        .add(
            "Other.Movie.2019.1080p.x264.mkv",
            auto_tag_stem("Other.Movie.2019.1080p.x264"),
            Some(facts(
                3_000_000_000,
                Some(1080),
                Some(3_000),
                Some(VideoCodec::H264),
                Some(2),
                None,
            )),
        )
        .unwrap();

    let groups = catalog.duplicate_groups();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].entries.len(), 2);
    // The group carries the identity every entry in it states.
    assert_eq!(
        groups[0].key,
        identity_key(&auto_tag_stem("Show.Name.S01E02.1080p.x264"))
    );
    // The higher quality copy is the keeper.
    assert_eq!(
        groups[0].keeper().file_name,
        "show_name_s01e02_2160p_x265.mkv"
    );

    // Adding the same name twice replaces the entry instead of
    // duplicating it.
    let before = catalog.len();
    catalog
        .add(
            "show_name_s01e02_2160p_x265.mkv",
            auto_tag_stem("show_name_s01e02_2160p_x265"),
            None,
        )
        .unwrap();
    assert_eq!(catalog.len(), before);

    // A name that carries a directory is refused.
    assert!(catalog
        .add("folder/a.mkv", auto_tag_stem("a"), None)
        .is_err());
    assert!(catalog.add("", auto_tag_stem("a"), None).is_err());

    // Removal goes by identity key and file name, and an empty catalog is
    // recognized as empty.
    let key = identity_key(&auto_tag_stem("Show.Name.S01E02.1080p.x264"));
    assert!(catalog.remove(&key, "show_name_s01e02_2160p_x265.mkv"));
    assert!(!catalog.remove(&key, "show_name_s01e02_2160p_x265.mkv"));
    let mut empty = MediaCatalog::new();
    assert!(empty.is_empty());
    empty.add("a.mkv", auto_tag_stem("A"), None).unwrap();
    assert!(!empty.is_empty());
    let single = identity_key(&auto_tag_stem("A"));
    assert!(empty.remove(&single, "a.mkv"));
    assert!(empty.is_empty());
}

#[test]
fn quality_ranking_keeps_the_higher_quality_copy() {
    // Picture height outranks everything else.
    let high = facts(
        1_000,
        Some(2160),
        Some(1_000),
        Some(VideoCodec::Divx),
        Some(1),
        Some(HdrFormat::Sdr),
    );
    let low = facts(
        9_000_000,
        Some(1080),
        Some(9_000),
        Some(VideoCodec::Av1),
        Some(8),
        Some(HdrFormat::DolbyVision),
    );
    assert!(is_upgrade(&high, &low));
    assert!(!is_upgrade(&low, &high));
    assert_eq!(compare_quality(&high, &low), std::cmp::Ordering::Greater);

    // At equal height the HDR format ranks, then the codec efficiency.
    let dv = facts(
        1_000,
        Some(1080),
        Some(1_000),
        Some(VideoCodec::H264),
        Some(2),
        Some(HdrFormat::DolbyVision),
    );
    let hdr10 = facts(
        1_000,
        Some(1080),
        Some(1_000),
        Some(VideoCodec::H264),
        Some(2),
        Some(HdrFormat::Hdr10),
    );
    assert!(is_upgrade(&dv, &hdr10));
    let av1 = facts(
        1_000,
        Some(1080),
        Some(1_000),
        Some(VideoCodec::Av1),
        Some(2),
        None,
    );
    let hevc = facts(
        1_000,
        Some(1080),
        Some(1_000),
        Some(VideoCodec::Hevc),
        Some(2),
        None,
    );
    let vp9 = facts(
        1_000,
        Some(1080),
        Some(1_000),
        Some(VideoCodec::Vp9),
        Some(2),
        None,
    );
    let h264 = facts(
        1_000,
        Some(1080),
        Some(1_000),
        Some(VideoCodec::H264),
        Some(2),
        None,
    );
    let mpeg2 = facts(
        1_000,
        Some(1080),
        Some(1_000),
        Some(VideoCodec::Mpeg2),
        Some(2),
        None,
    );
    assert!(is_upgrade(&av1, &hevc));
    assert!(is_upgrade(&hevc, &vp9));
    assert!(is_upgrade(&vp9, &h264));
    assert!(is_upgrade(&h264, &mpeg2));

    // Channels, then bitrate, then size break the remaining ties. An
    // absent measurement ranks below every present one.
    let five_one = facts(
        1_000,
        Some(1080),
        Some(1_000),
        Some(VideoCodec::H264),
        Some(6),
        None,
    );
    let stereo = facts(
        1_000,
        Some(1080),
        Some(1_000),
        Some(VideoCodec::H264),
        Some(2),
        None,
    );
    assert!(is_upgrade(&five_one, &stereo));
    let fast = facts(
        1_000,
        Some(1080),
        Some(8_000),
        Some(VideoCodec::H264),
        Some(2),
        None,
    );
    let slow = facts(
        1_000,
        Some(1080),
        Some(4_000),
        Some(VideoCodec::H264),
        Some(2),
        None,
    );
    assert!(is_upgrade(&fast, &slow));
    let big = facts(
        9_000,
        Some(1080),
        Some(4_000),
        Some(VideoCodec::H264),
        Some(2),
        None,
    );
    let small = facts(
        1_000,
        Some(1080),
        Some(4_000),
        Some(VideoCodec::H264),
        Some(2),
        None,
    );
    assert!(is_upgrade(&big, &small));
    assert!(!is_upgrade(&small, &big));

    // A copy with no measurements ranks below a copy that carries them.
    let mut catalog = MediaCatalog::new();
    let tags = auto_tag_stem("Show.Name.S01E02.1080p.x264");
    catalog.add("a.mkv", tags.clone(), None).unwrap();
    catalog
        .add(
            "b.mkv",
            tags,
            Some(facts(1_000, Some(1080), None, None, None, None)),
        )
        .unwrap();
    let groups = catalog.duplicate_groups();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].keeper().file_name, "b.mkv");

    // A complete tie keeps the alphabetically first name.
    let mut catalog = MediaCatalog::new();
    let tags = auto_tag_stem("Show.Name.S01E02.1080p.x264");
    let equal = Some(facts(
        1_000,
        Some(1080),
        Some(4_000),
        Some(VideoCodec::H264),
        Some(2),
        None,
    ));
    catalog.add("zulu.mkv", tags.clone(), equal).unwrap();
    catalog.add("alpha.mkv", tags, equal).unwrap();
    let groups = catalog.duplicate_groups();
    assert_eq!(groups[0].keeper().file_name, "alpha.mkv");
}

// ---------------------------------------------------------------------------
// The watch-folder ingest scheduler
// ---------------------------------------------------------------------------

#[test]
fn watch_folder_ingest_waits_for_stability_and_honours_the_poll_interval() {
    let target = preset(
        "streaming",
        1080,
        VideoCodec::H264,
        4_000,
        2,
        HdrFormat::Sdr,
    );
    let mut scheduler = IngestScheduler::new(vec![folder(
        "/media/inbox",
        policy(60, 120, target.clone()),
    )])
    .unwrap();

    let show = observed("/media/inbox/Show.Name.S01E02.1080p.x264.mkv", 100, 111);
    let show_changed = observed("/media/inbox/Show.Name.S01E02.1080p.x264.mkv", 150, 999);
    let other = observed("/media/inbox/Other.Name.S01E03.720p.x264.mkv", 200, 222);
    let other_changed = observed("/media/inbox/Other.Name.S01E03.720p.x264.mkv", 200, 444);
    let third = observed("/media/inbox/Third.Name.S01E04.720p.x264.mkv", 300, 333);

    // The first observation holds the file; a poll inside the interval is
    // skipped and changes nothing.
    let report = scheduler.observe(0, 0, &[show.clone()]).unwrap();
    assert!(report.admitted);
    assert_eq!(report.folder, 0);
    assert!(report.enqueued.is_empty());
    assert_eq!(report.held.len(), 1);
    let report = scheduler.observe(0, seconds(30), &[show.clone()]).unwrap();
    assert!(!report.admitted);
    assert!(report.held.is_empty());
    assert!(scheduler.queue().is_empty());
    assert_eq!(scheduler.next_poll(0), Some(seconds(60)));

    // At one minute the file is unchanged but the window has not passed.
    let report = scheduler.observe(0, seconds(60), &[show.clone()]).unwrap();
    assert!(report.admitted);
    assert!(report.enqueued.is_empty());
    assert_eq!(report.held.len(), 1);

    // At two minutes the file is unchanged across the window: it is
    // enqueued with the tags its name states and the target profile.
    let report = scheduler.observe(0, seconds(120), &[show.clone()]).unwrap();
    assert_eq!(report.enqueued.len(), 1);
    assert_eq!(
        report.enqueued[0].file_name,
        "Show.Name.S01E02.1080p.x264.mkv"
    );
    assert_eq!(report.enqueued[0].tags.kind, MediaKind::Series);
    assert_eq!(report.enqueued[0].tags.season, Some(1));
    assert_eq!(report.enqueued[0].tags.episode, Some(2));
    assert_eq!(report.enqueued[0].target, "streaming");
    assert_eq!(scheduler.queue().len(), 1);

    // A second file is observed and enqueued on its own window.
    let report = scheduler
        .observe(0, seconds(180), &[show.clone(), other.clone()])
        .unwrap();
    assert!(report.admitted);
    assert!(report.enqueued.is_empty());
    assert_eq!(
        report.held,
        vec![PathBuf::from(
            "/media/inbox/Other.Name.S01E03.720p.x264.mkv"
        )]
    );
    let report = scheduler
        .observe(0, seconds(240), &[show.clone(), other.clone()])
        .unwrap();
    assert!(report.enqueued.is_empty());
    assert_eq!(report.held.len(), 1);
    let report = scheduler
        .observe(0, seconds(300), &[show.clone(), other.clone()])
        .unwrap();
    assert_eq!(report.enqueued.len(), 1);
    assert_eq!(
        report.enqueued[0].file_name,
        "Other.Name.S01E03.720p.x264.mkv"
    );
    assert_eq!(scheduler.queue().len(), 2);

    // The second file changes and a third appears: the changed file leaves
    // the queue and waits for a fresh window, the new file is held, and the
    // queued first file is untouched.
    let report = scheduler
        .observe(
            0,
            seconds(360),
            &[show.clone(), other_changed.clone(), third.clone()],
        )
        .unwrap();
    assert_eq!(
        report.removed,
        vec![PathBuf::from(
            "/media/inbox/Other.Name.S01E03.720p.x264.mkv"
        )]
    );
    assert_eq!(
        report.held,
        vec![
            PathBuf::from("/media/inbox/Other.Name.S01E03.720p.x264.mkv"),
            PathBuf::from("/media/inbox/Third.Name.S01E04.720p.x264.mkv"),
        ]
    );
    assert_eq!(scheduler.queue().len(), 1);
    let report = scheduler
        .observe(
            0,
            seconds(420),
            &[show.clone(), other_changed.clone(), third.clone()],
        )
        .unwrap();
    assert!(report.enqueued.is_empty());
    assert_eq!(report.held.len(), 2);

    // At its fresh window the changed file re-enters the queue; the third
    // file disappears before it is stable and leaves the state behind.
    let report = scheduler
        .observe(0, seconds(480), &[show.clone(), other_changed.clone()])
        .unwrap();
    assert_eq!(report.enqueued.len(), 1);
    assert_eq!(
        report.enqueued[0].file_name,
        "Other.Name.S01E03.720p.x264.mkv"
    );
    assert_eq!(
        report.removed,
        vec![PathBuf::from(
            "/media/inbox/Third.Name.S01E04.720p.x264.mkv"
        )]
    );
    assert_eq!(scheduler.queue().len(), 2);

    // An ingested file stays out of the queue across observations.
    assert!(scheduler.mark_ingested(Path::new("/media/inbox/Show.Name.S01E02.1080p.x264.mkv")));
    assert_eq!(scheduler.queue().len(), 1);
    assert_eq!(
        scheduler.queue()[0].file_name,
        "Other.Name.S01E03.720p.x264.mkv"
    );
    let report = scheduler
        .observe(0, seconds(540), &[show.clone(), other_changed.clone()])
        .unwrap();
    assert!(report.admitted);
    assert!(report.enqueued.is_empty());
    assert!(report.held.is_empty());
    assert_eq!(scheduler.queue().len(), 1);

    // A change re-opens the ingested file for a fresh window.
    let report = scheduler
        .observe(
            0,
            seconds(600),
            &[show_changed.clone(), other_changed.clone()],
        )
        .unwrap();
    assert_eq!(
        report.held,
        vec![PathBuf::from(
            "/media/inbox/Show.Name.S01E02.1080p.x264.mkv"
        )]
    );
    let report = scheduler
        .observe(
            0,
            seconds(660),
            &[show_changed.clone(), other_changed.clone()],
        )
        .unwrap();
    assert!(report.enqueued.is_empty());
    let report = scheduler
        .observe(0, seconds(720), &[show_changed, other_changed])
        .unwrap();
    assert_eq!(report.enqueued.len(), 1);
    assert_eq!(
        report.enqueued[0].file_name,
        "Show.Name.S01E02.1080p.x264.mkv"
    );
}

#[test]
fn the_scheduler_caps_nothing_and_validates_every_configured_value() {
    let target = preset(
        "streaming",
        1080,
        VideoCodec::H264,
        4_000,
        2,
        HdrFormat::Sdr,
    );

    // No queue cap: three hundred files all enter the queue.
    let mut scheduler =
        IngestScheduler::new(vec![folder("/media/inbox", policy(60, 60, target.clone()))]).unwrap();
    let files: Vec<ObservedFile> = (0..300)
        .map(|index| observed(&format!("/media/inbox/file-{index:03}.mkv"), 100, 111))
        .collect();
    let report = scheduler.observe(0, 0, &files).unwrap();
    assert_eq!(report.held.len(), 300);
    let report = scheduler.observe(0, seconds(60), &files).unwrap();
    assert_eq!(report.enqueued.len(), 300);
    assert_eq!(scheduler.queue().len(), 300);

    // No folder cap: forty folders are accepted.
    let folders: Vec<WatchFolder> = (0..40)
        .map(|index| {
            folder(
                &format!("/media/folder-{index:02}"),
                policy(60, 120, target.clone()),
            )
        })
        .collect();
    let scheduler = IngestScheduler::new(folders).unwrap();
    assert_eq!(scheduler.folders().len(), 40);

    // The configured values decide the gate: one folder with a ten second
    // window enqueues at ten seconds while one with a hundred second
    // window does not.
    let mut scheduler = IngestScheduler::new(vec![
        folder("/media/fast", policy(10, 10, target.clone())),
        folder("/media/slow", policy(10, 100, target.clone())),
    ])
    .unwrap();
    let fast = observed("/media/fast/a.mkv", 100, 111);
    let slow = observed("/media/slow/b.mkv", 100, 222);
    scheduler.observe(0, 0, &[fast.clone()]).unwrap();
    scheduler.observe(1, 0, &[slow.clone()]).unwrap();
    let report = scheduler.observe(0, seconds(10), &[fast]).unwrap();
    assert_eq!(report.enqueued.len(), 1);
    let report = scheduler.observe(1, seconds(10), &[slow.clone()]).unwrap();
    assert!(report.enqueued.is_empty());
    let report = scheduler.observe(1, seconds(100), &[slow]).unwrap();
    assert_eq!(report.enqueued.len(), 1);

    // A zero is an invalid value, not a ceiling.
    let invalid = policy(0, 60, target.clone());
    assert!(folder("/x", invalid).validate().is_err());
    let invalid = policy(60, 0, target.clone());
    assert!(folder("/x", invalid).validate().is_err());
    let invalid = policy(
        60,
        60,
        preset("", 1080, VideoCodec::H264, 4_000, 2, HdrFormat::Sdr),
    );
    assert!(folder("/x", invalid).validate().is_err());
    let invalid = policy(
        60,
        60,
        preset("name", 0, VideoCodec::H264, 4_000, 2, HdrFormat::Sdr),
    );
    assert!(folder("/x", invalid).validate().is_err());
    assert!(IngestScheduler::new(vec![]).is_err());
    assert!(IngestScheduler::new(vec![folder("/x", policy(0, 60, target))]).is_err());
}

// ---------------------------------------------------------------------------
// The batch transcode preset matrix
// ---------------------------------------------------------------------------

#[test]
fn the_batch_matrix_plans_keepers_against_the_presets_they_do_not_meet() {
    let mut catalog = MediaCatalog::new();
    let tags = auto_tag_stem("Show.Name.S01E02.1080p.x264");
    // A duplicate group: the low copy and the high copy.
    catalog
        .add(
            "low.mkv",
            tags.clone(),
            Some(facts(
                4_000_000_000,
                Some(1080),
                Some(4_000),
                Some(VideoCodec::H264),
                Some(2),
                Some(HdrFormat::Hdr10),
            )),
        )
        .unwrap();
    catalog
        .add(
            "high.mkv",
            tags,
            Some(facts(
                8_000_000_000,
                Some(2160),
                Some(8_000),
                Some(VideoCodec::Hevc),
                Some(6),
                Some(HdrFormat::DolbyVision),
            )),
        )
        .unwrap();
    // An entry whose facts were never measured.
    catalog
        .add("unmeasured.mkv", auto_tag_stem("Unmeasured.Movie"), None)
        .unwrap();

    let streaming = preset(
        "streaming",
        1080,
        VideoCodec::H264,
        4_000,
        2,
        HdrFormat::Sdr,
    );
    let archive = preset(
        "archive",
        2160,
        VideoCodec::Av1,
        12_000,
        8,
        HdrFormat::DolbyVision,
    );

    // The high copy meets the streaming preset on every dimension; the
    // archive preset outranks it on channels.
    assert!(preset_satisfies(
        &streaming,
        &facts(
            8_000_000_000,
            Some(2160),
            Some(8_000),
            Some(VideoCodec::Hevc),
            Some(6),
            Some(HdrFormat::DolbyVision)
        )
    ));
    assert!(!preset_satisfies(
        &archive,
        &facts(
            8_000_000_000,
            Some(2160),
            Some(8_000),
            Some(VideoCodec::Hevc),
            Some(6),
            Some(HdrFormat::DolbyVision)
        )
    ));
    // A dimension the facts do not measure does not meet the preset.
    assert!(!preset_satisfies(
        &streaming,
        &facts(
            8_000_000_000,
            None,
            Some(8_000),
            Some(VideoCodec::Hevc),
            Some(6),
            Some(HdrFormat::DolbyVision)
        )
    ));

    let plan = plan_batch(&catalog, &[streaming.clone(), archive.clone()]).unwrap();
    // The one duplicate copy collapses into its group keeper.
    assert_eq!(plan.collapsed_duplicates, 1);
    // The high copy is the keeper of its group: it needs the archive job
    // but not the streaming one. The unmeasured entry needs both. The job
    // order follows the identity key order, so the check sorts.
    let mut planned: Vec<(&str, &str)> = plan
        .jobs
        .iter()
        .map(|job| (job.file_name.as_str(), job.preset.as_str()))
        .collect();
    let mut expected = vec![
        ("high.mkv", "archive"),
        ("unmeasured.mkv", "streaming"),
        ("unmeasured.mkv", "archive"),
    ];
    planned.sort();
    expected.sort();
    assert_eq!(planned, expected);

    // The plan is deterministic.
    let again = plan_batch(&catalog, &[streaming.clone(), archive]).unwrap();
    assert_eq!(plan, again);

    // An invalid preset is refused before any job is planned.
    assert!(plan_batch(
        &catalog,
        &[preset("", 1080, VideoCodec::H264, 4_000, 2, HdrFormat::Sdr)]
    )
    .is_err());
    assert!(plan_batch(
        &catalog,
        &[preset(
            "name",
            0,
            VideoCodec::H264,
            4_000,
            2,
            HdrFormat::Sdr
        )]
    )
    .is_err());
}

// ---------------------------------------------------------------------------
// The catalog round trip
// ---------------------------------------------------------------------------

#[test]
fn the_catalog_round_trips_through_a_readable_format_marker() {
    let temp = TempDir::new("round-trip");
    let path = temp.file("catalog.json");

    let mut catalog = MediaCatalog::new();
    catalog
        .add(
            "Show.Name.S01E02.1080p.x264.mkv",
            auto_tag_stem("Show.Name.S01E02.1080p.x264"),
            Some(facts(
                4_000_000_000,
                Some(1080),
                Some(4_000),
                Some(VideoCodec::H264),
                Some(2),
                None,
            )),
        )
        .unwrap();
    catalog
        .add(
            "Movie.Name.2019.2160p.DV.x265.mkv",
            auto_tag_stem("Movie.Name.2019.2160p.DV.x265"),
            None,
        )
        .unwrap();
    catalog
        .add(
            "Artist - Album - 05 - Track.flac",
            auto_tag_stem("Artist - Album - 05 - Track"),
            Some(facts(50_000_000, None, None, None, Some(2), None)),
        )
        .unwrap();

    catalog.save(&path).unwrap();
    let loaded = MediaCatalog::load(&path).unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded.entries(), catalog.entries());
    assert_eq!(
        loaded.duplicate_groups().len(),
        catalog.duplicate_groups().len()
    );

    // The stored document carries the readable format marker and nothing
    // but the format and the entries.
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains(CATALOG_FORMAT));
    let document: Value = serde_json::from_str(&text).unwrap();
    let keys: Vec<&str> = document
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let mut sorted = keys.clone();
    sorted.sort();
    assert_eq!(sorted, vec!["entries", "format"]);

    // The atomic write leaves no part file behind.
    let leftovers: Vec<PathBuf> = fs::read_dir(temp.path())
        .unwrap()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("part"))
        .collect();
    assert!(leftovers.is_empty());

    // A failed write never truncates the stored catalog: the part file and
    // the rename happen beside the target, and a target whose folder does
    // not exist is refused.
    let missing = temp.path().join("no").join("such").join("folder");
    assert!(catalog.save(&missing.join("catalog.json")).is_err());
    assert!(!missing.join("catalog.json").exists());
}

#[test]
fn the_catalog_reader_refuses_an_unknown_marker_and_a_false_key() {
    let temp = TempDir::new("refusals");

    // An unknown format marker is refused rather than guessed at.
    let path = temp.file("unknown-marker.json");
    fs::write(&path, r#"{"format": "disc-something-else", "entries": []}"#).unwrap();
    let error = MediaCatalog::load(&path).unwrap_err();
    assert!(error.contains("unrecognized format marker"), "{error}");

    // A missing marker is refused.
    let path = temp.file("no-marker.json");
    fs::write(&path, r#"{"entries": []}"#).unwrap();
    let error = MediaCatalog::load(&path).unwrap_err();
    assert!(error.contains("no format marker"), "{error}");

    // An entry whose stated key does not match the identity its tags state
    // is refused.
    let path = temp.file("false-key.json");
    fs::write(
        &path,
        r#"{"format": "disc-media-catalog", "entries": [
            {"key": "0000", "file_name": "a.mkv", "tags": {"kind": "movie", "title": "A"}}
        ]}"#,
    )
    .unwrap();
    let error = MediaCatalog::load(&path).unwrap_err();
    assert!(error.contains("that its tags do not state"), "{error}");

    // An unknown kind is refused rather than guessed at.
    let path = temp.file("unknown-kind.json");
    fs::write(
        &path,
        r#"{"format": "disc-media-catalog", "entries": [
            {"key": "0000", "file_name": "a.mkv", "tags": {"kind": "podcast"}}
        ]}"#,
    )
    .unwrap();
    assert!(MediaCatalog::load(&path).is_err());

    // Unknown extra fields are ignored, so a newer file still loads.
    let tags = auto_tag_stem("A");
    let key = identity_key(&tags);
    let path = temp.file("extra-fields.json");
    let document = json!({
        "format": CATALOG_FORMAT,
        "future_field": 1,
        "entries": [
            {
                "key": key,
                "file_name": "a.mkv",
                "tags": {"kind": "movie", "title": "A"},
                "future_entry_field": 2,
            }
        ]
    });
    fs::write(&path, serde_json::to_string(&document).unwrap()).unwrap();
    let loaded = MediaCatalog::load(&path).unwrap();
    assert_eq!(loaded.len(), 1);
    let entry = loaded.entry(&key, "a.mkv").unwrap();
    assert_eq!(entry.tags, tags);
    assert!(entry.facts.is_none());
}

#[test]
fn the_catalog_document_carries_no_host_or_user_identity() {
    let temp = TempDir::new("identity");
    let path = temp.file("catalog.json");

    let mut catalog = MediaCatalog::new();
    catalog
        .add(
            "Show.Name.S01E02.1080p.x264.mkv",
            auto_tag_stem("Show.Name.S01E02.1080p.x264"),
            Some(facts(
                4_000_000_000,
                Some(1080),
                Some(4_000),
                Some(VideoCodec::H264),
                Some(2),
                Some(HdrFormat::Hdr10),
            )),
        )
        .unwrap();
    catalog
        .add(
            "Artist - Album - 05 - Track.flac",
            auto_tag_stem("Artist - Album - 05 - Track"),
            None,
        )
        .unwrap();
    catalog.save(&path).unwrap();

    let text = fs::read_to_string(&path).unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();

    // Every key of the document is a format, entry or fact key: no user,
    // host, machine, author, owner, creator, clock or path key stands
    // anywhere.
    const ALLOWED_KEYS: [&str; 21] = [
        "format",
        "entries",
        "key",
        "file_name",
        "tags",
        "facts",
        "kind",
        "title",
        "season",
        "episode",
        "artist",
        "album",
        "track",
        "year",
        "resolution_height",
        "hdr",
        "video_codec",
        "audio_channels",
        "size_bytes",
        "height",
        "bitrate_kbps",
    ];
    check_no_identity(&document, &ALLOWED_KEYS);

    // No string value carries a path: an entry is a name, not a location.
    check_no_paths(&document);

    // Two catalogs built in different insertion orders persist to the same
    // bytes: the document carries no order of its own making.
    let mut other = MediaCatalog::new();
    other
        .add(
            "Artist - Album - 05 - Track.flac",
            auto_tag_stem("Artist - Album - 05 - Track"),
            None,
        )
        .unwrap();
    other
        .add(
            "Show.Name.S01E02.1080p.x264.mkv",
            auto_tag_stem("Show.Name.S01E02.1080p.x264"),
            Some(facts(
                4_000_000_000,
                Some(1080),
                Some(4_000),
                Some(VideoCodec::H264),
                Some(2),
                Some(HdrFormat::Hdr10),
            )),
        )
        .unwrap();
    let second = temp.file("catalog-second.json");
    other.save(&second).unwrap();
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        fs::read_to_string(&second).unwrap()
    );
}

#[test]
fn reserved_disc_structures_and_full_path_duplicates_behave_honestly() {
    let temp = TempDir::new("disc-structures-and-full-path");

    for reserved in [
        "Disc/VIDEO_TS/VIDEO_TS.IFO",
        "Disc/VIDEO_TS/VIDEO_TS.BUP",
        "Disc/VIDEO_TS/VIDEO_TS.VOB",
        "Disc/VIDEO_TS/VTS_01_0.IFO",
        "Disc/VIDEO_TS/VTS_01_0.BUP",
        "Disc/VIDEO_TS/VTS_01_1.VOB",
        "BluRay/BDMV/index.bdmv",
        "BluRay/BDMV/MovieObject.bdmv",
        "BluRay/BDMV/STREAM/00000.m2ts",
        "BluRay/BDMV/PLAYLIST/00000.mpls",
        "BluRay/BDMV/CLIPINF/00000.clpi",
        "VIDEO_TS.IFO",
        "VIDEO_TS.BUP",
        "VTS_01_1.VOB",
    ] {
        assert!(
            is_reserved_disc_structure(Path::new(reserved)),
            "expected reserved disc structure: {reserved}"
        );
    }
    for regular in [
        "Movies/Arrival.2016.1080p.x264.mkv",
        "Shows/Season 1/Show.S01E02.mp4",
        "Archive/concert_capture.m2ts",
    ] {
        assert!(
            !is_reserved_disc_structure(Path::new(regular)),
            "unexpected reserved match: {regular}"
        );
    }

    assert_eq!(
        normalized_file_name(Path::new("VIDEO_TS.IFO")),
        "VIDEO_TS.IFO"
    );
    assert_eq!(
        normalized_file_name(Path::new("VIDEO_TS.BUP")),
        "VIDEO_TS.BUP"
    );
    assert_eq!(
        normalized_file_name(Path::new("VTS_01_0.IFO")),
        "VTS_01_0.IFO"
    );
    assert_eq!(
        normalized_file_name(Path::new("VTS_01_1.VOB")),
        "VTS_01_1.VOB"
    );
    assert_eq!(normalized_file_name(Path::new("index.bdmv")), "index.bdmv");

    // Full-path catalog entries keep distinct copies that share the same filename across folders,
    // while VIDEO_TS.IFO and VIDEO_TS.BUP are never grouped as duplicates.
    let mut catalog = MediaCatalog::new();
    let p_a = Path::new("/library/sub_a/Solaris (1972).mkv");
    let p_b = Path::new("/library/sub_b/Solaris (1972).mkv");
    let vmg_ifo = Path::new("/library/Disc/VIDEO_TS/VIDEO_TS.IFO");
    let vmg_bup = Path::new("/library/Disc/VIDEO_TS/VIDEO_TS.BUP");

    catalog
        .add_path(
            p_a,
            auto_tag_stem("Solaris 1972 1080p x264"),
            Some(facts(
                2_000_000_000,
                Some(1080),
                Some(4_000),
                Some(VideoCodec::H264),
                Some(2),
                None,
            )),
        )
        .unwrap();
    catalog
        .add_path(
            p_b,
            auto_tag_stem("Solaris 1972 2160p HEVC"),
            Some(facts(
                8_000_000_000,
                Some(2160),
                Some(18_000),
                Some(VideoCodec::Hevc),
                Some(6),
                Some(HdrFormat::Hdr10),
            )),
        )
        .unwrap();
    catalog
        .add_path(
            vmg_ifo,
            auto_tag_stem("VIDEO_TS"),
            Some(facts(12_288, None, None, None, None, None)),
        )
        .unwrap();
    catalog
        .add_path(
            vmg_bup,
            auto_tag_stem("VIDEO_TS"),
            Some(facts(12_288, None, None, None, None, None)),
        )
        .unwrap();

    assert_eq!(catalog.len(), 4);
    let groups = catalog.duplicate_groups();
    assert_eq!(
        groups.len(),
        1,
        "VIDEO_TS.IFO/.BUP must never form a duplicate group"
    );
    assert_eq!(groups[0].entries.len(), 2);
    assert_eq!(
        groups[0].keeper().path.as_deref(),
        Some("/library/sub_b/Solaris (1972).mkv")
    );

    let saved = temp.file("full-path-catalog.json");
    catalog.save(&saved).unwrap();
    let reloaded = MediaCatalog::load(&saved).unwrap();
    assert_eq!(reloaded.len(), 4);
    let reloaded_groups = reloaded.duplicate_groups();
    assert_eq!(reloaded_groups.len(), 1);
    assert_eq!(
        reloaded_groups[0].keeper().path.as_deref(),
        Some("/library/sub_b/Solaris (1972).mkv")
    );
}

/// Walks the document: every key is allowed, and no key or value carries an
/// identity token.
fn check_no_identity(value: &Value, allowed: &[&str]) {
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                assert!(
                    allowed.contains(&key.as_str()),
                    "the catalog document carries the key {key:?}"
                );
                let lower = key.to_lowercase();
                for token in [
                    "user", "host", "machine", "author", "owner", "creator", "time", "date",
                    "stamp", "serial", "uuid", "created",
                ] {
                    assert!(
                        !lower.contains(token),
                        "the key {key:?} carries the identity token {token:?}"
                    );
                }
                check_no_identity(item, allowed);
            }
        }
        Value::Array(items) => {
            for item in items {
                check_no_identity(item, allowed);
            }
        }
        Value::String(text) => {
            for token in ["user", "host", "machine", "author", "owner", "creator"] {
                assert!(
                    !text.to_lowercase().contains(token),
                    "the value {text:?} carries the identity token {token:?}"
                );
            }
        }
        _ => {}
    }
}

/// Walks the document: no string value carries a path separator.
fn check_no_paths(value: &Value) {
    match value {
        Value::Object(map) => {
            for item in map.values() {
                check_no_paths(item);
            }
        }
        Value::Array(items) => {
            for item in items {
                check_no_paths(item);
            }
        }
        Value::String(text) => {
            assert!(
                !text.contains('/') && !text.contains('\\'),
                "the catalog document carries the path {text:?}"
            );
        }
        _ => {}
    }
}
