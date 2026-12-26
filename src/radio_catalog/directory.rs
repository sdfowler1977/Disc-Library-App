use super::*;
use disc_library::stream_ingest::{parse_attr_list, parse_hls_with, HlsKeyMethod, HlsPlaylist};
use roxmltree::Node;
use transport::{join, Span};

pub(super) const STATIONS: &str = "https://dir.xiph.org/yp.xml";
pub(super) const PODCASTS: &str = "https://www.bbc.co.uk/radio/opml/bbc_podcast_opml.xml";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Entry {
    pub id: u64,
    pub kind: String,
    pub title: String,
    pub url: String,
    pub tags: String,
    pub codec: String,
    pub bitrate_kbps: u64,
    pub feed: String,
    pub guid: String,
    pub published: String,
    pub duration: String,
    pub favorite: bool,
    pub subscribed: bool,
}

impl Entry {
    pub fn new(kind: &str, title: &str, url: &Url) -> Self {
        let name = if title.trim().is_empty() {
            url.as_str()
        } else {
            title.trim()
        };
        Self {
            kind: kind.into(),
            title: name.into(),
            url: url.to_string(),
            ..Self::default()
        }
    }
    pub fn matches(&self, query: &str) -> bool {
        let fields = format!(
            "{} {} {} {} {} {}",
            self.title, self.tags, self.url, self.codec, self.published, self.feed
        )
        .to_lowercase();
        query
            .to_lowercase()
            .split_whitespace()
            .all(|word| fields.contains(word))
    }
}

pub(super) struct Listing {
    pub format: &'static str,
    pub rows: Vec<Entry>,
    pub media: Option<Media>,
}

pub(super) struct Media {
    pub target_duration: f64,
    pub endlist: bool,
    pub segments: Vec<Segment>,
}

pub(super) struct Segment {
    pub data: disc_library::stream_ingest::HlsSegment,
    pub range: Option<Span>,
    pub init_range: Option<Span>,
}

fn byte_range(raw: &str, offset: Option<u64>) -> R<Span> {
    let (len, start) = if let Some((len, start)) = raw.split_once('@') {
        (len, start.parse::<u64>().map_err(err)?)
    } else {
        (
            raw,
            offset.ok_or("HLS byte range requires an explicit offset")?,
        )
    };
    let length = len.parse::<u64>().map_err(err)?;
    if length == 0 {
        return Err("Empty HLS byte range".into());
    }
    Ok(start..start.checked_add(length).ok_or("HLS byte range overflow")?)
}

fn media_segments(
    text: &str,
    segments: Vec<disc_library::stream_ingest::HlsSegment>,
) -> R<Vec<Segment>> {
    let mut parts = segments.into_iter();
    let mut output = Vec::<Segment>::new();
    let mut init_range = None;
    let mut pending = None;
    for line in text.lines().map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(attrs) = line.strip_prefix("#EXT-X-MAP:") {
            init_range = parse_attr_list(attrs)
                .into_iter()
                .find(|(key, _)| key == "BYTERANGE")
                .map(|(_, value)| byte_range(&value, None))
                .transpose()?;
        } else if let Some(value) = line.strip_prefix("#EXT-X-BYTERANGE:") {
            pending = Some(value);
        } else if !line.starts_with('#') {
            let data = parts.next().ok_or("Missing HLS segment duration")?;
            let offset = output
                .last()
                .filter(|prev| prev.data.uri == data.uri)
                .and_then(|prev| prev.range.as_ref())
                .map(|r| r.end);
            let range = pending
                .take()
                .map(|raw| byte_range(raw, offset))
                .transpose()?;
            output.push(Segment {
                data,
                range,
                init_range: init_range.clone(),
            });
        }
    }
    if pending.is_some() || parts.len() != 0 {
        return Err("Incomplete HLS playlist".into());
    }
    Ok(output)
}
impl Listing {
    fn new(format: &'static str, rows: Vec<Entry>) -> R<Self> {
        if rows.is_empty() {
            return Err(format!("No usable entries in {format}"));
        }
        Ok(Self {
            format,
            rows,
            media: None,
        })
    }
}

fn attr<'a>(n: Node<'a, '_>, key: &str) -> &'a str {
    n.attributes()
        .find(|a| a.name().eq_ignore_ascii_case(key))
        .map(|a| a.value().trim())
        .unwrap_or("")
}
fn child(n: Node<'_, '_>, names: &[&str]) -> String {
    for name in names {
        if let Some(element) = n
            .children()
            .find(|c| c.is_element() && c.tag_name().name().eq_ignore_ascii_case(name))
        {
            let value: String = element
                .descendants()
                .filter(|c| c.is_text())
                .filter_map(|c| c.text())
                .collect();
            if !value.trim().is_empty() {
                return value.trim().to_owned();
            }
        }
    }
    String::new()
}
fn xml_url(node: Node<'_, '_>, base: &Url, reference: &str) -> R<Url> {
    let mut origin = base.clone();
    let bases: Vec<_> = node
        .ancestors()
        .filter_map(|p| p.attribute(("http://www.w3.org/XML/1998/namespace", "base")))
        .collect();
    for path in bases.into_iter().rev() {
        origin = join(&origin, path)?;
    }
    join(&origin, reference)
}

fn feed(root: Node<'_, '_>, base: &Url, identity: &Url) -> R<Listing> {
    let atom = root.has_tag_name("feed");
    let channel = if atom {
        root
    } else {
        root.children()
            .find(|n| n.has_tag_name("channel"))
            .ok_or("Missing RSS channel")?
    };
    let name = child(channel, &["title"]);
    let mut show = Entry::new("feed", &name, identity);
    show.tags = child(channel, &["language"]);
    let mut rows = vec![show];
    let mut items = 0;
    for item in channel
        .children()
        .filter(|n| n.has_tag_name(if atom { "entry" } else { "item" }))
    {
        items += 1;
        let mut media = Vec::new();
        for el in item.descendants().filter(Node::is_element) {
            let uri = match el.tag_name().name() {
                "link" if attr(el, "rel") == "enclosure" => attr(el, "href"),
                "enclosure" => attr(el, "url"),
                "content"
                    if attr(el, "type").starts_with("audio/") || attr(el, "medium") == "audio" =>
                {
                    if attr(el, "src").is_empty() {
                        attr(el, "url")
                    } else {
                        attr(el, "src")
                    }
                }
                _ => continue,
            };
            let mime = attr(el, "type");
            if mime.starts_with("image/") || mime.starts_with("text/") {
                continue;
            }
            if let Ok(url) = xml_url(el, base, uri) {
                media.push((
                    mime.starts_with("audio/"),
                    attr(el, "bitrate").parse::<u64>().unwrap_or(0),
                    url,
                    mime,
                ));
            }
        }
        let Some((_, rate, url, mime)) = media.into_iter().max_by_key(|v| (v.0, v.1)) else {
            continue;
        };
        let mut episode = Entry::new("episode", &child(item, &["title"]), &url);
        episode.feed = identity.to_string();
        episode.tags = name.clone();
        episode.guid = child(item, &["guid", "id"]);
        episode.published = child(item, &["pubDate", "published", "updated", "date"]);
        episode.duration = child(item, &["duration"]);
        episode.bitrate_kbps = rate;
        episode.codec = mime.into();
        rows.push(episode);
    }
    if items > 0 && rows.len() == 1 {
        return Err("Feed contains no usable media enclosures".into());
    }
    Listing::new(if atom { "atom" } else { "rss" }, rows)
}

fn xml(text: &str, base: &Url, identity: &Url) -> R<Listing> {
    let doc = roxmltree::Document::parse(text).map_err(|e| format!("Invalid XML: {e}"))?;
    let root = doc.root_element();
    let mut rows = Vec::new();
    match root.tag_name().name() {
        "feed" | "rss" => feed(root, base, identity),
        "opml" => {
            for n in root.descendants().filter(|n| n.has_tag_name("outline")) {
                let Ok(url) = xml_url(n, base, attr(n, "xmlUrl")) else {
                    continue;
                };
                let title = if attr(n, "title").is_empty() {
                    attr(n, "text")
                } else {
                    attr(n, "title")
                };
                let mut row = Entry::new("feed", title, &url);
                row.tags = n
                    .ancestors()
                    .skip(1)
                    .filter(|a| a.has_tag_name("outline"))
                    .map(|a| attr(a, "text"))
                    .collect::<Vec<_>>()
                    .join(" ");
                rows.push(row);
            }
            Listing::new("opml", rows)
        }
        "directory" | "stationlist" => {
            for n in root
                .descendants()
                .filter(|n| n.has_tag_name("entry") || n.has_tag_name("station"))
            {
                let field = |key: &str, alias: &str| {
                    let s = child(n, &[key, alias]);
                    if s.is_empty() {
                        attr(n, alias).to_string()
                    } else {
                        s
                    }
                };
                let Ok(url) = xml_url(n, base, &field("listen_url", "url")) else {
                    continue;
                };
                let mut row = Entry::new("station", &field("server_name", "name"), &url);
                row.tags = field("genre", "genre");
                row.bitrate_kbps = field("bitrate", "br").parse().unwrap_or(0);
                row.codec = field("server_type", "mt");
                rows.push(row);
            }
            Listing::new("directory", rows)
        }
        _ => Err("Expected a station directory, OPML, RSS or Atom document".into()),
    }
}

fn json_directory(text: &str, base: &Url) -> R<Listing> {
    let data: Value = serde_json::from_str(text).map_err(err)?;
    let list = data
        .as_array()
        .or_else(|| {
            ["stations", "feeds", "results", "podcasts"]
                .iter()
                .find_map(|k| data[k].as_array())
        })
        .ok_or("Missing directory array")?;
    let mut rows = Vec::new();
    for item in list {
        let field = |keys: &[&str]| {
            keys.iter()
                .find_map(|k| item[k].as_str().filter(|s| !s.is_empty()))
                .unwrap_or("")
        };
        let feed = field(&["feedUrl", "feed_url", "xmlUrl", "feedURL"]);
        let podcast = !feed.is_empty() || data["feeds"].is_array() || data["podcasts"].is_array();
        let link = if feed.is_empty() {
            field(&["url_resolved", "url", "stream", "listen_url"])
        } else {
            feed
        };
        let Ok(url) = join(base, link) else { continue };
        let mut row = Entry::new(
            if podcast { "feed" } else { "station" },
            field(&["name", "title", "collectionName", "trackName"]),
            &url,
        );
        row.tags = [
            "tags",
            "country",
            "countrycode",
            "language",
            "genre",
            "primaryGenreName",
            "author",
            "artistName",
        ]
        .iter()
        .filter_map(|k| item[k].as_str())
        .collect::<Vec<_>>()
        .join(" ");
        row.codec = field(&["codec", "type"]).into();
        row.bitrate_kbps = item["bitrate"]
            .as_u64()
            .or_else(|| field(&["bitrate"]).parse().ok())
            .unwrap_or(0);
        rows.push(row);
    }
    Listing::new("json", rows)
}

fn hls(text: &str, base: &Url) -> R<Listing> {
    for line in text.lines().map(str::trim) {
        if let Some(attrs) = line.strip_prefix("#EXT-X-KEY:") {
            for (k, v) in parse_attr_list(attrs) {
                if k == "IV" {
                    let hex = v.trim_start_matches("0x").trim_start_matches("0X");
                    if hex.len() != 32 || !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
                        return Err("Invalid HLS initialization vector".into());
                    }
                }
            }
        }
    }
    let parsed = parse_hls_with(text, |s| join(base, s).map(String::from))?;
    match parsed {
        HlsPlaylist::Master { mut variants } => {
            variants.sort_by_key(|v| {
                std::cmp::Reverse((
                    v.height.is_none() && !v.codecs.as_deref().unwrap_or("").contains("avc"),
                    v.bandwidth,
                ))
            });
            let mut rows = Vec::new();
            for raw in text
                .lines()
                .filter_map(|l| l.trim().strip_prefix("#EXT-X-MEDIA:"))
            {
                let attrs = parse_attr_list(raw);
                let field = |key| {
                    attrs
                        .iter()
                        .find(|(k, _)| k == key)
                        .map(|(_, v)| v.as_str())
                        .unwrap_or("")
                };
                if field("TYPE") == "AUDIO" && !field("URI").is_empty() {
                    let row = Entry::new("station", field("NAME"), &join(base, field("URI"))?);
                    if field("DEFAULT") == "YES" {
                        rows.insert(0, row);
                    } else {
                        rows.push(row);
                    }
                }
            }
            for v in variants {
                let mut row = Entry::new("station", "", &location(&v.uri)?);
                row.bitrate_kbps = v.bandwidth / 1000;
                row.codec = v.codecs.unwrap_or_default();
                rows.push(row);
            }
            Listing::new("hls_master", rows)
        }
        HlsPlaylist::Media {
            segments,
            target_duration,
            endlist,
            ..
        } => {
            if !target_duration.is_finite()
                || target_duration <= 0.0
                || segments.is_empty()
                || segments
                    .iter()
                    .any(|s| !s.duration_secs.is_finite() || s.duration_secs <= 0.0)
            {
                return Err("HLS playlist has no valid media timeline".into());
            }
            for seg in &segments {
                if let HlsKeyMethod::DrmUnsupported(reason) = &seg.key {
                    return Err(reason.clone());
                }
            }
            let mut row = Entry::new("station", "", base);
            row.codec = "HLS".into();
            Ok(Listing {
                format: "hls_media",
                rows: vec![row],
                media: Some(Media {
                    target_duration,
                    endlist,
                    segments: media_segments(text, segments)?,
                }),
            })
        }
    }
}

pub(super) fn parse(text: &str, base: &Url, identity: &Url) -> R<Listing> {
    let text = text.trim_start_matches('\u{feff}').trim();
    if text.starts_with('<') {
        return xml(text, base, identity);
    }
    let pls = text
        .lines()
        .next()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("[playlist]"));
    if !pls && text.starts_with(['{', '[']) {
        return json_directory(text, base);
    }
    if text.lines().any(|l| l.trim().starts_with("#EXT-X-")) {
        return hls(text, base);
    }
    let mut rows = Vec::new();
    if pls {
        let mut files = BTreeMap::<u32, (&str, &str)>::new();
        for (key, value) in text.lines().filter_map(|l| l.split_once('=')) {
            let key = key.trim().to_ascii_lowercase();
            if let Some(i) = key.strip_prefix("file").and_then(|i| i.parse().ok()) {
                files.entry(i).or_default().0 = value;
            }
            if let Some(i) = key.strip_prefix("title").and_then(|i| i.parse().ok()) {
                files.entry(i).or_default().1 = value;
            }
        }
        for (_, (uri, title)) in files {
            if let Ok(url) = join(base, uri) {
                rows.push(Entry::new("station", title, &url));
            }
        }
        return Listing::new("pls", rows);
    }
    let mut title = "";
    let mut tags = "";
    let mut bitrate = 0;
    let playlist =
        text.starts_with("#EXTM3U") || matches!(extension(base).as_str(), "m3u" | "m3u8");
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(info) = line.strip_prefix("#EXTINF:") {
            title = info.split_once(',').map_or("", |p| p.1);
            tags = info
                .split_once("group-title=\"")
                .and_then(|(_, s)| s.split_once('"'))
                .map_or("", |p| p.0);
        } else if let Some(value) = line.strip_prefix("#EXTGRP:") {
            tags = value;
        } else if let Some(value) = line.strip_prefix("#EXTBR:") {
            bitrate = value.trim().parse().unwrap_or(0);
        } else if !line.starts_with('#') {
            if !playlist && !line.contains("://") {
                return Err("Unrecognized directory or playlist".into());
            }
            if let Ok(url) = join(base, line) {
                let mut row = Entry::new("station", title, &url);
                row.tags = tags.into();
                row.bitrate_kbps = bitrate;
                rows.push(row);
            }
            title = "";
            tags = "";
            bitrate = 0;
        }
    }
    Listing::new("m3u", rows)
}
