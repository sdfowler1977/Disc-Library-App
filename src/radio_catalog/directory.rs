//! Directory, feed, and playlist parsers (RSS, Atom, OPML, XSPF, XML station directories, JSON, HLS, PLS, M3U).
use super::*;
use crate::stream_ingest::{parse_attr_list, parse_hls_with, HlsKeyMethod, HlsPlaylist};
use transport::{join, Span};
use uri::RadioUrl;
use xml::XmlElement;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Entry {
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
    #[serde(skip_serializing_if = "String::is_empty")]
    pub country: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub language: String,
}

impl Entry {
    pub fn new(kind: &str, title: &str, url: &RadioUrl) -> Self {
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
            "{} {} {} {} {} {} {} {}",
            self.title,
            self.tags,
            self.country,
            self.language,
            self.url,
            self.codec,
            self.published,
            self.feed
        )
        .to_lowercase();
        query
            .to_lowercase()
            .split_whitespace()
            .all(|word| fields.contains(word))
    }
}

pub(super) fn inline_base_url() -> RadioUrl {
    RadioUrl::parse("http://inline.invalid/").expect("valid inline sentinel URL")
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
    pub data: crate::stream_ingest::HlsSegment,
    pub range: Option<Span>,
    pub init_range: Option<Span>,
}

fn is_usable_url(url: &RadioUrl) -> bool {
    match url.scheme() {
        "file" => url.host_str().is_none(),
        "http" | "https" => crate::stream_ingest::is_capturable_radio_url(url.as_str()),
        _ => false,
    }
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
    segments: Vec<crate::stream_ingest::HlsSegment>,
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

fn effective_base(el: &XmlElement, parent_base: &RadioUrl) -> RadioUrl {
    match el.xml_base().and_then(|b| join(parent_base, b).ok()) {
        Some(next) => next,
        None => parent_base.clone(),
    }
}

fn collect_enclosures<'a>(
    el: &'a XmlElement,
    base: &RadioUrl,
    out: &mut Vec<(bool, u64, RadioUrl, &'a str)>,
) {
    let here = effective_base(el, base);
    let uri = match el.local_name.as_str() {
        "link" if el.attr("rel") == "enclosure" => Some(el.attr("href")),
        "enclosure" => Some(el.attr("url")),
        "content"
            if el.attr("type").starts_with("audio/") || el.attr("medium") == "audio" =>
        {
            let src = el.attr("src");
            Some(if src.is_empty() { el.attr("url") } else { src })
        }
        _ => None,
    };
    if let Some(uri) = uri {
        let mime = el.attr("type");
        if !mime.starts_with("image/") && !mime.starts_with("text/") {
            if let Ok(url) = join(&here, uri) {
                if is_usable_url(&url) {
                    out.push((
                        mime.starts_with("audio/"),
                        el.attr("bitrate").parse::<u64>().unwrap_or(0),
                        url,
                        mime,
                    ));
                }
            }
        }
    }
    for child in el.child_elements() {
        collect_enclosures(child, &here, out);
    }
}

fn feed_self_url(channel: &XmlElement, base: &RadioUrl) -> Option<RadioUrl> {
    channel.child_elements().find_map(|el| {
        if !el.has_local_name("link") || !el.attr("rel").eq_ignore_ascii_case("self") {
            return None;
        }
        let href = el.attr("href");
        if href.is_empty() {
            return None;
        }
        let url = join(base, href).ok()?;
        is_usable_url(&url).then_some(url)
    })
}

fn feed(root: &XmlElement, base: &RadioUrl, identity: &RadioUrl) -> R<Listing> {
    let root_base = effective_base(root, base);
    let atom = root.has_local_name("feed");
    let (channel, channel_base) = if atom {
        (root, root_base)
    } else {
        let ch = root
            .child_elements()
            .find(|n| n.has_local_name("channel"))
            .ok_or("Missing RSS channel")?;
        let cb = effective_base(ch, &root_base);
        (ch, cb)
    };
    let name = channel.child_text(&["title"]);
    let lang = channel.child_text(&["language"]);
    let mut episodes = Vec::new();
    let mut items = 0usize;
    let item_tag = if atom { "entry" } else { "item" };
    for item in channel
        .child_elements()
        .filter(|n| n.has_local_name(item_tag))
    {
        items += 1;
        let item_base = effective_base(item, &channel_base);
        let mut media = Vec::new();
        for child in item.child_elements() {
            collect_enclosures(child, &item_base, &mut media);
        }
        let Some((_, rate, url, mime)) = media.into_iter().max_by_key(|v| (v.0, v.1)) else {
            continue;
        };
        let mut episode = Entry::new("episode", &item.child_text(&["title"]), &url);
        episode.tags = name.clone();
        episode.guid = item.child_text(&["guid", "id"]);
        episode.published = item.child_text(&["pubDate", "published", "updated", "date"]);
        episode.duration = item.child_text(&["duration"]);
        episode.bitrate_kbps = rate;
        episode.codec = mime.into();
        episodes.push(episode);
    }
    if items > 0 && episodes.is_empty() {
        return Err("Feed contains no usable media enclosures".into());
    }
    let resolved_identity = if is_usable_url(identity) {
        identity.clone()
    } else if let Some(self_url) = feed_self_url(channel, &channel_base) {
        self_url
    } else {
        let fallback_hint = channel.child_text(&["id", "link"]);
        let first_ep_url = episodes.first().map(|e| e.url.as_str()).unwrap_or("");
        let seed = format!(
            "{}|{}|{}|{}",
            if atom { "atom" } else { "rss" },
            name,
            fallback_hint,
            if name.is_empty() && fallback_hint.is_empty() {
                first_ep_url
            } else {
                ""
            }
        );
        RadioUrl::parse(&format!("file:///inline-feed/{}.xml", safe_unique_tag(&seed)))?
    };
    let identity_str = resolved_identity.to_string();
    let mut show = Entry::new("feed", &name, &resolved_identity);
    show.tags = lang.clone();
    show.language = lang;
    for ep in &mut episodes {
        ep.feed = identity_str.clone();
    }
    let mut rows = Vec::with_capacity(1 + episodes.len());
    rows.push(show);
    rows.extend(episodes);
    Listing::new(if atom { "atom" } else { "rss" }, rows)
}

fn collect_opml_outlines(
    el: &XmlElement,
    base: &RadioUrl,
    ancestors: &mut Vec<String>,
    rows: &mut Vec<Entry>,
) {
    let here = effective_base(el, base);
    let pushed = if el.has_local_name("outline") {
        let xml_url = el.attr("xmlUrl");
        if !xml_url.is_empty() {
            if let Ok(url) = join(&here, xml_url) {
                if is_usable_url(&url) {
                    let title = if el.attr("title").is_empty() {
                        el.attr("text")
                    } else {
                        el.attr("title")
                    };
                    let mut row = Entry::new("feed", title, &url);
                    row.tags = ancestors.join(" ");
                    rows.push(row);
                }
            }
        }
        let label = el.attr("text");
        ancestors.push(label.to_owned());
        true
    } else {
        false
    };
    for child in el.child_elements() {
        collect_opml_outlines(child, &here, ancestors, rows);
    }
    if pushed {
        ancestors.pop();
    }
}

fn collect_directory_stations(el: &XmlElement, base: &RadioUrl, rows: &mut Vec<Entry>) {
    let here = effective_base(el, base);
    if el.has_local_name("entry") || el.has_local_name("station") {
        let field = |key: &str, alias: &str| {
            let s = el.child_text(&[key, alias]);
            if s.is_empty() {
                el.attr(alias).to_string()
            } else {
                s
            }
        };
        if let Ok(url) = join(&here, &field("listen_url", "url")) {
            if is_usable_url(&url) {
                let mut row = Entry::new("station", &field("server_name", "name"), &url);
                row.tags = field("genre", "genre");
                row.bitrate_kbps = field("bitrate", "br").parse().unwrap_or(0);
                row.codec = field("server_type", "mt");
                rows.push(row);
            }
        }
    }
    for child in el.child_elements() {
        collect_directory_stations(child, &here, rows);
    }
}

fn collect_xspf_tracks(el: &XmlElement, base: &RadioUrl, rows: &mut Vec<Entry>) {
    let here = effective_base(el, base);
    if el.has_local_name("track") {
        let loc = el.child_text(&["location"]);
        if let Ok(url) = join(&here, &loc) {
            if is_usable_url(&url) {
                let mut row = Entry::new("station", &el.child_text(&["title"]), &url);
                row.tags = el.child_text(&["annotation", "creator"]);
                rows.push(row);
            }
        }
    }
    for child in el.child_elements() {
        collect_xspf_tracks(child, &here, rows);
    }
}

fn xml_document(text: &str, base: &RadioUrl, identity: &RadioUrl) -> R<Listing> {
    let doc = xml::parse(text)?;
    let root = &doc.root;
    let mut rows = Vec::new();
    match root.local_name.as_str() {
        "feed" | "rss" => feed(root, base, identity),
        "opml" => {
            let mut ancestors = Vec::new();
            collect_opml_outlines(root, base, &mut ancestors, &mut rows);
            Listing::new("opml", rows)
        }
        "directory" | "stationlist" => {
            collect_directory_stations(root, base, &mut rows);
            Listing::new("directory", rows)
        }
        "playlist" => {
            collect_xspf_tracks(root, base, &mut rows);
            Listing::new("xspf", rows)
        }
        _ => Err("Expected a station directory, OPML, XSPF, RSS or Atom document".into()),
    }
}

fn json_directory(text: &str, base: &RadioUrl) -> R<Listing> {
    let mut default_podcast = false;
    let items: Vec<Value> = match serde_json::from_str::<Value>(text) {
        Ok(data) => {
            default_podcast = data["feeds"].is_array() || data["podcasts"].is_array();
            if let Some(arr) = data.as_array() {
                arr.clone()
            } else if let Some(arr) = ["stations", "feeds", "results", "podcasts", "entries"]
                .iter()
                .find_map(|k| data[k].as_array())
            {
                arr.clone()
            } else if data.is_object() {
                vec![data]
            } else {
                return Err("Missing directory array".into());
            }
        }
        Err(first_err) => {
            // Support newline-delimited JSON (NDJSON) objects.
            let mut ndjson = Vec::new();
            for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let item = serde_json::from_str::<Value>(line).map_err(|_| err(&first_err))?;
                if item.is_object() {
                    ndjson.push(item);
                }
            }
            if ndjson.is_empty() {
                return Err(err(first_err));
            }
            ndjson
        }
    };
    let mut rows = Vec::new();
    for item in &items {
        let field = |keys: &[&str]| {
            keys.iter()
                .find_map(|k| item[k].as_str().filter(|s| !s.is_empty()))
                .unwrap_or("")
        };
        let feed_url = field(&["feedUrl", "feed_url", "xmlUrl", "feedURL"]);
        let podcast = !feed_url.is_empty() || default_podcast;
        let link = if feed_url.is_empty() {
            field(&["url_resolved", "url", "stream_url", "stream", "listen_url"])
        } else {
            feed_url
        };
        let Ok(url) = join(base, link) else {
            continue;
        };
        if !is_usable_url(&url) {
            continue;
        }
        let mut row = Entry::new(
            if podcast { "feed" } else { "station" },
            field(&["name", "title", "collectionName", "trackName"]),
            &url,
        );
        let mut tag_parts: Vec<&str> = Vec::new();
        match &item["tags"] {
            Value::String(s) if !s.trim().is_empty() => tag_parts.push(s.trim()),
            Value::Array(arr) => {
                for v in arr {
                    if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        tag_parts.push(s);
                    }
                }
            }
            _ => {}
        }
        for k in [
            "country",
            "countrycode",
            "language",
            "genre",
            "primaryGenreName",
            "author",
            "artistName",
        ] {
            if let Some(s) = item[k].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                tag_parts.push(s);
            }
        }
        row.tags = tag_parts.join(" ");
        row.country = field(&["country", "countrycode"]).into();
        row.language = field(&["language"]).into();
        row.codec = field(&["codec", "type"]).into();
        row.bitrate_kbps = item["bitrate_kbps"]
            .as_u64()
            .or_else(|| item["bitrate"].as_u64())
            .or_else(|| field(&["bitrate"]).parse().ok())
            .unwrap_or(0);
        rows.push(row);
    }
    Listing::new("json", rows)
}

fn hls(text: &str, base: &RadioUrl) -> R<Listing> {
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
    let parsed = parse_hls_with(text, |s| join(base, s).map(|u| u.to_string()))?;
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
                    if let Ok(uri) = join(base, field("URI")) {
                        if is_usable_url(&uri) {
                            let row = Entry::new("station", field("NAME"), &uri);
                            if field("DEFAULT") == "YES" {
                                rows.insert(0, row);
                            } else {
                                rows.push(row);
                            }
                        }
                    }
                }
            }
            for v in variants {
                if let Ok(url) = location(&v.uri) {
                    if is_usable_url(&url) {
                        let mut row = Entry::new("station", "", &url);
                        row.bitrate_kbps = v.bandwidth / 1000;
                        row.codec = v.codecs.unwrap_or_default();
                        rows.push(row);
                    }
                }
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
            let parsed_segments = media_segments(text, segments)?;
            let target_url = if is_usable_url(base) {
                base.clone()
            } else {
                parsed_segments
                    .iter()
                    .filter_map(|s| location(&s.data.uri).ok())
                    .find(is_usable_url)
                    .ok_or("No usable entries in hls_media")?
            };
            let mut row = Entry::new("station", "", &target_url);
            row.codec = "HLS".into();
            Ok(Listing {
                format: "hls_media",
                rows: vec![row],
                media: Some(Media {
                    target_duration,
                    endlist,
                    segments: parsed_segments,
                }),
            })
        }
    }
}

fn m3u_attr<'a>(info: &'a str, key: &str) -> &'a str {
    let needle = format!("{key}=\"");
    info.split_once(&needle)
        .and_then(|(_, rest)| rest.split_once('"'))
        .map_or("", |(val, _)| val.trim())
}

pub(super) fn parse(text: &str, base: &RadioUrl, identity: &RadioUrl) -> R<Listing> {
    let text = text.trim_start_matches('\u{feff}').trim();
    if text.starts_with('<') {
        return xml_document(text, base, identity);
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
                if is_usable_url(&url) {
                    rows.push(Entry::new("station", title, &url));
                }
            }
        }
        return Listing::new("pls", rows);
    }
    let mut title = "";
    let mut tags = "";
    let mut country = "";
    let mut language = "";
    let mut bitrate = 0;
    let playlist =
        text.starts_with("#EXTM3U") || matches!(extension(base).as_str(), "m3u" | "m3u8");
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(info) = line.strip_prefix("#EXTINF:") {
            title = info.split_once(',').map_or("", |p| p.1);
            tags = m3u_attr(info, "group-title");
            country = m3u_attr(info, "tvg-country");
            language = m3u_attr(info, "tvg-language");
        } else if let Some(value) = line.strip_prefix("#EXTGRP:") {
            tags = value;
        } else if let Some(value) = line.strip_prefix("#EXTBR:") {
            bitrate = value.trim().parse().unwrap_or(0);
        } else if !line.starts_with('#') {
            if !playlist && !line.contains("://") {
                return Err("Unrecognized directory or playlist".into());
            }
            if let Ok(url) = join(base, line) {
                if is_usable_url(&url) {
                    let mut row = Entry::new("station", title, &url);
                    row.tags = tags.into();
                    row.country = country.into();
                    row.language = language.into();
                    row.bitrate_kbps = bitrate;
                    rows.push(row);
                }
            }
            title = "";
            tags = "";
            country = "";
            language = "";
            bitrate = 0;
        }
    }
    Listing::new("m3u", rows)
}
