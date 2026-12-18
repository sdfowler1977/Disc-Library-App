// Keep the disc selection immutable across remuxes. A single AC-3 input
// always receives the first private audio ID in the staged program stream.
pub(crate) fn reader_audio(idx: &serde_json::Value) -> Option<u64> {
    if idx["reader_audio"].is_null() {
        idx["audio_id"].as_u64()
    } else {
        idx["reader_audio"].as_u64().filter(|x| *x == 128)
    }
}
pub(crate) fn iso639_2(lang: u64) -> &'static str {
    let bytes = (lang as u16).to_be_bytes();
    match &bytes {
        b"en" => "eng",
        b"es" => "spa",
        b"fr" => "fra",
        b"de" => "deu",
        b"it" => "ita",
        b"pt" => "por",
        b"ja" => "jpn",
        b"zh" => "zho",
        b"ko" => "kor",
        b"ru" => "rus",
        b"nl" => "nld",
        b"pl" => "pol",
        b"sv" => "swe",
        b"no" | b"nb" | b"nn" => "nor",
        b"da" => "dan",
        b"fi" => "fin",
        b"cs" => "ces",
        b"hu" => "hun",
        b"el" => "ell",
        b"he" | b"iw" => "heb",
        b"ar" => "ara",
        b"hi" => "hin",
        b"th" => "tha",
        b"vi" => "vie",
        b"tr" => "tur",
        _ => "und",
    }
}

fn language_label(code: &str, role: u64) -> String {
    let base = match code {
        "eng" => "English",
        "spa" => "Spanish",
        "fra" => "French",
        "deu" => "German",
        "ita" => "Italian",
        "por" => "Portuguese",
        "jpn" => "Japanese",
        "zho" => "Chinese",
        "kor" => "Korean",
        "rus" => "Russian",
        "nld" => "Dutch",
        "pol" => "Polish",
        "swe" => "Swedish",
        "nor" => "Norwegian",
        "dan" => "Danish",
        "fin" => "Finnish",
        "ces" => "Czech",
        "hun" => "Hungarian",
        "ell" => "Greek",
        "heb" => "Hebrew",
        "ara" => "Arabic",
        "hin" => "Hindi",
        "tha" => "Thai",
        "vie" => "Vietnamese",
        "tur" => "Turkish",
        _ => "Alternate Audio",
    };
    match role {
        2 => format!("{base} Audio Description"),
        3 | 4 => format!("{base} Commentary"),
        _ => base.to_string(),
    }
}

pub(crate) fn alternate_tracks(idx: &serde_json::Value) -> Vec<(u64, &'static str, String)> {
    let primary = idx["audio_id"].as_u64().map(|x| x & 7);
    let mut tracks: Vec<(u64, u64, u64)> = idx["tracks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| {
            let s = x["stream"].as_u64().filter(|s| *s < 8)?;
            if Some(s) == primary {
                return None;
            }
            Some((s, x["lang"].as_u64().unwrap_or_default(), x["role"].as_u64().unwrap_or_default()))
        })
        .collect();
    tracks.sort_by_key(|&(s, lang, _)| (lang != 25966, s));
    tracks
        .into_iter()
        .map(|(s, lang, role)| {
            let code = iso639_2(lang);
            (128 + s, code, language_label(code, role))
        })
        .collect()
}

pub(crate) fn prefer_english(idx: &mut serde_json::Value) {
    let tracks = idx["tracks"].as_array().cloned().unwrap_or_default();
    let resolved: Vec<crate::disc_optical::ifo::ResolvedAudioTrack> = tracks
        .iter()
        .filter_map(|x| {
            let stream = x["stream"].as_u64().filter(|s| *s < 8)? as u8;
            let lang_code = x["lang"].as_u64().unwrap_or(0) as u16;
            let lb = lang_code.to_be_bytes();
            let language = if lb[0].is_ascii_alphabetic() && lb[1].is_ascii_alphabetic() {
                String::from_utf8_lossy(&lb).to_ascii_lowercase()
            } else {
                "und".to_string()
            };
            let role = crate::disc_optical::ifo::AudioRole::from_code(
                x["role"].as_u64().unwrap_or(0) as u8,
            );
            let channels = x["channels"].as_u64().unwrap_or(6) as u8;
            Some(crate::disc_optical::ifo::ResolvedAudioTrack {
                track: crate::disc_optical::ifo::AudioTrack {
                    index: stream,
                    coding: crate::disc_optical::ifo::AudioCoding::Ac3,
                    channels,
                    language,
                    role,
                },
                available: true,
                substream_id: 0x80 + stream,
            })
        })
        .collect();
    let picked = crate::disc_optical::ifo::select_default_audio_track(&resolved, "en");
    if let Some(best) = picked.filter(|t| t.track.language == "en") {
        let n = (best.substream_id & 7) as u64;
        idx["audio_id"] = json!(48512 + n);
        idx["language"] = json!("eng");
    } else if let Some(stream) = idx["audio_id"].as_u64().map(|x| x & 7) {
        if let Some(lang) = tracks
            .iter()
            .find(|x| x["stream"].as_u64() == Some(stream))
            .and_then(|x| x["lang"].as_u64())
        {
            idx["language"] = json!(iso639_2(lang));
        }
    } else if let Some(best) = picked {
        let n = (best.substream_id & 7) as u64;
        idx["audio_id"] = json!(48512 + n);
        if let Some(lang) = tracks
            .iter()
            .find(|x| x["stream"].as_u64() == Some(n))
            .and_then(|x| x["lang"].as_u64())
        {
            idx["language"] = json!(iso639_2(lang));
        }
    }
}
fn reader_audio_option(protocol: &str, idx: &serde_json::Value) -> R<String> {
    let stream = idx["audio_id"]
        .as_u64()
        .filter(|x| (128..=135).contains(&(x & 255)))
        .ok_or("Invalid DVD soundtrack")?
        & 7;
    if protocol == "dvd" {
        return Ok(format!(":audio-track-id={}", 48512 + stream));
    }
    let tracks = idx["tracks"].as_array().ok_or("Missing DVD audio map")?;
    let track = tracks
        .iter()
        .find(|x| x["stream"] == stream)
        .ok_or("DVD audio track unavailable")?;
    let code = (track["lang"].as_u64().unwrap_or_default() as u16).to_be_bytes();
    if code.iter().all(u8::is_ascii_lowercase)
        && tracks.iter().filter(|x| x["lang"] == track["lang"]).count() == 1
    {
        return Ok(format!(
            ":audio-language={},none",
            std::str::from_utf8(&code).unwrap()
        ));
    }
    let channel = idx["audio_channels"][stream.to_string()]
        .as_u64()
        .or_else(|| {
            tracks
                .iter()
                .position(|x| x["stream"] == stream)
                .map(|i| i as u64)
        })
        .ok_or("Missing audio channel")?;
    Ok(format!(":audio-track={channel}"))
}
#[test]
fn dvd_english_priority_and_remap() {
    let mut idx = json!({"audio_id":48512,"tracks":[{"stream":0,"role":1,"lang":26226},{"stream":1,"role":1,"lang":25966},{"stream":2,"role":3,"lang":25966}]});
    prefer_english(&mut idx);
    assert_eq!(idx["audio_id"], 48513);
    assert_eq!(reader_audio(&idx), Some(48513));
    assert_eq!(
        reader_audio_option("dvd", &idx).unwrap(),
        ":audio-track-id=48513"
    );
    assert_eq!(
        reader_audio_option("dvdsimple", &idx).unwrap(),
        ":audio-track=1"
    );
    idx["reader_audio"] = json!(128);
    assert_eq!(reader_audio(&idx), Some(128));
    assert_eq!(idx["language"], "eng");
}
#[cfg(test)]
#[test]
#[ignore]
fn dvd_language_fixture() {
    let Some(d) = std::env::var_os("DISC_LANGUAGE_FIXTURE") else {
        return;
    };
    let base = Path::new(&d);
    let vlc = std::env::var_os("DISC_VLC").unwrap();
    for key in 0..6 {
        let out = base.join(format!("pick{key}"));
        fs::create_dir_all(&out).unwrap();
        let mut idx = json!({"audio_id":48512+(1-key%2),"tracks":[{"stream":0,"role":1,"lang":26226},{"stream":1,"role":1,"lang":25966}]});
        if key >= 4 {
            idx["tracks"][0]["lang"] = json!(25966)
        }
        let mut c = reader_command(
            Path::new(&vlc),
            &out,
            &base.join("dual"),
            if key == 2 || key == 3 {
                "dvd"
            } else {
                "dvdsimple"
            },
            1,
            1,
            3,
            None,
            &idx,
        )
        .unwrap();
        let _ = fs::remove_file(out.join("reader.log"));
        let _ = fs::remove_file(out.join("feature.mpg"));
        assert!(c.output().unwrap().status.success());
        let log = fs::read_to_string(out.join("reader.log")).unwrap();
        assert_eq!(log.matches("ps debug: adding input codec=a52").count(),1);
        let ff=std::env::var_os("DISC_FFMPEG").unwrap();
        let extract=|file:&Path,n:usize|{
            let mut cmd=Command::new(&ff);
            #[cfg(windows)] cmd.creation_flags(0x08000000);
            let r=cmd.arg("-i").arg(file).args(["-map",&format!("0:a:{n}"),"-c","copy","-f","ac3","pipe:1"]).output().unwrap();
            assert!(r.status.success());
            r.stdout
        };
        let audio=extract(&out.join("feature.mpg"),0);
        let src=base.join("dual/VIDEO_TS/VTS_01_1.VOB");
        let expected=extract(&src,1-key%2);
        let other=extract(&src,key%2);
        assert!(audio.len()>50000);
        for packet in audio.chunks_exact(768).take(60).step_by(10){
            assert!(expected[..115000].windows(packet.len()).any(|x|x==packet));
            assert!(!other[..115000].windows(packet.len()).any(|x|x==packet));
        }
    }
}

#[test]
fn multi_track_english_first_and_iso_codes() {
    let mut idx = json!({
        "audio_id": 48512,
        "tracks": [
            {"stream": 0, "role": 1, "lang": 25971},
            {"stream": 1, "role": 1, "lang": 26226},
            {"stream": 2, "role": 1, "lang": 25966},
            {"stream": 3, "role": 3, "lang": 25966}
        ]
    });
    prefer_english(&mut idx);
    assert_eq!(idx["audio_id"], 48514);
    assert_eq!(idx["language"], "eng");
    assert_eq!(reader_audio(&idx), Some(48514));
    let alts = alternate_tracks(&idx);
    assert_eq!(alts.len(), 3);
    assert_eq!(alts[0], (131, "eng", "English Commentary".to_string()));
    assert_eq!(alts[1], (128, "spa", "Spanish".to_string()));
    assert_eq!(alts[2], (129, "fra", "French".to_string()));
}

#[test]
fn book_of_life_layout_prefers_english_main_51_over_vi_and_french() {
    let mut idx = json!({
        "audio_id": 48515,
        "tracks": [
            {"stream": 0, "role": 0, "lang": 25966, "channels": 6},
            {"stream": 1, "role": 2, "lang": 25966, "channels": 6},
            {"stream": 2, "role": 0, "lang": 25971, "channels": 6},
            {"stream": 3, "role": 0, "lang": 26226, "channels": 6}
        ]
    });
    prefer_english(&mut idx);
    assert_eq!(idx["audio_id"], 48512);
    assert_eq!(idx["language"], "eng");
    assert_eq!(reader_audio(&idx), Some(48512));
}

#[test]
fn prefers_english_51_over_earlier_english_stereo() {
    let mut idx = json!({
        "audio_id": 48512,
        "tracks": [
            {"stream": 0, "role": 1, "lang": 25966, "channels": 2},
            {"stream": 1, "role": 1, "lang": 25966, "channels": 6}
        ]
    });
    prefer_english(&mut idx);
    assert_eq!(idx["audio_id"], 48513);
    assert_eq!(idx["language"], "eng");
}
