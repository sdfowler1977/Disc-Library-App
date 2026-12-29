//! The mezzanine codecs and the rate controls the ingest pre-work offers.
//!
//! The catalog is the product's own: every entry names a codec the product
//! writes natively and, for the inter-frame codecs, the bitrate the native
//! encoder is driven with.

use serde_json::{json, Value};

use crate::media_pipeline::h264::RateControlMode;
use crate::media_pipeline::prores::ProResProfile;

use super::dnxhr::DnxhrProfile;
use super::R;

/// The codecs a mezzanine can be written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MezzanineCodec {
    /// A ProRes 422 profile.
    ProRes(ProResProfile),
    /// A DNxHR profile.
    Dnxhr(DnxhrProfile),
    /// H.264, the inter-frame codec with the rate controls.
    H264,
}

impl MezzanineCodec {
    /// Read a codec from its catalog key.
    pub fn parse(raw: &str) -> Option<Self> {
        let text = raw.trim().to_ascii_lowercase();
        if let Some(profile) = ProResProfile::parse(&text) {
            return Some(Self::ProRes(profile));
        }
        if let Some(profile) = DnxhrProfile::parse(&text) {
            return Some(Self::Dnxhr(profile));
        }
        match text.as_str() {
            "h264" | "avc" | "avc1" | "x264" => Some(Self::H264),
            _ => None,
        }
    }

    /// The catalog key of the codec.
    pub fn key(self) -> String {
        match self {
            Self::ProRes(ProResProfile::Proxy) => "prores_proxy".to_owned(),
            Self::ProRes(ProResProfile::Lt) => "prores_lt".to_owned(),
            Self::ProRes(ProResProfile::Standard) => "prores_422".to_owned(),
            Self::ProRes(ProResProfile::Hq) => "prores_hq".to_owned(),
            Self::ProRes(ProResProfile::ProRes4444) => "prores_4444".to_owned(),
            Self::ProRes(ProResProfile::ProRes4444Xq) => "prores_4444_xq".to_owned(),
            Self::Dnxhr(profile) => profile.key().to_owned(),
            Self::H264 => "h264".to_owned(),
        }
    }

    /// The name of the codec as it is shown.
    pub fn label(self) -> String {
        match self {
            Self::ProRes(profile) => match profile {
                ProResProfile::Proxy => "ProRes 422 Proxy".to_owned(),
                ProResProfile::Lt => "ProRes 422 LT".to_owned(),
                ProResProfile::Standard => "ProRes 422".to_owned(),
                ProResProfile::Hq => "ProRes 422 HQ".to_owned(),
                ProResProfile::ProRes4444 => "ProRes 4444".to_owned(),
                ProResProfile::ProRes4444Xq => "ProRes 4444 XQ".to_owned(),
            },
            Self::Dnxhr(profile) => match profile {
                DnxhrProfile::Lb => "DNxHR LB".to_owned(),
                DnxhrProfile::Hq => "DNxHR HQ".to_owned(),
                DnxhrProfile::Sq => "DNxHR SQ".to_owned(),
                DnxhrProfile::Hqx => "DNxHR HQX".to_owned(),
            },
            Self::H264 => "H.264".to_owned(),
        }
    }

    /// The sample entry fourcc of the codec.
    pub fn fourcc(self) -> [u8; 4] {
        match self {
            Self::ProRes(profile) => profile.fourcc(),
            Self::Dnxhr(profile) => profile.fourcc(),
            Self::H264 => *b"avc1",
        }
    }

    /// The container the codec is written in.
    pub fn container(self) -> &'static str {
        "mov"
    }

    /// How many bits per colour sample the codec keeps.
    pub fn bit_depth(self) -> usize {
        match self {
            Self::ProRes(profile) => {
                if profile.is_444() {
                    12
                } else {
                    10
                }
            }
            Self::Dnxhr(profile) => profile.bit_depth(),
            Self::H264 => 8,
        }
    }

    /// True when the codec codes every picture on its own.
    ///
    /// The intra codecs are edited frame by frame, which is what an editing
    /// session wants from a mezzanine.
    pub fn is_intra(self) -> bool {
        !matches!(self, Self::H264)
    }
}

/// How the encoder is driven.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateControl {
    /// One pass at a target bitrate with a ceiling.
    Vbr1Pass {
        /// The target bitrate in kilobits per second.
        target_kbps: u32,
        /// The ceiling in kilobits per second.
        max_kbps: Option<u32>,
    },
    /// Two passes: an analysis pass and an encoding pass.
    Vbr2Pass {
        /// The target bitrate in kilobits per second.
        target_kbps: u32,
        /// The ceiling in kilobits per second.
        max_kbps: Option<u32>,
    },
    /// A constant rate factor.
    Crf(u8),
    /// A constant quantiser.
    Cqp(u8),
}

impl RateControl {
    /// Read a rate control from its name.
    ///
    /// The bitrates and the rate factor are read from the fields beside it;
    /// the name only picks the mode. Values outside the advertised numeric
    /// bounds (`target_kbps >= 1`, `max_kbps >= 1`, `crf` in `0..=51`) are
    /// rejected.
    pub fn parse(
        raw: &str,
        target_kbps: Option<u32>,
        max_kbps: Option<u32>,
        crf: Option<u8>,
    ) -> Option<Self> {
        if target_kbps == Some(0) || max_kbps == Some(0) {
            return None;
        }
        if crf.is_some_and(|value| value > super::MAX_CRF) {
            return None;
        }
        match raw.trim().to_ascii_lowercase().as_str() {
            "vbr_1pass" | "vbr1pass" | "vbr" | "1pass" => Some(Self::Vbr1Pass {
                target_kbps: target_kbps.unwrap_or(8_000),
                max_kbps,
            }),
            "vbr_2pass" | "vbr2pass" | "2pass" => Some(Self::Vbr2Pass {
                target_kbps: target_kbps.unwrap_or(8_000),
                max_kbps,
            }),
            "crf" => Some(Self::Crf(crf.unwrap_or(23))),
            "cqp" => Some(Self::Cqp(crf.unwrap_or(22))),
            _ => None,
        }
    }

    /// The target bitrate the encoder is driven with.
    ///
    /// The rate controls that do not name a bitrate are driven with the
    /// product's own default.
    pub fn target_bitrate(self) -> Option<u32> {
        match self {
            Self::Vbr1Pass { target_kbps, .. } | Self::Vbr2Pass { target_kbps, .. } => {
                Some(target_kbps)
            }
            Self::Crf(_) | Self::Cqp(_) => None,
        }
    }

    /// The ceiling the encoder is held to.
    pub fn max_bitrate(self) -> Option<u32> {
        match self {
            Self::Vbr1Pass { max_kbps, .. } | Self::Vbr2Pass { max_kbps, .. } => max_kbps,
            Self::Crf(_) | Self::Cqp(_) => None,
        }
    }

    /// The name of the rate control.
    pub fn key(self) -> &'static str {
        match self {
            Self::Vbr1Pass { .. } => "vbr_1pass",
            Self::Vbr2Pass { .. } => "vbr_2pass",
            Self::Crf(_) => "crf",
            Self::Cqp(_) => "cqp",
        }
    }

    /// The rate control as the native encoder takes it.
    ///
    /// The native encoder holds the bitrates in its own configuration, so
    /// only the mode comes across here.
    pub fn to_encoder_mode(self) -> RateControlMode {
        match self {
            Self::Vbr1Pass { .. } => RateControlMode::Vbr,
            Self::Vbr2Pass { .. } => RateControlMode::Vbr2Pass,
            Self::Crf(value) => RateControlMode::Crf { crf: value },
            Self::Cqp(value) => RateControlMode::Cqp { qp: value },
        }
    }

    /// The rate control as a report entry.
    pub fn to_value(self) -> Value {
        match self {
            Self::Vbr1Pass {
                target_kbps,
                max_kbps,
            }
            | Self::Vbr2Pass {
                target_kbps,
                max_kbps,
            } => json!({
                "mode": self.key(),
                "target_bitrate_kbps": target_kbps,
                "max_bitrate_kbps": max_kbps,
            }),
            Self::Crf(value) => json!({ "mode": "crf", "crf": value }),
            Self::Cqp(value) => json!({ "mode": "cqp", "qscale": value }),
        }
    }
}

/// One named combination of codec and rate control.
#[derive(Debug, Clone, Copy)]
pub struct Preset {
    /// The catalog key of the preset.
    pub key: &'static str,
    /// The name of the preset as it is shown.
    pub label: &'static str,
    /// The codec the preset writes.
    pub codec: MezzanineCodec,
    /// The rate control the preset drives the encoder with.
    pub rate_control: Option<RateControl>,
    /// What the preset is for.
    pub note: &'static str,
}

/// Every preset the ingest pre-work offers.
pub const PRESETS: &[Preset] = &[
    Preset {
        key: "prores_422_master",
        label: "ProRes 422 master",
        codec: MezzanineCodec::ProRes(ProResProfile::Standard),
        rate_control: None,
        note: "The mezzanine an editing session cuts from; every picture is coded on its own.",
    },
    Preset {
        key: "prores_hq_master",
        label: "ProRes 422 HQ master",
        codec: MezzanineCodec::ProRes(ProResProfile::Hq),
        rate_control: None,
        note: "The same picture with more colour detail kept.",
    },
    Preset {
        key: "prores_proxy_edit",
        label: "ProRes 422 Proxy edit copy",
        codec: MezzanineCodec::ProRes(ProResProfile::Proxy),
        rate_control: None,
        note: "A light edit copy that still cuts frame by frame.",
    },
    Preset {
        key: "dnxhr_lb_master",
        label: "DNxHR LB master",
        codec: MezzanineCodec::Dnxhr(DnxhrProfile::Lb),
        rate_control: None,
        note: "The mezzanine codec with the smallest files of the DNxHR family.",
    },
    Preset {
        key: "dnxhr_sq_master",
        label: "DNxHR SQ master",
        codec: MezzanineCodec::Dnxhr(DnxhrProfile::Sq),
        rate_control: None,
        note: "DNxHR at the higher quality of the eight bit family.",
    },
    Preset {
        key: "dnxhr_hq_master",
        label: "DNxHR HQ master",
        codec: MezzanineCodec::Dnxhr(DnxhrProfile::Hq),
        rate_control: None,
        note: "The highest quality of the eight bit DNxHR family.",
    },
    Preset {
        key: "dnxhr_hqx_master",
        label: "DNxHR HQX master",
        codec: MezzanineCodec::Dnxhr(DnxhrProfile::Hqx),
        rate_control: None,
        note: "The ten bit DNxHR profile, for a session that needs the extra colour depth.",
    },
    Preset {
        key: "h264_vbr_1pass_1080p",
        label: "H.264 variable bitrate, one pass, 1080p",
        codec: MezzanineCodec::H264,
        rate_control: Some(RateControl::Vbr1Pass {
            target_kbps: 8_000,
            max_kbps: Some(12_000),
        }),
        note: "One analysis-free pass at a target bitrate with a ceiling.",
    },
    Preset {
        key: "h264_vbr_2pass_1080p",
        label: "H.264 variable bitrate, two passes, 1080p",
        codec: MezzanineCodec::H264,
        rate_control: Some(RateControl::Vbr2Pass {
            target_kbps: 8_000,
            max_kbps: Some(12_000),
        }),
        note: "An analysis pass and an encoding pass that spend the bitrate where it is needed.",
    },
    Preset {
        key: "h264_vbr_1pass_4k",
        label: "H.264 variable bitrate, one pass, 4K",
        codec: MezzanineCodec::H264,
        rate_control: Some(RateControl::Vbr1Pass {
            target_kbps: 40_000,
            max_kbps: Some(60_000),
        }),
        note: "One pass at the bitrate a 4K picture needs.",
    },
    Preset {
        key: "h264_vbr_2pass_4k",
        label: "H.264 variable bitrate, two passes, 4K",
        codec: MezzanineCodec::H264,
        rate_control: Some(RateControl::Vbr2Pass {
            target_kbps: 40_000,
            max_kbps: Some(60_000),
        }),
        note: "An analysis pass and an encoding pass for a 4K picture.",
    },
    Preset {
        key: "h264_crf_18",
        label: "H.264 constant rate factor 18",
        codec: MezzanineCodec::H264,
        rate_control: Some(RateControl::Crf(18)),
        note: "A constant quality factor that keeps the picture and spends the bits on it.",
    },
];

/// The preset catalog as a report.
pub fn preset_catalog() -> Value {
    json!(PRESETS
        .iter()
        .map(|preset| json!({
            "key": preset.key,
            "label": preset.label,
            "codec": preset.codec.key(),
            "codec_label": preset.codec.label(),
            "rate_control": preset.rate_control.map(|mode| mode.to_value()),
            "note": preset.note,
        }))
        .collect::<Vec<Value>>())
}

/// The rate control catalog as a report.
pub fn rate_control_catalog() -> Value {
    json!([
        {
            "key": "vbr_1pass",
            "label": "One-pass variable bitrate",
            "note": "The encoder spends the target bitrate where the picture needs it in one pass.",
        },
        {
            "key": "vbr_2pass",
            "label": "Two-pass variable bitrate",
            "note": "The encoder measures every picture first and then spends the bitrate where it is needed.",
        },
        {
            "key": "crf",
            "label": "Constant rate factor",
            "note": "A constant quality factor that keeps the picture and spends the bits on it.",
        },
        {
            "key": "cqp",
            "label": "Constant quantizer",
            "note": "A constant quantizer that keeps the picture and spends the bits on it.",
        }
    ])
}

/// The codec catalog as a report.
///
/// The depth a codec carries is the depth the product's own writer writes, so
/// the catalog never names a depth the file does not hold.
pub fn codec_catalog() -> Value {
    let entries: &[MezzanineCodec] = &[
        MezzanineCodec::ProRes(ProResProfile::Proxy),
        MezzanineCodec::ProRes(ProResProfile::Lt),
        MezzanineCodec::ProRes(ProResProfile::Standard),
        MezzanineCodec::ProRes(ProResProfile::Hq),
        MezzanineCodec::Dnxhr(DnxhrProfile::Lb),
        MezzanineCodec::Dnxhr(DnxhrProfile::Sq),
        MezzanineCodec::Dnxhr(DnxhrProfile::Hq),
        MezzanineCodec::Dnxhr(DnxhrProfile::Hqx),
        MezzanineCodec::H264,
    ];
    json!(entries
        .iter()
        .map(|codec| json!({
            "key": codec.key(),
            "label": codec.label(),
            "fourcc": String::from_utf8_lossy(&codec.fourcc()),
            "bit_depth": codec.bit_depth(),
            "intra": codec.is_intra(),
        }))
        .collect::<Vec<Value>>())
}

/// Read a codec name, or explain why it cannot be read.
pub fn resolve_codec(raw: Option<&str>) -> R<Option<MezzanineCodec>> {
    match raw {
        None => Ok(None),
        Some(text) => MezzanineCodec::parse(text).map(Some).ok_or_else(|| {
            format!(
                "premiere_ingest: unknown codec {text:?}; expected one of {}",
                CODEC_KEYS.join(", ")
            )
        }),
    }
}

/// The codec keys the catalog names.
pub const CODEC_KEYS: &[&str] = &[
    "prores_proxy",
    "prores_lt",
    "prores_422",
    "prores_hq",
    "dnxhr_lb",
    "dnxhr_sq",
    "dnxhr_hq",
    "dnxhr_hqx",
    "h264",
];

/// Read a rate control name, or explain why it cannot be read.
pub fn resolve_rate_control(raw: Option<&str>) -> R<Option<RateControl>> {
    match raw {
        None => Ok(None),
        Some(text) => RateControl::parse(text, None, None, None)
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "premiere_ingest: unknown rate control {text:?}; expected vbr_1pass, vbr_2pass, crf or cqp"
                )
            }),
    }
}

/// Read a preset name, or explain why it cannot be read.
pub fn resolve_preset(raw: Option<&str>) -> R<Option<&'static Preset>> {
    match raw {
        None => Ok(None),
        Some(text) => PRESETS
            .iter()
            .find(|preset| preset.key == text.trim().to_ascii_lowercase())
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "premiere_ingest: unknown preset {text:?}; expected one of {}",
                    PRESETS
                        .iter()
                        .map(|preset| preset.key)
                        .collect::<Vec<&str>>()
                        .join(", ")
                )
            }),
    }
}

/// The codec and rate control a request asks for.
///
/// The named preset fills the fields the request leaves unset, so a request
/// may name a preset and still override single fields.
pub fn resolve_codec_and_rate(
    request: &super::IngestRequest,
) -> R<(MezzanineCodec, Option<RateControl>)> {
    resolve_codec_and_rate_with(request, MezzanineCodec::ProRes(ProResProfile::Standard))
}

/// The request fields a named preset fills.
///
/// A preset is the named combination of a codec and a rate control, so the
/// fields it lists are the ones a caller who names the preset leaves to it.
pub fn preset_request_fields(name: &str) -> Option<Vec<(&'static str, Value)>> {
    let preset = PRESETS
        .iter()
        .find(|preset| preset.key == name.trim().to_ascii_lowercase())?;
    let mut fields: Vec<(&'static str, Value)> = vec![("codec", json!(preset.codec.key()))];
    if let Some(rate) = preset.rate_control {
        fields.push(("rate_control", json!(rate.key())));
        if let Some(target) = rate.target_bitrate() {
            fields.push(("target_bitrate", json!(target)));
        }
        if let Some(max) = rate.max_bitrate() {
            fields.push(("max_bitrate", json!(max)));
        }
        match rate {
            RateControl::Crf(value) | RateControl::Cqp(value) => {
                fields.push(("crf", json!(value)));
            }
            _ => {}
        }
    }
    Some(fields)
}

/// The codec and rate control a request asks for, with the given codec used
/// when the request names neither a codec nor a preset.
pub fn resolve_codec_and_rate_with(
    request: &super::IngestRequest,
    fallback: MezzanineCodec,
) -> R<(MezzanineCodec, Option<RateControl>)> {
    super::validate_numeric_bounds(request.target_bitrate, request.max_bitrate, request.crf)?;
    let preset = resolve_preset(request.preset.as_deref())?;
    let preset_rate = preset.and_then(|preset| preset.rate_control);
    // A preset fills the fields the request leaves unset, so the numbers of
    // the rate control it names are the numbers the request does not give.
    let target = request
        .target_bitrate
        .or_else(|| preset_rate.and_then(RateControl::target_bitrate));
    let max = request
        .max_bitrate
        .or_else(|| preset_rate.and_then(RateControl::max_bitrate));
    let crf = request.crf.or_else(|| match preset_rate {
        Some(RateControl::Crf(value)) | Some(RateControl::Cqp(value)) => Some(value),
        _ => None,
    });
    let rate_control = match request.rate_control.as_deref() {
        Some(raw) => Some(
            RateControl::parse(raw, target, max, crf).ok_or_else(|| {
                format!(
                    "premiere_ingest: unknown rate control {raw:?}; expected vbr_1pass, vbr_2pass, crf or cqp"
                )
            })?,
        ),
        None => match request.target_bitrate {
            Some(target) => Some(RateControl::Vbr1Pass {
                target_kbps: target,
                max_kbps: max,
            }),
            None => preset_rate,
        },
    };
    // A rate control is the H.264 encoder's control, so a request that asks
    // for one without naming a codec is asking for the H.264 mezzanine.
    let codec = match resolve_codec(request.codec.as_deref())? {
        Some(codec) => codec,
        None => preset.map(|preset| preset.codec).unwrap_or_else(|| {
            if rate_control.is_some() {
                MezzanineCodec::H264
            } else {
                fallback
            }
        }),
    };
    Ok((codec, rate_control))
}

/// The rate control a request asks for, with the preset's rate control as
/// the fallback.
pub fn resolve_rate_control_for(request: &super::IngestRequest) -> R<Option<RateControl>> {
    Ok(resolve_codec_and_rate(request)?.1)
}
