//! The unified transcode and restoration pipeline.
//!
//! A run takes a source program, plans the delivery for a playback profile,
//! restores and rescales every picture, converts the colour to what the
//! profile delivers, masters the soundtrack, writes the result into a
//! container that survives a crash, and checks that nothing about the author
//! of the program was written into the delivered file.
//!
//! Every stage is the product's own code and runs inside this process. The
//! picture engine can be pointed at a backend the user configured; when it is
//! not, the built-in software route produces every picture, so a run is
//! complete without any of it. The delivery profile, the encoder choice and
//! the memory budget each have a worked-out answer that needs nothing from
//! outside this program either.

use std::path::{Path, PathBuf};

use crate::audio_mastering::{
    self, DownmixTarget, MasteringReport, MasteringRequest, Soundtrack,
};
use crate::crash_safe_mp4::{Recorder, Sample, Summary, Track};
use crate::delivery_profiles::{DeliveryPlan, PlaybackProfile};
use crate::disc::R;
use crate::hdr_color::{self, ColourSpace, PictureSettings, ToneMapper, TransferFunction};
use crate::hdr_dynamic_meta;
use crate::hw_encoder_tuning::{
    self, EncoderPlatform, HardwareCapabilities, PictureFormat, PlanRequest, RateStep,
};
use crate::memory_budget::{self, ResidencyLedger, ResourceMode};
use crate::quality_guard;
use crate::recipe_history;
use crate::media_pipeline::aac;
use crate::media_pipeline::ac3;
use crate::media_pipeline::analysis;
use crate::media_pipeline::color;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::RealH264Encoder;
use crate::media_pipeline::metadata;
use crate::media_pipeline::mp4;
use crate::media_pipeline::profile::{self, Profile};
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::quality;
use crate::media_pipeline::source::{self, SourceKind};
use crate::media_pipeline::types::MemoryPolicy;
use crate::upscale_rust::{self, Route};

/// The stage a run is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Reading the source.
    Probe,
    /// Working out what the delivery looks like.
    Plan,
    /// Fitting the run into the memory budget.
    Budget,
    /// Restoring, scaling, colouring and coding the pictures.
    Pictures,
    /// Mastering and coding the soundtrack.
    Soundtrack,
    /// Closing the container.
    Container,
    /// Checking the delivered file.
    Verify,
}

impl Stage {
    /// The name of the stage as it is reported.
    pub fn label(self) -> &'static str {
        match self {
            Self::Probe => "probe",
            Self::Plan => "plan",
            Self::Budget => "budget",
            Self::Pictures => "pictures",
            Self::Soundtrack => "soundtrack",
            Self::Container => "container",
            Self::Verify => "verify",
        }
    }
}

/// What a run reports while it works.
#[derive(Clone, Debug, PartialEq)]
pub struct Progress {
    /// The stage the run is in.
    pub stage: Stage,
    /// How much of the stage is done.
    pub done: u64,
    /// How much the stage holds.
    pub total: u64,
    /// What the stage is doing.
    pub note: String,
}

impl Progress {
    /// One report.
    pub fn new(stage: Stage, done: u64, total: u64, note: &str) -> Self {
        Self {
            stage,
            done,
            total,
            note: note.to_owned(),
        }
    }
}

/// Something that follows a run.
pub trait Follower {
    /// Take one report.
    fn report(&mut self, progress: &Progress);
}

impl<F> Follower for F
where
    F: FnMut(&Progress),
{
    fn report(&mut self, progress: &Progress) {
        self(progress);
    }
}

/// The engine that produces the pictures.
#[derive(Clone, Debug, PartialEq)]
pub enum PictureRoute {
    /// The built-in software engine produces every picture.
    Software,
    /// A backend program the user configured produces the pictures.
    Backend(String),
    /// The built-in weights at the given path produce the pictures.
    Weights(PathBuf),
}

impl PictureRoute {
    /// The name of the route as it is reported.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Software => "software",
            Self::Backend(_) => "backend",
            Self::Weights(_) => "weights",
        }
    }
}

/// Where the delivered soundtrack comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum SoundtrackSource {
    /// Carry source tracks when present, leaving silent sources silent.
    Auto,
    /// The delivery carries no soundtrack.
    None,
    /// The soundtrack of the source program is delivered.
    FromSource,
    /// The soundtrack is read from a wave file.
    Wave(PathBuf),
}

/// What the pipeline should deliver.
#[derive(Clone, Debug)]
pub struct Request {
    /// The source program.
    pub source: PathBuf,
    /// Where the finished file is written.
    pub output: PathBuf,
    /// The playback profile the delivery is for.
    pub profile: PlaybackProfile,
    /// Where the delivered soundtrack comes from.
    pub soundtrack: SoundtrackSource,
    /// The engine that produces the pictures.
    pub picture: PictureRoute,
    /// The resource mode the run works in.
    pub resources: ResourceMode,
    /// The quality step the encoder is given.
    pub quality: RateStep,
    /// Whether the run asks for the hardware encoder.
    pub hardware: bool,
    /// The loudness the delivered soundtrack is brought to.
    pub loudness: f64,
    /// An explicit audio adjustment requires PCM mastering, even at the default value.
    pub audio_adjustment_explicit: bool,
    /// Whether the pictures are cleaned up before they are scaled.
    pub denoise: bool,
    /// Whether the pictures are sharpened after they are scaled.
    pub sharpen: bool,
}

impl Request {
    /// A request that delivers the source to the given profile with the
    /// software picture engine, the standard resource mode and no
    /// soundtrack.
    pub fn new(source: &Path, output: &Path, profile: PlaybackProfile) -> Self {
        Self {
            source: source.to_owned(),
            output: output.to_owned(),
            profile,
            soundtrack: SoundtrackSource::Auto,
            picture: PictureRoute::Software,
            resources: ResourceMode::Standard,
            quality: RateStep::Standard,
            hardware: false,
            loudness: -23.0,
            audio_adjustment_explicit: false,
            denoise: false,
            sharpen: false,
        }
    }
}

/// What a run produced.
#[derive(Clone, Debug)]
pub struct Report {
    /// The delivery that was planned.
    pub plan: DeliveryPlan,
    /// The route the picture engine took.
    pub route: Route,
    /// What the picture engine reports about itself.
    pub engine: String,
    /// The encoders the run was planned for.
    pub encoder: String,
    /// How many pictures were delivered.
    pub pictures: u64,
    /// How many bytes the picture track holds.
    pub video_bytes: u64,
    /// How many bytes the sound track holds.
    pub audio_bytes: u64,
    /// What the mastering pass measured, when a soundtrack was delivered.
    pub mastering: Option<MasteringReport>,
    /// AAC source coding was retained without PCM mastering; identifying fill data is removed.
    pub encoded_audio_preserved: bool,
    /// Resident system memory after the run.
    pub resident_system: u64,
    /// System memory left under the ceiling after the run.
    pub headroom_system: u64,
    /// The ceiling the run was held to.
    pub ceiling_system: u64,
    /// What the container holds.
    pub container: Summary,
    /// Whether the delivered file carries nothing about its author.
    pub metadata_clean: bool,
    /// What the quality guard measured of the delivery, when the delivery
    /// could be measured against the pictures it came from.
    pub quality: Option<QualityGuardReport>,
    /// What the product's learned history says about this source and this
    /// job.
    pub history: Option<RecipeHistoryOutcome>,
    /// What the audio says about the spoken language of the soundtracks,
    /// when the operator asked for the reading.
    pub spoken_language: Option<SpokenLanguageOutcome>,
}

/// What the quality guard measured of one delivery.
#[derive(Clone, Debug)]
pub struct QualityGuardReport {
    /// The measurement of the delivery against the pictures it came from.
    pub measurement: quality_guard::Measurement,
    /// The target the delivery was measured against.
    pub target: quality_guard::Target,
    /// Whether the delivery meets the target.
    pub meets: bool,
    /// The measurements that fell short, by name.
    pub shortfalls: Vec<&'static str>,
}

/// What the product's learned history says about one run.
#[derive(Clone, Debug)]
pub struct RecipeHistoryOutcome {
    /// The recipe the product suggested from its learned history before the
    /// run.
    pub warm_start: recipe_history::Recipe,
    /// What grounded that suggestion.
    pub basis: recipe_history::WarmBasis,
    /// Whether the finished job was recorded and the history kept.
    pub recorded: bool,
}

/// Run the pipeline.
///
/// The run reports every stage to the follower as it works. A run that
/// cannot finish says why and leaves the container it was writing in the
/// state the crash-safe writer keeps it in, so the part that was written can
/// still be recovered.
pub fn run(request: &Request, follower: &mut dyn Follower) -> R<Report> {
    if !request.output.extension().and_then(|s| s.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("mp4")) {
        return Err("Delivery output requires MP4".into());
    }
    report(follower, Stage::Probe, 0, 0, "Reading the source");
    let source = profile::profile(&request.source)?;
    let kind = source::detect(&request.source)?;
    let fallback = match kind {
        SourceKind::ProgramStream | SourceKind::Mpeg2Elementary => false,
        SourceKind::Mp4 => mp4::read_tracks(&request.source)?.iter()
            .find(|track| track.is_video())
            .is_some_and(|track| track.codec != "avc1"),
        _ => true,
    };
    let allow_encoded = request.soundtrack == SoundtrackSource::Auto
        && !request.audio_adjustment_explicit && request.loudness == -23.0;
    let runtime_reg = crate::engine_cli::runtime_settings().ok();
    let preferred_langs = parse_preferred_language_codes(
        runtime_reg
            .as_ref()
            .and_then(|r| r.get_text("disc.preferred_languages").ok())
            .as_deref()
            .unwrap_or("eng"),
    );
    let multi_lang_audio = runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("disc.multi_language_audio").ok())
        .unwrap_or(true);
    let keep_subtitles = runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("disc.keep_subtitles").ok())
        .unwrap_or(true);
    let subtitle_mode = runtime_reg
        .as_ref()
        .and_then(|r| r.get_text("disc.subtitle_mode").ok())
        .unwrap_or_else(|| "embedded".to_owned());

    let mut preserved_matroska = Vec::new();
    let clip = if fallback {
        match crate::footage::read(&request.source) {
            Ok(clip) => Some(clip),
            Err(error) if kind == SourceKind::Matroska && allow_encoded
                && error.contains("Unsupported AAC ") => {
                preserved_matroska = crate::legacy_footage::matroska_compressed_audio(&request.source)?
                    .ok_or(error)?;
                preserved_matroska.sort_by_key(|track| {
                    language_rank(&track.spec.language_iso639_2, &preferred_langs)
                });
                if !multi_lang_audio && preserved_matroska.len() > 1 {
                    preserved_matroska.truncate(1);
                }
                Some(crate::footage::read_picture_only(&request.source)?)
            }
            Err(error) => return Err(error),
        }
    } else { None };
    let can_copy_aac = |track: &mp4::Mp4Track| {
        track.codec == "mp4a" && track.sample_rate != 0 && track.sample_rate == track.timescale
            && crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config()).is_ok()
            && !track.sample_durations.contains(&0)
            && track.sample_durations.len() == track.sizes.len()
            && track.media_start < track.sample_durations.iter().map(|&n| u64::from(n)).sum()
    };
    let mut preserved = Vec::new();
    let mut soundtracks = match (&request.soundtrack, &clip) {
        (SoundtrackSource::None, _) => Vec::new(),
        (SoundtrackSource::Wave(path), _) => vec![audio_mastering::read_wave(path)?],
        (_, Some(clip)) if !clip.audio.is_empty() => {
            let mut tracks = clip.audio.clone();
            tracks.sort_by_key(|track| language_rank(&track.language, &preferred_langs));
            tracks
        }
        (SoundtrackSource::FromSource, Some(_)) => return Err("The source has no soundtrack to deliver".into()),
        (SoundtrackSource::Auto, Some(_)) => Vec::new(),
        (_, None) => match read_soundtracks(request, kind, &preferred_langs) {
            Ok(tracks) => tracks,
            Err(error) if kind == SourceKind::Mp4
                && allow_encoded
                && error.contains("Unsupported AAC ") => {
                preserved = mp4::read_tracks(&request.source)?.into_iter()
                    .filter(|track| track.handler == *b"soun").collect();
                if preserved.is_empty() || !preserved.iter().all(can_copy_aac) {
                    return Err(error);
                }
                preserved.sort_by_key(|track| language_rank(&track.language, &preferred_langs));
                if !multi_lang_audio && preserved.len() > 1 {
                    preserved.truncate(1);
                }
                Vec::new()
            }
            Err(error) => return Err(error),
        },
    };
    // The spoken language of each soundtrack is read from the audio itself
    // when the operator asked for it, so that a soundtrack which speaks
    // another language than its tag is named instead of being delivered on
    // the strength of the tag alone.
    let spoken = read_spoken_languages(&soundtracks, runtime_reg.as_ref(), &preferred_langs);
    if let Some(choice) = &spoken {
        report(follower, Stage::Soundtrack, 0, 0, "Reading the spoken language");
        let mut slots: Vec<Option<audio_mastering::Soundtrack>> =
            soundtracks.drain(..).map(Some).collect();
        for index in &choice.order {
            if let Some(track) = slots.get_mut(*index).and_then(|slot| slot.take()) {
                soundtracks.push(track);
            }
        }
    }
    if !multi_lang_audio && soundtracks.len() > 1 {
        // A soundtrack is only dropped when the audio does not say it
        // speaks another language than its tag. A disagreement is named and
        // every soundtrack is kept until the operator chooses.
        if spoken
            .as_ref()
            .map(|choice| choice.may_truncate)
            .unwrap_or(true)
        {
            soundtracks.truncate(1);
        }
    }
    // Preserve the original coding on automatic archival deliveries. Read
    // and validate the source normally first. A language disagreement,
    // reordering by speech, explicit mastering or an unrepresentable edit
    // keeps the PCM path. An analysis that retained the original ordering
    // can still be reported when we copy the source samples.
    let unchanged_order = spoken.as_ref().is_none_or(|choice| {
        choice.mismatched.is_empty() && choice.order.iter().copied().eq(0..choice.order.len())
    });
    if allow_encoded && request.profile == PlaybackProfile::ArchivalMaster
        && unchanged_order && !soundtracks.is_empty()
    {
        let count = soundtracks.len();
        match kind {
            SourceKind::Mp4 => {
                let mut tracks: Vec<_> = mp4::read_tracks(&request.source)?.into_iter()
                    .filter(|track| track.handler == *b"soun").collect();
                tracks.sort_by_key(|track| language_rank(&track.language, &preferred_langs));
                tracks.truncate(count);
                if tracks.len() == count && tracks.iter().all(can_copy_aac)
                    && tracks.iter().zip(&soundtracks).all(|(a,b)| a.language == b.language)
                {
                    preserved = tracks;
                    soundtracks.clear();
                }
            }
            SourceKind::Matroska => {
                if let Ok(Some(mut tracks)) = crate::legacy_footage::matroska_compressed_audio(&request.source) {
                    tracks.sort_by_key(|track| language_rank(&track.spec.language_iso639_2, &preferred_langs));
                    tracks.truncate(count);
                    if tracks.len() == count && tracks.iter().zip(&soundtracks)
                        .all(|(a,b)| a.spec.language_iso639_2 == b.language)
                    {
                        preserved_matroska = tracks;
                        soundtracks.clear();
                    }
                }
            }
            _ => {}
        }
    }
    let channels = soundtracks.first().map(|t| t.channels as u32)
        .or_else(|| preserved.first().map(|t| u32::from(t.channels)))
        .or_else(|| preserved_matroska.first().map(|t| u32::from(t.spec.channels))).unwrap_or(0);

    report(follower, Stage::Plan, 0, 0, "Choosing the delivery");
    let plan = request.profile.select(&source, channels)?;
    let encoder = plan_encoder(request, &plan);
    let measured_peak = measured_content_peak(&request.source, kind, &source);
    let colour = colour_settings(request.profile, &source, measured_peak);

    report(follower, Stage::Budget, 0, 0, "Fitting the run into the budget");
    crate::engine_cli::sync_memory_budget_settings()?;
    crate::engine_cli::sync_hardware_decode_settings()?;
    let policy = memory_budget::policy_for(request.resources);
    let ceiling = policy.system_ceiling();
    let mut ledger = ResidencyLedger::new(policy);
    let load = match ledger.load("picture chain", resident_bytes(&source, &plan), 0) {
        Ok(report) => report,
        Err(failure) => {
            return Err(format!(
                "The run needs {} bytes of resident memory and the budget allows {}",
                failure.system_bytes, failure.ceiling
            ))
        }
    };

    report(follower, Stage::Pictures, 0, 0, "Opening the container");
    let mut delivery = Delivery::open(request, &source, &plan, &soundtracks, &preserved,
        &preserved_matroska, colour, follower)?;

    // Prepare every soundtrack before picture delivery so each durable GOP
    // fragment carries synchronized audio packets alongside its pictures. A
    // crash or kill mid-delivery therefore preserves both video and audio.
    let mut mastering = None;
    for (index, track) in soundtracks.iter().enumerate() {
        report(follower, Stage::Soundtrack, 0, 0, "Mastering the soundtrack");
        let (mastered, measured) = match master_soundtrack(track, request, &plan) {
            Ok((mastered, measured)) => (mastered, Some(measured)),
            Err(error) if error == "The soundtrack is too quiet to measure" => {
                let target = match plan.audio.channels {
                    6 => DownmixTarget::SurroundFive,
                    _ => DownmixTarget::Stereo,
                };
                let mut folded = audio_mastering::downmix(
                    track,
                    target,
                    audio_mastering::LowFrequencyRouting::Drop,
                );
                folded.language = track.language;
                folded.name = track.name.clone();
                (folded, None)
            }
            Err(error) => return Err(error),
        };
        delivery.queue_mastered_soundtrack(index, &mastered)?;
        report(
            follower,
            Stage::Soundtrack,
            1,
            1,
            if measured.is_some() {
                "The soundtrack is mastered and coded"
            } else {
                "The quiet soundtrack is coded without loudness adjustment"
            },
        );
        if index == 0 {
            mastering = measured;
        }
    }
    if !preserved.is_empty() {
        report(
            follower,
            Stage::Soundtrack,
            0,
            preserved.len() as u64,
            "Preserving encoded AAC source samples without mastering",
        );
        delivery.queue_preserved_soundtracks(&preserved)?;
    }
    if !preserved_matroska.is_empty() {
        report(
            follower,
            Stage::Soundtrack,
            0,
            preserved_matroska.len() as u64,
            "Preserving encoded AAC source samples without mastering",
        );
        delivery.queue_preserved_matroska_soundtracks(&preserved_matroska)?;
    }

    delivery.deliver_pictures(follower, clip.as_ref())?;
    delivery.flush_remaining_audio(follower)?;

    report(follower, Stage::Container, 0, 0, "Closing the container");
    let route = delivery.route;
    let engine_report = delivery.engine_report.clone();
    let pictures = delivery.pictures;
    let video_bytes = delivery.video_bytes;
    let audio_bytes = delivery.audio_bytes;
    let container = delivery.recorder.finish()?;
    delivery.journal.finish();
    if keep_subtitles && matches!(subtitle_mode.as_str(), "sidecar_srt" | "all") {
        deliver_subtitle_sidecar(&request.source, kind, &delivery.output);
    }

    report(follower, Stage::Verify, 0, 0, "Checking the delivered file");
    verify_clean(&delivery.output)?;
    let quality = measure_delivery(&delivery.source, kind, &delivery.output).ok();
    let history = record_history(request, &plan, quality.as_ref());

    Ok(Report {
        plan: plan.clone(),
        route,
        engine: engine_report,
        encoder,
        pictures,
        video_bytes,
        audio_bytes,
        mastering,
        encoded_audio_preserved: !preserved.is_empty() || !preserved_matroska.is_empty(),
        resident_system: load.resident_system,
        headroom_system: load.headroom_system,
        ceiling_system: ceiling,
        container,
        metadata_clean: true,
        quality,
        history,
        spoken_language: spoken.map(|choice| SpokenLanguageOutcome {
            tracks: choice.tracks,
            mismatched: choice.mismatched,
        }),
    })
}

// ---------------------------------------------------------------------------
// The delivery
// ---------------------------------------------------------------------------

/// One soundtrack scheduled for GOP-aligned interleaving into the container.
struct InterleavedAudioTrack {
    track_index: usize,
    timescale: u32,
    delivered_ticks: u64,
    next_sample: usize,
    preserved_report: bool,
    source: InterleavedAudioSource,
}

enum InterleavedAudioSource {
    Frames(Vec<(Vec<u8>, u32)>),
    Mp4Track(mp4::Mp4Track),
}

impl InterleavedAudioTrack {
    fn sample_count(&self) -> usize {
        match &self.source {
            InterleavedAudioSource::Frames(frames) => frames.len(),
            InterleavedAudioSource::Mp4Track(track) => track.sample_durations.len(),
        }
    }
}

/// The container, the encoders and the picture engine of one run.
struct Delivery {
    source: PathBuf,
    output: PathBuf,
    plan: DeliveryPlan,
    recorder: Recorder,
    journal: crate::recording_recovery_prompt::Recording,
    picture_clock: u32,
    picture_ticks: u32,
    encoder: RealH264Encoder,
    engine: upscale_rust::Engine,
    topology: ComputeTopology,
    colour: Option<(PictureSettings, PictureSettings)>,
    sound_count: usize,
    interleaved_audio: Vec<InterleavedAudioTrack>,
    preserved_mp4_file: Option<std::fs::File>,
    pictures: u64,
    video_bytes: u64,
    audio_bytes: u64,
    route: Route,
    engine_report: String,
}

impl Delivery {
    /// Open the container and the encoders the plan asks for.
    fn open(
        request: &Request,
        source: &Profile,
        plan: &DeliveryPlan,
        soundtracks: &[Soundtrack],
        preserved: &[mp4::Mp4Track],
        preserved_matroska: &[crate::footage::CompressedAudioTrack],
        colour: Option<(PictureSettings, PictureSettings)>,
        follower: &mut dyn Follower,
    ) -> R<Delivery> {
        let upscale = upscale_rust::Plan::validate(
            u64::from(source.width),
            u64::from(source.height),
            u64::from(plan.width),
            u64::from(plan.height),
        )?;
        let (backend, weights) = match &request.picture {
            PictureRoute::Software => (String::new(), None),
            PictureRoute::Backend(command) => (command.clone(), None),
            PictureRoute::Weights(path) => (String::new(), Some(path.clone())),
        };
        let engine = upscale_rust::Engine::open(
            &backend,
            weights.as_deref(),
            upscale,
            request.denoise,
            request.sharpen,
        )?;
        let fps = picture_rate(plan);
        let encoder =
            RealH264Encoder::new(plan.width as usize, plan.height as usize, fps, plan.video_kbps);
        let mut tracks = vec![Track::picture(
            plan.width,
            plan.height,
            fps,
            *b"und",
            &encoder.avcc_record(),
        )];
        if let Some(source_track) = preserved_matroska.first() {
            if preserved_matroska.iter().any(|track| track.video_delay_ms != source_track.video_delay_ms) {
                return Err("Matroska tracks disagree about picture timing".into());
            }
            tracks[0].start_delay_ms = source_track.video_delay_ms;
        } else if !preserved.is_empty() {
            tracks[0].start_delay_ms = mp4::read_tracks(&request.source)?.iter()
                .find(|track| track.is_video()).map_or(0, |track| track.start_delay_ms);
        }
        for soundtrack in soundtracks {
            let config = plan.audio.encoder_config();
            let sound = aac::AacEncoder::with_config(config);
            let esds = aac_config(
                &sound.audio_specific_config(),
                config.bitrate_kbps.saturating_mul(1_000),
            );
            let mut audio_track = Track::sound(
                *b"mp4a",
                config.sample_rate,
                config.channels,
                soundtrack.language,
                &esds,
            );
            audio_track.name = soundtrack.name.clone();
            tracks.push(audio_track);
        }
        for source_track in preserved {
            let esds = aac_config(&source_track.audio_specific_config, 0);
            let mut audio_track = Track::sound(*b"mp4a", source_track.sample_rate,
                source_track.channels, source_track.language, &esds);
            audio_track.name = source_track.name.clone();
            audio_track.media_start = source_track.media_start;
            audio_track.start_delay_ms = source_track.start_delay_ms;
            tracks.push(audio_track);
        }
        for source_track in preserved_matroska {
            let mut audio_track = Track::sound(*b"mp4a", source_track.spec.sample_rate,
                source_track.spec.channels, source_track.spec.language_iso639_2,
                &aac_config(match &source_track.spec.codec {
                    mp4::AudioCodec::Aac { audio_specific_config } => audio_specific_config,
                    _ => return Err("Matroska source soundtrack is not AAC".into()),
                }, 0));
            audio_track.name = source_track.spec.name.clone();
            audio_track.media_start = source_track.media_start;
            tracks.push(audio_track);
        }
        let (clock, picture_ticks) = mp4::delayed_rate(fps, 1, tracks[0].start_delay_ms)?;
        tracks[0].timescale = clock;
        let sound_count = soundtracks.len() + preserved.len() + preserved_matroska.len();
        let recorder = Recorder::create(&request.output, &tracks)?;
        // The container must carry the picture track plus exactly one track
        // per soundtrack. A disagreement would send a soundtrack's samples to
        // the wrong track instead of failing here.
        if recorder.track_count() != sound_count + 1 {
            return Err("The container does not carry one track per soundtrack".into());
        }
        let journal = crate::recording_recovery_prompt::Recording::start(&request.output, "mp4");
        report(follower, Stage::Pictures, 0, 0, "The container is open");
        let topology = ComputeTopology::discover(
            match request.resources {
                ResourceMode::Standard => MemoryPolicy::Standard,
                ResourceMode::Performance => MemoryPolicy::Performance,
                ResourceMode::Yolo => MemoryPolicy::Yolo,
            },
            request.hardware,
        );
        Ok(Delivery {
            source: request.source.clone(),
            output: request.output.clone(),
            plan: plan.clone(),
            recorder,
            journal,
            picture_clock: clock,
            picture_ticks,
            encoder,
            engine,
            topology,
            colour,
            sound_count,
            interleaved_audio: Vec::new(),
            preserved_mp4_file: None,
            pictures: 0,
            video_bytes: 0,
            audio_bytes: 0,
            route: Route::Software,
            engine_report: String::new(),
        })
    }

    /// Offer one sample to the container, making what is already waiting
    /// durable first when it would grow past the ceiling the run was fitted
    /// into. A very long group of pictures must not hold more resident memory
    /// than the budget allows.
    fn feed(&mut self, track: usize, sample: &Sample) -> R<()> {
        if self.recorder.pending_bytes() as u64 >= self.topology.memory.resident_ceiling_bytes {
            self.recorder.flush_fragment()?;
        }
        self.recorder.add_sample(track, sample)
    }

    /// Deliver every picture of the source into the container.
    fn deliver_pictures(&mut self, follower: &mut dyn Follower, clip: Option<&crate::footage::Clip>) -> R<()> {
        if let Some(clip) = clip {
            if clip.frames.is_empty() || clip.width == 0 || clip.height == 0 {
                return Err("The source has no decodable pictures".into());
            }
            for frame in &clip.frames {
                let (y, u, v) = color::rgb24_to_yuv420p(frame, clip.width, clip.height)?;
                self.deliver_one(&Picture { width: clip.width, height: clip.height, y, u, v })?;
                report(follower, Stage::Pictures, self.pictures, clip.frames.len() as u64, "Delivering the pictures");
            }
            self.route = self.engine.route();
            self.engine_report = self.engine.describe();
            return Ok(());
        }
        let source = self.source.clone();
        let kind = source::detect(&source)?;
        let progress: &mut dyn Follower = follower;
        match kind {
            SourceKind::ProgramStream | SourceKind::Mpeg2Elementary => {
                let run = &mut *self;
                let deliver = |frame: &crate::media_pipeline::mpeg2::DecodedFrame| {
                    let picture = Picture {
                        width: frame.width,
                        height: frame.height,
                        y: frame.y.clone(),
                        u: frame.cb.clone(),
                        v: frame.cr.clone(),
                    };
                    run.deliver_one(&picture)?;
                    report(
                        &mut *progress,
                        Stage::Pictures,
                        run.pictures,
                        0,
                        "Delivering the pictures",
                    );
                    Ok(true)
                };
                if matches!(kind, SourceKind::Mpeg2Elementary) {
                    analysis::elementary_pictures(&source, deliver)?;
                } else {
                    analysis::program_pictures(&source, 0, deliver)?;
                }
            }
            SourceKind::Mp4 => {
                let tracks = mp4::read_tracks(&source)?;
                let video = tracks
                    .iter()
                    .find(|t| t.is_video())
                    .ok_or("The source has no picture track")?;
                if !matches!(video.codec.as_str(), "avc1" | "avc3" | "av01") {
                    return Err("The source does not hold H.264 or AV1 pictures".into());
                }
                let mut file = std::fs::File::open(&source)
                    .map_err(|e| format!("Cannot read the source: {e}"))?;
                crate::media_pipeline::video_track::stream_ordered_platform_video_frames(&mut file, video, |_, frame| {
                    let picture = Picture {
                        width: frame.width,
                        height: frame.height,
                        y: frame.y,
                        u: frame.u,
                        v: frame.v,
                    };
                    self.deliver_one(&picture)?;
                    report(
                        &mut *progress,
                        Stage::Pictures,
                        self.pictures,
                        0,
                        "Delivering the pictures",
                    );
                    Ok(true)
                })?;
            }
            _ => return Err("The source cannot be read as a program".into()),
        }
        self.route = self.engine.route();
        self.engine_report = self.engine.describe();
        Ok(())
    }

    /// Restore, scale, colour and code one picture into the container.
    fn deliver_one(&mut self, picture: &Picture) -> R<()> {
        let upscale = self.engine.plan();
        if picture.width != upscale.sw || picture.height != upscale.sh {
            return Err(format!(
                "The source picture is {}x{}; the run was planned for {}x{}",
                picture.width, picture.height, upscale.sw, upscale.sh
            ));
        }
        let packed = color::yuv420p_to_rgb24(
            &picture.y,
            &picture.u,
            &picture.v,
            picture.width,
            picture.height,
        )?;
        let scaled = self.engine.upscale_frame(&packed)?;
        if scaled.len() != upscale.out_bytes() {
            return Err("The picture engine returned a picture of the wrong size".into());
        }
        let coloured = match &self.colour {
            Some((from, to)) => {
                let samples: Vec<f32> = scaled
                    .iter()
                    .map(|value| f32::from(*value) / 255.0)
                    .collect();
                let converted = hdr_color::convert_picture(
                    &samples,
                    *from,
                    *to,
                    ToneMapper::Bt2390,
                )?;
                converted
                    .iter()
                    .map(|value| (value * 255.0).round().clamp(0.0, 255.0) as u8)
                    .collect::<Vec<u8>>()
            }
            None => scaled,
        };
        let (y, u, v) = color::rgb24_to_yuv420p(
            &coloured,
            self.plan.width as usize,
            self.plan.height as usize,
        )?;
        let index = self.pictures;
        let fps = picture_rate(&self.plan);
        let pts_us = index * 1_000_000 / u64::from(fps.max(1));
        let keyframe = index % u64::from(self.plan.gop.interval_frames.max(1)) == 0;
        let (frame, _receipt) =
            self.encoder
                .try_encode_yuv420p(&self.topology, &y, &u, &v, pts_us, keyframe)?;
        let sample = Sample {
            data: &frame.avcc_sample,
            duration: self.picture_ticks,
            is_key: frame.keyframe,
            composition_offset: 0,
        };
        // A group of pictures ends where the next keyframe begins. Interleave
        // every soundtrack up to the completed group's presentation clock before
        // flushing, so a crash mid-run leaves durable fragments carrying both
        // pictures and synchronized audio samples on every track.
        if keyframe && index > 0 && self.recorder.pending_samples(0) > 0 {
            self.interleave_audio_up_to_video()?;
            self.recorder.flush_fragment()?;
        }
        self.feed(0, &sample)?;
        self.pictures += 1;
        self.video_bytes += frame.avcc_sample.len() as u64;
        Ok(())
    }

    /// Encode one mastered soundtrack and schedule it for GOP-aligned interleaving.
    fn queue_mastered_soundtrack(&mut self, index: usize, track: &Soundtrack) -> R<()> {
        if index >= self.sound_count {
            return Err("The delivery carries no soundtrack".into());
        }
        let config = self.plan.audio.encoder_config();
        let samples: Vec<i16> = track
            .samples
            .iter()
            .map(|value| (f64::from(*value) * 32767.0).round().clamp(-32768.0, 32767.0) as i16)
            .collect();
        let pcm = if track.sample_rate == config.sample_rate {
            samples
        } else {
            aac::resample_pcm_i16(
                &samples,
                track.channels,
                track.sample_rate,
                config.sample_rate,
            )
        };
        let sound = aac::AacEncoder::with_config(config);
        let frames: Vec<(Vec<u8>, u32)> = sound
            .encode_pcm(&pcm, 0)
            .into_iter()
            .map(|frame| (frame.data, frame.samples_per_channel))
            .collect();
        self.interleaved_audio.push(InterleavedAudioTrack {
            track_index: index + 1,
            timescale: config.sample_rate,
            delivered_ticks: 0,
            next_sample: 0,
            preserved_report: false,
            source: InterleavedAudioSource::Frames(frames),
        });
        Ok(())
    }

    fn queue_preserved_soundtracks(&mut self, tracks: &[mp4::Mp4Track]) -> R<()> {
        if tracks.is_empty() {
            return Ok(());
        }
        for track in tracks {
            if track.sample_durations.contains(&0) {
                return Err("The source AAC sample has zero duration".into());
            }
        }
        let file = std::fs::File::open(&self.source).map_err(|e| e.to_string())?;
        self.preserved_mp4_file = Some(file);
        for (track_index, track) in tracks.iter().enumerate() {
            self.interleaved_audio.push(InterleavedAudioTrack {
                track_index: track_index + 1,
                timescale: track.timescale.max(1),
                delivered_ticks: 0,
                next_sample: 0,
                preserved_report: true,
                source: InterleavedAudioSource::Mp4Track(track.clone()),
            });
        }
        Ok(())
    }

    fn queue_preserved_matroska_soundtracks(
        &mut self,
        tracks: &[crate::footage::CompressedAudioTrack],
    ) -> R<()> {
        for (track_index, track) in tracks.iter().enumerate() {
            if track.samples.len() != track.durations.len() || track.samples.is_empty() {
                return Err("Matroska AAC sample durations are incomplete".into());
            }
            let mut frames = Vec::with_capacity(track.samples.len());
            for (data, &duration) in track.samples.iter().zip(&track.durations) {
                if duration == 0 {
                    return Err("The source AAC sample has zero duration".into());
                }
                let mut cleaned = data.clone();
                mp4::clean_aac_sample(&mut cleaned)?;
                frames.push((cleaned, duration));
            }
            self.interleaved_audio.push(InterleavedAudioTrack {
                track_index: track_index + 1,
                timescale: track.spec.sample_rate.max(1),
                delivered_ticks: 0,
                next_sample: 0,
                preserved_report: true,
                source: InterleavedAudioSource::Frames(frames),
            });
        }
        Ok(())
    }

    /// Feed queued audio samples up to the video presentation time reached so far
    /// into the current fragment before it is flushed to disk.
    fn interleave_audio_up_to_video(&mut self) -> R<()> {
        if self.interleaved_audio.is_empty() {
            return Ok(());
        }
        let video_ticks = u128::from(self.pictures) * u128::from(self.picture_ticks);
        let video_clock = u128::from(self.picture_clock.max(1));
        for track in &mut self.interleaved_audio {
            let audio_clock = u128::from(track.timescale.max(1));
            let total = track.sample_count();
            while track.next_sample < total
                && u128::from(track.delivered_ticks) * video_clock < video_ticks * audio_clock
            {
                let idx = track.next_sample;
                match &track.source {
                    InterleavedAudioSource::Frames(frames) => {
                        let (ref data, duration) = frames[idx];
                        self.recorder.add_sample(
                            track.track_index,
                            &Sample {
                                data,
                                duration,
                                is_key: true,
                                composition_offset: 0,
                            },
                        )?;
                        track.delivered_ticks = track.delivered_ticks.saturating_add(u64::from(duration));
                        self.audio_bytes += data.len() as u64;
                    }
                    InterleavedAudioSource::Mp4Track(mp4_track) => {
                        let duration = mp4_track.sample_durations[idx];
                        if duration == 0 {
                            return Err("The source AAC sample has zero duration".into());
                        }
                        let file = self
                            .preserved_mp4_file
                            .as_mut()
                            .ok_or_else(|| "Source MP4 handle was not opened".to_string())?;
                        let mut data = mp4::read_sample(file, mp4_track, idx)?;
                        mp4::clean_aac_sample(&mut data)?;
                        self.recorder.add_sample(
                            track.track_index,
                            &Sample {
                                data: &data,
                                duration,
                                is_key: true,
                                composition_offset: 0,
                            },
                        )?;
                        track.delivered_ticks = track.delivered_ticks.saturating_add(u64::from(duration));
                        self.audio_bytes += data.len() as u64;
                    }
                }
                track.next_sample += 1;
            }
        }
        Ok(())
    }

    /// Feed all audio samples that remain after the final picture has been delivered.
    fn flush_remaining_audio(&mut self, follower: &mut dyn Follower) -> R<()> {
        let preserved_total = self
            .interleaved_audio
            .iter()
            .filter(|t| t.preserved_report)
            .count() as u64;
        let mut preserved_done = 0u64;
        let tracks = std::mem::take(&mut self.interleaved_audio);
        let mut mp4_file = self.preserved_mp4_file.take();
        for track in tracks {
            let total = track.sample_count();
            for idx in track.next_sample..total {
                match &track.source {
                    InterleavedAudioSource::Frames(frames) => {
                        let (ref data, duration) = frames[idx];
                        self.feed(
                            track.track_index,
                            &Sample {
                                data,
                                duration,
                                is_key: true,
                                composition_offset: 0,
                            },
                        )?;
                        self.audio_bytes += data.len() as u64;
                    }
                    InterleavedAudioSource::Mp4Track(mp4_track) => {
                        let duration = mp4_track.sample_durations[idx];
                        if duration == 0 {
                            return Err("The source AAC sample has zero duration".into());
                        }
                        let file = mp4_file
                            .as_mut()
                            .ok_or_else(|| "Source MP4 handle was not opened".to_string())?;
                        let mut data = mp4::read_sample(file, mp4_track, idx)?;
                        mp4::clean_aac_sample(&mut data)?;
                        self.feed(
                            track.track_index,
                            &Sample {
                                data: &data,
                                duration,
                                is_key: true,
                                composition_offset: 0,
                            },
                        )?;
                        self.audio_bytes += data.len() as u64;
                    }
                }
            }
            if track.preserved_report {
                preserved_done += 1;
                report(
                    follower,
                    Stage::Soundtrack,
                    preserved_done,
                    preserved_total,
                    "Encoded AAC source track preserved without mastering",
                );
            }
        }
        Ok(())
    }
}

/// One picture of a source program, in the planes the decoders hand out.
struct Picture {
    width: usize,
    height: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

/// The picture rate a plan delivers.
fn picture_rate(plan: &DeliveryPlan) -> u32 {
    let (numerator, denominator) = plan.frame_rate;
    if denominator == 0 || numerator == 0 {
        24
    } else {
        ((f64::from(numerator) / f64::from(denominator)).round() as u32).max(1)
    }
}

/// The bytes the picture chain holds resident at any one time.
///
/// The chain holds the source picture in its three planes, the packed source
/// the engine reads, the packed picture the engine writes, that picture in
/// its three planes and the working set of the encoder, which holds the
/// picture it is coding.
fn resident_bytes(source: &Profile, plan: &DeliveryPlan) -> u64 {
    let source_pixels = u64::from(source.width) * u64::from(source.height);
    let out_pixels = u64::from(plan.width) * u64::from(plan.height);
    source_pixels * 3 / 2 + source_pixels * 3 + out_pixels * 3 + out_pixels * 3 / 2 + out_pixels * 3
}

/// Work out the encoders the run uses.
fn plan_encoder(request: &Request, plan: &DeliveryPlan) -> String {
    let platform = EncoderPlatform::host();
    let capabilities = HardwareCapabilities::for_platform(platform);
    let format = PictureFormat::from_rational(
        plan.width,
        plan.height,
        plan.frame_rate.0,
        plan.frame_rate.1,
    );
    let encoder_plan = hw_encoder_tuning::plan(PlanRequest {
        platform,
        format,
        step: request.quality,
        hardware_preferred: request.hardware,
        software_bitrate_kbps: plan.video_kbps,
        capabilities: &capabilities,
    });
    let mut text = format!("{} at {}x{}", platform.label(), plan.width, plan.height);
    for attempt in encoder_plan.attempts() {
        text.push_str(&format!(
            ", {} at {} kbit/s",
            if attempt.hardware {
                "hardware"
            } else {
                "software"
            },
            attempt.bitrate_kbps
        ));
    }
    text
}

/// The picture settings a source carries.
///
/// The settings are the ones the delivery path uses for the same source, so
/// the preview of a picture and the delivery of that picture agree on the
/// colour it carries. A source that states no colour carries none.
pub fn source_picture_settings(source: &Profile) -> Option<PictureSettings> {
    let space = source_space(source)?;
    let transfer = source_transfer(source)?;
    Some(PictureSettings {
        space,
        transfer,
        content_peak: peak_of(transfer),
        display_peak: peak_of(transfer),
        white: white_of(transfer),
    })
}

/// The pictures a measurement reads at most.
///
/// Every measurement here answers a question about a whole program, so the
/// bound keeps one answer inside a bounded amount of measured work and a long
/// film does not have to be held in memory to be measured.
const MEASURED_PICTURES: usize = 60;

/// The window of a source's bytes the recipe history reads it by.
const FINGERPRINT_WINDOW: usize = 1 << 16;

/// The pictures of a source, up to a bound, in the planes the decoders hand
/// out.
///
/// The reading is done by the product's own decoders, so no external program
/// is started. A source that cannot be read, or that carries no pictures,
/// answers None: the measurements that use it are optional and a run does not
/// depend on any of them.
fn source_pictures(source: &Path, kind: SourceKind, limit: usize) -> Option<Vec<Picture>> {
    let mut pictures = Vec::new();
    match kind {
        SourceKind::ProgramStream => {
            let _ = analysis::program_pictures(source, 0, |frame| {
                pictures.push(Picture {
                    width: frame.width,
                    height: frame.height,
                    y: frame.y.clone(),
                    u: frame.cb.clone(),
                    v: frame.cr.clone(),
                });
                Ok(pictures.len() < limit)
            });
        }
        SourceKind::Mpeg2Elementary => {
            let _ = analysis::elementary_pictures(source, |frame| {
                pictures.push(Picture {
                    width: frame.width,
                    height: frame.height,
                    y: frame.y.clone(),
                    u: frame.cb.clone(),
                    v: frame.cr.clone(),
                });
                Ok(pictures.len() < limit)
            });
        }
        SourceKind::Mp4 => {
            let Ok(tracks) = mp4::read_tracks(source) else {
                return None;
            };
            let Ok(video) = tracks
                .iter()
                .find(|track| track.is_video())
                .ok_or("The source has no picture track")
            else {
                return None;
            };
            if !matches!(video.codec.as_str(), "avc1" | "avc3" | "av01") {
                return None;
            }
            let Ok(mut file) = std::fs::File::open(source) else {
                return None;
            };
            let _ = crate::media_pipeline::video_track::stream_ordered_platform_video_frames(&mut file, video, |_, frame| {
                pictures.push(Picture {
                    width: frame.width,
                    height: frame.height,
                    y: frame.y,
                    u: frame.u,
                    v: frame.v,
                });
                Ok(pictures.len() < limit)
            });
        }
        _ => {}
    }
    (!pictures.is_empty()).then_some(pictures)
}

/// The highest light the pictures of a source carry, in candelas per square
/// metre.
///
/// Only a source whose curve is the perceptual quantiser carries its light in
/// the code values this measurement reads, so any other curve answers None and
/// the picture chain keeps the peak the source states. The measurement reads
/// the pictures themselves, so the content peak the delivery is mastered to is
/// the light the source really holds rather than the peak of the curve.
fn measured_content_peak(source: &Path, kind: SourceKind, profile: &Profile) -> Option<f64> {
    if !matches!(
        source_transfer(profile),
        Some(TransferFunction::PerceptualQuantiser)
    ) {
        return None;
    }
    let pictures = source_pictures(source, kind, MEASURED_PICTURES)?;
    // A standard dynamic range picture carries its light in eight bits; the
    // code values of a high dynamic range picture carry the same light in
    // ten, so the lift is exact.
    let code_values: Vec<Vec<u16>> = pictures
        .iter()
        .map(|picture| picture.y.iter().map(|&sample| (sample as u16) * 257).collect())
        .collect();
    let samples: Vec<hdr_dynamic_meta::FrameSamples<'_>> = pictures
        .iter()
        .zip(code_values.iter())
        .map(|(picture, pq)| hdr_dynamic_meta::FrameSamples {
            width: picture.width as u32,
            height: picture.height as u32,
            pq,
            colour: None,
        })
        .collect();
    hdr_dynamic_meta::analyse_scene(&samples)
        .ok()
        .map(|scene| f64::from(scene.max_content))
}

/// The colour the source is read in and the colour the delivery carries.
///
/// The answer is None when the two agree, so a picture that already carries
/// the colour of the delivery is not converted at all. The measured peak of
/// the source, when there is one, is the content peak the delivery is
/// mastered to; the display peak stays the peak of the curve.
fn colour_settings(
    profile: PlaybackProfile,
    source: &Profile,
    measured_peak: Option<f64>,
) -> Option<(PictureSettings, PictureSettings)> {
    let source_space = source_space(source)?;
    let source_transfer = source_transfer(source)?;
    let (target_space, target_transfer) = match profile {
        PlaybackProfile::HomeTheater4kHdr | PlaybackProfile::EightKReady => {
            (ColourSpace::WideGamut, TransferFunction::PerceptualQuantiser)
        }
        _ => (ColourSpace::HighDefinition, TransferFunction::HighDefinition),
    };
    if source_space == target_space && source_transfer == target_transfer {
        return None;
    }
    let from = PictureSettings {
        space: source_space,
        transfer: source_transfer,
        content_peak: measured_peak
            .map(|peak| peak.min(peak_of(source_transfer)))
            .unwrap_or_else(|| peak_of(source_transfer)),
        display_peak: peak_of(source_transfer),
        white: white_of(source_transfer),
    };
    let to = PictureSettings {
        space: target_space,
        transfer: target_transfer,
        content_peak: peak_of(target_transfer),
        display_peak: peak_of(target_transfer),
        white: white_of(target_transfer),
    };
    Some((from, to))
}

/// The quality floor a delivery is held to.
///
/// A delivery that keeps this much of the picture it came from and does not
/// band or distort beyond it is a delivery that meets its source.
fn delivery_target() -> quality_guard::Target {
    quality_guard::Target {
        psnr_db: 38.0,
        ssim: 0.90,
        banding: 0.25,
        distortion: 0.35,
    }
}

/// Measure the delivered file against the pictures it came from and answer
/// with the verdict of the quality guard.
///
/// The delivery is read back with the product's own decoder and measured
/// against the source at the geometry the delivery carries, so the answer is
/// about the file that was written and not about the run that wrote it.
fn measure_delivery(
    source: &Path,
    kind: SourceKind,
    output: &Path,
) -> R<QualityGuardReport> {
    let reference = source_pictures(source, kind, MEASURED_PICTURES)
        .ok_or("The delivery cannot be measured: the source carries no pictures")?;
    let delivered = crate::media_pipeline::video_track::decode_video(output)?;
    let width = delivered.width;
    let height = delivered.height;
    let count = reference.len().min(delivered.frames.len());
    if count == 0 || width == 0 || height == 0 {
        return Err("The delivery and its source share no pictures".into());
    }
    // The source and the delivery do not have to share a geometry, so the
    // pictures of the source are averaged onto the geometry of the delivery
    // before they are compared.
    let reference_planes: Vec<quality::SceneFrame> = reference[..count]
        .iter()
        .map(|picture| {
            let source_chroma_width = (picture.width + 1) / 2;
            let source_chroma_height = (picture.height + 1) / 2;
            quality::SceneFrame {
                y: analysis::gray_plane(
                    &picture.y,
                    picture.width,
                    picture.height,
                    width,
                    height,
                ),
                u: analysis::gray_plane(
                    &picture.u,
                    source_chroma_width,
                    source_chroma_height,
                    (width + 1) / 2,
                    (height + 1) / 2,
                ),
                v: analysis::gray_plane(
                    &picture.v,
                    source_chroma_width,
                    source_chroma_height,
                    (width + 1) / 2,
                    (height + 1) / 2,
                ),
            }
        })
        .collect();
    let delivered_planes: Vec<quality::SceneFrame> = delivered.frames[..count]
        .iter()
        .map(|frame| quality::SceneFrame {
            y: frame.y.clone(),
            u: frame.u.clone(),
            v: frame.v.clone(),
        })
        .collect();
    let measured = quality::measure_sequence(&reference_planes, &delivered_planes, width, height)?;
    let measurement = quality_guard::Measurement::new(
        measured.mean_psnr_db,
        measured.mean_ssim,
        measured.mean_banding,
        (100.0 - measured.mean_perceptual) / 100.0,
    )?;
    let target = delivery_target();
    let verdict = quality_guard::evaluate(&measurement, &target);
    Ok(QualityGuardReport {
        measurement,
        target,
        meets: verdict.meets,
        shortfalls: verdict.shortfalls.iter().map(|shortfall| shortfall.name()).collect(),
    })
}

// ---------------------------------------------------------------------------
// The learned recipe history
// ---------------------------------------------------------------------------

/// The file the product keeps the recipes of its finished jobs in.
fn recipe_history_file() -> PathBuf {
    crate::queue::home().join("recipe-history.json")
}

/// The fingerprint of a source: its size and a window of its leading and
/// trailing bytes.
///
/// The history reads a source by that fingerprint, so a whole film does not
/// have to be held in memory to be recognised as a source the product has
/// worked on before.
fn source_fingerprint(source: &Path) -> Option<u64> {
    use std::io::{Read, Seek};
    let mut file = std::fs::File::open(source).ok()?;
    let length = file.metadata().ok()?.len();
    let head = FINGERPRINT_WINDOW.min(length as usize);
    let mut content = Vec::with_capacity(head + FINGERPRINT_WINDOW + 8);
    content.extend_from_slice(&length.to_be_bytes());
    file.by_ref().take(head as u64).read_to_end(&mut content).ok()?;
    if length > head as u64 {
        file.seek(std::io::SeekFrom::End(-(FINGERPRINT_WINDOW as i64)))
            .ok()?;
        file.read_to_end(&mut content).ok()?;
    }
    Some(recipe_history::source_fingerprint(&content))
}

/// The recipe a delivery carries: the parameters the finished file was
/// produced with.
fn delivered_recipe(request: &Request, plan: &DeliveryPlan) -> recipe_history::Recipe {
    recipe_history::Recipe {
        height: plan.height,
        bitrate_kbps: plan.video_kbps,
        denoise: if request.denoise { 1.0 } else { 0.0 },
        sharpen: if request.sharpen { 1.0 } else { 0.0 },
        deband: 0.0,
        stabilize: 0.0,
    }
}

/// Record the finished job in the product's learned history and answer with
/// what the history says about the source and the job.
///
/// The recipe the history suggested before the run is what it planned and the
/// recipe the delivery carries is what it confirmed: the divergence between
/// the two is what the history learns from, and it is that learning that
/// grounds the next job on a similar source. A history that cannot be read
/// starts empty, and a history that cannot be written leaves the delivery
/// intact.
fn record_history(
    request: &Request,
    plan: &DeliveryPlan,
    measured: Option<&QualityGuardReport>,
) -> Option<RecipeHistoryOutcome> {
    let file = recipe_history_file();
    let fingerprint = source_fingerprint(&request.source)?;
    let mut history = recipe_history::RecipeHistory::load(&file).unwrap_or_default();
    let warm = history.warm_start(fingerprint);
    let confirmed = delivered_recipe(request, plan);
    let recorded = match measured.map(|report| quality_guard::quality(&report.measurement)) {
        Some(delta) => history
            .record_job(fingerprint, warm.recipe, confirmed, delta)
            .ok()
            .and_then(|_| history.save(&file).ok())
            .is_some(),
        None => false,
    };
    Some(RecipeHistoryOutcome {
        warm_start: warm.recipe,
        basis: warm.basis,
        recorded,
    })
}

/// The peak light a curve carries.
fn peak_of(transfer: TransferFunction) -> f64 {
    match transfer {
        TransferFunction::PerceptualQuantiser | TransferFunction::HybridLogarithmic => 1_000.0,
        _ => 100.0,
    }
}

/// The reference white a curve is measured against.
fn white_of(transfer: TransferFunction) -> f64 {
    match transfer {
        TransferFunction::PerceptualQuantiser | TransferFunction::HybridLogarithmic => 203.0,
        _ => 100.0,
    }
}

/// The colour space the source carries.
fn source_space(source: &Profile) -> Option<ColourSpace> {
    let space = source.colour.space.as_deref()?;
    if space.eq_ignore_ascii_case("bt2020") || space.eq_ignore_ascii_case("bt2020nc") {
        Some(ColourSpace::WideGamut)
    } else if space.eq_ignore_ascii_case("bt709") {
        Some(ColourSpace::HighDefinition)
    } else if space.eq_ignore_ascii_case("smpte170m") || space.eq_ignore_ascii_case("smpte240m") {
        Some(ColourSpace::StandardDefinition)
    } else {
        None
    }
}

/// The curve the source carries.
fn source_transfer(source: &Profile) -> Option<TransferFunction> {
    let transfer = source.colour.transfer.as_deref()?;
    if transfer.eq_ignore_ascii_case("pq") || transfer.eq_ignore_ascii_case("smpte2084") {
        Some(TransferFunction::PerceptualQuantiser)
    } else if transfer.eq_ignore_ascii_case("hlg") || transfer.eq_ignore_ascii_case("arib-std-b67") {
        Some(TransferFunction::HybridLogarithmic)
    } else if transfer.eq_ignore_ascii_case("bt709") || transfer.eq_ignore_ascii_case("bt470bg") {
        Some(TransferFunction::HighDefinition)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// The soundtrack
// ---------------------------------------------------------------------------

fn parse_preferred_language_codes(raw: &str) -> Vec<[u8; 3]> {
    let mut out = Vec::new();
    for part in raw.split([',', ';', ' ']) {
        let trimmed = part.trim().to_ascii_lowercase();
        let code: Option<[u8; 3]> = match trimmed.as_str() {
            "en" | "eng" | "english" => Some(*b"eng"),
            "es" | "spa" | "spanish" => Some(*b"spa"),
            "fr" | "fra" | "fre" | "french" => Some(*b"fra"),
            "de" | "deu" | "ger" | "german" => Some(*b"deu"),
            "ja" | "jpn" | "japanese" => Some(*b"jpn"),
            "it" | "ita" | "italian" => Some(*b"ita"),
            "pt" | "por" | "portuguese" => Some(*b"por"),
            s if s.len() == 3 && s.bytes().all(|b| b.is_ascii_lowercase()) => {
                let b = s.as_bytes();
                Some([b[0], b[1], b[2]])
            }
            _ => None,
        };
        if let Some(c) = code {
            if !out.contains(&c) {
                out.push(c);
            }
        }
    }
    if out.is_empty() {
        out.push(*b"eng");
    }
    out
}

fn language_rank(code: &[u8; 3], preferred: &[[u8; 3]]) -> usize {
    let lower = [
        code[0].to_ascii_lowercase(),
        code[1].to_ascii_lowercase(),
        code[2].to_ascii_lowercase(),
    ];
    preferred
        .iter()
        .position(|p| *p == lower)
        .unwrap_or(preferred.len())
}

// The spoken language of the soundtracks
// ---------------------------------------------------------------------------

/// What one soundtrack sounds like.
#[derive(Clone, Debug)]
pub struct SpokenLanguageTrack {
    /// The language the container claims for the track.
    pub declared: String,
    /// The language the audio itself supports.
    pub spoken: String,
    /// The share of the belief the reading holds.
    pub confidence: f64,
    /// Whether the reading was too weak to be trusted.
    pub uncertain: bool,
}

/// What the audio says about the language of the delivered soundtracks.
#[derive(Clone, Debug)]
pub struct SpokenLanguageOutcome {
    /// What each soundtrack sounds like, in the order the soundtracks were
    /// read.
    pub tracks: Vec<SpokenLanguageTrack>,
    /// The soundtracks whose spoken language disagrees with their container
    /// tag.
    pub mismatched: Vec<usize>,
}

/// What the spoken-language reading decided about the soundtracks.
struct SpokenChoice {
    /// The soundtrack indexes in the order they are delivered.
    order: Vec<usize>,
    /// The soundtracks whose spoken language disagrees with their tag.
    mismatched: Vec<usize>,
    /// Whether the delivery may drop the other soundtracks.
    may_truncate: bool,
    /// What each soundtrack sounds like.
    tracks: Vec<SpokenLanguageTrack>,
}

/// Read the spoken language of every soundtrack and decide the order the
/// soundtracks are delivered in.
///
/// The reading is taken from the audio itself, never from the container
/// tag, so a track that speaks another language than its tag is named
/// rather than delivered on the strength of the tag alone. A soundtrack
/// whose language could not be read keeps the place the container gave it,
/// and the delivery only drops a soundtrack when the audio does not say it
/// speaks another language than its tag.
///
/// Nothing is read when the operator turned the reading off, and the
/// soundtracks keep the order the container gave them.
fn read_spoken_languages(
    soundtracks: &[audio_mastering::Soundtrack],
    registry: Option<&crate::settings_registry::SettingsRegistry>,
    preferred: &[[u8; 3]],
) -> Option<SpokenChoice> {
    let registry = registry?;
    if !registry
        .get_bool("disc.spoken_language_check")
        .unwrap_or(true)
    {
        return None;
    }
    if soundtracks.is_empty() {
        return None;
    }
    let minimum_confidence = registry
        .get_float("disc.spoken_language_minimum_confidence")
        .unwrap_or_else(|_| disc_library::spoken_language::default_minimum_confidence());
    let analysis_seconds = registry
        .get_float("disc.spoken_language_analysis_seconds")
        .unwrap_or(60.0);
    let window_seconds = registry
        .get_float("disc.spoken_language_window_seconds")
        .unwrap_or(disc_library::spoken_language::WINDOW_SECONDS);
    let window_hop_seconds = registry
        .get_float("disc.spoken_language_window_hop_seconds")
        .unwrap_or(disc_library::spoken_language::WINDOW_HOP_SECONDS);
    let min_speech_seconds = registry
        .get_float("disc.spoken_language_min_speech_seconds")
        .unwrap_or(disc_library::spoken_language::MIN_SPEECH_SECONDS);
    let min_speech_share = registry
        .get_float("disc.spoken_language_min_speech_share")
        .unwrap_or(disc_library::spoken_language::MIN_SPEECH_SHARE);
    let requested_workers = registry
        .get_int("disc.spoken_language_workers")
        .ok()
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    let policy_name = registry
        .get_text("disc.spoken_language_mismatch_policy")
        .unwrap_or_else(|_| disc_library::spoken_language::selection::DEFAULT_MISMATCH_POLICY.to_owned());
    let policy = disc_library::spoken_language::selection::policy_from_name(&policy_name)
        .unwrap_or(disc_library::spoken_language::selection::MismatchPolicy::PreserveAll);
    let wanted: Vec<String> = preferred
        .iter()
        .map(|code| String::from_utf8_lossy(code).trim().to_owned())
        .collect();

    let effective_workers = disc_library::spoken_language::resolve_workers(requested_workers, None);
    let track_threads = effective_workers.max(1).min(soundtracks.len());
    let inner_workers = (effective_workers / track_threads).max(1);

    let analyze_one = |index: usize| -> (SpokenLanguageTrack, disc_library::spoken_language::TrackLanguage) {
        let soundtrack = &soundtracks[index];
        let channels = soundtrack.channels.max(1);
        let window = if analysis_seconds > 0.0 {
            let frames = (analysis_seconds * soundtrack.sample_rate as f64) as usize;
            let samples = frames.saturating_mul(channels);
            &soundtrack.samples[..samples.min(soundtrack.samples.len())]
        } else {
            &soundtrack.samples[..]
        };
        let config = disc_library::spoken_language::AnalysisConfig {
            minimum_confidence,
            window_seconds,
            window_hop_seconds,
            min_speech_seconds,
            min_speech_share,
            workers: inner_workers,
            resource_mode: None,
        };
        let report = disc_library::spoken_language::analyze_samples_with_config(
            window,
            channels,
            soundtrack.sample_rate,
            config,
        );
        let declared = String::from_utf8_lossy(&soundtrack.language).trim().to_owned();
        (
            SpokenLanguageTrack {
                declared: declared.clone(),
                spoken: report.language.to_owned(),
                confidence: report.confidence,
                uncertain: report.uncertain,
            },
            disc_library::spoken_language::TrackLanguage {
                track: index,
                declared,
                detected: report.language,
                confidence: report.confidence,
                uncertain: report.uncertain,
            },
        )
    };

    let indices: Vec<usize> = (0..soundtracks.len()).collect();
    let pairs: Vec<(SpokenLanguageTrack, disc_library::spoken_language::TrackLanguage)> =
        if track_threads <= 1 {
            indices.into_iter().map(analyze_one).collect()
        } else {
            let chunk_size = indices.len().div_ceil(track_threads);
            let batches: Vec<Vec<(SpokenLanguageTrack, disc_library::spoken_language::TrackLanguage)>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(track_threads);
                    for chunk in indices.chunks(chunk_size) {
                        let analyze = &analyze_one;
                        handles.push(scope.spawn(move || {
                            chunk.iter().map(|&idx| analyze(idx)).collect::<Vec<_>>()
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|handle| {
                            handle
                                .join()
                                .expect("unified pipeline spoken-language worker panicked")
                        })
                        .collect()
                });
            batches.into_iter().flatten().collect()
        };

    let mut readings = Vec::with_capacity(pairs.len());
    let mut tracks = Vec::with_capacity(pairs.len());
    for (track, reading) in pairs {
        tracks.push(track);
        readings.push(reading);
    }
    let choice = disc_library::spoken_language::selection::choose_track(
        &readings,
        &wanted,
        policy,
        minimum_confidence,
    );
    Some(SpokenChoice {
        order: choice.order,
        mismatched: choice.mismatched,
        may_truncate: choice.may_truncate,
        tracks,
    })
}

fn deliver_subtitle_sidecar(source: &Path, kind: SourceKind, output: &Path) {
    let sidecar_in = source.with_extension("srt");
    let mut cues = Vec::new();
    if let Ok(raw_srt) = std::fs::read_to_string(&sidecar_in) {
        if let Ok(parsed) = crate::subtitles_chapters::srt_parse(&raw_srt) {
            cues = parsed;
        }
    } else if kind == SourceKind::ProgramStream {
        if let Ok(bytes) = std::fs::read(source) {
            for (idx, pkt) in crate::subtitles_chapters::scan_subpicture_pes(&bytes)
                .into_iter()
                .enumerate()
            {
                let start_ms = pkt.pts_ms.unwrap_or((idx as u64) * 2_000);
                cues.push(crate::subtitles_chapters::Cue {
                    start_ms,
                    end_ms: start_ms + 1_800,
                    text: format!("Subpicture cue {}", idx + 1),
                });
            }
        }
    }
    if !cues.is_empty() {
        let rendered = crate::subtitles_chapters::srt_render(&cues);
        let sidecar_out = output.with_extension("srt");
        let _ = std::fs::write(sidecar_out, rendered);
    }
}

/// Read the soundtrack the delivery carries.
fn read_soundtracks(
    request: &Request,
    kind: SourceKind,
    preferred_langs: &[[u8; 3]],
) -> R<Vec<Soundtrack>> {
    match &request.soundtrack {
        SoundtrackSource::None => Ok(Vec::new()),
        SoundtrackSource::Wave(path) => Ok(vec![audio_mastering::read_wave(path)?]),
        SoundtrackSource::Auto | SoundtrackSource::FromSource => match kind {
            SourceKind::ProgramStream => {
                let mut demuxer = PsDemuxer::open(&request.source)?.all_audio();
                let mut streams = std::collections::BTreeMap::<u8, Vec<u8>>::new();
                while let Some(chunk) = demuxer.next_chunk()? {
                    if chunk.kind == EsKind::Audio {
                        let id = chunk.substream_id.unwrap_or(chunk.stream_id);
                        if !matches!(id, 0x80..=0x87 | 0xC0..=0xDF) {
                            continue;
                        }
                        streams.entry(id).or_default().extend_from_slice(&chunk.data);
                    }
                }
                if streams.is_empty() {
                    return if request.soundtrack == SoundtrackSource::Auto { Ok(Vec::new()) }
                        else { Err("The source has no soundtrack to deliver".into()) };
                }
                let mut tracks = Vec::new();
                for (id, bytes) in streams {
                    let mut track = if (0xC0..=0xDF).contains(&id) {
                        let pcm = crate::media_pipeline::mp2::decode_pcm(&bytes)?;
                        Soundtrack::new(pcm.sample_rate, pcm.channels, pcm.samples)
                    } else {
                        dolby_track(&bytes)?
                    };
                    track.name = format!("Sound {id:02x}");
                    if let Some(language) = crate::footage::dvd_language(&request.source, id) {
                        track.language = language;
                    }
                    tracks.push(track);
                }
                tracks.sort_by_key(|track| language_rank(&track.language, preferred_langs));
                Ok(tracks)
            }
            SourceKind::Mp4 => {
                let mut tracks = Vec::new();
                let mut file = std::fs::File::open(&request.source).map_err(|e| e.to_string())?;
                for track in mp4::read_tracks(&request.source)?.iter().filter(|t| t.handler == *b"soun") {
                    let samples = (0..track.sizes.len()).map(|i| mp4::read_sample(&mut file, track, i)).collect::<R<Vec<_>>>()?;
                    let mut sound = if track.codec == "mp4a" {
                        let (rate, channels) =
                            crate::media_pipeline::aac_lc::validate_aac_lc_config(
                                track.aac_config(),
                            )?;
                        Soundtrack::new(
                            rate,
                            usize::from(channels),
                            crate::media_pipeline::aac_lc::decode_audio_with_rate(
                                &samples,
                                usize::from(channels),
                                rate,
                            )?,
                        )
                    } else if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
                        let pcm = crate::media_pipeline::mp2::decode_pcm(&samples.concat())?;
                        Soundtrack::new(pcm.sample_rate, pcm.channels, pcm.samples)
                    } else if track.is_ac3 {
                        dolby_track(&samples.concat())?
                    } else {
                        return Err(format!("Unsupported source soundtrack codec: {}", track.codec));
                    };
                    sound.language = track.language;
                    sound.name = track.name.clone();
                    tracks.push(sound);
                }
                if tracks.is_empty() {
                    return if request.soundtrack == SoundtrackSource::Auto { Ok(Vec::new()) }
                        else { Err("The source has no soundtrack to deliver".into()) };
                }
                tracks.sort_by_key(|track| language_rank(&track.language, preferred_langs));
                Ok(tracks)
            }
            _ if request.soundtrack == SoundtrackSource::Auto => Ok(Vec::new()),
            _ => Err("The source cannot be read as a program".into()),
        },
    }
}

/// The soundtrack a Dolby Digital stream carries.
fn dolby_track(stream: &[u8]) -> R<Soundtrack> {
    if stream.is_empty() {
        return Err("The source has no soundtrack to deliver".into());
    }
    let pcm = ac3::decode_pcm(stream)?;
    let planes: Vec<Vec<f32>> = pcm
        .planes
        .iter()
        .map(|plane| {
            plane
                .iter()
                .map(|value| f32::from(*value) / 32768.0)
                .collect()
        })
        .collect();
    Ok(Soundtrack::from_channels(pcm.sample_rate, planes))
}

/// The Dolby Digital stream of a program stream.
fn read_program_audio(source: &Path) -> R<Vec<u8>> {
    let mut demuxer = PsDemuxer::open(source)?;
    let mut stream = Vec::new();
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind == EsKind::Audio {
            stream.extend_from_slice(&chunk.data);
        }
    }
    if stream.is_empty() {
        return Err("The source has no soundtrack to deliver".into());
    }
    Ok(stream)
}

/// Master the soundtrack and bring it to the layout the profile delivers.
fn master_soundtrack(
    track: &Soundtrack,
    request: &Request,
    plan: &DeliveryPlan,
) -> R<(Soundtrack, MasteringReport)> {
    let target = match plan.audio.channels {
        6 => DownmixTarget::SurroundFive,
        _ => DownmixTarget::Stereo,
    };
    let mastering = MasteringRequest {
        target_loudness: request.loudness,
        target,
        ..MasteringRequest::default()
    };
    audio_mastering::master(track, &mastering)
}

// ---------------------------------------------------------------------------
// The container
// ---------------------------------------------------------------------------

/// Build the `esds` box that describes an AAC track.
fn aac_config(asc: &[u8; 2], bitrate_bps: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(40);
    body.push(0x03);
    body.push(25);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0x00);
    body.push(0x04);
    body.push(17);
    body.push(0x40);
    body.push(0x15);
    body.extend_from_slice(&[0x00, 0x06, 0x00]);
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.push(0x05);
    body.push(asc.len() as u8);
    body.extend_from_slice(asc);
    body.push(0x06);
    body.push(0x01);
    body.push(0x02);
    let mut esds = Vec::with_capacity(body.len() + 12);
    esds.extend_from_slice(&((body.len() + 12) as u32).to_be_bytes());
    esds.extend_from_slice(b"esds");
    esds.push(0);
    esds.extend_from_slice(&[0u8; 3]);
    esds.extend_from_slice(&body);
    esds
}

// ---------------------------------------------------------------------------
// The delivered file
// ---------------------------------------------------------------------------

/// Check that the delivered file carries nothing about its author.
fn verify_clean(output: &Path) -> R<()> {
    // Only the metadata boxes are proved. Scanning the media payload for
    // short strings mistakes a random compressed byte sequence for a tag.
    let header = header_bytes(output)?;
    metadata::verify_clean_metadata(&header)?;
    Ok(())
}

/// The boxes of the delivered file that describe it: the file type and the
/// movie header. Everything else is the picture and the sound.
fn header_bytes(output: &Path) -> R<Vec<u8>> {
    let data =
        std::fs::read(output).map_err(|e| format!("Cannot read {}: {e}", output.display()))?;
    let mut header = Vec::new();
    let mut position = 0usize;
    while position + 8 <= data.len() {
        let size = u32::from_be_bytes([
            data[position],
            data[position + 1],
            data[position + 2],
            data[position + 3],
        ]) as usize;
        if size < 8 || position + size > data.len() {
            break;
        }
        let fourcc = &data[position + 4..position + 8];
        if fourcc == b"ftyp" || fourcc == b"moov" {
            header.extend_from_slice(&data[position..position + size]);
        }
        position += size;
    }
    if header.is_empty() {
        header = data;
    }
    Ok(header)
}

/// Read the delivered file in pieces and refuse any string that names a
/// tool or an author.
#[cfg(test)]
fn scan_forbidden(output: &Path) -> R<()> {
    use std::io::Read;
    let mut file = std::fs::File::open(output)
        .map_err(|e| format!("Cannot read {}: {e}", output.display()))?;
    let overlap = metadata::FORBIDDEN_STRINGS
        .iter()
        .map(|needle| needle.len())
        .max()
        .unwrap_or(1)
        .saturating_sub(1);
    let mut carry: Vec<u8> = Vec::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|e| format!("Cannot read {}: {e}", output.display()))?;
        if read == 0 {
            break;
        }
        let mut window = carry.clone();
        window.extend_from_slice(&buffer[..read]);
        for needle in metadata::FORBIDDEN_STRINGS {
            if window.windows(needle.len()).any(|part| part == *needle) {
                return Err(format!(
                    "The delivered file carries {}",
                    String::from_utf8_lossy(needle)
                ));
            }
        }
        let start = window.len().saturating_sub(overlap);
        carry = window[start..].to_vec();
    }
    Ok(())
}

/// Report one step of a run.
fn report(follower: &mut dyn Follower, stage: Stage, done: u64, total: u64, note: &str) {
    follower.report(&Progress::new(stage, done, total, note));
}

// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::ac3::Ac3Role;
    use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
    use crate::media_pipeline::types::MediaTags;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A scratch directory for one test, emptied before the test uses it.
    fn scratch(name: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let index = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "disc-library-pipeline-{name}-{}-{index}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    /// A picture that moves, so the encoder has something to code.
    fn moving_picture(width: usize, height: usize, step: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![16u8; width * height];
        for row in 0..height {
            for column in 0..width {
                let value = 32 + ((column + step * 7) % 160) + ((row / 4) % 40);
                y[row * width + column] = (value % 200) as u8;
            }
        }
        let mut u = vec![128u8; (width / 2) * (height / 2)];
        let mut v = vec![128u8; (width / 2) * (height / 2)];
        for index in 0..u.len() {
            u[index] = (96 + (index + step * 3) % 64) as u8;
            v[index] = (160 - (index + step * 5) % 64) as u8;
        }
        (y, u, v)
    }

    /// A source movie the pipeline can read.
    fn write_source_movie(path: &Path, width: u32, height: u32, fps: u32, pictures: usize) {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::new(width as usize, height as usize, fps, 3_000);
        let mut writer =
            Mp4Writer::create(path, width, height, fps, &MediaTags::default(), &[]).expect("create");
        writer.set_video_config(encoder.avcc_record());
        for index in 0..pictures {
            let (y, u, v) = moving_picture(width as usize, height as usize, index);
            let pts = index as u64 * 1_000_000 / u64::from(fps.max(1));
            let (frame, _receipt) =
                encoder.encode_yuv420p(&topology, &y, &u, &v, pts, index == 0);
            writer
                .write_video_sample(&frame.avcc_sample, frame.keyframe)
                .expect("write");
        }
        writer.finish().expect("finish");
    }

    /// A source movie that also carries a Dolby Digital soundtrack.
    fn write_source_movie_with_sound(
        path: &Path,
        width: u32,
        height: u32,
        fps: u32,
        pictures: usize,
        sound_frames: usize,
    ) {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::new(width as usize, height as usize, fps, 3_000);
        let mut writer =
            Mp4Writer::create(path, width, height, fps, &MediaTags::default(), &[]).expect("create");
        writer.set_video_config(encoder.avcc_record());
        let sound = writer.add_audio(AudioTrackSpec::ac3("Main", *b"eng", 48_000, 2));
        writer.set_audio_frame_samples(sound, 1_536);
        let stream = ac3::generate_ac3_stream(sound_frames, Ac3Role::Main);
        let frames = ac3::split_syncframes(&stream).frames;
        for (index, frame) in frames.iter().enumerate() {
            if index < pictures {
                let (y, u, v) = moving_picture(width as usize, height as usize, index);
                let pts = index as u64 * 1_000_000 / u64::from(fps.max(1));
                let (coded, _receipt) =
                    encoder.encode_yuv420p(&topology, &y, &u, &v, pts, index == 0);
                writer
                    .write_video_sample(&coded.avcc_sample, coded.keyframe)
                    .expect("write");
            }
            writer.write_audio_sample(sound, frame).expect("write");
        }
        writer.finish().expect("finish");
    }

    /// A wave file that holds a quiet tone.
    fn write_wave(path: &Path, channels: u16, rate: u32, samples: usize) {
        let mut body = Vec::with_capacity(samples * channels as usize * 2);
        for index in 0..samples {
            let value = ((index as f64 / 20.0).sin() * 900.0) as i16;
            for _ in 0..channels {
                body.extend_from_slice(&value.to_le_bytes());
            }
        }
        let mut file = Vec::new();
        file.extend_from_slice(b"RIFF");
        file.extend_from_slice(&(36 + body.len() as u32).to_le_bytes());
        file.extend_from_slice(b"WAVE");
        file.extend_from_slice(b"fmt ");
        file.extend_from_slice(&16u32.to_le_bytes());
        file.extend_from_slice(&1u16.to_le_bytes());
        file.extend_from_slice(&channels.to_le_bytes());
        file.extend_from_slice(&rate.to_le_bytes());
        file.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
        file.extend_from_slice(&(channels * 2).to_le_bytes());
        file.extend_from_slice(&16u16.to_le_bytes());
        file.extend_from_slice(b"data");
        file.extend_from_slice(&(body.len() as u32).to_le_bytes());
        file.extend_from_slice(&body);
        std::fs::write(path, file).expect("write the wave file");
    }

    #[test]
    fn a_source_movie_is_delivered_end_to_end() {
        let dir = scratch("delivery");
        let source = dir.join("source.mp4");
        let output = dir.join("delivered.mp4");
        write_source_movie(&source, 160, 128, 25, 6);

        let request = Request::new(&source, &output, PlaybackProfile::ArchivalMaster);
        let mut seen: Vec<Stage> = Vec::new();
        let report = {
            let mut follower = |progress: &Progress| {
                if seen.last() != Some(&progress.stage) {
                    seen.push(progress.stage);
                }
            };
            run(&request, &mut follower).expect("the run finishes")
        };

        assert_eq!(report.pictures, 6, "every picture of the source is delivered");
        assert!(report.video_bytes > 0, "the picture track holds bytes");
        assert!(output.exists(), "the delivered file is there");
        let tracks = mp4::read_tracks(&output).expect("the delivered file is readable");
        assert_eq!(tracks.len(), 1, "the delivery carries one track");
        assert!(tracks[0].is_video(), "the delivery carries a picture track");
        assert_eq!(
            tracks[0].sizes.len(),
            6,
            "the delivered picture track holds every picture"
        );
        assert_eq!(report.container.tracks.len(), 1, "the container holds one track");
        assert_eq!(
            report.container.tracks[0].samples, 6,
            "the container counts every picture"
        );
        assert!(report.metadata_clean, "the file carries nothing about its author");
        assert!(
            report.resident_system <= report.ceiling_system,
            "the run stayed under the ceiling"
        );
        assert_eq!(seen.first(), Some(&Stage::Probe), "the run reads the source first");
        assert_eq!(seen.last(), Some(&Stage::Verify), "the run checks the file last");
        assert!(seen.contains(&Stage::Pictures), "the pictures are delivered");
        assert!(
            seen.contains(&Stage::Budget),
            "the run is fitted into the budget"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_delivery_carries_a_mastered_soundtrack() {
        let dir = scratch("soundtrack");
        let source = dir.join("source.mp4");
        let output = dir.join("delivered.mp4");
        let wave = dir.join("sound.wav");
        write_source_movie(&source, 160, 128, 25, 4);
        write_wave(&wave, 2, 48_000, 48_000);

        let mut request = Request::new(&source, &output, PlaybackProfile::ArchivalMaster);
        request.soundtrack = SoundtrackSource::Wave(wave);
        request.loudness = -18.0;
        let report = run(&request, &mut |_: &Progress| {}).expect("the run finishes");

        assert!(report.audio_bytes > 0, "the sound track holds bytes");
        let measured = report.mastering.expect("the soundtrack was measured");
        assert!(measured.gain > 0.0, "the quiet tone was brought up");
        let tracks = mp4::read_tracks(&output).expect("the delivered file is readable");
        assert_eq!(tracks.len(), 2, "the delivery carries a picture and a sound track");
        let sound = tracks.iter().find(|t| !t.is_video()).expect("a sound track");
        assert_eq!(sound.codec, "mp4a", "the sound track is coded as AAC");
        assert!(!sound.sizes.is_empty(), "the sound track holds samples");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_soundtrack_of_the_source_is_delivered() {
        let dir = scratch("source-soundtrack");
        let source = dir.join("source.mp4");
        let output = dir.join("delivered.mp4");
        write_source_movie_with_sound(&source, 160, 128, 25, 4, 160);

        let mut request = Request::new(&source, &output, PlaybackProfile::ArchivalMaster);
        request.soundtrack = SoundtrackSource::FromSource;
        let report = run(&request, &mut |_: &Progress| {}).expect("the run finishes");

        assert!(report.audio_bytes > 0, "the sound track holds bytes");
        assert!(report.mastering.is_some(), "the soundtrack was measured");
        let tracks = mp4::read_tracks(&output).expect("the delivered file is readable");
        assert_eq!(tracks.len(), 2, "the delivery carries a picture and a sound track");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_delivery_follows_the_profile() {
        let dir = scratch("profile");
        let source = dir.join("source.mp4");
        let output = dir.join("delivered.mp4");
        write_source_movie(&source, 1_280, 1_024, 25, 3);

        let request = Request::new(&source, &output, PlaybackProfile::Portable);
        let report = run(&request, &mut |_: &Progress| {}).expect("the run finishes");

        assert_eq!(report.plan.profile, PlaybackProfile::Portable);
        assert_eq!(report.plan.height, 720, "the portable profile caps at 720 lines");
        assert_eq!(report.plan.width, 900, "the picture keeps its shape");
        assert!(report.plan.video_kbps > 0, "the plan carries a picture rate");
        let tracks = mp4::read_tracks(&output).expect("the delivered file is readable");
        assert_eq!(tracks[0].width, 900, "the delivered picture is the planned one");
        assert_eq!(tracks[0].height, 720, "the delivered picture is the planned one");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_run_refuses_a_source_that_is_not_there() {
        let dir = scratch("missing");
        let source = dir.join("nothing.mp4");
        let output = dir.join("delivered.mp4");
        let request = Request::new(&source, &output, PlaybackProfile::ArchivalMaster);
        let error = run(&request, &mut |_: &Progress| {}).expect_err("the run is refused");
        assert!(!error.is_empty(), "the refusal says why");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_run_refuses_a_source_it_cannot_read_as_a_program() {
        let dir = scratch("unreadable");
        let source = dir.join("source.bin");
        let output = dir.join("delivered.mp4");
        std::fs::write(&source, b"not a program at all").expect("write");
        let request = Request::new(&source, &output, PlaybackProfile::ArchivalMaster);
        assert!(run(&request, &mut |_: &Progress| {}).is_err(), "the run is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_colour_is_left_alone_when_the_source_already_carries_it() {
        let mut source = Profile {
            width: 320,
            height: 240,
            video: "avc1".into(),
            audio: String::new(),
            audio_tracks: 0,
            subtitles: 0,
            duration: None,
            colour: crate::media_pipeline::profile::Colour {
                transfer: Some("bt709".into()),
                primaries: Some("bt709".into()),
                space: Some("bt709".into()),
                range: None,
            },
            format: "yuv420p".into(),
            frame_rate: Some((25, 1)),
            pixel_aspect: None,
            interlaced: false,
        };
        assert!(
            colour_settings(PlaybackProfile::LivingRoom1080p, &source, None).is_none(),
            "a source that already carries the colour of the delivery is not converted"
        );
        source.colour.transfer = Some("smpte2084".into());
        source.colour.space = Some("bt2020nc".into());
        assert!(
            colour_settings(PlaybackProfile::LivingRoom1080p, &source, None).is_some(),
            "a source that carries another curve is converted"
        );
        assert!(
            colour_settings(PlaybackProfile::HomeTheater4kHdr, &source, None).is_none(),
            "a source that already carries the colour of the delivery is not converted"
        );
    }

    #[test]
    fn the_measured_peak_of_a_source_becomes_its_content_peak() {
        let mut source = Profile {
            width: 320,
            height: 240,
            video: "avc1".into(),
            audio: String::new(),
            audio_tracks: 0,
            subtitles: 0,
            duration: None,
            colour: crate::media_pipeline::profile::Colour {
                transfer: Some("smpte2084".into()),
                primaries: Some("bt2020".into()),
                space: Some("bt2020nc".into()),
                range: None,
            },
            format: "yuv420p".into(),
            frame_rate: Some((25, 1)),
            pixel_aspect: None,
            interlaced: false,
        };
        let measured = colour_settings(
            PlaybackProfile::LivingRoom1080p,
            &source,
            Some(400.0),
        )
        .expect("a source that carries another curve is converted");
        assert_eq!(
            measured.0.content_peak, 400.0,
            "the light the source really holds is the content peak"
        );
        assert_eq!(
            measured.0.display_peak, 1_000.0,
            "the display keeps the peak of the curve"
        );
        let above = colour_settings(
            PlaybackProfile::LivingRoom1080p,
            &source,
            Some(4_000.0),
        )
        .expect("a source that carries another curve is converted");
        assert_eq!(
            above.0.content_peak, 1_000.0,
            "a measured peak above the curve is held at the curve"
        );
        source.colour.transfer = Some("bt709".into());
        source.colour.space = Some("bt709".into());
        let standard = colour_settings(PlaybackProfile::HomeTheater4kHdr, &source, Some(50.0))
            .expect("a source that carries another curve is converted");
        assert_eq!(
            standard.0.content_peak, 50.0,
            "the measured peak is used for a source that carries a standard curve"
        );
        assert_eq!(
            standard.0.display_peak, 100.0,
            "the source keeps the peak of the curve it was read in"
        );
        assert_eq!(
            standard.1.display_peak, 1_000.0,
            "the delivery keeps the peak of the curve it is written in"
        );
    }

    #[test]
    fn the_run_reads_the_colour_of_the_source() {
        let dir = scratch("colour");
        let source = dir.join("source.mp4");
        let output = dir.join("delivered.mp4");
        write_source_movie(&source, 160, 128, 25, 3);
        let profile = crate::media_pipeline::profile::profile(&source).expect("profile");
        assert_eq!(profile.width, 160, "the source is measured");
        assert_eq!(profile.height, 128, "the source is measured");
        let request = Request::new(&source, &output, PlaybackProfile::ArchivalMaster);
        let report = run(&request, &mut |_: &Progress| {}).expect("the run finishes");
        assert_eq!(report.plan.width, 160, "the archival profile keeps the picture");
        assert_eq!(report.plan.height, 128, "the archival profile keeps the picture");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_delivered_file_carries_nothing_about_its_author() {
        let dir = scratch("clean");
        let written = dir.join("named.mp4");
        std::fs::write(&written, b"Disc Library wrote this").expect("write");
        let error = scan_forbidden(&written).expect_err("the file is refused");
        assert!(error.contains("Disc Library"), "the refusal names what it found");

        let clean = dir.join("clean.mp4");
        std::fs::write(&clean, b"just some bytes").expect("write");
        scan_forbidden(&clean).expect("the file is accepted");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_sound_descriptor_describes_the_track() {
        let descriptor = aac_config(&[0x11, 0x90], 128_000);
        assert_eq!(&descriptor[4..8], b"esds", "the box names itself");
        let size =
            u32::from_be_bytes([descriptor[0], descriptor[1], descriptor[2], descriptor[3]])
                as usize;
        assert_eq!(size, descriptor.len(), "the box says how long it is");
        assert_eq!(descriptor[8], 0, "the box carries no version");
    }

    #[test]
    fn the_spoken_language_of_the_soundtracks_is_read_from_the_audio() {
        let soundtracks = vec![
            spoken_soundtrack("english_speech.mp3", *b"spa"),
            spoken_soundtrack("spanish_speech.mp3", *b"eng"),
        ];
        let registry = crate::settings_registry::SettingsRegistry::new();
        let choice = read_spoken_languages(&soundtracks, Some(&registry), &[*b"spa"])
            .expect("the language is read from the audio");
        assert_eq!(choice.tracks.len(), 2, "every soundtrack is read");
        assert_eq!(choice.tracks[0].declared, "spa", "the tag is carried through");
        assert_eq!(choice.tracks[1].declared, "eng", "the tag is carried through");
        assert_ne!(
            choice.tracks[0].spoken, "und",
            "speech is not left without a language"
        );
        assert_ne!(
            choice.tracks[1].spoken, "und",
            "speech is not left without a language"
        );
        assert_eq!(
            choice.order,
            vec![0, 1],
            "the container order is kept while every track is delivered"
        );
        for index in &choice.mismatched {
            let track = &choice.tracks[*index];
            assert_ne!(
                track.spoken, track.declared,
                "only a track that speaks another language than its tag is named"
            );
        }
    }

    /// A soundtrack built from a real recording of speech, carrying the
    /// language tag the container would give it.
    fn spoken_soundtrack(name: &str, language: [u8; 3]) -> Soundtrack {
        let path = Path::new("tests/fixtures/spoken_language").join(name);
        let bytes = std::fs::read(&path).expect("the fixture is there");
        let pcm = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)
            .expect("the fixture decodes");
        let mut track = Soundtrack::new(pcm.sample_rate, pcm.channels, pcm.samples);
        track.language = language;
        track
    }

    #[test]
    fn a_picture_route_names_itself() {
        assert_eq!(PictureRoute::Software.label(), "software");
        assert_eq!(
            PictureRoute::Backend("program".into()).label(),
            "backend"
        );
        assert_eq!(PictureRoute::Weights(PathBuf::from("w")).label(), "weights");
    }

    #[test]
    fn every_stage_has_a_name() {
        for stage in [
            Stage::Probe,
            Stage::Plan,
            Stage::Budget,
            Stage::Pictures,
            Stage::Soundtrack,
            Stage::Container,
            Stage::Verify,
        ] {
            assert!(!stage.label().is_empty(), "the stage is named");
        }
    }

    #[test]
    fn a_request_starts_from_the_software_route() {
        let request = Request::new(
            Path::new("source.mp4"),
            Path::new("output.mp4"),
            PlaybackProfile::ArchivalMaster,
        );
        assert_eq!(request.picture, PictureRoute::Software);
        assert_eq!(request.soundtrack, SoundtrackSource::Auto);
        assert_eq!(request.resources, ResourceMode::Standard);
        assert_eq!(request.quality, RateStep::Standard);
        assert!(!request.hardware, "the run does not ask for the hardware encoder");
    }

    #[test]
    fn the_progress_of_a_run_reaches_the_follower() {
        let dir = scratch("progress");
        let source = dir.join("source.mp4");
        let output = dir.join("delivered.mp4");
        write_source_movie(&source, 160, 128, 25, 3);
        let request = Request::new(&source, &output, PlaybackProfile::ArchivalMaster);
        let mut notes: Vec<String> = Vec::new();
        let report = run(&request, &mut |progress: &Progress| {
            notes.push(format!("{}: {}", progress.stage.label(), progress.note));
        })
        .expect("the run finishes");
        assert!(!notes.is_empty(), "the run reports what it does");
        assert!(notes[0].starts_with("probe"), "the first report is the probe");
        assert_eq!(report.pictures, 3, "every picture is delivered");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The product source holds no command and no unsafe: the purity check
    /// every module of the crate carries.
    #[test]
    fn the_module_starts_no_external_program_and_holds_no_unsafe() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/unified_pipeline.rs");
        let text = std::fs::read_to_string(path).expect("read the module source");
        let marker = "#[cfg(test)]";
        let cut = text.find(marker).expect("the test module marker");
        let product = &text[..cut];
        assert!(
            !product.contains("Command"),
            "the product source must not name a command"
        );
        assert!(
            !product.contains("unsafe {"),
            "the product source must hold no unsafe block"
        );
        assert!(
            !product.contains("std::process"),
            "the product source must not start a process"
        );
    }
}

/// Temporary products belong only to this invocation. Existing sources and
/// unrelated files are never included in cleanup, even after cancellation.
pub(crate) struct Intermediate(PathBuf);
impl Intermediate {
    pub(crate) fn new(output: &Path) -> R<Self> {
        let parent = output.parent().unwrap_or_else(|| Path::new("."));
        let directory = parent.join(format!(".media-{}", crate::queue::id()));
        std::fs::create_dir(&directory).map_err(|e| e.to_string())?;
        Ok(Self(directory))
    }
    pub(crate) fn path(&self, extension: &str) -> PathBuf {
        self.0.join("media").with_extension(extension)
    }
}
impl Drop for Intermediate {
    fn drop(&mut self) {
        for extension in ["mpg", "ppm"].into_iter().chain(
            disc_library::audio_codecs::FORMAT_CHOICES.iter().copied().filter(|ext| *ext != "auto")
        ) {
            let _ = std::fs::remove_file(self.path(extension));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}

pub(crate) fn studio(source: &Path, output: &Path, steps: &serde_json::Value) -> R<serde_json::Value> {
    studio_with_stop(source, output, steps, &|| false)
}

pub(crate) fn studio_with_stop(
    source: &Path,
    output: &Path,
    steps: &serde_json::Value,
    stop: &(dyn Fn() -> bool + Sync),
) -> R<serde_json::Value> {
    let plan = crate::planner::media_steps(steps)?;
    if plan.is_empty() { return Err("Select at least one media operation".into()); }
    if !source.is_file() { return Err("A media source file is required".into()); }
    let output_extension = output.extension().and_then(|s| s.to_str()).unwrap_or("");
    if let Some(("live_voice_chain", options)) = plan.last() {
        disc_library::audio_codecs::AudioFormat::resolve_output(
            output, options.get("format").and_then(serde_json::Value::as_str),
        )?;
    } else if let Some(("space_time_restoration", _)) = plan.last() {
        if !["mp4", "mov"].iter().any(|ext| output_extension.eq_ignore_ascii_case(ext)) {
            return Err("Space-time restoration requires MP4 or MOV output".into());
        }
    } else if !output_extension.eq_ignore_ascii_case("mp4") && !output_extension.eq_ignore_ascii_case("wav") {
        return Err("Media delivery requires an MP4 or WAV output".into());
    }
    if output.try_exists().map_err(|e| e.to_string())? { return Err("Media output already exists".into()); }
    let mut current = source.to_owned();
    let mut previous = None;
    let mut results = Vec::with_capacity(plan.len());
    let count = plan.len();
    for (i, (name, mut options)) in plan.into_iter().enumerate() {
        let temporary = (i+1 < count).then(|| Intermediate::new(output)).transpose()?;
        let mut extension = match current.extension().and_then(|s| s.to_str()) {
            Some(s) if s.eq_ignore_ascii_case("wav") || s.eq_ignore_ascii_case("ac3") => "wav",
            Some(s) if s.eq_ignore_ascii_case("ppm") => "ppm",
            _ => "mp4",
        };
        if name == "live_voice_chain" && temporary.is_some() {
            use disc_library::audio_codecs::AudioFormat;
            let format = options.get("format").and_then(serde_json::Value::as_str).unwrap_or("auto");
            extension = match AudioFormat::parse_option(format)? {
                Some(format) => format.extension(),
                None if AudioFormat::from_path(&current).is_some_and(|f| !f.supports_video()
                    && !f.supports_multi_track()) => "wav",
                None => "mp4",
            };
            options.insert("format".into(), serde_json::json!(extension));
        }
        let target = temporary.as_ref().map_or_else(|| output.to_owned(), |f| f.path(extension));
        if name == "media_organizer" {
            options.entry("tag_source").or_insert_with(|| serde_json::json!(source));
        }
        options.insert("source".into(), serde_json::json!(current));
        options.insert("output".into(), serde_json::json!(target));
        let fields = serde_json::Value::Object(options);
        let result = if name == "space_time_restoration" {
            crate::engine_cli::sync_memory_budget_settings()?;
            crate::engine_cli::operation_fields(name, &fields, false)
                .and_then(|input| crate::space_time_media::operation_with_stop(&input, stop, None))
        } else {
            crate::engine_cli::operation(name, &fields.to_string())
        }.map_err(|e| format!("Step {} ({name}): {e}", i+1))?;
        let bytes = target.metadata().map_err(|e| format!("{name} output: {e}"))?.len();
        if bytes == 0 { return Err(format!("{name} produced no media")); }
        // A requested extraction or downmix intentionally changes track
        // count. Preserve the MP4 integrity check for full-program delivery.
        let verify_tracks = name != "live_voice_chain" || (
            disc_library::audio_codecs::AudioFormat::from_path(&target)
                == Some(disc_library::audio_codecs::AudioFormat::Mp4)
            && disc_library::audio_codecs::AudioFormat::from_path(&current)
                == Some(disc_library::audio_codecs::AudioFormat::Mp4)
            && !result["detail"]["track_selection"].is_number()
            && result["detail"]["downmix"] != true
        );
        if verify_tracks && extension == "mp4" && source::detect(&current)? == SourceKind::Mp4 {
            let delivered = mp4::read_tracks(&target)?;
            let source_tracks = mp4::read_tracks(&current)?;
            let source_audio: Vec<_> = source_tracks.iter().filter(|t| t.handler == *b"soun").collect();
            let output_audio: Vec<_> = delivered.iter().filter(|t| t.handler == *b"soun").collect();
            if output_audio.len() < source_audio.len() {
                return Err(format!("{name} removed a soundtrack track"));
            }
            let mut matched = vec![false; output_audio.len()];
            for before in source_audio {
                if let Some((index, _)) = output_audio.iter().enumerate()
                    .find(|(index, after)| !matched[*index] && before.language == after.language && before.name == after.name) {
                    matched[index] = true;
                } else {
                    return Err(format!("{name} removed a soundtrack label"));
                }
            }
        }
        let frames = result.get("frames").or_else(|| result.get("video_frames"));
        results.push(serde_json::json!({"operation":name,"bytes":bytes,"frames":frames}));
        current = target;
        drop(std::mem::replace(&mut previous, temporary));
    }
    Ok(serde_json::json!({"output": output, "steps": results, "frames":results[count-1]["frames"]}))
}
