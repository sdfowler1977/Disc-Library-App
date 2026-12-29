//! Nested sequences: a sequence placed inside another sequence as one clip.
//!
//! A library holds named sequences. Each sequence is a cut of its own: the
//! tracks, the clips on them, the notes and the curves. A clip may hold
//! another sequence rather than a piece of a reel of media; such a clip is
//! an instance of that sequence, and it shows the part of the sequence its
//! window names.
//!
//! Placing a sequence inside another is refused when it would close a
//! circle: a sequence cannot hold itself, directly or through other
//! sequences. The library finds such a circle before it acts, and the
//! refusal names the circle it found.
//!
//! An instance holds the name of the sequence it holds and not a copy of
//! it, so every instance of a sequence shows that sequence as it stands
//! when the library is resolved. A sequence that changes therefore changes
//! in every place it is held, and the resolution reports the instances that
//! changed with it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::timeline_edl::{
    AudioChannel, Clip, Curve, Marker, Rational, Timebase, Timeline, TimelineError, TrackKind,
};

/// Why a sequence operation was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SequenceError {
    /// The library holds no sequence of that name.
    UnknownSequence(String),
    /// The library already holds a sequence of that name.
    DuplicateSequence(String),
    /// The nesting would close a circle.
    CircularNesting {
        /// The names the circle runs through, the first name repeated at
        /// the end.
        path: Vec<String>,
    },
    /// The cut has no track of that place.
    UnknownTrack(usize),
    /// The track named is not a picture track.
    NotAPictureTrack(usize),
    /// The window the instance carries is not a length.
    InvalidWindow(String),
    /// The cut could not be read.
    Timeline(TimelineError),
}

impl std::fmt::Display for SequenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SequenceError::UnknownSequence(name) => {
                write!(f, "the library holds no sequence named {name:?}")
            }
            SequenceError::DuplicateSequence(name) => {
                write!(f, "the library already holds a sequence named {name:?}")
            }
            SequenceError::CircularNesting { path } => {
                write!(f, "the nesting closes a circle: {}", path.join(" holds "))
            }
            SequenceError::UnknownTrack(index) => {
                write!(f, "the cut has no track {index}")
            }
            SequenceError::NotAPictureTrack(index) => {
                write!(f, "the track {index} is not a picture track")
            }
            SequenceError::InvalidWindow(text) => {
                write!(f, "the window is not a length: {text}")
            }
            SequenceError::Timeline(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for SequenceError {}

impl From<TimelineError> for SequenceError {
    fn from(error: TimelineError) -> SequenceError {
        SequenceError::Timeline(error)
    }
}

/// A library of named sequences.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SequenceLibrary {
    /// The sequences the library holds, by name.
    pub sequences: BTreeMap<String, Timeline>,
}

impl SequenceLibrary {
    /// An empty library.
    pub fn new() -> SequenceLibrary {
        SequenceLibrary {
            sequences: BTreeMap::new(),
        }
    }

    /// The sequence of that name.
    pub fn sequence(&self, name: &str) -> Option<&Timeline> {
        self.sequences.get(name)
    }

    /// The names the library holds, in order.
    pub fn names(&self) -> Vec<String> {
        self.sequences.keys().cloned().collect()
    }

    /// The length of the sequence of that name.
    pub fn length(&self, name: &str) -> Option<Rational> {
        self.sequences.get(name).map(|sequence| sequence.length())
    }

    /// The resolved length of the sequence of that name, accounting for
    /// nested instances inside it.
    pub fn resolved_length(
        &self,
        name: &str,
        follow_source_length: bool,
    ) -> Result<Rational, SequenceError> {
        let mut visiting = BTreeSet::new();
        self.resolved_length_inner(name, follow_source_length, &mut visiting)
    }

    fn resolved_length_inner(
        &self,
        name: &str,
        follow_source_length: bool,
        visiting: &mut BTreeSet<String>,
    ) -> Result<Rational, SequenceError> {
        if !visiting.insert(name.to_owned()) {
            if let Some(path) = self.circle() {
                return Err(SequenceError::CircularNesting { path });
            }
            return Err(SequenceError::CircularNesting {
                path: vec![name.to_owned(), name.to_owned()],
            });
        }
        let timeline = self
            .sequences
            .get(name)
            .ok_or_else(|| SequenceError::UnknownSequence(name.to_owned()))?;
        let mut end = Rational::from_int(0);
        for track in timeline
            .tracks
            .iter()
            .filter(|track| track.kind == TrackKind::Video)
        {
            for clip in &track.clips {
                let out = self.clip_resolved_out(clip, follow_source_length, visiting)?;
                if out > end {
                    end = out;
                }
            }
        }
        if end == Rational::from_int(0) {
            for track in &timeline.tracks {
                for clip in &track.clips {
                    let out = self.clip_resolved_out(clip, follow_source_length, visiting)?;
                    if out > end {
                        end = out;
                    }
                }
            }
        }
        visiting.remove(name);
        Ok(end)
    }

    fn clip_resolved_out(
        &self,
        clip: &Clip,
        follow_source_length: bool,
        visiting: &mut BTreeSet<String>,
    ) -> Result<Rational, SequenceError> {
        let Some(held) = &clip.sequence else {
            return Ok(clip.timeline_out());
        };
        let length = self.resolved_length_inner(held, follow_source_length, visiting)?;
        let window_in = clip.source_in.min(length);
        let window_out = if follow_source_length {
            length
        } else {
            clip.source_out.min(length)
        };
        let duration = if window_out > window_in {
            window_out
                .checked_sub(&window_in)
                .unwrap_or_else(|| Rational::from_int(0))
        } else {
            Rational::from_int(0)
        };
        Ok(clip
            .timeline_in
            .checked_add(&duration)
            .unwrap_or(clip.timeline_in))
    }

    /// Puts a sequence into the library.
    ///
    /// A name the library already holds is refused, and so is a sequence
    /// that would close a circle.
    pub fn insert(&mut self, name: &str, timeline: Timeline) -> Result<(), SequenceError> {
        if self.sequences.contains_key(name) {
            return Err(SequenceError::DuplicateSequence(name.to_owned()));
        }
        let mut graph = self.graph();
        graph.insert(name.to_owned(), held_by(&timeline));
        if let Some(path) = circle_in(&graph) {
            return Err(SequenceError::CircularNesting { path });
        }
        self.sequences.insert(name.to_owned(), timeline);
        Ok(())
    }

    /// Replaces a sequence and returns the instances that hold it with their
    /// current resolved windows and durations.
    ///
    /// Every instance of the sequence shows the sequence as it stands after
    /// the change, so the instances returned are the ones the change
    /// reaches.
    pub fn update(
        &mut self,
        name: &str,
        timeline: Timeline,
    ) -> Result<Vec<Instance>, SequenceError> {
        self.update_with_options(name, timeline, &FlattenOptions::default())
    }

    /// Replaces a sequence and returns the instances that hold it with their
    /// current windows and durations resolved under `options`.
    pub fn update_with_options(
        &mut self,
        name: &str,
        timeline: Timeline,
        options: &FlattenOptions,
    ) -> Result<Vec<Instance>, SequenceError> {
        if !self.sequences.contains_key(name) {
            return Err(SequenceError::UnknownSequence(name.to_owned()));
        }
        let mut graph = self.graph();
        graph.insert(name.to_owned(), held_by(&timeline));
        if let Some(path) = circle_in(&graph) {
            return Err(SequenceError::CircularNesting { path });
        }
        self.sequences.insert(name.to_owned(), timeline);
        Ok(self.instances_of_with_options(name, options))
    }

    /// Puts a sequence inside another as one clip.
    ///
    /// The instance stands on the given track of the parent, which must be
    /// a picture track. It shows the sequence from `source_in` to
    /// `source_out`; when `source_out` is none the instance shows the
    /// sequence to its end.
    pub fn place(
        &mut self,
        parent: &str,
        track: usize,
        sequence: &str,
        at: Rational,
        source_in: Rational,
        source_out: Option<Rational>,
    ) -> Result<Instance, SequenceError> {
        self.place_with_transition(parent, track, sequence, at, source_in, source_out, "C")
    }

    /// Puts a sequence inside another as one clip with the given transition
    /// (`"C"` for a cut or `"D"` for a dissolve).
    pub fn place_with_transition(
        &mut self,
        parent: &str,
        track: usize,
        sequence: &str,
        at: Rational,
        source_in: Rational,
        source_out: Option<Rational>,
        transition: &str,
    ) -> Result<Instance, SequenceError> {
        if !matches!(transition, "C" | "D") {
            return Err(SequenceError::InvalidWindow(format!(
                "unsupported transition {transition:?}"
            )));
        }
        if source_in < Rational::from_int(0) {
            return Err(SequenceError::InvalidWindow(format!(
                "the window start {source_in:?} reaches before the start of the sequence"
            )));
        }
        let length = self.resolved_length(sequence, true)?;
        let window_in = source_in.min(length);
        let window_out = match source_out {
            Some(out) => {
                if out <= window_in {
                    return Err(SequenceError::InvalidWindow(format!(
                        "the window {window_in:?}..{out:?} holds nothing"
                    )));
                }
                out.min(length)
            }
            None => length,
        };
        if window_out <= window_in {
            return Err(SequenceError::InvalidWindow(format!(
                "the window {window_in:?}..{window_out:?} holds nothing"
            )));
        }
        let mut graph = self.graph();
        graph
            .entry(parent.to_owned())
            .or_default()
            .push(sequence.to_owned());
        if let Some(path) = circle_in(&graph) {
            return Err(SequenceError::CircularNesting { path });
        }
        let timeline = self
            .sequences
            .get_mut(parent)
            .ok_or_else(|| SequenceError::UnknownSequence(parent.to_owned()))?;
        let slot = timeline
            .track(track)
            .ok_or(SequenceError::UnknownTrack(track))?;
        if !matches!(slot.kind, TrackKind::Video) {
            return Err(SequenceError::NotAPictureTrack(track));
        }
        let name = format!("{sequence} instance");
        let clip =
            Clip::nested(&name, sequence, window_in, window_out, at).with_transition(transition);
        let index = timeline.add_clip(track, clip)?;
        let duration = window_out
            .checked_sub(&window_in)
            .ok_or_else(|| SequenceError::InvalidWindow("the window does not fit".to_owned()))?;
        Ok(Instance {
            parent: parent.to_owned(),
            track,
            clip: index,
            sequence: sequence.to_owned(),
            source_in: window_in,
            source_out: window_out,
            timeline_in: at,
            duration,
        })
    }

    /// The instances the library holds, with their current resolved windows
    /// and durations under default flattening options.
    pub fn instances(&self) -> Vec<Instance> {
        self.instances_with_options(&FlattenOptions::default())
    }

    /// The instances the library holds, with their current windows and
    /// durations resolved under `options`.
    pub fn instances_with_options(&self, options: &FlattenOptions) -> Vec<Instance> {
        let mut held = Vec::new();
        for (parent, timeline) in &self.sequences {
            for (track, lane) in timeline.tracks.iter().enumerate() {
                for (clip, piece) in lane.clips.iter().enumerate() {
                    let Some(sequence) = &piece.sequence else {
                        continue;
                    };
                    held.push(self.resolve_instance(
                        parent,
                        track,
                        clip,
                        piece,
                        sequence,
                        options.follow_source_length,
                    ));
                }
            }
        }
        held
    }

    /// The instances that hold the sequence of that name, with their current
    /// resolved windows and durations.
    pub fn instances_of(&self, name: &str) -> Vec<Instance> {
        self.instances_of_with_options(name, &FlattenOptions::default())
    }

    /// The instances that hold the sequence of that name, with their current
    /// windows and durations resolved under `options`.
    pub fn instances_of_with_options(&self, name: &str, options: &FlattenOptions) -> Vec<Instance> {
        self.instances_with_options(options)
            .into_iter()
            .filter(|instance| instance.sequence == name)
            .collect()
    }

    fn resolve_instance(
        &self,
        parent: &str,
        track: usize,
        clip: usize,
        piece: &Clip,
        sequence: &str,
        follow_source_length: bool,
    ) -> Instance {
        let (source_in, source_out) = match self.resolved_length(sequence, follow_source_length) {
            Ok(length) => {
                let window_in = piece.source_in.min(length);
                let window_out = if follow_source_length {
                    length
                } else {
                    piece.source_out.min(length)
                };
                (window_in, window_out.max(window_in))
            }
            Err(_) => (piece.source_in, piece.source_out),
        };
        let duration = source_out
            .checked_sub(&source_in)
            .unwrap_or_else(|| Rational::from_int(0));
        Instance {
            parent: parent.to_owned(),
            track,
            clip,
            sequence: sequence.to_owned(),
            source_in,
            source_out,
            timeline_in: piece.timeline_in,
            duration,
        }
    }

    /// The circle the library closes, when it closes one.
    pub fn circle(&self) -> Option<Vec<String>> {
        circle_in(&self.graph())
    }

    /// The graph of what each sequence holds.
    pub fn graph(&self) -> BTreeMap<String, Vec<String>> {
        let mut graph: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (name, timeline) in &self.sequences {
            graph.insert(name.clone(), held_by(timeline));
        }
        graph
    }

    /// Resolves the library into one cut with every nested sequence laid
    /// out in it.
    ///
    /// The cut that is published is the sequence of that name. Its own
    /// material keeps its place; every instance it holds is opened and its
    /// content laid into the cut, with the timing, the sound, the effects,
    /// the transitions and the notes of the sequence it holds carried into
    /// it.
    pub fn flatten(
        &self,
        root: &str,
        options: &FlattenOptions,
    ) -> Result<Flattened, SequenceError> {
        let timeline = self
            .sequences
            .get(root)
            .ok_or_else(|| SequenceError::UnknownSequence(root.to_owned()))?;
        if let Some(path) = self.circle() {
            return Err(SequenceError::CircularNesting { path });
        }
        let mut flat = Timeline::new(&timeline.title, timeline.frame_rate);
        for track in &timeline.tracks {
            flat.add_track(track.kind, &track.name, track.timebase);
        }
        let mut markers: Vec<CarriedMarker> = Vec::new();
        let mut curves: Vec<CarriedCurve> = Vec::new();
        let mut sound: Vec<CarriedSound> = Vec::new();
        let mut instances: Vec<Instance> = Vec::new();
        // The material of the published cut keeps its own track.
        for (index, lane) in timeline.tracks.iter().enumerate() {
            for piece in &lane.clips {
                if piece.sequence.is_some() {
                    continue;
                }
                flat.add_clip(index, piece.clone())?;
            }
        }
        // Every instance of the published cut is opened in timeline order.
        let mut jobs: VecDeque<Job> = VecDeque::new();
        for (index, lane) in timeline.tracks.iter().enumerate() {
            for (place, piece) in lane.clips.iter().enumerate() {
                if let Some(sequence) = &piece.sequence {
                    if !matches!(lane.kind, TrackKind::Video) {
                        return Err(SequenceError::NotAPictureTrack(index));
                    }
                    let window = self.window(sequence, piece, options)?;
                    instances.push(Instance {
                        parent: root.to_owned(),
                        track: index,
                        clip: place,
                        sequence: sequence.clone(),
                        source_in: window.0,
                        source_out: window.1,
                        timeline_in: piece.timeline_in,
                        duration: window
                            .1
                            .checked_sub(&window.0)
                            .unwrap_or_else(|| Rational::from_int(0)),
                    });
                    jobs.push_back(Job {
                        sequence: sequence.clone(),
                        window_in: window.0,
                        window_out: window.1,
                        offset: piece.timeline_in.checked_sub(&window.0).ok_or_else(|| {
                            SequenceError::InvalidWindow(
                                "the window does not fit in the cut".to_owned(),
                            )
                        })?,
                        picture: index,
                        transition: piece.transition.clone(),
                    });
                }
            }
        }
        while let Some(job) = jobs.pop_front() {
            let sequence = self
                .sequences
                .get(&job.sequence)
                .ok_or_else(|| SequenceError::UnknownSequence(job.sequence.clone()))?;
            let job_flat_start = job.window_in.checked_add(&job.offset).ok_or_else(|| {
                SequenceError::InvalidWindow("the window does not fit in the cut".to_owned())
            })?;
            let mut video_layer = 0usize;
            let mut last_picture_track = job.picture;
            for (index, lane) in sequence.tracks.iter().enumerate() {
                match lane.kind {
                    TrackKind::Video => {
                        let current_layer = video_layer;
                        video_layer += 1;
                        let mut target_picture: Option<usize> = if current_layer == 0 {
                            Some(job.picture)
                        } else {
                            None
                        };
                        let mut resolve_picture_track = |flat: &mut Timeline,
                                                         jobs: &mut VecDeque<Job>,
                                                         sound: &mut Vec<CarriedSound>|
                         -> usize {
                            if let Some(track) = target_picture {
                                return track;
                            }
                            let insert_at = ((last_picture_track + 1)..flat.tracks.len())
                                .find(|&candidate| flat.tracks[candidate].kind == TrackKind::Video)
                                .unwrap_or(flat.tracks.len());
                            flat.tracks.insert(
                                insert_at,
                                crate::timeline_edl::Track {
                                    kind: TrackKind::Video,
                                    name: lane.name.clone(),
                                    timebase: lane.timebase,
                                    clips: Vec::new(),
                                },
                            );
                            for pending in jobs.iter_mut() {
                                if pending.picture >= insert_at {
                                    pending.picture += 1;
                                }
                            }
                            for carried in sound.iter_mut() {
                                if carried.track >= insert_at {
                                    carried.track += 1;
                                }
                            }
                            last_picture_track = insert_at;
                            target_picture = Some(insert_at);
                            insert_at
                        };
                        for (place, piece) in lane.clips.iter().enumerate() {
                            if let Some(held) = &piece.sequence {
                                let window = self.window(held, piece, options)?;
                                let duration =
                                    window.1.checked_sub(&window.0).ok_or_else(|| {
                                        SequenceError::InvalidWindow(
                                            "the window does not fit in the cut".to_owned(),
                                        )
                                    })?;
                                let start = piece.timeline_in;
                                let end = start.checked_add(&duration).ok_or_else(|| {
                                    SequenceError::InvalidWindow(
                                        "the window does not fit in the cut".to_owned(),
                                    )
                                })?;
                                let from = if start > job.window_in {
                                    start
                                } else {
                                    job.window_in
                                };
                                let to = if end < job.window_out {
                                    end
                                } else {
                                    job.window_out
                                };
                                if to <= from {
                                    continue;
                                }
                                let head = from.checked_sub(&start).ok_or_else(|| {
                                    SequenceError::InvalidWindow(
                                        "the window does not fit in the cut".to_owned(),
                                    )
                                })?;
                                let tail = end.checked_sub(&to).ok_or_else(|| {
                                    SequenceError::InvalidWindow(
                                        "the window does not fit in the cut".to_owned(),
                                    )
                                })?;
                                let clipped_in = window.0.checked_add(&head).ok_or_else(|| {
                                    SequenceError::InvalidWindow(
                                        "the window does not fit in the cut".to_owned(),
                                    )
                                })?;
                                let clipped_out = window.1.checked_sub(&tail).ok_or_else(|| {
                                    SequenceError::InvalidWindow(
                                        "the window does not fit in the cut".to_owned(),
                                    )
                                })?;
                                let offset = from
                                    .checked_add(&job.offset)
                                    .and_then(|flat_in| flat_in.checked_sub(&clipped_in))
                                    .ok_or_else(|| {
                                        SequenceError::InvalidWindow(
                                            "the window does not fit in the cut".to_owned(),
                                        )
                                    })?;
                                let child_transition =
                                    if from == job.window_in && piece.transition == "C" {
                                        job.transition.clone()
                                    } else {
                                        piece.transition.clone()
                                    };
                                let picture =
                                    resolve_picture_track(&mut flat, &mut jobs, &mut sound);
                                instances.push(Instance {
                                    parent: job.sequence.clone(),
                                    track: index,
                                    clip: place,
                                    sequence: held.clone(),
                                    source_in: clipped_in,
                                    source_out: clipped_out,
                                    timeline_in: from,
                                    duration: clipped_out
                                        .checked_sub(&clipped_in)
                                        .unwrap_or_else(|| Rational::from_int(0)),
                                });
                                jobs.push_back(Job {
                                    sequence: held.clone(),
                                    window_in: clipped_in,
                                    window_out: clipped_out,
                                    offset,
                                    picture,
                                    transition: child_transition,
                                });
                            } else if let Some(mut mapped) = map_piece(piece, &job) {
                                if job.transition != "C"
                                    && mapped.timeline_in == job_flat_start
                                    && mapped.transition == "C"
                                {
                                    mapped.transition = job.transition.clone();
                                }
                                let picture =
                                    resolve_picture_track(&mut flat, &mut jobs, &mut sound);
                                flat.add_clip(picture, mapped)?;
                            }
                        }
                    }
                    TrackKind::Audio(channel) => {
                        for piece in &lane.clips {
                            if piece.sequence.is_some() {
                                return Err(SequenceError::NotAPictureTrack(index));
                            }
                        }
                        // The sound of the nested cut is carried only when
                        // the cut asks for it.
                        if !options.mix_audio {
                            continue;
                        }
                        let destination = sound_track(&mut flat, channel);
                        for piece in &lane.clips {
                            if let Some(mapped) = map_piece(piece, &job) {
                                let carried = CarriedSound {
                                    sequence: job.sequence.clone(),
                                    reel: mapped.reel.clone(),
                                    source_in: mapped.source_in,
                                    source_out: mapped.source_out,
                                    timeline_in: mapped.timeline_in,
                                    track: destination,
                                };
                                flat.add_clip(destination, mapped)?;
                                sound.push(carried);
                            }
                        }
                    }
                    TrackKind::Subtitle => {
                        for piece in &lane.clips {
                            if piece.sequence.is_some() {
                                return Err(SequenceError::NotAPictureTrack(index));
                            }
                        }
                        let mut destination: Option<usize> = None;
                        for piece in &lane.clips {
                            if let Some(mapped) = map_piece(piece, &job) {
                                let track = *destination.get_or_insert_with(|| {
                                    subtitle_track(&mut flat, &lane.name, lane.timebase)
                                });
                                flat.add_clip(track, mapped)?;
                            }
                        }
                    }
                }
            }
            if options.carry_markers {
                for marker in &sequence.markers {
                    if let Some(mapped) = map_marker(marker, &job) {
                        markers.push(CarriedMarker {
                            sequence: job.sequence.clone(),
                            marker: mapped,
                        });
                    }
                }
            }
            if options.carry_effects {
                for curve in &sequence.curves {
                    if let Some(mapped) = map_curve(curve, &job) {
                        curves.push(CarriedCurve {
                            sequence: job.sequence.clone(),
                            curve: mapped,
                        });
                    }
                }
            }
        }
        // The notes and the curves of the published cut keep their place.
        let mut all_markers: Vec<Marker> = timeline.markers.clone();
        for carried in &markers {
            all_markers.push(carried.marker.clone());
        }
        let mut all_curves: Vec<Curve> = timeline.curves.clone();
        let mut used_curve_names: BTreeSet<String> =
            all_curves.iter().map(|held| held.name.clone()).collect();
        for carried in &mut curves {
            let mut name = carried.curve.name.clone();
            if used_curve_names.contains(&name) {
                let qualified = Curve::new(&format!("{}.{}", carried.sequence, name)).name;
                if !used_curve_names.contains(&qualified) {
                    name = qualified;
                } else {
                    let mut suffix = 2usize;
                    loop {
                        let candidate = format!("{qualified}.{suffix}");
                        if !used_curve_names.contains(&candidate) {
                            name = candidate;
                            break;
                        }
                        suffix += 1;
                    }
                }
            }
            used_curve_names.insert(name.clone());
            carried.curve.name = name;
            all_curves.push(carried.curve.clone());
        }
        flat.markers = all_markers;
        flat.curves = all_curves;
        // The sound that runs beside the picture is not mixed twice.
        let mut carried_sound: Vec<CarriedSound> = Vec::new();
        for candidate in sound {
            let picture = flat.tracks.iter().any(|lane| {
                lane.kind == TrackKind::Video
                    && lane.clips.iter().any(|piece| {
                        piece.reel == candidate.reel
                            && piece.source_in == candidate.source_in
                            && piece.source_out == candidate.source_out
                            && piece.timeline_in == candidate.timeline_in
                    })
            });
            if !picture {
                carried_sound.push(candidate);
            }
        }
        Ok(Flattened {
            timeline: flat,
            instances,
            markers,
            curves,
            sound: carried_sound,
        })
    }

    /// The window an instance shows of the sequence it holds.
    fn window(
        &self,
        sequence: &str,
        piece: &Clip,
        options: &FlattenOptions,
    ) -> Result<(Rational, Rational), SequenceError> {
        let length = self.resolved_length(sequence, options.follow_source_length)?;
        let window_in = piece.source_in.min(length);
        let window_out = if options.follow_source_length {
            length
        } else {
            piece.source_out.min(length)
        };
        if window_out < window_in {
            return Err(SequenceError::InvalidWindow(format!(
                "the window {window_in:?}..{window_out:?} holds nothing"
            )));
        }
        Ok((window_in, window_out))
    }
}

/// How a resolved cut treats the content it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlattenOptions {
    /// Whether the notes of a nested sequence are carried into the cut.
    pub carry_markers: bool,
    /// Whether the curves of a nested sequence are carried into the cut.
    pub carry_effects: bool,
    /// Whether the sound of a nested sequence is carried into the cut.
    pub mix_audio: bool,
    /// Whether an instance follows the length of the sequence it holds.
    pub follow_source_length: bool,
}

impl Default for FlattenOptions {
    fn default() -> FlattenOptions {
        FlattenOptions {
            carry_markers: true,
            carry_effects: true,
            mix_audio: true,
            follow_source_length: true,
        }
    }
}

/// A place where a sequence is held inside another sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct Instance {
    /// The sequence that holds the instance.
    pub parent: String,
    /// The track the instance stands on.
    pub track: usize,
    /// The place of the instance on that track.
    pub clip: usize,
    /// The sequence the instance holds.
    pub sequence: String,
    /// The time the instance starts at inside the sequence it holds.
    pub source_in: Rational,
    /// The time the instance ends at inside the sequence it holds.
    pub source_out: Rational,
    /// The time the instance starts at on the track that holds it.
    pub timeline_in: Rational,
    /// The length of the instance.
    pub duration: Rational,
}

/// A note carried out of a nested sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct CarriedMarker {
    /// The sequence the note came from.
    pub sequence: String,
    /// The note as it stands in the cut.
    pub marker: Marker,
}

/// A curve carried out of a nested sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct CarriedCurve {
    /// The sequence the curve came from.
    pub sequence: String,
    /// The curve as it stands in the cut.
    pub curve: Curve,
}

/// A piece of sound carried out of a nested sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct CarriedSound {
    /// The sequence the sound came from.
    pub sequence: String,
    /// The reel the sound is cut from.
    pub reel: String,
    /// The time the sound starts at inside its source.
    pub source_in: Rational,
    /// The time the sound ends at inside its source.
    pub source_out: Rational,
    /// The time the sound starts at on the flat cut.
    pub timeline_in: Rational,
    /// The track of the flat cut the sound belongs to.
    pub track: usize,
}

/// A cut with every nested sequence resolved into it.
#[derive(Clone, Debug, PartialEq)]
pub struct Flattened {
    /// The cut with the nested sequences laid out in it.
    pub timeline: Timeline,
    /// The instances that were opened.
    pub instances: Vec<Instance>,
    /// The notes carried out of the nested sequences.
    pub markers: Vec<CarriedMarker>,
    /// The curves carried out of the nested sequences.
    pub curves: Vec<CarriedCurve>,
    /// The sound carried out of the nested sequences.
    pub sound: Vec<CarriedSound>,
}

/// The work of opening one sequence.
struct Job {
    /// The sequence to open.
    sequence: String,
    /// The time the window starts at inside the sequence.
    window_in: Rational,
    /// The time the window ends at inside the sequence.
    window_out: Rational,
    /// The place the time of the sequence lands at in the flat cut.
    offset: Rational,
    /// The track of the flat cut that holds the picture.
    picture: usize,
    /// The transition the instance opens with.
    transition: String,
}

/// The sequences a cut holds.
fn held_by(timeline: &Timeline) -> Vec<String> {
    let mut held: Vec<String> = Vec::new();
    for lane in &timeline.tracks {
        for piece in &lane.clips {
            if let Some(sequence) = &piece.sequence {
                if !held.contains(sequence) {
                    held.push(sequence.clone());
                }
            }
        }
    }
    held
}

/// The circle a graph of sequences closes, when it closes one.
fn circle_in(graph: &BTreeMap<String, Vec<String>>) -> Option<Vec<String>> {
    let mut mark: BTreeMap<String, u8> = BTreeMap::new();
    let mut parent: BTreeMap<String, String> = BTreeMap::new();
    for start in graph.keys() {
        if mark.contains_key(start) {
            continue;
        }
        let mut stack: Vec<(String, Vec<String>, usize)> = vec![(
            start.clone(),
            graph.get(start).cloned().unwrap_or_default(),
            0,
        )];
        mark.insert(start.clone(), 1);
        while let Some((node, children, index)) = stack.last_mut() {
            if *index < children.len() {
                let child = children[*index].clone();
                *index += 1;
                match mark.get(&child) {
                    Some(1) => {
                        let mut cycle = vec![child.clone()];
                        let mut walker = node.clone();
                        while walker != child {
                            cycle.push(walker.clone());
                            walker = match parent.get(&walker) {
                                Some(held) => held.clone(),
                                None => child.clone(),
                            };
                        }
                        cycle.reverse();
                        cycle.push(child);
                        return Some(cycle);
                    }
                    Some(_) => {}
                    None => {
                        mark.insert(child.clone(), 1);
                        parent.insert(child.clone(), node.clone());
                        let grandchildren = graph.get(&child).cloned().unwrap_or_default();
                        stack.push((child, grandchildren, 0));
                    }
                }
            } else {
                let finished = node.clone();
                mark.insert(finished, 2);
                stack.pop();
            }
        }
    }
    None
}

/// The clip as it stands in the flat cut.
fn map_piece(piece: &Clip, job: &Job) -> Option<Clip> {
    let start = piece.timeline_in;
    let end = piece.timeline_out();
    let from = if start > job.window_in {
        start
    } else {
        job.window_in
    };
    let to = if end < job.window_out {
        end
    } else {
        job.window_out
    };
    if to <= from {
        return None;
    }
    let head = from.checked_sub(&start)?;
    let tail = end.checked_sub(&to)?;
    let mut mapped = piece.clone();
    mapped.source_in = piece.source_in.checked_add(&head)?;
    mapped.source_out = piece.source_out.checked_sub(&tail)?;
    mapped.timeline_in = from.checked_add(&job.offset)?;
    Some(mapped)
}

/// The note as it stands in the flat cut.
fn map_marker(marker: &Marker, job: &Job) -> Option<Marker> {
    if marker.position < job.window_in || marker.position > job.window_out {
        return None;
    }
    let mut mapped = marker.clone();
    mapped.position = marker.position.checked_add(&job.offset)?;
    if let Some((start, end)) = marker.range {
        let clamped_start = if start > job.window_in {
            start
        } else {
            job.window_in
        };
        let clamped_end = if end < job.window_out {
            end
        } else {
            job.window_out
        };
        if clamped_end >= clamped_start {
            let start = clamped_start.checked_add(&job.offset)?;
            let end = clamped_end.checked_add(&job.offset)?;
            mapped.range = Some((start, end));
        } else {
            mapped.range = None;
        }
    }
    Some(mapped)
}

/// The curve as it stands in the flat cut.
fn map_curve(curve: &Curve, job: &Job) -> Option<Curve> {
    curve.slice_shifted(job.window_in, job.window_out, job.offset)
}

/// The track of the flat cut that carries the sound of that channel.
fn sound_track(flat: &mut Timeline, channel: AudioChannel) -> usize {
    for (index, lane) in flat.tracks.iter().enumerate() {
        if lane.kind == TrackKind::Audio(channel) {
            return index;
        }
    }
    let timebase = flat.timebase();
    flat.add_track(TrackKind::Audio(channel), &channel.designation(), timebase)
}

/// The track of the flat cut that carries the subtitle lane of that name.
fn subtitle_track(flat: &mut Timeline, name: &str, timebase: Timebase) -> usize {
    for (index, lane) in flat.tracks.iter().enumerate() {
        if lane.kind == TrackKind::Subtitle && lane.name == name {
            return index;
        }
    }
    flat.add_track(TrackKind::Subtitle, name, timebase)
}

/// The names the library holds that no sequence holds.
pub fn orphan_names(library: &SequenceLibrary) -> Vec<String> {
    let mut held: BTreeSet<String> = BTreeSet::new();
    for timeline in library.sequences.values() {
        for name in held_by(timeline) {
            held.insert(name);
        }
    }
    library
        .names()
        .into_iter()
        .filter(|name| !held.contains(name))
        .collect()
}
