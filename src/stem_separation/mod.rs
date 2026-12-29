//! Stem separation: classical signal methods that split a mixed audio track
//! into separate stems.
//!
//! The engine is pure Rust and owns every step: a short-time Fourier transform
//! with overlap-add reconstruction, harmonic/percussive component separation
//! by median filtering, stereo centre/side analysis for vocal isolation,
//! repetition-based background separation, and soft spectral masks that
//! partition each time/frequency cell between the stems. No external model,
//! runtime or program is consulted.

pub mod dsp;
pub mod separate;