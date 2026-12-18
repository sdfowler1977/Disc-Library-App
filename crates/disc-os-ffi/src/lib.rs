//! Thin safe wrappers over OS FFI calls. All unsafe blocks in this repository
//! are isolated in this crate with explicit SAFETY invariants.

pub mod drives;
pub mod fs;
pub mod umask;
