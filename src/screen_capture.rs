//! Dual-mode unified capture engine: Basic (Automatic) recording plus the
//! Advanced white-room studio rebuild, sharing one set of primitives.
//!
//! The submodules here are the parts both modes stand on:
//!
//! - `frame`      frame geometry, pixel operations, motion detection, overlay inpainting;
//! - `analysis`   the content classifier and the audio gate;
//! - `config`     the persisted settings both modes read and validate;
//! - `automation` the hands-free start/stop/credits/DRM state machine;
//! - `ai`         provider-agnostic AI assist that never gates the engine;
//! - `upscale`    the single upscaling path both modes feed through.
//!
//! The mode implementations build on these: `basic` is the hands-free
//! recording mode, the advanced mode and the engine entry point are wired in
//! as the lane progresses. No unsafe and no HTML lives in this tree: the OS
//! side is isolated in crates/disc-os-ffi and the streaming plumbing in the
//! existing capture pipeline.

#[path = "capture/frame.rs"]
pub mod frame;
#[path = "capture/analysis.rs"]
pub mod analysis;
#[path = "capture/config.rs"]
pub mod config;
#[path = "capture/automation.rs"]
pub mod automation;
#[path = "capture/ai.rs"]
pub mod ai;
#[path = "capture/upscale.rs"]
pub mod upscale;
#[path = "capture/basic.rs"]
pub mod basic;