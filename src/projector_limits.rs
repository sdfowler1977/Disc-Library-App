//!
//! The bounds a projector session and a projector setting share.
//!
//! A projector window is a picture the host draws, and it lands on a
//! display the host reports. Both are facts about the host and about the
//! renderer, so both are read from the host instead of being invented
//! here: the edge of the picture is the edge the renderer carries, and a
//! monitor index names one of the displays the host reports.
//!
//! The settings registry holds the rule a projector setting has to satisfy
//! and the projector runtime holds the rule a projector session has to
//! satisfy. Both read the bounds from this module, so a value the registry
//! accepts is a value the runtime can carry.

use disc_os_ffi::capture_devices::enumerate_monitors;

/// The edge of a picture the renderer carries, in pixels.
///
/// A picture wider or taller than this cannot be carried by the renderer,
/// so neither a projector window nor a projector setting can ask for one.
pub const MAX_PICTURE_EDGE: i64 = 16_384;

/// The longest badge an on-screen projector display carries.
pub const MAX_BADGE_LEN: usize = 64;

/// The number of displays the host reports.
///
/// A host that reports no display carries no monitor to bind to; the count
/// is the honest number of what the host has.
pub fn live_display_count() -> usize {
    enumerate_monitors().len()
}

/// Whether a projector session may bind to the display at `index`.
///
/// The host's display list governs the binding. A host that reports no
/// display has no monitor to bind to, so only the default binding is
/// accepted there.
pub fn monitor_index_binds(index: i64, display_count: usize) -> bool {
    index >= 0 && (index as usize) < display_count.max(1)
}

/// The reason a monitor index is refused.
pub fn monitor_index_refusal(index: i64, display_count: usize) -> String {
    if index < 0 {
        return format!("monitor index {index} is out of range: a display index counts from zero");
    }
    if display_count == 0 {
        format!("monitor index {index} names no display: this host reports no display")
    } else {
        format!(
            "monitor index {index} is out of range: this host reports {display_count} display(s)"
        )
    }
}
