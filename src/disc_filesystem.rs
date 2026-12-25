//! The disc filesystem names the product accepts.
//!
//! One list serves the authoring module that parses a filesystem name, the
//! settings registry that validates a saved value and the operation
//! interface that advertises the accepted names, so a name one of them
//! offers is never refused by another.

/// Every accepted spelling of a disc filesystem.
///
/// The authoring module reads the name out of a saved profile, the settings
/// registry validates it before it is stored and the operation interface
/// advertises it to a caller; all three read this one list.
pub const DISC_FILESYSTEM_ALIASES: &[&str] = &[
    "iso9660_udf",
    "iso9660+udf",
    "iso9660_udf250",
    "bridge",
    "iso9660",
    "iso",
    "udf250",
    "udf",
    "udf_250",
    "udf102",
    "iso9660_udf102",
    "udf_102",
];
