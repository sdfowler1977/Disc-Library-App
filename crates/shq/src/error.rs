//! The error type every fallible entry point of the crate returns.

/// An error from decoding or encoding a SpeedHQ picture.
///
/// The variants are deliberately coarse: a caller normally needs to distinguish only
/// "these bytes are not a valid picture" from "this build does not decode that
/// container".
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The payload, the requested geometry or the picture is not valid for the format.
    ///
    /// The message names the rule that failed and the format section it comes from.
    Invalid(&'static str),

    /// The payload uses a container or variant this build does not decode.
    Unsupported(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Invalid(msg) => write!(f, "invalid value: {msg}"),
            Error::Unsupported(msg) => write!(f, "not supported: {msg}"),
        }
    }
}

impl std::error::Error for Error {}
