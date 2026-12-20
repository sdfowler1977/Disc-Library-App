//! The sound and caption widget declaration, compiled into the program.
//!
//! The declaration under `design/widgets/` is the design of record for the
//! sound the preview carries and the captions it shows. It is compiled into
//! the program with `include_str!` and read through the declaration parser
//! the program already carries, so a change to the declaration is a change
//! to the program and a declaration the program cannot read fails the tests
//! instead of the running surface.
//!
//! The geometry the sound strip is drawn with is read from the declaration
//! and never restated here, and the commands the window runs are the
//! commands the declaration carries, so the two cannot drift apart.

use std::sync::OnceLock;

use crate::design_widgets::{Declaration, WIDGET, WIDGET_CATALOG};

/// The path of the sound and caption widget declaration.
pub const SOUND_CAPTIONS_WIDGET_FILE: &str =
    "design/widgets/widget.disc-library.sound-captions.dzv3";

/// The sound and caption widget declaration, compiled into the program.
pub const SOUND_CAPTIONS_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.sound-captions.dzv3");

/// The identifier of the sound and caption widget.
pub const SOUND_CAPTIONS_ID: &str = "widget.disc-library.sound-captions";

/// The identifier of the node that carries the sound strip.
pub const SOUND_CAPTIONS_PANEL_ID: &str = "widget.disc-library.sound-captions.decoration.panel";

/// The command the window runs to fade the sound.
pub const SOUND_FADE_COMMAND: &str = "sound_fade";

/// The command the window runs to bring the sound to the loudness the
/// settings hold.
pub const SOUND_NORMALIZE_COMMAND: &str = "sound_normalize";

/// The command the window runs to choose the curve the fades follow.
pub const SOUND_FADE_CURVE_COMMAND: &str = "sound_fade_curve";
pub const RINGTONE_PREV_COMMAND: &str = "ringtone_prev";
pub const RINGTONE_NEXT_COMMAND: &str = "ringtone_next";
pub const RINGTONE_SHORTER_COMMAND: &str = "ringtone_shorter";
pub const RINGTONE_LONGER_COMMAND: &str = "ringtone_longer";
pub const RINGTONE_EXPORT_COMMAND: &str = "ringtone_export";
pub const RINGTONE_FORMAT_COMMAND: &str = "ringtone_format";
pub const CAPTION_FORMAT_COMMAND: &str = "caption_format";
pub const CAPTION_EXPORT_COMMAND: &str = "caption_export";

/// The data contract the sound and caption widget draws.
pub const SOUND_CAPTIONS_DATA_CONTRACT: &str = "sound.edit.measurements";

/// The commands the sound and caption widget declares: the node that carries
/// each command and the command name. Every entry is wired to a handler on
/// the preview surface and back, and the tests pin the list both ways.
pub const SOUND_CAPTIONS_COMMANDS: [(&str, &str); 11] = [
    (
        "widget.disc-library.sound-captions.actions.sound_fade",
        SOUND_FADE_COMMAND,
    ),
    (
        "widget.disc-library.sound-captions.actions.sound_fade_curve",
        SOUND_FADE_CURVE_COMMAND,
    ),
    (
        "widget.disc-library.sound-captions.actions.sound_normalize",
        SOUND_NORMALIZE_COMMAND,
    ),
    ("widget.disc-library.sound-captions.actions.ringtone_prev", RINGTONE_PREV_COMMAND),
    ("widget.disc-library.sound-captions.actions.ringtone_next", RINGTONE_NEXT_COMMAND),
    ("widget.disc-library.sound-captions.actions.ringtone_shorter", RINGTONE_SHORTER_COMMAND),
    ("widget.disc-library.sound-captions.actions.ringtone_longer", RINGTONE_LONGER_COMMAND),
    ("widget.disc-library.sound-captions.actions.ringtone_export", RINGTONE_EXPORT_COMMAND),
    ("widget.disc-library.sound-captions.actions.ringtone_format", RINGTONE_FORMAT_COMMAND),
    ("widget.disc-library.sound-captions.actions.caption_format", CAPTION_FORMAT_COMMAND),
    ("widget.disc-library.sound-captions.actions.caption_export", CAPTION_EXPORT_COMMAND),
];

/// The geometry the sound strip is drawn with, read from the declaration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundGeometry {
    /// The height of the strip the envelope is drawn in.
    pub strip_height_dip: f32,
    /// The gap between the picture and the strip.
    pub strip_gap_dip: f32,
}

/// The sound and caption widget declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn sound_captions_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        let declaration = crate::design_widgets::parse(
            SOUND_CAPTIONS_SOURCE,
            &WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| {
            panic!("{SOUND_CAPTIONS_WIDGET_FILE} is unreadable: {error}")
        });
        assert_eq!(
            declaration.id, SOUND_CAPTIONS_ID,
            "the declaration that was read is not the one this module names"
        );
        check_the_declaration(&declaration);
        declaration
    })
}

/// Check the declaration against what the window runs and what it draws.
///
/// The declaration is the design of record. A command it carries is a
/// command the window runs and a command the window runs is one it carries,
/// and the contract the surface exchanges is one the declaration names. The
/// check runs when the program reads the declaration, so a declaration that
/// has drifted is refused by the program that carries it rather than by a
/// test alone.
fn check_the_declaration(declaration: &Declaration) {
    let carried: Vec<&str> = declaration
        .nodes
        .iter()
        .filter_map(|node| node.text("command"))
        .collect();
    for (node, command) in SOUND_CAPTIONS_COMMANDS {
        assert!(
            carried.contains(&command),
            "{SOUND_CAPTIONS_WIDGET_FILE} does not carry the {command} command on {node}"
        );
    }
    for command in &carried {
        assert!(
            SOUND_CAPTIONS_COMMANDS
                .iter()
                .any(|(_, declared)| declared == command),
            "{SOUND_CAPTIONS_WIDGET_FILE} carries the {command} command and the window does not run it"
        );
    }
    let document: serde_json::Value =
        serde_json::from_str(SOUND_CAPTIONS_SOURCE).expect("the declaration is JSON");
    let contracts: Vec<&str> = document
        .get("data_contracts")
        .and_then(|contracts| contracts.as_array())
        .map(|contracts| {
            contracts
                .iter()
                .filter_map(|contract| contract.as_str())
                .collect()
        })
        .unwrap_or_default();
    assert!(
        contracts.contains(&SOUND_CAPTIONS_DATA_CONTRACT),
        "{SOUND_CAPTIONS_WIDGET_FILE} does not declare the {SOUND_CAPTIONS_DATA_CONTRACT} contract"
    );
}

/// The title the window shows for the surface, read from the declaration.
pub fn sound_captions_title() -> &'static str {
    sound_captions_declaration()
        .root()
        .text("title")
        .unwrap_or(SOUND_CAPTIONS_ID)
}

/// The geometry the sound strip is drawn with.
///
/// The numbers are the declaration's own, so the strip the window draws is
/// the strip the design states.
pub fn sound_geometry() -> SoundGeometry {
    let declaration = sound_captions_declaration();
    SoundGeometry {
        strip_height_dip: declaration
            .token(&format!("{SOUND_CAPTIONS_PANEL_ID}/sound_strip_height_dip"))
            .expect("the sound panel declares the height of the sound strip") as f32,
        strip_gap_dip: declaration
            .token(&format!("{SOUND_CAPTIONS_PANEL_ID}/sound_strip_gap_dip"))
            .expect("the sound panel declares the gap under the sound strip") as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dazzle_scaling_widgets::validate_widget;
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    /// The commands the declaration carries, as the node that declares it
    /// and the command name.
    fn declared_commands(declaration: &Declaration) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = declaration
            .nodes
            .iter()
            .filter_map(|node| {
                node.text("command")
                    .map(|command| (node.id.clone(), command.to_owned()))
            })
            .collect();
        out.sort();
        out
    }

    #[test]
    fn the_declaration_carries_the_digest_of_its_document() {
        let document: Value =
            serde_json::from_str(SOUND_CAPTIONS_SOURCE).expect("the declaration is JSON");
        let mut body = document.clone();
        body.as_object_mut()
            .expect("the declaration is an object")
            .remove("content_digest");
        let canonical = serde_json::to_string(&body).expect("the declaration is canonical");
        let mut digest = Sha256::new();
        digest.update(canonical.as_bytes());
        let computed = format!("sha256:{:x}", digest.finalize());
        assert_eq!(
            document["content_digest"], computed,
            "the declared digest is the digest of the document"
        );
    }

    #[test]
    fn the_declaration_is_read_through_the_parser() {
        let declaration = sound_captions_declaration();
        assert_eq!(declaration.id, SOUND_CAPTIONS_ID);
        assert_eq!(declaration.catalog, "slot_catalog.widget");
        assert_eq!(declaration.schema_version, 2);
        assert_eq!(sound_captions_title(), "Sound and Captions");
    }

    #[test]
    fn the_declared_commands_are_the_commands_the_window_runs() {
        let declared = declared_commands(sound_captions_declaration());
        let mut expected: Vec<_> = SOUND_CAPTIONS_COMMANDS.iter().map(|(id, command)| (id.to_string(), command.to_string())).collect();
        expected.sort();
        assert_eq!(declared, expected);
    }

    #[test]
    fn the_declaration_passes_the_strict_widget_contract() {
        let commands: Vec<&str> = SOUND_CAPTIONS_COMMANDS
            .iter()
            .map(|(_, command)| *command)
            .collect();
        let document: Value =
            serde_json::from_str(SOUND_CAPTIONS_SOURCE).expect("the declaration is JSON");
        validate_widget(
            &document,
            SOUND_CAPTIONS_ID,
            &commands,
            SOUND_CAPTIONS_DATA_CONTRACT,
        )
        .unwrap_or_else(|error| panic!("the sound and caption declaration: {error}"));
    }

    #[test]
    fn the_sound_strip_is_drawn_with_the_declared_geometry() {
        let geometry = sound_geometry();
        assert!(geometry.strip_height_dip > 0.0);
        assert!(geometry.strip_gap_dip >= 0.0);
    }

    #[test]
    fn the_declaration_reads_from_disk_as_it_is_written() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(SOUND_CAPTIONS_WIDGET_FILE);
        let written = std::fs::read_to_string(&path).expect("the declaration is on disk");
        assert_eq!(written, SOUND_CAPTIONS_SOURCE);
    }
}
