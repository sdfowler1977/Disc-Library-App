//! Keep scene tests independent of the host recording devices. Media layers
//! still supply their decoded audio to the mixer and the recording file.

use disc_library::settings_registry::{SettingValue, SettingsRegistry};
use std::path::Path;

pub fn scene_audio_only(dir: &Path) {
    let mut settings = SettingsRegistry::new();
    for key in [
        "audio.desktop_device_1",
        "audio.desktop_device_2",
        "audio.mic_device_1",
        "audio.mic_device_2",
        "audio.monitoring_device",
    ] {
        settings
            .set_user(key, SettingValue::Text("Disabled".into()))
            .unwrap();
    }
    settings.save_file(&dir.join("studio.json")).unwrap();
}
