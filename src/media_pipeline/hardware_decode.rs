//! The video decoder a stream is decoded with.
//!
//! The machine's hardware decoder is used when the Vulkan driver carries the
//! decode operation and the stream carries the parameter sets the driver
//! needs. When the driver, its queue or the stream falls short, the software
//! decoder stays in charge, so a stream always decodes and the hardware only
//! ever adds speed.

use super::h264::{BaselineH264Decoder, DecodedYuvFrame};
#[cfg(target_os = "linux")]
use super::h264::H264FieldOrder;

/// The decoder a stream is decoded with.
pub struct VideoDecoder {
    software: BaselineH264Decoder,
    #[cfg(target_os = "linux")]
    hardware: Option<disc_os_ffi::vulkan_video::VulkanVideoDecoder>,
    #[cfg(target_os = "linux")]
    parameter_sets: disc_os_ffi::vulkan_video::h264::H264ParameterSets,
    #[cfg(target_os = "linux")]
    hardware_reported: bool,
}

impl VideoDecoder {
    /// Open the decoder for a stream.
    ///
    /// The stream's configuration record carries the parameter sets the
    /// hardware decoder needs, so the record is read once here.
    pub fn from_avcc(config: &[u8]) -> Result<Self, String> {
        let software = BaselineH264Decoder::from_avcc(config)?;
        #[cfg(target_os = "linux")]
        let (hardware, parameter_sets) = {
            let parameter_sets = match configuration_parameter_sets(config) {
                Some(units) => {
                    let borrowed: Vec<&[u8]> = units.iter().map(|unit| unit.as_slice()).collect();
                    disc_os_ffi::vulkan_video::h264::parse_parameter_sets(&borrowed)
                        .unwrap_or_default()
                }
                None => disc_os_ffi::vulkan_video::h264::H264ParameterSets::default(),
            };
            // The hardware decoder returns the coded picture. The software
            // decoder returns the picture as it is shown, which is the coded
            // picture without its crop. The hardware path therefore carries
            // the streams whose picture is shown as it is coded, and the
            // software path carries the rest.
            let coded = parameter_sets.coded_size();
            let shown = (software.width() as u32, software.height() as u32);
            let hardware = match coded {
                Some(size) if size == shown => {
                    disc_os_ffi::vulkan_video::VulkanVideoDecoder::open(
                        disc_os_ffi::media_linux::VideoCodec::H264,
                        size.0,
                        size.1,
                        &parameter_sets,
                    )
                    .ok()
                }
                _ => None,
            };
            (hardware, parameter_sets)
        };
        Ok(Self {
            software,
            #[cfg(target_os = "linux")]
            hardware,
            #[cfg(target_os = "linux")]
            parameter_sets,
            #[cfg(target_os = "linux")]
            hardware_reported: false,
        })
    }

    /// Whether the machine's hardware decoder carries this stream.
    pub fn uses_hardware(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.hardware.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Decode one access unit into a picture.
    ///
    /// The hardware decoder takes the stream while it works. When it reports
    /// that it cannot, the software decoder takes the stream over for the rest
    /// of the run, so one broken frame never ends the run.
    #[cfg(target_os = "linux")]
    pub fn decode_avcc_sample(&mut self, sample: &[u8]) -> Result<DecodedYuvFrame, String> {
        if let Some(decoder) = self.hardware.as_mut() {
            match decoder.decode(sample, &self.parameter_sets) {
                Ok(picture) => {
                    self.hardware_reported = true;
                    return Ok(DecodedYuvFrame {
                        width: picture.width as usize,
                        height: picture.height as usize,
                        y: picture.y,
                        u: picture.u,
                        v: picture.v,
                        field_order: H264FieldOrder::Progressive,
                    });
                }
                Err(_) => {
                    // The hardware decoder cannot carry this stream, so the
                    // software decoder takes it over.
                    self.hardware = None;
                }
            }
        }
        self.software.decode_avcc_sample(sample)
    }

    /// Decode one access unit into a picture.
    #[cfg(not(target_os = "linux"))]
    pub fn decode_avcc_sample(&mut self, sample: &[u8]) -> Result<DecodedYuvFrame, String> {
        self.software.decode_avcc_sample(sample)
    }
}

/// Open the machine's hardware decoder for a small stream and report it.
///
/// The answer comes from the driver: the decoder is opened for a small test
/// stream and the driver either accepts the stream or refuses it.
pub fn open_probe() -> Result<String, String> {
    #[cfg(target_os = "linux")]
    {
        let record = configuration_record();
        let units =
            configuration_parameter_sets(&record).ok_or("The record carries no parameter sets")?;
        let borrowed: Vec<&[u8]> = units.iter().map(|unit| unit.as_slice()).collect();
        let sets = disc_os_ffi::vulkan_video::h264::parse_parameter_sets(&borrowed)?;
        let (width, height) = sets
            .coded_size()
            .ok_or("The stream carries no sequence parameter set")?;
        disc_os_ffi::vulkan_video::VulkanVideoDecoder::open(
            disc_os_ffi::media_linux::VideoCodec::H264,
            width,
            height,
            &sets,
        )?;
        Ok("Vulkan Video H.264".to_owned())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err("this platform carries no hardware video decoder".to_owned())
    }
}

/// The parameter sets an AVC configuration record carries.
///
/// The record holds the sequence parameter sets and the picture parameter
/// sets in their length prefixed form.
pub fn configuration_parameter_sets(config: &[u8]) -> Option<Vec<Vec<u8>>> {
    if config.len() < 7 || config[0] != 1 {
        return None;
    }
    let mut units = Vec::new();
    let mut at = 5usize;
    let sequence_sets = config[at] & 0x1F;
    at += 1;
    for _ in 0..sequence_sets {
        if at + 2 > config.len() {
            return None;
        }
        let length = u16::from_be_bytes([config[at], config[at + 1]]) as usize;
        at += 2;
        if at + length > config.len() {
            return None;
        }
        units.push(config[at..at + length].to_vec());
        at += length;
    }
    if at >= config.len() {
        return None;
    }
    let picture_sets = config[at] as usize;
    at += 1;
    for _ in 0..picture_sets {
        if at + 2 > config.len() {
            return None;
        }
        let length = u16::from_be_bytes([config[at], config[at + 1]]) as usize;
        at += 2;
        if at + length > config.len() {
            return None;
        }
        units.push(config[at..at + length].to_vec());
        at += length;
    }
    Some(units)
}

/// The configuration record of a stream, built from the parameter sets the
/// product's own builder writes.
#[cfg(target_os = "linux")]
fn configuration_record() -> Vec<u8> {
    let sps = disc_os_ffi::h264_annexb::build_vaapi_h264_sps_annex_b(320, 180, 25);
    let pps = disc_os_ffi::h264_annexb::build_vaapi_h264_pps_annex_b(26);
    let mut record = vec![1u8, 77, 0x40, 30, 0xFF, 0xE1];
    record.extend_from_slice(&((sps.len() - 4) as u16).to_be_bytes());
    record.extend_from_slice(&sps[4..]);
    record.push(1);
    record.extend_from_slice(&((pps.len() - 4) as u16).to_be_bytes());
    record.extend_from_slice(&pps[4..]);
    record
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_configuration_record_yields_the_parameter_sets() {
        // A configuration record with one sequence parameter set and one
        // picture parameter set, both two bytes long.
        let config = [
            1u8, 100, 0, 30, 0xFF, 0xE1, 0, 2, 0x67, 0x42, 1, 0, 2, 0x68, 0xCE,
        ];
        let units = configuration_parameter_sets(&config).expect("The record parses");
        assert_eq!(units.len(), 2);
        assert_eq!(units[0], vec![0x67, 0x42]);
        assert_eq!(units[1], vec![0x68, 0xCE]);
    }

    #[test]
    fn a_record_without_parameter_sets_is_reported_as_such() {
        assert!(configuration_parameter_sets(&[1, 100, 0, 30, 0xFF, 0xE0]).is_none());
        assert!(configuration_parameter_sets(&[]).is_none());
    }

    /// The configuration record of a stream, built from the parameter sets the
    /// product's own builder writes.
    pub fn configuration_record() -> Vec<u8> {
        let sps = disc_os_ffi::h264_annexb::build_vaapi_h264_sps_annex_b(640, 480, 25);
        let pps = disc_os_ffi::h264_annexb::build_vaapi_h264_pps_annex_b(26);
        let mut record = vec![1u8, 77, 0x40, 30, 0xFF, 0xE1];
        record.extend_from_slice(&((sps.len() - 4) as u16).to_be_bytes());
        record.extend_from_slice(&sps[4..]);
        record.push(1);
        record.extend_from_slice(&((pps.len() - 4) as u16).to_be_bytes());
        record.extend_from_slice(&pps[4..]);
        record
    }

    #[test]
    fn the_decoder_keeps_the_software_path_when_the_machine_has_no_hardware() {
        let decoder = VideoDecoder::from_avcc(&configuration_record())
            .expect("The decoder opens with the software path");
        // The machine reports whether its driver carries the decode
        // operation, and the decoder follows that report.
        #[cfg(target_os = "linux")]
        {
            let hardware_present = disc_os_ffi::vulkan_video::vulkan_video_support()
                .decode
                .contains(&disc_os_ffi::media_linux::VideoCodec::H264);
            if !hardware_present {
                assert!(!decoder.uses_hardware());
            }
        }
        #[cfg(not(target_os = "linux"))]
        assert!(!decoder.uses_hardware());
    }

    #[test]
    fn the_configuration_record_yields_the_parameter_sets_the_driver_needs() {
        let record = configuration_record();
        let units = configuration_parameter_sets(&record).expect("The record parses");
        let borrowed: Vec<&[u8]> = units.iter().map(|unit| unit.as_slice()).collect();
        let sets = disc_os_ffi::vulkan_video::h264::parse_parameter_sets(&borrowed)
            .expect("The parameter sets parse");
        assert_eq!(sets.sequence.len(), 1);
        assert_eq!(sets.picture.len(), 1);
        assert_eq!(
            sets.sequence(0).expect("The sequence set is found").profile_idc,
            77
        );
        assert_eq!(
            sets.sequence(0)
                .expect("The sequence set is found")
                .pic_width_in_mbs_minus1,
            39
        );
        assert_eq!(
            sets.picture(0).expect("The picture set is found").pic_parameter_set_id,
            0
        );
    }
}
