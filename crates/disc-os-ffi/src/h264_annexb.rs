//! Pure-Rust H.264 Annex-B → ISO/IEC 14496-15 AVCC (`avcC` + length-prefixed
//! NALUs) packer shared by Windows Media Foundation hardware MFT and Linux
//! NVENC live stream encoders.

/// One encoded H.264 access unit formatted for RTMP/FLV, SRT, WHIP, and Replay Buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedH264Frame {
    /// Four-byte big-endian length-prefixed NAL units (slices/SEI; SPS/PPS/AUD excluded).
    pub avcc_sample: Vec<u8>,
    /// True when the access unit contains an IDR slice (NALU type 5).
    pub keyframe: bool,
    /// Updated ISO/IEC 14496-15 `AVCDecoderConfigurationRecord` whenever SPS/PPS
    /// are available (emitted on every keyframe so late-joining receivers lock cleanly).
    pub avcc_record: Option<Vec<u8>>,
}

/// Stateful H.264 Annex-B splitter that caches the active SPS/PPS and packages
/// hardware-encoder output into AVCC samples + `avcC` configuration records.
#[derive(Clone, Debug, Default)]
pub struct H264AnnexBPacker {
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
}

impl H264AnnexBPacker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the current ISO/IEC 14496-15 `AVCDecoderConfigurationRecord`, if
    /// both SPS and PPS have been observed.
    pub fn avcc_record(&self) -> Option<Vec<u8>> {
        let sps = self.sps.as_deref()?;
        let pps = self.pps.as_deref()?;
        if sps.len() < 4 || pps.is_empty() || sps.len() > u16::MAX as usize || pps.len() > u16::MAX as usize {
            return None;
        }
        let mut out = Vec::with_capacity(11 + sps.len() + pps.len());
        out.push(0x01); // configurationVersion
        out.push(sps[1]); // AVCProfileIndication
        out.push(sps[2]); // profile_compatibility
        out.push(sps[3]); // AVCLevelIndication
        out.push(0xFF); // 6 bits reserved (1s) + lengthSizeMinusOne (3 => 4-byte NALU lengths)
        out.push(0xE1); // 3 bits reserved (1s) + numOfSequenceParameterSets (1)
        out.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        out.extend_from_slice(sps);
        out.push(0x01); // numOfPictureParameterSets (1)
        out.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        out.extend_from_slice(pps);
        Some(out)
    }

    /// Parse one Annex-B access unit produced by a hardware encoder and package
    /// it into an [`EncodedH264Frame`]. Returns `None` if the buffer contained
    /// only parameter sets or padding with no coded slice NAL units.
    pub fn pack_annex_b(&mut self, annex_b: &[u8]) -> Option<EncodedH264Frame> {
        let mut avcc_sample = Vec::with_capacity(annex_b.len() + 16);
        let mut keyframe = false;
        let mut has_vcl = false;
        let mut updated_ps = false;

        for nalu in split_annex_b_nalus(annex_b) {
            if nalu.is_empty() {
                continue;
            }
            let nalu_type = nalu[0] & 0x1F;
            match nalu_type {
                7 => {
                    if self.sps.as_deref() != Some(nalu) {
                        self.sps = Some(nalu.to_vec());
                        updated_ps = true;
                    }
                }
                8 => {
                    if self.pps.as_deref() != Some(nalu) {
                        self.pps = Some(nalu.to_vec());
                        updated_ps = true;
                    }
                }
                9 | 12 => {
                    // Omit Access Unit Delimiter & Filler Data from AVCC payload.
                }
                5 => {
                    keyframe = true;
                    has_vcl = true;
                    push_avcc_nalu(&mut avcc_sample, nalu);
                }
                1..=4 => {
                    has_vcl = true;
                    push_avcc_nalu(&mut avcc_sample, nalu);
                }
                _ => {
                    // Keep SEI (6) and any supplemental units intact.
                    push_avcc_nalu(&mut avcc_sample, nalu);
                }
            }
        }

        if !has_vcl || avcc_sample.is_empty() {
            return None;
        }
        let avcc_record = if keyframe || updated_ps {
            self.avcc_record()
        } else {
            None
        };
        Some(EncodedH264Frame {
            avcc_sample,
            keyframe,
            avcc_record,
        })
    }
}

fn push_avcc_nalu(out: &mut Vec<u8>, nalu: &[u8]) {
    if let Ok(len) = u32::try_from(nalu.len()) {
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(nalu);
    }
}

/// Split an Annex-B byte stream (`00 00 01` or `00 00 00 01` start codes) into
/// individual raw NAL unit slices without copying.
pub fn split_annex_b_nalus(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push((i, i + 3));
                i += 3;
                continue;
            } else if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push((i, i + 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    let mut nalus = Vec::with_capacity(starts.len());
    for (idx, &(_, payload_start)) in starts.iter().enumerate() {
        let end = starts.get(idx + 1).map_or(data.len(), |&(sc_start, _)| sc_start);
        if payload_start < end {
            // Trim trailing zero padding bytes before the next start code.
            let mut trimmed_end = end;
            while trimmed_end > payload_start && data[trimmed_end - 1] == 0 {
                trimmed_end -= 1;
            }
            if trimmed_end > payload_start {
                nalus.push(&data[payload_start..trimmed_end]);
            }
        }
    }
    nalus
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_annex_b_sps_pps_and_idr_into_valid_avcc_and_sample() {
        let mut bitstream = Vec::new();
        // 4-byte start code + AUD (omitted)
        bitstream.extend_from_slice(&[0, 0, 0, 1, 0x09, 0x10]);
        // 4-byte start code + SPS (Main profile 77, compat 0x40, level 31)
        bitstream.extend_from_slice(&[0, 0, 0, 1, 0x67, 0x4D, 0x40, 0x1F, 0xAA, 0xBB]);
        // 3-byte start code + PPS
        bitstream.extend_from_slice(&[0, 0, 1, 0x68, 0xEE, 0x3C, 0x80]);
        // 4-byte start code + IDR slice
        bitstream.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84, 0x21]);

        let mut packer = H264AnnexBPacker::new();
        let frame = packer.pack_annex_b(&bitstream).unwrap();
        assert!(frame.keyframe);
        let avcc = frame.avcc_record.expect("avcC must be emitted on IDR");
        assert_eq!(&avcc[0..6], &[0x01, 0x4D, 0x40, 0x1F, 0xFF, 0xE1]);
        assert_eq!(frame.avcc_sample, vec![0, 0, 0, 4, 0x65, 0x88, 0x84, 0x21]);

        // Subsequent P-frame reuses cached SPS/PPS and emits no redundant avcC.
        let p_frame = packer
            .pack_annex_b(&[0, 0, 0, 1, 0x41, 0x9A, 0x01])
            .unwrap();
        assert!(!p_frame.keyframe);
        assert!(p_frame.avcc_record.is_none());
        assert_eq!(p_frame.avcc_sample, vec![0, 0, 0, 3, 0x41, 0x9A, 0x01]);
    }
}
