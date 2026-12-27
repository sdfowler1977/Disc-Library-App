//! CD-DA (Red Book audio CD) drive access: the table of contents, the raw
//! audio frames and the CD-TEXT pack area.
//!
//! Linux publishes three `cdrom` ioctls this crate uses: `CDROMREADTOCHDR`
//! for the track range, `CDROMREADTOCENTRY` for one track's Red Book
//! address, and `CDROMREADAUDIO` for the 2352-byte audio frames. The
//! CD-TEXT pack area is not part of the `cdrom` interface, so it is read
//! with the MMC `READ CD-TEXT` command through `SG_IO`; a drive that does
//! not answer it simply has no CD-TEXT.

use std::path::{Path, PathBuf};

/// The device file of a drive, on the platforms that open one.
#[cfg(target_os = "linux")]
use std::fs::File;

/// One CD-DA audio frame: 588 stereo 16-bit samples.
pub const CDDA_FRAME_BYTES: usize = 2352;

/// A Red Book address. The minute, second and frame are binary counts, not
/// BCD, exactly as the `cdrom` interface carries them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Msf {
    pub minute: u8,
    pub second: u8,
    pub frame: u8,
}

impl Msf {
    /// The address as a frame count from the start of the disc, with the
    /// two-second lead-in excluded the way Red Book does.
    pub fn lba(&self) -> u32 {
        self.frame_number().saturating_sub(LEAD_IN_FRAMES)
    }

    /// The frame count from the start of the disc, lead-in included. This is
    /// the address a raw frame read starts at.
    pub fn frame_number(&self) -> u32 {
        (self.minute as u32) * 60 * 75 + (self.second as u32) * 75 + self.frame as u32
    }
}

/// The two-second lead-in that Red Book places before track one.
pub const LEAD_IN_FRAMES: u32 = 150;

/// The control nibble's data-track bit. An audio CD's tracks are the ones
/// without it.
pub const CONTROL_DATA_TRACK: u8 = 0x04;

/// One track's place in the table of contents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackAddress {
    pub track: u8,
    pub address: Msf,
    pub control: u8,
}

impl TrackAddress {
    /// Whether the track holds audio rather than data.
    pub fn is_audio(&self) -> bool {
        self.control & CONTROL_DATA_TRACK == 0
    }
}

/// The first and last track numbers the disc carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TocHeader {
    pub first_track: u8,
    pub last_track: u8,
}

/// An optical drive holding a CD-DA.
pub struct CddaDrive {
    /// The open device, on the platforms that open one.
    #[cfg(target_os = "linux")]
    file: File,
    device: PathBuf,
}

impl CddaDrive {
    /// The device path this drive was opened from.
    pub fn device(&self) -> &Path {
        &self.device
    }
}

/// The optical drives the platform reports.
///
/// On Linux the kernel names every read-only optical device under
/// `/sys/class/block` with the device type 5, and the matching node in
/// `/dev` is the drive. On Windows the drive letters the platform reports
/// are the drives.
pub fn optical_drives() -> Vec<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let mut drives: Vec<PathBuf> = Vec::new();
        let Ok(entries) = std::fs::read_dir("/sys/class/block") else {
            return drives;
        };
        for entry in entries.flatten() {
            let is_rom = std::fs::read_to_string(entry.path().join("device/type"))
                .is_ok_and(|kind| kind.trim() == "5");
            if !is_rom {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let device = PathBuf::from("/dev").join(&name);
            if device.exists() && !drives.contains(&device) {
                drives.push(device);
            }
        }
        let cdrom = PathBuf::from("/dev/cdrom");
        if cdrom.exists() && !drives.contains(&cdrom) {
            drives.push(cdrom);
        }
        drives.sort();
        drives
    }
    #[cfg(windows)]
    {
        crate::drives::enumerate_optical_drives()
            .into_iter()
            .map(|drive| drive.root)
            .collect()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        Vec::new()
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::{CddaDrive, Msf, TocHeader, TrackAddress, CDDA_FRAME_BYTES};
    use std::io;
    use std::os::fd::AsRawFd;
    use std::path::Path;

    const CDROMREADTOCHDR: usize = 0x5305;
    const CDROMREADTOCENTRY: usize = 0x5306;
    const CDROMREADAUDIO: usize = 0x530e;
    const CDROM_MSF: u8 = 0x02;
    const CDROM_LBA: u8 = 0x01;

    // The MMC `READ CD-TEXT` command, and the `SG_IO` request that carries a
    // SCSI command to a device.
    const MMC_READ_CD_TEXT: u8 = 0xbe;
    const SG_IO: usize = 0x2285;
    const SG_DXFER_FROM_DEV: i32 = -3;
    const SG_INTERFACE_ID: i32 = b'S' as i32;
    const SG_SENSE_LEN: usize = 32;

    /// `O_NONBLOCK` without pulling in a C dependency.
    const O_NONBLOCK: i32 = 0o4000;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CdromMsf0 {
        minute: u8,
        second: u8,
        frame: u8,
    }

    #[repr(C)]
    union CdromAddr {
        msf: CdromMsf0,
        lba: i32,
    }

    #[repr(C)]
    struct CdromTocEntry {
        cdte_track: u8,
        cdte_adr_ctrl: u8,
        cdte_format: u8,
        cdte_addr: CdromAddr,
        cdte_datamode: u8,
    }

    #[repr(C)]
    struct CdromReadAudio {
        addr: CdromAddr,
        addr_format: u8,
        nframes: i32,
        buf: *mut u8,
    }

    /// The `sg_io_hdr` the `SG_IO` ioctl fills in. The layout is the one the
    /// kernel's SCSI generic layer uses.
    #[repr(C)]
    struct SgIoHdr {
        interface_id: i32,
        dxfer_direction: i32,
        cmd_len: u8,
        mx_sb_len: u8,
        iovec_count: u16,
        dxfer_len: u32,
        dxferp: *mut u8,
        cmdp: *mut u8,
        sbp: *mut u8,
        timeout: u32,
        flags: u32,
        pack_id: i32,
        usr_ptr: *mut std::ffi::c_void,
        status: u8,
        masked_status: u8,
        msg_status: u8,
        sb_len_wr: u8,
        host_status: u16,
        driver_status: u16,
        resid: i32,
        duration: u32,
        info: u32,
    }

    extern "C" {
        fn ioctl(fd: std::ffi::c_int, request: std::ffi::c_ulong, ...) -> std::ffi::c_int;
    }

    /// Turn a frame count back into a Red Book address.
    fn frames_to_msf(frames: u32) -> Msf {
        let total = frames + super::LEAD_IN_FRAMES;
        Msf {
            minute: (total / (60 * 75)) as u8,
            second: ((total / 75) % 60) as u8,
            frame: (total % 75) as u8,
        }
    }

    impl CddaDrive {
        /// Open an optical drive for reading. The device is opened read-only
        /// and without blocking on a tray that is open or empty.
        pub fn open(device: &Path) -> io::Result<Self> {
            use std::os::unix::fs::OpenOptionsExt;
            let file = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(O_NONBLOCK)
                .open(device)?;
            Ok(Self {
                file,
                device: device.to_path_buf(),
            })
        }

        /// The first and last track numbers the disc carries.
        pub fn toc_header(&self) -> io::Result<TocHeader> {
            let mut header = [0u8; 2];
            // SAFETY: `header` is a live two-byte `cdrom_tochdr`, which is
            // exactly what CDROMREADTOCHDR fills in.
            let rc = unsafe {
                ioctl(
                    self.file.as_raw_fd(),
                    CDROMREADTOCHDR as std::ffi::c_ulong,
                    header.as_mut_ptr(),
                )
            };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(TocHeader {
                first_track: header[0],
                last_track: header[1],
            })
        }

        /// One track's Red Book address and control nibble.
        pub fn track_address(&self, track: u8) -> io::Result<TrackAddress> {
            let mut entry = CdromTocEntry {
                cdte_track: track,
                cdte_adr_ctrl: 0,
                cdte_format: 0,
                cdte_addr: CdromAddr { lba: 0 },
                cdte_datamode: 0,
            };
            // SAFETY: `entry` is a live `cdrom_tocentry`, the structure
            // CDROMREADTOCENTRY fills in; the address union is read as the
            // address type the entry declares.
            let rc = unsafe {
                ioctl(
                    self.file.as_raw_fd(),
                    CDROMREADTOCENTRY as std::ffi::c_ulong,
                    &mut entry as *mut CdromTocEntry,
                )
            };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            let address_type = entry.cdte_adr_ctrl & 0x0f;
            let control = (entry.cdte_adr_ctrl >> 4) & 0x0f;
            let address = if address_type == CDROM_LBA {
                // SAFETY: the entry declared the LBA form of the address
                // union, so the integer arm is the live one.
                let lba = unsafe { entry.cdte_addr.lba };
                frames_to_msf(lba.max(0) as u32)
            } else {
                // SAFETY: the entry declared the MSF form of the address
                // union, so the three bytes are the live arm.
                let msf = unsafe { entry.cdte_addr.msf };
                Msf {
                    minute: msf.minute,
                    second: msf.second,
                    frame: msf.frame,
                }
            };
            Ok(TrackAddress {
                track: entry.cdte_track,
                address,
                control,
            })
        }

        /// Read raw 2352-byte audio frames starting at `address`.
        ///
        /// The buffer must hold `frames` frames; the number of bytes the
        /// drive delivered is returned.
        pub fn read_audio(
            &self,
            address: Msf,
            frames: u32,
            buf: &mut [u8],
        ) -> io::Result<usize> {
            let wanted = frames as usize * CDDA_FRAME_BYTES;
            if buf.len() < wanted {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "the frame buffer holds {} bytes but {frames} CD-DA frames need {wanted}",
                        buf.len()
                    ),
                ));
            }
            let mut request = CdromReadAudio {
                addr: CdromAddr {
                    msf: CdromMsf0 {
                        minute: address.minute,
                        second: address.second,
                        frame: address.frame,
                    },
                },
                addr_format: CDROM_MSF,
                nframes: frames as i32,
                buf: buf.as_mut_ptr(),
            };
            // SAFETY: `request` is a live `cdrom_read_audio` whose buffer
            // pointer names `frames * 2352` writable bytes inside `buf`.
            let rc = unsafe {
                ioctl(
                    self.file.as_raw_fd(),
                    CDROMREADAUDIO as std::ffi::c_ulong,
                    &mut request as *mut CdromReadAudio,
                )
            };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(wanted)
        }

        /// The drive's CD-TEXT pack area, as the raw bytes the MMC
        /// `READ CD-TEXT` command returned.
        ///
        /// A drive that carries no CD-TEXT, or that refuses the command,
        /// reports the refusal as an error the caller can present.
        pub fn read_cd_text(&self) -> io::Result<Vec<u8>> {
            // The MMC command is ten bytes: the opcode, the pack-type bit
            // that asks for every pack type, and the reserved fields.
            let mut cdb = [0u8; 10];
            cdb[0] = MMC_READ_CD_TEXT;
            cdb[1] = 0x00;
            let mut buffer = vec![0u8; 64 * 1024];
            let mut sense = [0u8; SG_SENSE_LEN];
            let mut header = SgIoHdr {
                interface_id: SG_INTERFACE_ID,
                dxfer_direction: SG_DXFER_FROM_DEV,
                cmd_len: cdb.len() as u8,
                mx_sb_len: SG_SENSE_LEN as u8,
                iovec_count: 0,
                dxfer_len: buffer.len() as u32,
                dxferp: buffer.as_mut_ptr(),
                cmdp: cdb.as_mut_ptr(),
                sbp: sense.as_mut_ptr(),
                timeout: 10_000,
                flags: 0,
                pack_id: 0,
                usr_ptr: std::ptr::null_mut(),
                status: 0,
                masked_status: 0,
                msg_status: 0,
                sb_len_wr: 0,
                host_status: 0,
                driver_status: 0,
                resid: 0,
                duration: 0,
                info: 0,
            };
            // SAFETY: `header` is a live `sg_io_hdr` whose command, data and
            // sense pointers name live writable buffers of the declared
            // lengths.
            let rc = unsafe {
                ioctl(
                    self.file.as_raw_fd(),
                    SG_IO as std::ffi::c_ulong,
                    &mut header as *mut SgIoHdr,
                )
            };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            if header.status != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("the drive refused READ CD-TEXT (status {})", header.status),
                ));
            }
            let received = buffer.len().saturating_sub(header.resid.max(0) as usize);
            buffer.truncate(received);
            Ok(buffer)
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::{CddaDrive, Msf, TocHeader, TrackAddress};
    use std::io;
    use std::path::Path;

    impl CddaDrive {
        pub fn open(device: &Path) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "this platform has no CD-DA drive interface, so {} cannot be read",
                    device.display()
                ),
            ))
        }

        pub fn toc_header(&self) -> io::Result<TocHeader> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this platform has no CD-DA drive interface",
            ))
        }

        pub fn track_address(&self, _track: u8) -> io::Result<TrackAddress> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this platform has no CD-DA drive interface",
            ))
        }

        pub fn read_audio(&self, _address: Msf, _frames: u32, _buf: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this platform has no CD-DA drive interface",
            ))
        }

        pub fn read_cd_text(&self) -> io::Result<Vec<u8>> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this platform has no CD-DA drive interface",
            ))
        }
    }
}
