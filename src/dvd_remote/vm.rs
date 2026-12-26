//! Product-owned DVD-Video VM + PCI menu button engine and Blu-ray HDMV
//! `MovieObject.bdmv` command interpreter.

use std::fmt;

/// Hard bound on VM instruction execution to stop runaway menu loops.
pub(crate) const VM_STEP_BUDGET: usize = 65_536;

/// Directional navigation input on an interactive disc menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MenuDirection {
    Up,
    Down,
    Left,
    Right,
}

/// Active disc menu domain, aligned with DVD-Video VMGM/VTSM and Blu-ray HDMV menus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MenuDomain {
    None,
    TitleMenu,
    RootMenu,
    ChapterMenu,
    AudioMenu,
    SubtitleMenu,
    AngleMenu,
    PopupMenu,
}

impl MenuDomain {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            MenuDomain::None => "none",
            MenuDomain::TitleMenu => "title_menu",
            MenuDomain::RootMenu => "root_menu",
            MenuDomain::ChapterMenu => "chapter_menu",
            MenuDomain::AudioMenu => "audio_menu",
            MenuDomain::SubtitleMenu => "subtitle_menu",
            MenuDomain::AngleMenu => "angle_menu",
            MenuDomain::PopupMenu => "popup_menu",
        }
    }

    pub(crate) fn from_str(raw: &str) -> Self {
        match raw {
            "title_menu" => MenuDomain::TitleMenu,
            "root_menu" => MenuDomain::RootMenu,
            "chapter_menu" => MenuDomain::ChapterMenu,
            "audio_menu" => MenuDomain::AudioMenu,
            "subtitle_menu" => MenuDomain::SubtitleMenu,
            "angle_menu" => MenuDomain::AngleMenu,
            "popup_menu" => MenuDomain::PopupMenu,
            _ => MenuDomain::None,
        }
    }

    pub(crate) fn is_open(self) -> bool {
        !matches!(self, MenuDomain::None)
    }
}

/// One authored DVD PCI menu button parsed from a navigation pack (`0x00 0x00 0x01 0xBF`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PciButton {
    /// 1-based button number.
    pub(crate) number: u8,
    /// Color/alpha highlight group (1..=3).
    pub(crate) color_table: u8,
    /// Bounding rectangle `(x0, x1, y0, y1)` in video coordinates.
    pub(crate) rect: (usize, usize, usize, usize),
    /// 1-based directional neighbor indices (0 means none authored).
    pub(crate) up: u8,
    pub(crate) down: u8,
    pub(crate) left: u8,
    pub(crate) right: u8,
    /// Raw 8-byte DVD VM command executed when the button is activated.
    pub(crate) command: [u8; 8],
}

/// Highlight button color/opacity pair from PCI HLI (`selected` and `activated` 4-byte records).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PciHighlightGroup {
    pub(crate) selected: [u8; 4],
    pub(crate) activated: [u8; 4],
}

/// Parsed DVD PCI menu button table from a menu VOB (`VIDEO_TS.VOB` or `VTS_XX_0.VOB`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PciMenu {
    pub(crate) buttons: Vec<PciButton>,
    pub(crate) groups: [PciHighlightGroup; 3],
}

impl PciMenu {
    /// Locate the first active PCI navigation pack in menu VOB bytes and decode its button table.
    pub(crate) fn parse(vob: &[u8]) -> Option<Self> {
        for sector in vob.chunks_exact(2048) {
            let mut at = 0usize;
            while at + 7 < sector.len() {
                if sector[at..at + 4] == [0x00, 0x00, 0x01, 0xBF] {
                    let len = u16::from_be_bytes([sector[at + 4], sector[at + 5]]) as usize;
                    let end = at.saturating_add(6).saturating_add(len);
                    if end > sector.len() || len < 0x317 {
                        at += 4;
                        continue;
                    }
                    if sector[at + 6] == 0x00 {
                        let pkt = &sector[at + 7..end];
                        let hli_status = u16::from_be_bytes([pkt[0x60], pkt[0x61]]) & 0x03;
                        let count = usize::from(pkt[0x71]).min(36);
                        if hli_status != 0 && count > 0 && 0x8E + count * 18 <= pkt.len() {
                            let mut groups = [PciHighlightGroup {
                                selected: [0; 4],
                                activated: [0; 4],
                            }; 3];
                            for (g, slot) in groups.iter_mut().enumerate() {
                                let base = 0x76 + g * 8;
                                slot.selected.copy_from_slice(&pkt[base..base + 4]);
                                slot.activated.copy_from_slice(&pkt[base + 4..base + 8]);
                            }
                            let mut buttons = Vec::with_capacity(count);
                            for idx in 0..count {
                                let entry = &pkt[0x8E + idx * 18..0x8E + (idx + 1) * 18];
                                let color_table = entry[0] >> 6;
                                let x0 = (usize::from(entry[0] & 0x3F) << 4)
                                    | usize::from(entry[1] >> 4);
                                let x1 =
                                    (usize::from(entry[1] & 0x03) << 8) | usize::from(entry[2]);
                                let y0 = (usize::from(entry[3] & 0x3F) << 4)
                                    | usize::from(entry[4] >> 4);
                                let y1 =
                                    (usize::from(entry[4] & 0x03) << 8) | usize::from(entry[5]);
                                let up = entry[6] & 0x3F;
                                let down = entry[7] & 0x3F;
                                let left = entry[8] & 0x3F;
                                let right = entry[9] & 0x3F;
                                let mut command = [0u8; 8];
                                command.copy_from_slice(&entry[10..18]);
                                buttons.push(PciButton {
                                    number: (idx + 1) as u8,
                                    color_table,
                                    rect: (x0, x1, y0, y1),
                                    up,
                                    down,
                                    left,
                                    right,
                                    command,
                                });
                            }
                            return Some(PciMenu { buttons, groups });
                        }
                    }
                    at = end;
                } else {
                    at += 1;
                }
            }
        }
        None
    }

    pub(crate) fn button(&self, number: usize) -> Option<&PciButton> {
        number
            .checked_sub(1)
            .and_then(|idx| self.buttons.get(idx))
    }

    pub(crate) fn navigate(&self, current: usize, dir: MenuDirection) -> usize {
        let count = self.buttons.len();
        if count == 0 {
            return 0;
        }
        let cur_idx = current.saturating_sub(1).min(count - 1);
        let btn = &self.buttons[cur_idx];
        let target = match dir {
            MenuDirection::Up => btn.up,
            MenuDirection::Down => btn.down,
            MenuDirection::Left => btn.left,
            MenuDirection::Right => btn.right,
        } as usize;
        if target >= 1 && target <= count {
            return target;
        }
        match dir {
            MenuDirection::Up | MenuDirection::Left => {
                if cur_idx == 0 {
                    count
                } else {
                    cur_idx
                }
            }
            MenuDirection::Down | MenuDirection::Right => (cur_idx + 1) % count + 1,
        }
    }

    pub(crate) fn highlight_words(&self, button: &PciButton, activated: bool) -> Option<[u8; 4]> {
        let idx = usize::from(button.color_table).checked_sub(1)?;
        let group = self.groups.get(idx)?;
        Some(if activated {
            group.activated
        } else {
            group.selected
        })
    }
}

/// Effect produced by executing one or more DVD/Blu-ray VM commands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum VmEffect {
    None,
    JumpTitle {
        title: u32,
        chapter: Option<u32>,
    },
    JumpChapter(u32),
    JumpCell(u32),
    JumpMenu(MenuDomain),
    ResumeTitle,
    SetStreams {
        audio: Option<u32>,
        subtitle: Option<u32>,
        angle: Option<u32>,
    },
    HighlightButton(usize),
}

impl fmt::Display for VmEffect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VmEffect::None => write!(f, "nop"),
            VmEffect::JumpTitle {
                title,
                chapter: Some(ch),
            } => write!(f, "jump_title({title}, chapter={ch})"),
            VmEffect::JumpTitle {
                title,
                chapter: None,
            } => write!(f, "jump_title({title})"),
            VmEffect::JumpChapter(ch) => write!(f, "jump_chapter({ch})"),
            VmEffect::JumpCell(cell) => write!(f, "link_cell({cell})"),
            VmEffect::JumpMenu(domain) => write!(f, "jump_menu({})", domain.as_str()),
            VmEffect::ResumeTitle => write!(f, "resume"),
            VmEffect::SetStreams {
                audio,
                subtitle,
                angle,
            } => write!(
                f,
                "set_streams(audio={audio:?}, subtitle={subtitle:?}, angle={angle:?})"
            ),
            VmEffect::HighlightButton(btn) => write!(f, "highlight_button({btn})"),
        }
    }
}

/// Live DVD-Video virtual machine register bank and execution history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DvdVm {
    pub(crate) gprm: [u16; 16],
    pub(crate) sprm: [u16; 24],
    pub(crate) commands_executed: u64,
    pub(crate) last_command: Option<String>,
}

impl Default for DvdVm {
    fn default() -> Self {
        let mut sprm = [0u16; 24];
        sprm[3] = 1; // SPRM 3: active angle (1-based)
        sprm[4] = 1; // SPRM 4: active title in volume
        sprm[5] = 1; // SPRM 5: active title in VTS
        sprm[7] = 1; // SPRM 7: active part-of-title (chapter)
        sprm[8] = 1024; // SPRM 8: highlighted button (button * 1024)
        Self {
            gprm: [0u16; 16],
            sprm,
            commands_executed: 0,
            last_command: None,
        }
    }
}

impl DvdVm {
    pub(crate) fn sync_sprms(
        &mut self,
        title: u32,
        chapter: u32,
        angle: u32,
        audio: u32,
        subtitle: u32,
        highlighted_button: usize,
    ) {
        self.sprm[1] = audio.saturating_sub(1) as u16;
        self.sprm[2] = if subtitle == 0 {
            0
        } else {
            0x40 | (subtitle.saturating_sub(1) as u16 & 0x1F)
        };
        self.sprm[3] = angle.max(1) as u16;
        self.sprm[4] = title.max(1) as u16;
        self.sprm[5] = title.max(1) as u16;
        self.sprm[7] = chapter.max(1) as u16;
        self.sprm[8] = ((highlighted_button.max(1) as u16).min(36)) * 1024;
    }

    /// Inspect a button command without mutating registers to preview its target title/chapter.
    pub(crate) fn preview_target(cmd: &[u8; 8]) -> Option<(u32, Option<u32>)> {
        let mut scratch = DvdVm::default();
        match scratch.execute(&[*cmd]).ok()? {
            VmEffect::JumpTitle { title, chapter } => Some((title, chapter)),
            _ => None,
        }
    }

    /// Execute an ordered table of 8-byte DVD VM commands within `VM_STEP_BUDGET`.
    pub(crate) fn execute(&mut self, commands: &[[u8; 8]]) -> Result<VmEffect, String> {
        let mut ip = 0usize;
        let mut steps = 0usize;
        let mut effect = VmEffect::None;

        while ip < commands.len() {
            steps += 1;
            if steps > VM_STEP_BUDGET {
                return Err("DVD VM step budget exceeded".into());
            }
            let cmd = commands[ip];
            ip += 1;
            self.commands_executed = self.commands_executed.saturating_add(1);

            let op = cmd[0];
            // Standard DVD-Video Annex J instruction classes.
            let class = op >> 5;
            if class == 0 && op == 0x00 && cmd == [0; 8] {
                self.last_command = Some("NOP".into());
                continue;
            }

            // Repo `dvd_nav` direct opcodes (0x01..0x10).
            match op {
                0x01 => {
                    let cell = u32::from(cmd[1].max(1));
                    self.last_command = Some(format!("LINK_CN({cell})"));
                    return Ok(VmEffect::JumpCell(cell));
                }
                0x02 => {
                    let title = u32::from(cmd[1].max(1));
                    self.last_command = Some(format!("JUMP_TITLE({title})"));
                    return Ok(VmEffect::JumpTitle {
                        title,
                        chapter: None,
                    });
                }
                0x03 => {
                    let domain = if cmd[1] == 0 {
                        MenuDomain::TitleMenu
                    } else {
                        MenuDomain::RootMenu
                    };
                    self.last_command = Some(format!("JUMP_MENU({})", domain.as_str()));
                    return Ok(VmEffect::JumpMenu(domain));
                }
                0x04 => {
                    let title = u32::from(cmd[1].max(1));
                    let ch = u32::from(cmd[2].max(1));
                    self.last_command = Some(format!("JUMP_TITLE_PTT({title},{ch})"));
                    return Ok(VmEffect::JumpTitle {
                        title,
                        chapter: Some(ch),
                    });
                }
                0x10 => {
                    let reg = usize::from(cmd[1]);
                    if reg < 16 {
                        self.gprm[reg] = u16::from(cmd[2]);
                        self.last_command = Some(format!("SET_GPRM(r{reg}={})", cmd[2]));
                    }
                    continue;
                }
                _ => {}
            }

            // Standard DVD-Video conditional guard check (bits 6..4 on class 1/2/3/5/7).
            if matches!(op & 0x8F, 0x00 | 0x01 | 0x06) && matches!(class, 1 | 2 | 3) {
                let cmp = (cmd[1] >> 4) & 0x07;
                if cmp != 0 && !self.eval_condition(cmp, cmd) {
                    self.last_command = Some("COND_FALSE".into());
                    continue;
                }
            }

            match op {
                // Jump / Call family (DVD-Video 0x30 ..)
                0x30 => {
                    let sub = cmd[1] & 0x0F;
                    match sub {
                        0x02 => {
                            let title = u32::from(cmd[5].max(1));
                            self.last_command = Some(format!("JumpTT({title})"));
                            return Ok(VmEffect::JumpTitle {
                                title,
                                chapter: None,
                            });
                        }
                        0x03 => {
                            let title = u32::from(cmd[5].max(1));
                            self.last_command = Some(format!("JumpVTS_TT({title})"));
                            return Ok(VmEffect::JumpTitle {
                                title,
                                chapter: None,
                            });
                        }
                        0x05 => {
                            let title = u32::from(cmd[5].max(1));
                            let ch = u32::from(u16::from_be_bytes([cmd[2], cmd[3]]).max(1));
                            self.last_command = Some(format!("JumpVTS_PTT({title},{ch})"));
                            return Ok(VmEffect::JumpTitle {
                                title,
                                chapter: Some(ch),
                            });
                        }
                        0x06 | 0x08 => {
                            let domain = decode_menu_id(cmd[5] & 0x0F);
                            let mnem = if sub == 0x06 { "JumpSS" } else { "CallSS" };
                            self.last_command = Some(format!("{mnem}({})", domain.as_str()));
                            return Ok(VmEffect::JumpMenu(domain));
                        }
                        _ => {
                            self.last_command = Some(format!("JUMP_0x30_{sub:02X}"));
                        }
                    }
                }
                // Link family (DVD-Video 0x20 ..)
                0x20 => {
                    let sub = cmd[1] & 0x0F;
                    match sub {
                        0x01 => {
                            let link = cmd[7] & 0x1F;
                            if link == 0x10 {
                                self.last_command = Some("RSM".into());
                                return Ok(VmEffect::ResumeTitle);
                            }
                            self.last_command = Some(format!("LinkSub({link})"));
                        }
                        0x05 => {
                            let ptt =
                                u32::from((u16::from_be_bytes([cmd[6], cmd[7]]) & 0x03FF).max(1));
                            self.last_command = Some(format!("LinkPTTN({ptt})"));
                            return Ok(VmEffect::JumpChapter(ptt));
                        }
                        0x07 => {
                            let cell = u32::from(cmd[7].max(1));
                            self.last_command = Some(format!("LinkCN({cell})"));
                            return Ok(VmEffect::JumpCell(cell));
                        }
                        _ => {
                            self.last_command = Some(format!("LINK_0x20_{sub:02X}"));
                        }
                    }
                }
                // SetSTN (0x51): select audio / subpicture / angle streams.
                0x51 => {
                    let audio = ((cmd[3] & 0x80) != 0).then(|| u32::from(cmd[3] & 0x07) + 1);
                    let subtitle = if (cmd[4] & 0x80) != 0 {
                        if (cmd[4] & 0x40) != 0 {
                            Some(u32::from(cmd[4] & 0x1F) + 1)
                        } else {
                            Some(0)
                        }
                    } else {
                        None
                    };
                    let angle =
                        ((cmd[5] & 0x80) != 0).then(|| u32::from((cmd[5] & 0x0F).max(1)));
                    self.last_command =
                        Some(format!("SetSTN(a={audio:?},s={subtitle:?},ang={angle:?})"));
                    effect = VmEffect::SetStreams {
                        audio,
                        subtitle,
                        angle,
                    };
                }
                // SetHL_BTN (0x56): highlight menu button.
                0x56 => {
                    let raw = u16::from_be_bytes([cmd[4], cmd[5]]);
                    let btn = usize::from((raw >> 10).max(1));
                    self.sprm[8] = (btn as u16) * 1024;
                    self.last_command = Some(format!("SetHL_BTN({btn})"));
                    effect = VmEffect::HighlightButton(btn);
                }
                // SetGPRM immediate (0x71).
                0x71 => {
                    let reg = usize::from(cmd[3] & 0x0F);
                    let imm = u16::from_be_bytes([cmd[4], cmd[5]]);
                    self.gprm[reg] = imm;
                    self.last_command = Some(format!("SetGPRM(r{reg}={imm})"));
                }
                // GoTo line (0x00 with cmd[1] == 0x01)
                0x00 if cmd[1] == 0x01 => {
                    let line = usize::from(cmd[7]).saturating_sub(1);
                    self.last_command = Some(format!("GoTo({})", line + 1));
                    if line < commands.len() {
                        ip = line;
                    }
                }
                _ => {
                    self.last_command = Some(format!("OP_{op:02X}"));
                }
            }
        }

        Ok(effect)
    }

    fn eval_condition(&self, cmp: u8, cmd: [u8; 8]) -> bool {
        let reg = usize::from(cmd[3] & 0x0F);
        let lhs = self.gprm[reg];
        let rhs = u16::from_be_bytes([cmd[4], cmd[5]]);
        match cmp {
            1 => (lhs & rhs) != 0,
            2 => lhs == rhs,
            3 => lhs != rhs,
            4 => lhs >= rhs,
            5 => lhs > rhs,
            6 => lhs <= rhs,
            7 => lhs < rhs,
            _ => true,
        }
    }
}

fn decode_menu_id(id: u8) -> MenuDomain {
    match id {
        0 | 2 => MenuDomain::TitleMenu,
        3 => MenuDomain::RootMenu,
        4 => MenuDomain::SubtitleMenu,
        5 => MenuDomain::AudioMenu,
        6 => MenuDomain::AngleMenu,
        7 => MenuDomain::ChapterMenu,
        _ => MenuDomain::RootMenu,
    }
}

// ---------------------------------------------------------------------------
// Blu-ray MovieObject.bdmv (`MOBJ`) parser and HDMV navigation executor
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HdmvCommand {
    pub(crate) opcode: u32,
    pub(crate) dst: u32,
    pub(crate) src: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MovieObject {
    pub(crate) resume_intention: bool,
    pub(crate) menu_call_masked: bool,
    pub(crate) title_search_masked: bool,
    pub(crate) commands: Vec<HdmvCommand>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlurayMovieObjects {
    pub(crate) objects: Vec<MovieObject>,
}

impl BlurayMovieObjects {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 40 || &bytes[0..4] != b"MOBJ" {
            return Err("invalid MovieObject.bdmv header".into());
        }
        let mut pos = 40usize;
        if pos + 10 > bytes.len() {
            return Ok(Self::default());
        }
        let _section_len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 8; // skip section_len (4) + reserved (4)
        let num_objects = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2;
        let mut objects = Vec::with_capacity(num_objects.min(256));
        for _ in 0..num_objects.min(256) {
            if pos + 4 > bytes.len() {
                break;
            }
            let flags = bytes[pos];
            let resume_intention = (flags & 0x80) != 0;
            let menu_call_masked = (flags & 0x40) != 0;
            let title_search_masked = (flags & 0x20) != 0;
            let num_cmds = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
            pos += 4;
            let mut commands = Vec::with_capacity(num_cmds.min(512));
            for _ in 0..num_cmds.min(512) {
                if pos + 12 > bytes.len() {
                    break;
                }
                let opcode = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap());
                let dst = u32::from_be_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
                let src = u32::from_be_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
                pos += 12;
                commands.push(HdmvCommand { opcode, dst, src });
            }
            objects.push(MovieObject {
                resume_intention,
                menu_call_masked,
                title_search_masked,
                commands,
            });
        }
        Ok(Self { objects })
    }

    /// Execute an HDMV MovieObject by index, returning any playlist/title navigation effect.
    pub(crate) fn execute_object(
        &self,
        object_id: usize,
        vm: &mut DvdVm,
    ) -> Result<Option<HdmvEffect>, String> {
        let Some(obj) = self.objects.get(object_id) else {
            return Ok(None);
        };
        let mut steps = 0usize;
        for cmd in &obj.commands {
            steps += 1;
            if steps > VM_STEP_BUDGET {
                return Err("Blu-ray HDMV command budget exceeded".into());
            }
            vm.commands_executed = vm.commands_executed.saturating_add(1);
            let group = (cmd.opcode >> 29) & 0x07;
            let sub = (cmd.opcode >> 26) & 0x07;
            let opt = (cmd.opcode >> 20) & 0x0F;
            match (group, sub) {
                // Branch group (0): PlayPL / JumpTitle / JumpObject
                (0, 2) => {
                    // PlayPL / PlayPL_PI / PlayPL_MK
                    let playlist = cmd.dst as u16;
                    let mark = (opt == 2).then_some(cmd.src + 1);
                    vm.last_command = Some(format!("HDMV_PlayPL({playlist:05})"));
                    return Ok(Some(HdmvEffect::PlayPlaylist { playlist, mark }));
                }
                (0, 1) => {
                    // JumpTitle / CallTitle
                    let title = cmd.dst.max(1);
                    vm.last_command = Some(format!("HDMV_JumpTitle({title})"));
                    return Ok(Some(HdmvEffect::JumpTitle(title)));
                }
                // Set group (2): Move GPR
                (2, 0) => {
                    let reg = (cmd.dst as usize) & 0x0F;
                    vm.gprm[reg] = cmd.src as u16;
                    vm.last_command = Some(format!("HDMV_Move(r{reg}={})", cmd.src));
                }
                _ => {
                    vm.last_command = Some(format!("HDMV_{:08X}", cmd.opcode));
                }
            }
        }
        Ok(None)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HdmvEffect {
    PlayPlaylist { playlist: u16, mark: Option<u32> },
    JumpTitle(u32),
}
