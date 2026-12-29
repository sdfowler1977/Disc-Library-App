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
        number.checked_sub(1).and_then(|idx| self.buttons.get(idx))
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
    Exit,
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
            VmEffect::Exit => write!(f, "exit"),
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
    /// Deterministic LCG state for DVD Annex J `Rnd` / HDMV `Rnd` instructions.
    rng_state: u32,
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
            rng_state: 0x1234_5678,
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

    fn next_rand(&mut self, max_inclusive: u16) -> u16 {
        self.rng_state = self
            .rng_state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        let bound = u32::from(max_inclusive.max(1));
        ((self.rng_state >> 16) % bound) as u16 + 1
    }

    fn read_reg(&self, raw: u8) -> u16 {
        if (raw & 0x80) != 0 {
            let idx = usize::from(raw & 0x1F);
            self.sprm.get(idx).copied().unwrap_or(0)
        } else {
            self.gprm[usize::from(raw & 0x0F)]
        }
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
    ///
    /// Implements DVD-Video Annex J classes 0..=3 (GoTo/Break/NOP, Link, Jump/Call,
    /// SetSystem, SetGPRM ALU, conditional guards, combined Set+Link) and the repo's
    /// direct `dvd_nav` opcodes (`0x01..0x04`, `0x10`). Any unsupported opcode or
    /// sub-opcode returns an explicit scoped error rather than silently succeeding.
    pub(crate) fn execute(&mut self, commands: &[[u8; 8]]) -> Result<VmEffect, String> {
        let mut ip = 0usize;
        let mut steps = 0usize;
        let mut effect = VmEffect::None;

        while ip < commands.len() {
            steps += 1;
            if steps > VM_STEP_BUDGET {
                return Err("DVD VM step budget exceeded".into());
            }
            let cmd_index = ip;
            let cmd = commands[ip];
            ip += 1;
            self.commands_executed = self.commands_executed.saturating_add(1);

            let op = cmd[0];
            if op == 0x00 && cmd == [0; 8] {
                self.last_command = Some("NOP".into());
                continue;
            }

            // Repo `dvd_nav` direct opcodes (`0x01..0x04`, `0x10`).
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
                    if reg >= 16 {
                        return Err(format!(
                            "DVD VM invalid GPRM register index {reg} at command {cmd_index}"
                        ));
                    }
                    self.gprm[reg] = u16::from(cmd[2]);
                    self.last_command = Some(format!("SET_GPRM(r{reg}={})", cmd[2]));
                    continue;
                }
                _ => {}
            }

            let class = op >> 5;
            let imm_cmp = (op & 0x10) != 0;
            let cmp = (cmd[1] >> 4) & 0x07;
            let sub = cmd[1] & 0x0F;

            // Evaluate DVD-Video Annex J conditional guard when present.
            if matches!(class, 0 | 1 | 2 | 3) && cmp != 0 {
                let cond_ok = self.eval_condition(class, cmp, imm_cmp, cmd);
                if !cond_ok {
                    self.last_command = Some("COND_FALSE".into());
                    continue;
                }
            }

            match class {
                // Class 0: Special / Flow Control (NOP, GoTo, Break, SetTmpPML).
                0 => match sub {
                    0x00 => {
                        self.last_command = Some("NOP".into());
                    }
                    0x01 => {
                        let line = usize::from(cmd[7]).saturating_sub(1);
                        self.last_command = Some(format!("GoTo({})", line + 1));
                        if line < commands.len() {
                            ip = line;
                        } else {
                            return Err(format!(
                                "DVD VM GoTo target line {} out of bounds (table len {})",
                                line + 1,
                                commands.len()
                            ));
                        }
                    }
                    0x02 => {
                        self.last_command = Some("Break".into());
                        return Ok(effect);
                    }
                    0x03 => {
                        let level = u16::from(cmd[6] & 0x0F);
                        self.sprm[13] = level;
                        let line = usize::from(cmd[7]).saturating_sub(1);
                        self.last_command = Some(format!("SetTmpPML({level}, line={})", line + 1));
                        if line < commands.len() && cmd[7] > 0 {
                            ip = line;
                        }
                    }
                    _ => {
                        return Err(format!(
                            "unsupported DVD VM class-0 instruction 0x{op:02X} sub=0x{sub:02X} at command {cmd_index}"
                        ));
                    }
                },

                // Class 1: Link (0x20..0x2F) and Jump/Call (0x30..0x3F).
                1 => {
                    let is_jump = (op & 0x10) != 0;
                    if !is_jump {
                        return self.exec_link(sub, cmd, cmd_index);
                    }
                    match sub {
                        0x01 => {
                            self.last_command = Some("Exit".into());
                            return Ok(VmEffect::Exit);
                        }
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
                            return Err(format!(
                                "unsupported DVD VM jump/call instruction 0x{op:02X} sub=0x{sub:02X} at command {cmd_index}"
                            ));
                        }
                    }
                }

                // Class 2: SetSystem (`0x41..0x46` reg, `0x51..0x56` imm, optional link in `sub`).
                2 => {
                    let sys_op = op & 0x0F;
                    let is_imm = (op & 0x10) != 0;
                    match sys_op {
                        0x01 => {
                            // SetSTN
                            let (audio, subtitle, angle) = if is_imm {
                                let a =
                                    ((cmd[3] & 0x80) != 0).then(|| u32::from(cmd[3] & 0x07) + 1);
                                let s = if (cmd[4] & 0x80) != 0 {
                                    if (cmd[4] & 0x40) != 0 {
                                        Some(u32::from(cmd[4] & 0x1F) + 1)
                                    } else {
                                        Some(0)
                                    }
                                } else {
                                    None
                                };
                                let ang = ((cmd[5] & 0x80) != 0)
                                    .then(|| u32::from((cmd[5] & 0x0F).max(1)));
                                (a, s, ang)
                            } else {
                                let a = ((cmd[3] & 0x80) != 0)
                                    .then(|| u32::from(self.read_reg(cmd[3] & 0x0F) & 0x07) + 1);
                                let s = if (cmd[4] & 0x80) != 0 {
                                    let sv = self.read_reg(cmd[4] & 0x0F);
                                    if (sv & 0x40) != 0 {
                                        Some(u32::from(sv & 0x1F) + 1)
                                    } else {
                                        Some(0)
                                    }
                                } else {
                                    None
                                };
                                let ang = ((cmd[5] & 0x80) != 0).then(|| {
                                    u32::from((self.read_reg(cmd[5] & 0x0F) & 0x0F).max(1))
                                });
                                (a, s, ang)
                            };
                            self.last_command =
                                Some(format!("SetSTN(a={audio:?},s={subtitle:?},ang={angle:?})"));
                            effect = VmEffect::SetStreams {
                                audio,
                                subtitle,
                                angle,
                            };
                        }
                        0x02 => {
                            // SetNVTMR (navigation timer in SPRM 9/10)
                            let timer = if is_imm {
                                u16::from_be_bytes([cmd[2], cmd[3]])
                            } else {
                                self.read_reg(cmd[3])
                            };
                            self.sprm[9] = timer;
                            self.sprm[10] = u16::from_be_bytes([cmd[4], cmd[5]]);
                            self.last_command = Some(format!("SetNVTMR({timer})"));
                        }
                        0x03 => {
                            // SetGPRMMD (register counter/normal mode)
                            let reg = usize::from(cmd[5] & 0x0F);
                            let val = if is_imm {
                                u16::from_be_bytes([cmd[2], cmd[3]])
                            } else {
                                self.read_reg(cmd[3])
                            };
                            self.gprm[reg] = val;
                            self.last_command = Some(format!("SetGPRMMD(r{reg}={val})"));
                        }
                        0x06 => {
                            // SetHL_BTN
                            let raw = if is_imm {
                                u16::from_be_bytes([cmd[4], cmd[5]])
                            } else {
                                self.read_reg(cmd[5])
                            };
                            let btn = usize::from((raw >> 10).max(1));
                            self.sprm[8] = (btn as u16) * 1024;
                            self.last_command = Some(format!("SetHL_BTN({btn})"));
                            effect = VmEffect::HighlightButton(btn);
                        }
                        _ => {
                            return Err(format!(
                                "unsupported DVD VM SetSystem instruction 0x{op:02X} at command {cmd_index}"
                            ));
                        }
                    }
                    if sub != 0 {
                        return self.exec_link(sub, cmd, cmd_index);
                    }
                }

                // Class 3: SetGPRM ALU (`0x61..0x6B` reg-src, `0x71..0x7B` imm-src, optional link in `sub`).
                3 => {
                    let alu_op = op & 0x0F;
                    let is_imm = (op & 0x10) != 0;
                    let dst = usize::from(cmd[3] & 0x0F);
                    let rhs = if is_imm {
                        u16::from_be_bytes([cmd[4], cmd[5]])
                    } else {
                        self.read_reg(cmd[5])
                    };
                    let lhs = self.gprm[dst];
                    let (result, mnem) = match alu_op {
                        0x01 => (rhs, "Mov"),
                        0x02 => {
                            if !is_imm {
                                let src = usize::from(cmd[5] & 0x0F);
                                self.gprm[src] = lhs;
                            }
                            (rhs, "Swp")
                        }
                        0x03 => (lhs.saturating_add(rhs), "Add"),
                        0x04 => (lhs.saturating_sub(rhs), "Sub"),
                        0x05 => (lhs.saturating_mul(rhs), "Mul"),
                        0x06 => (if rhs == 0 { 0 } else { lhs / rhs }, "Div"),
                        0x07 => (if rhs == 0 { 0 } else { lhs % rhs }, "Mod"),
                        0x08 => (self.next_rand(rhs), "Rnd"),
                        0x09 => (lhs & rhs, "And"),
                        0x0A => (lhs | rhs, "Or"),
                        0x0B => (lhs ^ rhs, "Xor"),
                        _ => {
                            return Err(format!(
                                "unsupported DVD VM SetGPRM ALU instruction 0x{op:02X} at command {cmd_index}"
                            ));
                        }
                    };
                    self.gprm[dst] = result;
                    self.last_command = Some(format!("SetGPRM_{mnem}(r{dst}={result})"));
                    if sub != 0 {
                        return self.exec_link(sub, cmd, cmd_index);
                    }
                }

                _ => {
                    return Err(format!(
                        "unsupported DVD VM instruction 0x{op:02X} (class={class}, sub=0x{sub:02X}) at command {cmd_index}"
                    ));
                }
            }
        }

        Ok(effect)
    }

    fn exec_link(&mut self, sub: u8, cmd: [u8; 8], cmd_index: usize) -> Result<VmEffect, String> {
        match sub {
            0x00 => {
                self.last_command = Some("LinkNoLink".into());
                Ok(VmEffect::None)
            }
            0x01 => {
                let link = cmd[7] & 0x1F;
                let btn = usize::from(cmd[6] >> 2);
                if btn > 0 {
                    self.sprm[8] = (btn as u16) * 1024;
                }
                match link {
                    0x00 => {
                        self.last_command = Some("LinkNoLink".into());
                        Ok(if btn > 0 {
                            VmEffect::HighlightButton(btn)
                        } else {
                            VmEffect::None
                        })
                    }
                    0x01 => {
                        self.last_command = Some("LinkTopC".into());
                        Ok(VmEffect::JumpCell(1))
                    }
                    0x02 => {
                        let next = u32::from(self.sprm[7]).saturating_add(1);
                        self.last_command = Some("LinkNextC".into());
                        Ok(VmEffect::JumpCell(next))
                    }
                    0x03 => {
                        let prev = u32::from(self.sprm[7]).saturating_sub(1).max(1);
                        self.last_command = Some("LinkPrevC".into());
                        Ok(VmEffect::JumpCell(prev))
                    }
                    0x05 => {
                        self.last_command = Some("LinkTopPG".into());
                        Ok(VmEffect::JumpChapter(u32::from(self.sprm[7].max(1))))
                    }
                    0x06 => {
                        let next = u32::from(self.sprm[7]).saturating_add(1);
                        self.last_command = Some("LinkNextPG".into());
                        Ok(VmEffect::JumpChapter(next))
                    }
                    0x07 => {
                        let prev = u32::from(self.sprm[7]).saturating_sub(1).max(1);
                        self.last_command = Some("LinkPrevPG".into());
                        Ok(VmEffect::JumpChapter(prev))
                    }
                    0x09 => {
                        self.last_command = Some("LinkTopPGC".into());
                        Ok(VmEffect::JumpChapter(1))
                    }
                    0x0A => {
                        let next = u32::from(self.sprm[5]).saturating_add(1);
                        self.last_command = Some("LinkNextPGC".into());
                        Ok(VmEffect::JumpTitle {
                            title: next,
                            chapter: None,
                        })
                    }
                    0x0B => {
                        let prev = u32::from(self.sprm[5]).saturating_sub(1).max(1);
                        self.last_command = Some("LinkPrevPGC".into());
                        Ok(VmEffect::JumpTitle {
                            title: prev,
                            chapter: None,
                        })
                    }
                    0x0C => {
                        self.last_command = Some("LinkGoUpPGC".into());
                        Ok(VmEffect::JumpMenu(MenuDomain::RootMenu))
                    }
                    0x0D => {
                        self.last_command = Some("LinkTailPGC".into());
                        Ok(VmEffect::None)
                    }
                    0x10 => {
                        self.last_command = Some("RSM".into());
                        Ok(VmEffect::ResumeTitle)
                    }
                    _ => Err(format!(
                        "unsupported DVD VM LinkSIns code 0x{link:02X} at command {cmd_index}"
                    )),
                }
            }
            0x04 => {
                let pgcn = u32::from((u16::from_be_bytes([cmd[6], cmd[7]]) & 0x7FFF).max(1));
                self.last_command = Some(format!("LinkPGCN({pgcn})"));
                Ok(VmEffect::JumpTitle {
                    title: pgcn,
                    chapter: None,
                })
            }
            0x05 => {
                let ptt = u32::from((u16::from_be_bytes([cmd[6], cmd[7]]) & 0x03FF).max(1));
                self.last_command = Some(format!("LinkPTTN({ptt})"));
                Ok(VmEffect::JumpChapter(ptt))
            }
            0x06 => {
                let pgn = u32::from((cmd[7] & 0x7F).max(1));
                self.last_command = Some(format!("LinkPGN({pgn})"));
                Ok(VmEffect::JumpChapter(pgn))
            }
            0x07 => {
                let cell = u32::from(cmd[7].max(1));
                self.last_command = Some(format!("LinkCN({cell})"));
                Ok(VmEffect::JumpCell(cell))
            }
            _ => Err(format!(
                "unsupported DVD VM link sub-opcode 0x{sub:02X} at command {cmd_index}"
            )),
        }
    }

    fn eval_condition(&self, class: u8, cmp: u8, imm_cmp: bool, cmd: [u8; 8]) -> bool {
        let (lhs, rhs) = if class == 1 && imm_cmp {
            // Jump/Call conditional compares register in cmd[3] against immediate in cmd[4..6]
            (self.read_reg(cmd[3]), u16::from_be_bytes([cmd[4], cmd[5]]))
        } else if imm_cmp {
            (self.read_reg(cmd[3]), u16::from_be_bytes([cmd[4], cmd[5]]))
        } else {
            (self.read_reg(cmd[3]), self.read_reg(cmd[5]))
        };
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

    /// Execute an HDMV MovieObject by index, returning any playlist/title/stream
    /// navigation effect. Implements BD-ROM Part 3 Branch, Compare, and Set
    /// instruction groups and returns an explicit scoped error on any unsupported
    /// HDMV instruction rather than silently succeeding.
    pub(crate) fn execute_object(
        &self,
        object_id: usize,
        vm: &mut DvdVm,
    ) -> Result<Option<HdmvEffect>, String> {
        let Some(obj) = self.objects.get(object_id) else {
            return Ok(None);
        };
        let mut ip = 0usize;
        let mut steps = 0usize;
        let mut pending_effect: Option<HdmvEffect> = None;

        while ip < obj.commands.len() {
            steps += 1;
            if steps > VM_STEP_BUDGET {
                return Err("Blu-ray HDMV command budget exceeded".into());
            }
            let cmd_index = ip;
            let cmd = obj.commands[ip];
            ip += 1;
            vm.commands_executed = vm.commands_executed.saturating_add(1);

            let group = (cmd.opcode >> 29) & 0x07;
            let sub = (cmd.opcode >> 26) & 0x07;
            let opt = (cmd.opcode >> 20) & 0x0F;
            let imm_op1 = ((cmd.opcode >> 25) & 0x01) != 0;
            let imm_op2 = ((cmd.opcode >> 24) & 0x01) != 0;

            let eval_operand = |raw: u32, is_imm: bool, vm: &DvdVm| -> u32 {
                if is_imm {
                    raw
                } else if (raw & 0x8000_0000) != 0 {
                    let psr = (raw & 0x7F) as usize;
                    u32::from(vm.sprm.get(psr).copied().unwrap_or(0))
                } else {
                    u32::from(vm.gprm[(raw as usize) & 0x0F])
                }
            };

            match (group, sub) {
                // Group 0, Sub 0: GoTo / Break / NOP
                (0, 0) => match opt {
                    0 => {
                        vm.last_command = Some("HDMV_NOP".into());
                    }
                    1 => {
                        let target = cmd.dst as usize;
                        vm.last_command = Some(format!("HDMV_GoTo({target})"));
                        if target < obj.commands.len() {
                            ip = target;
                        } else {
                            return Err(format!(
                                "Blu-ray HDMV GoTo target {target} out of bounds (len {})",
                                obj.commands.len()
                            ));
                        }
                    }
                    2 => {
                        vm.last_command = Some("HDMV_Break".into());
                        return Ok(pending_effect);
                    }
                    _ => {
                        return Err(format!(
                            "unsupported Blu-ray HDMV branch instruction 0x{:08X} (group=0, sub=0, opt={opt}) at index {cmd_index}",
                            cmd.opcode
                        ));
                    }
                },

                // Group 0, Sub 1: Jump/Call Object/Title / Resume
                (0, 1) => match opt {
                    0 | 2 => {
                        // JumpObject / CallObject
                        let target_obj = eval_operand(cmd.dst, imm_op1, vm) as usize;
                        let mnem = if opt == 0 { "JumpObject" } else { "CallObject" };
                        vm.last_command = Some(format!("HDMV_{mnem}({target_obj})"));
                        return Ok(Some(HdmvEffect::JumpObject(target_obj)));
                    }
                    1 | 3 => {
                        // JumpTitle / CallTitle
                        let title = eval_operand(cmd.dst, imm_op1, vm).max(1);
                        let mnem = if opt == 1 { "JumpTitle" } else { "CallTitle" };
                        vm.last_command = Some(format!("HDMV_{mnem}({title})"));
                        return Ok(Some(HdmvEffect::JumpTitle(title)));
                    }
                    4 => {
                        vm.last_command = Some("HDMV_Resume".into());
                        return Ok(Some(HdmvEffect::Resume));
                    }
                    _ => {
                        return Err(format!(
                            "unsupported Blu-ray HDMV jump instruction 0x{:08X} (group=0, sub=1, opt={opt}) at index {cmd_index}",
                            cmd.opcode
                        ));
                    }
                },

                // Group 0, Sub 2: PlayPL / PlayPL_PI / PlayPL_MK / TerminatePL / LinkPI / LinkMK
                (0, 2) => match opt {
                    0 | 1 | 2 => {
                        let playlist = eval_operand(cmd.dst, imm_op1, vm) as u16;
                        let mark = (opt == 2).then(|| eval_operand(cmd.src, imm_op2, vm) + 1);
                        vm.last_command = Some(format!("HDMV_PlayPL({playlist:05})"));
                        return Ok(Some(HdmvEffect::PlayPlaylist { playlist, mark }));
                    }
                    3 => {
                        vm.last_command = Some("HDMV_TerminatePL".into());
                        return Ok(Some(HdmvEffect::TerminatePlaylist));
                    }
                    4 | 5 => {
                        let mark = eval_operand(cmd.dst, imm_op1, vm) + 1;
                        let mnem = if opt == 4 { "LinkPI" } else { "LinkMK" };
                        vm.last_command = Some(format!("HDMV_{mnem}({mark})"));
                        return Ok(Some(HdmvEffect::JumpMark(mark)));
                    }
                    _ => {
                        return Err(format!(
                            "unsupported Blu-ray HDMV playlist instruction 0x{:08X} (group=0, sub=2, opt={opt}) at index {cmd_index}",
                            cmd.opcode
                        ));
                    }
                },

                // Group 1, Sub 0: Compare (skips next instruction when false)
                (1, 0) => {
                    let lhs = eval_operand(cmd.dst, imm_op1, vm);
                    let rhs = eval_operand(cmd.src, imm_op2, vm);
                    let cond = match opt {
                        1 => (lhs & rhs) != 0,
                        2 => lhs == rhs,
                        3 => lhs != rhs,
                        4 => lhs >= rhs,
                        5 => lhs > rhs,
                        6 => lhs <= rhs,
                        7 => lhs < rhs,
                        _ => {
                            return Err(format!(
                                "unsupported Blu-ray HDMV compare instruction 0x{:08X} (opt={opt}) at index {cmd_index}",
                                cmd.opcode
                            ));
                        }
                    };
                    vm.last_command = Some(format!("HDMV_Cmp(opt={opt}, {cond})"));
                    if !cond {
                        ip = ip.saturating_add(1);
                    }
                }

                // Group 2, Sub 0: Set ALU (Move, Swap, Add, Sub, Mul, Div, Mod, Rnd, And, Or, Xor, BitSet, BitClr, Shl, Shr)
                (2, 0) => {
                    let reg = (cmd.dst as usize) & 0x0F;
                    let lhs = u32::from(vm.gprm[reg]);
                    let rhs = if opt == 0 {
                        // Compatibility encoding where `opt=0` carried immediate Move.
                        cmd.src
                    } else {
                        eval_operand(cmd.src, imm_op2, vm)
                    };
                    let (val, mnem) = match opt {
                        0 | 1 => (rhs as u16, "Move"),
                        2 => {
                            if !imm_op2 {
                                let src_reg = (cmd.src as usize) & 0x0F;
                                vm.gprm[src_reg] = lhs as u16;
                            }
                            (rhs as u16, "Swap")
                        }
                        3 => (lhs.wrapping_add(rhs) as u16, "Add"),
                        4 => (lhs.wrapping_sub(rhs) as u16, "Sub"),
                        5 => (lhs.wrapping_mul(rhs) as u16, "Mul"),
                        6 => (if rhs == 0 { 0 } else { (lhs / rhs) as u16 }, "Div"),
                        7 => (if rhs == 0 { 0 } else { (lhs % rhs) as u16 }, "Mod"),
                        8 => (vm.next_rand(rhs as u16), "Rnd"),
                        9 => ((lhs & rhs) as u16, "And"),
                        10 => ((lhs | rhs) as u16, "Or"),
                        11 => ((lhs ^ rhs) as u16, "Xor"),
                        12 => ((lhs | (1u32 << (rhs & 0x1F))) as u16, "BitSet"),
                        13 => ((lhs & !(1u32 << (rhs & 0x1F))) as u16, "BitClr"),
                        14 => (lhs.wrapping_shl(rhs & 0x1F) as u16, "ShiftLeft"),
                        15 => (lhs.wrapping_shr(rhs & 0x1F) as u16, "ShiftRight"),
                        _ => unreachable!(),
                    };
                    vm.gprm[reg] = val;
                    vm.last_command = Some(format!("HDMV_{mnem}(r{reg}={val})"));
                }

                // Group 2, Sub 1: SetSystem (SetStream, SetNVTimer, SetButtonPage, PopupOff)
                (2, 1) => match opt {
                    1 => {
                        let d = eval_operand(cmd.dst, imm_op1, vm);
                        let s = eval_operand(cmd.src, imm_op2, vm);
                        let audio = ((d & 0x8000_0000) != 0).then(|| (d >> 16) & 0x0FFF);
                        let subtitle = ((d & 0x0000_8000) != 0).then(|| d & 0x0FFF);
                        let angle = ((s & 0x0000_8000) != 0).then(|| (s & 0x0FFF).max(1));
                        vm.last_command = Some(format!(
                            "HDMV_SetStream(a={audio:?},s={subtitle:?},ang={angle:?})"
                        ));
                        pending_effect = Some(HdmvEffect::SetStreams {
                            audio,
                            subtitle,
                            angle,
                        });
                    }
                    2 => {
                        vm.sprm[9] = eval_operand(cmd.src, imm_op2, vm) as u16;
                        vm.last_command = Some("HDMV_SetNVTimer".into());
                    }
                    3 => {
                        let btn = (eval_operand(cmd.dst, imm_op1, vm) & 0xFFFF).max(1) as usize;
                        vm.sprm[8] = (btn as u16).saturating_mul(1024);
                        vm.last_command = Some(format!("HDMV_SetButtonPage({btn})"));
                    }
                    4 | 5 | 6 | 7 => {
                        vm.last_command = Some(format!("HDMV_SetSys_{opt}"));
                    }
                    _ => {
                        return Err(format!(
                            "unsupported Blu-ray HDMV SetSystem instruction 0x{:08X} (opt={opt}) at index {cmd_index}",
                            cmd.opcode
                        ));
                    }
                },

                _ => {
                    return Err(format!(
                        "unsupported Blu-ray HDMV instruction 0x{:08X} (group={group}, sub={sub}, opt={opt}) at index {cmd_index}",
                        cmd.opcode
                    ));
                }
            }
        }
        Ok(pending_effect)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HdmvEffect {
    PlayPlaylist {
        playlist: u16,
        mark: Option<u32>,
    },
    JumpTitle(u32),
    JumpObject(usize),
    JumpMark(u32),
    Resume,
    TerminatePlaylist,
    SetStreams {
        audio: Option<u32>,
        subtitle: Option<u32>,
        angle: Option<u32>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dvd_vm_executes_alu_conditionals_and_rejects_unsupported_opcodes() {
        let mut vm = DvdVm::default();
        // r1 = 10, r1 += 5 -> 15, if r1 == 15 JumpTT 2
        let cmds = [
            [0x71, 0x00, 0x00, 0x01, 0x00, 0x0A, 0x00, 0x00],
            [0x73, 0x00, 0x00, 0x01, 0x00, 0x05, 0x00, 0x00],
            [0x30, 0x22, 0x00, 0x01, 0x00, 0x0F, 0x00, 0x00], // cmp=2(==) on r1==15? JumpTT uses cmd[5]=0x0F -> 15
        ];
        let eff = vm.execute(&cmds).expect("valid ALU + conditional jump");
        assert_eq!(vm.gprm[1], 15);
        assert_eq!(
            eff,
            VmEffect::JumpTitle {
                title: 15,
                chapter: None
            }
        );

        // Unsupported opcode (class 4 = 0x80) must fail explicitly instead of silently succeeding.
        let err = vm
            .execute(&[[0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]])
            .unwrap_err();
        assert!(err.contains("unsupported DVD VM instruction"), "got: {err}");

        // Unsupported sub-opcode in Jump family (`0x30`, `sub=0x0F`) must fail explicitly.
        let err2 = vm
            .execute(&[[0x30, 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]])
            .unwrap_err();
        assert!(err2.contains("unsupported DVD VM jump/call"), "got: {err2}");
    }

    #[test]
    fn hdmv_vm_executes_compare_alu_and_rejects_unsupported_opcodes() {
        let mut vm = DvdVm::default();
        let mobj = BlurayMovieObjects {
            objects: vec![
                MovieObject {
                    resume_intention: true,
                    menu_call_masked: false,
                    title_search_masked: false,
                    commands: vec![
                        // Move r2 = 4 (group=2, sub=0, imm_op2=1, opt=1 -> (2<<29)|(0<<26)|(1<<24)|(1<<20) = 0x4110_0000)
                        HdmvCommand {
                            opcode: (2 << 29) | (1 << 24) | (1 << 20),
                            dst: 2,
                            src: 4,
                        },
                        // Add r2 += 3 (opt=3)
                        HdmvCommand {
                            opcode: (2 << 29) | (1 << 24) | (3 << 20),
                            dst: 2,
                            src: 3,
                        },
                        // Compare EQ r2 == 99 (false -> skips next instruction)
                        HdmvCommand {
                            opcode: (1 << 29) | (1 << 24) | (2 << 20),
                            dst: 2,
                            src: 99,
                        },
                        // Skipped JumpTitle(9)
                        HdmvCommand {
                            opcode: (1 << 26) | (1 << 25) | (1 << 20),
                            dst: 9,
                            src: 0,
                        },
                        // PlayPL(playlist=7, mark=2) (group=0, sub=2, imm1+imm2, opt=2)
                        HdmvCommand {
                            opcode: (2 << 26) | (1 << 25) | (1 << 24) | (2 << 20),
                            dst: 7,
                            src: 1,
                        },
                    ],
                },
                MovieObject {
                    resume_intention: false,
                    menu_call_masked: false,
                    title_search_masked: false,
                    commands: vec![HdmvCommand {
                        opcode: 0xE000_0000, // group=7 invalid
                        dst: 0,
                        src: 0,
                    }],
                },
            ],
        };
        let eff = mobj.execute_object(0, &mut vm).expect("valid HDMV program");
        assert_eq!(vm.gprm[2], 7);
        assert_eq!(
            eff,
            Some(HdmvEffect::PlayPlaylist {
                playlist: 7,
                mark: Some(2)
            })
        );
        let err = mobj.execute_object(1, &mut vm).unwrap_err();
        assert!(
            err.contains("unsupported Blu-ray HDMV instruction"),
            "got: {err}"
        );
    }
}
