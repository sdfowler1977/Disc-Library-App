pub fn zxdg_output_v1() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"zxdg_output_v1\0",
            3,
            vec![(b"destroy\0", b"\0", vec![])],
            vec![
                (b"logical_position\0", b"ii\0", vec![]),
                (b"logical_size\0", b"ii\0", vec![]),
                (b"done\0", b"\0", vec![]),
                (b"name\0", b"2s\0", vec![]),
                (b"description\0", b"2s\0", vec![]),
            ],
        )
    })
}
pub fn zxdg_output_manager_v1() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"zxdg_output_manager_v1\0",
            3,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (
                    b"get_xdg_output\0",
                    b"no\0",
                    vec![zxdg_output_v1(), core_interface("output").unwrap()],
                ),
            ],
            vec![],
        )
    })
}
pub fn zwp_text_input_v3() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"zwp_text_input_v3\0",
            1,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (b"enable\0", b"\0", vec![]),
                (b"disable\0", b"\0", vec![]),
                (b"set_surrounding_text\0", b"sii\0", vec![]),
                (b"set_text_change_cause\0", b"u\0", vec![]),
                (b"set_content_type\0", b"uu\0", vec![]),
                (b"set_cursor_rectangle\0", b"iiii\0", vec![]),
                (b"commit\0", b"\0", vec![]),
            ],
            vec![
                (b"enter\0", b"o\0", vec![core_interface("surface").unwrap()]),
                (b"leave\0", b"o\0", vec![core_interface("surface").unwrap()]),
                (b"preedit_string\0", b"?sii\0", vec![]),
                (b"commit_string\0", b"?s\0", vec![]),
                (b"delete_surrounding_text\0", b"uu\0", vec![]),
                (b"done\0", b"u\0", vec![]),
            ],
        )
    })
}
pub fn zwp_text_input_manager_v3() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"zwp_text_input_manager_v3\0",
            1,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (
                    b"get_text_input\0",
                    b"no\0",
                    vec![zwp_text_input_v3(), core_interface("seat").unwrap()],
                ),
            ],
            vec![],
        )
    })
}
pub fn xx_hotkey_v1() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"xx_hotkey_v1\0",
            1,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (b"set_description\0", b"s\0", vec![]),
                (
                    b"set_seat\0",
                    b"?o\0",
                    vec![core_interface("seat").unwrap()],
                ),
                (b"set_key_trigger\0", b"uu\0", vec![]),
                (b"set_button_trigger\0", b"uu\0", vec![]),
                (b"commit\0", b"\0", vec![]),
            ],
            vec![
                (b"bound\0", b"\0", vec![]),
                (b"denied\0", b"us\0", vec![]),
                (b"revoked\0", b"s\0", vec![]),
                (b"triggered\0", b"uu\0", vec![]),
                (b"released\0", b"uu\0", vec![]),
            ],
        )
    })
}
pub fn xx_hotkey_manager_v1() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"xx_hotkey_manager_v1\0",
            1,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (b"set_app_id\0", b"s\0", vec![]),
                (b"create_hotkey\0", b"n\0", vec![xx_hotkey_v1()]),
            ],
            vec![],
        )
    })
}

api!(xkbcommon,
 xkb_compose_table_new_from_locale(ctx:P,name:*const c_char,flags:u32)->P;
 xkb_compose_table_unref(table:P)->();
 xkb_compose_state_new(table:P,flags:u32)->P;
 xkb_compose_state_unref(state:P)->();
 xkb_compose_state_feed(state:P,sym:u32)->i32;
 xkb_compose_state_get_status(state:P)->i32;
 xkb_compose_state_get_utf8(state:P,buf:*mut c_char,size:usize)->i32;
 xkb_compose_state_reset(state:P)->();
);

#[derive(Default)]
pub struct Compose(P);
impl Drop for Compose {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { xkb_compose_state_unref(self.0) }
        }
    }
}
impl Compose {
    pub fn new(ctx: P) -> Self {
        let locale = ["LC_ALL", "LC_CTYPE", "LANG"]
            .into_iter()
            .filter_map(|k| std::env::var(k).ok())
            .find(|s| !s.is_empty())
            .unwrap_or_else(|| "C".into());
        let Ok(name) = std::ffi::CString::new(locale) else {
            return Self::default();
        };
        unsafe {
            let table = xkb_compose_table_new_from_locale(ctx, name.as_ptr(), 0);
            if table.is_null() {
                return Self::default();
            }
            let state = xkb_compose_state_new(table, 0);
            xkb_compose_table_unref(table);
            Self(state)
        }
    }
    pub fn reset(&mut self) {
        if !self.0.is_null() {
            unsafe { xkb_compose_state_reset(self.0) }
        }
    }
    pub fn text(&mut self, state: P, key: u32, sym: u32) -> String {
        let mut composed = false;
        unsafe {
            if !self.0.is_null() {
                xkb_compose_state_feed(self.0, sym);
                match xkb_compose_state_get_status(self.0) {
                    1 => return String::new(),
                    2 => composed = true,
                    3 => {
                        self.reset();
                        return String::new();
                    }
                    _ => {}
                }
            }
            let read = |p, n| {
                if composed {
                    xkb_compose_state_get_utf8(self.0, p, n)
                } else {
                    xkb_state_key_get_utf8(state, key, p, n)
                }
            };
            let mut bytes = vec![0u8; read(std::ptr::null_mut(), 0).max(0) as usize + 1];
            let n = read(bytes.as_mut_ptr().cast(), bytes.len());
            if composed {
                self.reset()
            }
            bytes.truncate(n.max(0) as usize);
            String::from_utf8(bytes).unwrap_or_default()
        }
    }
}
