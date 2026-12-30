// Playback and monitor routing use the same platform connection and
// negotiated channel positions as per-application capture.
pub struct Monitor {
    _connection: Connection,
}
impl Monitor {
    pub fn create(name: &str) -> Result<Self, String> {
        let conn = Connection::connect()?;
        let name = CString::new(name).map_err(|_| "invalid sink name")?;
        let properties = [
            (c"factory.name", c"support.null-audio-sink"),
            (c"node.name", name.as_c_str()),
            (c"node.description", name.as_c_str()),
            (c"media.class", c"Audio/Sink"),
            (c"audio.channels", c"2"),
            (c"audio.position", c"[ FL FR ]"),
            (c"monitor.channel-volumes", c"true"),
        ];
        let entries = properties.map(|(k, v)| SpaDictItem {
            key: k.as_ptr(),
            value: v.as_ptr(),
        });
        let dict = SpaDict {
            flags: 0,
            n_items: entries.len() as u32,
            items: entries.as_ptr(),
        };
        conn.lock();
        // SAFETY: The loop owns the core and the dictionary strings remain
        // alive through the synchronous marshal. The node is connection-owned.
        let proxy = unsafe {
            let (funcs, data) = iface_parts(conn.core);
            (*funcs.cast::<PwCoreMethods>())
                .create_object
                .map_or(std::ptr::null_mut(), |create| {
                    create(
                        data,
                        c"adapter".as_ptr(),
                        c"PipeWire:Interface:Node".as_ptr(),
                        PW_VERSION_NODE,
                        std::ptr::from_ref(&dict).cast(),
                        0,
                    )
                })
        };
        conn.unlock();
        if proxy.is_null() {
            return Err("cannot create monitor sink".into());
        }
        conn.sync()?;
        Ok(Self { _connection: conn })
    }
}

pub fn route_properties() -> Result<Vec<BTreeMap<String, String>>, String> {
    let (_conn, state) = scan_registry(None)?;
    Ok(state.node_infos.into_iter().map(|n| n.route).collect())
}

pub struct Playback {
    conn: Connection,
    source: Box<Output>,
}
struct Output {
    api: &'static Api,
    stream: Ptr,
    samples: Vec<i16>,
    offset: usize,
    channels: usize,
}
unsafe extern "C" fn supply_pcm(data: Ptr) {
    // SAFETY: source has a stable allocation until after disconnect. Only
    // this loop accesses the cursor and the dequeued writable output buffer.
    let source = &mut *data.cast::<Output>();
    let p = (source.api.pw_stream_dequeue_buffer)(source.stream);
    if p.is_null() {
        return;
    }
    let buffer = (*p.cast::<PwBuffer>()).buffer;
    if !buffer.is_null() && (*buffer).n_datas != 0 && !(*buffer).datas.is_null() {
        let plane = &*(*buffer).datas;
        if !plane.data.is_null() && !plane.chunk.is_null() {
            let stride = source.channels * 2;
            let frames = (plane.maxsize as usize / stride).min(1024);
            let n = frames * source.channels;
            let out = std::slice::from_raw_parts_mut(plane.data.cast_mut(), n * 2);
            for sample in out.chunks_exact_mut(2) {
                sample.copy_from_slice(&source.samples[source.offset].to_le_bytes());
                source.offset = (source.offset + 1) % source.samples.len();
            }
            plane.chunk.cast_mut().write(SpaChunk {
                offset: 0,
                size: (n * 2) as u32,
                stride: stride as i32,
                flags: 0,
            });
        }
    }
    (source.api.pw_stream_queue_buffer)(source.stream, p);
}
impl Playback {
    pub fn start(
        samples: Vec<i16>,
        rate: u32,
        channels: u16,
        map: &str,
        target: Option<&str>,
        microphone: Option<&str>,
    ) -> Result<Self, String> {
        if channels == 0
            || channels > 64
            || samples.is_empty()
            || samples.len() % channels as usize != 0
            || rate == 0
        {
            return Err("invalid PCM dimensions".into());
        }
        let positions = if map.is_empty() {
            default_channel_positions(channels)
        } else {
            map.trim_matches(['[', ']'])
                .split([',', ' '])
                .filter(|x| !x.is_empty())
                .map(|x| parse_channel_position(x).ok_or("invalid channel"))
                .collect::<Result<Vec<_>, _>>()?
        };
        if positions.len() != channels as usize {
            return Err("invalid channel map".into());
        }
        let name = CString::new(microphone.unwrap_or("PCM output")).map_err(|_| "invalid name")?;
        let dest = CString::new(target.unwrap_or("0")).map_err(|_| "invalid destination")?;
        let class = if microphone.is_some() {
            c"Audio/Source"
        } else {
            c"Stream/Output/Audio"
        };
        let mut conn = Connection::connect()?;
        let api = conn.api;
        static EVENTS: PwStreamEvents = PwStreamEvents {
            version: PW_VERSION_STREAM_EVENTS,
            destroy: None,
            state_changed: None,
            control_info: None,
            io_changed: None,
            param_changed: None,
            add_buffer: None,
            remove_buffer: None,
            process: Some(supply_pcm),
            drained: None,
            command: None,
            trigger_done: None,
        };
        let pod =
            build_audio_enum_format_pod(SPA_AUDIO_FORMAT_S16_LE, rate, channels.into(), &positions);
        let params = [pod.as_ptr()];
        conn.lock();
        // SAFETY: All properties are terminated, the stream takes ownership
        // of them, and stream callbacks cannot run until the loop is released.
        let stream = unsafe {
            let props = (api.pw_properties_new)(
                c"media.class".as_ptr(),
                class.as_ptr(),
                c"node.name".as_ptr(),
                name.as_ptr(),
                c"target.object".as_ptr(),
                dest.as_ptr(),
                c"priority.session".as_ptr(),
                c"0".as_ptr(),
                c"node.virtual".as_ptr(),
                if microphone.is_some() {
                    c"true".as_ptr()
                } else {
                    c"false".as_ptr()
                },
                std::ptr::null::<c_char>(),
            );
            if props.is_null() {
                std::ptr::null_mut()
            } else {
                (api.pw_stream_new)(conn.core, name.as_ptr(), props)
            }
        };
        if stream.is_null() {
            conn.unlock();
            return Err("cannot create audio output".into());
        }
        let mut source = Box::new(Output {
            api,
            stream,
            samples,
            offset: 0,
            channels: channels.into(),
        });
        // SAFETY: data and listener hook are retained until stream destruction.
        let result = unsafe {
            (api.pw_stream_add_listener)(
                stream,
                conn.hook(),
                &EVENTS,
                std::ptr::from_mut(&mut *source).cast(),
            );
            let flags = PW_STREAM_FLAG_MAP_BUFFERS
                | if target.is_some() {
                    PW_STREAM_FLAG_AUTOCONNECT
                } else {
                    0
                };
            (api.pw_stream_connect)(stream, 1, u32::MAX, flags, params.as_ptr(), 1)
        };
        conn.unlock();
        let player = Self { conn, source };
        if result < 0 {
            return Err(format!("audio output connection failed: {result}"));
        }
        player.conn.sync()?;
        Ok(player)
    }
}
impl Drop for Playback {
    fn drop(&mut self) {
        self.conn.lock();
        // SAFETY: stop callbacks before freeing the boxed PCM source.
        unsafe {
            (self.conn.api.pw_stream_disconnect)(self.source.stream);
            (self.conn.api.pw_stream_destroy)(self.source.stream);
        }
        self.conn.unlock();
    }
}
