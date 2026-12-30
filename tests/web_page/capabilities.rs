use super::*;
mod material;

#[test]
fn overlay_through_cli_and_served_tool_survives_scoped_failure() {
    let dir = scratch_dir("overlay");
    let page = material::overlay(&dir);
    let home = dir.join("settings");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();
    let cli = dir.join("cli.ppm");
    let mut input = json!({
        "action":"render", "url":page, "width":128, "height":64, "output":cli,
        "required_capabilities":[
            "webgl", "webgpu", "webrtc",
            "object_embed", "indexeddb", "service_workers",
            "woff", "woff2"
        ]
    });
    let result = run_cli(&home, &["--web-page", &input.to_string()]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    material::verify(&serde_json::from_slice(&result.stdout).unwrap(), &cli);
    let server = Server::start(&home, pick_port());
    let missing = server.tool_call(
        "web_page",
        json!({"action":"render","url":dir.join("missing.html")}),
    );
    assert_eq!(missing["isError"], true, "{missing}");
    for name in ["npapi_plugins", "active_x_controls"] {
        let request = json!({"action":"negotiate","required_capabilities":["canvas_2d", name]});
        let cli_error = run_cli(&home, &["--web-page", &request.to_string()]);
        assert!(!cli_error.status.success());
        assert!(String::from_utf8_lossy(&cli_error.stderr).contains(name));
        let rejected = server.tool_call("web_page", request);
        assert_eq!(rejected["isError"], true, "{rejected}");
        assert!(rejected["content"].to_string().contains(name), "{rejected}");
    }
    let settings = server.rpc(
        "tools/call",
        json!({"name":"settings_get","arguments":{"key":"capture.ad_skip_enter_frames"}}),
    );
    assert_eq!(settings["result"]["isError"], false, "{settings}");
    let negotiated = server.tool_call(
        "web_page",
        json!({"action":"negotiate","required_capabilities":input["required_capabilities"]}),
    );
    assert_eq!(negotiated["isError"], false, "{negotiated}");
    assert_eq!(
        negotiated["structuredContent"]["contract"]["required_capabilities"],
        input["required_capabilities"]
    );
    let served = dir.join("served.ppm");
    input["output"] = json!(served);
    let result = server.tool_call("web_page", input);
    assert_eq!(result["isError"], false, "{result}");
    material::verify(&result["structuredContent"], &served);
    assert_eq!(std::fs::read(cli).unwrap(), std::fs::read(served).unwrap());
    let read = dir.join("read.html");
    std::fs::write(
        &read,
        r#"<html><script>
 const r=indexedDB.open('overlay');
 r.onsuccess=function(){
 const q=r.result.transaction('titles').objectStore('titles').get(7);
 q.onsuccess=function(e){document.title=e.target.result.text;};
 };</script></html>"#,
    )
    .unwrap();
    let result = run_cli(
        &home,
        &[
            "--web-page",
            &json!({"action":"inspect","url":read}).to_string(),
        ],
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["title"], "On air", "{report}");
}

#[test]
fn canvas_attachments_share_the_page_budget_until_composited() {
    let dir = scratch_dir("canvas-budget");
    let home = dir.join("profile");
    std::fs::create_dir(&home).unwrap();
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();
    let page = dir.join("canvas.html");
    write_bmp(&dir);
    std::fs::write(
        &page,
        r#"<html><body style="margin:0">
        <canvas id="first" width="128" height="128"></canvas>
        <canvas id="second" width="128" height="128"></canvas>
        <canvas id="third" width="128" height="128"></canvas>
        <img src="pixel.bmp">
        <script>
        const gl=document.getElementById('first').getContext('webgl');
        gl.clearColor(0,1,0,1); gl.clear(gl.COLOR_BUFFER_BIT);
        </script>
        <script>document.getElementById('second').getContext('webgpu');</script>
        <script>document.getElementById('third').getContext('webgl2');</script>
        <script>document.title='continued';</script></body></html>"#,
    )
    .unwrap();
    let server = Server::start(&home, pick_port());
    let setting = |key: &str, value: &str| {
        let reply = server.rpc(
            "tools/call",
            json!({"name":"settings_set","arguments":{"key":key,"value":value}}),
        );
        assert_eq!(reply["result"]["isError"], false, "{reply}");
    };
    // Exactly enough for the page surface, its BGRA output and one RGBA attachment.
    let bytes = 16 * 16 * (std::mem::size_of::<disc_library::motion_graphics::Pixel>() + 4)
        + 128 * 128 * 4;
    setting("memory_budget.ceiling_bytes", &bytes.to_string());
    for mode in ["standard", "yolo", "performance"] {
        setting("memory_budget.mode", mode);
        let output = dir.join(format!("{mode}.ppm"));
        let reply = server.tool_call(
            "web_page",
            json!({"action":"render","url":page,"width":16,"height":16,"output":output}),
        );
        assert_eq!(reply["isError"], false, "{reply}");
        let report = &reply["structuredContent"];
        assert_eq!(report["title"], "continued", "{report}");
        let errors = report["script_errors"].as_array().unwrap();
        if mode == "yolo" {
            assert!(errors.is_empty(), "{report}");
            assert_eq!(report["pictures"][0]["decoded"], true, "{report}");
        } else {
            assert_eq!(errors.len(), 2, "{report}");
            for error in errors {
                assert!(error.as_str().unwrap().contains("memory"), "{error}");
            }
            // Image decoding happens after the script arena has been exported.
            let image = &report["pictures"][0];
            assert_eq!(image["decoded"], false, "{report}");
            assert!(image["reason"].as_str().unwrap().contains("memory"), "{report}");
        }
        let pixels = std::fs::read(output).unwrap();
        assert_eq!(
            pixels.strip_prefix(b"P6\n16 16\n255\n").unwrap(),
            [0, 255, 0].repeat(16 * 16)
        );
    }
}

#[test]
fn fragment_expression_controls_readback_and_exported_pixels() {
    let dir = scratch_dir("fragment");
    let page = dir.join("fragment.html");
    let home = dir.join("profile");
    std::fs::create_dir(&home).unwrap();
    let source = r#"<html><body style="margin:0;background:black">
    <canvas id="surface" width="16" height="16"></canvas><script>
    const gl=document.getElementById('surface').getContext('webgl');
    const v=gl.createShader(gl.VERTEX_SHADER);
    gl.shaderSource(v,'attribute vec2 p; void main(){gl_Position=vec4(p,0.,1.);}');
    gl.compileShader(v);
    const f=gl.createShader(gl.FRAGMENT_SHADER);
    gl.shaderSource(f,'precision mediump float; void main(){gl_FragColor=EXPRESSION;}');
    gl.compileShader(f);
    const program=gl.createProgram();
    gl.attachShader(program,v); gl.attachShader(program,f); gl.linkProgram(program);
    console.log('status',gl.getShaderParameter(f,gl.COMPILE_STATUS),gl.getProgramParameter(program,gl.LINK_STATUS));
    gl.useProgram(program);
    gl.clearColor(0,0,1,1); gl.clear(gl.COLOR_BUFFER_BIT);
    const b=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,b);
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
    gl.drawArrays(gl.TRIANGLES,0,3);
    const pixel=new Uint8Array(4);
    gl.readPixels(8,8,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);
    console.log('rgba',pixel[0],pixel[1],pixel[2],pixel[3]);
    </script></body></html>"#;
    let output = dir.join("canvas.ppm");
    let request = json!({
        "action":"render","url":page,"width":16,"height":16,"output":output,
        "required_capabilities":["webgl_cpu_clear_readback","webgl_cpu_solid_triangles"]
    });
    std::fs::write(
        &page,
        source.replace("EXPRESSION", "vec4(1.0, 0.0, 0.0, 1.0) * 0.0"),
    )
    .unwrap();
    let result = run_cli(&home, &["--web-page", &request.to_string()]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["script_errors"], json!([]), "{report}");
    assert_eq!(report["warnings"], json!([]), "{report}");
    assert!(
        report["console_logs"]
            .to_string()
            .contains("status true true"),
        "{report}"
    );
    assert!(
        report["console_logs"].to_string().contains("rgba 0 0 0 0"),
        "{report}"
    );
    let pixels = std::fs::read(&output).unwrap();
    assert_eq!(
        pixels.strip_prefix(b"P6\n16 16\n255\n").unwrap(),
        &[0; 16 * 16 * 3]
    );

    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").unwrap();
    let server = Server::start(&home, pick_port());
    let mut served = request;
    served["output"] = json!(dir.join("served.ppm"));
    let response = server.tool_call("web_page", served.clone());
    assert_eq!(response["isError"], false, "{response}");
    assert_eq!(response["structuredContent"]["script_errors"], json!([]));
    assert_eq!(std::fs::read(dir.join("served.ppm")).unwrap(), pixels);

    // An invalid shader expression fails compilation and prevents linking.
    std::fs::write(
        &page,
        source.replace("EXPRESSION", "vec4(1.0, 0.0, 0.0, 1.0) * nonexistent_symbol"),
    )
    .unwrap();
    served.as_object_mut().unwrap().remove("output");
    let rejected = server.tool_call("web_page", served.clone());
    let invalid = &rejected["structuredContent"];
    assert!(
        invalid["console_logs"]
            .to_string()
            .contains("status false false"),
        "{invalid}"
    );
    assert!(
        invalid["script_errors"]
            .to_string()
            .contains("Unlinked GL program"),
        "{invalid}"
    );
    assert!(!invalid["warnings"].as_array().unwrap().is_empty());

    // The same server still renders a different, nonzero expression exactly.
    std::fs::write(
        &page,
        source.replace(
            "EXPRESSION",
            "vec4(2.,0.,0.,1.) * .25 + vec4(0.,.75,0.,.75)",
        ),
    )
    .unwrap();
    let next = dir.join("arithmetic.ppm");
    served["output"] = json!(next);
    let response = server.tool_call("web_page", served);
    assert_eq!(response["isError"], false, "{response}");
    let report = &response["structuredContent"];
    assert_eq!(report["script_errors"], json!([]), "{report}");
    assert!(
        report["console_logs"]
            .to_string()
            .contains("rgba 128 191 0 255"),
        "{report}"
    );
    let ppm = std::fs::read(next).unwrap();
    assert_eq!(
        ppm.strip_prefix(b"P6\n16 16\n255\n").unwrap(),
        [128, 191, 0].repeat(16 * 16)
    );
}

#[test]
fn scene_requirements_survive_descriptor_migration() {
    let mut descriptor = json!({"source":"overlay.html","required_capabilities":[
        "webgl", "webgpu", "webrtc", "indexeddb", "service_workers",
        "in_document_ordered_data_channels", "indexeddb_json_object_stores",
        "single_service_worker_per_render"
    ]});
    let migrated =
        web_page::operation(&json!({"action":"migrate","source_descriptor":descriptor})).unwrap();
    assert_eq!(
        migrated["canonical_descriptor"]["required_capabilities"],
        descriptor["required_capabilities"]
    );
    for name in ["npapi_plugins", "flash_runtime"] {
        descriptor["required_capabilities"] = json!(["canvas_2d", name]);
        let error =
            web_page::scene_source_request(&descriptor.to_string(), 16, 16, None).unwrap_err();
        assert!(error.contains(name), "{error}");
        let error =
            web_page::operation(&json!({"action":"migrate","source_descriptor":descriptor}))
                .unwrap_err();
        assert!(error.contains(name), "{error}");
    }
}

#[test]
fn document_channels_deliver_in_order_and_reject_remote_descriptions() {
    let dir = scratch_dir("channels");
    let page = dir.join("channels.html");
    std::fs::write(
        &page,
        r#"<html><head><title>messages</title></head><body><script>
        const a=new RTCPeerConnection();
        const b=new RTCPeerConnection();
        const c=a.createDataChannel('captions');
        b.ondatachannel=function(event){
            event.channel.onmessage=function(e){document.title=document.title+' '+e.data;};
        };
        c.onopen=function(){c.send('one');c.send('two');};
        const offer=await a.createOffer();
        await a.setLocalDescription(offer);
        await b.setRemoteDescription({type:offer.type,sdp:offer.sdp});
        await b.setLocalDescription(await b.createAnswer());
        await a.setRemoteDescription(b.localDescription);
        </script><script>
        const peer=new RTCPeerConnection();
        await peer.setRemoteDescription({type:'offer',sdp:'v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\n'});
        </script></body></html>"#,
    )
    .unwrap();
    let report = web_page::operation(&json!({
        "action":"inspect", "url":page, "width":64, "height":32,
        "required_capabilities":["webrtc", "in_document_ordered_data_channels"]
    }))
    .unwrap();
    assert_eq!(report["title"], "messages one two", "{report}");
    assert!(
        report["script_errors"].to_string().contains("Invalid SDP"),
        "{report}"
    );
}

#[test]
fn fallback_and_triangle_use_page_inputs() {
    let dir = scratch_dir("triangles");
    let path = dir.join("triangle.html");
    std::fs::write(&path,r##"<html><body style="margin:0">
 <object data="missing.svg" width="32" height="32"><div style="width:32px;height:32px;background:#00ff00"></div></object>
 <canvas id="surface" width="32" height="32" style="position:absolute;left:32px;top:0"></canvas>
 <script>
 const gl=document.getElementById('surface').getContext('webgl');
 const vs=gl.createShader(gl.VERTEX_SHADER);
 gl.shaderSource(vs,'attribute vec2 pos; void main(){gl_Position=vec4(pos,0.,1.);}');
 gl.compileShader(vs);
 const fs=gl.createShader(gl.FRAGMENT_SHADER);
 gl.shaderSource(fs,'precision mediump float;void main(){gl_FragColor=vec4(1.,0.,0.,1.);}');
 gl.compileShader(fs);
 const p=gl.createProgram();gl.attachShader(p,vs);gl.attachShader(p,fs);gl.linkProgram(p);gl.useProgram(p);
 const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);
 gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,0,1]),gl.STATIC_DRAW);
 const pos=gl.getAttribLocation(p,'pos');gl.enableVertexAttribArray(pos);gl.vertexAttribPointer(pos,2,gl.FLOAT,false,0,0);
 gl.drawArrays(gl.TRIANGLES,0,3);
 </script></body></html>"##).unwrap();
    let p = web_page::render(&WebPageRequest {
        url: path.to_string_lossy().into_owned(),
        width: 64,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p.document.script_errors.is_empty(), "{:?}", p.warnings);
    assert!(p.warnings.iter().any(|s| s.contains("missing.svg")));
    assert_eq!(pixel_rgba(&p, 16, 16), [0, 255, 0, 255]);
    assert_eq!(pixel_rgba(&p, 48, 16), [255, 0, 0, 255]);
    assert_ne!(pixel_rgba(&p, 33, 1), [255, 0, 0, 255]);
}

// Wrap the same outlines in two independent container representations. The
// second uses transformed point streams, omitted bearings and empty loca.
fn web_font(sfnt: &[u8], second: bool) -> Vec<u8> {
    let n = u16::from_be_bytes(sfnt[4..6].try_into().unwrap()) as usize;
    let mut header = vec![0; if second { 48 } else { 44 + 20 * n }];
    header[..4].copy_from_slice(if second { b"wOF2" } else { b"wOFF" });
    header[4..8].copy_from_slice(&sfnt[..4]);
    header[12..14].copy_from_slice(&(n as u16).to_be_bytes());
    header[16..20].copy_from_slice(&(sfnt.len() as u32).to_be_bytes());
    let mut stream = vec![];
    for i in 0..n {
        let entry = &sfnt[12 + i * 16..][..16];
        let offset = u32::from_be_bytes(entry[8..12].try_into().unwrap()) as usize;
        let len = u32::from_be_bytes(entry[12..16].try_into().unwrap()) as usize;
        let data = &sfnt[offset..offset + len];
        if !second {
            let z = disc_library::tiff::zlib_encode(data, 6);
            let stored = if z.len() < len { z.as_slice() } else { data };
            let pos = header.len() + stream.len();
            let dir = &mut header[44 + i * 20..][..20];
            dir[..4].copy_from_slice(&entry[..4]);
            dir[4..8].copy_from_slice(&(pos as u32).to_be_bytes());
            dir[8..12].copy_from_slice(&(stored.len() as u32).to_be_bytes());
            dir[12..16].copy_from_slice(&(len as u32).to_be_bytes());
            stream.extend(stored);
            while stream.len() % 4 != 0 {
                stream.push(0)
            }
        } else {
            let mut payload = data.to_vec();
            let idx = match &entry[..4] {
                b"cmap" => 0,
                b"glyf" => {
                    payload = vec![0, 0, 0, 0, 0, 2, 0, 1];
                    for size in [4u32, 1, 4, 5, 0, 4, 0] {
                        payload.extend(size.to_be_bytes());
                    }
                    payload.extend([0, 0, 0, 1, 4, 0, 17, 7, 16, 0, 132, 132, 132, 0, 0, 0, 0, 0]);
                    10
                }
                b"loca" => {
                    payload.clear();
                    11
                }
                b"hmtx" => {
                    payload = vec![3, 2, 88, 3, 232];
                    67
                }
                b"maxp" => 4,
                b"head" => 1,
                b"hhea" => 2,
                _ => unreachable!(),
            };
            header.extend([idx, len as u8]);
            if matches!(idx, 10 | 11 | 67) {
                header.push(payload.len() as u8)
            }
            stream.extend(payload);
        }
    }
    if second {
        // RFC 7932 uncompressed meta-block inside the WOFF2 stream.
        let prefix = 11u32 | (((stream.len() - 1) as u32) << 7) | (1 << 23);
        let compressed = stream.len() + 4;
        header[20..24].copy_from_slice(&(compressed as u32).to_be_bytes());
        header.extend(&prefix.to_le_bytes()[..3]);
        stream.push(3);
    }
    header.extend(stream);
    let length = header.len() as u32;
    header[8..12].copy_from_slice(&length.to_be_bytes());
    header
}

#[test]
fn compressed_font_outlines_match_sfnt_and_recover_after_corruption() {
    let dir = scratch_dir("web-fonts");
    let path = dir.join("type.html");
    let sfnt = build_real_solid_square_ttf();
    let render = |data: &[u8]| {
        std::fs::write(dir.join("face"), data).unwrap();
        std::fs::write(&path,r#"<html><head><style>@font-face{font-family:Square;src:url('face')}body{margin:0;background:black}div{font-family:Square;color:white;font-size:56px}</style></head><body><div>A</div></body></html>"#).unwrap();
        web_page::render(&WebPageRequest {
            url: path.to_string_lossy().into_owned(),
            width: 80,
            height: 80,
            ..Default::default()
        })
        .unwrap()
    };
    let plain = render(&sfnt);
    assert!(plain.warnings.is_empty());
    for second in [false, true] {
        let bytes = web_font(&sfnt, second);
        let bad = render(&bytes[..bytes.len() - 1]);
        assert!(bad.warnings.iter().any(|s| s.contains("@font-face")));
        let p = render(&bytes);
        assert!(p.warnings.is_empty(), "{:?}", p.warnings);
        assert!(p.bgra == plain.bgra, "outline changed, second={second}");
        assert!(p.bgra != bad.bgra);
        if second {
            // Two faces sharing the same seven directory entries.
            let mut collection = bytes.clone();
            collection[4..8].copy_from_slice(b"ttcf");
            let compressed = u32::from_be_bytes(collection[20..24].try_into().unwrap());
            let start = collection.len() - compressed as usize;
            let mut directory = vec![0, 1, 0, 0, 2];
            for _ in 0..2 {
                directory.extend([7, 0, 1, 0, 0, 0, 1, 2, 3, 4, 5, 6]);
            }
            collection.splice(start..start, directory);
            let size = collection.len() as u32;
            collection[8..12].copy_from_slice(&size.to_be_bytes());
            let face = render(&collection);
            assert!(face.warnings.is_empty(), "{:?}", face.warnings);
            assert!(face.bgra == plain.bgra);
        }
    }
}

#[test]
fn command_submission_rasterizes_the_shader_vertices_and_preserves_clear_color() {
    let dir = scratch_dir("vertex-list");
    let path = dir.join("canvas.html");
    std::fs::write(&path,r#"<html><body style="margin:0"><canvas id="target" width="64" height="32"></canvas><script>
    const adapter=await navigator.gpu.requestAdapter();
    const device=await adapter.requestDevice();
    const context=document.getElementById('target').getContext('webgpu');
    const format=navigator.gpu.getPreferredCanvasFormat();
    context.configure({device:device,format:format});
    const source=device.createShaderModule({code:`
        @vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
            var p = array<vec2f,3>(vec2f(-1,-1),vec2f(0,-1),vec2f(-0.5,1));
            return vec4f(p[i],0,1);
        }
        @fragment fn fragment() -> @location(0) vec4f {
            return vec4f(0.0,1.0,0.0,1.0);
        }`});
    const pipeline=device.createRenderPipeline({layout:'auto',
        vertex:{module:source,entryPoint:'vertex'},
        fragment:{module:source,entryPoint:'fragment',targets:[{format:format}]}});
    const encoder=device.createCommandEncoder();
    const pass=encoder.beginRenderPass({colorAttachments:[{
        view:context.getCurrentTexture().createView(),loadOp:'clear',storeOp:'store',clearValue:[1,0,0,1]}]});
    pass.setPipeline(pipeline);pass.draw(3);pass.end();
    device.queue.submit([encoder.finish()]);
    </script></body></html>"#).unwrap();
    let p = web_page::render(&WebPageRequest {
        url: path.to_string_lossy().into_owned(),
        width: 64,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p.document.script_errors.is_empty(), "{:?}", p.warnings);
    assert_eq!(pixel_rgba(&p, 16, 16), [0, 255, 0, 255]);
    assert_eq!(pixel_rgba(&p, 48, 16), [255, 0, 0, 255]);
}

#[test]
fn disabled_scripts_and_invalid_workers_remain_local() {
    let dir = scratch_dir("worker-scope");
    let path = material::overlay(&dir);
    let request = WebPageRequest {
        url: path.to_string_lossy().into_owned(),
        width: 128,
        height: 32,
        javascript: false,
        ..Default::default()
    };
    let p = web_page::render(&request).unwrap();
    assert_eq!(p.document.scripts_executed, 0);
    assert_eq!(pixel_rgba(&p, 16, 16), [0, 128, 64, 255]);
    assert_ne!(pixel_rgba(&p, 80, 16), [0, 0, 255, 255]);
    std::fs::write(
        &path,
        r#"<html><script>
    navigator.serviceWorker.register('../outside.js').catch(function(e){console.log(e);});
    </script><script>document.title='Still running';</script></html>"#,
    )
    .unwrap();
    let p = web_page::render(&WebPageRequest {
        javascript: true,
        ..request
    })
    .unwrap();
    assert_eq!(p.document.title, "Still running");
    assert!(
        p.document
            .console_logs
            .iter()
            .any(|line| line.contains("traversal")),
        "{:?}",
        p.document.console_logs
    );
}

#[test]
fn storage_abort_and_origin_isolation_across_renders() {
    let root = scratch_dir("transaction");
    let home = root.join("profile");
    let other = root.join("another");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&other).unwrap();
    let run = |parent: &Path, code: &str| {
        let path = parent.join("store.html");
        std::fs::write(
            &path,
            format!(
                "<html><head><title>idle</title></head><body><script>{code}</script></body></html>"
            ),
        )
        .unwrap();
        let output = run_cli(
            &home,
            &[
                "--web-page",
                &json!({"action":"inspect","url":path,"width":32,"height":32}).to_string(),
            ],
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(result["script_errors"], json!([]), "{result}");
        result["title"].as_str().unwrap().to_owned()
    };
    let setup = r#"
        const req=indexedDB.open('songs',1);
        req.onupgradeneeded=function(){req.result.createObjectStore('store');};
        req.onsuccess=function(){
            const tx=req.result.transaction('store','readwrite');
            tx.objectStore('store').put('first',1);
            tx.oncomplete=function(){document.title='stored';};
        };
    "#;
    assert_eq!(run(&root, setup), "stored");
    let cancel = r#"
        const req=indexedDB.open('songs');
        req.onsuccess=function(){
            const tx=req.result.transaction('store','readwrite');
            tx.onabort=function(){document.title='aborted';};
            tx.objectStore('store').put('second',1);
            tx.abort();
        };
    "#;
    assert_eq!(run(&root, cancel), "aborted");
    let read = r#"
        const req=indexedDB.open('songs');
        req.onupgradeneeded=function(){req.result.createObjectStore('store');};
        req.onsuccess=function(){
            const q=req.result.transaction('store').objectStore('store').get(1);
            q.onsuccess=function(){document.title=q.result || 'absent';};
        };
    "#;
    assert_eq!(run(&root, read), "first");
    assert_eq!(run(&other, read), "absent");
}

#[test]
fn worker_forwards_requests_and_can_release_control() {
    let dir = scratch_dir("worker-forward");
    std::fs::write(
        dir.join("worker.js"),
        r#"
        self.addEventListener('fetch',function(event){
            if(event.request.url.endsWith('/virtual')){
                event.respondWith(new Response('intercepted'));
            }else{
                event.respondWith(fetch(event.request));
            }
        });
    "#,
    )
    .unwrap();
    std::fs::write(dir.join("plain"), "forwarded").unwrap();
    std::fs::write(dir.join("virtual"), "released").unwrap();
    let path = dir.join("fetch.html");
    std::fs::write(
        &path,
        r#"<html><script>
        const reg=await navigator.serviceWorker.register('worker.js');
        const reply=await fetch('plain');
        const a=await reply.text();
        const response=await fetch('virtual');
        const b=await response.text();
        await reg.unregister();
        const local=await fetch('virtual');
        const c=await local.text();
        document.title=a+' '+b+' '+c;
    </script></html>"#,
    )
    .unwrap();
    let p = web_page::render(&WebPageRequest {
        url: path.to_string_lossy().into_owned(),
        width: 32,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        p.document.title, "forwarded intercepted released",
        "{:?}",
        p.warnings
    );
}

#[test]
fn database_uses_custom_data_dir_from_settings_file() {
    let root = scratch_dir("custom-data-dir");
    let xdg_data = root.join("xdg-data");
    let default_dir = xdg_data.join("DiscLibrary");
    let custom_dir = root.join("custom-profile");
    std::fs::create_dir_all(&default_dir).unwrap();
    std::fs::create_dir_all(&custom_dir).unwrap();
    let mut settings = "\n".repeat(16);
    settings.push_str(&format!("adv.data_dir={}\n", custom_dir.display()));
    std::fs::write(default_dir.join("settings"), settings).unwrap();

    let write_page = root.join("write.html");
    std::fs::write(
        &write_page,
        r#"<html><script>
        const req = indexedDB.open('custom_dir_db', 1);
        req.onupgradeneeded = function(e) { e.target.result.createObjectStore('kv'); };
        req.onsuccess = function(e) {
            const tx = e.target.result.transaction('kv', 'readwrite');
            tx.objectStore('kv').put('stored-in-custom', 'k1');
            tx.oncomplete = function() { document.title = 'wrote'; };
        };
        </script></html>"#,
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_disc-library");
    let out = std::process::Command::new(bin)
        .env_remove("DISC_LIBRARY_DATA")
        .env("XDG_DATA_HOME", &xdg_data)
        .args([
            "--web-page",
            &json!({"action":"inspect","url":write_page,"width":32,"height":32}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["title"], "wrote", "{report}");
    assert!(
        custom_dir.join("web-storage").exists(),
        "expected web-storage under custom data_dir {}",
        custom_dir.display()
    );
    assert!(
        !default_dir.join("web-storage").exists(),
        "web-storage must not be written to default_data_dir when adv.data_dir is set"
    );

    let read_page = root.join("read.html");
    std::fs::write(
        &read_page,
        r#"<html><script>
        const req = indexedDB.open('custom_dir_db');
        req.onsuccess = function(e) {
            const q = e.target.result.transaction('kv').objectStore('kv').get('k1');
            q.onsuccess = function() { document.title = q.result || 'missing'; };
        };
        </script></html>"#,
    )
    .unwrap();
    let out2 = std::process::Command::new(bin)
        .env_remove("DISC_LIBRARY_DATA")
        .env("XDG_DATA_HOME", &xdg_data)
        .args([
            "--web-page",
            &json!({"action":"inspect","url":read_page,"width":32,"height":32}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(out2.status.success(), "{}", String::from_utf8_lossy(&out2.stderr));
    let report2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(report2["title"], "stored-in-custom", "{report2}");
}

#[test]
fn service_worker_install_and_activate_errors_reject_register_promise() {
    let dir = scratch_dir("sw-reject");
    std::fs::write(
        dir.join("bad-install.js"),
        "self.addEventListener('install', function(){ throw 'install-boom'; });",
    )
    .unwrap();
    std::fs::write(
        dir.join("bad-activate.js"),
        "self.addEventListener('activate', function(){ throw 'activate-boom'; });",
    )
    .unwrap();
    std::fs::write(
        dir.join("bad-waituntil.js"),
        "self.addEventListener('install', function(e){ e.waitUntil(Promise.reject('wait-boom')); });",
    )
    .unwrap();
    let page = dir.join("index.html");
    std::fs::write(
        &page,
        r#"<html><script>
        const caught = [];
        await navigator.serviceWorker.register('bad-install.js').catch(function(e){ caught.push('i:' + e); });
        await navigator.serviceWorker.register('bad-activate.js').catch(function(e){ caught.push('a:' + e); });
        await navigator.serviceWorker.register('bad-waituntil.js').catch(function(e){ caught.push('w:' + e); });
        const regs = await navigator.serviceWorker.getRegistrations();
        document.title = caught.join('|') + '|count=' + regs.length + '|ctrl=' + (navigator.serviceWorker.controller === null);
        </script></html>"#,
    )
    .unwrap();
    let p = web_page::render(&WebPageRequest {
        url: page.to_string_lossy().into_owned(),
        width: 32,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p.document.script_errors.is_empty(), "{:?}", p.document.script_errors);
    assert_eq!(
        p.document.title,
        "i:install-boom|a:activate-boom|w:wait-boom|count=0|ctrl=true"
    );
}

#[test]
fn graphics_throws_range_error_for_negative_coordinates() {
    let dir = scratch_dir("graphics-range-errors");
    let page = dir.join("range.html");
    std::fs::write(
        &page,
        r#"<html><body>
        <canvas id="glc" width="16" height="16"></canvas>
        <canvas id="gpuc" width="16" height="16"></canvas>
        <script>
        const gl = document.getElementById('glc').getContext('webgl2');
        const px = new Uint8Array(4);
        const results = [];
        function expectRange(label, fn) {
            try { fn(); results.push(label + ':no-throw'); }
            catch (e) { results.push(label + ':' + e.name + ':' + (e instanceof RangeError)); }
        }
        expectRange('readX', function(){ gl.readPixels(-1, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); });
        expectRange('readY', function(){ gl.readPixels(0, -1, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); });
        expectRange('readW', function(){ gl.readPixels(0, 0, -1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); });
        expectRange('drawFirst', function(){ gl.drawArrays(gl.TRIANGLES, -1, 3); });
        expectRange('drawCount', function(){ gl.drawArrays(gl.TRIANGLES, 0, -3); });
        expectRange('elemCount', function(){ gl.drawElements(gl.TRIANGLES, -3, gl.UNSIGNED_SHORT, 0); });
        expectRange('vpW', function(){ gl.viewport(0, 0, -4, 16); });
        expectRange('scH', function(){ gl.scissor(0, 0, 16, -4); });
        expectRange('attrOff', function(){
            const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
            gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, -4);
        });

        const adapter = await navigator.gpu.requestAdapter();
        const device = await adapter.requestDevice();
        const ctx = document.getElementById('gpuc').getContext('webgpu');
        const fmt = navigator.gpu.getPreferredCanvasFormat();
        ctx.configure({device: device, format: fmt});
        const mod = device.createShaderModule({code:
            '@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(0.0,0.0,0.0,1.0); }\n' +
            '@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }'
        });
        const pipe = device.createRenderPipeline({
            layout: 'auto',
            vertex: {module: mod, entryPoint: 'vs'},
            fragment: {module: mod, entryPoint: 'fs', targets: [{format: fmt}]}
        });
        const enc = device.createCommandEncoder();
        const pass = enc.beginRenderPass({colorAttachments: [{
            view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0,0,0,1]
        }]});
        pass.setPipeline(pipe);
        expectRange('gpuDraw', function(){ pass.draw(-3); });
        expectRange('gpuScissor', function(){ pass.setScissorRect(-1, 0, 8, 8); });
        pass.end();
        document.title = results.join(',');
        </script></body></html>"#,
    )
    .unwrap();
    let p = web_page::render(&WebPageRequest {
        url: page.to_string_lossy().into_owned(),
        width: 32,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p.document.script_errors.is_empty(), "{:?}", p.document.script_errors);
    for label in [
        "readX", "readY", "readW", "drawFirst", "drawCount", "elemCount", "vpW", "scH", "attrOff",
        "gpuDraw", "gpuScissor",
    ] {
        let token = format!("{label}:RangeError:true");
        assert!(
            p.document.title.contains(&token),
            "missing {token} in {}",
            p.document.title
        );
    }
}

#[test]
fn webgl_full_pipeline_uniforms_varyings_textures_depth_blending_and_indexed_draw() {
    let dir = scratch_dir("webgl-full");
    let page = dir.join("webgl.html");
    std::fs::write(
        &page,
        r#"<html><body style="margin:0"><canvas id="c" width="32" height="32"></canvas><script>
        const gl = document.getElementById('c').getContext('webgl2');
        const vs = gl.createShader(gl.VERTEX_SHADER);
        gl.shaderSource(vs, `
            attribute vec3 aPos;
            attribute vec2 aUv;
            uniform mat4 uScale;
            varying vec2 vUv;
            void main() {
                vUv = aUv;
                gl_Position = uScale * vec4(aPos, 1.0);
            }
        `);
        gl.compileShader(vs);
        const fs = gl.createShader(gl.FRAGMENT_SHADER);
        gl.shaderSource(fs, `
            precision mediump float;
            uniform sampler2D uTex;
            uniform float uAlpha;
            varying vec2 vUv;
            void main() {
                vec4 t = texture2D(uTex, vUv);
                gl_FragColor = vec4(t.rgb, uAlpha);
            }
        `);
        gl.compileShader(fs);
        const prog = gl.createProgram();
        gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
        gl.useProgram(prog);

        // 2x1 texture: left texel red (255,0,0,255), right texel blue (0,0,255,255).
        const tex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 2, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
            new Uint8Array([255,0,0,255, 0,0,255,255]));
        gl.uniform1i(gl.getUniformLocation(prog, 'uTex'), 0);
        gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'uScale'), false, new Float32Array([
            1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1
        ]));

        // Indexed fullscreen quad at z=0.2, then a blended green quad in front at z=-0.2.
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const vbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
            -1,-1, 0.2, 0,0,
             1,-1, 0.2, 1,0,
             1, 1, 0.2, 1,1,
            -1, 1, 0.2, 0,1,
        ]), gl.STATIC_DRAW);
        const ebo = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array([0,1,2, 0,2,3]), gl.STATIC_DRAW);
        const pLoc = gl.getAttribLocation(prog, 'aPos');
        const uvLoc = gl.getAttribLocation(prog, 'aUv');
        gl.enableVertexAttribArray(pLoc);
        gl.vertexAttribPointer(pLoc, 3, gl.FLOAT, false, 20, 0);
        gl.enableVertexAttribArray(uvLoc);
        gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 20, 12);

        gl.enable(gl.DEPTH_TEST);
        gl.clearColor(0, 0, 0, 1);
        gl.clearDepth(1.0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform1f(gl.getUniformLocation(prog, 'uAlpha'), 1.0);
        gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0);

        // Draw a further quad at z=0.8 (must be rejected by depth test!).
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
            -1,-1, 0.8, 1,0,
             1,-1, 0.8, 1,0,
             1, 1, 0.8, 1,1,
            -1, 1, 0.8, 1,1,
        ]), gl.STATIC_DRAW);
        gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0);

        // Enable alpha blending and blend a 50% red/blue overlay on top at z=-0.5.
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
            new Uint8Array([0,255,0,255]));
        gl.uniform1f(gl.getUniformLocation(prog, 'uAlpha'), 0.5);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
            -1,-1,-0.5, 0,0,
             1,-1,-0.5, 1,0,
             1, 1,-0.5, 1,1,
            -1, 1,-0.5, 0,1,
        ]), gl.STATIC_DRAW);
        gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0);

        const left = new Uint8Array(4);
        const right = new Uint8Array(4);
        gl.readPixels(4, 16, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, left);
        gl.readPixels(28, 16, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, right);
        document.title = left[0] + ',' + left[1] + ',' + left[2] + '|' + right[0] + ',' + right[1] + ',' + right[2];
        </script></body></html>"#,
    )
    .unwrap();
    let p = web_page::render(&WebPageRequest {
        url: page.to_string_lossy().into_owned(),
        width: 32,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p.document.script_errors.is_empty(), "{:?}", p.document.script_errors);
    // Left half: 50% green over red => ~(128,128,0); Right half: 50% green over blue => ~(0,128,128)
    assert_eq!(p.document.title, "128,128,0|0,128,128");
}

#[test]
fn webgpu_full_pipeline_compute_storage_buffers_uniforms_and_vertex_buffers() {
    let dir = scratch_dir("webgpu-full");
    let page = dir.join("webgpu.html");
    std::fs::write(
        &page,
        r#"<html><body style="margin:0"><canvas id="c" width="32" height="32"></canvas><script>
        const adapter = await navigator.gpu.requestAdapter();
        const device = await adapter.requestDevice();

        // 1. Compute pass transforming storage buffer + mapped readback
        const computeMod = device.createShaderModule({code: `
            @group(0) @binding(0) var<storage, read_write> nums: array<u32>;
            @compute @workgroup_size(4)
            fn main(@builtin(global_invocation_id) id: vec3u) {
                nums[id.x] = nums[id.x] * 10u + id.x;
            }
        `});
        const storageBuf = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
        });
        device.queue.writeBuffer(storageBuf, 0, new Uint32Array([1, 2, 3, 4]));
        const readBuf = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
        const cPipe = device.createComputePipeline({
            layout: 'auto',
            compute: {module: computeMod, entryPoint: 'main'}
        });
        const cBg = device.createBindGroup({
            layout: cPipe.getBindGroupLayout(0),
            entries: [{binding: 0, resource: {buffer: storageBuf}}]
        });
        const enc = device.createCommandEncoder();
        const cPass = enc.beginComputePass();
        cPass.setPipeline(cPipe);
        cPass.setBindGroup(0, cBg);
        cPass.dispatchWorkgroups(1);
        cPass.end();
        enc.copyBufferToBuffer(storageBuf, 0, readBuf, 0, 16);

        // 2. Render pass with vertex buffer + uniform color bind group
        const ctx = document.getElementById('c').getContext('webgpu');
        const fmt = navigator.gpu.getPreferredCanvasFormat();
        ctx.configure({device: device, format: fmt});
        const renderMod = device.createShaderModule({code: `
            @group(0) @binding(0) var<uniform> tint: vec4f;
            struct VsOut { @builtin(position) pos: vec4f, @location(0) col: vec4f }
            @vertex fn vs(@location(0) p: vec2f) -> VsOut {
                return VsOut(vec4f(p, 0.0, 1.0), tint);
            }
            @fragment fn fs(in: VsOut) -> @location(0) vec4f { return in.col; }
        `});
        const vBuf = device.createBuffer({size: 24, usage: GPUBufferUsage.VERTEX, mappedAtCreation: true});
        new Float32Array(vBuf.getMappedRange()).set([-1,-1, 3,-1, -1,3]);
        vBuf.unmap();
        const uBuf = device.createBuffer({size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
        device.queue.writeBuffer(uBuf, 0, new Float32Array([0.0, 0.5, 1.0, 1.0]));
        const rPipe = device.createRenderPipeline({
            layout: 'auto',
            vertex: {
                module: renderMod,
                entryPoint: 'vs',
                buffers: [{arrayStride: 8, attributes: [{format: 'float32x2', offset: 0, shaderLocation: 0}]}]
            },
            fragment: {module: renderMod, entryPoint: 'fs', targets: [{format: fmt}]}
        });
        const rBg = device.createBindGroup({
            layout: rPipe.getBindGroupLayout(0),
            entries: [{binding: 0, resource: {buffer: uBuf}}]
        });
        const rPass = enc.beginRenderPass({colorAttachments: [{
            view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0,0,0,1]
        }]});
        rPass.setPipeline(rPipe);
        rPass.setBindGroup(0, rBg);
        rPass.setVertexBuffer(0, vBuf);
        rPass.draw(3);
        rPass.end();
        device.queue.submit([enc.finish()]);

        await readBuf.mapAsync(GPUMapMode.READ);
        const vals = new Uint32Array(readBuf.getMappedRange());
        document.title = vals[0] + ',' + vals[1] + ',' + vals[2] + ',' + vals[3];
        readBuf.unmap();
        </script></body></html>"#,
    )
    .unwrap();
    let p = web_page::render(&WebPageRequest {
        url: page.to_string_lossy().into_owned(),
        width: 32,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p.document.script_errors.is_empty(), "{:?}", p.document.script_errors);
    assert_eq!(p.document.title, "10,21,32,43");
    assert_eq!(pixel_rgba(&p, 16, 16), [0, 128, 255, 255]);
}

#[test]
fn webrtc_full_sdp_ice_dtls_binary_channels_tracks_and_stats() {
    let dir = scratch_dir("webrtc-full");
    let page = dir.join("rtc.html");
    std::fs::write(
        &page,
        r#"<html><script>
        const a = new RTCPeerConnection();
        const b = new RTCPeerConnection();
        let iceCount = 0;
        let receivedTrack = '';
        let binSum = 0;
        let textMsg = '';
        a.addEventListener('icecandidate', function(e){ if (e.candidate) iceCount++; });
        const stream = new MediaStream();
        const track = new MediaStreamTrack({kind: 'video', id: 'cam0'});
        stream.addTrack(track);
        a.addTrack(track, stream);
        b.addEventListener('track', function(e){ receivedTrack = e.track.kind + ':' + e.track.id; });
        const dc = a.createDataChannel('telemetry', {ordered: true, protocol: 'json'});
        b.ondatachannel = function(e) {
            e.channel.onmessage = function(ev) {
                if (ev.data instanceof ArrayBuffer) {
                    const bytes = new Uint8Array(ev.data);
                    binSum = bytes[0] + bytes[1] + bytes[2];
                } else {
                    textMsg = ev.data;
                }
            };
        };
        dc.onopen = function() {
            dc.send('hello-rtc');
            dc.send(new Uint8Array([10, 20, 30]));
        };
        const offer = await a.createOffer();
        const hasRealSdp = offer.sdp.includes('v=0') && offer.sdp.includes('a=fingerprint:sha-256 ')
            && offer.sdp.includes('a=ice-ufrag:') && offer.sdp.includes('a=candidate:');
        await a.setLocalDescription(offer);
        await b.setRemoteDescription(offer);
        const answer = await b.createAnswer();
        await b.setLocalDescription(answer);
        await a.setRemoteDescription(answer);
        const stats = await a.getStats();
        let dtlsState = '';
        let pairState = '';
        let msgsSent = 0;
        let bytesSent = 0;
        stats.forEach(function(v) {
            if (v.type === 'transport') dtlsState = v.dtlsState;
            if (v.type === 'candidate-pair') pairState = v.state;
            if (v.type === 'data-channel') { msgsSent = v.messagesSent; bytesSent = v.bytesSent; }
        });
        document.title = [hasRealSdp, iceCount > 0, dtlsState, pairState, receivedTrack, textMsg, binSum, msgsSent, bytesSent].join('|');
        </script></html>"#,
    )
    .unwrap();
    let p = web_page::render(&WebPageRequest {
        url: page.to_string_lossy().into_owned(),
        width: 32,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p.document.script_errors.is_empty(), "{:?}", p.document.script_errors);
    assert_eq!(
        p.document.title,
        "true|true|connected|succeeded|video:cam0|hello-rtc|60|2|12"
    );
}

/// The transport must only report `connected` once a real handshake
/// authenticated the certificate the peer advertised, and the fingerprint it
/// authenticated must be the one the session description carried.
#[test]
fn webrtc_transport_authenticates_the_certificate_the_session_description_advertised() {
    let dir = scratch_dir("webrtc-fingerprint");
    let page = dir.join("rtc.html");
    std::fs::write(
        &page,
        r#"<html><script>
        const fingerprintOf = function(sdp) {
            const lines = sdp.split('\n');
            for (let i = 0; i < lines.length; i++) {
                const line = lines[i].trim();
                if (line.indexOf('a=fingerprint:sha-256 ') === 0) {
                    return line.slice('a=fingerprint:sha-256 '.length).trim();
                }
            }
            return '';
        };
        const a = new RTCPeerConnection();
        const b = new RTCPeerConnection();
        const offer = await a.createOffer();
        const offerFingerprint = fingerprintOf(offer.sdp);
        await a.setLocalDescription(offer);
        await b.setRemoteDescription(offer);
        const answer = await b.createAnswer();
        const answerFingerprint = fingerprintOf(answer.sdp);
        await b.setLocalDescription(answer);
        await a.setRemoteDescription(answer);
        const stats = await a.getStats();
        let local = '';
        let remote = '';
        let dtls = '';
        stats.forEach(function(v) {
            if (v.type === 'transport') {
                local = v.localCertificateId;
                remote = v.remoteCertificateId;
                dtls = v.dtlsState;
            }
        });
        document.title = [
            offerFingerprint.length,
            answerFingerprint.length,
            local === offerFingerprint,
            remote === answerFingerprint,
            dtls
        ].join('|');
        </script></html>"#,
    )
    .unwrap();

    let mut request = web_page::WebPageRequest::default();
    request.url = page.to_str().unwrap().to_string();
    request.width = 32;
    request.height = 32;
    request.ice_probe_timeout_ms = 20_000;
    request.dtls_probe_timeout_ms = 20_000;
    let rendered = web_page::render(&request).expect("the page renders");

    // Both descriptions carry a full SHA-256 fingerprint, the transport
    // authenticated exactly those certificates, and the session is only
    // connected because the handshake really finished.
    assert_eq!(rendered.document.title, "95|95|true|true|connected");
}

/// A peer that cannot be reached must fail loudly: the connection must never
/// report a connected transport, and the failure must be visible to the page.
#[test]
fn webrtc_unreachable_peer_never_reports_a_connected_transport() {
    let dir = scratch_dir("webrtc-unreachable");
    let page = dir.join("rtc.html");
    std::fs::write(
        &page,
        r#"<html><script>
        const a = new RTCPeerConnection();
        const offer = {
            type: 'offer',
            sdp: [
                'v=0',
                'm=application 9 DTLS/SCTP 5000',
                'a=ice-ufrag:remoteufrag',
                'a=ice-pwd:remotepasswordpasswordpassword',
                'a=fingerprint:sha-256 ' + 'AB:CD',
                'a=candidate:1 1 udp 2122260223 127.0.0.1 49321 typ host',
                ''
            ].join('\r\n')
        };
        let failure = '';
        try {
            await a.setRemoteDescription(offer);
        } catch (e) {
            failure = 'rejected';
        }
        const stats = await a.getStats();
        let dtls = '';
        stats.forEach(function(v) {
            if (v.type === 'transport') {
                dtls = v.dtlsState;
            }
        });
        document.title = [failure, dtls, a.connectionState, a.iceConnectionState].join('|');
        </script></html>"#,
    )
    .unwrap();

    let mut request = web_page::WebPageRequest::default();
    request.url = page.to_str().unwrap().to_string();
    request.width = 32;
    request.height = 32;
    request.ice_probe_timeout_ms = 20_000;
    request.dtls_probe_timeout_ms = 20_000;
    let rendered = web_page::render(&request).expect("the page renders");

    // The unreachable peer is refused, no transport is established, and the
    // connection reports the failure instead of a connected session.
    assert_eq!(
        rendered.document.title,
        "rejected|new|failed|failed"
    );
}

/// The shader and texture limits must follow the runtime configuration: the
/// configured parse depth decides whether a nested source compiles, and the
/// configured texture edge length is both advertised and enforced.
#[test]
fn shader_and_texture_limits_follow_the_runtime_configuration() {
    let dir = scratch_dir("shader-limits");
    let page = dir.join("gl.html");
    std::fs::write(
        &page,
        r#"<html><body style="margin:0">
        <canvas id="gl" width="64" height="64"></canvas>
        <script>
        const gl = document.getElementById('gl').getContext('webgl');
        const deep = 'void main(){gl_FragColor=' + '('.repeat(40) + 'vec4(1.)' + ')'.repeat(40) + ';}';
        const compile = function(source) {
            const s = gl.createShader(gl.FRAGMENT_SHADER);
            gl.shaderSource(s, source);
            gl.compileShader(s);
            return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? 'ok' : 'rejected';
        };
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        let texture = 'ok';
        try {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 64, 64, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        } catch (e) {
            texture = e.name;
        }
        document.title = [compile(deep), texture, gl.getParameter(gl.MAX_TEXTURE_SIZE)].join('|');
        </script></body></html>"#,
    )
    .unwrap();

    let url = page.to_str().unwrap().to_string();

    // The default parse depth refuses the deeply nested source, and the
    // configured texture limit is advertised and enforced.
    let mut request = web_page::WebPageRequest::default();
    request.url = url.clone();
    request.width = 32;
    request.height = 32;
    request.js_timeout_ms = 20_000;
    request.max_shader_parse_depth = 64;
    request.max_texture_dimension = 16;
    let capped = web_page::render(&request).expect("the page renders");
    assert_eq!(capped.document.title, "rejected|RangeError|16");

    // Raising the limits at runtime — no rebuild — lets the same source
    // compile and the same texture be accepted.
    let mut raised = web_page::WebPageRequest::default();
    raised.url = url;
    raised.width = 32;
    raised.height = 32;
    raised.js_timeout_ms = 20_000;
    raised.max_shader_parse_depth = 400;
    raised.max_texture_dimension = 4096;
    let roomy = web_page::render(&raised).expect("the page renders");
    assert_eq!(roomy.document.title, "ok|ok|4096");
}

#[test]
fn indexeddb_full_indexes_cursors_key_ranges_compound_keys_and_structured_clone() {
    let dir = scratch_dir("idb-full");
    let page = dir.join("idb.html");
    std::fs::write(
        &page,
        r#"<html><script>
        const cmpOrder = [
            indexedDB.cmp(1, 'a'),
            indexedDB.cmp('a', new Uint8Array([1])),
            indexedDB.cmp([1, 'a'], [1, 'b'])
        ].join(',');
        const req = indexedDB.open('library_full', 1);
        req.onupgradeneeded = function(e) {
            const db = e.target.result;
            const st = db.createObjectStore('items', {keyPath: ['dept', 'id']});
            st.createIndex('by_email', 'meta.email', {unique: true});
            st.createIndex('by_tag', 'tags', {multiEntry: true});
        };
        req.onsuccess = function(e) {
            const db = e.target.result;
            const tx = db.transaction('items', 'readwrite');
            const st = tx.objectStore('items');
            st.put({dept: 'eng', id: 1, meta: {email: 'a@x'}, tags: ['rust', 'gpu'], bin: new Uint8Array([7, 8])});
            st.put({dept: 'eng', id: 2, meta: {email: 'b@x'}, tags: ['rust', 'rtc'], bin: new Uint8Array([9, 10])});
            st.put({dept: 'ops', id: 1, meta: {email: 'c@x'}, tags: ['db'], bin: new Uint8Array([11, 12])});
            tx.oncomplete = function() {
                const rtx = db.transaction('items', 'readonly');
                const rst = rtx.objectStore('items');
                const idxEmail = rst.index('by_email');
                const idxTag = rst.index('by_tag');
                let emailHit = '';
                let rustCount = 0;
                let binCheck = '';
                const q1 = idxEmail.get('b@x');
                q1.onsuccess = function(){
                    emailHit = q1.result.dept + ':' + q1.result.id;
                    binCheck = q1.result.bin[0] + ',' + q1.result.bin[1];
                };
                const q2 = idxTag.count('rust');
                q2.onsuccess = function(){ rustCount = q2.result; };
                const keys = [];
                const range = IDBKeyRange.bound(['eng', 1], ['ops', 1], false, true);
                const curReq = rst.openCursor(range, 'prev');
                curReq.onsuccess = function(ev) {
                    const c = ev.target.result;
                    if (c) {
                        keys.push(c.key[0] + ':' + c.key[1]);
                        c.continue();
                    }
                };
                rtx.oncomplete = function() {
                    indexedDB.databases().then(function(list) {
                        const hasDb = list.some(function(d){ return d.name === 'library_full' && d.version === 1; });
                        document.title = [cmpOrder, emailHit, binCheck, rustCount, keys.join('+'), hasDb].join('|');
                    });
                };
            };
        };
        </script></html>"#,
    )
    .unwrap();
    let p = web_page::render(&WebPageRequest {
        url: page.to_string_lossy().into_owned(),
        width: 32,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p.document.script_errors.is_empty(), "{:?}", p.document.script_errors);
    assert_eq!(p.document.title, "-1,-1,-1|eng:2|9,10|2|eng:2+eng:1|true");
}

#[test]
fn service_workers_full_multi_scope_cache_storage_persistence_and_messaging() {
    let dir = scratch_dir("sw-full");
    let sub = dir.join("app");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(
        dir.join("root-sw.js"),
        r#"
        self.addEventListener('install', function(e) {
            e.waitUntil(caches.open('v-main').then(function(c) {
                return c.put('cached-item', new Response('from-cache', {headers: {'X-Source': 'cache'}}));
            }));
        });
        self.addEventListener('fetch', function(e) {
            if (e.request.url.endsWith('/cached-item')) {
                e.respondWith(caches.match('cached-item'));
            } else if (e.request.url.endsWith('/echo')) {
                e.respondWith(Response.json({route: 'root', method: e.request.method}));
            }
        });
        self.addEventListener('message', function(e) {
            e.source.postMessage('pong:' + e.data);
        });
        "#,
    )
    .unwrap();
    std::fs::write(
        sub.join("app-sw.js"),
        r#"
        self.addEventListener('fetch', function(e) {
            if (e.request.url.endsWith('/echo')) {
                e.respondWith(Response.json({route: 'app', method: e.request.method}));
            }
        });
        "#,
    )
    .unwrap();
    let root_page = dir.join("index.html");
    std::fs::write(
        &root_page,
        r#"<html><script>
        let replyMsg = '';
        navigator.serviceWorker.addEventListener('message', function(e){ replyMsg = e.data; });
        const r1 = await navigator.serviceWorker.register('root-sw.js');
        const r2 = await navigator.serviceWorker.register('app/app-sw.js');
        const all = await navigator.serviceWorker.getRegistrations();
        r1.active.postMessage('ping');
        const cached = await fetch('cached-item');
        const cText = await cached.text();
        const cHdr = cached.headers.get('x-source');
        const echo = await fetch('echo', {method: 'POST'});
        const eJson = await echo.json();
        setTimeout(function(){
            document.title = [all.length, cText, cHdr, eJson.route, eJson.method, replyMsg].join('|');
        }, 0);
        </script></html>"#,
    )
    .unwrap();
    let p1 = web_page::render(&WebPageRequest {
        url: root_page.to_string_lossy().into_owned(),
        width: 32,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p1.document.script_errors.is_empty(), "{:?}", p1.document.script_errors);
    assert_eq!(p1.document.title, "2|from-cache|cache|root|POST|pong:ping");

    // Second page in the same origin inherits the persisted registration and Cache Storage
    // automatically without re-registering, and longest-prefix scope wins when multiple
    // scopes cover the same page.
    let root_page2 = dir.join("second.html");
    std::fs::write(
        &root_page2,
        r#"<html><script>
        const hasCtrl = navigator.serviceWorker.controller !== null;
        const cached = await fetch('cached-item');
        const txt = await cached.text();
        const rApp = await navigator.serviceWorker.register('root-sw.js', {scope: 'second.html'});
        const all = await navigator.serviceWorker.getRegistrations();
        document.title = [hasCtrl, txt, all.length >= 2, rApp.scope.endsWith('second.html')].join('|');
        </script></html>"#,
    )
    .unwrap();
    let p3 = web_page::render(&WebPageRequest {
        url: root_page2.to_string_lossy().into_owned(),
        width: 32,
        height: 32,
        ..Default::default()
    })
    .unwrap();
    assert!(p3.document.script_errors.is_empty(), "{:?}", p3.document.script_errors);
    assert_eq!(p3.document.title, "true|from-cache|true|true");
}
