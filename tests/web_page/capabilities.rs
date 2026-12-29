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
    let mut input = json!({"action":"render","url":page,"width":128,"height":64,"output":cli,
 "required_capabilities":["webgl","webgpu","webrtc","object_embed","indexeddb","service_workers","woff","woff2"]});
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
