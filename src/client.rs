mod net;
use std::{env, path::Path, sync::atomic::AtomicBool};
fn main() -> Result<(), String> {
    let a = env::args().collect::<Vec<_>>();
    if a.len() == 2 && a[1] == "--discover" {
        println!("{}", disc_library::json::to_string_from_serde(&net::discover()?));
        return Ok(());
    }
    if a.len() < 3 {
        return Err("disc-client PEER [list | call TOOL JSON | render VIDEO NEW_MP4 WIDTH HEIGHT ENGINE DEVICE [BITRATE CLEANUP]]".into());
    }
    let c = net::Client::load(Path::new(&a[1]))?;
    let f = AtomicBool::new(false);
    match a[2].as_str() {
        "list" => {
            println!("{}", disc_library::json::to_string_from_serde(&c.rpc("initialize",serde_json::json!({"protocolVersion":"2025-11-25","clientInfo":{"name":"disc-client","version":net::VERSION},"capabilities":{}}))?));
            c.rpc("notifications/initialized", serde_json::json!({}))?;
            println!("{}", disc_library::json::to_string_from_serde(&c.rpc("tools/list", serde_json::json!({}))?))
        }
        "call" if a.len() == 5 => println!(
            "{}",
            disc_library::json::to_string_from_serde(&c.call(
                &a[3],
                disc_library::json::parse_str_to_serde(&a[4])?
            )?)
        ),
        "render" if a.len() == 9 || a.len()==11 => c.render(
            Path::new(&a[3]),
            Path::new(&a[4]),
            (
                a[5].parse().map_err(|_| "Width")?,
                a[6].parse().map_err(|_| "Height")?,
            ),
            &a[7],
            &a[8],
            if a.len()==11{Some((&a[9],&a[10]))}else{None},
            |p, v, t| {
                println!("{} {:.1}% {}", p, v * 100., t);
                Ok(())
            },
            &f,
            &f,
        )?,
        _ => return Err("Invalid arguments".into()),
    }
    Ok(())
}
