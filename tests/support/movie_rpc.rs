use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;

include!("movie_server.rs");

pub fn rpc_call(port: u16, key: &str, method: &str, params: Value) -> Value {
    rpc_reply(port, key, method, params)["result"].clone()
}

/// Call one JSON-RPC method and return the whole reply, so a refusal can
/// be read from the error member.
pub fn rpc_reply(port: u16, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server connects");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(60)))
        .expect("the read timeout sets");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("the request writes");
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .expect("the reply reads");
    serde_json::from_str(
        response
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("bad RPC reply: {response}"))
            .1,
    )
    .unwrap_or_else(|e| panic!("bad RPC reply: {e}: {response}"))
}

/// Call one operation over the RPC and return its structured content.
pub fn tool_call(port: u16, key: &str, name: &str, arguments: Value) -> Value {
    let result = rpc_call(
        port,
        key,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
    );
    assert_eq!(
        result["isError"],
        json!(false),
        "the tool call for {name} failed: {result}"
    );
    result["structuredContent"].clone()
}
