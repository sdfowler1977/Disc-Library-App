use serde_json::{json, Value};
#[path = "movie_server.rs"]
mod movie_server;
pub use movie_server::{enable_mcp_settings, start_serve};
pub fn rpc_call(port: u16, key: &str, method: &str, params: Value) -> Value {
    rpc_reply(port, key, method, params)["result"].clone()
}

/// Call one JSON-RPC method and return the whole reply, so a refusal can
/// be read from the error member.
pub fn rpc_reply(port: u16, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let response = movie_server::post(port, key, &body);
    serde_json::from_str(&response).unwrap_or_else(|e| panic!("bad RPC reply: {e}: {response}"))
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
