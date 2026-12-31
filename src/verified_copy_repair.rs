//! Compatibility route for the verified copy repair operation.
//!
//! The repair implementation and request validation live in `copy_repair` so
//! both operation names execute the same production path.

use serde_json::{json, Value};

pub const OPERATION: &str = "verified_copy_repair";

/// Route a verified repair request through the production copy repair engine.
pub fn operation(request: &Value) -> Result<Value, String> {
    let mut answer = crate::copy_repair::operation(request)?;
    if let Some(fields) = answer.as_object_mut() {
        fields.insert("operation".into(), json!(OPERATION));
    }
    Ok(answer)
}

#[cfg(test)]
mod tests;
