//! Bounded opt-in native KITT state handoff request envelope. The GPU model
//! owner validates checkpoint/layout/prefix and never opens caller-named files.
use serde::Deserialize;

pub const MAX_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_PREFILL_TOKENS: usize = 8192;
pub const MAX_DECODE_TOKENS: usize = 256;
const ENVELOPE_RESERVE: usize = 4096;

pub fn payload_cap(http_limit: usize) -> usize {
    (http_limit.saturating_sub(ENVELOPE_RESERVE) / 4 * 3).min(MAX_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation { Descriptor, Export, Import, Prefill, Decode }

pub fn route(path: &str) -> Option<Operation> {
    match path {
        "/v1/kitt/state/descriptor" => Some(Operation::Descriptor),
        "/v1/kitt/state/export" => Some(Operation::Export),
        "/v1/kitt/state/import" => Some(Operation::Import),
        "/v1/kitt/state/prefill" => Some(Operation::Prefill),
        "/v1/kitt/state/decode" => Some(Operation::Decode),
        _ => None,
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub model: String,
    pub model_fingerprint: String,
    pub slot: Option<usize>,
    pub layout_fingerprint: Option<String>,
    pub prefix_sha256: Option<String>,
    pub state: Option<String>,
    pub tokens: Option<Vec<u32>>,
    pub anchor: Option<u32>,
    pub max_tokens: Option<usize>,
}

impl Request {
    pub fn parse(operation: Operation, bytes: &[u8], cap: usize) -> anyhow::Result<Self> {
        use anyhow::ensure;
        ensure!(bytes.len() <= cap.saturating_add(2) / 3 * 4 + ENVELOPE_RESERVE + MAX_PREFILL_TOKENS * 11, "body exceeds handoff limit");
        let request: Self = serde_json::from_slice(bytes)?;
        ensure!(!request.model.is_empty() && request.model.len() <= 1024
            && !request.model_fingerprint.is_empty() && request.model_fingerprint.len() <= 128, "invalid model identity");
        let bounded = |value: &Option<String>| value.as_ref().is_some_and(|v| v.len() == 64 && v.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        let slot_ok = request.slot == Some(0);
        let no_tokens = request.tokens.is_none() && request.anchor.is_none() && request.max_tokens.is_none();
        let valid = match operation {
            Operation::Descriptor => slot_ok && request.layout_fingerprint.is_none() && request.prefix_sha256.is_none() && request.state.is_none() && no_tokens,
            Operation::Export => slot_ok && bounded(&request.layout_fingerprint) && bounded(&request.prefix_sha256) && request.state.is_none() && no_tokens,
            Operation::Import => request.slot.is_none() && bounded(&request.layout_fingerprint) && bounded(&request.prefix_sha256)
                && request.state.as_ref().is_some_and(|v| !v.is_empty() && v.len() <= (cap.saturating_add(2) / 3 * 4)) && no_tokens,
            Operation::Prefill | Operation::Decode => slot_ok && bounded(&request.layout_fingerprint) && request.state.is_none()
                && request.tokens.as_ref().is_some_and(|v| !v.is_empty() && v.len() <= MAX_PREFILL_TOKENS) && request.anchor.is_some()
                && if operation == Operation::Prefill { request.max_tokens.is_none() && request.prefix_sha256.is_none() }
                    else { bounded(&request.prefix_sha256) && request.max_tokens.is_some_and(|n| (1..=MAX_DECODE_TOKENS).contains(&n)) },
        };
        ensure!(valid, "invalid handoff fields");
        Ok(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn strict_envelope_and_single_slot() {
        let good = json!({"model":"m","model_fingerprint":"f","slot":0});
        assert!(Request::parse(Operation::Descriptor, good.to_string().as_bytes(), 1024).is_ok());
        for (key, value) in [("slot",json!(1)), ("file",json!("/tmp/source")), ("owner",json!(1)), ("state",json!("x"))] {
            let mut bad = good.clone();
            bad[key] = value;
            assert!(Request::parse(Operation::Descriptor, bad.to_string().as_bytes(), 1024).is_err());
        }
        assert!(Request::parse(Operation::Export, good.to_string().as_bytes(), 1024).is_err());
        assert!(Request::parse(Operation::Import, good.to_string().as_bytes(), 1024).is_err());
    }
    #[test]
    fn base64_and_prefill_caps() {
        let import = json!({"model":"m","model_fingerprint":"f","layout_fingerprint":"a".repeat(64),"prefix_sha256":"b".repeat(64),"state":"a".repeat(17)});
        assert!(Request::parse(Operation::Import, import.to_string().as_bytes(), 12).is_err());
        let prefill = json!({"model":"m","model_fingerprint":"f","layout_fingerprint":"a".repeat(64),"slot":0,"tokens":vec![1;MAX_PREFILL_TOKENS+1],"anchor":2});
        assert!(Request::parse(Operation::Prefill, prefill.to_string().as_bytes(), 1024).is_err());
        assert_eq!(payload_cap(ENVELOPE_RESERVE + 16), 12);
    }
}
