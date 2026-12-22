//! Bounded opt-in native KITT state handoff request envelope. The GPU model
//! owner validates checkpoint/layout/prefix and never opens caller-named files.
use serde::{Deserialize, Serialize};

pub const MAX_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_PREFILL_TOKENS: usize = 8192;
pub const MAX_DECODE_TOKENS: usize = 256;
const ENVELOPE_RESERVE: usize = 4096;
pub const CONTROL_BYTES: usize = ENVELOPE_RESERVE + MAX_PREFILL_TOKENS * 11;
pub const BINARY_PROTOCOL: &str = "kitt-state-binary/1";
pub const BINARY_MEDIA_TYPE: &str = "application/vnd.kitt.state-binary";
const BINARY_MAGIC: &[u8; 8] = b"KITTSTB1";
pub const BINARY_HEADER_BYTES: usize = 12;
pub const BINARY_METADATA_BYTES: usize = 4096;

pub fn payload_cap(http_limit: usize) -> usize {
    (http_limit.saturating_sub(ENVELOPE_RESERVE) / 4 * 3).min(MAX_BYTES)
}

fn base64_bytes(state_cap: usize) -> usize { state_cap.min(MAX_BYTES).div_ceil(3) * 4 }

pub fn json_body_cap(state_cap: usize) -> usize { base64_bytes(state_cap) + ENVELOPE_RESERVE }

pub fn binary_payload_cap(http_limit: usize) -> usize {
    http_limit.saturating_sub(BINARY_HEADER_BYTES + BINARY_METADATA_BYTES).min(MAX_BYTES)
}

pub fn binary_body_cap(state_cap: usize) -> usize {
    state_cap.min(MAX_BYTES) + BINARY_HEADER_BYTES + BINARY_METADATA_BYTES
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub json: usize,
    pub binary: usize,
}

impl Limits {
    pub fn for_body_size(max_body: usize) -> Self {
        Self { json: payload_cap(max_body), binary: binary_payload_cap(max_body) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation { Descriptor, Export, Import, Prefill, Decode, ExportBinary, ImportBinary }

impl Operation {
    pub fn bulk(self) -> bool {
        matches!(self, Self::Import | Self::Export | Self::ImportBinary | Self::ExportBinary)
    }

    pub fn accepts(self, request: &super::Request) -> bool {
        request.method == "POST" && !request.origin_present
            && if self == Self::ImportBinary { request.binary_state } else { request.json }
    }
}

/// Non-sensitive header admission result. Bodies aren't read or queued on a denial.
#[derive(Debug)]
pub struct Rejected(pub &'static str, pub &'static str);

impl std::fmt::Display for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.1) }
}
impl std::error::Error for Rejected {}

pub fn route(path: &str) -> Option<Operation> {
    match path {
        "/v1/kitt/state/descriptor" => Some(Operation::Descriptor),
        "/v1/kitt/state/export" => Some(Operation::Export),
        "/v1/kitt/state/import" => Some(Operation::Import),
        "/v1/kitt/state/export-binary" => Some(Operation::ExportBinary),
        "/v1/kitt/state/import-binary" => Some(Operation::ImportBinary),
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
    pub transport: Option<String>,
}

fn valid_identity(model: &str, fingerprint: &str) -> bool {
    !model.is_empty() && model.len() <= 1024 && !fingerprint.is_empty() && fingerprint.len() <= 128
}

fn valid_digest(v: &str) -> bool {
    v.len() == 64 && v.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl Request {
    pub fn parse(operation: Operation, bytes: &[u8], cap: usize) -> anyhow::Result<Self> {
        use anyhow::ensure;
        let body_cap = if operation == Operation::Import { json_body_cap(cap) } else { CONTROL_BYTES };
        ensure!(bytes.len() <= body_cap, "body exceeds handoff limit");
        let request: Self = serde_json::from_slice(bytes)?;
        ensure!(valid_identity(&request.model, &request.model_fingerprint), "invalid model identity");
        ensure!(request.transport.as_deref().is_none_or(|v| v == BINARY_PROTOCOL
            && matches!(operation, Operation::Descriptor | Operation::Prefill)), "unsupported handoff transport");
        let bounded = |value: &Option<String>| value.as_deref().is_some_and(valid_digest);
        let slot_ok = request.slot == Some(0);
        let no_tokens = request.tokens.is_none() && request.anchor.is_none() && request.max_tokens.is_none();
        let valid = match operation {
            Operation::Descriptor => slot_ok && request.layout_fingerprint.is_none() && request.prefix_sha256.is_none() && request.state.is_none() && no_tokens,
            Operation::Export | Operation::ExportBinary => slot_ok && bounded(&request.layout_fingerprint) && bounded(&request.prefix_sha256) && request.state.is_none() && no_tokens,
            Operation::Import => request.slot.is_none() && bounded(&request.layout_fingerprint) && bounded(&request.prefix_sha256)
                && request.state.as_ref().is_some_and(|v| !v.is_empty() && v.len() <= base64_bytes(cap)) && no_tokens,
            Operation::Prefill | Operation::Decode => slot_ok && bounded(&request.layout_fingerprint) && request.state.is_none()
                && request.tokens.as_ref().is_some_and(|v| !v.is_empty() && v.len() <= MAX_PREFILL_TOKENS) && request.anchor.is_some()
                && if operation == Operation::Prefill { request.max_tokens.is_none() && request.prefix_sha256.is_none() }
                    else { bounded(&request.prefix_sha256) && request.max_tokens.is_some_and(|n| (1..=MAX_DECODE_TOKENS).contains(&n)) },
            Operation::ImportBinary => false,
        };
        ensure!(valid, "invalid handoff fields");
        Ok(request)
    }
}

/// Control fields in a binary packet. The signed-in operator relays the same
/// bytes; model and prefix are verified again by the owner before publishing.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BinaryMetadata {
    pub model: String,
    pub model_fingerprint: String,
    pub layout_fingerprint: String,
    pub prefix_sha256: String,
    pub state_bytes: usize,
}

impl BinaryMetadata {
    pub fn parse(bytes: &[u8], cap: usize) -> anyhow::Result<(Self, &[u8])> {
        use anyhow::{Context, ensure};
        ensure!(bytes.starts_with(BINARY_MAGIC), "invalid handoff binary magic");
        let (length, rest) = bytes[BINARY_MAGIC.len()..].split_first_chunk::<4>()
            .context("truncated handoff binary header")?;
        let n = u32::from_le_bytes(*length) as usize;
        ensure!((1..=BINARY_METADATA_BYTES).contains(&n), "invalid handoff metadata length");
        let (metadata, payload) = rest.split_at_checked(n).context("truncated handoff metadata")?;
        let metadata: Self = serde_json::from_slice(metadata)?;
        metadata.validate(payload.len(), cap)?;
        Ok((metadata, payload))
    }

    fn validate(&self, state_bytes: usize, cap: usize) -> anyhow::Result<()> {
        anyhow::ensure!(valid_identity(&self.model, &self.model_fingerprint)
            && valid_digest(&self.layout_fingerprint) && valid_digest(&self.prefix_sha256),
            "invalid handoff identity");
        anyhow::ensure!(state_bytes == self.state_bytes && (1..=cap.min(MAX_BYTES)).contains(&state_bytes),
            "invalid handoff payload length");
        Ok(())
    }

    /// Write only the small frame header separately; the HTTP writer appends
    /// the original native buffer without copying it into the envelope.
    pub fn header(&self, state_bytes: usize, cap: usize) -> anyhow::Result<Vec<u8>> {
        self.validate(state_bytes, cap)?;
        let mut out = BINARY_MAGIC.to_vec();
        out.extend_from_slice(&[0; 4]);
        serde_json::to_writer(&mut out, self)?;
        let size = out.len() - BINARY_HEADER_BYTES;
        anyhow::ensure!((1..=BINARY_METADATA_BYTES).contains(&size), "handoff metadata exceeds limit");
        out[BINARY_MAGIC.len()..BINARY_HEADER_BYTES].copy_from_slice(&(size as u32).to_le_bytes());
        Ok(out)
    }

    pub fn request(self) -> Request {
        Request {
            model: self.model, model_fingerprint: self.model_fingerprint,
            layout_fingerprint: Some(self.layout_fingerprint), prefix_sha256: Some(self.prefix_sha256),
            slot: None, state: None, tokens: None, anchor: None, max_tokens: None, transport: None,
        }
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

    #[test]
    fn binary_control_selects_only_explicit_supported_transport() {
        let mut body = json!({"model":"m", "model_fingerprint":"f", "slot":0, "transport": BINARY_PROTOCOL});
        let parse = |op, v: &serde_json::Value| Request::parse(op, &serde_json::to_vec(v).unwrap(), 1024).is_ok();
        assert!(parse(Operation::Descriptor, &body));
        assert!(!parse(Operation::Export, &body));
        body["transport"] = json!("unknown/2");
        assert!(!parse(Operation::Descriptor, &body));
    }

    #[test]
    fn binary_envelope_roundtrip_preserves_raw_bytes_and_enforces_bounds() {
        let state = b"KITTPC02\x00\xff\x80";
        let metadata = BinaryMetadata {
            model: "modelo-ç".into(), model_fingerprint: "shared-id".into(),
            layout_fingerprint: "a".repeat(64), prefix_sha256: "b".repeat(64), state_bytes: state.len(),
        };
        let mut packet = metadata.header(state.len(), MAX_BYTES).unwrap();
        assert_eq!(&packet[..8], b"KITTSTB1");
        assert_eq!(u32::from_le_bytes(packet[8..12].try_into().unwrap()) as usize, packet.len() - 12);
        packet.extend_from_slice(state);
        let (parsed, payload) = BinaryMetadata::parse(&packet, state.len()).unwrap();
        assert_eq!(parsed.model, metadata.model);
        assert_eq!(parsed.layout_fingerprint, metadata.layout_fingerprint);
        assert_eq!(parsed.prefix_sha256, metadata.prefix_sha256);
        assert_eq!(payload, state);
        assert_eq!(payload.as_ptr(), packet[packet.len() - state.len()..].as_ptr());
        assert!(BinaryMetadata::parse(&packet, state.len() - 1).is_err());
        assert!(metadata.header(state.len() - 1, MAX_BYTES).is_err());
        for n in 0..packet.len() {
            assert!(BinaryMetadata::parse(&packet[..n], MAX_BYTES).is_err(), "accepted truncation at {n}");
        }
        let mut invalid = packet.clone();
        invalid.push(0);
        assert!(BinaryMetadata::parse(&invalid, MAX_BYTES).is_err());
        let mut invalid = packet.clone();
        invalid[0] = b'X';
        assert!(BinaryMetadata::parse(&invalid, MAX_BYTES).is_err());
        for length in [0u32, BINARY_METADATA_BYTES as u32 + 1, u32::MAX] {
            let mut invalid = packet.clone();
            invalid[8..12].copy_from_slice(&length.to_le_bytes());
            assert!(BinaryMetadata::parse(&invalid, MAX_BYTES).is_err());
        }
        let wire = |meta: &[u8]| [BINARY_MAGIC.as_slice(), &(meta.len() as u32).to_le_bytes(), meta, state].concat();
        let mut unknown = serde_json::to_value(&metadata).unwrap();
        unknown["owner"] = json!(1);
        assert!(BinaryMetadata::parse(&wire(&serde_json::to_vec(&unknown).unwrap()), MAX_BYTES).is_err());
        let mut duplicate = serde_json::to_string(&metadata).unwrap();
        duplicate.insert_str(1, "\"model\":\"replacement\",");
        assert!(BinaryMetadata::parse(&wire(duplicate.as_bytes()), MAX_BYTES).is_err());
        assert_eq!(binary_payload_cap(usize::MAX), MAX_BYTES);
        assert_eq!(binary_payload_cap(8 << 20) + BINARY_HEADER_BYTES + BINARY_METADATA_BYTES, 8 << 20);
        assert!(binary_payload_cap(8 << 20) > payload_cap(8 << 20));
    }
}
