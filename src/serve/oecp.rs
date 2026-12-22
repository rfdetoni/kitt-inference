//! Partial read-only discovery and telemetry for OECP-1 (draft).
//! No execution or state-transfer level is claimed until its conformance suite passes.
use crate::{identity::Sha256, tokenizer::Tokenizer};
use serde_json::{Value, json};

const PROBE: &str = "oecp tokenizer probe 0123456789 Αθήνα 東京 🚀\n\t";

fn vocab_fingerprint(size: u32, eos: &[u32], probe: &[u32]) -> String {
    let mut hash = Sha256::new();
    let mut ids = eos.to_vec();
    ids.sort_unstable();
    hash.update(&size.to_le_bytes());
    hash.update(&(ids.len() as u32).to_le_bytes());
    for id in ids { hash.update(&id.to_le_bytes()); }
    hash.update(&(probe.len() as u32).to_le_bytes());
    for id in probe { hash.update(&id.to_le_bytes()); }
    // OECP interprets the first eight digest bytes as a little-endian u64.
    let digest = hash.finish_hex();
    let bytes = (0..8).rev().map(|i| &digest[2*i..2*i+2]).collect::<String>();
    format!("0x{bytes}")
}

pub fn tokenizer_descriptor(tok: &Tokenizer) -> Option<Value> {
    let size = u32::try_from(tok.vocab_size()).ok()?;
    let mut eos = tok.eos_ids();
    eos.sort_unstable();
    let probe = tok.encode_special(PROBE, false).ok()?;
    if eos.iter().chain(&probe).any(|&id| id >= size) { return None; }
    Some(json!({"vocab_size": size, "eos_token_ids": eos,
        "vocab_fingerprint": vocab_fingerprint(size, &eos, &probe),
        "probe_version": 1, "probe_token_ids": probe}))
}

pub fn capabilities(st: &super::Stats, server_id: &str, boot_id: &str) -> Value {
    let loaded = st.model.is_some() && !st.loading && !st.unloaded;
    let models = if loaded {
        vec![json!({
            "model_id": st.model, "architecture": st.oecp_arch,
            "max_context": st.slot_list.iter().map(|slot| slot.n_ctx).min().unwrap_or(st.ctx),
            "model_fingerprint": st.model_fingerprint, "tokenizer": st.oecp_tokenizer,
            "kitt_state_handoff": st.handoff,
            "exactness": {"reference_mode": false, "greedy_batched_exact_max_width": null,
                "rollback_exact": false, "kv_import_exact": false, "calibration": "unverified"},
            "features": {"prefill": "absent", "verify_batch": "absent", "commit_rewind": "absent",
                "checkpoint": "absent", "draft": "absent", "managed_round": "absent",
                "state_export": "absent", "state_import": "absent", "layer_span": "absent",
                "sublayer_parts": [], "carrier_layout": "none"},
            "kitt_session_protocols": if st.session_epoch.is_some() { vec!["kitt-session/1"] } else { Vec::new() },
        })]
    } else { Vec::new() };
    json!({"oecp_version": "1.0", "conformance": "partial_discovery_only",
        "supported_levels": [], "engine": {"name": "kitt-inference",
            "version": env!("CARGO_PKG_VERSION"), "server_id": server_id, "boot_id": boot_id},
        "hardware": {"accelerator_kind": if loaded { Some(&st.backend) } else { None }},
        "models": models})
}

pub fn stats(st: &super::Stats) -> Value {
    json!({"oecp_version": "1.0", "conformance": "partial_telemetry_only", "mode": "native",
        "requests_total": st.requests,
        "prefill_tokens_total": st.prompt_tokens.saturating_sub(st.cached_tokens),
        "decode_tokens_total": st.completion_tokens,
        "spec": {"rounds": null, "offered": st.drafts.map(|d| d.0),
            "accepted": st.drafts.map(|d| d.1), "verify_rows": null, "draft_us_total": null,
            "verify_us_total": null, "commit_us_total": null, "counter_scope": "loaded_model"},
        "cache": {"prefix_hits": st.oecp_prefix_hits, "prefix_tokens_reused": st.cached_tokens,
            "state_exports": 0, "state_imports": 0},
        "kitt_state": {"exports": st.handoff_exports, "imports": st.handoff_imports},
        "counter_scope": "server_boot_except_spec"})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fingerprint_byte_order_and_eos_order() {
        assert_eq!(vocab_fingerprint(300, &[4, 3], &[5, 6]), "0xaf2bc8e6ef7a86ec");
        assert_eq!(vocab_fingerprint(300, &[4, 3], &[5, 6]), vocab_fingerprint(300, &[3, 4], &[5, 6]));
    }
    #[test]
    fn only_resident_models_are_described_and_no_levels_claimed() {
        let mut st = super::super::Stats { model: Some("alias".into()), loading: true, ..Default::default() };
        assert_eq!(capabilities(&st, "s", "b")["models"], json!([]));
        st.loading = false;
        st.oecp_arch = Some("qwen3".into());
        st.session_epoch = Some("epoch".into());
        let doc = capabilities(&st, "s", "b");
        assert_eq!(doc["supported_levels"], json!([]));
        assert_eq!(doc["models"][0]["architecture"], "qwen3");
        assert_eq!(doc["models"][0]["exactness"]["reference_mode"], false);
        assert_eq!(doc["models"][0]["kitt_session_protocols"], json!(["kitt-session/1"]));
        st.unloaded = true;
        assert_eq!(capabilities(&st, "s", "b")["models"], json!([]));
    }
    #[test]
    fn counters_are_observed_and_prefix_hits_survive_unload() {
        let mut st = super::super::Stats::default();
        st.record(super::super::Last { prompt_tokens: 100, cached_tokens: 20, completion_tokens: 5, ..Default::default() });
        st.unload(None);
        let doc = stats(&st);
        assert_eq!(doc["requests_total"], 1);
        assert_eq!(doc["prefill_tokens_total"], 80);
        assert_eq!(doc["decode_tokens_total"], 5);
        assert_eq!(doc["cache"]["prefix_hits"], 1);
        assert_eq!(doc["cache"]["prefix_tokens_reused"], 20);
        assert!(doc["spec"]["offered"].is_null());
    }
}
