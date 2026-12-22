//! Cold, serial, greedy reference generation on a caller-selected model runner.
//! Neither text retokenization nor draft/cache fast paths participate in this oracle.
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use std::io::Read;

pub const MAX_INPUT_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_OUTPUT_TOKENS: usize = 8192;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
}

pub fn read_bounded(mut reader: impl Read) -> anyhow::Result<Vec<u8>> {
    let mut raw = Vec::new();
    reader.by_ref().take(MAX_INPUT_BYTES + 1).read_to_end(&mut raw)?;
    ensure!(raw.len() as u64 <= MAX_INPUT_BYTES, "reference input exceeds byte limit");
    Ok(raw)
}

impl Request {
    pub fn validate(&self, ctx: usize, vocab: usize) -> anyhow::Result<()> {
        ensure!(!self.prompt.is_empty(), "reference prompt must not be empty");
        ensure!((1..=MAX_OUTPUT_TOKENS).contains(&self.max_tokens), "reference max_tokens out of range");
        ensure!(self.prompt.len().checked_add(self.max_tokens).is_some_and(|n| n <= ctx),
            "reference prompt and generation exceed the context");
        ensure!(self.prompt.iter().all(|&t| (t as usize) < vocab), "reference prompt token outside vocabulary");
        Ok(())
    }
}

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct Result {
    /// Includes the EOS ID when selected, unlike a text response.
    pub token_ids: Vec<u32>,
    pub finish_reason: &'static str,
}

/// `step` advances a fresh runner by exactly one token. Every input token is
/// forwarded individually, including the prompt; every output is greedy.
pub fn generate(request: &Request, vocab: usize, eos: &[u32],
    mut step: impl FnMut(u32) -> anyhow::Result<Vec<f32>>) -> anyhow::Result<Result>
{
    request.validate(usize::MAX, vocab)?;
    let mut logits = Vec::new();
    for &t in &request.prompt { logits = step(t)?; }
    decode_from_logits(logits, request.max_tokens, vocab, eos, step)
}

/// Shared greedy output verifier for serial reference and native cached decode.
/// The caller supplies logits from the last prompt token already evaluated.
pub fn decode_from_logits(mut logits: Vec<f32>, max_tokens: usize, vocab: usize, eos: &[u32],
    mut step: impl FnMut(u32) -> anyhow::Result<Vec<f32>>) -> anyhow::Result<Result>
{
    ensure!((1..=MAX_OUTPUT_TOKENS).contains(&max_tokens), "reference max_tokens out of range");
    let mut token_ids = Vec::with_capacity(max_tokens);
    for i in 0..max_tokens {
        ensure!(logits.len() == vocab && vocab > 0, "reference logits shape mismatch");
        ensure!(logits.iter().all(|x| !x.is_nan() && *x != f32::INFINITY), "invalid reference logits");
        let pick = crate::ops::argmax(&logits);
        ensure!(logits[pick].is_finite(), "no finite reference token");
        let t = u32::try_from(pick).context("reference token ID exceeds u32")?;
        token_ids.push(t);
        if eos.contains(&t) { return Ok(Result { token_ids, finish_reason: "eos" }); }
        if i + 1 < max_tokens { logits = step(t)?; }
    }
    Ok(Result { token_ids, finish_reason: "length" })
}

#[derive(Deserialize)]
struct Candidate { token_ids: Vec<u32> }

/// Compare raw IDs, including EOS. Missing, extra or different IDs fail.
pub fn require_parity(reference: &Result, candidate: &[u8]) -> anyhow::Result<()> {
    let candidate: Candidate = serde_json::from_slice(candidate).context("invalid candidate token_ids")?;
    if let Some(i) = reference.token_ids.iter().zip(&candidate.token_ids).position(|(a,b)| a != b) {
        anyhow::bail!("token parity mismatch at output index {i}: reference {}, candidate {}", reference.token_ids[i], candidate.token_ids[i]);
    }
    ensure!(reference.token_ids.len() == candidate.token_ids.len(),
        "token parity length mismatch: reference {}, candidate {}", reference.token_ids.len(), candidate.token_ids.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_generation_uses_first_tie_and_includes_eos() {
        let req = Request { prompt: vec![0, 1], max_tokens: 4 };
        let mut fed = Vec::new();
        let got = generate(&req, 3, &[2], |t| {
            fed.push(t);
            Ok(if fed.len() == 3 { vec![0., 0., 1.] } else { vec![1., 1., 0.] })
        }).unwrap();
        assert_eq!(fed, [0, 1, 0]);
        assert_eq!(got, Result { token_ids: vec![0, 2], finish_reason: "eos" });
        assert!(require_parity(&got, br#"{"token_ids":[0,2]}"#).is_ok());
        assert!(require_parity(&got, br#"{"token_ids":[0]}"#).is_err());
        assert!(require_parity(&got, br#"{"token_ids":[1,2]}"#).is_err());
        assert!(require_parity(&got, br#"{"token_ids":[0,2,3]}"#).is_err());
    }

    #[test]
    fn request_and_logits_fail_closed() {
        let req = Request { prompt: vec![1], max_tokens: 1 };
        assert!(req.validate(1, 3).is_err());
        assert!(req.validate(3, 1).is_err());
        assert!(generate(&req, 3, &[], |_| Ok(vec![1., 2.])).is_err());
        assert!(generate(&req, 3, &[], |_| Ok(vec![1., f32::NAN, 2.])).is_err());
        assert!(generate(&req, 3, &[], |_| Ok(vec![f32::NEG_INFINITY; 3])).is_err());
        assert_eq!(generate(&req, 3, &[], |_| Ok(vec![1., 0., 0.])).unwrap().finish_reason, "length");
    }
}
