mod common;

use std::{io::Write, process::{Command, Stdio}, path::{Path, PathBuf}};
use kitt_inference::{gguf::Gguf, model::{Model, State}, ops, tokenizer::Tokenizer};

struct Fixture(PathBuf);
impl Drop for Fixture { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

fn call(path: &Path, input: &[u8], extra: &[&str]) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_kitt-inference"))
        .arg("reference").arg("--model").arg(path).args(["--input", "-", "--ctx", "128", "--threads", "1"])
        .args(extra).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    if let Err(e) = child.stdin.take().unwrap().write_all(input) {
        // A deliberately invalid command may exit before reading stdin.
        assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe);
    }
    child.wait_with_output().unwrap()
}

#[test]
fn reference_cli_runs_real_cold_cpu_model_and_rejects_parity_mismatch() {
    let root = std::env::temp_dir().join(format!("kitt-reference-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let fixture = Fixture(root);
    let path = fixture.0.join("tiny.gguf");
    common::make_tokenized_qwen3(&path, 0);
    let input = br#"{"prompt":[1,2,3],"max_tokens":6}"#;
    let a = call(&path, input, &[]);
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
    let doc: serde_json::Value = serde_json::from_slice(&a.stdout).unwrap();
    assert_eq!(doc["cached_tokens"], 0);
    assert_eq!(doc["drafts"], false);
    assert_eq!(doc["backend"], "cpu");
    assert_eq!(doc["schema"], "kitt-reference/1");
    assert!(doc["handoff_layout_fingerprint"].is_null());
    assert!(!call(&path, input, &["--handoff-layout-fingerprint"]).status.success());
    let b = call(&path, input, &[]);
    assert!(b.status.success());
    assert_eq!(a.stdout, b.stdout);
    // Compare actual inference to the independently driven serial CPU forward.
    let g = Gguf::open(&path).unwrap();
    let model = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut state = State::new(&model.cfg);
    let mut logits = vec![];
    for t in [1,2,3] { logits = model.step(&mut state, t); }
    let mut expected = vec![];
    for i in 0..6 {
        let t = ops::argmax(&logits) as u32;
        expected.push(t);
        if tok.eos_ids().contains(&t) { break; }
        if i < 5 { logits = model.step(&mut state, t); }
    }
    assert_eq!(doc["token_ids"], serde_json::json!(expected));

    let candidate = fixture.0.join("candidate.json");
    std::fs::write(&candidate, &a.stdout).unwrap();
    assert!(call(&path, input, &["--expect", candidate.to_str().unwrap()]).status.success());
    std::fs::write(&candidate, br#"{"token_ids":[]}"#).unwrap();
    assert!(!call(&path, input, &["--expect", candidate.to_str().unwrap()]).status.success());
    assert!(!call(&path, input, &["--spec-type", "ngram-simple"]).status.success());
    assert!(!call(&path, br#"{"prompt":[999999],"max_tokens":1}"#, &[]).status.success());
}
