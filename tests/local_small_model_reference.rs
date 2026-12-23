//! Optional real CPU regression gates against independent llama.cpp b13665.
//! Use the exact GGUF revisions and SHA-256 in tools/model-panel.tsv.
use kitt_inference::{gguf::Gguf, model::{Model, State}, reference, tokenizer::Tokenizer};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture { prompt: Vec<u32>, expected: Vec<u32> }

fn check(arch: &str, variable: &str) {
    let fixtures: std::collections::HashMap<String, Vec<Fixture>> = serde_json::from_str(
        include_str!("fixtures/local-small-model-reference.json")).unwrap();
    let path = std::env::var_os(variable).unwrap_or_else(|| panic!("set {variable} to the pinned Q4_K_M GGUF"));
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
    assert_eq!(m.cfg.arch, arch);
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for case in &fixtures[arch] {
        let mut state = State::new(&m.cfg);
        let input = reference::Request { prompt: case.prompt.clone(), max_tokens: case.expected.len() };
        let actual = reference::generate(&input, m.cfg.n_vocab, &tok.eos_ids(), |id| Ok(m.step(&mut state, id))).unwrap();
        assert_eq!(actual.token_ids, case.expected, "{arch}: {:?}", case.prompt);
    }
}

#[test]
#[ignore = "requires pinned Qwen2.5 Coder 0.5B Q4_K_M"]
fn qwen2_code() { check("qwen2", "KITT_QWEN2_GGUF"); }
#[test]
#[ignore = "requires pinned Llama 3.2 1B Q4_K_M"]
fn llama_code() { check("llama", "KITT_LLAMA32_GGUF"); }
#[test]
#[ignore = "requires pinned SmolLM3 Q4_K_M"]
fn smollm3_reference() { check("smollm3", "KITT_SMOLLM3_GGUF"); }
#[test]
#[ignore = "requires pinned Granite 3.1 1B A400M Q4_K_M"]
fn granite_reference() { check("granitemoe", "KITT_GRANITE_GGUF"); }
