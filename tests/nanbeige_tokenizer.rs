//! Official Nanbeige4.3-3B tokenizer.json raw IDs and full decode.
//! Reference: HF revision 1839e48bbb22c1991b1b7ff53122a26d981fc82d,
//! tokenizer.json SHA256 1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f,
//! generated with tokenizers 0.22.2, add_special_tokens=false/true,
//! decode skip_special_tokens=false. Weights are never executed by this test.
use kitt_inference::{gguf::Gguf, tokenizer::Tokenizer};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture { cases: Vec<Case> }
#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    with_special: Vec<u32>,
    decoded: String,
}

#[test]
fn matches_official_nanbeige_tokenizer() {
    let Some(path) = std::env::var_os("KITT_INFERENCE_NANBEIGE_MODEL") else {
        eprintln!("SKIP: KITT_INFERENCE_NANBEIGE_MODEL unset");
        return;
    };
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    assert_eq!(g.get("general.architecture").unwrap().as_str(), Some("nanbeige"));
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.vocab_size(), 166144);
    assert_eq!(tok.eos_ids(), [166101, 166102]);
    let fixture: Fixture = serde_json::from_str(include_str!("fixtures/tokens-nanbeige.json")).unwrap();
    for case in fixture.cases {
        assert_eq!(tok.encode(&case.text).unwrap(), case.ids, "encode {:?}", case.text);
        assert_eq!(tok.encode_special(&case.text, true).unwrap(), case.with_special, "BOS {:?}", case.text);
        assert_eq!(tok.decode_text(&case.ids).unwrap(), case.decoded, "detokenize {:?}", case.text);
        // Byte-piece decoding must not erase spaces from streamed suffixes.
        let pieces: Vec<u8> = case.ids.iter().flat_map(|&id| tok.token_bytes(id).iter().copied()).collect();
        assert_eq!(tok.decode(&case.ids).unwrap(), String::from_utf8_lossy(&pieces));
    }
    assert_eq!(tok.encode("Hello world!").unwrap(), [23877, 1427, 152518]);
    assert_eq!(tok.decode(&[1427]).unwrap(), " world");
    assert_eq!(tok.decode_text(&[1427]).unwrap(), "world");
    assert_eq!(tok.token_bytes(166103), b"<think>");
    assert!(tok.token_bytes(166107).is_empty());
    let seam = ["<|im_start|>", "hello"];
    assert_ne!(tok.encode(&seam.concat()).unwrap(),
        seam.iter().flat_map(|s| tok.encode(s).unwrap()).collect::<Vec<_>>());
    assert!(!kitt_inference::incremental::BoundaryProof::is_safe_split(&tok, seam[0], seam[1]));
    let table = tok.grammar_bytes();
    assert_eq!(table[1427], b" world");
    assert!(table[166103].is_empty() && table[166107].is_empty());
}
