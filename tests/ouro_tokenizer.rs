//! Reference: pinned ByteDance/Ouro-1.4B tokenizer.json, tokenizers 0.22.2.
use kitt_inference::{config::ModelConfig,gguf::Gguf,tokenizer::Tokenizer};
use serde::Deserialize;
#[derive(Deserialize)] struct Fixture { cases: Vec<Case> }
#[derive(Deserialize)] struct Case { text:String, ids:Vec<u32>, decoded:String }
#[test]
#[ignore="requires real pinned Ouro GGUF header"]
fn ouro_real_header_and_tokenizer_parity() {
    let path=std::env::var_os("KITT_INFERENCE_OURO_MODEL").expect("set pinned GGUF path");
    let g=Gguf::head(std::path::Path::new(&path)).unwrap();
    let cfg=ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.arch,"ouro");assert_eq!(cfg.n_layer,96);assert_eq!(cfg.loop_norm_interval,24);assert_eq!(cfg.phys_layer[24],0);
    let tok=Tokenizer::from_gguf(&g).unwrap();assert_eq!(tok.eos_ids(),[0,2]);
    let fixture:Fixture=serde_json::from_str(include_str!("fixtures/tokens-ouro.json")).unwrap();
    for case in fixture.cases {
        assert_eq!(tok.encode(&case.text).unwrap(),case.ids,"encode {:?}",case.text);
        assert_eq!(tok.encode_special(&case.text,true).unwrap(),case.ids,"no synthetic BOS {:?}",case.text);
        assert_eq!(tok.decode(&case.ids).unwrap(),case.decoded,"decode {:?}",case.text);
    }
}
