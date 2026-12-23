//! Optional external-reference gate for the pinned official Nanbeige4.3-3B Q4_K_M.
//! Cargo's normal tests neither download a model nor assume a GPU.
#[test]
#[ignore = "requires the pinned official Nanbeige4.3-3B Q4_K_M checkpoint"]
fn official_nanbeige_cpu_greedy_reference() {
    use kitt_inference::{gguf::Gguf, model::{Model, State}, reference};
    let path = std::env::var_os("KITT_NANBEIGE_GGUF").expect("set KITT_NANBEIGE_GGUF to the official Q4_K_M GGUF");
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let model = Model::load_with_matvec(&g, None, &[], true).unwrap();
    // Publisher revision fe50591c889c2beeb957f0bc39a9bec23783846f,
    // SHA256 13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8.
    // Independent llama.cpp b13665 (868803eb5), cold F16 KV CPU request,
    // prompt "2 + 2 =", add_special=true, temperature=0, repeat_penalty=1.
    assert_eq!((model.cfg.arch.as_str(), model.cfg.n_layer), ("nanbeige", 44));
    assert_eq!(model.cfg.phys_layer.iter().copied().max(), Some(21));
    let tok = kitt_inference::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let input = reference::Request { prompt: vec![166100,152343,152375,670,152343,152375,374], max_tokens: 4 };
    assert_eq!(tok.encode_special("2 + 2 =", true).unwrap(), input.prompt);
    let mut state = State::new(&model.cfg);
    let output = reference::generate(&input, model.cfg.n_vocab, &tok.eos_ids(), |id| Ok(model.step(&mut state, id))).unwrap();
    assert_eq!(output.token_ids, [152343,152395,152361,13]);
}
