//! Optional pinned Ouro real-weight qualification against independent NumPy F32 math.
use kitt_inference::{gguf::Gguf, model::{Model, State, CpuKvType}, ops, tokenizer::Tokenizer};
use serde::Deserialize;
#[derive(Deserialize)]
struct Fixture { cases: Vec<Case> }
#[derive(Deserialize)]
struct Case { text: String, prompt: Vec<u32>, continuation: Vec<u32>, steps: Vec<Step> }
#[derive(Deserialize)]
struct Step { argmax: usize, top5: Vec<(usize, f32)> }
fn compare(kv: CpuKvType, tolerance: f32) {
    let path = std::env::var_os("KITT_INFERENCE_OURO_MODEL").expect("set KITT_INFERENCE_OURO_MODEL to pinned Q4_K_M GGUF");
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let m = Model::load_with_matvec(&g, None, &[], false).unwrap();
    assert_eq!((m.cfg.arch.as_str(), m.cfg.n_layer), ("ouro", 96));
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.vocab_size(),49152);
    assert_eq!(tok.eos_ids(),[0,2]);
    let fixture: Fixture = serde_json::from_str(include_str!("fixtures/ouro-real-reference.json")).unwrap();
    for case in fixture.cases {
        assert_eq!(tok.encode(&case.text).unwrap(), case.prompt);
        assert_eq!(tok.encode_special(&case.text,true).unwrap(), case.prompt);
        let mut st = State::with_kv(&m.cfg, kv, kv);
        let mut logits = m.prefill(&mut st, &case.prompt, &mut |_| {});
        for (i, expected) in case.steps.iter().enumerate() {
            assert_eq!(ops::argmax(&logits), expected.argmax, "{:?} step {i}",case.text);
            let top = ops::top_k(&logits,5);
            assert_eq!(top, expected.top5.iter().map(|(id,_)|*id).collect::<Vec<_>>());
            let max=logits[expected.argmax];
            let lse=max+logits.iter().map(|x|(*x-max).exp()).sum::<f32>().ln();
            let err=expected.top5.iter().map(|(id,value)|(logits[*id]-lse-value).abs()).fold(0.0f32,f32::max);
            eprintln!("{} step {i}: greedy {}, top5 {:?}, max logp error {err}",case.text,expected.argmax,top);
            assert!(err < tolerance);
            assert_eq!(case.continuation[i] as usize,expected.argmax);
            if i+1<case.steps.len(){logits=m.step(&mut st,case.continuation[i]);}
        }
    }
}
#[test]
#[ignore="requires pinned real GGUF and release build"]
fn ouro_real_cpu_f32_reference() { compare(CpuKvType::F32, 0.05) }
#[test]
#[ignore="requires pinned real GGUF and release build (F16 CPU opt-in)"]
fn ouro_real_cpu_f16_reference() { compare(CpuKvType::F16, 0.1) }
