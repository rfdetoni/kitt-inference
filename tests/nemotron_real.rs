//! Opt-in real checkpoint gate; model-panel.tsv pins the complete GGUF SHA-256.
use kitt_inference::{gguf::Gguf, nemotron::NemotronModel, tokenizer::Tokenizer, ops};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case { text: String, prompt: Vec<u32>, expected: Vec<u32>, top5: Vec<Vec<(usize, f32)>> }
#[derive(Deserialize)]
struct Fixture { cases: Vec<Case> }

#[test]
#[ignore = "requires the pinned 9.72 GB Nemotron Cascade-3 LayerFit-Q2_0 GGUF"]
fn actual_cascade3_cpu_reference() -> anyhow::Result<()> {
    let path = std::env::var_os("KITT_NEMOTRON_GGUF").ok_or_else(|| anyhow::anyhow!("set KITT_NEMOTRON_GGUF to the verified checkpoint"))?;
    let g = Gguf::open(std::path::Path::new(&path))?;
    let m = NemotronModel::load(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let fixture: Fixture = serde_json::from_str(include_str!("fixtures/nemotron-cascade3-reference.json"))?;
    let mut matches = 0;
    let mut total = 0;
    for case in fixture.cases {
        assert_eq!(tok.encode_special(&case.text,false)?,case.prompt, "Tekken tokenizer: {}",case.text);
        let mut st = m.new_state(128)?;
        let mut logits = m.prefill(&case.prompt, &mut st)?;
        let mut actual=Vec::new();
        for (i,&expected) in case.expected.iter().enumerate() {
            if i > 0 { logits=m.forward(case.expected[i-1],&mut st)?; }
            let max = logits.iter().fold(f32::NEG_INFINITY,|a,&b|a.max(b));
            let lse=max+logits.iter().map(|x| (x-max).exp()).sum::<f32>().ln();
            let top = ops::top_k(&logits,5).iter().map(|&j|(j,logits[j]-lse)).collect::<Vec<_>>();
            let pick=ops::argmax(&logits) as u32;
            actual.push(pick);
            total+=1;
            matches+=usize::from(expected==pick);
            eprintln!("{} token {} expected {expected}, actual {pick}, ours {:?}, reference {:?}",case.text,i,top,case.top5[i]);
        }
        eprintln!("teacher-forced ids {:?} vs {:?}", actual,case.expected);
    }
    assert_eq!(matches,total,"raw token agreement: {matches}/{total}");
    Ok(())
}
