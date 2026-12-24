//! Opt-in actual-checkpoint gates: expanded NumPy F32 math for quantized
//! weights, independent llama.cpp F16 reference, and an explicitly non-exact
//! audit of activation-quantized fast kernels against llama.cpp.
use kitt_inference::{gguf::Gguf, mla_cache::MlaPrecision, mla_model::MlaModel, ops, tokenizer::Tokenizer};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    text: String, prompt: Vec<u32>, expected: Vec<u32>,
    #[serde(default)] teacher: Option<Vec<u32>>,
    top5: Vec<Vec<(usize, f32)>>,
}
#[derive(Deserialize)]
struct Fixture { cases: Vec<Case> }
struct Comparison { matched: usize, total: usize, top5_matches: usize, max_delta: f32 }

fn compare(path: &str, fixture: &str, precision: MlaPrecision, fast: bool) -> anyhow::Result<Comparison> {
    let g = Gguf::open(std::path::Path::new(path))?;
    let tok = Tokenizer::from_gguf(&g)?;
    let mut m = MlaModel::load(&g)?;
    m.set_cache_precision(precision);
    if fast { m.enable_fast_cpu(); }
    let fixture: Fixture = serde_json::from_str(fixture)?;
    let mut result = Comparison { matched: 0, total: 0, top5_matches: 0, max_delta: 0. };
    for case in fixture.cases {
        assert_eq!(tok.encode_special(&case.text, false)?, case.prompt, "tokenization: {}", case.text);
        let teacher = case.teacher.as_ref().unwrap_or(&case.expected);
        assert_eq!(teacher.len(), case.expected.len());
        let mut st = m.new_state(128)?;
        let mut logits = m.prefill(&case.prompt, &mut st)?;
        for (i, &expected) in case.expected.iter().enumerate() {
            if i > 0 { logits = m.forward(teacher[i-1], &mut st)?; }
            assert!(logits.iter().all(|x| x.is_finite()));
            let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let lse = max + logits.iter().map(|x| (x-max).exp()).sum::<f32>().ln();
            let picked = ops::argmax(&logits) as u32;
            let top = ops::top_k(&logits,5).iter().map(|&j| (j,logits[j]-lse)).collect::<Vec<_>>();
            for &(j, reference) in &case.top5[i] {
                result.max_delta = result.max_delta.max((logits[j] - lse - reference).abs());
                result.top5_matches += usize::from(top.iter().any(|(id,_)| *id == j));
            }
            eprintln!("{precision:?} fast={fast} {} #{i}: expected {expected}, actual {picked}; top {top:?}; reference {:?}", case.text, case.top5[i]);
            result.total += 1;
            result.matched += usize::from(picked == expected);
        }
    }
    eprintln!("{precision:?} fast={fast}: teacher-forced top-1 {}/{}, top-5 overlap {}/{}, max reference-top5 logprob delta {}",
        result.matched,result.total,result.top5_matches,5*result.total,result.max_delta);
    Ok(result)
}

fn exact(result: Comparison) {
    assert_eq!(result.matched, result.total, "raw token agreement");
    assert_eq!(result.top5_matches, result.total*5, "ranked top-five set");
    assert!(result.max_delta < 0.02, "reference logprob drift {}",result.max_delta);
}
#[test]
#[ignore = "requires pinned 1.23 GB Youtu Q4_K_M GGUF"]
fn actual_youtu_q4_cpu_reference() -> anyhow::Result<()> {
    let path = std::env::var("KITT_YOUTU_Q4_GGUF")?;
    exact(compare(&path, include_str!("fixtures/youtu-q4-expanded.json"), MlaPrecision::F32, false)?);
    Ok(())
}
#[test]
#[ignore = "requires official pinned 2.09 GB Youtu Q8_0 GGUF"]
fn actual_youtu_q8_cpu_reference() -> anyhow::Result<()> {
    let path = std::env::var("KITT_YOUTU_Q8_GGUF")?;
    exact(compare(&path, include_str!("fixtures/youtu-q8-expanded.json"), MlaPrecision::F32, false)?);
    Ok(())
}
#[test]
#[ignore = "requires official pinned 3.93 GB Youtu F16 GGUF"]
fn actual_youtu_f16_cpu_reference() -> anyhow::Result<()> {
    let path = std::env::var("KITT_YOUTU_F16_GGUF")?;
    exact(compare(&path, include_str!("fixtures/youtu-f16-reference.json"), MlaPrecision::F32, false)?);
    Ok(())
}

/// Different activation rounding is intentional: this audit prints actual
/// top-one agreement and errors, without conflating graph parity and quality.
#[test]
#[ignore = "requires pinned Q4_K_M and Q8_0; comparative fast-path audit"]
fn audit_activation_quantized_paths() -> anyhow::Result<()> {
    let q4 = std::env::var("KITT_YOUTU_Q4_GGUF")?;
    let q8 = std::env::var("KITT_YOUTU_Q8_GGUF")?;
    for (path, fixture) in [
        (q4, include_str!("fixtures/youtu-q4-reference.json")),
        (q8, include_str!("fixtures/youtu-q8-reference.json")),
    ] {
        for precision in [MlaPrecision::F16, MlaPrecision::Q8] {
            let result=compare(&path, fixture, precision, true)?;
            assert_eq!(result.total,9);
        }
    }
    Ok(())
}
