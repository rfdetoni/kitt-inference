//! Physical/real checkpoint qualification; no hardware or weights downloaded.
use kitt_inference::{
    gguf::Gguf,
    horizon_kv::Config,
    mla_cache::MlaPrecision,
    mla_model::MlaModel,
    model::{CpuKvType, Model, State},
    ops,
};
use std::path::{Path, PathBuf};

fn panel(a: &[f32], b: &[f32]) -> anyhow::Result<(bool, f64)> {
    anyhow::ensure!(
        a.len() == b.len() && !a.is_empty() && a.iter().chain(b).all(|x| x.is_finite()),
        "invalid logits"
    );
    let ma = a.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mb = b.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let za = a.iter().map(|&v| (v as f64 - ma).exp()).sum::<f64>();
    let zb = b.iter().map(|&v| (v as f64 - mb).exp()).sum::<f64>();
    let kl = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| {
            let la = a as f64 - ma - za.ln();
            let lb = b as f64 - mb - zb.ln();
            la.exp() * (la - lb)
        })
        .sum::<f64>();
    Ok((ops::argmax(a) == ops::argmax(b), kl))
}

#[test]
#[ignore = "requires real Youtu GGUF and explicit writable HKV directory"]
fn youtu_exact_archive_logits_and_rewind() -> anyhow::Result<()> {
    let path = std::env::var("KITT_YOUTU_Q4_GGUF")?;
    let dir = PathBuf::from(std::env::var("KITT_HKV_TEST_DIR")?);
    let g = Gguf::open(Path::new(&path))?;
    let mut base = MlaModel::load(&g)?;
    let mut tier = MlaModel::load(&g)?;
    base.set_cache_precision(MlaPrecision::F16);
    tier.set_cache_precision(MlaPrecision::F16);
    base.enable_fast_cpu();
    tier.enable_fast_cpu();
    tier.set_hkv(Config {
        directory: dir,
        hot_tokens: 32,
        disk_bytes: 64 << 20,
        prefetch: true,
        epsilon: None,
    })?;
    let steps = std::env::var("KITT_HKV_TEST_TOKENS")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(320);
    anyhow::ensure!(
        (33..=320).contains(&steps),
        "HKV real probe needs 33 to 320 tokens"
    );
    let mut a = base.new_state(steps + 32)?;
    let mut b = tier.new_state(steps + 32)?;
    let ids = (0..steps)
        .map(|i| 100 + (i % 37) as u32)
        .collect::<Vec<_>>();
    assert_eq!(base.prefill(&ids, &mut a)?, tier.prefill(&ids, &mut b)?);
    let rewind = 79.min(steps - 32);
    a.truncate(rewind)?;
    b.truncate(rewind)?;
    eprintln!("exact F16 prefill matched at {steps} tokens; rewound cold prefix to {rewind}");
    assert_eq!(
        base.prefill(&[123, 456, 789], &mut a)?,
        tier.prefill(&[123, 456, 789], &mut b)?
    );
    Ok(())
}

#[test]
#[ignore = "requires dense Qwen2/Qwen3 GGUF with 128-aligned heads; strict experimental quality gate"]
fn qwen_wht_quality_against_f16() -> anyhow::Result<()> {
    let path = std::env::var("KITT_CPU_RPC_TEST_MODEL")?;
    let g = Gguf::open(Path::new(&path))?;
    let fast = std::env::var("KITT_HKV_FAST_CPU").as_deref() == Ok("1");
    let m = Model::load_with_matvec(&g, None, &[], fast)?;
    eprintln!("Qwen WHT panel fast_cpu={fast}");
    anyhow::ensure!(
        m.supports_cpu_prefix() && m.cfg.head_dim % 128 == 0,
        "unsupported model geometry"
    );
    let length = std::env::var("KITT_WHT_TEST_TOKENS")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(4);
    anyhow::ensure!(
        (4..=320).contains(&length),
        "WHT probe length must be 4-320"
    );
    let n_prompts = std::env::var("KITT_WHT_TEST_PROMPTS")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(2);
    let steps = std::env::var("KITT_WHT_TEST_STEPS")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(4);
    anyhow::ensure!(
        (1..=2).contains(&n_prompts) && (1..=4).contains(&steps),
        "invalid bounded WHT panel size"
    );
    let prompts = [100u32, 500].map(|start| {
        (0..length)
            .map(|i| start + (i as u32 % 37) * 100)
            .collect::<Vec<_>>()
    });
    // Teacher-forced F16 references are computed once and shared by both arms.
    let mut references = Vec::new();
    for prompt in prompts.iter().take(n_prompts) {
        let mut a = State::with_kv(&m.cfg, CpuKvType::F16, CpuKvType::F16);
        let mut ra = m.prefill(&mut a, prompt, &mut |_| {});
        let mut rows = vec![ra.clone()];
        for _ in 1..steps {
            let id = ops::argmax(&ra) as u32;
            ra = m.step(&mut a, id);
            rows.push(ra.clone());
        }
        references.push(rows);
    }
    let mut failed = false;
    for ty in [CpuKvType::Wht4, CpuKvType::Wht3] {
        let mut matched = 0;
        let mut max_kl = 0f64;
        for (prompt, reference) in prompts.iter().zip(&references) {
            let mut b = State::with_kv(&m.cfg, ty, ty);
            let mut rb = m.prefill(&mut b, prompt, &mut |_| {});
            for (i, ra) in reference.iter().enumerate() {
                let (same, kl) = panel(ra, &rb)?;
                eprintln!("{ty:?} prompt_tokens={length} step {i}: same top-1={same}, KL={kl:.6}");
                matched += usize::from(same);
                max_kl = max_kl.max(kl);
                if i + 1 < steps {
                    rb = m.step(&mut b, ops::argmax(ra) as u32);
                }
            }
        }
        let total = n_prompts * steps;
        eprintln!("{ty:?}: raw greedy {matched}/{total}, max KL {max_kl:.6}");
        failed |= matched != total || max_kl > 0.01;
    }
    anyhow::ensure!(
        !failed,
        "one or more WHT candidates fail strict quality gate"
    );
    Ok(())
}
