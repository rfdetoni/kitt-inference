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

/// Incremental teacher-forced natural-text prefixes, with identical tokens and
/// prefill boundaries in all arms. Unlike a needle-recall test this measures
/// the cache-induced distribution change even when the baseline cannot answer.
#[test]
#[ignore = "requires real dense Qwen checkpoint; long CPU qualification"]
fn qwen_progressive_long_logits() -> anyhow::Result<()> {
    use kitt_inference::{model::LayerState, tokenizer::Tokenizer};
    use std::time::Instant;
    let path = std::env::var("KITT_CPU_RPC_TEST_MODEL")?;
    let g = Gguf::open(Path::new(&path))?;
    let m = Model::load_with_matvec(&g, None, &[], true)?;
    anyhow::ensure!(m.supports_cpu_prefix() && m.cfg.head_dim % 128 == 0, "unsupported geometry");
    let tokenizer = Tokenizer::from_gguf(&g)?;
    let text = (0..1000).map(|i| format!("Section {i}: The observatory recorded weather conditions from a coastal station. The technician checked the equipment and filed a daily report.\n")).collect::<String>();
    let tokens = tokenizer.encode(&text)?;
    let lengths = std::env::var("KITT_LONG_LENGTHS").unwrap_or("256,512,1024,2048,4096".into())
        .split(',').map(str::parse::<usize>).collect::<Result<Vec<_>,_>>()?;
    anyhow::ensure!(!lengths.is_empty() && lengths[0] >= 193 && lengths.windows(2).all(|w| w[0]<w[1]) && *lengths.last().unwrap()<=tokens.len(), "invalid lengths");
    let mut states = [CpuKvType::F16,CpuKvType::Wht4,CpuKvType::Wht3].map(|ty| {
        let mut s = State::with_kv(&m.cfg,ty,ty);
        if !ty.is_wht() { s.enable_paged(&m.cfg); }
        s
    });
    let mut prev=0;
    let mut failed=false;
    for len in lengths {
        let mut reference=Vec::new();
        for state in &mut states {
            let timer=Instant::now();
            let logits=m.prefill(state, &tokens[prev..len], &mut |_| {});
            let bytes: usize = state.layers.iter().map(|l| match l {
                LayerState::Attn{k,v,..}=>k.storage_bytes()+v.storage_bytes(), _=>0
            }).sum();
            let (same,kl)=if reference.is_empty() { reference=logits.clone(); (true,0.0) } else { panel(&reference,&logits)? };
            let max_delta=reference.iter().zip(&logits).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
            failed|=!same||kl>0.01;
            eprintln!("LONG mode={:?} tokens={len} delta_tokens={} seconds={:.3} kv_bytes={bytes} top1={same} kl={kl:.8} max_logit_delta={max_delta:.6}",state.kv_types.0,len-prev,timer.elapsed().as_secs_f64());
        }
        prev=len;
    }
    anyhow::ensure!(!failed,"progressive long-context WHT strict gate failed");
    Ok(())
}

#[test]
#[ignore = "requires real Youtu checkpoint and writable archive directory"]
fn youtu_progressive_long_exact() -> anyhow::Result<()> {
    use kitt_inference::tokenizer::Tokenizer;
    use std::time::Instant;
    let path=std::env::var("KITT_YOUTU_Q4_GGUF")?;
    let directory=PathBuf::from(std::env::var("KITT_HKV_TEST_DIR")?);
    let g=Gguf::open(Path::new(&path))?;
    let mut a=MlaModel::load(&g)?;
    let mut b=MlaModel::load(&g)?;
    for m in [&mut a,&mut b] {
        m.set_cache_precision(MlaPrecision::F16);
        m.enable_fast_cpu();
    }
    b.set_hkv(Config{directory,hot_tokens:128,disk_bytes:1024<<20,prefetch:true,epsilon:None})?;
    let tokenizer=Tokenizer::from_gguf(&g)?;
    let text=(0..1000).map(|i|format!("Section {i}: The observatory recorded weather conditions from a coastal station. The technician checked the equipment and filed a daily report.\n")).collect::<String>();
    let tokens=tokenizer.encode(&text)?;
    let lengths=std::env::var("KITT_LONG_LENGTHS").unwrap_or("256,512,1024,2048".into())
        .split(',').map(str::parse::<usize>).collect::<Result<Vec<_>,_>>()?;
    anyhow::ensure!(!lengths.is_empty() && lengths[0]>=256 && lengths.windows(2).all(|w|w[0]<w[1]) && *lengths.last().unwrap()<=tokens.len(),"invalid lengths");
    let ctx=lengths.last().unwrap()+32;
    let mut sa=a.new_state(ctx)?;
    let mut sb=b.new_state(ctx)?;
    let mut prev=0;
    for len in lengths {
        let timer=Instant::now();
        let ra=a.prefill(&tokens[prev..len],&mut sa)?;
        let f16_s=timer.elapsed().as_secs_f64();
        let timer=Instant::now();
        let rb=b.prefill(&tokens[prev..len],&mut sb)?;
        let archive_s=timer.elapsed().as_secs_f64();
        let exact=ra==rb && ra.iter().all(|x|x.is_finite());
        eprintln!("LONG mode=MLA tokens={len} delta_tokens={} f16_seconds={f16_s:.3} archive_seconds={archive_s:.3} exact={exact}",len-prev);
        assert!(exact,"exact archive logits mismatch");
        prev=len;
    }
    let rewind=128;
    sa.truncate(rewind)?;
    sb.truncate(rewind)?;
    assert_eq!(a.prefill(&[123,456,789],&mut sa)?,b.prefill(&[123,456,789],&mut sb)?);
    Ok(())
}

/// Real MLA cache geometry, synthetic finite inputs, one layer (not a
/// real model inference at 128K). Compare all weighted output elements.
#[test]
fn synthetic_hkv_128k_attention_and_rewind() -> anyhow::Result<()> {
    use kitt_inference::mla_cache::MlaCache;
    use std::time::Instant;
    const RANK:usize=512;
    const ROPE:usize=64;
    const CTX:usize=131072;
    const HEADS:usize=16;
    let config=Config{directory:std::env::temp_dir(),hot_tokens:512,disk_bytes:256<<20,prefetch:true,epsilon:None};
    let (ram,disk)=config.estimate(CTX,RANK+ROPE,1).unwrap();
    let mut base=MlaCache::new(CTX,RANK,ROPE,MlaPrecision::F16)?;
    let mut tier=MlaCache::new_tiered(CTX,RANK,ROPE,&config)?;
    let pattern=|row:usize,col:usize| -> f32 { (((row.wrapping_mul(997)^col.wrapping_mul(733).wrapping_add(row>>4)) & 1023) as f32-512.)/512. };
    let q=(0..HEADS*(RANK+ROPE)).map(|i|pattern(99991,i)).collect::<Vec<_>>();
    let mut row=vec![0.;RANK+ROPE];
    let mut prev=0;
    for n in [32768,65536,CTX] {
        for i in prev..n {
            for (j,x) in row.iter_mut().enumerate(){*x=pattern(i,j);}
            base.append(&row[..RANK],&row[RANK..])?;
            tier.append(&row[..RANK],&row[RANK..])?;
        }
        let start=Instant::now();
        let a=base.attend(&q,HEADS,0.0625)?;
        let a_s=start.elapsed().as_secs_f64();
        let start=Instant::now();
        let b=tier.attend(&q,HEADS,0.0625)?;
        let b_s=start.elapsed().as_secs_f64();
        let max_delta=a.iter().zip(&b).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
        eprintln!("SYNTHETIC tokens={n} heads={HEADS} width={} F16_s={a_s:.3} HKV_s={b_s:.3} max_delta={max_delta:.9}",RANK+ROPE);
        assert_eq!(a,b);
        prev=n;
    }
    let rewind=16001;
    base.truncate(rewind)?;
    tier.truncate(rewind)?;
    for i in rewind..rewind+512 {
        for (j,x) in row.iter_mut().enumerate(){*x=pattern(i+CTX,j);}
        base.append(&row[..RANK],&row[RANK..])?;
        tier.append(&row[..RANK],&row[RANK..])?;
    }
    assert_eq!(base.attend(&q,HEADS,0.0625)?,tier.attend(&q,HEADS,0.0625)?);
    eprintln!("SYNTHETIC 128K one-layer exact attention; planned ram={ram} disk={disk}; rewrite exact");
    Ok(())
}
