use kitt_inference::{gguf::Gguf, mla_cache::MlaPrecision, mla_model::MlaModel};

#[test]
#[ignore = "requires pinned Youtu GGUF"]
fn prefix_reset_prefill_and_cache_precision() -> anyhow::Result<()> {
    let path = std::env::var("KITT_MLA_GGUF")?;
    let g = Gguf::open(std::path::Path::new(&path))?;
    let mut m = MlaModel::load(&g)?;
    let ids = [128000, 42, 16];
    let mut s = m.new_state(32)?;
    let first = m.prefill(&ids[..2], &mut s)?;
    let all = m.forward(ids[2], &mut s)?;
    assert_eq!(s.len(), 3);
    s.truncate(1)?;
    let again = m.prefill(&ids[1..], &mut s)?;
    assert_eq!(all, again);
    s.reset();
    assert_eq!(s.len(), 0);
    let second = m.prefill(&ids[..2], &mut s)?;
    assert_eq!(first, second);
    let mut s2 = m.new_state(32)?;
    m.advance(ids[0], &mut s2)?;
    m.advance(ids[1], &mut s2)?;
    let last = m.forward(ids[2], &mut s2)?;
    assert_eq!(all, last);
    assert!(s.truncate(3).is_err());
    for p in [MlaPrecision::F16, MlaPrecision::Q8] {
        m.set_cache_precision(p);
        let mut st = m.new_state(32)?;
        let y = m.prefill(&ids, &mut st)?;
        let max = all
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        eprintln!("{p:?} max logits diff {max}");
        assert!(max < 1.0, "unexpected precision drift: {p:?} {max}");
        let pick = |x: &[f32]| kitt_inference::ops::argmax(x);
        assert_eq!(pick(&all), pick(&y));
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned Youtu GGUF, qualified fast host prefill"]
fn actual_batched_prefill_matches_serial() -> anyhow::Result<()> {
    let path = std::env::var("KITT_MLA_GGUF")?;
    let g = Gguf::open(std::path::Path::new(&path))?;
    let mut m = MlaModel::load(&g)?;
    m.enable_fast_cpu();
    m.set_cache_precision(MlaPrecision::F16);
    assert_eq!(m.prefill_chunk(), 16);
    let mut serial = m.new_state(64)?;
    let mut batch = m.new_state(64)?;
    let ids = [128000,17,605,220,17,313,342,819,17,605,220,17,313,342,819,17,605,220,17];
    m.advance(ids[0], &mut serial)?;
    m.advance(ids[0], &mut batch)?;
    let t = std::time::Instant::now();
    let b = m.prefill(&ids[1..], &mut batch)?;
    let elapsed_batch = t.elapsed();
    let t = std::time::Instant::now();
    for &token in &ids[1..ids.len()-1] { m.advance(token, &mut serial)?; }
    let a = m.forward(ids[ids.len()-1], &mut serial)?;
    eprintln!("actual chunked prefill {elapsed_batch:?}; tokenwise {:?}",t.elapsed());
    assert_eq!(a,b);
    assert_eq!(m.forward(42, &mut serial)?,m.forward(42, &mut batch)?);
    serial.truncate(2)?;
    batch.truncate(2)?;
    for &token in &ids[2..ids.len()-1] { m.advance(token, &mut serial)?; }
    assert_eq!(m.forward(ids[ids.len()-1], &mut serial)?,m.prefill(&ids[2..], &mut batch)?);
    Ok(())
}
