//! Adjacent rotary pairs must match CPU coordinates and scaled frequencies.
use kitt_inference::{backend::Backend, cuda::Gpu};

#[test]
#[ignore = "requires a physical CUDA device"]
fn adjacent_rope_matches_scalar_multiple_heads_and_positions() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let gpu: &dyn Backend = &gpu;
    let stride = 8;
    let per = 2;
    let tokens = 3;
    let n_rot = 6;
    let inv: [f64; 3] = [1.0, 0.2, 0.001];
    let start = 19i32;
    let input: Vec<f32> = (0..tokens*per*stride).map(|i| (i as f32 * 0.17).sin()).collect();
    let mut expected = input.clone();
    for (head, row) in expected.chunks_exact_mut(stride).enumerate() {
        for (i, freq) in inv.iter().enumerate() {
            let (s, c) = (((start as usize + head / per) as f64) * freq).sin_cos();
            let (a, b) = (row[2*i], row[2*i+1]);
            row[2*i] = a*c as f32 - b*s as f32;
            row[2*i+1] = a*s as f32 + b*c as f32;
        }
    }
    let data = gpu.zeros::<f32>(input.len())?;
    gpu.put(&input, &data, 0)?;
    let positions = gpu.zeros::<i32>(2)?;
    gpu.put(&[start, 0], &positions, 0)?;
    let bits = inv.map(f64::to_bits);
    let freq = gpu.zeros::<u64>(bits.len())?;
    gpu.put(&bits, &freq, 0)?;
    gpu.rope_adjacent(data.addr(), stride, tokens*per, per, n_rot, positions.addr(), freq.addr())?;
    let got = gpu.get::<f32>(&data, 0, input.len())?;
    assert!(got.iter().zip(&expected).all(|(a, b)| (a-b).abs() < 2e-6));
    assert!(gpu.rope_adjacent(data.addr(), stride, tokens*per, per, n_rot+1, positions.addr(), freq.addr()).is_err());
    Ok(())
}
