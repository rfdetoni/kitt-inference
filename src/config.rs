//! Model hyperparameters read from GGUF metadata, plus the per-architecture table.

use crate::gguf::Gguf;
use anyhow::{Context, bail, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind { Delta, Attn }

/// Standalone EAGLE3 1-layer draft head parameters.
#[derive(Clone, Debug)]
pub struct Eagle3Config {
    pub extract_layers: [usize; 3],
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub draft_vocab: usize,
    pub norm_before_residual: bool,
    pub rope_neox: bool,
    pub d2t: Vec<i32>,
}

/// Standalone DFlash parallel block-diffusion draft model parameters.
#[derive(Clone, Debug)]
pub struct DFlashConfig {
    pub target_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub sliding_window: usize,
    pub layer_swa: Vec<bool>,
    pub input_embedding_scale: f32,
    pub output_multiplier: f32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub sample_from_anchor: bool,
}

impl DFlashConfig {
    pub fn is_dflash2(&self) -> bool { self.selector_rank > 0 }
}

/// What differs between the supported architectures; everything else comes from GGUF metadata.
struct Arch {
    /// DeltaNet layers with full attention every `full_attention_interval` layers; otherwise all attention.
    hybrid: bool,
    /// `attn_q` is [query | sigmoid output gate] per head (2 * head_dim wide).
    q_gate: bool,
    /// DeltaNet value head h reads key head h / (nv / nk) (llama.cpp qwen3next), not h % nk.
    k_interleave: bool,
    /// Canonical tensor suffix to this architecture's suffix.
    aliases: &'static [(&'static str, &'static str)],
}

fn arch(name: &str) -> Option<Arch> {
    const FFN_NORM: &[(&str, &str)] = &[("post_attention_norm.weight", "ffn_norm.weight")];
    const SENSENOVA_LOOP: &[(&str, &str)] = &[
        ("mhc_attn.weight", "hc_attn_fn.weight"),
        ("mhc_attn.bias", "hc_attn_fn.bias"),
        ("mhc_ffn.weight", "hc_ffn_fn.weight"),
        ("mhc_ffn.bias", "hc_ffn_fn.bias"),
    ];
    Some(match name {
        "qwen35" | "qwen35moe" => Arch { hybrid: true, q_gate: true, k_interleave: false, aliases: &[] },
        // SenseNova-Loop: Qwen3.5 hybrid DeltaNet/Attn with shared-weight looped middle layers and mHC Sinkhorn routing.
        "sensenova_loop" => Arch { hybrid: true, q_gate: true, k_interleave: false, aliases: SENSENOVA_LOOP },
        // Qwen3.8-Flash-Next: qwen35-style DeltaNet pairing, plus hyper-connections and PLE read from metadata.
        "qwen4exp" => Arch { hybrid: true, q_gate: true, k_interleave: false, aliases: &[] },
        "qwen3next" => Arch { hybrid: true, q_gate: true, k_interleave: true, aliases: &[] },
        // Recursive Flint: Qwen-style attention with sliding windows, per-head QK norms and attention sinks.
        "flint" => Arch { hybrid: false, q_gate: false, k_interleave: false, aliases: FFN_NORM },
        "muse-glimmer" | "ouro" => Arch { hybrid: false, q_gate: false, k_interleave: false, aliases: &[] },
        "qwen2" | "qwen3" | "qwen3moe" | "minicpm5_moe" | "nanbeige" | "llama" | "granitemoe" | "smollm3" => Arch { hybrid: false, q_gate: false, k_interleave: false, aliases: FFN_NORM },
        _ => return None,
    })
}

/// `prism.hadamard.*`: matrices stored as `W diag(s) H^T` over blocks of `block` input columns (H the normalized
/// Sylvester-Walsh-Hadamard matrix, s a vector of +1 and -1), so their input x has to become `H (s x)` first.
/// Loyal's explicit-post instead stores W H diag(s), so its input becomes diag(s) H x.
/// Dense trunks can independently have a plain or rotated token embedding and head.
/// agentionai's Gyro files rotate only the routed experts: the layer input before gate and up, the SwiGLU output
/// before down; the router and the shared expert see the unrotated values. PrismML's Ternary Bonsai files (`dense`)
/// rotate trunk matrices except `ssm_alpha` / `ssm_beta`, may rotate the output head, and store the token embedding
/// rotated (a looked-up row z becomes `s (H z)`); with `gdn_v_grouped` the input of `ssm_out` is first reordered from
/// the tiled value-head order [hd, nk, rep] to the grouped one [hd, rep, nk].
#[derive(Clone)]
pub struct Hadamard { pub block: usize, signs: Vec<Vec<f32>>, pub dense: bool, pub signs_after: bool, pub rotate_embedding: bool, pub rotate_output: bool, gdn_v_grouped: bool }

impl std::fmt::Debug for Hadamard {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Hadamard {{ block: {}, widths: {:?}, dense: {} }}", self.block, self.signs.iter().map(|s| s.len()).collect::<Vec<_>>(), self.dense)
    }
}

impl Hadamard {
    fn from_gguf(g: &Gguf) -> anyhow::Result<Option<Hadamard>> {
        use crate::gguf::Value;
        let key = |k: &str| g.meta.get(&format!("prism.hadamard.{k}"));
        let Some(version) = key("version") else { return Ok(None) };
        let text = |k: &str| key(k).and_then(|v| v.as_str()).unwrap_or("");
        let arr = |k: &str| key(k).and_then(|v| v.as_arr()).unwrap_or(&[]);
        let flag = |k: &str| key(k).is_some_and(|v| matches!(v, Value::Bool(true)));
        let block = key("block_size").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let tied = flag("tied_output");
        anyhow::ensure!(matches!(version.as_u64(), Some(1 | 2)) && (version.as_u64() == Some(2)) == tied
            && text("transform") == "normalized-sylvester-walsh-hadamard" && text("axis") == "input-last-dimension"
            && block > 1 && block.is_power_of_two(),
            "unsupported prism.hadamard metadata (version {version:?}, tied_output {tied}, transform {:?}, axis {:?}, block_size {block})", text("transform"), text("axis"));
        let mut named: Vec<&str> = arr("weight_names").iter().map(|v| v.as_str().context("invalid Hadamard weight name")).collect::<anyhow::Result<_>>()?;
        anyhow::ensure!(!named.is_empty(), "empty Hadamard weight manifest");
        named.sort_unstable();
        let inverse: Vec<&str> = arr("inverse_weight_names").iter().map(|v| v.as_str().context("invalid inverse tensor name")).collect::<anyhow::Result<_>>()?;
        let routed = |n: &str| ["gate", "up", "down"].iter().any(|r| n.ends_with(&format!(".ffn_{r}_exps.weight")));
        // Every matrix that llama.cpp's loader lets a file rotate (it only rotates inputs of the plain matmul path).
        const KINDS: [&str; 10] = ["attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "ssm_out"];
        let foldable = |n: &str| n == "output.weight" || n.starts_with("blk.") && KINDS.iter().any(|k| n.ends_with(&format!(".{k}.weight")));
        let mut want: Vec<&str> = g.tensors.keys().map(|n| n.as_str()).filter(|n| routed(n)).collect();
        // Dense files can keep the embedding and output in their original basis (Loyal).
        let dense = !inverse.is_empty() || named.iter().any(|n| foldable(n));
        let rotate_embedding = inverse == ["token_embd.weight"];
        let rotate_output = tied || named.contains(&"output.weight");
        let signs_after = text("sign_mode") == "explicit-post";
        if dense {
            // All eligible trunk projections must be rotated; embeddings/head may be plain independently.
            // The MTP block (when stored) remains plain. Arbitrary mixed projections are rejected rather
            // than accidentally applying the wrong basis in a shared activation fast path.
            anyhow::ensure!((inverse.is_empty() || rotate_embedding) && want.is_empty(), "unsupported prism.hadamard.inverse_weight_names {inverse:?} (only token_embd.weight of a dense model)");
            let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
            let meta_n = |k: &str| g.meta.get(&format!("{arch}.{k}")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let nextn = meta_n("nextn_predict_layers");
            let first_draft = if nextn > 0 { meta_n("block_count").saturating_sub(nextn) } else { usize::MAX };
            let draft = |n: &str| n.strip_prefix("blk.").and_then(|r| r.split('.').next()?.parse::<usize>().ok()).is_some_and(|b| b >= first_draft);
            anyhow::ensure!(!named.iter().any(|n| draft(n)), "prism.hadamard.weight_names lists matrices of the MTP draft block: only a plain draft block is supported");
            want = g.tensors.keys().map(|n| n.as_str()).filter(|n| foldable(n) && !draft(n) && (*n != "output.weight" || rotate_output)).collect();
            // A tied head uses the same stored basis as its embedding.
            anyhow::ensure!(!tied || rotate_embedding, "prism.hadamard.tied_output needs a rotated token embedding");
            anyhow::ensure!(g.tensors.contains_key("output.weight") || rotate_embedding == tied,
                "a shared head must use the same rotation as token_embd.weight");
        } else {
            anyhow::ensure!(!tied, "prism.hadamard.tied_output needs a rotated token_embd.weight");
        }
        want.sort_unstable();
        anyhow::ensure!(named == want, "prism.hadamard.weight_names lists {} tensors, the file has {} {}: only files with all of them rotated are supported",
            named.len(), want.len(), if dense { "rotatable matrices" } else { "routed expert tensors" });
        anyhow::ensure!(!tied || !g.tensors.contains_key("output.weight"), "prism.hadamard.tied_output with an output.weight");
        let mut widths: Vec<usize> = want.iter().chain(&inverse).map(|n| {
            g.tensors.get(*n).and_then(|t| t.dims.first()).copied().map(|d| d as usize)
                .with_context(|| format!("missing or invalid rotated tensor {n}"))
        }).collect::<anyhow::Result<_>>()?;
        widths.sort_unstable();
        widths.dedup();
        anyhow::ensure!(widths.iter().all(|w| w % block == 0), "prism.hadamard.block_size {block} does not divide the input widths {widths:?}");
        let signs = match text("sign_mode") {
            "identity" => widths.iter().map(|&w| vec![1f32; w]).collect(),
            "explicit" | "explicit-post" => {
                let sw: Vec<usize> = arr("sign_widths").iter().map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()).context("invalid Hadamard sign width")).collect::<anyhow::Result<_>>()?;
                let total = sw.iter().try_fold(0usize, |sum, &n| sum.checked_add(n)).context("Hadamard sign widths overflow")?;
                let mut unique = sw.clone(); unique.sort_unstable(); unique.dedup();
                anyhow::ensure!(unique.len() == sw.len() && !sw.contains(&0), "duplicate or zero Hadamard sign width");
                let sv: Vec<f32> = arr("sign_values").iter().map(|v| match *v {
                    Value::I8(v) => v as f32, Value::I16(v) => v as f32, Value::I32(v) => v as f32, Value::I64(v) => v as f32,
                    _ => v.as_f32().unwrap_or(0.0),
                }).collect();
                anyhow::ensure!(total == sv.len() && sv.iter().all(|v| v.abs() == 1.0), "prism.hadamard sign_widths / sign_values are inconsistent");
                let mut at = 0;
                let all: Vec<Vec<f32>> = sw.iter().map(|&w| { at += w; sv[at - w..at].to_vec() }).collect();
                anyhow::ensure!(widths.iter().all(|w| all.iter().any(|s| s.len() == *w)), "prism.hadamard has no sign vector for one of the widths {widths:?}");
                all
            }
            mode => bail!("unsupported prism.hadamard.sign_mode {mode:?}"),
        };
        Ok(Some(Hadamard { block, signs, dense, signs_after, rotate_embedding, rotate_output, gdn_v_grouped: flag("gdn_v_grouped") }))
    }

    /// The input of `ssm_out` (value heads in the tiled order of `nk` key heads, `nv` value heads of `hd` values)
    /// becomes `H (s x)`, first regrouped when the file says so.
    pub fn rotate_ssm_out(&self, x: &mut [f32], nk: usize, nv: usize) {
        if let Some(p) = self.ssm_out_perm(x.len(), nk, nv) {
            let y = x.to_vec();
            for (o, &i) in x.iter_mut().zip(&p) { *o = y[i as usize]; }
        }
        self.rotate(x);
    }

    /// Where entry j of the regrouped `ssm_out` input comes from (`None`: no reorder). The tiled order has entry
    /// h + hd (k + nk r), the grouped one h + hd (r + rep k).
    pub fn ssm_out_perm(&self, n: usize, nk: usize, nv: usize) -> Option<Vec<u32>> {
        if !self.gdn_v_grouped || nk == 0 || nv == 0 { return None; }
        let rep = nv / nk;
        if rep <= 1 { return None; }
        let hd = n / nv;
        Some((0..n).map(|j| { let (h, r, k) = (j % hd, j / hd % rep, j / hd / rep); (h + hd * (k + nk * r)) as u32 }).collect())
    }

    /// The signs for an input of `n` values.
    pub fn signs(&self, n: usize) -> &[f32] {
        self.signs.iter().find(|s| s.len() == n).unwrap_or_else(|| panic!("no prism.hadamard signs for width {n}"))
    }

    /// Apply H(s x) for explicit signs, or s(H x) for explicit-post, block by block.
    pub fn rotate(&self, x: &mut [f32]) {
        let signs = self.signs(x.len());
        if !self.signs_after { for (v, s) in x.iter_mut().zip(signs) { *v *= s; } }
        Self::fwht(x, self.block);
        if self.signs_after { for (v, s) in x.iter_mut().zip(signs) { *v *= s; } }
    }

    /// `x` becomes `H x` per `block` values: the fast Walsh-Hadamard transform in natural (Sylvester) order, where
    /// entry (r, c) of H is (-1)^popcount(r & c) / sqrt(block).
    fn fwht(x: &mut [f32], block: usize) {
        let scale = 1.0 / (block as f32).sqrt();
        for v in x.chunks_exact_mut(block) {
            let mut len = 1;
            while len < block {
                for i in (0..block).step_by(2 * len) {
                    for j in i..i + len { let (a, c) = (v[j], v[j + len]); v[j] = a + c; v[j + len] = a - c; }
                }
                len *= 2;
            }
            for a in v { *a *= scale; }
        }
    }

    pub fn rotated(&self, x: &[f32]) -> Vec<f32> { let mut y = x.to_vec(); self.rotate(&mut y); y }

    /// Invert the input rotation, with the sign multiplication in the opposite order.
    pub fn unrotate(&self, x: &mut [f32]) {
        let signs = self.signs(x.len());
        if self.signs_after { for (v, s) in x.iter_mut().zip(signs) { *v *= s; } }
        Self::fwht(x, self.block);
        if !self.signs_after { for (v, s) in x.iter_mut().zip(signs) { *v *= s; } }
    }
}

#[test]
fn hadamard_rotation_is_the_matrix_product() {
    for signs_after in [false, true] {
        let h = Hadamard { block: 8, signs: vec![(0..16).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect()], dense: true, signs_after, rotate_embedding: true, rotate_output: true, gdn_v_grouped: true };
        let x: Vec<f32> = (0..16).map(|i| (i * i) as f32 - 20.0).collect();
        let y = h.rotated(&x);
        for r in 0..16 {
            let want: f32 = (0..8).map(|c| { let i: usize = r / 8 * 8 + c; (if (r % 8 & c as usize).count_ones() % 2 == 1 { -1.0 } else { 1.0 }) * h.signs(16)[if signs_after { r } else { i }] * x[i] }).sum::<f32>() / 8f32.sqrt();
            assert!((y[r] - want).abs() < 1e-4, "{r}: {} vs {want}", y[r]);
        }
        let mut back = y;
        h.unrotate(&mut back);
        assert!(back.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-4), "unrotate: {back:?} vs {x:?}");
    }
}

#[test]
fn hadamard_ssm_out_regroups_the_value_heads() {
    // 2 key heads, 4 value heads of 2 values: tiled order is (k, r) = (0,0) (1,0) (0,1) (1,1), grouped (0,0) (0,1) (1,0) (1,1).
    let h = Hadamard { block: 8, signs: vec![vec![1.0; 8]], dense: true, signs_after: false, rotate_embedding: true, rotate_output: true, gdn_v_grouped: true };
    assert_eq!(h.ssm_out_perm(8, 2, 4).unwrap(), [0, 1, 4, 5, 2, 3, 6, 7]);
    assert!(h.ssm_out_perm(8, 4, 4).is_none());
}

/// A dense rotated file with an MTP draft block (Ternary Bonsai 2.5 `-mtp`): the trunk's matrices are listed, the
/// draft block's are not. Without `nextn_predict_layers` that block is trunk and the list is short; a list that names
/// the draft block is refused, since the forward runs it plain.
#[test]
fn hadamard_dense_draft_block_is_plain() {
    let mats = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
    let write = |tag: &str, nextn: u32, listed: &[String]| -> std::path::PathBuf {
        let s = |b: &mut Vec<u8>, v: &str| { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); };
        let st = |v: &str| { let mut p = Vec::new(); s(&mut p, v); p };
        let strs = |vs: &[String]| { let mut p = 8u32.to_le_bytes().to_vec(); p.extend((vs.len() as u64).to_le_bytes()); for v in vs { s(&mut p, v); } p };
        let (mut kv, mut n_kv) = (Vec::new(), 0u64);
        let mut put = |k: &str, t: u32, p: Vec<u8>| { s(&mut kv, k); kv.extend(t.to_le_bytes()); kv.extend(p); n_kv += 1; };
        put("general.architecture", 8, st("qwen3"));
        put("qwen3.block_count", 4, 2u32.to_le_bytes().to_vec());
        put("qwen3.nextn_predict_layers", 4, nextn.to_le_bytes().to_vec());
        put("prism.hadamard.version", 4, 1u32.to_le_bytes().to_vec());
        put("prism.hadamard.transform", 8, st("normalized-sylvester-walsh-hadamard"));
        put("prism.hadamard.axis", 8, st("input-last-dimension"));
        put("prism.hadamard.block_size", 4, 8u32.to_le_bytes().to_vec());
        put("prism.hadamard.sign_mode", 8, st("identity"));
        put("prism.hadamard.weight_names", 9, strs(listed));
        put("prism.hadamard.inverse_weight_names", 9, strs(&["token_embd.weight".to_string()]));
        let names: Vec<String> = ["token_embd.weight", "output.weight"].map(String::from).into_iter()
            .chain((0..2).flat_map(|b| mats.map(|m| format!("blk.{b}.{m}.weight")))).collect();
        let mut g = b"GGUF".to_vec();
        g.extend(3u32.to_le_bytes());
        g.extend((names.len() as u64).to_le_bytes());
        g.extend(n_kv.to_le_bytes());
        g.extend(kv);
        for (i, n) in names.iter().enumerate() {
            s(&mut g, n);
            g.extend(2u32.to_le_bytes());
            for d in [16u64, 16] { g.extend(d.to_le_bytes()); }
            g.extend(0u32.to_le_bytes());
            g.extend((i as u64 * 1024).to_le_bytes());
        }
        while g.len() % 32 != 0 { g.push(0); }
        g.resize(g.len() + names.len() * 1024, 0);
        let p = std::env::temp_dir().join(format!("strata-hadamard-draft-{tag}-{}.gguf", std::process::id()));
        std::fs::write(&p, g).unwrap();
        p
    };
    let check = |p: std::path::PathBuf| { let r = Hadamard::from_gguf(&crate::gguf::Gguf::open(&p).unwrap()).map(|h| h.is_some()); std::fs::remove_file(&p).ok(); r };
    let trunk: Vec<String> = std::iter::once("output.weight".to_string()).chain(mats.map(|m| format!("blk.0.{m}.weight"))).collect();
    assert!(check(write("plain", 1, &trunk)).unwrap());
    let e = check(write("no-nextn", 0, &trunk)).unwrap_err().to_string();
    assert!(e.contains("lists 8 tensors, the file has 15"), "{e}");
    let all: Vec<String> = trunk.iter().cloned().chain(mats.map(|m| format!("blk.1.{m}.weight"))).collect();
    let e = check(write("listed", 1, &all)).unwrap_err().to_string();
    assert!(e.contains("MTP draft block"), "{e}");
}

/// Granite 3.1 uses explicit muP scales instead of Llama/Qwen's defaults.
#[derive(Clone, Copy, Debug)]
pub struct GraniteScales {
    pub embedding: f32,
    pub attention: f32,
    pub residual: f32,
    pub logit_divisor: f32,
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub granite_scales: Option<GraniteScales>,
    /// Muse Glimmer output multiplier and tanh cap, read from GGUF.
    pub muse_logits: Option<(f32, f32)>,
    pub arch: String,
    pub n_layer: usize,
    pub n_nextn: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    /// Qwen3-VL/3.5 M-RoPE section sizes (sum = `n_rot/2`); `None` uses 1-D RoPE.
    pub mrope_sections: Option<[usize; 4]>,
    pub rope_base: f32,
    /// Llama-3 GGUF Q/K rows use adjacent pairs and per-pair frequency factors.
    /// CPU inverse frequencies include the validated rope_freqs.weight divisor.
    pub adjacent_inv_freq: Option<Vec<f64>>,
    pub eps: f32,
    pub n_vocab: usize,
    /// Dense FFN size (0 for MoE).
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    /// Leading layers with a dense FFN; the rest are MoE (0 when the whole model is MoE).
    pub n_dense: usize,
    /// 0 = no extra scale.
    pub expert_weights_scale: f32,
    /// Router activation is sigmoid (Flint) instead of softmax.
    pub router_sigmoid: bool,
    /// The rotation of the routed experts' inputs (Gyro files), if the file asks for one.
    pub hadamard: Option<Hadamard>,
    /// Sliding-window width for the layers flagged in `swa` (0 = all layers are dense).
    pub n_swa: usize,
    /// Per-layer sliding-window attention (Flint). Empty for architectures without it.
    pub swa: Vec<bool>,
    /// Per-layer RoPE; Flint's full-attention layers use no positional encoding.
    pub rope_layer: Vec<bool>,
    /// Per-head learned attention sinks (`blk.N.attn_sinks.weight`).
    pub attn_sinks: bool,
    /// DeltaNet sizes, 0 without DeltaNet layers.
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub ssm_conv: usize,
    /// Hyper-connection residual streams and their low rank (qwen4exp; 0 = plain residual).
    pub hc_n: usize,
    pub hc_rank: usize,
    /// SenseNova-Loop manifold-constrained hyper-connection (mHC) stream count (0 = none) and per-layer phase flags
    /// (`0` = plain, `1` = enter, `4` = carry, `2` = leave, `3` = enter+leave).
    pub mhc_streams: usize,
    pub mhc_layer_kinds: Vec<u8>,
    /// Physical weight layer index for each virtual execution layer `0..n_layer` (`phys_layer[il] == il` unless looped).
    pub phys_layer: Vec<usize>,
    /// Physical block count for Nanbeige; intermediate loop boundaries apply output RMSNorm.
    pub loop_norm_interval: usize,
    /// Per-layer (n-gram) embedding width (qwen4exp; 0 = none).
    pub n_embd_ple: usize,
    /// QSA sparse attention indexer (qwen4exp): heads, head size, and the number of cells kept per row
    /// (0 = dense attention).
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    /// Mixer of each main layer (MTP layers are attention).
    pub layers: Vec<LayerKind>,
    pub q_gate: bool,
    pub k_interleave: bool,
    pub aliases: &'static [(&'static str, &'static str)],
    pub eagle3: Option<Eagle3Config>,
    pub dflash: Option<DFlashConfig>,
}

/// Architectures with their own forward and server outside `ModelConfig` (`src/main.rs` dispatches on them).
pub const OWN_ARCHS: [&str; 11] = ["gemma4", "glm5-next", "deepseek41", crate::hy4::ARCH, crate::kolibri::ARCH, crate::gigachat4::ARCH, crate::inkling2::ARCH, crate::inkling2::ARCH_RUNS, crate::raon::ARCH, crate::nemotron_chat::ARCH, crate::mla_chat::ARCH];

impl ModelConfig {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<ModelConfig> {
        ensure!(!g.meta.contains_key("kitt.stage.origin"), "scoped artifact requires rpc-worker with explicit digest and range");
        Self::from_gguf_impl(g, None)
    }
    pub(crate) fn from_stage(g: &Gguf, range: std::ops::Range<usize>) -> anyhow::Result<ModelConfig> {
        Self::from_gguf_impl(g, Some(range))
    }
    fn from_gguf_impl(g: &Gguf, stage: Option<std::ops::Range<usize>>) -> anyhow::Result<ModelConfig> {
        let arch = g.get("general.architecture")?.as_str().context("general.architecture")?.to_string();
        ensure!(stage.is_none() || matches!(arch.as_str(), "qwen2" | "qwen3"), "unsupported scoped architecture");
        let Some(a) = self::arch(&arch) else {
            ensure!(!OWN_ARCHS.contains(&arch.as_str()), "'{arch}' models run with chat, generate, bench and serve only");
            bail!("unsupported architecture '{arch}' (supported: qwen2, qwen3, qwen3moe, qwen3next, qwen35, qwen35moe, qwen4exp, flint, sensenova_loop, minicpm5_moe, muse-glimmer, nanbeige, ouro (fixed CPU), llama [Llama-3 BPE + explicit RoPE factors], granitemoe, smollm3)")
        };
        let opt = |k: &str| g.meta.get(&format!("{arch}.{k}")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let req = |k: &str| -> anyhow::Result<usize> {
            let key = format!("{arch}.{k}");
            Ok(g.get(&key)?.as_u64().with_context(|| format!("{key}: not an integer"))? as usize)
        };
        let f = |k: &str| g.meta.get(&format!("{arch}.{k}")).and_then(|v| v.as_f32());
        let n_nextn = opt("nextn_predict_layers");
        let n_phys = req("block_count")?.checked_sub(n_nextn).context("nextn exceeds block_count")?;
        let nanbeige = arch == "nanbeige";
        let ouro = arch == "ouro";
        let full_stack_loop = nanbeige || ouro;
        let (n_layer, loop_norm_interval) = if full_stack_loop {
            let loop_key = format!("{arch}.num_loops");
            let n_loops = match g.meta.get(&loop_key) {
                None if nanbeige => 1,
                None => bail!("missing {loop_key}"),
                Some(v) => usize::try_from(v.as_u64().with_context(|| format!("invalid {loop_key}"))?)?,
            };
            let total = n_phys.checked_mul(n_loops).with_context(|| format!("{arch} logical layer count overflow"))?;
            ensure!(n_phys > 0 && n_loops > 0 && total <= 512 && n_nextn == 0,
                "unsupported {arch} physical/loop layer count");
            let skip = match g.meta.get(&format!("{arch}.skip_loop_final_norm")) {
                None | Some(crate::gguf::Value::Bool(false)) => false,
                Some(crate::gguf::Value::Bool(true)) => true,
                _ => bail!("invalid {arch}.skip_loop_final_norm"),
            };
            if ouro {
                ensure!(n_loops == 4 && !skip, "Ouro requires four trained loops with every loop norm");
                ensure!(g.meta.get("ouro.early_exit_threshold").is_none_or(|v| v.as_f32() == Some(1.0))
                    && !g.meta.contains_key("ouro.early_exit_step"), "Ouro adaptive exit is not qualified");
            }
            (total, if n_loops > 1 && !skip { n_phys } else { 0 })
        } else { (n_phys, 0) };
        // Loyal retains the upstream MTP count, but ships only the trunk.
        let n_nextn = if g.meta.get("prism.hadamard.sign_mode").and_then(|v| v.as_str()) == Some("explicit-post")
            && !g.tensors.contains_key(&format!("blk.{n_layer}.nextn.eh_proj.weight")) { 0 } else { n_nextn };
        let flags = |k: &str| -> anyhow::Result<Option<Vec<bool>>> {
            let key = format!("{arch}.{k}");
            let Some(v) = g.meta.get(&key) else { return Ok(None) };
            let a = v.as_arr().with_context(|| format!("{key}: not an array"))?;
            anyhow::ensure!(a.len() >= n_layer, "{key} has {} entries for {n_layer} layers", a.len());
            Ok(Some(a[..n_layer].iter().map(|v| match v {
                crate::gguf::Value::Bool(b) => *b,
                _ => v.as_u64().unwrap_or(0) != 0,
            }).collect()))
        };
        let layers: Vec<LayerKind> = if let Some(rec) = flags("attention.recurrent_layers")? {
            rec.into_iter().map(|r| if r { LayerKind::Delta } else { LayerKind::Attn }).collect()
        } else if a.hybrid {
            let every = match opt("full_attention_interval") { 0 => 4, v => v };
            (0..n_layer).map(|il| if (il + 1) % every == 0 { LayerKind::Attn } else { LayerKind::Delta }).collect()
        } else {
            vec![LayerKind::Attn; n_layer]
        };
        let has_delta = layers.contains(&LayerKind::Delta);
        let ssm = |k: &str| if has_delta { req(k) } else { Ok(opt(k)) };
        let (n_embd, n_head) = (req("embedding_length")?, req("attention.head_count")?);
        ensure!(n_head > 0, "attention.head_count must be positive");
        let head_dim = match opt("attention.key_length") { 0 => n_embd / n_head, v => v };
        let n_expert = opt("expert_count");
        anyhow::ensure!(n_expert <= 512, "{n_expert} experts (at most 512 supported)");
        let n_dense = opt("leading_dense_block_count");
        anyhow::ensure!(n_dense <= n_layer, "{n_dense} leading dense blocks for {n_layer} layers");
        if arch == "minicpm5_moe" {
            anyhow::ensure!(opt("expert_gating_func") == 2, "MiniCPM5 requires sigmoid expert gating");
            anyhow::ensure!(opt("expert_count") > 0 && opt("expert_used_count") > 0, "MiniCPM5 requires routed experts");
            anyhow::ensure!(opt("expert_used_count") <= n_expert.min(32),
                "MiniCPM5 selects {} experts per token, at most {} supported", opt("expert_used_count"), n_expert.min(32));
            anyhow::ensure!(g.meta.get(&format!("{arch}.expert_weights_norm")).and_then(|v| v.as_u64()) == Some(1), "MiniCPM5 requires normalized expert weights");
            anyhow::ensure!(opt("attention.value_length") == 0 || opt("attention.value_length") == head_dim, "MiniCPM5 requires equal key and value head sizes");
            let gate_width = n_head.checked_mul(head_dim).context("MiniCPM5 attention gate width overflow")?;
            for il in 0..n_layer {
                let gate = g.tensors.get(&format!("blk.{il}.attn_gate.weight"))
                    .with_context(|| format!("MiniCPM5 layer {il} lacks its attention gate"))?;
                ensure!(gate.dims == [n_embd as u64, gate_width as u64],
                    "MiniCPM5 layer {il} attention gate has shape {:?}, expected [{n_embd}, {gate_width}]", gate.dims);
                if il < n_dense { continue; }
                let router = g.tensors.get(&format!("blk.{il}.ffn_gate_inp.weight"))
                    .with_context(|| format!("MiniCPM5 layer {il} lacks its expert router"))?;
                ensure!(router.dims == [n_embd as u64, n_expert as u64],
                    "MiniCPM5 layer {il} expert router has shape {:?}, expected [{n_embd}, {n_expert}]", router.dims);
                let bias = g.tensors.get(&format!("blk.{il}.exp_probs_b.bias"))
                    .with_context(|| format!("MiniCPM5 layer {il} lacks its expert selection bias"))?;
                ensure!(bias.dims == [n_expert as u64],
                    "MiniCPM5 layer {il} expert selection bias has shape {:?}, expected [{n_expert}]", bias.dims);
                use crate::quant::GgmlType::{F16, F32, self};
                ensure!(matches!(GgmlType::from_u32(bias.ty)?, F32 | F16),
                    "MiniCPM5 layer {il} expert selection bias must be F32 or F16");
            }
        }
        let mhc_streams = opt("mhc.streams");
        let loop_start = opt("loop.start");
        let loop_end = opt("loop.end");
        let loop_count = opt("loop.count").max(1);
        let mhc_layer_kinds: Vec<u8> = match g.meta.get(&format!("{arch}.mhc.layer_kinds")).and_then(|v| v.as_arr()) {
            Some(arr) if arr.len() >= n_layer => arr[..n_layer].iter().map(|v| v.as_u64().unwrap_or(0) as u8).collect(),
            _ if mhc_streams > 0 && opt("mhc.end") > opt("mhc.start") => {
                let (ms, me) = (opt("mhc.start"), opt("mhc.end"));
                let total_mhc = (ms + (me - ms) * loop_count).min(n_layer);
                (0..n_layer).map(|il| {
                    if il < ms || il >= total_mhc { 0 }
                    else if il == ms { 1 }
                    else if il + 1 == total_mhc { 2 }
                    else { 4 }
                }).collect()
            }
            _ => Vec::new(),
        };
        anyhow::ensure!(mhc_streams == 0 || matches!(mhc_streams, 2 | 4), "unsupported mhc.streams {mhc_streams} (expected 2 or 4)");
        let has_blk = |il: usize| {
            g.tensors.contains_key(&format!("blk.{il}.attn_norm.weight"))
                || g.tensors.contains_key(&format!("blk.{il}.hc_attn_norm.weight"))
        };
        let loop_span = if loop_end > loop_start {
            Some((loop_start, loop_end))
        } else if !mhc_layer_kinds.is_empty() {
            let s = mhc_layer_kinds.iter().position(|&k| k & 1 != 0);
            let e = s.and_then(|st| mhc_layer_kinds[st..].iter().position(|&k| k & 2 != 0).map(|o| st + o + 1));
            s.zip(e).filter(|&(st, en)| en > st)
        } else {
            None
        };
        let first_missing = (0..n_layer).find(|&il| !has_blk(il));
        let phys_layer: Vec<usize> = (0..n_layer).map(|il| {
            if full_stack_loop { il % n_phys } else if stage.is_some() || has_blk(il) {
                il
            } else if let Some((st, en)) = loop_span {
                st + (il.saturating_sub(st)) % (en - st)
            } else if let Some(fm) = first_missing.filter(|&fm| fm > 0) {
                let miss_end = (fm..n_layer).find(|&j| has_blk(j)).unwrap_or(n_layer);
                let span = (miss_end - fm).min(fm).max(1);
                (fm - span) + (il - fm) % span
            } else {
                il
            }
        }).collect();
        let muse = arch == "muse-glimmer";
        let swa = flags("attention.sliding_window_pattern")?.unwrap_or_else(|| {
            (0..n_layer).map(|i| muse && (i + 1) % 4 != 0).collect()
        });
        let rope_layer = if muse { swa.clone() } else if arch == "smollm3" {
            // Official SmolLM3 uses position-free attention every fourth layer.
            let expected: Vec<bool> = (0..n_layer).map(|il| (il + 1) % 4 != 0).collect();
            if let Some(actual) = flags("attention.rope_pattern")? {
                ensure!(actual == expected, "unsupported SmolLM3 NoPE layer pattern");
            }
            expected
        } else {
            flags("attention.rope_pattern")?.unwrap_or_else(|| vec![true; n_layer])
        };
        let n_swa = opt("attention.sliding_window");
        anyhow::ensure!(!swa.contains(&true) || n_swa > 0, "sliding-window layers without attention.sliding_window");
        let stage_dims;
        let emb_dims = if stage.is_some() {
            stage_dims = vec![n_embd as u64, g.get("kitt.stage.vocab")?.as_u64().context("missing scoped vocabulary size")?];
            &stage_dims
        } else { &g.tensors.get("token_embd.weight").context("missing tensor token_embd.weight")?.dims };
        if full_stack_loop {
            let nkv = req("attention.head_count_kv")?;
            let ff = req("feed_forward_length")?;
            let q = n_head.checked_mul(head_dim).with_context(|| format!("{arch} Q width overflow"))?;
            let kv = nkv.checked_mul(head_dim).with_context(|| format!("{arch} KV width overflow"))?;
            ensure!(n_embd > 0 && head_dim > 0 && head_dim % 2 == 0 && nkv > 0 && n_head % nkv == 0 && ff > 0
                && n_expert == 0 && !has_delta && n_swa == 0 && !swa.iter().any(|r| *r)
                && rope_layer.iter().all(|r| *r) && mhc_streams == 0 && opt("hyper_connection.count") == 0
                && opt("embedding_length_per_layer_input") == 0 && opt("attention.indexer.top_k") == 0
                && f("attention.layer_norm_rms_epsilon").is_some_and(|e| e.is_finite() && e > 0.)
                && f("rope.freq_base").is_some_and(|e| e.is_finite() && e > 0.), "unsupported {arch} geometry");
            ensure!(opt("rope.dimension_count") == 0 || opt("rope.dimension_count") == head_dim,
                "{arch} requires full RoPE");
            ensure!(opt("attention.value_length") == 0 || opt("attention.value_length") == head_dim,
                "{arch} requires equal key and value head widths");
            ensure!(g.meta.get("prism.hadamard.version").is_none()
                && g.meta.get(&format!("{arch}.rope.dimension_sections")).is_none()
                && !g.tensors.contains_key("blk.0.attn_sinks.weight"), "unsupported {arch} extension");
            ensure!(emb_dims.len() == 2 && emb_dims[0] == n_embd as u64 && emb_dims[1] > 0, "invalid {arch} embeddings");
            let check = |name: &str, dims: &[usize]| -> anyhow::Result<()> {
                let t = g.tensors.get(name).with_context(|| format!("missing {arch} tensor {name}"))?;
                ensure!(t.dims.iter().copied().eq(dims.iter().map(|&d| d as u64)), "{name}: expected {dims:?}, got {:?}", t.dims);
                let ty = crate::quant::GgmlType::from_u32(t.ty)?;
                ensure!(dims.len() != 1 || matches!(ty, crate::quant::GgmlType::F32), "{name}: {arch} norms must be F32");
                Ok(())
            };
            check("output_norm.weight", &[n_embd])?;
            if ouro || g.tensors.contains_key("output.weight") { check("output.weight", &[n_embd, emb_dims[1] as usize])?; }
            for il in 0..n_phys {
                for (suffix, dims) in [
                    ("attn_norm.weight", &[n_embd][..]), ("ffn_norm.weight", &[n_embd]),
                    ("attn_q.weight", &[n_embd, q]), ("attn_k.weight", &[n_embd, kv]), ("attn_v.weight", &[n_embd, kv]),
                    ("attn_output.weight", &[q, n_embd]), ("ffn_gate.weight", &[n_embd, ff]),
                    ("ffn_up.weight", &[n_embd, ff]), ("ffn_down.weight", &[ff, n_embd]),
                ] { check(&format!("blk.{il}.{suffix}"), dims)?; }
                if ouro {
                    check(&format!("blk.{il}.post_attention_norm.weight"), &[n_embd])?;
                    check(&format!("blk.{il}.post_ffw_norm.weight"), &[n_embd])?;
                }
            }
            for name in g.tensors.keys() {
                if let Some((il, suffix)) = name.strip_prefix("blk.").and_then(|n| n.split_once('.')) {
                    ensure!(il.parse::<usize>().is_ok_and(|i| i < n_phys) &&
                        (matches!(suffix, "attn_norm.weight" | "ffn_norm.weight" | "attn_q.weight" | "attn_k.weight" | "attn_v.weight"
                            | "attn_output.weight" | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight") || ouro && matches!(suffix, "post_attention_norm.weight" | "post_ffw_norm.weight")),
                        "unsupported {arch} block tensor {name}");
                } else if ouro {
                    ensure!(matches!(name.as_str(), "output_norm.weight" | "output.weight" | "token_embd.weight"), "unsupported Ouro tensor {name}");
                }
            }
        }
        let muse_logits = if muse {
            let scale = f("logit_scale").context("Muse Glimmer requires logit_scale")?;
            let cap = f("final_logit_softcapping").unwrap_or(0.0);
            ensure!(scale.is_finite() && scale > 0.0 && cap.is_finite() && cap >= 0.0,
                "invalid Muse Glimmer logit scale/cap");
            let nkv = req("attention.head_count_kv")?;
            ensure!(n_layer > 0 && n_nextn == 0 && n_embd > 0 && head_dim > 0 && nkv > 0
                && n_head % nkv == 0 && n_expert == 0 && !has_delta && opt("feed_forward_length") > 0
                && (opt("rope.dimension_count") == 0 || (opt("rope.dimension_count") <= head_dim && opt("rope.dimension_count") % 2 == 0))
                && head_dim % 2 == 0 && f("attention.layer_norm_rms_epsilon").is_some_and(|e| e.is_finite() && e > 0.0)
                && (opt("attention.value_length") == 0 || opt("attention.value_length") == head_dim),
                "unsupported Muse Glimmer geometry");
            let check = |name: &str, dims: &[u64]| -> anyhow::Result<()> {
                let t = g.tensors.get(name).with_context(|| format!("missing Muse Glimmer tensor {name}"))?;
                ensure!(t.dims == dims, "{name}: expected {dims:?}, got {:?}", t.dims);
                crate::quant::GgmlType::from_u32(t.ty)?;
                Ok(())
            };
            let ne = n_embd as u64;
            let hd = head_dim as u64;
            let q = n_head as u64 * hd;
            let kv = nkv as u64 * hd;
            let ff = opt("feed_forward_length") as u64;
            ensure!(emb_dims.len() == 2 && emb_dims[0] == ne && emb_dims[1] > 0, "invalid Muse Glimmer embeddings");
            check("output.weight", &[ne, emb_dims[1]])?;
            check("output_norm.weight", &[ne])?;
            for il in 0..n_layer {
                for (suffix, dims) in [
                    ("attn_norm.weight", &[ne][..]), ("post_attention_norm.weight", &[ne]),
                    ("ffn_norm.weight", &[ne]), ("post_ffw_norm.weight", &[ne]),
                    ("attn_q_norm.weight", &[hd]), ("attn_k_norm.weight", &[hd]),
                    ("attn_q.weight", &[ne, q]), ("attn_k.weight", &[ne, kv]),
                    ("attn_v.weight", &[ne, kv]), ("attn_gate.weight", &[ne, q]),
                    ("attn_output.weight", &[q, ne]), ("ffn_up.weight", &[ne, ff]),
                    ("ffn_gate.weight", &[ne, ff]), ("ffn_down.weight", &[ff, ne]),
                ] {
                    check(&format!("blk.{il}.{suffix}"), dims)?;
                }
            }
            Some((scale, cap))
        } else { None };
        if arch == "qwen2" {
            // Qwen2/Coder has biased Q/K/V projections but no per-head Q/K RMSNorm.
            // Accept ordinary dense RoPE/SwiGLU only; no custom rotary scaling,
            // sliding windows, recurrent layers or silently omitted bias tensors.
            let nkv = req("attention.head_count_kv")?;
            let ff = opt("feed_forward_length");
            let rotary = opt("rope.dimension_count");
            ensure!(n_layer > 0 && n_layer <= 512 && n_nextn == 0 && n_embd > 0
                && n_head > 0 && nkv > 0 && n_head.is_multiple_of(nkv)
                && head_dim > 0 && head_dim.is_multiple_of(2)
                && n_head.checked_mul(head_dim) == Some(n_embd)
                && (rotary == 0 || rotary == head_dim) && ff > 0 && n_expert == 0
                && !has_delta && n_swa == 0 && !swa.contains(&true) && !rope_layer.contains(&false)
                && opt("hyper_connection.count") == 0 && mhc_streams == 0
                && opt("embedding_length_per_layer_input") == 0 && opt("attention.indexer.head_count") == 0
                && (opt("attention.value_length") == 0 || opt("attention.value_length") == head_dim)
                && f("attention.layer_norm_rms_epsilon").is_some_and(|x| x.is_finite() && x > 0.)
                && f("rope.freq_base").is_none_or(|x| x.is_finite() && x > 0.)
                && phys_layer.iter().copied().eq(0..n_layer)
                && !g.meta.contains_key("qwen2.rope.dimension_sections")
                && !g.meta.contains_key("prism.hadamard.version")
                && g.meta.iter().filter(|(k, _)| k.starts_with("qwen2.rope.scaling."))
                    .all(|(k, v)| k == "qwen2.rope.scaling.type" && v.as_str() == Some("none")),
                "unsupported dense Qwen2 geometry or rotary scaling");
            ensure!(emb_dims.len() == 2 && emb_dims[0] == n_embd as u64 && emb_dims[1] > 0,
                "invalid Qwen2 embedding dimensions");
            let ne = n_embd as u64;
            let kv = nkv.checked_mul(head_dim).context("Qwen2 KV width overflow")? as u64;
            let ff = ff as u64;
            let check = |name: &str, dims: &[u64], bias: bool| -> anyhow::Result<()> {
                let t = g.tensors.get(name).with_context(|| format!("missing Qwen2 tensor {name}"))?;
                ensure!(t.dims == dims, "{name}: expected {dims:?}, got {:?}", t.dims);
                let ty = crate::quant::GgmlType::from_u32(t.ty)?;
                ensure!(!bias || ty == crate::quant::GgmlType::F32, "{name}: expected F32 bias");
                Ok(())
            };
            if stage.is_none() {
                check("token_embd.weight", &[ne, emb_dims[1]], false)?;
                check("output_norm.weight", &[ne], false)?;
                if g.tensors.contains_key("output.weight") { check("output.weight", &[ne, emb_dims[1]], false)?; }
            }
            for il in stage.clone().unwrap_or(0..n_layer) {
                for (suffix, dims, bias) in [
                    ("attn_norm.weight", &[ne][..], false), ("ffn_norm.weight", &[ne], false),
                    ("attn_q.weight", &[ne, ne], false), ("attn_k.weight", &[ne, kv], false),
                    ("attn_v.weight", &[ne, kv], false), ("attn_output.weight", &[ne, ne], false),
                    ("attn_q.bias", &[ne], true), ("attn_k.bias", &[kv], true), ("attn_v.bias", &[kv], true),
                    ("ffn_gate.weight", &[ne, ff], false), ("ffn_up.weight", &[ne, ff], false),
                    ("ffn_down.weight", &[ff, ne], false),
                ] {
                    check(&format!("blk.{il}.{suffix}"), dims, bias)?;
                }
                for suffix in ["attn_q_norm.weight", "attn_k_norm.weight", "attn_sinks.weight", "attn_output.bias",
                    "ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"] {
                    ensure!(!g.tensors.contains_key(&format!("blk.{il}.{suffix}")),
                        "unsupported Qwen2 tensor blk.{il}.{suffix}");
                }
            }
        }
        let adjacent_inv_freq = if matches!(arch.as_str(), "llama" | "smollm3") {
            let smol = arch == "smollm3";
            let nkv = req("attention.head_count_kv")?;
            let ff = req("feed_forward_length")?;
            let rot = req("rope.dimension_count")?;
            let base = f("rope.freq_base").context("Adjacent-RoPE model requires rope.freq_base")?;
            let pre = g.meta.get("tokenizer.ggml.pre").and_then(|v| v.as_str());
            let tok = g.meta.get("tokenizer.ggml.model").and_then(|v| v.as_str());
            ensure!(tok == Some("gpt2") && if smol { pre == Some("smaug-bpe") }
                else { matches!(pre, Some("llama-bpe" | "llama3" | "llama-v3")) },
                "unsupported adjacent-RoPE tokenizer");
            ensure!(n_layer > 0 && n_layer == n_phys && n_nextn == 0 && n_embd > 0
                && n_head.checked_mul(head_dim) == Some(n_embd) && nkv > 0 && n_head % nkv == 0
                && head_dim > 0 && head_dim % 2 == 0 && rot == head_dim && ff > 0
                && (opt("attention.key_length") == 0 || opt("attention.key_length") == head_dim)
                && (opt("attention.value_length") == 0 || opt("attention.value_length") == head_dim)
                && opt("attention.sliding_window") == 0 && !swa.iter().any(|x| *x)
                && (smol || rope_layer.iter().all(|x| *x)) && n_expert == 0 && !has_delta
                && mhc_streams == 0 && opt("hyper_connection.count") == 0
                && opt("embedding_length_per_layer_input") == 0 && opt("attention.indexer.top_k") == 0
                && g.meta.get(&format!("{arch}.rope.dimension_sections")).is_none()
                && g.meta.iter().filter(|(k, _)| k.starts_with(&format!("{arch}.rope.scaling.")))
                    .all(|(k, v)| k == &format!("{arch}.rope.scaling.type") && v.as_str() == Some("none"))
                && base.is_finite() && base > 0.0
                && f("attention.layer_norm_rms_epsilon").is_some_and(|e| e.is_finite() && e > 0.0),
                "unsupported Llama-3/SmolLM3 dense attention or RoPE geometry");
            let q = n_head * head_dim;
            let kv = nkv * head_dim;
            let check = |name: &str, dims: &[usize]| -> anyhow::Result<()> {
                let t = g.tensors.get(name).with_context(|| format!("missing Llama-3 tensor {name}"))?;
                ensure!(t.dims.iter().copied().eq(dims.iter().map(|&x| x as u64)),
                    "{name}: expected {dims:?}, got {:?}", t.dims);
                crate::quant::GgmlType::from_u32(t.ty)?;
                Ok(())
            };
            ensure!(emb_dims.len() == 2 && emb_dims[0] == n_embd as u64 && emb_dims[1] > 0,
                "invalid Llama-3 embeddings");
            check("output_norm.weight", &[n_embd])?;
            if g.tensors.contains_key("output.weight") { check("output.weight", &[n_embd, emb_dims[1] as usize])?; }
            for il in 0..n_layer {
                for (suffix, dims) in [
                    ("attn_norm.weight", &[n_embd][..]), ("ffn_norm.weight", &[n_embd]),
                    ("attn_q.weight", &[n_embd, q]), ("attn_k.weight", &[n_embd, kv]), ("attn_v.weight", &[n_embd, kv]),
                    ("attn_output.weight", &[q, n_embd]), ("ffn_gate.weight", &[n_embd, ff]),
                    ("ffn_up.weight", &[n_embd, ff]), ("ffn_down.weight", &[ff, n_embd]),
                ] { check(&format!("blk.{il}.{suffix}"), dims)?; }
            }
            for name in g.tensors.keys() {
                if let Some((il, suffix)) = name.strip_prefix("blk.").and_then(|n| n.split_once('.')) {
                    ensure!(il.parse::<usize>().is_ok_and(|i| i < n_layer)
                        && matches!(suffix, "attn_norm.weight" | "ffn_norm.weight" | "attn_q.weight" | "attn_k.weight" | "attn_v.weight"
                            | "attn_output.weight" | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight"),
                        "unsupported Llama-3 block tensor {name}");
                } else {
                    ensure!(matches!(name.as_str(), "rope_freqs.weight" | "token_embd.weight" | "output.weight" | "output_norm.weight"),
                        "unsupported Llama-3 global tensor {name}");
                }
            }
            // llama.cpp's converter permutes Llama Q/K from the HF split-half
            // layout to adjacent GGUF pairs, and writes frequency divisors
            // for the Llama-3 scaling as this tensor. Never guess a factor.
            let mut freq: Vec<f64> = (0..rot / 2)
                .map(|i| f64::from(base).powf(-2.0 * i as f64 / rot as f64)).collect();
            if smol {
                ensure!(!g.tensors.contains_key("rope_freqs.weight"), "unsupported SmolLM3 scaled RoPE");
            } else {
                let factor = g.tensors.get("rope_freqs.weight").context("Llama-3 requires explicit rope_freqs.weight factors")?;
                ensure!(factor.ty == 0 && factor.dims == [rot as u64 / 2], "Llama-3 rope_freqs.weight must be F32 [head_dim/2]");
                let bytes = g.raw_bytes(factor, rot.checked_mul(2).context("Llama-3 RoPE factor size overflow")?)?;
                for (i, row) in bytes.chunks_exact(4).enumerate() {
                    let d = f32::from_le_bytes(row.try_into()?);
                    ensure!(d.is_finite() && d > 0.0, "Llama-3 invalid RoPE frequency factor at {i}");
                    freq[i] /= f64::from(d);
                }
            }
            Some(freq)
        } else if matches!(arch.as_str(), "nanbeige" | "granitemoe" | "ouro") {
            // llama.cpp uses GGUF adjacent rotary pairs for both architectures.
            // Do not assume a Qwen split-half layout from matching tensor names.
            let rot = opt("rope.dimension_count");
            let rot = if rot == 0 { head_dim } else { rot };
            let base = f("rope.freq_base").context("missing adjacent RoPE base")?;
            ensure!(rot == head_dim && rot > 0 && rot % 2 == 0 && base.is_finite() && base > 0.0
                && !g.tensors.contains_key("rope_freqs.weight")
                && g.meta.iter().filter(|(k, _)| k.starts_with(&format!("{arch}.rope.scaling.")))
                    .all(|(k, v)| k == &format!("{arch}.rope.scaling.type") && v.as_str() == Some("none")),
                "unsupported adjacent rotary scaling");
            Some((0..rot / 2).map(|i| f64::from(base).powf(-2.0 * i as f64 / rot as f64)).collect())
        } else { None };
        let granite_scales = if arch == "granitemoe" {
            // Support the original all-MoE Granite 3.1 full-attention
            // checkpoints, not Granite Hybrid, MoE Shared or Switch.
            let positive = |k: &str| -> anyhow::Result<f32> {
                let x = f(k).with_context(|| format!("missing granitemoe.{k}"))?;
                ensure!(x.is_finite() && x > 0.0, "invalid granitemoe.{k}");
                Ok(x)
            };
            let nkv = req("attention.head_count_kv")?;
            let ff = opt("feed_forward_length");
            let k = opt("expert_used_count");
            ensure!(n_layer > 0 && n_nextn == 0 && n_dense == 0 && !has_delta
                && n_expert > 0 && k > 0 && k <= n_expert.min(32)
                && n_embd > 0 && head_dim > 0 && head_dim % 2 == 0 && nkv > 0 && n_head % nkv == 0
                && ff > 0 && (opt("expert_feed_forward_length") == 0 || opt("expert_feed_forward_length") == ff)
                && opt("expert_shared_feed_forward_length") == 0 && opt("expert_shared_count") == 0
                && opt("expert_gating_func") <= 1 && f("expert_weights_scale").unwrap_or(1.0) == 1.0
                && (opt("rope.dimension_count") == 0 || opt("rope.dimension_count") == head_dim)
                && (opt("attention.value_length") == 0 || opt("attention.value_length") == head_dim)
                && n_embd == n_head.checked_mul(head_dim).context("Granite query width overflow")?
                && !swa.contains(&true) && rope_layer.iter().all(|&v| v)
                && g.meta.get("prism.hadamard.sign_mode").is_none()
                && g.tensors.keys().all(|name| !name.contains("shexp") && !name.ends_with(".bias") && !name.ends_with("attn_sinks.weight")),
                "unsupported Granite 3.1 full-attention MoE geometry");
            let check = |name: &str, dims: &[u64]| -> anyhow::Result<()> {
                let t = g.tensors.get(name).with_context(|| format!("missing Granite tensor {name}"))?;
                ensure!(t.dims == dims, "{name}: expected {dims:?}, got {:?}", t.dims);
                crate::quant::GgmlType::from_u32(t.ty)?;
                Ok(())
            };
            let ne = n_embd as u64;
            let kv = nkv as u64 * head_dim as u64;
            let ex = n_expert as u64;
            let ff = ff as u64;
            ensure!(emb_dims.len() == 2 && emb_dims[0] == ne && emb_dims[1] > 0, "invalid Granite embeddings");
            check("output_norm.weight", &[ne])?;
            if g.tensors.contains_key("output.weight") { check("output.weight", &[ne, emb_dims[1]])?; }
            for il in 0..n_layer {
                for (suffix, dims) in [
                    ("attn_norm.weight", &[ne][..]), ("ffn_norm.weight", &[ne]),
                    ("attn_q.weight", &[ne, ne]), ("attn_k.weight", &[ne, kv]), ("attn_v.weight", &[ne, kv]),
                    ("attn_output.weight", &[ne, ne]), ("ffn_gate_inp.weight", &[ne, ex]),
                    ("ffn_gate_exps.weight", &[ne, ff, ex]), ("ffn_up_exps.weight", &[ne, ff, ex]),
                    ("ffn_down_exps.weight", &[ff, ne, ex]),
                ] { check(&format!("blk.{il}.{suffix}"), dims)?; }
            }
            Some(GraniteScales { embedding: positive("embedding_scale")?, attention: positive("attention.scale")?,
                residual: positive("residual_scale")?, logit_divisor: positive("logit_scale")? })
        } else { None };
        let c = ModelConfig {
            granite_scales,
            adjacent_inv_freq,
            muse_logits,
            n_layer,
            n_nextn,
            n_embd,
            n_head,
            n_head_kv: req("attention.head_count_kv")?,
            head_dim,
            n_rot: match opt("rope.dimension_count") { 0 => head_dim, v => v },
            mrope_sections: g.meta.get(&format!("{arch}.rope.dimension_sections")).and_then(|v| v.as_arr()).and_then(|a| {
                if a.len() < 4 { return None; }
                let mut s = [0usize; 4];
                for (o, v) in s.iter_mut().zip(a) { *o = v.as_u64()? as usize; }
                Some(s)
            }),
            rope_base: if muse { f("rope.freq_base_swa").or_else(|| f("rope.freq_base")).unwrap_or(500000.0) } else { f("rope.freq_base").unwrap_or(10000.0) },
            eps: f("attention.layer_norm_rms_epsilon").context("missing rms epsilon")?,
            n_vocab: emb_dims[1] as usize,
            n_ff: opt("feed_forward_length"),
            n_expert,
            n_expert_used: opt("expert_used_count"),
            n_ff_exp: if granite_scales.is_some() { opt("feed_forward_length") } else { opt("expert_feed_forward_length") },
            n_ff_shexp: if arch == "minicpm5_moe" { opt("expert_feed_forward_length") * opt("expert_shared_count") } else { opt("expert_shared_feed_forward_length") },
            n_dense,
            expert_weights_scale: f("expert_weights_scale").unwrap_or(0.0),
            router_sigmoid: matches!(arch.as_str(), "flint" | "minicpm5_moe") && opt("expert_gating_func") == 2,
            hadamard: Hadamard::from_gguf(g)?,
            n_swa,
            swa,
            rope_layer,
            attn_sinks: g.tensors.contains_key("blk.0.attn_sinks.weight"),
            ssm_d_inner: ssm("ssm.inner_size")?,
            ssm_d_state: ssm("ssm.state_size")?,
            ssm_n_group: ssm("ssm.group_count")?,
            ssm_dt_rank: ssm("ssm.time_step_rank")?,
            ssm_conv: ssm("ssm.conv_kernel")?,
            hc_n: opt("hyper_connection.count"),
            hc_rank: opt("hyper_connection.low_rank"),
            mhc_streams,
            mhc_layer_kinds,
            phys_layer,
            loop_norm_interval,
            n_embd_ple: opt("embedding_length_per_layer_input"),
            idx_n_head: opt("attention.indexer.head_count"),
            idx_head_dim: opt("attention.indexer.key_length"),
            idx_top_k: opt("attention.indexer.top_k"),
            layers,
            q_gate: a.q_gate,
            k_interleave: a.k_interleave,
            aliases: a.aliases,
            arch,
            eagle3: None,
            dflash: None,
        };
        // Kernels divide by these and index value heads by nv / nk key heads.
        let (nk, nv) = (c.ssm_n_group, c.ssm_dt_rank);
        anyhow::ensure!(!has_delta || (nk > 0 && nv > 0 && nv % nk == 0 && c.ssm_d_inner % nv == 0),
            "bad ssm dims: group_count {nk}, time_step_rank {nv}, inner_size {}", c.ssm_d_inner);
        Ok(c)
    }

    pub fn loop_norm_after(&self, il: usize) -> bool {
        self.loop_norm_interval != 0 && il + 1 < self.n_layer && (il + 1).is_multiple_of(self.loop_norm_interval)
    }
    pub fn qk_norm(&self) -> bool { !matches!(self.arch.as_str(), "minicpm5_moe" | "nanbeige" | "ouro" | "qwen2" | "llama" | "granitemoe" | "smollm3") }
    pub fn qkv_bias(&self) -> bool { self.arch == "qwen2" }
    pub fn is_muse(&self) -> bool { self.muse_logits.is_some() }
    pub fn sandwich_norm_eps(&self) -> Option<f32> {
        if self.is_muse() { Some(1e-8) }
        else if self.arch == "ouro" { Some(self.eps) }
        else { None }
    }
    pub fn attention_scale(&self) -> f32 { self.granite_scales.map_or_else(|| 1.0 / (self.head_dim as f32).sqrt(), |g| g.attention) }
    pub fn residual_scale(&self) -> f32 { self.granite_scales.map_or(1.0, |g| g.residual) }
    /// Granite's routed (all-MoE, no shared) FFN scale can be fused into
    /// GPU route weights; CPU reference applies it after the weighted sum.
    pub fn gpu_expert_weights_scale(&self) -> f32 {
        self.granite_scales.map_or(self.expert_weights_scale, |g| g.residual)
    }

    /// Loyal-style dense rotated GGUF, with signs applied after the transform.
    pub fn is_explicit_post_dense(&self) -> bool { self.hadamard.as_ref().is_some_and(|r| r.dense && r.signs_after) }
    pub fn supports_matrix_offload(&self) -> bool { self.is_muse() || self.is_explicit_post_dense() }
    pub fn separate_attention_gate(&self) -> bool { self.is_muse() || self.arch == "minicpm5_moe" }
    pub fn is_moe(&self) -> bool { self.n_expert > 0 }
    /// Layer `il` uses the MoE FFN (dense-lead architectures start with `n_dense` dense layers).
    pub fn is_moe_layer(&self, il: usize) -> bool { self.n_expert > 0 && il >= self.n_dense }
    /// DeltaNet value head size (0 without DeltaNet layers).
    pub fn ssm_dv(&self) -> usize { self.ssm_d_inner / self.ssm_dt_rank.max(1) }
}

#[cfg(test)]
mod llama3_config_tests {
    use super::*;

    #[test]
    fn llama3_geometry_and_explicit_frequency_factors_are_checked() {
        let p = std::env::temp_dir().join(format!("kitt-llama3-config-{}.gguf", std::process::id()));
        crate::testutil::make_qwen3(&p, 1);
        let mut g = Gguf::open(&p).unwrap();
        std::fs::remove_file(&p).ok();
        use crate::gguf::Value;
        let keys: Vec<_> = g.meta.keys().filter(|k| k.starts_with("qwen3.")).cloned().collect();
        for k in keys {
            let v = g.meta.remove(&k).unwrap();
            g.meta.insert(k.replacen("qwen3.", "llama.", 1), v);
        }
        g.meta.insert("general.architecture".into(), Value::Str("llama".into()));
        g.meta.insert("tokenizer.ggml.model".into(), Value::Str("gpt2".into()));
        g.meta.insert("tokenizer.ggml.pre".into(), Value::Str("llama-bpe".into()));
        g.meta.insert("llama.attention.value_length".into(), Value::U32(64));
        g.meta.insert("llama.rope.dimension_count".into(), Value::U32(64));
        g.meta.insert("llama.rope.freq_base".into(), Value::F32(500000.0));
        // Reuse a fixture's all-one norm vector as 32 unscaled frequency divisors.
        let mut factor = g.tensors.remove("blk.0.attn_q_norm.weight").unwrap();
        g.tensors.remove("blk.0.attn_k_norm.weight");
        factor.name = "rope_freqs.weight".into();
        factor.dims = vec![32];
        g.tensors.insert(factor.name.clone(), factor);
        let c = ModelConfig::from_gguf(&g).unwrap();
        let f = c.adjacent_inv_freq.as_ref().unwrap();
        assert!(!c.qk_norm());
        assert_eq!(f.len(), 32);
        assert_eq!(f[0], 1.0);
        assert!((f[31] - 500000f64.powf(-62.0 / 64.0)).abs() < 1e-12);
        let m = crate::model::Model::load(&g).unwrap();
        let ids = [1, 2, 3];
        let mut st = crate::model::State::new(&m.cfg);
        let last = ids.iter().map(|&id| m.step(&mut st, id)).last().unwrap();
        let batch = m.prefill(&mut crate::model::State::new(&m.cfg), &ids, &mut |_| {});
        let err = last.iter().zip(&batch).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(last.iter().all(|v| v.is_finite()) && err < 1e-3, "serial/batch logit error {err}");
        drop(m);
        g.tensors.get_mut("rope_freqs.weight").unwrap().dims = vec![31];
        assert!(ModelConfig::from_gguf(&g).unwrap_err().to_string().contains("rope_freqs.weight"));
        g.tensors.get_mut("rope_freqs.weight").unwrap().dims = vec![32];
        g.meta.insert("llama.attention.value_length".into(), Value::U32(32));
        assert!(ModelConfig::from_gguf(&g).unwrap_err().to_string().contains("geometry"));
        g.meta.insert("llama.attention.value_length".into(), Value::U32(64));
        g.meta.insert("tokenizer.ggml.pre".into(), Value::Str("qwen2".into()));
        assert!(ModelConfig::from_gguf(&g).unwrap_err().to_string().contains("tokenizer"));
    }
}
