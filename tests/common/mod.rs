// Shared by integration tests via `mod common;`.
#![allow(dead_code)]

pub const DEFAULT_MODEL: &str = "/mnt/ollama/hub/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf";

pub fn model_path() -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(std::env::var("KITT_INFERENCE_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.into()));
    if p.exists() { Some(p) } else { eprintln!("SKIP: model file missing"); None }
}

/// The released Qwen4-35B-A3B (arch `qwen4exp`, MTP block in the file), or `STRATA_QWEN4`; `None` when missing.
pub fn qwen4_path() -> Option<std::path::PathBuf> {
    let p: std::path::PathBuf = std::env::var_os("STRATA_QWEN4").map(Into::into).unwrap_or_else(||
        "/home/vasylt/Code/rusting/models-qwen4/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf".into());
    if p.exists() { Some(p) } else { eprintln!("SKIP: Qwen4 file missing"); None }
}

/// True for the default model, wherever it is stored (`KITT_INFERENCE_MODEL` pointing at a copy with the same file name
/// counts); tests of its exact shapes and type mix skip those checks on any other.
pub fn is_default_model(p: &std::path::Path) -> bool {
    let d = p.file_name().is_some() && p.file_name() == std::path::Path::new(DEFAULT_MODEL).file_name();
    if !d { eprintln!("SKIP: default-model checks on {}", p.display()); }
    d
}

/// A sibling `mmproj` next to the model (`find_sibling`), or `None` when the directory has none.
pub fn mmproj_path() -> Option<std::path::PathBuf> {
    let p = model_path()?;
    let s = kitt_inference::vision::find_sibling(&p);
    if s.is_none() { eprintln!("SKIP: no sibling mmproj next to {}", p.display()); }
    s
}

/// Held by tests that load the whole model on the GPU: two at once do not fit in 12 GB.
pub fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// An environment variable set until the guard drops, then put back as it was (also when the test panics). It borrows
/// the `gpu_lock()` guard until then: model loads read these variables, and every test that loads one holds the lock.
#[must_use = "the variable is put back as soon as the guard drops"]
pub struct EnvVar<'a>(&'a std::sync::MutexGuard<'static, ()>, &'static str, Option<std::ffi::OsString>);

impl<'a> EnvVar<'a> {
    pub fn set(gpu: &'a std::sync::MutexGuard<'static, ()>, key: &'static str, value: &str) -> EnvVar<'a> {
        Self::replace(gpu, key, Some(value))
    }

    pub fn unset(gpu: &'a std::sync::MutexGuard<'static, ()>, key: &'static str) -> EnvVar<'a> {
        Self::replace(gpu, key, None)
    }

    fn replace(gpu: &'a std::sync::MutexGuard<'static, ()>, key: &'static str, value: Option<&str>) -> EnvVar<'a> {
        let old = std::env::var_os(key);
        // SAFETY: the caller holds the GPU lock, as do the tests that read these variables.
        match value { Some(value) => unsafe { std::env::set_var(key, value) }, None => unsafe { std::env::remove_var(key) } }
        EnvVar(gpu, key, old)
    }
}

impl Drop for EnvVar<'_> {
    fn drop(&mut self) {
        // SAFETY: as in `set`; the borrow keeps the lock held until here.
        match &self.2 { Some(v) => unsafe { std::env::set_var(self.1, v) }, None => unsafe { std::env::remove_var(self.1) } }
    }
}

use std::path::Path;
use kitt_inference::backend::{Backend, Buf, Plain};

/// The backend names in `KITT_INFERENCE_TEST_BACKENDS` (comma-separated, case-insensitive), or `None` when it is absent or
/// empty. A selection lets GPU tests run on one backend while another cannot open (the CUDA sm_70 NVRTC panic).
fn selected_backends() -> Option<Vec<String>> {
    let v = std::env::var("KITT_INFERENCE_TEST_BACKENDS").ok()?;
    let names: Vec<String> = v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_ascii_lowercase).collect();
    (!names.is_empty()).then_some(names)
}

/// Every GPU backend that opens on this machine, by name. One that fails to open for lack of a device is skipped
/// with a note; any other error (such as a kernel compile error) fails the test. `KITT_INFERENCE_TEST_BACKENDS` restricts
/// the set: a backend it does not name is reported as `SKIP: <name> (filtered)` and never opened, so it cannot panic.
pub fn backends() -> Vec<(&'static str, Box<dyn Backend>)> {
    let sel = selected_backends();
    let wanted = |name: &str| sel.as_ref().is_none_or(|s| s.iter().any(|n| n == name));
    let mut v: Vec<(&'static str, Box<dyn Backend>)> = vec![];
    if wanted("cuda") {
        match kitt_inference::cuda::Gpu::new(0) {
            Ok(g) => v.push(("cuda", Box::new(g))),
            Err(e) if format!("{e}") == "CUDA init" => eprintln!("SKIP: cuda: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: cuda (filtered)");
    }
    if wanted("vulkan") {
        match vk_new() {
            Ok(g) => v.push(("vulkan", Box::new(g))),
            Err(e) if format!("{e}") == "Vulkan init" => eprintln!("SKIP: vulkan: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: vulkan (filtered)");
    }
    if wanted("hip") {
        match kitt_inference::hip::Gpu::new(0) {
            Ok(g) => v.push(("hip", Box::new(g))),
            // A missing runtime and a missing hiprtc both carry "HIP init" in the chain, the second under more context.
            Err(e) if e.chain().any(|c| c.to_string() == "HIP init") => eprintln!("SKIP: hip: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: hip (filtered)");
    }
    if let Some(sel) = sel {
        for name in sel.iter().filter(|n| !matches!(n.as_str(), "cuda" | "vulkan" | "hip")) {
            eprintln!("SKIP: {name} (filtered)");
        }
    }
    v
}

/// `Vk::new(0)`, one at a time: with every test thread creating a Vulkan device at once, the NVIDIA driver failed some
/// of them with "Initialization of an object has failed".
pub fn vk_new() -> anyhow::Result<kitt_inference::vulkan::Vk> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    kitt_inference::vulkan::Vk::new(0)
}

/// `backends()` less the named ones, for tests of ops a backend does not have yet.
pub fn backends_except(skip: &[&str]) -> Vec<(&'static str, Box<dyn Backend>)> {
    backends().into_iter().filter(|b| !skip.contains(&b.0)).collect()
}

/// A device copy of `v`.
pub fn up<T: Plain>(g: &dyn Backend, v: &[T]) -> Buf {
    let b = g.zeros::<T>(v.len()).unwrap();
    g.put(v, &b, 0).unwrap();
    b
}

/// All of `b` as values of `T`.
pub fn down<T: Plain>(g: &dyn Backend, b: &Buf) -> Vec<T> { g.get(b, 0, b.len() / size_of::<T>()).unwrap() }

fn gpt2_byte_token(b: u8) -> String {
    let printable = |x: u8| (33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x);
    if printable(b) {
        return (b as char).to_string();
    }
    let idx = (0..=255u8).filter(|&x| !printable(x)).position(|x| x == b).unwrap();
    char::from_u32(256 + idx as u32).unwrap().to_string()
}

pub const QWEN3_XML_TEMPLATE: &str = "{%- if messages[0].role == 'system' %}<|im_start|>system\n{{ messages[0].content }}<|im_end|>\n{%- endif %}<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n<function=test>";

/// Write a tiny dense `qwen3` GGUF with a full GPT-2 byte-level BPE tokenizer (`pre = "qwen35"`), special control
/// tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<|endoftext|>`), and `tokenizer.chat_template`.
/// Runs on CPU without `KITT_INFERENCE_MODEL`, including `rustingstrata serve`.
#[allow(dead_code)]
pub fn make_tokenized_qwen3(path: &Path, seed_off: usize) {
    make_tokenized_qwen3_with_template(path, seed_off, QWEN3_XML_TEMPLATE);
}

#[allow(dead_code)]
pub fn make_tokenized_qwen3_with_template(path: &Path, seed_off: usize, chat_template: &str) {
    const N_EMBD: u64 = 64;
    let mut tokens = Vec::new();
    let mut token_types = Vec::new();
    for b in 0..=255u8 {
        tokens.push(gpt2_byte_token(b));
        token_types.push(1u32);
    }
    let merges = [
        ("t", "h"), ("h", "e"), ("th", "e"), ("i", "n"), ("e", "r"), ("a", "n"), ("r", "e"),
        ("o", "n"), ("e", "s"), ("o", "r"), ("e", "n"), ("a", "t"), ("i", "s"), ("i", "t"),
        ("\u{120}", "t"), ("\u{120}t", "he"), ("\u{120}", "a"), ("\u{120}", "i"), ("\u{120}", "o"),
        ("O", "K"), ("o", "k"), ("h", "i"),
    ];
    let mut merge_strs = Vec::new();
    for (a, b) in merges {
        let merged = format!("{a}{b}");
        if !tokens.contains(&merged) {
            tokens.push(merged);
            token_types.push(1u32);
        }
        merge_strs.push(format!("{a} {b}"));
    }
    let specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ];
    let eos_id = tokens.len() as u32;
    for sp in specials {
        tokens.push(sp.to_string());
        token_types.push(3u32);
    }
    let im_end_id = eos_id + 2;
    let vocab_len = tokens.len() as u64;

    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| {
        w_s(b, k);
        b.extend(t.to_le_bytes());
        b.extend(p);
    };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| {
        let mut p = Vec::new();
        w_s(&mut p, v);
        w_kv(b, k, 8, &p);
    };
    let s_arr = |b: &mut Vec<u8>, k: &str, items: &[String]| {
        let mut p = Vec::new();
        p.extend(8u32.to_le_bytes());
        p.extend((items.len() as u64).to_le_bytes());
        for it in items {
            w_s(&mut p, it);
        }
        w_kv(b, k, 9, &p);
    };
    let u32_arr = |b: &mut Vec<u8>, k: &str, items: &[u32]| {
        let mut p = Vec::new();
        p.extend(4u32.to_le_bytes());
        p.extend((items.len() as u64).to_le_bytes());
        for &it in items {
            p.extend(it.to_le_bytes());
        }
        w_kv(b, k, 9, &p);
    };
    let mut n_kv = 0u64;
    s(&mut kvs, "general.architecture", "qwen3"); n_kv += 1;
    s(&mut kvs, "general.name", "tiny-qwen3-test"); n_kv += 1;
    w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes()); n_kv += 1;
    w_kv(&mut kvs, "qwen3.context_length", 4, &2048u32.to_le_bytes()); n_kv += 1;
    w_kv(&mut kvs, "qwen3.embedding_length", 4, &(N_EMBD as u32).to_le_bytes()); n_kv += 1;
    w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &(N_EMBD as u32).to_le_bytes()); n_kv += 1;
    w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes()); n_kv += 1;
    w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes()); n_kv += 1;
    w_kv(&mut kvs, "qwen3.attention.key_length", 4, &(N_EMBD as u32).to_le_bytes()); n_kv += 1;
    w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes()); n_kv += 1;
    s(&mut kvs, "tokenizer.ggml.model", "gpt2"); n_kv += 1;
    s(&mut kvs, "tokenizer.ggml.pre", "qwen35"); n_kv += 1;
    s(&mut kvs, "tokenizer.chat_template", chat_template); n_kv += 1;
    w_kv(&mut kvs, "tokenizer.ggml.eos_token_id", 4, &im_end_id.to_le_bytes()); n_kv += 1;
    w_kv(&mut kvs, "tokenizer.ggml.bos_token_id", 4, &eos_id.to_le_bytes()); n_kv += 1;
    w_kv(&mut kvs, "tokenizer.ggml.add_bos_token", 4, &0u32.to_le_bytes()); n_kv += 1;
    s_arr(&mut kvs, "tokenizer.ggml.tokens", &tokens); n_kv += 1;
    s_arr(&mut kvs, "tokenizer.ggml.merges", &merge_strs); n_kv += 1;
    u32_arr(&mut kvs, "tokenizer.ggml.token_type", &token_types); n_kv += 1;
    u32_arr(&mut kvs, "tokenizer.ggml.eog_token_ids", &[eos_id, im_end_id]); n_kv += 1;

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 1 + seed_off;
    let mut n_tensors = 0u64;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        n_tensors += 1;
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 {
                1.0f32
            } else {
                (((seed * 29 + i * 13 + 3) % 89) as f32 - 44.0) * scale
            };
            body.extend_from_slice(&v.to_le_bytes());
        }
        seed += 1;
        while body.len() % 32 != 0 { body.push(0); }
    };
    add_t("token_embd.weight", &[N_EMBD, vocab_len], 0.02);
    add_t("output_norm.weight", &[N_EMBD], 0.0);
    add_t("output.weight", &[N_EMBD, vocab_len], 0.02);
    add_t("blk.0.attn_norm.weight", &[N_EMBD], 0.0);
    add_t("blk.0.ffn_norm.weight", &[N_EMBD], 0.0);
    add_t("blk.0.attn_q_norm.weight", &[N_EMBD], 0.0);
    add_t("blk.0.attn_k_norm.weight", &[N_EMBD], 0.0);
    add_t("blk.0.attn_q.weight", &[N_EMBD, N_EMBD], 0.01);
    add_t("blk.0.attn_k.weight", &[N_EMBD, N_EMBD], 0.01);
    add_t("blk.0.attn_v.weight", &[N_EMBD, N_EMBD], 0.01);
    add_t("blk.0.attn_output.weight", &[N_EMBD, N_EMBD], 0.01);
    add_t("blk.0.ffn_gate.weight", &[N_EMBD, N_EMBD], 0.01);
    add_t("blk.0.ffn_up.weight", &[N_EMBD, N_EMBD], 0.01);
    add_t("blk.0.ffn_down.weight", &[N_EMBD, N_EMBD], 0.01);

    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(n_tensors.to_le_bytes());
    gg.extend(n_kv.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}
