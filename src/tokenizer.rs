//! GPT-2 byte-level BPE and scored SentencePiece BPE from GGUF metadata.

use crate::gguf::Gguf;
use anyhow::{Context, anyhow, bail};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior};

mod spm;
use spm::ScoredSpm;

enum Backend { Hf(tokenizers::Tokenizer), ScoredSpm(ScoredSpm) }

/// llama.cpp REFACT (Granite 3.1 / StarCoder style): isolate each digit,
/// then the GPT-2 byte-level split (case-sensitive contractions).
const REFACT_RE: [&str; 2] = [r"\p{N}", r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35` pre-tokenizer regex.
const QWEN35_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2` pre-tokenizer regex (qwen3, qwen3moe, qwen3next).
const QWEN2_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp Llama-3/SMAUG/CHATGLM4 pre-tokenizer: digits in groups of up to 3.
const GLM4_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// MiniCPM5 first isolates groups of up to three digits, then applies the model's word split.
const MINICPM5_RE: [&str; 2] = [r"\p{N}{1,3}", r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM` (DeepSeek-V4): three splits applied one after another.
const JOYAI_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_FLINT`: digits in groups of three, CJK runs, then Llama-3-style words.
/// GPT-4o (o200k), used by Inkling 2: case-aware words with an optional contraction, digits in groups of three.
const GPT4O_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Youtu isolates East Asian runs, then uses o200k words and one digit per piece.
const YOUTU_RE: [&str; 2] = [
    r"[ᄀ-ᇿ\x{302E}-\x{302F}ㄱ-ㆎ㈀-㈞㉠-㉾ꥠ-ꥼ가-힣ힰ-ퟆퟋ-ퟻﾠ-ﾾￂ-ￇￊ-ￏￒ-ￗￚ-ￜ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[一-龥぀-ゟ゠-ヿ]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// Tekken pre-tokenizer, with single Unicode digits and no contraction suffix.
const TEKKEN_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const FLINT_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_RAON` (KRAFTON Raon-1 mini): CJK runs, space-joined words, 3-digit groups, NFC normalized.
const RAON_RE: &str = " ?[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+| ?(?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+(?: (?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

pub struct Tokenizer {
    cache_id: u64,
    inner: Backend,
    eos: Vec<u32>,
    /// The BOS id when the GGUF asks for one at the start (`tokenizer.ggml.add_bos_token`).
    bos: Option<u32>,
    /// The automatic EOS id, when requested by scored SPM metadata.
    add_eos: Option<u32>,
    /// Control and user-defined tokens (types 3 and 4; unknown type 2 for SPM).
    special: Vec<bool>,
    /// Non-empty strings of all registered special tokens (for exact boundary proofs).
    special_strs: Vec<String>,
    /// Gemma 4 vocabulary: U+2581 for a space, `<0xXX>` for a byte.
    spm: bool,
    bytes: OnceLock<TokenBytes>,
}

struct TokenBytes {
    // Special IDs have empty entries here, as required by the grammar.
    ordinary: Arc<Vec<Vec<u8>>>,
    special: HashMap<u32, String>,
}

fn next_cache_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.try_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| n.checked_add(1))
        .expect("tokenizer cache identity exhausted")
}

/// The BOS id when the GGUF asks for one at the start of a prompt.
fn add_bos(g: &Gguf) -> Option<u32> {
    let pre = g.meta.get("tokenizer.ggml.pre").and_then(|v| v.as_str());
    // llama.cpp's Llama-3 BPE defaults to BOS when the GGUF has no flag.
    let on = g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_u64())
        .map_or(matches!(pre, Some("llama-bpe" | "llama3" | "llama-v3")), |v| v == 1);
    on.then(|| g.meta.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32)).flatten()
}

/// GPT-2 byte-level BPE writes byte `b` as one printable char: itself for the printable ones, 256 + n for the n-th
/// other byte. This is its inverse.
fn gpt2_byte(c: char) -> Option<u8> {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let c = c as u32;
    if printable(c) { return Some(c as u8); }
    (0..256u32).filter(|&b| !printable(b)).nth(c.checked_sub(256)? as usize).map(|b| b as u8)
}

/// Drops merges whose parts or result are not in the vocab: `BPE::build` refuses them, llama.cpp loads them and never applies them.
/// The result is `a + b`, as the crate builds it with no `continuing_subword_prefix`.
fn known_merges(vocab: &HashMap<String, u32>, merges: Vec<(String, String)>) -> Vec<(String, String)> {
    let n = merges.len();
    let kept: Vec<_> = merges.into_iter()
        .filter(|(a, b)| vocab.contains_key(a) && vocab.contains_key(b) && vocab.contains_key(&format!("{a}{b}")))
        .collect();
    if kept.len() < n { crate::detail!("tokenizer: skipped {} merges with tokens not in the vocab", n - kept.len()); }
    kept
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Tokenizer> {
        let model = g.get("tokenizer.ggml.model")?.as_str().unwrap_or("");
        if model == "gemma4" { return Self::gemma4(g); }
        if model == "llama" { return Self::scored_spm(g); }
        if model != "gpt2" { bail!("unsupported tokenizer model '{model}'"); }
        let pre = g.get("tokenizer.ggml.pre")?.as_str().unwrap_or("");
        let llama3 = matches!(pre, "llama-bpe" | "llama3" | "llama-v3");
        let res: &[&str] = match pre {
            "qwen35" | "qwen4" => &[QWEN35_RE], "qwen2" => &[QWEN2_RE], "joyai-llm" | "hy_v4" => &JOYAI_RE,
            "flint" => &FLINT_RE,
            "refact" | "smollm" => &REFACT_RE,
            "minicpm5" => &MINICPM5_RE, // tokenizer.ggml.pre, independent of general.architecture = minicpm5_moe
            "glm4" | "glm5" | "chatglm-bpe" | "llama-bpe" | "llama3" | "llama-v3" | "smaug-bpe" => &[GLM4_RE],
            "inkling2" | "gigachat4" => &[GPT4O_RE],
            "raon" => &[RAON_RE], "tekken" => &[TEKKEN_RE], "youtu" => &YOUTU_RE,
            _ => bail!("unsupported pre-tokenizer '{pre}'"),
        };
        let strs = |k: &str| -> anyhow::Result<Vec<String>> {
            g.get(k)?.as_arr().with_context(|| format!("{k}: not an array"))?
                .iter().map(|v| v.as_str().map(str::to_string).with_context(|| format!("{k}: not a string"))).collect()
        };
        let tokens = strs("tokenizer.ggml.tokens")?;
        let merges = strs("tokenizer.ggml.merges")?
            .into_iter()
            .map(|m| m.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges = known_merges(&vocab, merges);
        // llama.cpp `qwen4`: the QWEN35 split, and a piece already in the vocabulary is one token (`ignore_merges`).
        // Llama-3 also treats a complete pre-tokenizer piece in vocab as
        // one token, but SMAUG shares only the split regex, not this flag.
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).ignore_merges(matches!(pre, "qwen4" | "tekken" | "youtu") || llama3).build().map_err(|e| anyhow!("{e}"))?;

        let mut inner = tokenizers::Tokenizer::new(bpe);
        if pre == "raon" {
            inner.with_normalizer(Some(tokenizers::normalizers::unicode::NFC));
        }
        let mut pre_tok = Vec::new();
        for re in res {
            let split = Split::new(SplitPattern::Regex((*re).into()), SplitDelimiterBehavior::Isolated, false)
                .map_err(|e| anyhow!("{e}"))?;
            pre_tok.push(PreTokenizerWrapper::Split(split));
        }
        pre_tok.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)));
        inner.with_pre_tokenizer(Some(Sequence::new(pre_tok)));
        inner.with_decoder(Some(ByteLevelDecoder::default()));

        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        anyhow::ensure!(types.len() == tokens.len(), "token_type length differs from vocabulary");
        let special_strs: Vec<String> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| tokens[i].clone())
            .filter(|s| !s.is_empty())
            .collect();
        let special: Vec<AddedToken> = special_strs.iter()
            .map(|s| AddedToken::from(s.clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();

        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        if let Some(a) = g.meta.get("tokenizer.ggml.eog_token_ids").and_then(|v| v.as_arr()) {
            for v in a { if let Some(id) = v.as_u64().map(|x| x as u32) && !eos.contains(&id) { eos.push(id); } }
        }
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        if llama3 {
            for t in ["<|end_of_text|>", "<|eot_id|>", "<|eom_id|>"] {
                if let Some(id) = inner.token_to_id(t)
                    && matches!(types.get(id as usize).and_then(|v| v.as_u64()), Some(3 | 4))
                    && !eos.contains(&id) { eos.push(id); }
            }
        }
        if g.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("muse-glimmer") {
            if let Some(id) = g.meta.get("tokenizer.ggml.eot_token_id").and_then(|v| v.as_u64()).map(|v| v as u32) {
                if !eos.contains(&id) { eos.push(id); }
            }
        }
        if pre == "inkling2" && let Some(id) = inner.token_to_id("<|content_model_end_sampling|>") && !eos.contains(&id) { eos.push(id); }
        // A GigaChat 4 reply ends with the turn separator.
        if pre == "gigachat4" && let Some(id) = inner.token_to_id("<|message_sep|>") && !eos.contains(&id) { eos.push(id); }
        if pre == "flint" {
            // llama.cpp treats these turn markers as end of generation for Flint.
            for t in ["<|user|>", "<|observation|>"] {
                if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
            }
        }
        Ok(Tokenizer { cache_id: next_cache_id(), inner: Backend::Hf(inner), eos, bos: add_bos(g), add_eos: None, special, special_strs, spm: false, bytes: Default::default() })
    }

    /// Gemma 4: SPM-style BPE. Spaces become U+2581, merges run over each newline-free run of raw UTF-8, unknown bytes fall back to <0xXX>.
    fn gemma4(g: &Gguf) -> anyhow::Result<Tokenizer> {
        use tokenizers::decoders::{byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as DSeq, DecoderWrapper};
        use tokenizers::normalizers::Replace;
        let tokens: Vec<String> = g.get("tokenizer.ggml.tokens")?.as_arr().context("tokens")?
            .iter().map(|v| v.as_str().map(str::to_string).context("token")).collect::<anyhow::Result<_>>()?;
        let merges = g.get("tokenizer.ggml.merges")?.as_arr().context("merges")?.iter()
            .map(|v| v.as_str().and_then(|m| m.split_once(' ')).map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges = known_merges(&vocab, merges);
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).byte_fallback(true).unk_token("<unk>".into()).build().map_err(|e| anyhow!("{e}"))?;
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_normalizer(Some(Replace::new(" ", "\u{2581}").map_err(|e| anyhow!("{e}"))?));
        let split = Split::new(SplitPattern::Regex("[^\\n]+|[\\n]+".into()), SplitDelimiterBehavior::Isolated, false).map_err(|e| anyhow!("{e}"))?;
        inner.with_pre_tokenizer(Some(split));
        inner.with_decoder(Some(DSeq::new(vec![
            DecoderWrapper::Replace(tokenizers::normalizers::replace::Replace::new("\u{2581}", " ").map_err(|e| anyhow!("{e}"))?),
            DecoderWrapper::ByteFallback(ByteFallback::new()),
            DecoderWrapper::Fuse(Fuse::new()),
        ])));
        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let special_strs: Vec<String> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| tokens[i].clone())
            .filter(|s| !s.is_empty())
            .collect();
        let special: Vec<AddedToken> = special_strs.iter()
            .map(|s| AddedToken::from(s.clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();
        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        for t in ["<turn|>", "<eos>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        Ok(Tokenizer { cache_id: next_cache_id(), inner: Backend::Hf(inner), eos, bos: add_bos(g), add_eos: None, special, special_strs, spm: true, bytes: Default::default() })
    }

    fn scored_spm(g: &Gguf) -> anyhow::Result<Tokenizer> {
        let inner = ScoredSpm::from_gguf(g)?;
        let id = |key: &str, default: u32| -> anyhow::Result<u32> {
            let n = g.meta.get(key).map(|v| v.as_u64().context(key.to_string()))
                .transpose()?.unwrap_or(default as u64);
            if n >= inner.len() as u64 { bail!("{key}: token ID {n} outside the vocabulary"); }
            Ok(n as u32)
        };
        let flag = |key: &str, default: bool| -> anyhow::Result<bool> {
            g.meta.get(key).map(|v| v.as_u64().filter(|n| *n <= 1).map(|n| n != 0).context(key.to_string()))
                .transpose().map(|v| v.unwrap_or(default))
        };
        let bos = flag("tokenizer.ggml.add_bos_token", true)?.then(|| id("tokenizer.ggml.bos_token_id", 1)).transpose()?;
        let eos_id = id("tokenizer.ggml.eos_token_id", 2)?;
        let add_eos = flag("tokenizer.ggml.add_eos_token", false)?.then_some(eos_id);
        let mut eos = vec![eos_id];
        if let Some(a) = g.meta.get("tokenizer.ggml.eog_token_ids") {
            for v in a.as_arr().context("SPM eog token IDs")? {
                let n = v.as_u64().filter(|&n| n < inner.len() as u64).context("SPM EOG token ID outside vocabulary")? as u32;
                if !eos.contains(&n) { eos.push(n); }
            }
        }
        for text in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(n) = inner.id(text) && !eos.contains(&n) { eos.push(n); }
        }
        let special = (0..inner.len() as u32).map(|n| inner.is_special(n)).collect();
        let special_strs = inner.special_strings();
        Ok(Tokenizer { cache_id: next_cache_id(), inner: Backend::ScoredSpm(inner),
            eos, bos, add_eos, special, special_strs, spm: false, bytes: Default::default() })
    }

    pub fn token_id(&self, t: &str) -> Option<u32> {
        match &self.inner { Backend::Hf(tk) => tk.token_to_id(t), Backend::ScoredSpm(tk) => tk.id(t) }
    }

    pub(crate) fn cache_id(&self) -> u64 { self.cache_id }

    /// Scored SPM's first-fragment metaspace normalization cannot use the
    /// GPT-2 added-token split proof without an extra prefix-state proof.
    pub(crate) fn uses_scored_spm(&self) -> bool { matches!(&self.inner, Backend::ScoredSpm(_)) }

    pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        match &self.inner {
            Backend::Hf(tk) => Ok(tk.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec()),
            Backend::ScoredSpm(tk) => tk.encode(text),
        }
    }

    /// `encode` with the BOS token in front when `add_special` and the model asks for one (llama.cpp `/tokenize`).
    pub fn encode_special(&self, text: &str, add_special: bool) -> anyhow::Result<Vec<u32>> {
        let mut ids = self.encode(text)?;
        if add_special && let Some(b) = self.bos { ids.insert(0, b); }
        if add_special && let Some(e) = self.add_eos { ids.push(e); }
        Ok(ids)
    }

    /// Whether `id` is a control or user-defined token (`<|im_end|>`, `<think>`).
    pub fn is_special(&self, id: u32) -> bool { self.special.get(id as usize).copied().unwrap_or(false) }

    /// All non-empty special token strings registered on this tokenizer.
    pub fn special_tokens(&self) -> &[String] { &self.special_strs }

    /// The bytes token `id` stands for: its text for a special token, nothing for an id outside the vocabulary.
    /// A token may hold part of a UTF-8 character.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let bytes = self.byte_table();
        if self.is_special(id) { bytes.special.get(&id).map_or(&[], |s| s.as_bytes()) }
        else { bytes.ordinary.get(id as usize).map_or(&[], Vec::as_slice) }
    }

    /// The bytes of each token for a grammar: none for a special token, which a grammar never takes.
    pub fn grammar_bytes(&self) -> Arc<Vec<Vec<u8>>> { self.byte_table().ordinary.clone() }

    fn byte_table(&self) -> &TokenBytes {
        self.bytes.get_or_init(|| {
            let mut special = HashMap::new();
            let ordinary = (0..self.vocab_size() as u32).map(|id| {
                if !self.is_special(id) { return self.bytes_of(id); }
                let text = match &self.inner {
                    Backend::Hf(tk) => tk.id_to_token(id),
                    Backend::ScoredSpm(tk) => tk.text(id).map(str::to_owned),
                };
                if let Some(text) = text { special.insert(id, text); }
                vec![]
            }).collect();
            TokenBytes { ordinary: Arc::new(ordinary), special }
        })
    }

    fn bytes_of(&self, id: u32) -> Vec<u8> {
        let t = match &self.inner {
            Backend::Hf(tk) => match tk.id_to_token(id) { Some(t) => t, None => return vec![] },
            Backend::ScoredSpm(tk) => return tk.bytes(id),
        };
        if self.spm {
            if let Some(h) = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')) && let Ok(b) = u8::from_str_radix(h, 16) { return vec![b]; }
            return t.replace('\u{2581}', " ").into_bytes();
        }
        // A char outside the byte map (an added non-special token) stands for itself.
        let mut out = vec![];
        for c in t.chars() {
            match gpt2_byte(c) { Some(b) => out.push(b), None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()) }
        }
        out
    }

    /// Render token pieces without discarding spaces at a streaming boundary.
    pub fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        match &self.inner {
            Backend::Hf(tk) => tk.decode(ids, false).map_err(|e| anyhow!("{e}")),
            Backend::ScoredSpm(tk) => {
                let mut bytes = Vec::new();
                // Reuse the shared table when constraints or /tokenize already
                // initialized it, without forcing a 166k-entry allocation.
                for &id in ids {
                    if id as usize >= tk.len() { bail!("token ID {id} outside the vocabulary"); }
                    if self.bytes.get().is_some() {
                        bytes.extend_from_slice(self.token_bytes(id));
                    } else {
                        tk.append_bytes(id, &mut bytes);
                    }
                }
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
        }
    }

    /// Full-sequence detokenization (llama.cpp /detokenize semantics).
    /// SPM strips the synthetic prefix once, never on streaming suffixes.
    pub fn decode_text(&self, ids: &[u32]) -> anyhow::Result<String> {
        let mut text = self.decode(ids)?;
        if let Backend::ScoredSpm(tk) = &self.inner && tk.strip_initial_space()
            && ids.first().is_some_and(|&id| tk.bytes(id).first() == Some(&b' '))
            && text.starts_with(' ') {
            text.remove(0);
        }
        Ok(text)
    }

    pub fn eos_ids(&self) -> Vec<u32> { self.eos.clone() }

    pub fn vocab_size(&self) -> usize {
        match &self.inner { Backend::Hf(tk) => tk.get_vocab_size(true), Backend::ScoredSpm(tk) => tk.len() }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn token_bytes_share_the_grammar_table_without_exposing_special_tokens() {
        use super::*;
        let vocab = [(String::from("a"), 0), (String::from("<special>"), 1), (String::from("end"), 2)];
        let model = BPE::builder().vocab_and_merges(vocab.into_iter().collect::<HashMap<_,_>>(), vec![]).build().unwrap();
        let tok = Tokenizer {
            cache_id: next_cache_id(), inner: Backend::Hf(tokenizers::Tokenizer::new(model)), eos: vec![2], bos: None, add_eos: None,
            special: vec![false, true, false], special_strs: vec!["<special>".into()], spm: false,
            bytes: OnceLock::new(),
        };
        let table = tok.grammar_bytes();
        assert_eq!(table[0], b"a");
        assert_eq!(table[0].as_ptr(), tok.token_bytes(0).as_ptr());
        assert!(Arc::ptr_eq(&table, &tok.grammar_bytes()));
        assert!(table[1].is_empty());
        assert_eq!(tok.token_bytes(1), b"<special>");
        assert!(tok.token_bytes(u32::MAX).is_empty());

        // EOS has ordinary bytes in this fixture but the matcher recognizes
        // it separately and permits it only after a complete grammar parse.
        use crate::grammar::{Constraint, Grammar};
        let g = Arc::new(Grammar::parse(r#"root ::= ("a" | "<special>" | "end")"#).unwrap());
        let mut c = Constraint::of(&[], Some(g), &tok).unwrap().unwrap();
        assert!(c.allows(0));
        assert!(!c.allows(1) && !c.allows(2));
        c.accept(0);
        assert!(c.allows(2));
    }

    #[test]
    fn gpt2_byte_map_is_the_inverse() {
        assert_eq!(super::gpt2_byte('a'), Some(b'a'));
        assert_eq!(super::gpt2_byte('\u{120}'), Some(b' '));  // Ġ
        assert_eq!(super::gpt2_byte('\u{10a}'), Some(b'\n'));  // Ċ
        assert_eq!(super::gpt2_byte('\u{100}'), Some(0));
        assert_eq!(super::gpt2_byte('\u{143}'), Some(173));  // the last of the 68 remapped bytes
        assert_eq!(super::gpt2_byte('\u{144}'), None);
    }

    #[test]
    fn merges_outside_the_vocab_are_dropped() {
        use tokenizers::Model;
        use tokenizers::models::bpe::BPE;
        let vocab: std::collections::HashMap<String, u32> =
            ["a", "b", "c", "ab", "abc"].iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        let m = |a: &str, b: &str| (a.to_string(), b.to_string());
        let good = vec![m("a", "b"), m("ab", "c")];
        let mut all = good.clone();
        all.insert(1, m("b", "c"));  // "bc" is not in the vocab
        all.push(m("x", "a"));  // "x" is not in the vocab
        assert!(BPE::builder().vocab_and_merges(vocab.clone(), all.clone()).build().is_err());
        let kept = super::known_merges(&vocab, all);
        assert_eq!(kept, good);
        let ids = |merges| BPE::builder().vocab_and_merges(vocab.clone(), merges).build().unwrap()
            .tokenize("abcab").unwrap().into_iter().map(|t| t.id).collect::<Vec<_>>();
        assert_eq!(ids(kept), ids(good));
    }
}
