//! Incremental prompt rendering, special-token boundary proofs, and system-prompt caching (P0.3).

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
use std::time::Instant;

use crate::chat::{Jinja, Json, Msg, Template};
use crate::tokenizer::Tokenizer;

const MAX_SYSTEM_CACHE_ENTRIES: usize = 16;
const MAX_CACHED_MSGS: usize = 4096;
const MAX_CACHED_TOKENS: usize = 262_144;
const MIN_TAIL_BYTES: usize = 256;

/// Verifies when `encode(left + right) == encode(left) ++ encode(right)` holds across all supported tokenizers.
pub struct BoundaryProof;

impl BoundaryProof {
    /// Returns `true` iff splitting `left` and `right` preserves identical special-token matching, normalization,
    /// pre-tokenization, and BPE merges compared to encoding `format!("{left}{right}")`.
    ///
    /// In `Tokenizer`, `AddedVocabulary` matches registered special tokens (`token_type` 3/4, `lstrip=false`,
    /// `rstrip=false`) leftmost-longest before normalization and pre-tokenization; every non-special span is
    /// processed independently. Therefore a seam `left | right` is exact whenever:
    /// 1. Either `right` begins with a special token, or `left` ends with a special token `t` not overlapped on
    ///    its left inside `left` by an earlier special token; AND
    /// 2. No registered special token spans across the `left | right` boundary.
    pub fn is_safe_split(tok: &Tokenizer, left: &str, right: &str) -> bool {
        if tok.uses_scored_spm() && !left.is_empty() && !right.is_empty() {
            return false; // A fresh SPM fragment may acquire a synthetic space.
        }
        Self::is_safe_split_with_tokens(tok.special_tokens(), left, right)
    }

    fn is_safe_split_with_tokens(specs: &[String], left: &str, right: &str) -> bool {
        if left.is_empty() || right.is_empty() {
            return true;
        }
        if specs.is_empty() {
            return false;
        }
        // Check condition 2 first: no special token may straddle the `left | right` seam.
        for u in specs {
            if u.len() < 2 { continue; }
            for (idx, _) in u.char_indices().skip(1) {
                let (ul, ur) = u.split_at(idx);
                if left.ends_with(ul) && right.starts_with(ur) {
                    return false;
                }
            }
        }
        // Fast path: `right` begins with a special token (and no longer/overlapping token straddles the seam).
        if specs.iter().any(|s| right.starts_with(s.as_str())) {
            return true;
        }
        // Fallback path: `left` ends with a special token `t`, and no special token in `left` overlaps `t`'s start.
        for t in specs {
            if left.ends_with(t.as_str()) {
                let t_start = left.len() - t.len();
                let overlapped = specs.iter().any(|u| {
                    if u.len() < 2 { return false; }
                    // Check every offset inside `left` where `u` could start before `t_start` and end inside `(t_start..left.len()]`.
                    let mut min_start = t_start.saturating_sub(u.len() - 1);
                    while !left.is_char_boundary(min_start) { min_start += 1; }
                    left[min_start..].match_indices(u.as_str()).any(|(rel, _)| {
                        let abs_start = min_start + rel;
                        let abs_end = abs_start + u.len();
                        abs_start < t_start && abs_end > t_start
                    })
                });
                if !overlapped {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::BoundaryProof;

    #[test]
    fn boundary_checks_respect_utf8_and_overlapping_special_tokens() {
        let tokens = vec!["<end>".to_string(), "abcd".to_string(), "x<e".to_string()];
        assert!(BoundaryProof::is_safe_split_with_tokens(&tokens, "éaa<end>", "text"));
        assert!(!BoundaryProof::is_safe_split_with_tokens(&tokens, "x<end>", "text"));
        assert!(!BoundaryProof::is_safe_split_with_tokens(&tokens, "ab", "cd"));
    }
}

/// Keeps only the trailing `>= max(MIN_TAIL_BYTES, 2 * max_special_bytes)` bytes aligned on a UTF-8 char boundary.
pub fn tail_slice(s: &str, max_special_bytes: usize) -> String {
    let want = MIN_TAIL_BYTES.max(max_special_bytes.saturating_mul(2));
    if s.len() <= want {
        return s.to_string();
    }
    let mut start = s.len() - want;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    s[start..].to_string()
}

/// Hashes a single `Msg` deterministically (excluding image payloads which follow the vision path).
pub fn hash_msg(m: &Msg) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    m.role.hash(&mut h);
    m.content.hash(&mut h);
    m.reasoning.hash(&mut h);
    m.tool_call_id.hash(&mut h);
    m.tool_name.hash(&mut h);
    m.calls.len().hash(&mut h);
    for c in &m.calls {
        c.name.hash(&mut h);
        c.id.hash(&mut h);
        c.args.dump().hash(&mut h);
    }
    m.images.hash(&mut h);
    h.finish()
}

/// Hashes tool definitions preserving key order via `Json::dump()`.
pub fn hash_tools(tools: &[Json]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    tools.len().hash(&mut h);
    for t in tools {
        t.dump().hash(&mut h);
    }
    h.finish()
}

fn hash_str(s: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

#[derive(Clone, PartialEq, Eq)]
struct SystemKey {
    tokenizer_id: u64,
    template_key: u64,
    tools_hash: u64,
    think: bool,
    preserve: bool,
    system_text_hash: u64,
}

struct SystemEntry {
    key: SystemKey,
    system_text: String,
    ids: Vec<u32>,
}

/// Bounded cache of encoded leading-system + tools prefixes, keyed by template, tokenizer-bound instance, options, and text.
#[derive(Default)]
pub struct SystemCache {
    entries: Mutex<VecDeque<SystemEntry>>,
}

impl SystemCache {
    pub fn new() -> Self { Self::default() }

    pub fn clear(&self) {
        self.entries.lock().unwrap().clear();
    }

    pub fn get_or_encode(
        &self,
        tok: &Tokenizer,
        template_key: u64,
        tools_hash: u64,
        think: bool,
        preserve: bool,
        system_text: &str,
    ) -> anyhow::Result<(Vec<u32>, bool)> {
        if system_text.is_empty() {
            return Ok((Vec::new(), true));
        }
        let key = SystemKey {
            tokenizer_id: tok.cache_id(),
            template_key,
            tools_hash,
            think,
            preserve,
            system_text_hash: hash_str(system_text),
        };
        {
            let guard = self.entries.lock().unwrap();
            if let Some(hit) = guard.iter().find(|e| e.key == key && e.system_text == system_text) {
                return Ok((hit.ids.clone(), true));
            }
        }
        let ids = tok.encode(system_text)?;
        let mut guard = self.entries.lock().unwrap();
        if let Some(hit) = guard.iter().find(|e| e.key == key && e.system_text == system_text) {
            return Ok((hit.ids.clone(), true));
        }
        if guard.len() >= MAX_SYSTEM_CACHE_ENTRIES {
            guard.pop_front();
        }
        guard.push_back(SystemEntry {
            key,
            system_text: system_text.to_string(),
            ids: ids.clone(),
        });
        Ok((ids, false))
    }
}

/// Confirmed incremental prompt boundary stored per logical session (bounded in messages and tokens).
#[derive(Clone, Default)]
pub struct IncrementalState {
    tokenizer_id: u64,
    pub template_key: u64,
    pub tools_hash: u64,
    pub think: bool,
    pub preserve: bool,
    pub msg_hashes: Vec<u64>,
    pub history_ids: Vec<u32>,
    pub history_tail: String,
}

impl IncrementalState {
    /// Replaces state from a confirmed preparation snapshot while enforcing memory bounds.
    pub fn apply_commit(&mut self, c: IncrementalCommit) {
        if c.msg_hashes.len() > MAX_CACHED_MSGS || c.history_ids.len() > MAX_CACHED_TOKENS {
            *self = Self::default();
            return;
        }
        self.tokenizer_id = c.tokenizer_id;
        self.template_key = c.template_key;
        self.tools_hash = c.tools_hash;
        self.think = c.think;
        self.preserve = c.preserve;
        self.msg_hashes = c.msg_hashes;
        self.history_ids = c.history_ids;
        self.history_tail = c.history_tail;
    }

    pub fn memory_bytes(&self) -> usize {
        self.msg_hashes.len() * std::mem::size_of::<u64>()
            + self.history_ids.len() * std::mem::size_of::<u32>()
            + self.history_tail.len()
    }
}

/// Snapshot produced during prompt preparation, committed only when generation succeeds.
#[derive(Clone)]
pub struct IncrementalCommit {
    tokenizer_id: u64,
    pub template_key: u64,
    pub tools_hash: u64,
    pub think: bool,
    pub preserve: bool,
    pub msg_hashes: Vec<u64>,
    pub history_ids: Vec<u32>,
    pub history_tail: String,
}

/// Result of canonical text prompt preparation.
pub struct PreparedPrompt {
    pub ids: Vec<u32>,
    pub hist_ids: Vec<u32>,
    pub sys_ids: Vec<u32>,
    pub think_open: bool,
    pub render_ms: f64,
    pub encode_ms: f64,
    pub retokenized_tokens: usize,
    pub fallback_reason: Option<&'static str>,
    pub incremental_used: bool,
    pub commit: Option<IncrementalCommit>,
}

/// Canonical text-chat prompt preparation.
///
/// Reuses:
/// 1. Cached leading system+tools token IDs via `sys_cache`;
/// 2. Confirmed session history tokens via `IncrementalState` + `Template::render_append_suffix` + `BoundaryProof`;
/// 3. Same-request history tokens when `prompt` extends `history` at a verified `BoundaryProof` seam.
///
/// Falls back to full render+encode whenever equivalence cannot be proven and records `fallback_reason`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_canonical(
    tpl: Template,
    jinja: Option<&Jinja>,
    tok: &Tokenizer,
    msgs: &[Msg],
    tools: &[Json],
    think: bool,
    preserve: bool,
    prev: Option<&IncrementalState>,
    sys_cache: Option<&SystemCache>,
) -> anyhow::Result<PreparedPrompt> {
    let t_render0 = Instant::now();
    let tools_hash = hash_tools(tools);
    let tpl_key = tpl.family_key();
    let max_spec_bytes = tok.special_tokens().iter().map(|s| s.len()).max().unwrap_or(0);

    // Leading system + tools block (also reused when system/tools are unchanged).
    let n_sys = msgs.iter().take_while(|m| m.role == "system").count();
    let system_text = tpl.prompt(jinja, &msgs[..n_sys], tools, think, preserve, false).unwrap_or_default();
    let mut render_ms = t_render0.elapsed().as_secs_f64() * 1e3;

    let t_sys_enc = Instant::now();
    let (sys_ids, sys_hit) = match sys_cache {
        Some(c) if jinja.is_none() => c.get_or_encode(tok, tpl_key, tools_hash, think, preserve, &system_text)?,
        _ => (tok.encode(&system_text)?, false),
    };
    let mut encode_ms = t_sys_enc.elapsed().as_secs_f64() * 1e3;
    let mut retokenized_tokens = if sys_hit { 0 } else { sys_ids.len() };

    let opened = tpl.prompt_open(jinja, msgs, tools, think, preserve)?;
    let open = opened.is_some();
    let n_hist = msgs.len().saturating_sub(open as usize);
    let msg_hashes: Vec<u64> = msgs[..n_hist].iter().map(hash_msg).collect();

    // Try cross-turn incremental extension from `prev`.
    let mut fallback_reason: Option<&'static str> = None;
    if jinja.is_some() {
        fallback_reason = Some("jinja_template");
    } else if let Some(state) = prev {
        if open {
            fallback_reason = Some("open_assistant");
        } else if state.msg_hashes.is_empty() || state.history_ids.is_empty() {
            fallback_reason = Some("no_prior_state");
        } else if state.tokenizer_id != tok.cache_id() {
            fallback_reason = Some("tokenizer_changed");
        } else if state.template_key != tpl_key {
            fallback_reason = Some("template_changed");
        } else if state.tools_hash != tools_hash {
            fallback_reason = Some("tools_changed");
        } else if state.think != think || state.preserve != preserve {
            fallback_reason = Some("thinking_options_changed");
        } else if msgs.len() < state.msg_hashes.len() || msg_hashes[..state.msg_hashes.len()] != state.msg_hashes[..] {
            fallback_reason = Some("history_prefix_modified");
        } else {
            let k = state.msg_hashes.len();
            let t_r = Instant::now();
            match (
                tpl.render_append_suffix(msgs, k, tools, think, preserve, false),
                tpl.render_append_suffix(msgs, k, tools, think, preserve, true),
            ) {
                (Ok(hist_delta), Ok(prompt_delta)) => {
                    render_ms += t_r.elapsed().as_secs_f64() * 1e3;
                    if !BoundaryProof::is_safe_split(tok, &state.history_tail, &hist_delta)
                        || !BoundaryProof::is_safe_split(tok, &state.history_tail, &prompt_delta)
                    {
                        fallback_reason = Some("unsafe_tokenizer_boundary");
                    } else {
                        let t_e = Instant::now();
                        let (ids, hist_ids) = if prompt_delta.starts_with(&hist_delta)
                            && BoundaryProof::is_safe_split(tok, &hist_delta, &prompt_delta[hist_delta.len()..])
                        {
                            let h_delta_ids = tok.encode(&hist_delta)?;
                            let gen_ids = tok.encode(&prompt_delta[hist_delta.len()..])?;
                            retokenized_tokens += h_delta_ids.len() + gen_ids.len();
                            let mut hist_ids = Vec::with_capacity(state.history_ids.len() + h_delta_ids.len());
                            hist_ids.extend_from_slice(&state.history_ids);
                            hist_ids.extend_from_slice(&h_delta_ids);
                            let mut ids = Vec::with_capacity(hist_ids.len() + gen_ids.len());
                            ids.extend_from_slice(&hist_ids);
                            ids.extend_from_slice(&gen_ids);
                            (ids, hist_ids)
                        } else {
                            let (h_delta_ids, p_delta_ids) = rayon::join(|| tok.encode(&hist_delta), || tok.encode(&prompt_delta));
                            let h_delta_ids = h_delta_ids?;
                            let p_delta_ids = p_delta_ids?;
                            retokenized_tokens += h_delta_ids.len() + p_delta_ids.len();
                            let mut hist_ids = Vec::with_capacity(state.history_ids.len() + h_delta_ids.len());
                            hist_ids.extend_from_slice(&state.history_ids);
                            hist_ids.extend_from_slice(&h_delta_ids);
                            let mut ids = Vec::with_capacity(state.history_ids.len() + p_delta_ids.len());
                            ids.extend_from_slice(&state.history_ids);
                            ids.extend_from_slice(&p_delta_ids);
                            (ids, hist_ids)
                        };
                        encode_ms += t_e.elapsed().as_secs_f64() * 1e3;

                        if std::env::var_os("KITT_INFERENCE_VERIFY_INCREMENTAL").as_deref() == Some(std::ffi::OsStr::new("1")) {
                            let full_prompt = tpl.prompt(jinja, msgs, tools, think, preserve, true)?;
                            let full_ids = tok.encode(&full_prompt)?;
                            anyhow::ensure!(ids == full_ids, "incremental prompt divergence: got {} tokens, oracle {}", ids.len(), full_ids.len());
                        }

                        let think_open = if prompt_delta.is_empty() {
                            state.history_tail.trim_end().ends_with("<think>")
                        } else {
                            prompt_delta.trim_end().ends_with("<think>")
                        };
                        let combined_tail = tail_slice(&format!("{}{}", state.history_tail, hist_delta), max_spec_bytes);
                        let commit = Some(IncrementalCommit {
                            tokenizer_id: tok.cache_id(),
                            template_key: tpl_key,
                            tools_hash,
                            think,
                            preserve,
                            msg_hashes,
                            history_ids: hist_ids.clone(),
                            history_tail: combined_tail,
                        });
                        return Ok(PreparedPrompt {
                            ids,
                            hist_ids,
                            sys_ids,
                            think_open,
                            render_ms,
                            encode_ms,
                            retokenized_tokens,
                            fallback_reason: None,
                            incremental_used: true,
                            commit,
                        });
                    }
                }
                (Err(reason), _) | (_, Err(reason)) => {
                    render_ms += t_r.elapsed().as_secs_f64() * 1e3;
                    fallback_reason = Some(reason);
                }
            }
        }
    }

    // Full render path (also used for initial turn and non-append-only fallbacks).
    // Still eliminates double full-history tokenization when `prompt` extends `history` at a safe boundary!
    let t_fr = Instant::now();
    let prompt = match opened {
        Some(p) => p,
        None => tpl.prompt(jinja, msgs, tools, think, preserve, true)?,
    };
    let history = tpl.prompt(jinja, &msgs[..n_hist], tools, think, preserve, false).unwrap_or_default();
    render_ms += t_fr.elapsed().as_secs_f64() * 1e3;

    let t_fe = Instant::now();
    let (ids, hist_ids) = if prompt == history {
        let ids = tok.encode(&prompt)?;
        retokenized_tokens += ids.len();
        (ids.clone(), ids)
    } else if prev.is_some() && jinja.is_none() && !open && !history.is_empty()
        && prompt.starts_with(&history)
        && BoundaryProof::is_safe_split(tok, &history, &prompt[history.len()..])
    {
        let h_ids = tok.encode(&history)?;
        let tail_ids = tok.encode(&prompt[history.len()..])?;
        retokenized_tokens += h_ids.len() + tail_ids.len();
        let mut p_ids = Vec::with_capacity(h_ids.len() + tail_ids.len());
        p_ids.extend_from_slice(&h_ids);
        p_ids.extend_from_slice(&tail_ids);
        (p_ids, h_ids)
    } else {
        let (p_ids, h_ids) = rayon::join(|| tok.encode(&prompt), || tok.encode(&history));
        let p_ids = p_ids?;
        let h_ids = h_ids?;
        retokenized_tokens += p_ids.len() + h_ids.len();
        (p_ids, h_ids)
    };
    encode_ms += t_fe.elapsed().as_secs_f64() * 1e3;

    let think_open = prompt.trim_end().ends_with("<think>");
    let commit = (!open && jinja.is_none()).then(|| IncrementalCommit {
        tokenizer_id: tok.cache_id(),
        template_key: tpl_key,
        tools_hash,
        think,
        preserve,
        msg_hashes,
        history_ids: hist_ids.clone(),
        history_tail: tail_slice(&history, max_spec_bytes),
    });

    Ok(PreparedPrompt {
        ids,
        hist_ids,
        sys_ids,
        think_open,
        render_ms,
        encode_ms,
        retokenized_tokens,
        fallback_reason,
        incremental_used: false,
        commit,
    })
}
