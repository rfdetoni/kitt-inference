//! Score-prioritized SentencePiece BPE from GGUF's llama vocabulary.
//!
//! The pair heap follows llama.cpp's SPM tokenizer (MIT): highest token
//! score first, then leftmost pair. Unlike GPT-2 BPE, there is no merges table;
//! pairs are candidates precisely when their concatenation is in the vocab.
use crate::gguf::Gguf;
use anyhow::{Context, anyhow, bail, ensure};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;

const SPACE: &str = "\u{2581}";
const UNUSED: u8 = 5;
const BYTE: u8 = 6;

pub(super) struct ScoredSpm {
    tokens: Vec<Arc<str>>,
    ids: HashMap<Arc<str>, u32>,
    scores: Vec<f32>,
    types: Vec<u8>,
    byte_ids: [Option<u32>; 256],
    specials: Vec<u32>,
    add_space_prefix: bool,
    prepend_first: bool,
}

#[derive(Clone, Copy)]
struct Symbol {
    begin: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Clone, Copy)]
struct Candidate {
    score: f32,
    left: usize,
    right: usize,
    end: usize,
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| self.right.cmp(&other.right))
            .then_with(|| self.end.cmp(&other.end))
    }
}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool { self.cmp(other) == Ordering::Equal }
}
impl Eq for Candidate {}

enum Fragment<'a> { Text(&'a str), Special(u32) }

fn byte_value(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 { return None; }
    u8::from_str_radix(hex, 16).ok()
}

impl ScoredSpm {
    pub(super) fn from_gguf(g: &Gguf) -> anyhow::Result<Self> {
        let tokens = g.get("tokenizer.ggml.tokens")?.as_arr().context("SPM tokens")?
            .iter().map(|v| v.as_str().map(Arc::<str>::from).context("SPM token must be a string"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let scores = g.get("tokenizer.ggml.scores")?.as_arr().context("SPM scores")?
            .iter().map(|v| v.as_f32().filter(|s| s.is_finite()).map(|s| if s == 0.0 { 0.0 } else { s })
                .context("SPM token score must be finite"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("SPM token types")?
            .iter().map(|v| v.as_u64().filter(|t| (1..=6).contains(t)).map(|t| t as u8)
                .context("unsupported SPM token type"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let add_space_prefix = g.meta.get("tokenizer.ggml.add_space_prefix")
            .map(|v| v.as_u64().filter(|n| *n <= 1).map(|n| n != 0).context("invalid SPM add_space_prefix"))
            .transpose()?.unwrap_or(true);
        let prepend_first = match g.meta.get("tokenizer.ggml.metaspace.prepend_scheme") {
            None => false, // llama.cpp's legacy SPM behavior
            Some(v) => match v.as_str() {
                Some("first") => true,
                Some("never" | "always") => false,
                _ => bail!("unknown SPM metaspace prepend scheme"),
            },
        };
        Self::new(tokens, scores, types, add_space_prefix, prepend_first)
    }

    fn new(tokens: Vec<Arc<str>>, scores: Vec<f32>, types: Vec<u8>,
        add_space_prefix: bool, prepend_first: bool) -> anyhow::Result<Self> {
        ensure!(!tokens.is_empty() && tokens.len() <= u32::MAX as usize
            && tokens.len() == scores.len() && tokens.len() == types.len(),
            "SPM token, score, and type arrays have inconsistent lengths");
        let mut ids = HashMap::with_capacity(tokens.len());
        let mut byte_ids = [None; 256];
        let mut specials = vec![];
        for (i, token) in tokens.iter().enumerate() {
            let id = i as u32;
            ensure!(!token.is_empty(), "empty SPM token at ID {id}");
            ensure!(ids.insert(token.clone(), id).is_none(), "duplicate SPM token at ID {id}");
            match types[i] {
                BYTE => {
                    let b = byte_value(token).with_context(|| format!("malformed SPM byte token {id}"))?;
                    ensure!(byte_ids[b as usize].replace(id).is_none(), "duplicate SPM byte token {b}");
                }
                2..=4 => specials.push(id),
                _ => {}
            }
        }
        // Longest special first, matching the official partitioner. Stable ID
        // order makes ties deterministic.
        specials.sort_by_key(|&id| std::cmp::Reverse(tokens[id as usize].len()));
        // Some legacy vocabularies lack <0xXX> for printable ASCII. llama.cpp
        // falls back to a literal one-byte ordinary token in that case.
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            if slot.is_none() && b < 128 {
                let bytes = [b as u8];
                if let Ok(s) = std::str::from_utf8(&bytes) {
                    *slot = ids.get(s).copied().filter(|&id| types[id as usize] == 1);
                }
            }
        }
        Ok(Self { tokens, ids, scores, types, byte_ids, specials, add_space_prefix, prepend_first })
    }

    pub(super) fn id(&self, text: &str) -> Option<u32> { self.ids.get(text).copied() }
    pub(super) fn text(&self, id: u32) -> Option<&str> { self.tokens.get(id as usize).map(AsRef::as_ref) }
    pub(super) fn len(&self) -> usize { self.tokens.len() }
    pub(super) fn is_special(&self, id: u32) -> bool {
        self.types.get(id as usize).is_some_and(|t| (2..=4).contains(t))
    }
    pub(super) fn special_strings(&self) -> Vec<String> {
        self.specials.iter().filter_map(|&id| self.text(id).map(str::to_owned)).collect()
    }

    pub(super) fn bytes(&self, id: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.append_bytes(id, &mut bytes);
        bytes
    }

    /// Avoid allocating a piece or building the vocabulary-wide grammar byte
    /// table in unconstrained generation.
    pub(super) fn append_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(t) = self.text(id) else { return; };
        match self.types[id as usize] {
            UNUSED => {},
            BYTE => out.extend(byte_value(t)),
            1 => {
                for (i, part) in t.split(SPACE).enumerate() {
                    if i != 0 { out.push(b' '); }
                    out.extend_from_slice(part.as_bytes());
                }
            }
            _ => out.extend_from_slice(t.as_bytes()),
        }
    }

    pub(super) fn strip_initial_space(&self) -> bool {
        self.add_space_prefix || self.prepend_first
    }

    pub(super) fn encode(&self, raw: &str) -> anyhow::Result<Vec<u32>> {
        if raw.is_empty() { return Ok(vec![]); }
        let mut fragments = vec![Fragment::Text(raw)];
        for &id in &self.specials {
            let special = &self.tokens[id as usize];
            if !raw.contains(special.as_ref()) { continue; }
            let mut next = Vec::with_capacity(fragments.len());
            for fragment in fragments {
                match fragment {
                    Fragment::Text(text) => {
                        let mut at = 0;
                        for (start, _) in text.match_indices(special.as_ref()) {
                            if start > at { next.push(Fragment::Text(&text[at..start])); }
                            next.push(Fragment::Special(id));
                            at = start + special.len();
                        }
                        if at < text.len() { next.push(Fragment::Text(&text[at..])); }
                    }
                    Fragment::Special(id) => next.push(Fragment::Special(id)),
                }
            }
            fragments = next;
        }
        let mut out = vec![];
        let mut prepend = self.add_space_prefix;
        for fragment in fragments {
            match fragment {
                Fragment::Special(id) => {
                    out.push(id);
                    prepend = self.add_space_prefix && !self.prepend_first;
                }
                Fragment::Text(text) => {
                    let normalized: std::borrow::Cow<'_, str> = if text.contains(' ') {
                        text.replace(' ', SPACE).into()
                    } else {
                        text.into()
                    };
                    if prepend && (!self.prepend_first || !normalized.starts_with(SPACE)) {
                        let mut prefixed = String::with_capacity(SPACE.len() + normalized.len());
                        prefixed.push_str(SPACE);
                        prefixed.push_str(&normalized);
                        self.merge(&prefixed, &mut out)?;
                    } else {
                        self.merge(&normalized, &mut out)?;
                    }
                    prepend = false;
                }
            }
        }
        Ok(out)
    }

    // The heap contains at most the initial pairs plus two new pairs per
    // successful merge. All symbols refer to the same immutable UTF-8 text.
    fn merge(&self, text: &str, out: &mut Vec<u32>) -> anyhow::Result<()> {
        if text.is_empty() { return Ok(()); }
        let mut symbols = Vec::new();
        for (i, (begin, ch)) in text.char_indices().enumerate() {
            let end = begin + ch.len_utf8();
            symbols.push(Symbol { begin, end, prev: i.checked_sub(1),
                next: (end < text.len()).then_some(i + 1) });
        }
        let mut heap = BinaryHeap::new();
        for right in 1..symbols.len() {
            self.candidate(text, &symbols, right - 1, right, &mut heap);
        }
        while let Some(c) = heap.pop() {
            let (left, right) = (symbols[c.left], symbols[c.right]);
            if left.next != Some(c.right) || right.end != c.end
                || left.end != right.begin || left.begin == left.end || right.begin == right.end {
                continue;
            }
            symbols[c.left].end = right.end;
            symbols[c.left].next = right.next;
            symbols[c.right].end = right.begin; // tombstone
            if let Some(next) = right.next {
                symbols[next].prev = Some(c.left);
                self.candidate(text, &symbols, c.left, next, &mut heap);
            }
            if let Some(prev) = left.prev {
                self.candidate(text, &symbols, prev, c.left, &mut heap);
            }
        }
        let mut current = Some(0);
        while let Some(i) = current {
            let s = symbols[i];
            let piece = &text[s.begin..s.end];
            if let Some(id) = self.id(piece).filter(|&id| self.types[id as usize] != UNUSED) {
                out.push(id);
            } else {
                for b in piece.bytes() {
                    out.push(self.byte_ids[b as usize].ok_or_else(|| anyhow!("SPM vocabulary lacks byte fallback 0x{b:02X}"))?);
                }
            }
            current = s.next;
        }
        Ok(())
    }

    fn candidate(&self, text: &str, symbols: &[Symbol], left: usize, right: usize,
        heap: &mut BinaryHeap<Candidate>) {
        let a = symbols[left];
        let b = symbols[right];
        if let Some(id) = self.id(&text[a.begin..b.end])
            && self.types[id as usize] != UNUSED {
            heap.push(Candidate { score: self.scores[id as usize], left, right, end: b.end });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(prefix: bool, first: bool) -> ScoredSpm {
        // "abc" can merge either ab or bc; b+c is highest. "aaa" has
        // equally-scored pairs and must merge the leftmost one.
        let mut tokens = ["<unk>", "<s>", "</s>", "▁", "a", "b", "c",
            "ab", "bc", "aa", "▁a", "<special>", "<special>!", "[PAD]"]
            .into_iter().map(Arc::<str>::from).collect::<Vec<_>>();
        let mut scores = vec![-1000., -1000., -1000., -3., -3., -3., -3., -2., -1., -1., -5., -1000., -1000., -1000.];
        let mut types = vec![2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 5];
        for b in 0..=255u8 {
            tokens.push(Arc::from(format!("<0x{b:02X}>")));
            scores.push(0.);
            types.push(BYTE);
        }
        ScoredSpm::new(tokens, scores, types, prefix, first).unwrap()
    }

    #[test]
    fn heap_score_tie_and_byte_fallback() {
        let t = synthetic(false, true);
        assert_eq!(t.encode("abc").unwrap(), [4, 8]);
        assert_eq!(t.encode("aaa").unwrap(), [9, 4]);
        assert_eq!(t.encode("é").unwrap(), [14 + 0xc3, 14 + 0xa9]);
        assert_eq!(t.bytes(14 + 0xc3), [0xc3]);
        assert_eq!(t.bytes(14 + 0xa9), [0xa9]);
        assert!(t.bytes(13).is_empty());
    }

    #[test]
    fn special_partition_and_prepend_scheme() {
        let t = synthetic(true, true);
        assert!(t.encode("").unwrap().is_empty());
        assert_eq!(t.encode("a").unwrap(), [10]);
        assert_eq!(t.encode(" a").unwrap(), [10]);
        assert_eq!(t.encode("a<special>!a").unwrap(), [10, 12, 4]);
        assert_eq!(t.encode("<s>a").unwrap(), [1, 4]);
        let legacy = synthetic(true, false);
        assert_eq!(legacy.encode(" a").unwrap(), [3, 10]);
        assert_eq!(legacy.encode("<s>a").unwrap(), [1, 10]);
    }

    #[test]
    fn malformed_metadata_fails_closed() {
        let t = vec![Arc::<str>::from("x")];
        assert!(ScoredSpm::new(t.clone(), vec![], vec![1], true, true).is_err());
        assert!(ScoredSpm::new(t.clone(), vec![1.], vec![BYTE], true, true).is_err());
        assert!(ScoredSpm::new(vec![t[0].clone(), t[0].clone()], vec![0., 0.], vec![1, 1], true, true).is_err());
    }
}
