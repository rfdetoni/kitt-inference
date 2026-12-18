mod common;

use kitt_inference::{chat::{Msg, Template}, gguf::Gguf, incremental::{IncrementalState, SystemCache, prepare_canonical}, tokenizer::Tokenizer};

#[test]
fn incremental_preparation_matches_full_render_and_encode() {
    let path = std::env::temp_dir().join(format!("strata-incremental-{}.gguf", std::process::id()));
    common::make_tokenized_qwen3(&path, 0);
    let gguf = Gguf::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    let other_tok = Tokenizer::from_gguf(&gguf).unwrap();
    drop(gguf);
    let _ = std::fs::remove_file(&path);
    let template = Template::Xml;
    let samples = ["", " café 🚀", "e\u{301}\r\n", " <|im_end|> trailing ", "{\"x\": 1}", "fn main() {}"];
    let mut messages = vec![Msg::new("system", "Use UTF-8.")];
    let mut state = IncrementalState::default();
    let mut used = 0;
    for turn in 0..200 {
        messages.push(Msg::new("user", samples[turn % samples.len()]));
        let prepared = prepare_canonical(template, None, &tok, &messages, &[], false, true, Some(&state), None).unwrap();
        let prompt = template.prompt(None, &messages, &[], false, true, true).unwrap();
        let history = template.prompt(None, &messages, &[], false, true, false).unwrap();
        assert_eq!(prepared.ids, tok.encode(&prompt).unwrap(), "prompt turn {turn}");
        assert_eq!(prepared.hist_ids, tok.encode(&history).unwrap(), "history turn {turn}");
        used += usize::from(prepared.incremental_used);
        state.apply_commit(prepared.commit.unwrap());
        messages.push(Msg::new("assistant", samples[(turn + 1) % samples.len()]));
    }
    assert!(used > 0, "exercise the incremental path");
    messages.push(Msg::new("user", "Another turn."));
    let changed_tok = prepare_canonical(template, None, &other_tok, &messages, &[], false, true, Some(&state), None).unwrap();
    assert!(!changed_tok.incremental_used);
    assert_eq!(changed_tok.fallback_reason, Some("tokenizer_changed"));
    assert_eq!(changed_tok.ids, other_tok.encode(&template.prompt(None, &messages, &[], false, true, true).unwrap()).unwrap());
    let cache = SystemCache::new();
    assert!(!cache.get_or_encode(&tok, 1, 2, false, true, "System").unwrap().1);
    assert!(cache.get_or_encode(&tok, 1, 2, false, true, "System").unwrap().1);
    assert!(!cache.get_or_encode(&other_tok, 1, 2, false, true, "System").unwrap().1);
    messages.pop();
    messages[0] = Msg::new("system", "Changed system.");
    let changed = prepare_canonical(template, None, &tok, &messages, &[], false, true, Some(&state), None).unwrap();
    let prompt = template.prompt_open(None, &messages, &[], false, true).unwrap().unwrap();
    assert_eq!(changed.ids, tok.encode(&prompt).unwrap());
    assert!(!changed.incremental_used);
}
