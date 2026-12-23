//! Opt-in qualification for the real Llama-3.2-1B-Instruct Q4_K_M GGUF.
//! Fixture generated with llama.cpp b13665 llama-tokenize --ids --no-bos.
use kitt_inference::{gguf::Gguf, tokenizer::Tokenizer};

#[test]
#[ignore = "requires KITT_LLAMA32_GGUF pointing to the pinned 807694464-byte Llama3.2 1B Q4_K_M"]
fn llama32_real_tokenizer_parity() {
    let p = std::env::var_os("KITT_LLAMA32_GGUF").expect("set KITT_LLAMA32_GGUF");
    let g = Gguf::open(std::path::Path::new(&p)).unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    for (text, ids) in [
        ("I'm testing 123456789 café 漢字 🙂\n", vec![40, 2846, 7649, 220, 4513, 10961, 16474, 53050, 110385, 95, 19113, 28584, 198]),
        ("  12 3456\n\tfoo?!\r\n", vec![220, 220, 717, 220, 12901, 21, 198, 197, 8134, 27074, 319]),
        ("Don't DON'T we'd foo-bar αβγ e\u{301}", vec![8161, 956, 45373, 17773, 584, 4265, 15586, 16150, 19581, 52355, 60474, 384, 54939]),
        ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>", vec![128000, 128006, 882, 128007, 271, 13347, 128009]),
    ] {
        assert_eq!(t.encode_special(text, false).unwrap(), ids, "{text:?}");
        assert_eq!(t.decode(&ids).unwrap(), text);
    }
    assert_eq!(t.encode_special("I'm testing 123456789 café 漢字 🙂\n", true).unwrap(),
        [128000, 40, 2846, 7649, 220, 4513, 10961, 16474, 53050, 110385, 95, 19113, 28584, 198]);
    let eos = t.eos_ids();
    assert!(eos.contains(&128001) && eos.contains(&128008) && eos.contains(&128009));
}
