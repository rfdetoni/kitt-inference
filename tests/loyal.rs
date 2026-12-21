//! Loyal-style explicit-post folded matrices, compared with independently unfolded weights.
use kitt_inference::{chat::{Jinja, Msg, Template}, config::{LayerKind, ModelConfig}, gguf::Gguf,
    model::{CpuKvType, Model, State}, quant::{GgmlType, dequant_row}, tokenizer::Tokenizer};
use std::path::Path;

fn put_s(b: &mut Vec<u8>, s: &str) { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); }
fn string(s: &str) -> Vec<u8> { let mut b = vec![]; put_s(&mut b, s); b }
fn strings(xs: &[String]) -> Vec<u8> {
    let mut b = 8u32.to_le_bytes().to_vec(); b.extend((xs.len() as u64).to_le_bytes());
    for s in xs { put_s(&mut b, s); } b
}
fn array_i32(xs: &[i32]) -> Vec<u8> {
    let mut b = 5u32.to_le_bytes().to_vec(); b.extend((xs.len() as u64).to_le_bytes());
    for x in xs { b.extend(x.to_le_bytes()); } b
}
const N: usize = 256;
fn sign(i: usize) -> f32 { if i % 7 < 3 { -1.0 } else { 1.0 } }
fn hadamard(i: usize, j: usize) -> f32 { if (i & j).count_ones() % 2 == 0 { 1.0 / 16.0 } else { -1.0 / 16.0 } }
fn grouped_to_tiled(j: usize) -> usize { let h = j % 64; let r = j / 64 % 2; let k = j / 128; h + 64 * (k + 2*r) }

fn fixture(path: &Path, folded: bool, incomplete: bool) {
    let mut meta = vec![]; let mut nk = 0u64;
    let mut kv = |key: &str, ty: u32, data: &[u8]| { put_s(&mut meta, key); meta.extend(ty.to_le_bytes()); meta.extend(data); nk += 1; };
    kv("general.architecture", 8, &string("qwen35"));
    // Two trunk layers and stale nextn metadata, as in the official model.
    for (k,v) in [("block_count",3u32),("nextn_predict_layers",1),("embedding_length",N as u32),
        ("feed_forward_length",N as u32),("attention.head_count",4),("attention.head_count_kv",2),
        ("attention.key_length",64),("attention.value_length",64),("full_attention_interval",2),
        ("ssm.conv_kernel",2),("ssm.state_size",64),("ssm.group_count",2),("ssm.time_step_rank",4),
        ("ssm.inner_size",N as u32),("rope.dimension_count",64)] {
        kv(&format!("qwen35.{k}"),4,&v.to_le_bytes());
    }
    kv("qwen35.attention.layer_norm_rms_epsilon",6,&1e-5f32.to_le_bytes());
    let mut tensors: Vec<(String, Vec<u64>, bool)> = vec![
        ("token_embd.weight".into(),vec![N as u64,8],false),
        ("output.weight".into(),vec![N as u64,8],false),
        ("output_norm.weight".into(),vec![N as u64],false)];
    for il in 0..2 {
        let mut t = |name: &str, dims: &[u64], rot: bool| tensors.push((format!("blk.{il}.{name}"),dims.to_vec(),rot));
        let n = N as u64;
        t("attn_norm.weight",&[n],false); t("post_attention_norm.weight",&[n],false);
        t("ffn_gate.weight",&[n,n],true); t("ffn_up.weight",&[n,n],true); t("ffn_down.weight",&[n,n],true);
        if il == 0 {
            t("attn_qkv.weight",&[n,512],true); t("attn_gate.weight",&[n,n],true); t("ssm_out.weight",&[n,n],true);
            t("ssm_alpha.weight",&[n,4],false); t("ssm_beta.weight",&[n,4],false);
            t("ssm_dt.bias",&[4],false); t("ssm_a",&[4],false); t("ssm_norm.weight",&[64],false);
            t("ssm_conv1d.weight",&[2,512],false);
        } else {
            t("attn_q.weight",&[n,512],true); t("attn_k.weight",&[n,128],true); t("attn_v.weight",&[n,128],true);
            t("attn_output.weight",&[n,n],true); t("attn_q_norm.weight",&[64],false); t("attn_k_norm.weight",&[64],false);
        }
    }
    if folded {
        let mut names: Vec<_> = tensors.iter().filter(|t|t.2).map(|t|t.0.clone()).collect();
        if incomplete { names.pop(); }
        kv("prism.hadamard.version",4,&1u32.to_le_bytes());
        kv("prism.hadamard.block_size",4,&256u32.to_le_bytes());
        kv("prism.hadamard.transform",8,&string("normalized-sylvester-walsh-hadamard"));
        kv("prism.hadamard.axis",8,&string("input-last-dimension"));
        kv("prism.hadamard.sign_mode",8,&string("explicit-post"));
        kv("prism.hadamard.weight_names",9,&strings(&names));
        kv("prism.hadamard.sign_widths",9,&array_i32(&[N as i32]));
        kv("prism.hadamard.sign_values",9,&array_i32(&(0..N).map(|i|sign(i) as i32).collect::<Vec<_>>()));
        kv("prism.hadamard.gdn_v_grouped",7,&[1]);
    }
    let mut th = vec![]; let mut data = vec![];
    for (seed,(name,dims,rotate)) in tensors.iter().enumerate() {
        put_s(&mut th,name); th.extend((dims.len() as u32).to_le_bytes());
        for d in dims { th.extend(d.to_le_bytes()); }
        th.extend((if folded && *rotate {34u32} else {0}).to_le_bytes());
        th.extend((data.len() as u64).to_le_bytes());
        if *rotate {
            assert_eq!(dims[0],N as u64);
            for r in 0..dims[1] as usize {
                let mut bytes = [0u8;54];
                for (i,b) in bytes[..52].iter_mut().enumerate() { *b = ((i*59+r*17+seed*31)%256) as u8; }
                bytes[52..].copy_from_slice(&half::f16::from_f32(0.025).to_bits().to_le_bytes());
                if folded { data.extend(bytes); }
                else {
                    let mut row = [0f32;N]; dequant_row(GgmlType::TQ1_0,&bytes,&mut row);
                    // W = W_folded * D * H; for ssm_out undo the grouped head order as well.
                    let mut plain = [0f32;N];
                    for j in 0..N {
                        let v: f32 = (0..N).map(|i|row[i]*sign(i)*hadamard(i,j)).sum();
                        plain[if name.ends_with("ssm_out.weight") { grouped_to_tiled(j) } else { j }] = v;
                    }
                    for x in plain { data.extend(x.to_le_bytes()); }
                }
            }
        } else {
            for i in 0..dims.iter().product::<u64>() as usize {
                let x = if name.ends_with("norm.weight") { 1.0 }
                    else if name.ends_with("ssm_a") { -0.6 }
                    else { (((i*17+seed*13)%83) as f32-41.0)*0.007 };
                data.extend(x.to_le_bytes());
            }
        }
        while data.len()%32!=0 { data.push(0); }
    }
    let mut bytes=b"GGUF".to_vec(); bytes.extend(3u32.to_le_bytes()); bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend(nk.to_le_bytes()); bytes.extend(meta); bytes.extend(th);
    while bytes.len()%32!=0 { bytes.push(0); } bytes.extend(data);
    std::fs::write(path,bytes).unwrap();
}

fn close(a:&[f32], b:&[f32], tol:f32) {
    assert_eq!(a.len(),b.len());
    let err = a.iter().zip(b).map(|(a,b)|(a-b).abs()).fold(0.0f32,f32::max);
    assert!(err < tol,"maximum difference {err} >= {tol}; {a:?} vs {b:?}");
}
#[test]
fn loyal_tq1_post_matches_unfolded_hybrid_forward() {
    let dir = std::env::temp_dir().join(format!("loyal-test-{}",std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (fold,plain,bad)=(dir.join("fold.gguf"),dir.join("plain.gguf"),dir.join("bad.gguf"));
    fixture(&fold,true,false); fixture(&plain,false,false); fixture(&bad,true,true);
    let (g,p)=(Gguf::open(&fold).unwrap(),Gguf::open(&plain).unwrap());
    let (m,reference)=(Model::load(&g).unwrap(),Model::load(&p).unwrap());
    assert_eq!(m.cfg.layers,[LayerKind::Delta,LayerKind::Attn]);
    assert_eq!((m.cfg.n_layer,m.cfg.n_nextn),(2,0));
    assert!(!m.cfg.hadamard.as_ref().unwrap().rotate_embedding);
    assert!(!m.cfg.hadamard.as_ref().unwrap().rotate_output);
    close(&m.embed(1),&reference.embed(1),1e-7);
    let (mut a,mut b)=(State::new(&m.cfg),State::new(&reference.cfg));
    let ids=[1,4,2,3,5]; let mut expected=vec![];
    for id in ids { expected=reference.step(&mut b,id); close(&m.step(&mut a,id),&expected,1e-3); }
    let mut state=State::new(&m.cfg); close(&m.prefill(&mut state,&ids,&mut |_|{}),&expected,1e-3);
    let mut state=State::with_kv(&m.cfg,CpuKvType::Q8,CpuKvType::Q4);
    close(&m.prefill(&mut state,&ids,&mut |_|{}),&expected,0.6);
    let fast=Model::load_with_matvec(&g,None,&[],true).unwrap();
    let mut fs=State::new(&fast.cfg);
    close(&fast.prefill(&mut fs,&ids,&mut |_|{}),&expected,0.6);
    let malformed=Gguf::head(&bad).unwrap();
    assert!(ModelConfig::from_gguf(&malformed).is_err());
    drop((m,reference,fast)); drop((g,p,malformed)); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn loyal_official_header_and_tool_protocol() {
    let Some(path)=std::env::var_os("KITT_LOYAL_HEADER") else { eprintln!("SKIP: KITT_LOYAL_HEADER not set"); return };
    let g=Gguf::head(Path::new(&path)).unwrap();
    let c=ModelConfig::from_gguf(&g).unwrap(); let h=c.hadamard.as_ref().unwrap();
    assert_eq!((c.n_layer,c.n_nextn,c.n_embd,c.n_ff),(64,0,5120,17408));
    assert_eq!(c.layers.iter().filter(|k| **k==LayerKind::Delta).count(),48);
    assert_eq!(h.block,1024); assert!(h.signs_after && h.dense);
    assert!(!h.rotate_embedding && !h.rotate_output);
    assert_eq!(g.tensors.values().filter(|t|t.ty==34).count(),400);
    assert_eq!(g.tensors["token_embd.weight"].ty,10); assert_eq!(g.tensors["output.weight"].ty,11);
    let tok=Tokenizer::from_gguf(&g).unwrap();
    let src=g.get("tokenizer.chat_template").unwrap().as_str().unwrap();
    let t=Template::detect(Some(src));
    assert!(matches!(t,Template::Loyal { .. }));
    let j=Jinja::new("Loyal official",src.into(),"","<|im_end|>",false).unwrap();
    let tools=vec![serde_json::from_str(r#"{"type":"function","function":{"name":"search","description":"Search","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}"#).unwrap()];
    let msgs=[Msg::new("user","Olá, busque Rust.")];
    let prompt=t.prompt(Some(&j),&msgs,&tools,true,false,true).unwrap();
    assert!(prompt.contains("search") && prompt.contains("<tool_call>"));
    assert!(prompt.ends_with("<think>\n") || prompt.ends_with("<think>\n\n"),"{prompt}");
    assert!(!tok.encode(&prompt).unwrap().is_empty());
    for (effort,level) in [("low","low"),("medium","medium"),("high","xhigh"),("xhigh","xhigh")] {
        let (t,on)=t.with_effort(Some(effort),None);
        let out=t.prompt(Some(&j),&msgs,&tools,on.unwrap_or(true),false,true).unwrap();
        if level != "medium" { assert!(out.contains(&format!("Reasoning effort is set to {level}"))); }
        else { assert!(!out.contains("Reasoning effort is set to")); }
    }
    let (off,enabled)=t.with_effort(Some("none"),None);
    assert_eq!(enabled,Some(false));
    let plain=off.prompt(Some(&j),&msgs,&tools,false,false,true).unwrap();
    assert!(plain.contains("</think>"));
    let (_,calls)=t.parse_calls("<tool_call>\n<function=search>\n<parameter=q>\nRust\n</parameter>\n</function>\n</tool_call>",&tools).unwrap();
    assert_eq!(calls[0].0,"search");
    assert_eq!(serde_json::from_str::<serde_json::Value>(&calls[0].1).unwrap()["q"],"Rust");
    let history=[
        Msg::new("user","Search."),
        Msg::from_json(&serde_json::from_str(r#"{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"search","arguments":"{\"q\":\"Rust\"}"}}]}"#).unwrap()).unwrap(),
        Msg::from_json(&serde_json::from_str(r#"{"role":"tool","tool_call_id":"c1","content":"result"}"#).unwrap()).unwrap()
    ];
    let rendered=t.prompt(Some(&j),&history,&tools,true,false,true).unwrap();
    assert!(rendered.contains("<parameter=q>\nRust\n</parameter>"));
    assert!(rendered.contains("<tool_response>\nresult\n</tool_response>"));

}
