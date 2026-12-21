use kitt_inference::{config::ModelConfig, gguf::Gguf, model::{Model, State, LayerState, CpuKvType}, chat::{Jinja, Msg, Template}, tokenizer::Tokenizer};
use std::path::Path;

fn write_fixture(path: &Path, omit_norm: bool) {
    let mut meta = Vec::new();
    let mut nk = 0u64;
    fn str_bytes(b: &mut Vec<u8>, s: &str) { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); }
    let mut kv = |key: &str, ty: u32, val: &[u8]| {
        nk += 1; str_bytes(&mut meta, key); meta.extend(ty.to_le_bytes()); meta.extend(val);
    };
    let mut arch = Vec::new(); str_bytes(&mut arch, "muse-glimmer");
    kv("general.architecture", 8, &arch);
    for (key, val) in [("block_count", 4u32), ("embedding_length", 4), ("feed_forward_length", 4), ("attention.head_count", 2), ("attention.head_count_kv", 1), ("attention.key_length", 2), ("attention.value_length", 2), ("attention.sliding_window", 2)] {
        kv(&format!("muse-glimmer.{key}"), 4, &val.to_le_bytes());
    }
    for (key, val) in [("attention.layer_norm_rms_epsilon", 1e-5f32), ("logit_scale", 0.2), ("final_logit_softcapping", 2.0), ("rope.freq_base_swa", 500_000.0)] {
        kv(&format!("muse-glimmer.{key}"), 6, &val.to_le_bytes());
    }
    let mut header = Vec::new(); let mut data = Vec::new(); let mut nt = 0u64;
    let mut tensor = |name: &str, dims: &[u64], seed: usize, norm: bool| {
        nt += 1; str_bytes(&mut header, name);
        header.extend((dims.len() as u32).to_le_bytes());
        for d in dims { header.extend(d.to_le_bytes()); }
        header.extend(0u32.to_le_bytes()); header.extend((data.len() as u64).to_le_bytes());
        for i in 0..dims.iter().product::<u64>() as usize {
            let value = if norm { 0.5 + (i as f32) * 0.13 } else { ((i * 13 + seed * 7) % 17) as f32 * 0.08 - 0.6 };
            data.extend(value.to_le_bytes());
        }
        while data.len() % 32 != 0 { data.push(0); }
    };
    tensor("token_embd.weight", &[4,8], 2, false);
    tensor("output.weight", &[4,8], 3, false);
    tensor("output_norm.weight", &[4], 0, true);
    for layer in 0..4 {
        for (i, (suffix,dims,norm)) in [
            ("attn_norm.weight", &[4u64][..], true), ("post_attention_norm.weight",&[4],true),
            ("ffn_norm.weight",&[4],true), ("post_ffw_norm.weight",&[4],true),
            ("attn_q_norm.weight",&[2],true), ("attn_k_norm.weight",&[2],true),
            ("attn_q.weight",&[4,4],false), ("attn_k.weight",&[4,2],false),
            ("attn_v.weight",&[4,2],false), ("attn_gate.weight",&[4,4],false),
            ("attn_output.weight",&[4,4],false), ("ffn_gate.weight",&[4,4],false),
            ("ffn_up.weight",&[4,4],false), ("ffn_down.weight",&[4,4],false),
        ].into_iter().enumerate() {
            if omit_norm && layer == 3 && suffix == "post_ffw_norm.weight" { continue; }
            tensor(&format!("blk.{layer}.{suffix}"), dims, i + layer * 13, norm);
        }
    }
    let mut bytes = b"GGUF".to_vec(); bytes.extend(3u32.to_le_bytes());
    bytes.extend(nt.to_le_bytes()); bytes.extend(nk.to_le_bytes()); bytes.extend(meta); bytes.extend(header);
    while bytes.len() % 32 != 0 { bytes.push(0); }
    bytes.extend(data); std::fs::write(path, bytes).unwrap();
}

#[test]
fn muse_batch_and_step_agree_and_local_cache_is_bounded() {
    let path = std::env::temp_dir().join(format!("muse-fixture-{}.gguf", std::process::id()));
    write_fixture(&path, false);
    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    assert_eq!(m.cfg.swa, [true,true,true,false]);
    assert_eq!(m.cfg.rope_layer, m.cfg.swa);
    assert_eq!(m.cfg.muse_logits, Some((0.2,2.0)));
    let tokens = [1,2,3,4,5,6,7];
    let mut step = State::new(&m.cfg);
    let expected = tokens.iter().map(|&t| m.step(&mut step,t)).last().unwrap();
    let mut batch = State::new(&m.cfg);
    let actual = m.prefill(&mut batch,&tokens,&mut |_|{});
    assert_eq!(step.pos, tokens.len());
    assert_eq!(batch.pos, tokens.len());
    // Independent scalar reference (f64) of 4 pre/post-norm blocks, local RoPE
    // and global NoPE, GQA, gated attention, SiLU and output softcap.
    let golden = [0.08760092,0.11850902,0.14936041,0.18014049,-0.16756423,-0.13675323,-0.10587688,-0.07494983];
    assert!(expected.iter().zip(golden).all(|(a,b)| (a-b).abs() < 2e-5), "{expected:?}");
    assert!(expected.iter().all(|v| v.is_finite() && v.abs() <= 2.0));
    assert!(expected.iter().zip(&actual).all(|(a,b)| (a-b).abs() < 1e-5), "{expected:?} != {actual:?}");
    for (i, layer) in batch.layers.iter().enumerate() {
        let LayerState::Attn {k,v,..} = layer else { panic!("not attention") };
        let n = if i < 3 { 2 } else { tokens.len() } * 2;
        assert_eq!(k.len(),n); assert_eq!(v.len(),n);
    }
    drop(m); drop(g); std::fs::remove_file(&path).unwrap();
}

#[test]
fn muse_quantized_kv_matches_batch_and_rolls_over() {
    let path = std::env::temp_dir().join(format!("muse-kv-{}.gguf", std::process::id()));
    write_fixture(&path, false);
    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    // Exercise parallel global attention while the local cache keeps rolling over.
    let ids = [1,2,3,4,5,6,7].repeat(19);
    let mut reference = State::new(&m.cfg);
    let expected = m.prefill(&mut reference, &ids, &mut |_|{});
    for (kt, vt, tolerance) in [(CpuKvType::F16, CpuKvType::F16, 0.002), (CpuKvType::Q8, CpuKvType::Q8, 0.01), (CpuKvType::Q4, CpuKvType::Q8, 0.08)] {
        let mut a = State::with_kv(&m.cfg,kt,vt);
        let mut b = State::with_kv(&m.cfg,kt,vt);
        let out = ids.iter().map(|&t| m.step(&mut a,t)).last().unwrap();
        let batch = m.prefill(&mut b,&ids,&mut |_|{});
        assert!(out.iter().zip(&batch).all(|(a,b)| (a-b).abs() < 1e-5));
        assert!(out.iter().zip(&expected).all(|(a,b)| (a-b).abs() < tolerance), "{kt:?}/{vt:?}: {out:?}");
        for (i, l) in a.layers.iter().enumerate() {
            let LayerState::Attn {k,v,..} = l else { panic!("not attention") };
            let rows = if i < 3 { 2 } else { ids.len() };
            assert_eq!(k.storage_bytes(),rows * kt.row_bytes(2));
            assert_eq!(v.storage_bytes(),rows * vt.row_bytes(2));
        }
    }
    drop(m); drop(g); std::fs::remove_file(path).unwrap();
}

#[test]
fn muse_rejects_missing_required_tensor() {
    let path = std::env::temp_dir().join(format!("muse-invalid-{}.gguf", std::process::id()));
    write_fixture(&path,true);
    let g=Gguf::open(&path).unwrap();
    assert!(ModelConfig::from_gguf(&g).unwrap_err().to_string().contains("post_ffw_norm"));
    drop(g); std::fs::remove_file(path).unwrap();
}

/// Optional model metadata/tokenizer/template smoke. No weight data is read.
#[test]
fn muse_official_metadata_and_template() {
    let Some(path) = std::env::var_os("KITT_MUSE_METADATA_GGUF") else { return; };
    let g = Gguf::head(Path::new(&path)).unwrap();
    let c = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(c.n_layer,52);
    assert_eq!(c.n_head_kv,2);
    assert_eq!(c.swa.iter().filter(|&&s|s).count(),39);
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert!(tok.eos_ids().contains(&tok.token_id("<|eot|>").unwrap()));
    assert!(!tok.eos_ids().contains(&tok.token_id("<|eom|>").unwrap()));
    let template = g.get("tokenizer.chat_template").unwrap().as_str().unwrap();
    let t = Template::detect(Some(template));
    assert!(matches!(t,Template::Muse{..}));
    let j = Jinja::new("Muse Glimmer test",template.into(),"<|begin_of_text|>","<|end_of_text|>",true).unwrap();
    let (t, _) = t.with_effort(Some("medium"),Some(true));
    let out = t.prompt(Some(&j), &[Msg::new("user","Olá!")], &[], true,false,true).unwrap();
    assert!(out.contains("Reasoning strength: 32."));
    assert!(out.ends_with("<|start|>assistant"));
    assert!(!tok.encode(&out).unwrap().is_empty());
    let tools = vec![serde_json::from_str(r#"{"type":"function","function":{"name":"search","description":"Search","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}"#).unwrap()];
    let msgs = [
        Msg::new("user","Search."),
        Msg::from_json(&serde_json::from_str(r#"{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"search","arguments":"{\"q\":\"test\"}"}}]}"#).unwrap()).unwrap(),
        Msg::from_json(&serde_json::from_str(r#"{"role":"tool","tool_call_id":"c1","content":"result"}"#).unwrap()).unwrap(),
    ];
    let rendered = t.prompt(Some(&j), &msgs, &tools, true,false,true).unwrap();
    assert!(rendered.contains("<|start|>assistant to=search<|message|>"));
    assert!(rendered.contains("<|start|>tool search<|message|>"));
    assert!(rendered.contains("<atem:parameter name=\"q\">test</atem:parameter>"));
}

#[test]
fn muse_official_companion_headers() {
    if let Some(path)=std::env::var_os("KITT_MUSE_PROJECTOR_HEADER") {
        let g=Gguf::head(Path::new(&path)).unwrap();
        let c=kitt_inference::vision::ClipConfig::from_gguf(&g).unwrap();
        assert_eq!(c.kind,kitt_inference::vision::ProjectorKind::MuseGlimmer15);
        assert_eq!((c.n_layer,c.n_embd,c.projection_dim),(50,1536,6656));
        assert_eq!(g.tensors["mm.0.weight"].dims,[6144,4096]);
        assert_eq!(g.tensors["v.patch_embd.weight.1"].dims,[14,14,3,1536]);
    }
    if let Some(path)=std::env::var_os("KITT_MUSE_DRAFT_HEADER") {
        let g=Gguf::head(Path::new(&path)).unwrap();
        assert_eq!(g.get("dflash.selector_rank").unwrap().as_u64(),Some(256));
        assert_eq!(g.get("dflash.block_size").unwrap().as_u64(),Some(16));
        assert_eq!(g.tensors["selector_successor.weight"].dims,[256,202048]);
        if let Some(target)=std::env::var_os("KITT_MUSE_METADATA_GGUF") {
            let t=Gguf::head(Path::new(&target)).unwrap();
            let a=t.get("tokenizer.ggml.tokens").unwrap().as_arr().unwrap();
            let b=g.get("tokenizer.ggml.tokens").unwrap().as_arr().unwrap();
            assert!(a.len()==b.len()&&a.iter().zip(b).all(|(a,b)|a.as_str()==b.as_str()));
        }
    }
}

#[test]
fn muse_projector_encodes_image_and_temporal_pair() {
    use kitt_inference::vision::{VisionProjector, PreprocessedImage};
    let path=std::env::temp_dir().join(format!("muse-projector-{}.gguf",std::process::id()));
    fn st(b:&mut Vec<u8>,s:&str){b.extend((s.len() as u64).to_le_bytes());b.extend(s.as_bytes());}
    let mut metadata=vec![];let mut nk=0u64;
    let mut kv=|k:&str,t:u32,v:&[u8]|{nk+=1;st(&mut metadata,k);metadata.extend(t.to_le_bytes());metadata.extend(v);};
    for (k,v) in [("general.architecture","clip"),("general.type","mmproj"),("clip.vision.projector_type","muse-glimmer-1.5")]{
        let mut b=vec![];st(&mut b,v);kv(k,8,&b);
    }
    for (k,v) in [("embedding_length",4u32),("attention.head_count",1),("block_count",4),("feed_forward_length",8),("image_size",4),("patch_size",1),("spatial_merge_size",2),("projection_dim",4)]{
        kv(&format!("clip.vision.{k}"),4,&v.to_le_bytes());
    }
    kv("clip.vision.attention.layer_norm_epsilon",6,&1e-5f32.to_le_bytes());
    for k in ["image_mean","image_std"] {
        let mut b=6u32.to_le_bytes().to_vec();b.extend(3u64.to_le_bytes());for _ in 0..3{b.extend(0.5f32.to_le_bytes());}
        kv(&format!("clip.vision.{k}"),9,&b);
    }
    let(mut nt,mut h,mut data)=(0u64,vec![],vec![]);
    let mut tensor=|name:&str,dims:&[u64],seed:usize,ones:bool|{
        nt+=1;st(&mut h,name);h.extend((dims.len() as u32).to_le_bytes());for d in dims{h.extend(d.to_le_bytes());}
        h.extend(0u32.to_le_bytes());h.extend((data.len() as u64).to_le_bytes());
        for j in 0..dims.iter().product::<u64>() as usize {
            let v=if ones{1.0}else{((j*11+seed*7)%19) as f32*0.02-0.18};data.extend(v.to_le_bytes());
        }
        while data.len()%32!=0{data.push(0);}
    };
    tensor("v.patch_embd.weight",&[1,1,3,4],1,false);
    tensor("v.patch_embd.weight.1",&[1,1,3,4],2,false);
    tensor("v.position_embd.weight",&[4,4],3,false);
    for n in ["v.pre_ln","v.post_ln"]{tensor(&format!("{n}.weight"),&[4],0,true);tensor(&format!("{n}.bias"),&[4],4,false);}
    for i in 0..4 {
        for n in ["ln1","ln2"]{tensor(&format!("v.blk.{i}.{n}.weight"),&[4],0,true);tensor(&format!("v.blk.{i}.{n}.bias"),&[4],4,false);}
        for (j,(n,dims)) in [("attn_q",[4,4]),("attn_k",[4,4]),("attn_v",[4,4]),("attn_out",[4,4]),("ffn_up",[4,8]),("ffn_down",[8,4])].into_iter().enumerate(){
            tensor(&format!("v.blk.{i}.{n}.weight"),&dims,i*6+j,false);
            tensor(&format!("v.blk.{i}.{n}.bias"),&[dims[1]],i+j,false);
        }
    }
    for (i,dims) in [[16,8],[8,8],[8,4]].into_iter().enumerate(){tensor(&format!("mm.{i}.weight"),&dims,i,false);}
    let mut bytes=b"GGUF".to_vec();bytes.extend(3u32.to_le_bytes());bytes.extend(nt.to_le_bytes());bytes.extend(nk.to_le_bytes());bytes.extend(metadata);bytes.extend(h);
    while bytes.len()%32!=0{bytes.push(0);}bytes.extend(data);std::fs::write(&path,bytes).unwrap();
    let p=VisionProjector::open(&path).unwrap();
    let a=PreprocessedImage{width:4,height:4,rgb:(0..48).map(|i|i as f32/48.).collect()};
    let b=PreprocessedImage{width:4,height:4,rgb:(0..48).map(|i|1.-i as f32/48.).collect()};
    let image=p.encode(&a).unwrap();let pair=p.encode_pair(&a,&b).unwrap();
    assert_eq!(image.len(),4);assert_eq!(pair.len(),1);
    assert!(image.iter().chain(&pair).all(|r|r.len()==4&&r.iter().all(|x|x.is_finite())));
    assert_ne!(pair,p.encode_pair(&a,&a).unwrap());
    drop(p);std::fs::remove_file(path).unwrap();
}
