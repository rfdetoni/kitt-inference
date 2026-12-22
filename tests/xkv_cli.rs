mod common;
use std::{io::Write, path::{Path, PathBuf}, process::{Command, Stdio}};

struct Fixture(PathBuf);
impl Drop for Fixture { fn drop(&mut self) { let _=std::fs::remove_dir_all(&self.0); } }
fn run(model: &Path, action: &str, input: &[u8], args: &[&str]) -> std::process::Output {
    let mut command=Command::new(env!("CARGO_BIN_EXE_kitt-inference"));
    command.args(["xkv",action]);
    if action != "inspect" {
        command.arg("--model").arg(model).args(["--input","-","--ctx","128","--threads","1"]);
    }
    let mut child=command.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    if let Err(e)=child.stdin.take().unwrap().write_all(input) { assert_eq!(e.kind(),std::io::ErrorKind::BrokenPipe); }
    child.wait_with_output().unwrap()
}
fn doc(out: std::process::Output) -> serde_json::Value {
    assert!(out.status.success(),"{}",String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap()
}
#[test]
fn actual_xkv_cli_cold_cpu_export_decode_verify_identity_and_corruption() {
    let root=std::env::temp_dir().join(format!("kitt-xkv-cli-{}",std::process::id()));
    std::fs::create_dir(&root).unwrap(); let f=Fixture(root);
    let model=f.0.join("tiny.gguf"); common::make_tokenized_qwen3(&model,0);
    let other=f.0.join("other.gguf"); common::make_tokenized_qwen3(&other,5);
    let output=f.0.join("prefix.xkv"); let path=output.to_str().unwrap();
    let input=br#"{"prompt":[1,2,3],"max_tokens":6}"#;
    let exported=doc(run(&model,"export",input,&["--output",path]));
    assert_eq!(exported["prefix_tokens"],3); assert_eq!(exported["backend"],"cpu");
    let inspected=doc(run(&model,"inspect",b"",&["--state",path]));
    assert_eq!(inspected["frames_validated"],true); assert_eq!(inspected["engine_compatibility_verified"],false);
    assert_eq!(inspected["model_identity_present"],true);
    let decoded=doc(run(&model,"decode",input,&["--state",path,"--verify"]));
    assert_eq!(decoded["reference_parity_verified"],true); assert_eq!(decoded["imported_tokens"],3);
    assert_eq!(decoded["token_ids"][0],exported["next_token"]);
    if !decoded["token_ids"].as_array().unwrap().is_empty() && decoded["token_ids"].as_array().unwrap().len()>1 {
        assert_eq!(decoded["reused_tokens"],3);
    }
    let untouched=std::fs::read(&output).unwrap();
    let pipelined=f.0.join("pipelined.xkv");
    let pipelined_path=pipelined.to_str().unwrap();
    doc(run(&model,"export",input,&["--output",pipelined_path,"--pipeline"]));
    assert_eq!(std::fs::read(&pipelined).unwrap(),untouched);
    let verified=doc(run(&model,"decode",input,&["--state",pipelined_path,"--verify"]));
    assert_eq!(verified["token_ids"],decoded["token_ids"]);
    assert!(!run(&model,"export",input,&["--output",path]).status.success());
    assert_eq!(std::fs::read(&output).unwrap(),untouched);
    #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; assert_eq!(std::fs::metadata(&output).unwrap().permissions().mode()&0o077,0); }
    assert!(!run(&other,"decode",input,&["--state",path]).status.success());
    assert!(!run(&model,"decode",br#"{"prompt":[1,3,2],"max_tokens":6}"#,&["--state",path]).status.success());
    assert!(!run(&model,"decode",input,&["--state",path,"--kv","q8"]).status.success());
    let mut damaged=untouched; let midpoint=damaged.len()/2; damaged[midpoint]^=0x40; std::fs::write(&output,damaged).unwrap();
    assert!(!run(&model,"inspect",b"",&["--state",path]).status.success());
    assert!(!run(&model,"decode",input,&["--state",path]).status.success());
}

/// Optional dependency-free Rust build; this separate qualification uses the actual upstream Python reader/writer.
#[test]
#[ignore = "requires the upstream xkv-bridge checkout and Python numpy"]
fn upstream_reader_writer_reframes_real_cpu_state_and_kitt_decodes() {
    let upstream=std::env::var_os("KITT_XKV_UPSTREAM").expect("set KITT_XKV_UPSTREAM to the xkv-bridge directory");
    let root=std::env::temp_dir().join(format!("kitt-xkv-wire-{}",std::process::id()));
    std::fs::create_dir(&root).unwrap(); let f=Fixture(root);
    let model=f.0.join("tiny.gguf"); common::make_tokenized_qwen3(&model,0);
    let state=f.0.join("original.xkv"); let reframed=f.0.join("reframed.xkv");
    let input=br#"{"prompt":[1,2,3],"max_tokens":6}"#;
    doc(run(&model,"export",input,&["--output",state.to_str().unwrap()]));
    let script=r#"
import pathlib, sys
from xkv.wire import read, Writer, collect
sequence = read(pathlib.Path(sys.argv[1]).read_bytes())
assert sequence.tokens.tolist() == [1, 2, 3]
assert sequence.desc.extra['kitt_identity']['model_sha256']
frames = []
w = Writer(collect(frames), sequence.desc)
w.tokens(sequence.tokens)
for i in reversed(range(sequence.desc.n_layer)):
    w.layer(i, sequence.k[i], sequence.v[i], tokens_per_chunk=1)
w.end()
pathlib.Path(sys.argv[2]).write_bytes(b''.join(frames))
"#;
    let python=std::env::var_os("KITT_XKV_PYTHON").unwrap_or_else(|| "python3".into());
    let status=Command::new(python).env("PYTHONPATH",upstream).arg("-c").arg(script).arg(state).arg(&reframed).output().unwrap();
    assert!(status.status.success(),"{}",String::from_utf8_lossy(&status.stderr));
    let decoded=doc(run(&model,"decode",input,&["--state",reframed.to_str().unwrap(),"--verify"]));
    assert_eq!(decoded["reference_parity_verified"],true);
}

/// Explicit qualification on a physical CUDA device: unavailable hardware is a failure.
#[test]
#[ignore = "requires a physical CUDA device"]
fn xkv_cuda_pipeline_exports_identical_state_and_tokens() {
    let root=std::env::temp_dir().join(format!("kitt-xkv-cuda-pipeline-{}",std::process::id()));
    std::fs::create_dir(&root).unwrap(); let f=Fixture(root);
    let model=f.0.join("tiny.gguf"); common::make_tokenized_qwen3(&model,0);
    let serial=f.0.join("serial.xkv"); let stream=f.0.join("pipelined.xkv");
    let input=br#"{"prompt":[1,2,3],"max_tokens":6}"#;
    let a=doc(run(&model,"export",input,&["--gpu","--backend","cuda","--output",serial.to_str().unwrap()]));
    let b=doc(run(&model,"export",input,&["--gpu","--backend","cuda","--output",stream.to_str().unwrap(),"--pipeline"]));
    assert_eq!(a["backend"], "cuda");
    assert_eq!(b["backend"], "cuda");
    assert_eq!(std::fs::read(serial).unwrap(),std::fs::read(&stream).unwrap());
    let result=doc(run(&model,"decode",input,&["--gpu","--backend","cuda","--state",stream.to_str().unwrap(),"--verify"]));
    assert_eq!(result["backend"], "cuda");
    assert_eq!(result["reference_parity_verified"], true);
}
