//! Physical qualification gate: a partial GGUF must reproduce the same GPU stage's rows.
//! Uses the production exporter and worker binaries, not a second test-only loader.
use kitt_inference::{gguf::Gguf, gpu_model::rpc, identity::Sha256, model::Model};
use std::{
    io::Read,
    net::TcpListener,
    path::Path,
    process::{Child, Command},
    time::{Duration, Instant},
};

struct Worker(Child);
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
struct Artifact(std::path::PathBuf);
impl Drop for Artifact {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn collect(
    model: &Path,
    backend: &str,
    origin: &str,
    sha: Option<&str>,
    embeddings: &[f32],
) -> Vec<f32> {
    let addr = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .to_string();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_kitt-inference"));
    cmd.args(["rpc-worker", "--model"]).arg(model).args([
        "--addr",
        &addr,
        "--layer-range",
        "1:3",
        "--backend",
        backend,
        "--kv",
        "f16",
        "--mtp",
        "0",
        "--threads",
        "1",
    ]);
    if let Some(sha) = sha {
        cmd.args(["--stage-sha256", sha, "--stage-origin", origin]);
    }
    let mut child = Worker(cmd.spawn().unwrap());
    let start = Instant::now();
    let mut remote = loop {
        if let Ok(r) = rpc::Remote::connect(&addr) {
            break r;
        }
        assert!(
            child.0.try_wait().unwrap().is_none(),
            "worker exited before binding"
        );
        assert!(
            start.elapsed() < Duration::from_secs(120),
            "worker did not start"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    let hello = remote.hello().unwrap();
    rpc::check_model(&addr, &hello, origin).unwrap();
    assert_eq!(hello.backend, backend);
    assert!(
        remote
            .load(0..2, 16, 4, 0, "f16/f16", false, false)
            .is_err()
    );
    remote
        .load(1..3, 16, 4, 0, "f16/f16", false, false)
        .unwrap();
    let width = embeddings.len() / 4;
    let mut rows = embeddings.to_vec();
    remote
        .prefill(0, &[1, 2, 3], &mut rows[..3 * width])
        .unwrap();
    remote.step(3, 1, &mut rows[3 * width..]).unwrap();
    assert!(rows.iter().all(|v| v.is_finite()));
    rows
}

#[test]
#[ignore = "requires a real dense Qwen3 GGUF and an explicitly selected GPU backend"]
fn exported_weights_match_full_worker_prefill_and_decode() {
    let full = std::path::PathBuf::from(
        std::env::var_os("KITT_INFERENCE_MODEL").expect("KITT_INFERENCE_MODEL"),
    );
    let backend =
        std::env::var("KITT_INFERENCE_TEST_BACKEND").expect("KITT_INFERENCE_TEST_BACKEND");
    assert!(matches!(backend.as_str(), "cuda" | "hip" | "vulkan"));
    let g = Gguf::open(&full).unwrap();
    let m = Model::load(&g).unwrap();
    assert_eq!(m.cfg.arch, "qwen3");
    let origin = rpc::model_identity(&g);
    let dir = std::env::temp_dir().join(format!("kitt-scoped-gpu-{}.gguf", std::process::id()));
    assert!(!dir.exists());
    let stage = Artifact(dir);
    assert!(
        Command::new(env!("CARGO_BIN_EXE_kitt-inference"))
            .args(["rpc-export", "--model"])
            .arg(&full)
            .args(["--backend", &backend, "--layer-range", "1:3", "--output"])
            .arg(&stage.0)
            .status()
            .unwrap()
            .success()
    );
    let mut file = std::fs::File::open(&stage.0).unwrap();
    assert!(file.metadata().unwrap().len() < full.metadata().unwrap().len());
    let mut h = Sha256::new();
    let mut part = [0; 65536];
    loop {
        let n = file.read(&mut part).unwrap();
        if n == 0 {
            break;
        }
        h.update(&part[..n]);
    }
    let embeddings: Vec<_> = [1, 2, 3, 4].into_iter().flat_map(|t| m.embed(t)).collect();
    let original = collect(&full, &backend, origin, None, &embeddings);
    assert_ne!(
        original, embeddings,
        "fixture must exercise real layer arithmetic"
    );
    let scoped = collect(
        &stage.0,
        &backend,
        origin,
        Some(&h.finish_hex()),
        &embeddings,
    );
    assert_eq!(
        original, scoped,
        "same-device prefill and decode rows must be identical"
    );
}
