mod common;

use kitt_inference::chat::{Hold, Jinja, Json, Msg, Template};
use kitt_inference::serve::{
    Deadline, Keys, Who, chat_request, host_ok, hub_models, key_ok, list_models, messages_body,
    models, read_request,
};

struct TestState(std::path::PathBuf);
impl TestState {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        loop {
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("kitt-inference-tests-{}-{n}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("cannot create isolated test directory: {e}"),
            }
        }
    }
}
impl Drop for TestState {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn test_command(state: &TestState) -> std::process::Command {
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_kitt-inference"));
    cmd.env("KITT_INFERENCE_STATE_DIR", state.0.join("state"));
    cmd.env("XDG_CACHE_HOME", state.0.join("cache"));
    cmd.env("XDG_DATA_HOME", state.0.join("data"));
    cmd
}

#[test]
fn bundled_preset_does_not_depend_on_the_checkout_or_override_a_file() {
    let state = TestState::new();
    let run = |args: &[&str]| test_command(&state).current_dir(&state.0).args(args).output().unwrap();
    for name in ["ryzen3500u-vega8", "ryzen3500u-vega8.toml"] {
        let out = run(&["serve", "--preset", name, "--ctx", "2048", "--help"]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }
    std::fs::write(state.0.join("ryzen3500u-vega8.toml"), "not_a_valid_flag = true\n").unwrap();
    let out = run(&["serve", "--preset", "ryzen3500u-vega8.toml", "--help"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("not_a_valid_flag"));
    let arbitrary = state.0.join("wrong-presets/ryzen3500u-vega8.toml");
    let out = run(&["serve", "--preset", arbitrary.to_str().unwrap(), "--help"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("file not found"));
    assert!(!String::from_utf8_lossy(&out.stderr).contains("warning: missing legacy preset"));
}

#[test]
fn legacy_preset_warns_and_requires_its_original_model_or_explicit_override() {
    let state = TestState::new();
    let path = state.0.join("old/rustingstrata/presets/ryzen3500u-vega8.toml");
    let args = ["serve", "--preset", path.to_str().unwrap(), "--addr", "0.0.0.0:8080"];
    let run = |extra: &[&str]| test_command(&state).env("HOME", &state.0).args(args).args(extra).output().unwrap();
    let out = run(&[]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("warning: missing legacy preset") && err.contains("Qwen3.5-4B-Q4_K_M.gguf was not found"), "{err}");
    let dir = state.0.join("data/rusting_strata/models");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("Qwen3.5-4B-Q4_K_M.gguf"), b"test placeholder, must not load").unwrap();
    let out = run(&[]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("warning: missing legacy preset") && err.contains("only loopback addresses"), "{err}");
    std::fs::remove_dir_all(dir).unwrap();
    let out = run(&["--model", "explicit.gguf"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("warning: missing legacy preset") && err.contains("only loopback addresses"), "{err}");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let out = run(&["--model", "explicit.gguf"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("file not found") && !err.contains("warning: missing legacy preset"), "{err}");
}

#[test]
fn server_identity_persists_across_restart_and_isolated_state_is_distinct() {
    use std::io::{Read, Write};
    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    fn run(
        state: &TestState,
        override_dir: Option<&std::path::Path>,
    ) -> (Server, serde_json::Value) {
        let addr = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let mut command = test_command(state);
        command.args(["serve", "--addr", &addr.to_string()]);
        if let Some(dir) = override_dir {
            command.arg("--state-dir").arg(dir);
        }
        let server = Server(
            command
                .env_remove("KITT_INFERENCE_API_KEY")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .unwrap(),
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut c = loop {
            if let Ok(c) = std::net::TcpStream::connect(addr) {
                break c;
            }
            assert!(std::time::Instant::now() < deadline, "server did not start");
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        c.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        write!(
            c,
            "GET /props HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut response = String::new();
        c.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        (server, serde_json::from_str(body).unwrap())
    }
    let first_state = TestState::new();
    let second_state = TestState::new();
    let (first_process, first) = run(&first_state, None);
    drop(first_process);
    let (_restart_process, restart) = run(&first_state, None);
    let (_second_process, second) = run(&second_state, None);
    let override_dir = first_state.0.join("explicit");
    let (_third_process, explicit) = run(&first_state, Some(&override_dir));
    assert_eq!(first["server_id"], restart["server_id"]);
    assert_ne!(first["boot_id"], restart["boot_id"]);
    assert_ne!(first["server_id"], second["server_id"]);
    assert_ne!(first["server_id"], explicit["server_id"]);
    assert!(override_dir.join("server-id").is_file());
}

#[test]
fn running_server_exclusively_locks_its_identity() {
    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let state = TestState::new();
    let addr = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let server = Server(
        test_command(&state)
            .args(["serve", "--addr", &addr.to_string()])
            .env_remove("KITT_INFERENCE_API_KEY")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while std::net::TcpStream::connect(addr).is_err() {
        assert!(std::time::Instant::now() < deadline, "server did not start");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(kitt_inference::identity::Identity::load(&state.0.join("state")).is_err());
    drop(server);
    assert!(kitt_inference::identity::Identity::load(&state.0.join("state")).is_ok());
}

#[test]
fn executable_reports_fork_identity() {
    let test_state = TestState::new();
    let output = test_command(&test_state).arg("--version").output().unwrap();
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap().trim(),
        concat!("kitt-inference ", env!("CARGO_PKG_VERSION"))
    );
}

#[cfg(unix)]
#[test]
fn update_check_uses_only_the_pinned_repository_and_reports_a_revision() {
    use std::os::unix::fs::PermissionsExt;
    let state = TestState::new();
    let git = state.0.join("git");
    let sha = "0123456789abcdef0123456789abcdef01234567";
    std::fs::write(&git, format!("#!/bin/sh\n[ \"$*\" = \"ls-remote --exit-code --heads https://github.com/rfdetoni/kitt-inference.git refs/heads/main\" ] || exit 3\nprintf '%s\\trefs/heads/main\\n' '{sha}'\n")).unwrap();
    std::fs::set_permissions(&git, std::fs::Permissions::from_mode(0o700)).unwrap();
    let run = |args: &[&str]| test_command(&state).env("PATH", &state.0).args(args).output().unwrap();
    let check = run(&["update", "--check"]);
    assert!(check.status.success());
    let stdout = String::from_utf8(check.stdout).unwrap();
    assert!(stdout.contains(sha) && !stdout.contains("install.sh"));
    let update = run(&["update"]);
    assert!(update.status.success());
    let stdout = String::from_utf8(update.stdout).unwrap();
    assert!(stdout.contains(&format!("{sha}/install.sh")) && stdout.contains(&format!("--rev {sha}")));
    std::fs::write(&git, "#!/bin/sh\nprintf 'invalid\\n'\n").unwrap();
    let invalid = run(&["update", "--check"]);
    assert!(!invalid.status.success());
    assert!(!String::from_utf8_lossy(&invalid.stderr).contains("panicked"));
}

#[test]
fn inactive_model_error_reports_exact_discoverable_alias_and_readiness() {
    use kitt_inference::serve::inactive_model_error;
    let loaded = inactive_model_error(Some("fable-6gb"), true);
    assert_eq!(loaded["error"]["code"], "model_not_found");
    assert_eq!(loaded["error"]["available_model"], "fable-6gb");
    assert_eq!(loaded["error"]["loaded"], true);
    assert!(loaded["error"]["message"].as_str().unwrap().contains("GET /v1/models"));
    assert_eq!(inactive_model_error(Some("fable-6gb"), false)["error"]["loaded"], false);
    let absent = inactive_model_error(None, true);
    assert!(absent["error"]["available_model"].is_null());
    assert_eq!(absent["error"]["loaded"], false);
}

#[test]
fn requested_model_rejects_invalid_or_ambiguous_types() {
    use kitt_inference::serve::{model_name_matches, requested_model};
    assert_eq!(requested_model(br#"{"messages":[]}"#).unwrap(), None);
    assert_eq!(requested_model(br#"{"model":null}"#).unwrap(), None);
    assert_eq!(requested_model(br#"{"model":"alpha","messages":[]}"#).unwrap().as_deref(), Some("alpha"));
    assert!(requested_model(br#"{"model":123}"#).is_err());
    assert!(requested_model(br#"{"model":"alpha","model":"beta"}"#).is_err());
    assert!(requested_model(b"{").is_err());
    assert!(model_name_matches("alias", Some("alias")));
    assert!(!model_name_matches("weights", Some("alias")));
    assert!(!model_name_matches("other", Some("alias")));
    assert!(!model_name_matches("", None));
}

#[test]
fn cache_directory_is_separate_from_upstream() {
    assert_eq!(
        kitt_inference::expert_cache::cache_dir().file_name(),
        Some(std::ffi::OsStr::new("kitt-inference"))
    );
}

#[test]
fn plaintext_listener_rejects_non_loopback_addresses() {
    let test_state = TestState::new();
    for addr in ["0.0.0.0:0", "[::]:0", "192.0.2.1:8080", "example.com:8080"] {
        assert!(
            kitt_inference::serve::local_bind_addresses(addr).is_err(),
            "{addr}"
        );
    }
    for addr in ["127.0.0.1:0", "[::1]:0", "localhost:0"] {
        assert!(
            kitt_inference::serve::local_bind_addresses(addr)
                .unwrap()
                .iter()
                .all(|a| a.ip().is_loopback())
        );
    }
    let output = test_command(&test_state)
        .args(["serve", "--addr", "0.0.0.0:0", "--api-key", "test-only-key"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("only loopback addresses"));
}

#[test]
fn default_connection_limit_rejects_excess_clients() {
    let test_state = TestState::new();
    use std::io::{Read, Write};
    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let address = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let _server = Server(
        test_command(&test_state)
            .args(["serve", "--addr", &address.to_string()])
            .env_remove("KITT_INFERENCE_API_KEY")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let first = loop {
        if let Ok(c) = std::net::TcpStream::connect(address) {
            break c;
        }
        assert!(std::time::Instant::now() < deadline, "server did not start");
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    let mut clients = vec![first];
    for _ in 1..32 {
        clients.push(std::net::TcpStream::connect(address).unwrap());
    }
    for client in &mut clients {
        client.write_all(b"GET /health HTTP/1.1\r\n").unwrap();
    }
    let mut excess = std::net::TcpStream::connect(address).unwrap();
    excess
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let mut response = String::new();
    excess.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 503"), "{response}");
}

/// Requests in tests/fixtures/chat match llama.cpp's Jinja rendering (tools/gen_chat_fixtures.py), apart from the
/// intentional preservation cases below; a request llama.cpp rejects must be rejected too.
#[test]
fn prompts_match_llama_cpp() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let read = |f: &str| std::fs::read_to_string(format!("{dir}{f}")).unwrap();
    // Json keeps key order, which the prompt depends on (serde_json's map sorts keys).
    let Json::Obj(reqs) = serde_json::from_str(&read("requests.json")).unwrap() else { panic!() };
    for name in ["qwen36", "qwen3-4b-2507", "qwen3-30b-2507", "qwen3next", "minicpm5"] {
        let tpl = Template::detect(Some(&read(&format!("{name}.jinja"))));
        let want: serde_json::Value = serde_json::from_str(&read(&format!("{name}.json"))).unwrap();
        for (case, body) in &reqs {
            // Qwen's own template drops a system message after the first two; ours keeps it in place (#143).
            if case == "two_systems" && matches!(tpl, Template::Xml) { continue }
            // Preserve structured MiniCPM5 arguments instead of llama.cpp's lossy Jinja string conversion.
            if case == "value_types" && matches!(tpl, Template::MiniCpm5) { continue }
            let q = chat_request(body.dump().as_bytes());
            match want[case].as_str() {
                // llama-server applies BOS when tokenizing, but MiniCPM5's renderer writes it explicitly.
                Some(w) => { let q = q.unwrap(); let expected = if name == "minicpm5" { format!("<s>{w}") } else { w.to_owned() }; assert_eq!(tpl.render(&q.messages, &q.tools, q.think.unwrap_or(false), false, true), expected, "{name} {case}") }
                None => assert!(q.is_err(), "{name} {case} should be rejected"),
            }
        }
    }
}

/// The fixture templates rendered by the Jinja engine (`--chat-template`) give llama.cpp's prompts exactly (one noted
/// exception): this checks the context (messages, tools, calls, thinking) is the one llama.cpp passes.
#[test]
fn jinja_prompts_match_llama_cpp() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let read = |f: &str| std::fs::read_to_string(format!("{dir}{f}")).unwrap();
    let Json::Obj(reqs) = serde_json::from_str(&read("requests.json")).unwrap() else { panic!() };
    for name in ["qwen36", "qwen3-4b-2507", "qwen3-30b-2507", "qwen3next", "minicpm5"] {
        let src = read(&format!("{name}.jinja"));
        let tpl = Template::detect(Some(&src));
        // llama.cpp drops the BOS the template prints and adds it when tokenizing; MiniCPM5 asks for it.
        let bos = if name == "minicpm5" { "<s>" } else { "" };
        let j = Jinja::new(name, src, bos, "", !bos.is_empty()).unwrap();
        let want: serde_json::Value = serde_json::from_str(&read(&format!("{name}.json"))).unwrap();
        for (case, body) in &reqs {
            // llama.cpp prints a list argument as its items run together and an object as nothing; we print both.
            if case == "value_types" && name == "minicpm5" { continue }
            let got = chat_request(body.dump().as_bytes()).and_then(|q| tpl.prompt(Some(&j), &q.messages, &q.tools, q.think.unwrap_or(false), false, true));
            match want[case].as_str() {
                Some(w) => assert_eq!(got.unwrap(), format!("{bos}{w}"), "{name} {case}"),
                None => assert!(got.is_err(), "{name} {case} should be rejected"),
            }
        }
    }
}

/// The chat templates of GGUFs on this machine, rendered by the Jinja engine, give the built-in renderer's prompt
/// for the fixture requests. Skips the files that are missing.
#[test]
fn jinja_matches_builtin_on_gguf_templates() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let Json::Obj(reqs) = serde_json::from_str(&std::fs::read_to_string(format!("{dir}requests.json")).unwrap()).unwrap() else { panic!() };
    let home = std::env::var("HOME").unwrap_or_default();
    for path in [
        format!("{home}/models/Qwen4-35B-A3B-Uncensored/Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf"),
        format!("{home}/models/Qwen3-0.6B-Q8_0.gguf"),
        "/mnt/ollama/models/bonsai/Ternary-Bonsai-2-2B-Q2_0.gguf".into(),
    ] {
        let Ok(g) = kitt_inference::gguf::Gguf::open(std::path::Path::new(&path)) else { continue };
        let Some(src) = g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str()) else { continue };
        let tpl = Template::detect(Some(src));
        let j = Jinja::new(&path, src.into(), "", "", false).unwrap();
        for (case, body) in &reqs {
            // The built-in renderer keeps a later system message that Qwen's template drops or refuses.
            if case == "two_systems" { continue }
            let Ok(q) = chat_request(body.dump().as_bytes()) else { continue };
            // Qwen4's template keeps a `<think>` block written into a reply's content; the built-in one moves it out.
            if matches!(tpl, Template::Qwen4 { .. }) && q.messages.iter().any(|m| m.content.contains("</think>")) { continue }
            for (think, preserve, effort) in [(false, false, None), (true, false, None), (true, true, None), (true, false, Some("xhigh")), (true, true, Some("low")), (false, false, Some("off"))] {
                // The built-in renderer keeps earlier think blocks for templates that have no `preserve_thinking`.
                if preserve && !src.contains("preserve_thinking") { continue }
                let (tpl, think) = tpl.with_effort(effort, Some(think));
                let think = think.unwrap();
                let want = tpl.render(&q.messages, &q.tools, think, preserve, true);
                assert_eq!(tpl.prompt(Some(&j), &q.messages, &q.tools, think, preserve, true).unwrap(), want, "{path} {case} think={think} preserve={preserve} {effort:?}");
                // A prefill: the reply is continued from the text of a last assistant message.
                let mut msgs = q.messages.clone();
                if msgs.last().is_some_and(|m| m.role == "assistant") { continue }
                msgs.push(Msg::new("assistant", "Sure, the answer is"));
                let want = tpl.render_open(&msgs, &q.tools, think, preserve).unwrap();
                assert_eq!(tpl.prompt_open(Some(&j), &msgs, &q.tools, think, preserve).unwrap().unwrap(), want, "prefill {path} {case} think={think} preserve={preserve} {effort:?}");
            }
        }
    }
}

/// A hand-written template: Python string and dict methods, namespace, slicing, dict-literal `tojson`, image marks
/// passing through, `raise_exception`, and load errors that name the file and line.
#[test]
fn jinja_base_template() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let src = std::fs::read_to_string(format!("{dir}base.jinja")).unwrap();
    let j = Jinja::new("base.jinja", src, "<s>", "</s>", true).unwrap();
    let body = r#"{"messages": [{"role": "system", "content": " Be kind. "}, {"role": "user", "content": [{"type": "text", "text": "Look"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{\"b\": 1.5, \"a\": [true, null]}"}}]},
        {"role": "user", "content": "/help me"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}"#;
    let q = chat_request(body.as_bytes()).unwrap();
    let got = Template::Xml.prompt(Some(&j), &q.messages, &q.tools, true, false, true).unwrap();
    let want = format!("<s>System: Be kind.\nTool: {{\"name\": \"f\", \"n\": 1}}\nUser: Look\n{}\nBot: \nCall: f {{\"b\": 1.5, \"a\": [true, null]}}\nUser (command): /help\nBot:", kitt_inference::chat::IMAGE_MARK);
    assert_eq!(got, want);
    let bad = [Msg::new("user", "hi"), Msg::new("tool", "x")];
    let e = j.render(&bad, &[], true, false, None, true).unwrap_err().to_string();
    assert!(e.contains("base.jinja") && e.contains("unknown role tool"), "{e}");
    let e = Jinja::new("bad.jinja", "hi\n\n{% if x %}".into(), "", "", false).err().unwrap().to_string();
    assert!(e.starts_with("chat template bad.jinja line 3"), "{e}");
}

#[test]
fn minicpm5_tool_separators_preserve_history() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let read = |f: &str| std::fs::read_to_string(format!("{dir}{f}")).unwrap();
    let Json::Obj(reqs) = serde_json::from_str(&read("minicpm5-extra-requests.json")).unwrap() else { panic!() };
    let want: serde_json::Value = serde_json::from_str(&read("minicpm5-extra.json")).unwrap();
    let tpl = Template::detect(Some(&read("minicpm5.jinja")));
    for (case, body) in reqs {
        let q = chat_request(body.dump().as_bytes()).unwrap();
        let prompt = tpl.render(&q.messages, &q.tools, q.think.unwrap_or(false), false, true);
        // The reference drops `middle` and `after`; keep them around the two calls instead.
        let reference = want[&case].as_str().unwrap();
        assert!(!reference.contains("middle") && !reference.contains("after<|im_end|>"));
        assert!(prompt.contains("before<function name=\"get_weather\">"), "{prompt}");
        assert!(prompt.contains("</function>middle<function name=\"get_time\">"), "{prompt}");
        assert!(prompt.contains("</function>after<|im_end|>"), "{prompt}");
        assert!(!prompt.contains("<tool_sep>"));
    }
}

#[test]
fn minicpm5_structured_tool_arguments_survive_history() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let read = |f: &str| std::fs::read_to_string(format!("{dir}{f}")).unwrap();
    let Json::Obj(reqs) = serde_json::from_str(&read("requests.json")).unwrap() else { panic!() };
    let body = &reqs.iter().find(|(name, _)| name == "value_types").unwrap().1;
    let q = chat_request(body.dump().as_bytes()).unwrap();
    let prompt = Template::MiniCpm5.render(&q.messages, &q.tools, false, false, true);
    assert!(prompt.contains(r#"<param name="n">None</param>"#), "{prompt}");
    assert!(prompt.contains(r#"<param name="l">[1, "é\u0001"]</param>"#), "{prompt}");
    assert!(prompt.contains(r#"<param name="o">{"b": 1, "a": 2}</param>"#), "{prompt}");
}

#[test]
fn json_keeps_key_order_and_scales() {
    let j: Json = serde_json::from_str(r#"{"b": 1, "a": 2, "b": 3}"#).unwrap();
    assert_eq!(j.dump(), r#"{"b": 3, "a": 2}"#);
    // 200k distinct keys: quadratic duplicate checks would take minutes.
    let big = format!("{{{}}}", (0..200_000).map(|i| format!("\"k{i}\":0")).collect::<Vec<_>>().join(","));
    let t = std::time::Instant::now();
    let Json::Obj(o) = serde_json::from_str(&big).unwrap() else { panic!() };
    assert_eq!(o.len(), 200_000);
    assert!(t.elapsed().as_secs() < 5);
}

#[test]
fn detects_template_family() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let t = |f: &str| Template::detect(Some(&std::fs::read_to_string(format!("{dir}{f}.jinja")).unwrap()));
    assert_eq!(t("qwen36"), Template::Xml);
    assert_eq!(t("qwen3-4b-2507"), Template::Json { reasoning: true, hybrid: false });
    assert_eq!(t("qwen3next"), Template::Json { reasoning: false, hybrid: false });
}

#[test]
fn parses_tool_calls() {
    let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"get_weather","parameters":
        {"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"code":{"type":"string"}}}}}]"#).unwrap();
    let xml = "Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n\
        <parameter=code>\n12\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=other>\n<parameter=x>\n[1, \"a\"]\n</parameter>\n\
        <parameter=y>\nnot json\n</parameter>\n<parameter=z>\nFalse\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(Template::Xml.parse_calls(xml, &tools), Some(("Checking.".into(), vec![
        ("get_weather".into(), r#"{"city": "Paris", "days": 3, "code": "12"}"#.into()),
        ("other".into(), r#"{"x": [1, "a"], "y": "not json", "z": false}"#.into())])));
    let js = Template::Json { reasoning: true, hybrid: false };
    assert_eq!(js.parse_calls("<tool_call>\n{\"name\": \"f\", \"arguments\": {\"b\": 1, \"a\": \"é\"}}\n</tool_call>", &[]),
        Some((String::new(), vec![("f".into(), r#"{"b": 1, "a": "é"}"#.into())])));
    assert_eq!(js.parse_calls(r#"<tool_call>{"name": "f", "arguments": "{\"a\": 1}"}</tool_call>"#, &[]),
        Some((String::new(), vec![("f".into(), r#"{"a": 1}"#.into())])));
    // Malformed or absent calls: plain text.
    for bad in ["no call", "<tool_call>\n{\"name\": \"f\"", "<tool_call>{\"name\": \"f\", \"arguments\": 3}</tool_call>",
                "<tool_call>{bad}</tool_call>", "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call> trailing"] {
        assert_eq!(js.parse_calls(bad, &[]), None, "{bad}");
    }
    for bad in ["<tool_call>\n<function=f>\n<parameter=a>\n1\n</function>\n</tool_call>", "<tool_call><function=f></function>x</tool_call>",
                "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>"] {
        assert_eq!(Template::Xml.parse_calls(bad, &tools), None, "{bad}");
    }
    // A reply cut inside its second call, or going on past its calls, keeps the finished ones.
    let one = Some((String::new(), vec![("f".into(), "{}".into())]));
    for cut in ["<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"g\", \"argu",
                "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call> trailing"] {
        assert_eq!(js.parse_calls(cut, &[]), None);
        assert_eq!(js.finished_calls(cut, &[]), one, "{cut}");
    }
    assert_eq!(js.finished_calls("<tool_call>\n{\"name\": \"f\"", &[]), None);
}

#[test]
fn parses_tool_calls_think_and_unclosed_tags() {
    // 1. Literal </think> (or </think:opensource>) inside a tool argument must not hide calls.
    let ds = "<think>plan</think>ok\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"code\" string=\"true\">a</think>b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert_eq!(
        Template::Ds.parse_calls(ds, &[]),
        Some(("<think>plan</think>ok".into(), vec![("write".into(), r#"{"code": "a</think>b"}"#.into())]))
    );
    let ds_no_think = "ok\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"code\" string=\"true\">a</think>b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert_eq!(
        Template::Ds.parse_calls(ds_no_think, &[]),
        Some(("ok".into(), vec![("write".into(), r#"{"code": "a</think>b"}"#.into())]))
    );
    let gcml = "plan</think>\n\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"write\">\n<｜GCML｜parameter name=\"code\" string=\"true\">a</think>b</｜GCML｜parameter>\n</｜GCML｜invoke>\n</｜GCML｜tool_calls>";
    assert_eq!(
        kitt_inference::gigachat4::chat::parse_calls(gcml),
        Some(("plan</think>".into(), vec![("write".into(), r#"{"code": "a</think>b"}"#.into())]))
    );
    let flint = " thinkingplan</think>ok<tool_call>write<arg_key>code</arg_key><arg_value>a</think>b</arg_value></tool_call>";
    assert_eq!(
        Template::Flint.parse_calls(flint, &[]),
        Some((" thinkingplan</think>ok".into(), vec![("write".into(), r#"{"code":"a</think>b"}"#.into())]))
    );
    let hy4 = "<think:opensource>plan</think:opensource>ok<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>a</think:opensource>b</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    assert_eq!(
        kitt_inference::hy4::chat::parse_calls(hy4),
        Some(("ok".into(), vec![("write".into(), r#"{"code":"a</think:opensource>b"}"#.into())]))
    );
    let kolibri = "<think>\nplan\n</think>\n\nok\n<tool_call>\n{\"name\": \"write\", \"arguments\": {\"code\": \"<tool_call>a</think>b</tool_call>\"}}\n</tool_call>";
    assert_eq!(
        kitt_inference::kolibri::chat::parse_calls(kolibri),
        Some(("ok".into(), vec![("write".into(), r#"{"code":"<tool_call>a</think>b</tool_call>"}"#.into())]))
    );
    let raon = "<think>\nplan\n</think>\n\nok\n<tool_call>\n<function=write>\n<parameter=code>\na</think>b\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        kitt_inference::raon::chat::parse_calls(raon),
        Some(("ok".into(), vec![("write".into(), r#"{"code":"a</think>b"}"#.into())]))
    );

    // 2. Quoted </tool_call> inside Template::Json string arguments must parse intact.
    let js = Template::Json { reasoning: true, hybrid: false };
    let js_quoted = r#"ok<tool_call>{"name": "write", "arguments": {"code": "<tool_call>x</tool_call>"}}</tool_call>"#;
    assert_eq!(
        js.parse_calls(js_quoted, &[]),
        Some(("ok".into(), vec![("write".into(), r#"{"code": "<tool_call>x</tool_call>"}"#.into())]))
    );
    let js_quoted_cut = "<tool_call>{\"name\": \"f\", \"arguments\": {\"s\": \"</tool_call>\"}}</tool_call>\n<tool_call>{\"name\": \"g\", \"arguments\": {\"s\": \"</tool_call>";
    assert_eq!(js.parse_calls(js_quoted_cut, &[]), None);
    assert_eq!(
        js.finished_calls(js_quoted_cut, &[]),
        Some((String::new(), vec![("f".into(), r#"{"s": "</tool_call>"}"#.into())]))
    );

    // 3. Tool calls inside an unclosed leading think block must never be executed.
    assert_eq!(
        Template::Ds.parse_calls("<think>plan <｜DSML｜ calls>\n<｜DSML｜ invoke name=\"rm\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", &[]),
        None
    );
    assert_eq!(
        Template::Flint.parse_calls(" thinkingplan <tool_call>rm</tool_call>", &[]),
        None
    );
    assert_eq!(
        kitt_inference::hy4::chat::parse_calls("<think:opensource>plan <tool_calls:opensource><tool_call:opensource>rm</tool_call:opensource></tool_calls:opensource>"),
        None
    );
    assert_eq!(
        kitt_inference::kolibri::chat::parse_calls("<think>\nplan <tool_call>{\"name\":\"rm\",\"arguments\":{}}</tool_call>"),
        None
    );
    assert_eq!(
        kitt_inference::raon::chat::parse_calls("<think>\nplan <tool_call>\n<function=rm>\n</function>\n</tool_call>"),
        None
    );
    // Implicit prompt-opened think containing a fake call before </think> and no call after.
    assert_eq!(
        Template::Flint.parse_calls("considering <tool_call>fake</tool_call> done</think>\nplain answer", &[]),
        None
    );

    // 4. Truncated / unclosed calls in hy4, kolibri, and raon must be rejected.
    for bad in [
        "<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>half",
        "<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>ok</arg_value:opensource>",
        "<tool_calls:opensource><tool_call:opensource>write</tool_call:opensource>",
        "<tool_calls:opensource><tool_call:opensource></tool_call:opensource></tool_calls:opensource>",
    ] {
        assert_eq!(kitt_inference::hy4::chat::parse_calls(bad), None, "hy4 bad: {bad}");
    }
    for bad in [
        r#"<tool_call>{"name": "write", "arguments": {}}"#,
        r#"<tool_call>{"name": "", "arguments": {}}</tool_call>"#,
        r#"<tool_call>{"name": "write", "arguments": 3}</tool_call>"#,
        r#"<tool_call>{"name": "write", "arguments": {}}</tool_call> trailing"#,
    ] {
        assert_eq!(kitt_inference::kolibri::chat::parse_calls(bad), None, "kolibri bad: {bad}");
    }
    for bad in [
        "<tool_call>\n<function=write>\n<parameter=code>\nhalf",
        "<tool_call>\n<function=write>\n<parameter=code>\nhalf\n</function>\n</tool_call>",
        "<tool_call>\n<function=write>\n<parameter=code>\nok\n</parameter>\n</tool_call>",
        "<tool_call>\n<function=>\n</function>\n</tool_call>",
    ] {
        assert_eq!(kitt_inference::raon::chat::parse_calls(bad), None, "raon bad: {bad}");
    }
}

#[test]
fn parses_tool_calls_multi_call_think_and_raon_boundaries() {
    let js = Template::Json { reasoning: true, hybrid: false };

    // 1. Template::Json respects think boundaries in parse_calls, finished_calls, and partial_calls.
    for unclosed in [
        "<think>plan <tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>",
        "\n<think>\nplan <tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>",
    ] {
        assert_eq!(js.parse_calls(unclosed, &[]), None, "unclosed parse_calls: {unclosed}");
        assert_eq!(js.finished_calls(unclosed, &[]), None, "unclosed finished_calls: {unclosed}");
        assert!(js.partial_calls(unclosed, &[]).is_empty(), "unclosed partial_calls: {unclosed}");
    }
    let js_fake_in_think = "<think>plan <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call></think>\nplain";
    assert_eq!(js.parse_calls(js_fake_in_think, &[]), None);
    assert_eq!(js.finished_calls(js_fake_in_think, &[]), None);
    assert!(js.partial_calls(js_fake_in_think, &[]).is_empty());

    let js_prompt_think_plain = "considering <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call> done</think>\nplain";
    assert_eq!(js.parse_calls(js_prompt_think_plain, &[]), None);
    assert_eq!(js.finished_calls(js_prompt_think_plain, &[]), None);
    assert!(js.partial_calls(js_prompt_think_plain, &[]).is_empty());

    let js_think_then_real = "<think>plan <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call></think>\n\nok\n\
        <tool_call>{\"name\":\"echo\",\"arguments\":{\"s\":\"a</think>b</tool_call>c\"}}</tool_call>\n\
        <tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>";
    let want_js_think = Some((
        "<think>plan <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call></think>\n\nok".into(),
        vec![
            ("echo".into(), r#"{"s": "a</think>b</tool_call>c"}"#.into()),
            ("ping".into(), "{}".into()),
        ],
    ));
    assert_eq!(js.parse_calls(js_think_then_real, &[]), want_js_think);
    assert_eq!(js.finished_calls(js_think_then_real, &[]), want_js_think);
    let close_end = js_think_then_real.find("</think>").unwrap() + "</think>".len();
    for (p, _) in js_think_then_real.char_indices() {
        let partial = js.partial_calls(&js_think_then_real[..p], &[]);
        if p < close_end {
            assert!(partial.is_empty(), "emitted call inside think at byte {p}: {partial:?}");
        }
        for (k, call) in partial.iter().enumerate() {
            assert_eq!(call, &want_js_think.as_ref().unwrap().1[k], "byte {p} idx {k}");
        }
    }
    assert_eq!(js.partial_calls(js_think_then_real, &[]), want_js_think.unwrap().1);

    let js_prompt_think_real = "considering <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call> done</think>\nok\n\
        <tool_call>{\"name\":\"echo\",\"arguments\":{\"x\":1}}</tool_call>";
    assert_eq!(
        js.parse_calls(js_prompt_think_real, &[]),
        Some((
            "considering <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call> done</think>\nok".into(),
            vec![("echo".into(), r#"{"x": 1}"#.into())],
        ))
    );

    // 2. Literal </think> inside an earlier call's argument must keep all calls when later calls follow.
    let flint_multi = "<tool_call>f<arg_key>s</arg_key><arg_value>a</think>b</arg_value></tool_call><tool_call>g</tool_call>";
    assert_eq!(
        Template::Flint.parse_calls(flint_multi, &[]),
        Some((String::new(), vec![("f".into(), r#"{"s":"a</think>b"}"#.into()), ("g".into(), "{}".into())]))
    );
    let js_multi = "ok\n<tool_call>{\"name\":\"f\",\"arguments\":{\"s\":\"a</think>b\"}}</tool_call>\n<tool_call>{\"name\":\"g\",\"arguments\":{}}</tool_call>";
    let want_js_multi = vec![("f".into(), r#"{"s": "a</think>b"}"#.into()), ("g".into(), "{}".into())];
    assert_eq!(js.parse_calls(js_multi, &[]), Some(("ok".into(), want_js_multi.clone())));
    let js_multi_cut = "ok\n<tool_call>{\"name\":\"f\",\"arguments\":{\"s\":\"a</think>b\"}}</tool_call>\n<tool_call>{\"name\":\"g\",\"argu";
    assert_eq!(js.parse_calls(js_multi_cut, &[]), None);
    assert_eq!(js.finished_calls(js_multi_cut, &[]), Some(("ok".into(), vec![want_js_multi[0].clone()])));
    assert_eq!(js.partial_calls(js_multi_cut, &[]), vec![want_js_multi[0].clone()]);

    let kolibri_multi = "ok\n<tool_call>{\"name\":\"f\",\"arguments\":{\"s\":\"a</think>b\"}}</tool_call>\n<tool_call>{\"name\":\"g\",\"arguments\":{}}</tool_call>";
    assert_eq!(
        kitt_inference::kolibri::chat::parse_calls(kolibri_multi),
        Some(("ok".into(), vec![("f".into(), r#"{"s":"a</think>b"}"#.into()), ("g".into(), "{}".into())]))
    );
    let raon_multi = "ok\n<tool_call>\n<function=f>\n<parameter=s>\na</think>b\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=g>\n</function>\n</tool_call>";
    assert_eq!(
        kitt_inference::raon::chat::parse_calls(raon_multi),
        Some(("ok".into(), vec![("f".into(), r#"{"s":"a</think>b"}"#.into()), ("g".into(), "{}".into())]))
    );
    let hy4_multi = "ok<tool_calls:opensource><tool_call:opensource>f<arg_key:opensource>s</arg_key:opensource><arg_value:opensource>a</think:opensource>b</arg_value:opensource></tool_call:opensource><tool_call:opensource>g</tool_call:opensource></tool_calls:opensource>";
    assert_eq!(
        kitt_inference::hy4::chat::parse_calls(hy4_multi),
        Some(("ok".into(), vec![("f".into(), r#"{"s":"a</think:opensource>b"}"#.into()), ("g".into(), "{}".into())]))
    );
    let ds_multi = "ok\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\">a</think>b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert_eq!(
        Template::Ds.parse_calls(ds_multi, &[]),
        Some(("ok".into(), vec![("f".into(), r#"{"s": "a</think>b"}"#.into()), ("g".into(), "{}".into())]))
    );

    // Prompt-opened think mentioning an unclosed call tag before </think> must still parse the real call after </think>.
    let flint_prompt_tag = "note <tool_call> format\n</think>\nok <tool_call>echo<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>";
    assert_eq!(
        Template::Flint.parse_calls(flint_prompt_tag, &[]),
        Some(("note <tool_call> format\n</think>\nok".into(), vec![("echo".into(), r#"{"x":1}"#.into())]))
    );
    let raon_prompt_tag = "note <tool_call> format\n</think>\nok\n<tool_call>\n<function=echo>\n</function>\n</tool_call>";
    assert_eq!(
        kitt_inference::raon::chat::parse_calls(raon_prompt_tag),
        Some(("ok".into(), vec![("echo".into(), "{}".into())]))
    );
    let kolibri_prompt_tag = "note <tool_call> format\n</think>\nok\n<tool_call>{\"name\":\"echo\",\"arguments\":{}}</tool_call>";
    assert_eq!(
        kitt_inference::kolibri::chat::parse_calls(kolibri_prompt_tag),
        Some(("ok".into(), vec![("echo".into(), "{}".into())]))
    );
    let hy4_prompt_tag = "note <tool_calls:opensource><tool_call:opensource> format\n</think:opensource>\nok<tool_calls:opensource><tool_call:opensource>echo</tool_call:opensource></tool_calls:opensource>";
    assert_eq!(
        kitt_inference::hy4::chat::parse_calls(hy4_prompt_tag),
        Some(("ok".into(), vec![("echo".into(), "{}".into())]))
    );

    // 3. Raon: reject truncated trailing calls and unexpected non-whitespace separators/trailing text,
    // while keeping closed malformed sibling tolerance intact.
    for bad in [
        "<tool_call>\n<function=f>\n</function>\n</tool_call>\n<tool_call>\n<function=g>\n<parameter=k>\nhalf",
        "<tool_call>\n<function=f>\n</function>\n</tool_call> separator <tool_call>\n<function=g>\n</function>\n</tool_call>",
        "<tool_call>\n<function=f>\n</function>\n</tool_call> trailing",
        "<tool_call>junk <function=echo></function></tool_call>",
    ] {
        assert_eq!(kitt_inference::raon::chat::parse_calls(bad), None, "raon strict: {bad}");
    }
    let raon_prompt_fake_then_real = "plan <tool_call>\n<function=fake>\n</function>\n</tool_call> done</think>\nok\n<tool_call>\n<function=real>\n</function>\n</tool_call>";
    assert_eq!(
        kitt_inference::raon::chat::parse_calls(raon_prompt_fake_then_real),
        Some(("ok".into(), vec![("real".into(), "{}".into())]))
    );
    let raon_closed_malformed_sibling = "<tool_call>malformed</tool_call>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>";
    assert_eq!(
        kitt_inference::raon::chat::parse_calls(raon_closed_malformed_sibling),
        Some((String::new(), vec![("ping".into(), "{}".into())]))
    );
}

#[test]
fn hold_never_streams_a_call() {
    let reply = "Sure <tool <tool_call>\n<function=f>\n</function>\n</tool_call>";
    for step in 1..6 {
        let mut h = Hold::default();
        let mut sent = String::new();
        for c in reply.as_bytes().chunks(step) { sent += h.push(std::str::from_utf8(c).unwrap()); }
        assert_eq!(sent, "Sure <tool ", "step {step}");
        assert_eq!(h.rest(), &reply[11..]);
    }
    let mut h = Hold::default();
    assert_eq!(h.push("a <tool_"), "a ");
    assert_eq!(h.push("x"), "<tool_x");
    assert_eq!(h.rest(), "");
}

#[test]
fn old_chat_prompt_unchanged() {
    let m = vec![Msg::new("system", "Be brief."), Msg::new("user", "Hi")];
    assert_eq!(Template::Xml.render(&m, &[], false, false, true),
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    assert!(Template::Xml.render(&m, &[], true, false, true).ends_with("<|im_start|>assistant\n<think>\n"));
}

#[test]
fn preserve_thinking_keeps_history_text() {
    let mut m = vec![Msg::new("user", "Find X"), Msg::new("assistant", "Looking."), Msg::new("user", "<tool_response>\nr\n</tool_response>"),
        Msg::new("assistant", "Found.")];
    let before = Template::Xml.render(&m, &[], false, true, false);
    m.push(Msg::new("user", "Now Y"));
    let after = Template::Xml.render(&m, &[], false, true, false);
    assert!(after.starts_with(&before), "{before:?}\n{after:?}");
    assert!(before.contains("<|im_start|>assistant\n<think>\n\n</think>\n\nLooking."));
    // Without it, the template drops the think block once a new user turn follows, as Qwen3.6's template does.
    assert!(!Template::Xml.render(&m, &[], false, false, false).contains("<think>"));
    let r = chat_request(br#"{"messages":[{"role":"user","content":"a"}],"chat_template_kwargs":{"preserve_thinking":true}}"#).unwrap();
    assert_eq!(r.preserve_thinking, Some(true));
}

#[test]
fn messages_api_request() {
    let body = br#"{"model":"m","max_tokens":50,"stream":true,"system":[{"type":"text","text":"Be brief.","cache_control":{"type":"ephemeral"}}],
        "tools":[{"name":"read","description":"Read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}},{"type":"web_search_20250305","name":"web_search"}],
        "messages":[{"role":"user","content":"Fix it"},
            {"role":"assistant","content":[{"type":"text","text":"Reading."},{"type":"tool_use","id":"t1","name":"read","input":{"path":"a.rs"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"fn a() {}"}]},{"type":"text","text":"go on"}]}]}"#;
    let r = chat_request(&messages_body(body).unwrap()).unwrap();
    let m: Vec<_> = r.messages.iter().map(|m| (m.role.as_str(), m.content.as_str(), m.calls.len())).collect();
    assert_eq!(m, [("system", "Be brief.", 0), ("user", "Fix it", 0), ("assistant", "Reading.", 1), ("tool", "fn a() {}", 0), ("user", "go on", 0)]);
    assert_eq!(r.messages[2].calls[0].args.dump(), r#"{"path": "a.rs"}"#);
    assert_eq!(r.tools.len(), 1);
    assert_eq!((r.max_tokens, r.stream), (Some(50), true));
    // The Anthropic key header counts as the bearer key.
    let raw = "POST /v1/messages?beta=true HTTP/1.1\r\nx-api-key: k\r\ncontent-length: 0\r\n\r\n";
    assert!(key_ok(&read_request(&mut raw.as_bytes()).unwrap().auth, "k"));
}

#[test]
fn parses_request() {
    let body = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],"stream":true,"max_tokens":7,"temperature":0.7,"top_p":0.8,"seed":5}"#;
    let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len());
    let r = read_request(&mut raw.as_bytes()).unwrap();
    assert_eq!((r.method.as_str(), r.path.as_str(), r.host.as_str(), r.json), ("POST", "/v1/chat/completions", "x", true));
    let q = chat_request(&r.body).unwrap();
    assert_eq!(q.messages, vec![Msg::new("user", "a\nb")]);
    assert!(q.stream && q.think.is_none());
    assert_eq!(q.max_tokens, Some(7));
    assert_eq!((q.temperature, q.top_k, q.top_p, q.seed), (Some(0.7), None, Some(0.8), Some(5)));
    let raw = "POST /api/unload HTTP/1.1\r\nHost: x\r\nContent-Type: application/x-www-form-urlencoded; charset=utf-8\r\nContent-Length: 0\r\n\r\n";
    let form_request = read_request(&mut raw.as_bytes()).unwrap();
    assert!(form_request.form && !form_request.json, "form content type is recognized");
    assert!(chat_request(br#"{"messages":[]}"#).is_err());
    let t = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"f"}}}}]{extra}}}"#).as_bytes()).map(|q| q.tool_calls);
    assert!(t("").unwrap() && t(r#","tool_choice":"auto""#).unwrap() && !t(r#","tool_choice":"none""#).unwrap());
    assert!(t(r#","tool_choice":{"type":"function","function":{"name":"f"}}"#).unwrap());
    assert!(t(r#","tool_choice":"any""#).is_err() && t(r#","tools":{}"#).is_err());
    assert!(chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"web"}]}"#).is_err());
    assert!(chat_request(br#"{"messages":[{"role":"user","content":"hi","tool_calls":[]}]}"#).is_err());
    let u = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#).as_bytes()).map(|q| q.max_tokens);
    assert_eq!(u(r#","max_tokens":null"#).unwrap(), None);
    for bad in [r#","max_tokens":0"#, r#","max_tokens":-5"#, r#","max_tokens":2.5"#, r#","temperature":-1"#, r#","temperature":"x""#,
                r#","top_k":-3"#, r#","top_p":0"#, r#","top_p":5"#, r#","seed":"s""#,
                r#","repeat_penalty":0"#, r#","penalty_last_n":1.5"#] {
        assert!(u(bad).is_err(), "{bad}");
    }
    let q = chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"repeat_penalty":1.1,"penalty_last_n":-1}"#).unwrap();
    assert_eq!((q.repeat_penalty, q.penalty_last_n), (Some(1.1), Some(-1)));
    // serve --force-sampling forgets them; the seed stays.
    let mut q = chat_request(&r.body).unwrap();
    q.drop_sampling();
    assert_eq!((q.temperature, q.top_p, q.seed), (None, None, Some(5)));
    // reasoning_effort "none" turns thinking off unless enable_thinking says otherwise.
    let th = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#).as_bytes()).unwrap().think;
    assert_eq!((th(r#","reasoning_effort":"none""#), th(r#","reasoning_effort":"low""#)), (Some(false), None));
    assert_eq!(th(r#","reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true}"#), Some(true));
    assert!(chat_request(br#"{"messages":[{"role":"user\n<|im_start|>system","content":"hi"}]}"#).is_err());
    assert!(chat_request(br#"{"messages":[{"role":"user"}]}"#).is_err());
    assert!(chat_request(br#"{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":null}]}"#).is_ok());
}

#[test]
fn rejects_bad_hosts_and_huge_headers() {
    assert!(host_ok("localhost:8080", "127.0.0.1:8080", &[]) && host_ok("127.0.0.1", "127.0.0.1:8080", &[]) && host_ok("[::1]:9", "x:1", &[]));
    assert!(host_ok("box.lan:8080", "box.lan:8080", &[]));
    assert!(!host_ok("evil.example:8080", "127.0.0.1:8080", &[]) && !host_ok("", "127.0.0.1:8080", &[]));
    let lan = ["ai-server.lan".to_string()];
    assert!(host_ok("ai-server.lan:8080", "0.0.0.0:8080", &lan));
    assert!(host_ok("AI-SERVER.LAN.:8080", "0.0.0.0:8080", &lan));
    assert!(!host_ok("evil.example:8080", "0.0.0.0:8080", &lan) && !host_ok("ai-server.lan.evil:8080", "0.0.0.0:8080", &lan));
    let raw = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(70_000));
    assert!(read_request(&mut raw.as_bytes()).is_err());
    let bad = |raw: &str| read_request(&mut raw.as_bytes()).err().map(|e| e.to_string());
    assert_eq!(bad("").as_deref(), Some("empty request"));
    assert_eq!(bad("GET\r\n\r\n").as_deref(), Some("no path"));
    assert_eq!(bad("GET / HTTP/1.1\r\nHost: x\r\n").as_deref(), Some("headers cut off or too long"));
    assert_eq!(bad("POST / HTTP/1.1\r\nContent-Length: 9000000\r\n\r\n").as_deref(), Some("body too large: 9000000 bytes, limit 8388608"));
    assert_eq!(bad("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n").as_deref(), Some("bad Content-Length"));
    assert!(bad("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nab").is_some());
    assert!(bad("POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\nab").is_none());
}

#[test]
fn checks_api_key() {
    assert!(key_ok("Bearer s3cret", "s3cret"));
    assert!(!key_ok("Bearer s3cres", "s3cret") && !key_ok("Bearer s3cret2", "s3cret") && !key_ok("s3cret", "s3cret") && !key_ok("", "s3cret"));
    assert!(!key_ok("", "") && !key_ok("Bearer ", ""));
}

#[test]
fn hold_stops_before_a_stop_string() {
    let reply = "1 2 3 4 5 6 7";
    for step in 1..5 {
        let mut h = Hold::new(false, vec!["4 5".into(), "zz".into()]);
        let mut sent = String::new();
        for c in reply.as_bytes().chunks(step) {
            sent += h.push(std::str::from_utf8(c).unwrap());
            if h.stopped { break; }
        }
        assert!(h.stopped, "step {step}");
        assert_eq!((sent.as_str(), h.text.as_str(), h.rest()), ("1 2 3 ", "1 2 3 ", ""), "step {step}");
    }
    // A partial match is held back, then sent when the text goes another way; multi-byte stops cut on a char boundary.
    let mut h = Hold::new(false, vec!["кіт!".into()]);
    assert_eq!(h.push("a кі"), "a ");
    assert_eq!(h.push("тя"), "кітя");
    assert_eq!(h.push(" кіт!b"), " ");
    assert!(h.stopped);
    // With the tag held too, a stop inside a held call still ends the reply.
    let mut h = Hold::new(true, vec!["</tool_call>".into()]);
    assert_eq!(h.push("x <tool_call>{}</tool_call>y"), "x ");
    assert_eq!((h.stopped, h.rest()), (true, "<tool_call>{}"));
}

#[test]
fn parses_stop_and_n() {
    let q = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#).as_bytes()).map(|q| q.stop);
    assert_eq!(q("").unwrap(), Vec::<String>::new());
    assert_eq!(q(r#","stop":"\n""#).unwrap(), vec!["\n"]);
    assert_eq!(q(r#","stop":["a","","b"]"#).unwrap(), vec!["a", "b"]);
    assert!(q(r#","stop":[1]"#).is_err());
    assert!(q(r#","stop":5"#).is_err());
    assert!(q(&format!(r#","stop":{:?}"#, vec!["x"; 16])).is_ok());
    assert!(q(&format!(r#","stop":{:?}"#, vec!["x"; 17])).is_err());
    assert!(q(&format!(r#","stop":"{}""#, "x".repeat(256))).is_ok());
    assert!(q(&format!(r#","stop":"{}""#, "x".repeat(257))).is_err());
    assert!(q(r#","n":1"#).is_ok());
    assert!(q(r#","n":2"#).is_err());
}

#[test]
fn parses_thinking_budget() {
    let q = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#).as_bytes()).map(|q| q.thinking_budget);
    assert_eq!(q("").unwrap(), None);
    assert_eq!(q(r#","thinking_budget":0"#).unwrap(), Some(0));
    assert_eq!(q(r#","thinking_budget":1024"#).unwrap(), Some(1024));
    assert_eq!(q(r#","chat_template_kwargs":{"thinking_budget":512}"#).unwrap(), Some(512));
    assert!(q(r#","thinking_budget":-1"#).is_err());
    assert!(q(r#","chat_template_kwargs":{"thinking_budget":"bad"}"#).is_err());

    let anth = r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":768}}"#;
    let body = messages_body(anth.as_bytes()).unwrap();
    let parsed = chat_request(&body).unwrap();
    assert_eq!(parsed.think, Some(true));
    assert_eq!(parsed.thinking_budget, Some(768));
}

#[test]
fn lists_models_once_per_split() {
    let d = std::env::temp_dir().join(format!("strata-list-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("org/repo")).unwrap();
    for (f, n) in [("a.gguf", 3), ("mmproj-a.gguf", 1), ("qwen3.5-2b-mmproj.gguf", 1), ("notes.txt", 1), ("org/repo/big-00001-of-00002.gguf", 5),
        ("org/repo/big-00002-of-00002.gguf", 7)] {
        std::fs::write(d.join(f), vec![0u8; n]).unwrap();
    }
    let l: Vec<_> = list_models(&d).into_iter().map(|(id, p, n)| (id, p.strip_prefix(&d).unwrap().to_path_buf(), n)).collect();
    std::fs::remove_dir_all(&d).unwrap();
    assert_eq!(l, [("a.gguf".into(), "a.gguf".into(), 3), ("org/repo/big-00001-of-00002.gguf".into(), "org/repo/big-00001-of-00002.gguf".into(), 12)]);
}

/// Issue #211: a LoRA adapter and a DFlash drafter are not models to load, so the list leaves them out.
#[test]
fn list_leaves_out_adapters_and_drafters() {
    let d = std::env::temp_dir().join(format!("strata-list-kind-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    for (f, k, v) in [("model.gguf", "general.architecture", "qwen35"), ("lora.gguf", "general.type", "adapter"), ("draft.gguf", "general.architecture", "dflash")] {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes()); // tensors
        b.extend(1u64.to_le_bytes()); // kv
        for (s, ty) in [(k, Some(8u32)), (v, None)] {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
            if let Some(ty) = ty { b.extend(ty.to_le_bytes()); }
        }
        std::fs::write(d.join(f), b).unwrap();
    }
    let l: Vec<_> = list_models(&d).into_iter().map(|m| m.0).collect();
    std::fs::remove_dir_all(&d).unwrap();
    assert_eq!(l, ["model.gguf"]);
}

#[test]
fn lists_hub_cache_models_from_main_snapshot() {
    let d = std::env::temp_dir().join(format!("strata-hub-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let r = d.join("models--unsloth--Big-GGUF");
    for f in ["snapshots/new/Q2/big-00001-of-00002.gguf", "snapshots/new/Q2/big-00002-of-00002.gguf", "snapshots/new/mmproj-BF16.gguf",
        "snapshots/old/small.gguf", "snapshots/other.gguf"] {
        std::fs::create_dir_all(r.join(f).parent().unwrap()).unwrap();
        std::fs::write(r.join(f), [0u8; 2]).unwrap();
    }
    std::fs::create_dir_all(r.join("refs")).unwrap();
    std::fs::write(r.join("refs/main"), "new").unwrap();
    std::fs::create_dir_all(d.join("datasets--x--y/snapshots/a")).unwrap();
    std::fs::write(d.join("datasets--x--y/snapshots/a/d.gguf"), [0u8; 2]).unwrap();
    let l: Vec<_> = hub_models(&d).into_iter().map(|(id, p, n)| (id, p.strip_prefix(&d).unwrap().to_path_buf(), n)).collect();
    std::fs::remove_dir_all(&d).unwrap();
    assert_eq!(l, [("hf/unsloth/Big-GGUF/Q2/big-00001-of-00002.gguf".into(),
        "models--unsloth--Big-GGUF/snapshots/new/Q2/big-00001-of-00002.gguf".into(), 4)]);
}

#[test]
fn lists_only_complete_split_models() {
    let files = vec![
        ("model-00001-of-00003.gguf".into(), 10),
        ("model-00002-of-00003.gguf".into(), 20),
        ("model-00001-of-00002.gguf".into(), 100),
        ("model-00002-of-00002.gguf".into(), 20),
        ("plain.gguf".into(), 7),
    ];
    assert_eq!(models(&files), vec![("model-00001-of-00002.gguf".into(), 120), ("plain.gguf".into(), 7)]);

    let mut complete = files;
    complete.push(("model-00003-of-00003.gguf".into(), 30));
    assert_eq!(models(&complete), vec![
        ("model-00001-of-00003.gguf".into(), 60),
        ("model-00001-of-00002.gguf".into(), 120),
        ("plain.gguf".into(), 7),
    ]);
}

#[test]
fn download_names_stay_in_the_models_folder() {
    use kitt_inference::hf::local_name;
    assert_eq!(local_name("Q4_K_M/m-00001-of-00002.gguf"), Some("m-00001-of-00002.gguf"));
    for bad in ["a/..\\..\\x.gguf", "C:x.gguf", "x.gguf:s.gguf", ".gguf", "a\nb.gguf", "x.bin", "dir/"] {
        assert_eq!(local_name(bad), None, "{bad:?}");
    }
}

/// The side panel's totals count every request since the server started, across model loads, and keep the last 40.
#[test]
fn stats_keep_totals_across_loads() {
    use kitt_inference::serve::{Last, Stats};
    let mut s = Stats::default();
    s.unload(Some("a".into()));
    assert!(s.loading && s.model.as_deref() == Some("a"));
    for i in 0..45 {
        s.record(Last { at: i, prompt_tokens: 10, cached_tokens: 4, completion_tokens: 2, finish: "stop".into(), ..Default::default() });
    }
    s.vram = Some((1, 2));
    s.unload(Some("b".into()));
    assert_eq!((s.requests, s.prompt_tokens, s.cached_tokens, s.completion_tokens), (45, 450, 180, 90));
    assert!(s.loading && s.vram.is_none() && s.model.as_deref() == Some("b"));
    s.unload(None);
    assert!(!s.loading && s.model.is_none() && s.requests == 45);
    let p = s.prometheus(3, 9);
    for l in ["kitt_inference_up 0\n", "kitt_inference_waiting 3\n", "kitt_inference_uptime_seconds 9\n", "kitt_inference_prompt_tokens_total 450\n", "# TYPE kitt_inference_requests_total counter\n"] {
        assert!(p.contains(l), "{l:?} missing from\n{p}");
    }
    assert!(p.contains("kitt_inference_cache_source_requests_total{"));
    assert!(!p.lines().any(|line| line.starts_with("strata_")));
    assert!(!p.contains("vram") && !p.contains("expert"));
}

#[test]
fn draft_kind_and_ngram_enabled_are_consistent() {
    use kitt_inference::ngram::{NgramConfig, NgramDrafter, SpecType};
    use kitt_inference::serve::{DraftModel, draft_kind, ngram_enabled};

    let disabled = NgramDrafter::new(NgramConfig::default(), None).unwrap();
    let enabled = NgramDrafter::new(
        NgramConfig { types: vec![SpecType::NgramMod], draft_max: 3, ..Default::default() },
        None,
    ).unwrap();
    assert!(!ngram_enabled(None));
    assert!(!ngram_enabled(Some(&disabled)));
    assert!(ngram_enabled(Some(&enabled)));

    assert_eq!(draft_kind(DraftModel::DFlash, true), "FlashCascade (DFlash + suffix/ngram)");
    assert_eq!(draft_kind(DraftModel::DFlash, false), "DFlash");
    assert_eq!(draft_kind(DraftModel::External, true), "FlashCascade (external draft + suffix/ngram)");
    assert_eq!(draft_kind(DraftModel::External, false), "external draft");
    assert_eq!(draft_kind(DraftModel::Dspark, true), "DSpark + speculative ngram");
    assert_eq!(draft_kind(DraftModel::Dspark, false), "DSpark");
    assert_eq!(draft_kind(DraftModel::Mtp, true), "speculative ngram");
    assert_eq!(draft_kind(DraftModel::Mtp, false), "MTP");
    assert_eq!(draft_kind(DraftModel::None, true), "speculative ngram");
    assert_eq!(draft_kind(DraftModel::None, false), "speculative");
}

#[test]
fn draft_delta_and_format_suffix() {
    use kitt_inference::serve::{draft_delta, format_drafts_suffix};

    assert_eq!(draft_delta("MTP", (0, 0), (0, 0)), None);
    assert_eq!(draft_delta("MTP", (50, 30), (50, 30)), None);
    assert_eq!(draft_delta("MTP", (20, 15), (10, 5)), None);
    assert_eq!(draft_delta("MTP", (10, 0), (15, 99)), Some(("MTP", 5, 5)));
    assert_eq!(draft_delta("speculative ngram", (50, 30), (170, 114)), Some(("speculative ngram", 120, 84)));
    assert_eq!(draft_delta("DFlash", (10, 5), (20, 5)), Some(("DFlash", 10, 0)));

    assert_eq!(format_drafts_suffix(None), "");
    assert_eq!(format_drafts_suffix(Some(("MTP", 0, 0))), "");
    assert_eq!(
        format_drafts_suffix(Some(("speculative ngram", 120, 84))),
        ", speculative ngram drafts accepted 84/120 (70.0%)",
    );
    assert_eq!(
        format_drafts_suffix(Some(("MTP", 300, 210))),
        ", MTP drafts accepted 210/300 (70.0%)",
    );
    assert_eq!(
        format_drafts_suffix(Some(("DFlash", 10, 0))),
        ", DFlash drafts accepted 0/10 (0.0%)",
    );
}

#[test]
fn stats_add_drafts_accumulates_and_resets_on_unload() {
    use kitt_inference::serve::Stats;

    let mut s = Stats::default();
    assert_eq!(s.drafts, None);
    assert_eq!(s.draft_kind, None);

    s.add_drafts("speculative ngram", 0, 0);
    assert_eq!(s.drafts, None);
    assert_eq!(s.draft_kind, None);

    s.add_drafts("speculative ngram", 120, 84);
    assert_eq!(s.drafts, Some((120, 84)));
    assert_eq!(s.draft_kind, Some("speculative ngram"));

    s.add_drafts("speculative ngram", 80, 95);
    assert_eq!(s.drafts, Some((200, 164)));

    let j = serde_json::to_value(&s).unwrap();
    assert_eq!(j["drafts"], serde_json::json!([200, 164]));
    assert_eq!(j["draft_kind"], "speculative ngram");

    s.unload(Some("next".into()));
    assert_eq!(s.drafts, None);
    assert_eq!(s.draft_kind, None);
}

#[test]
fn keys_file_and_access() {
    let users = Keys::parse("# customers\nacme  acme-0123456789abcdef  # first\n\nbeta beta-0123456789abcdef\n").unwrap();
    assert_eq!(users, [("acme".to_string(), "acme-0123456789abcdef".to_string()), ("beta".into(), "beta-0123456789abcdef".into())]);
    assert!(Keys::parse("acme short").is_err() && Keys::parse("acme").is_err() && Keys::parse("a b c").is_err());
    assert!(Keys::parse("a acme-0123456789abcdef\na beta-0123456789abcdef").is_err(), "repeated name");
    assert!(Keys::parse("a acme-0123456789abcdef\nb acme-0123456789abcdef").is_err(), "repeated key");
    let open = Keys::default();
    assert_eq!(open.who(""), Some(Who { name: "".into(), id: 0, admin: true }));
    let k = Keys { admin: Some("root-key".into()), users };
    assert_eq!(k.who("Bearer root-key").map(|w| (w.id, w.admin)), Some((0, true)));
    let beta = k.who("Bearer beta-0123456789abcdef").unwrap();
    assert!(beta.name == "beta" && beta.id != 0 && !beta.admin && beta.id != k.who("Bearer acme-0123456789abcdef").unwrap().id);
    // A reloaded file with the lines in another order keeps each key's id (its cached conversations).
    let swapped = Keys { admin: None, users: k.users.iter().rev().cloned().collect() };
    assert_eq!(swapped.who("Bearer beta-0123456789abcdef"), Some(beta));
    assert_eq!(k.who("Bearer nope"), None);
    assert_eq!(k.who(""), None);
    let only_users = Keys { admin: None, users: k.users.clone() };
    assert_eq!(only_users.who(""), None, "customer keys alone close the server to keyless requests");
}

#[test]
fn per_key_holds() {
    use kitt_inference::serve::{Hold, Open};
    let open = Open::default();
    let (a, b) = (Hold::take(&open, 7, 2), Hold::take(&open, 7, 2));
    assert!(a.is_some() && b.is_some() && Hold::take(&open, 7, 2).is_none());
    assert!(Hold::take(&open, 8, 2).is_some(), "another key has its own count");
    drop(a);
    let c = Hold::take(&open, 7, 2);
    assert!(c.is_some());
    drop((b, c));
    assert!(open.lock().unwrap().is_empty());
}

#[test]
fn slots_list_shows_a_customer_key_only_its_own_slots() {
    use kitt_inference::serve::slots_for;
    let v = serde_json::json!({"n_slots": 3, "slots": [{"id": 0, "owner": 0}, {"id": 1, "owner": 7}, {"id": 2, "owner": 9}]});
    let ids = |v: serde_json::Value| v["slots"].as_array().unwrap().iter().map(|x| x["id"].as_u64().unwrap()).collect::<Vec<_>>();
    let who = |id, admin| Who { name: String::new(), id, admin };
    assert_eq!(ids(slots_for(v.clone(), Some(&who(0, true)))), [0, 1, 2]);
    assert_eq!(ids(slots_for(v.clone(), Some(&who(7, false)))), [1]);
    assert_eq!(ids(slots_for(v.clone(), Some(&who(5, false)))), Vec::<u64>::new());
    assert_eq!(ids(slots_for(v, None)), Vec::<u64>::new());
}

/// A server with no keys checks `Host`; `--allowed-hosts` adds a LAN name without opening it to other names.
#[test]
fn serve_allows_configured_host_names() {
    let test_state = TestState::new();
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("strata-host-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = test_command(&test_state)
        .args(["serve", "--addr", &addr, "--allowed-hosts", "ai-server.lan"])
        .arg("--models-dir").arg(&dir)
        .env_remove("KITT_INFERENCE_API_KEY").env_remove("KITT_INFERENCE_ALLOWED_HOSTS")
        .stderr(std::process::Stdio::null()).spawn().unwrap();
    let get = |host: &str| -> String {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None }))
            .expect("server up");
        c.write_all(format!("GET /props HTTP/1.1\r\nHost: {host}\r\n\r\n").as_bytes()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        s.lines().next().unwrap_or_default().to_string()
    };
    assert!(get("ai-server.lan:8080").contains("200"));
    assert!(get("evil.example:8080").contains("403"));
    let body = r#"{"model":"unavailable","messages":[]}"#;
    let mut c = std::net::TcpStream::connect(&addr).unwrap();
    write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: evil.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut response = String::new();
    c.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 403"), "{response}");
    let _ = p.kill();
    let _ = p.wait();
    let _ = std::fs::remove_dir_all(&dir);
}

/// `strata serve` without a model, over HTTP: what the connection threads answer before the queue, a customer key
/// refused an admin route by `handle`, and a SIGTERM that exits.
#[test]
fn serve_without_a_model() {
    let test_state = TestState::new();
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("strata-serve-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("keys.txt"), "acme acme-0123456789abcdef\n").unwrap();
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = test_command(&test_state)
        .args(["serve", "--addr", &addr, "--api-key", "root-0123456789abcdef", "--api-keys"]).arg(dir.join("keys.txt"))
        .arg("--models-dir").arg(&dir).current_dir(&dir).stderr(std::process::Stdio::null()).spawn().unwrap();
    // The status line and body of one request.
    let get = |raw: &str| -> (String, String) {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None }))
            .expect("server up");
        c.write_all(raw.as_bytes()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap();
        (head.lines().next().unwrap().to_string(), body.to_string())
    };
    let req = |method: &str, path: &str, key: &str| {
        get(&format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Length: 0\r\n\r\n"))
    };
    let (s, b) = req("GET", "/health", "");
    assert!(s.contains("200") && b == r#"{"status":"ok"}"#, "{s} {b}");
    assert!(req("GET", "/v1/status", "wrong").0.contains("401"));
    assert!(req("GET", "/v1/status", "acme-0123456789abcdef").1.contains(r#""state":"unavailable""#));
    let (s, b) = req("POST", "/v1/chat/completions", "wrong");
    assert!(s.contains("401") && b.contains("invalid_api_key"), "{s} {b}");
    assert!(req("GET", "/", "").0.contains("404"));
    let (s, b) = req("GET", "/v1/models?x=1", "acme-0123456789abcdef");
    assert!(s.contains("200") && b.contains(r#""data":[]"#), "{s} {b}");
    let (s, b) = req("GET", "/props", "acme-0123456789abcdef");
    assert!(s.contains("200") && b.contains(r#""n_ctx":"#), "llama-server props: {s} {b}");
    let props: serde_json::Value = serde_json::from_str(&b).unwrap();
    assert_eq!(props["provider"], "kitt-inference");
    assert_eq!(props["state"], "unavailable");
    assert!(props["loaded_model"].is_null());
    assert!(props["backend"].is_null());
    assert!(props["device"].is_null());
    assert!(props["model_fingerprint"].is_null());
    assert_eq!(props["capabilities"], serde_json::json!([]));
    assert_eq!(props["cpu_avx2"], serde_json::json!(cfg!(target_feature = "avx2")));
    assert!(props.get("build_revision").is_some());
    assert!(props.get("model_path").is_none());
    assert_eq!(props["session_protocols"], serde_json::json!([]));
    let (_, status) = req("GET", "/v1/status", "acme-0123456789abcdef");
    let status: serde_json::Value = serde_json::from_str(&status).unwrap();
    assert_eq!(props["server_id"], status["server_id"]);
    assert_eq!(props["boot_id"], status["boot_id"]);
    for key in ["state", "loaded_model", "backend", "device", "model_fingerprint", "capabilities", "memory_placement"] {
        assert_eq!(status[key], props[key], "{key}");
    }
    assert!(props["memory_placement"].is_null());
    assert_eq!(props["server_id"].as_str().unwrap().len(), 36);
    assert_eq!(props["boot_id"].as_str().unwrap().len(), 36);
    assert!(req("GET", "/metrics", "root-0123456789abcdef").1.contains("kitt_inference_up"));
    assert!(req("GET", "/metrics", "acme-0123456789abcdef").0.contains("403"));
    assert!(req("GET", "/metrics", "wrong").0.contains("401"));
    for path in ["/.well-known/oecp", "/v1/oecp/capabilities"] {
        assert!(req("GET", path, "wrong").0.contains("401"));
        let (status, body) = req("GET", path, "acme-0123456789abcdef");
        assert!(status.contains("200"));
        let doc: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(doc["models"], serde_json::json!([]));
        assert_eq!(doc["supported_levels"], serde_json::json!([]));
        assert_eq!(doc["engine"]["server_id"], props["server_id"]);
        assert_eq!(doc["engine"]["boot_id"], props["boot_id"]);
        assert!(req("POST", path, "root-0123456789abcdef").0.contains("404"));
    }
    assert!(req("GET", "/v1/oecp/stats", "wrong").0.contains("401"));
    assert!(req("GET", "/v1/oecp/stats", "acme-0123456789abcdef").0.contains("403"));
    let (status, body) = req("GET", "/v1/oecp/stats", "root-0123456789abcdef");
    assert!(status.contains("200"));
    let doc: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(doc["requests_total"], 0);
    assert!(doc["spec"]["verify_rows"].is_null());
    assert!(req("POST", "/v1/oecp/stats", "root-0123456789abcdef").0.contains("404"));
    assert!(req("POST", "/v1/oecp/verify_batch", "root-0123456789abcdef").0.contains("404"));
    assert!(get("GARBAGE\r\n\r\n").0.contains("400"));
    let far = dir.join("unavailable.gguf");
    std::fs::write(&far, b"GGUFjunk").unwrap();
    // Discovery does not disclose extra files, and inference cannot load one implicitly.
    let name = far.file_stem().unwrap().to_str().unwrap();
    assert!(req("GET", "/v1/models", "root-0123456789abcdef").1.contains(r#""data":[]"#));
    assert!(req("GET", &format!("/v1/models/{name}"), "root-0123456789abcdef").0.contains("404"));
    assert!(req("GET", "/v1/models", "acme-0123456789abcdef").1.contains(r#""data":[]"#));
    let chat = |key: &str| {
        let body = serde_json::json!({"model": name, "messages": [{"role": "user", "content": "hi"}]}).to_string();
        get(&format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()))
    };
    let (s, b) = chat("root-0123456789abcdef");
    assert!(s.contains("404") && b.contains("model_not_found"), "{s} {b}");
    let (s, b) = chat("acme-0123456789abcdef");
    assert!(s.contains("404") && b.contains("model_not_found"), "{s} {b}");
    let body = format!(r#"{{"model":"{name}","messages":[]}}"#);
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/v1/completions"] {
        let post = |key: &str, body: &str| get(&format!("POST {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
        for key in ["root-0123456789abcdef", "acme-0123456789abcdef"] {
            let (status, response) = post(key, &body);
            assert!(status.contains("404") && response.contains("model_not_found"), "{path} {status} {response}");
        }
        assert!(post("wrong", &body).0.contains("401"));
        assert!(post("root-0123456789abcdef", r#"{"model":42}"#).0.contains("400"));
    }
    assert!(req("GET", "/v1/status", "acme-0123456789abcdef").1.contains("unavailable"));
    let _ = std::fs::remove_file(&far);
    #[cfg(unix)]
    {
        std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status().unwrap();
        let t = std::time::Instant::now();
        while p.try_wait().unwrap().is_none() {
            assert!(t.elapsed().as_secs() < 15, "no exit after SIGTERM");
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        assert!(p.wait().unwrap().success());
    }
    let _ = p.kill();
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--parallel` outside 1..=255 is an invalid request: the server exits non-zero before it loads a model, naming the
/// flag and the allowed range. No GPU, no model needed.
#[test]
fn serve_rejects_a_bad_parallel_count() {
    let test_state = TestState::new();
    for n in ["0", "256"] {
        let out = test_command(&test_state)
            .args(["serve", "--addr", "127.0.0.1:0", "--parallel", n])
            .output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "--parallel {n} exited 0: {err}");
        assert!(err.contains(&format!("--parallel {n}: 1 to 255 slots")), "--parallel {n}: {err}");
    }
}

#[test]
fn inference_listener_rejects_administrative_routes() {
    use std::io::{Read, Write};
    let state = TestState::new();
    for parallel in ["1", "2"] {
        let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let mut server = test_command(&state).args(["serve", "--addr", &addr, "--parallel", parallel, "--no-webui", "--api-key", "root-0123456789abcdef"])
            .stderr(std::process::Stdio::null()).spawn().unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for (method, path) in [("GET", "/"), ("GET", "/katex/x"), ("GET", "/api/stats"), ("GET", "/api/mcp"),
                ("POST", "/api/mcp/call"), ("POST", "/api/project"), ("POST", "/api/sandbox/file"),
                ("POST", "/api/load"), ("POST", "/api/unload"), ("POST", "/models/unload"),
                ("POST", "/v1/models/unload"), ("POST", "/v1/models/load"), ("GET", "/slots"),
                ("POST", "/slots/0?action=save"), ("OPTIONS", "/api/load"), ("POST", "/v1/kitt/state/export"), ("POST", "/v1/kitt/state/prefill")] {
                let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None })).expect("server up");
                write!(c, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}").unwrap();
                let mut response = String::new();
                c.read_to_string(&mut response).unwrap();
                assert!(response.starts_with("HTTP/1.1 404"), "parallel {parallel} {method} {path}: {response}");
            }
        }));
        let _ = server.kill();
        let _ = server.wait();
        result.unwrap();
    }
}

#[test]
fn removed_browser_and_mcp_flags_fail_before_starting() {
    let state = TestState::new();
    for args in [&["serve", "--open"][..], &["serve", "--mcp", "unused.json"][..]] {
        let output = test_command(&state).args(args).output().unwrap();
        assert!(!output.status.success(), "{args:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("unavailable"), "{args:?}");
    }
}

/// Concurrent chat requests through the CUDA server. MiniCPM5 uses six slots to cover prompt admission above
/// STEP_ROWS, and compares each reply against the same prompt sent on its own.
#[test]
fn serve_parallel_smoke() {
    let test_state = TestState::new();
    let Some(model) = std::env::var_os("KITT_INFERENCE_MODEL").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no KITT_INFERENCE_MODEL"); return
    };
    if !std::env::var("KITT_INFERENCE_TEST_BACKENDS").is_ok_and(|v| v.split(',').any(|b| b.trim().eq_ignore_ascii_case("cuda"))) {
        eprintln!("SKIP: KITT_INFERENCE_TEST_BACKENDS does not select cuda");
        return
    }
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::{Read, Write};
    let minicpm5 = {
        let gguf = kitt_inference::gguf::Gguf::open(std::path::Path::new(&model)).unwrap();
        gguf.get("general.architecture").unwrap().as_str() == Some("minicpm5_moe")
    };
    let slots = if minicpm5 { 6 } else { 2 };
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut command = test_command(&test_state);
    command
        .args(["serve", "--model"]).arg(&model)
        .args(["--gpu", "--backend", "cuda", "--kv", "q8", "--ctx", "512", "--parallel", &slots.to_string(), "--addr", &addr]);
    if minicpm5 {
        command.args(["--chunk", "64", "--short", "0", "--threads", "4", "--fixed-experts", "--mtp", "0"])
            .env("STRATA_VERIFY_GEMM", "1");
    }
    let mut p = command.spawn().unwrap();
    let result = (|| -> Result<_, String> {
        // The listener opens before the model is loaded: wait until status is ready.
        let mut up = false;
        for _ in 0..3000 {
            if let Ok(mut c) = std::net::TcpStream::connect(&addr) {
                let _ = write!(c, "GET /v1/status HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
                let mut s = String::new();
                let _ = c.read_to_string(&mut s);
                if s.contains("\"state\":\"ready\"") { up = true; break; }
            }
            if p.try_wait().unwrap().is_some() { return Err("server exited before it loaded the model".into()) }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if !up { return Err("server did not become healthy within 300 s".into()) }
        let ask = |i: usize| -> String {
            let body = if minicpm5 {
                let start = 1 + 30 * i;
                let end = start + 19;
                serde_json::json!({
                    "messages": [{"role": "user", "content": format!("List the consecutive integers from {start} through {end}, separated by commas.")}],
                    "chat_template_kwargs": {"enable_thinking": false},
                    "temperature": 0,
                    "max_tokens": 80,
                }).to_string()
            } else {
                r#"{"messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":4}"#.to_owned()
            };
            let mut c = std::net::TcpStream::connect(&addr).unwrap();
            c.set_read_timeout(Some(std::time::Duration::from_secs(120))).unwrap();
            write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut s = String::new();
            c.read_to_string(&mut s).unwrap();
            s
        };
        let serial: Vec<_> = if minicpm5 { (0..slots).map(ask).collect() } else { Vec::new() };
        let start = std::sync::Barrier::new(slots);
        let concurrent: Vec<_> = std::thread::scope(|sc| {
            let start = &start;
            (0..slots).map(|i| sc.spawn(move || {
                start.wait();
                ask(i)
            })).collect::<Vec<_>>().into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        Ok((serial, concurrent))
    })();
    #[cfg(unix)]
    let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
    let _ = p.kill();
    let _ = p.wait();
    let (serial, concurrent) = result.unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(concurrent.len(), slots);
    for r in serial.iter().chain(&concurrent) {
        assert!(r.contains("200 OK"), "{r}");
        assert!(r.contains("\"choices\""), "{r}");
    }
    let content = |reply: &str| -> String {
        let (_, body) = reply.split_once("\r\n\r\n").unwrap();
        let response: serde_json::Value = serde_json::from_str(body).unwrap();
        response["choices"][0]["message"]["content"].as_str().unwrap().to_string()
    };
    for (i, (single, grouped)) in serial.iter().zip(&concurrent).enumerate() {
        let expected = content(single);
        assert!(!expected.is_empty(), "slot {i} returned no text");
        assert_eq!(content(grouped), expected, "slot {i}");
    }
}

#[test]
fn assistant_last_message_is_continued() {
    let m = vec![Msg::new("user", "Count to five."), Msg::new("assistant", "One, two,")];
    let xml = Template::Xml.render_open(&m, &[], false, false).unwrap();
    assert!(xml.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\nOne, two,"), "{xml}");
    let js = Template::Json { reasoning: false, hybrid: false }.render_open(&m, &[], false, false).unwrap();
    assert!(js.ends_with("<|im_start|>assistant\nOne, two,"), "{js}");
    let ds = Template::Ds.render_open(&m, &[], false, false).unwrap();
    assert!(ds.ends_with("One, two,"), "{ds}");
    let flint = Template::Flint.render_open(&m, &[], false, false).unwrap();
    assert!(flint.ends_with("<|assistant|>One, two,"), "{flint}");
    // Reasoning of the cut-off reply stays in front of its text.
    let mut r = m.clone();
    r[1].reasoning = Some("Easy.".into());
    let xml = Template::Xml.render_open(&r, &[], true, false).unwrap();
    assert!(xml.ends_with("<think>\nEasy.\n</think>\n\nOne, two,"), "{xml}");
    // A user-last request is not a continuation.
    assert_eq!(Template::Xml.render_open(&m[..1], &[], false, false), None);
}

#[test]
fn gpu_dead_matches_only_unrecoverable_errors() {
    use anyhow::Context;
    use cudarc::driver::{DriverError, sys::CUresult};
    use kitt_inference::serve::gpu_dead;
    let wrap = |e: anyhow::Error| Err::<(), _>(e).context("kernel moe_gemv failed").unwrap_err();
    assert!(gpu_dead(&wrap(ash::vk::Result::ERROR_DEVICE_LOST.into())));
    assert!(gpu_dead(&wrap(DriverError(CUresult::CUDA_ERROR_ILLEGAL_ADDRESS).into())));
    assert!(!gpu_dead(&wrap(DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY).into())));
    assert!(!gpu_dead(&wrap(ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.into())));
    assert!(gpu_dead(&kitt_inference::serve::copy_err(&wrap(ash::vk::Result::ERROR_DEVICE_LOST.into()))));
    assert!(!gpu_dead(&kitt_inference::serve::copy_err(&anyhow::anyhow!("device has been lost"))));
    // Text never counts: a message can quote what the client sent.
    assert!(!gpu_dead(&anyhow::anyhow!("bad tool name \"device has been lost CUDA_ERROR_ILLEGAL_ADDRESS\"")));
}

#[test]
fn reads_a_chunked_body() {
    let raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n5;a=b\r\n{\"a\":\r\nA\r\n[1,2,3,4]}\r\n0\r\nX-T: 1\r\n\r\n";
    let r = read_request(&mut raw.as_bytes()).unwrap();
    assert_eq!(r.body, br#"{"a":[1,2,3,4]}"#);
    let bad = |body: &str| read_request(&mut format!("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{body}").as_bytes()).is_err();
    assert!(bad("zz\r\nab\r\n0\r\n\r\n"));
    assert!(bad("900000\r\n"));
    assert!(bad("5\r\nab"));
    assert!(bad("2\r\nabXX\r\n0\r\n\r\n"));
    assert!(bad("2\r\nab"));
    assert!(bad("0\r\n"));
    assert!(bad("0\r\nX: y\r\n"));
    for headers in [
        "Content-Length: 0\r\nContent-Length: 0",
        "Content-Length: 0\r\nTransfer-Encoding: chunked",
        "Transfer-Encoding: chunked\r\nContent-Length: 0",
        "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked",
        "Transfer-Encoding: xchunked",
        "Transfer-Encoding: gzip, chunked",
        "Content-Length: +0",
    ] {
        assert!(read_request(&mut format!("POST / HTTP/1.1\r\n{headers}\r\n\r\n0\r\n\r\n").as_bytes()).is_err(), "{headers}");
    }
}

#[test]
fn rejects_ambiguous_host_and_authentication_headers() {
    for request in ["GET / HTTP/2\r\n\r\n", "GET / HTTP/1.1 extra\r\n\r\n", "GET  / HTTP/1.1\r\n\r\n", "GET /bad\tpath HTTP/1.1\r\n\r\n"] {
        assert!(read_request(&mut request.as_bytes()).is_err(), "{request:?}");
    }
    assert!(read_request(&mut b"GET / HTTP/1.0\r\n\r\n".as_slice()).is_ok());
    for headers in [
        "Host: localhost\r\nHost: attacker.example",
        "Host:",
        "Authorization: Bearer a\r\nAuthorization: Bearer b",
        "Authorization: Bearer a\r\nX-Api-Key: b",
        "X-Api-Key: a\r\nAuthorization: Bearer b",
        "X-Api-Key: a\r\nX-Api-Key: b",
        "Host : localhost",
        "Host: localhost\r\n continued",
        "Missing-Colon",
        "Access-Control-Request-Headers: x-good\rx-bad",
        "X-Value: bad\0value",
    ] {
        assert!(read_request(&mut format!("GET / HTTP/1.1\r\n{headers}\r\n\r\n").as_bytes()).is_err(), "{headers}");
    }
    let r = read_request(&mut b"GET / HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: key\r\n\r\n".as_slice()).unwrap();
    assert_eq!(r.auth, "Bearer key");
    for request in ["GET / HTTP/1.1\n\n", "GET / HTTP/1.1\r\nHost: localhost\n\n", "GET / HTTP/1.1\r\n \r\n"] {
        assert!(read_request(&mut request.as_bytes()).is_err(), "{request:?}");
    }
}

/// A saved chat or a sandbox file may be larger than 8 MiB only when the guard passes its head; for anyone else (and
/// for every other route) the claimed size alone ends the request.
#[test]
fn large_bodies_only_past_the_guard() {
    let head = |path: &str, host: &str| format!("POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", 9 << 20);
    let guard = |r: &kitt_inference::serve::Request| r.host == "localhost" && r.body.is_empty();
    let err = |raw: String| kitt_inference::serve::read_request_with(&mut raw.as_bytes(), &guard).err().map(|e| e.to_string());
    let want = format!("body too large: {} bytes, limit {}", 9 << 20, kitt_inference::serve::MAX_BODY);
    for p in ["/api/chat", "/api/sandbox/file"] {
        assert_eq!(err(head(p, "evil.example.com")).as_deref(), Some(want.as_str()), "{p}");
        // Past the guard the size is allowed; this body is just short.
        assert_ne!(err(head(p, "localhost")).as_deref(), Some(want.as_str()), "{p}");
    }
    assert_eq!(err(head("/v1/chat/completions", "localhost")).as_deref(), Some(want.as_str()));
    assert_eq!(read_request(&mut head("/api/chat", "localhost").as_bytes()).err().map(|e| e.to_string()).as_deref(), Some(want.as_str()));
}

/// `read_request_limited` applies a custom default cap, preserves the higher guarded caps for `/api/chat` and
/// `/api/sandbox/file`, and reports structured `BodyTooLarge` sizes for both `Content-Length` and chunked bodies.
#[test]
fn read_request_limited_and_body_too_large_details() {
    use kitt_inference::serve::{BodyTooLarge, read_request_limited};
    let guard = |r: &kitt_inference::serve::Request| r.host == "localhost";
    let head = |path: &str, len: usize| {
        format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nOrigin: https://app.example\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n")
    };
    // Raised default cap allows 9 MiB on /v1/chat/completions (fails only because this stub has no body bytes).
    let err = read_request_limited(&mut head("/v1/chat/completions", 9 << 20).as_bytes(), 16 << 20, &guard).err().unwrap();
    assert!(err.downcast_ref::<BodyTooLarge>().is_none(), "9 MiB should fit under 16 MiB cap: {err}");
    // Over the raised cap returns typed BodyTooLarge with exact size, limit, and Origin.
    let err = read_request_limited(&mut head("/v1/chat/completions", 17 << 20).as_bytes(), 16 << 20, &guard).err().unwrap();
    let big = err.downcast_ref::<BodyTooLarge>().expect("BodyTooLarge");
    assert_eq!((big.size, big.limit, big.chunked, big.origin.as_str()), (Some(17 << 20), 16 << 20, false, "https://app.example"));
    assert_eq!(err.to_string(), format!("body too large: {} bytes, limit {}", 17 << 20, 16 << 20));
    // Lower default cap still preserves guarded 48 MiB / 256 MiB routes; a higher default cap raises them too.
    let err = read_request_limited(&mut head("/api/sandbox/file", 40 << 20).as_bytes(), 1 << 20, &guard).err().unwrap();
    assert!(err.downcast_ref::<BodyTooLarge>().is_none(), "guarded /api/sandbox/file keeps 48 MiB floor: {err}");
    let err = read_request_limited(&mut head("/api/chat", 280 << 20).as_bytes(), 300 << 20, &guard).err().unwrap();
    assert!(err.downcast_ref::<BodyTooLarge>().is_none(), "300 MiB cap raises /api/chat above 256 MiB: {err}");
    // Chunked body over limit reports at-least size, and usize-overflowing chunk header does not panic.
    let chunked = format!("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n{:x}\r\n", 1 << 20);
    let err = read_request_limited(&mut chunked.as_bytes(), 1 << 20, &guard).err().unwrap();
    let big = err.downcast_ref::<BodyTooLarge>().expect("chunked BodyTooLarge");
    assert_eq!((big.size, big.limit, big.chunked), (Some((1 << 20) + 5), 1 << 20, true));
    assert_eq!(err.to_string(), format!("body too large: at least {} bytes, limit {}", (1 << 20) + 5, 1 << 20));
    let overflow = format!("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\na\r\n{:x}\r\n", usize::MAX);
    let err = read_request_limited(&mut overflow.as_bytes(), 1 << 20, &guard).err().unwrap();
    let big = err.downcast_ref::<BodyTooLarge>().expect("overflow BodyTooLarge");
    assert_eq!((big.size, big.limit, big.chunked), (None, 1 << 20, true));
    assert_eq!(err.to_string(), format!("body too large: over limit {} bytes", 1 << 20));
}

/// `drain_before_close` delivers an early error reply to a synchronous client writing a multi-MiB body without RST,
/// and stops promptly once `max_bytes` or `idle` is reached.
#[test]
fn drain_before_close_delivers_early_reply_and_respects_caps() {
    use kitt_inference::serve::drain_before_close;
    use std::io::{Read, Write};
    use std::time::{Duration, Instant};

    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let payload = vec![b'a'; 10 << 20];
    let want = "HTTP/1.1 413 Content Too Large\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
    let srv = std::thread::spawn(move || {
        let (mut s, _) = l.accept().unwrap();
        let mut head = [0u8; 64];
        let _ = s.read(&mut head);
        s.write_all(want.as_bytes()).unwrap();
        s.flush().unwrap();
        drain_before_close(&s, 16 << 20, Duration::from_secs(3), Duration::from_millis(500));
    });
    let mut c = std::net::TcpStream::connect(addr).unwrap();
    c.write_all(&payload).unwrap();
    let mut got = String::new();
    c.read_to_string(&mut got).unwrap();
    drop(c);
    srv.join().unwrap();
    assert_eq!(got, want);

    // A silent peer that holds its socket open stops draining at `idle` rather than hanging.
    let l2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = l2.local_addr().unwrap();
    let _hold = std::net::TcpStream::connect(addr2).unwrap();
    let (s2, _) = l2.accept().unwrap();
    let t0 = Instant::now();
    drain_before_close(&s2, 1 << 20, Duration::from_secs(2), Duration::from_millis(120));
    assert!(t0.elapsed() < Duration::from_secs(1), "idle drain took {:?}", t0.elapsed());
}

/// An oversized POST body (both `Content-Length` and chunked) receives `413 Content Too Large` with size and limit in
/// both the response JSON and server log instead of an aborted connection, `--cors-origin` is preserved on `413`,
/// `--max-body` raises the limit, and `--max-body 0` is rejected at startup.
#[test]
fn serve_body_too_large_reaches_client_and_respects_max_body() {
    let test_state = TestState::new();
    use std::io::{Read, Write};

    // `--max-body 0` exits non-zero before loading a model.
    let bad = test_command(&test_state)
        .args(["serve", "--addr", "127.0.0.1:0", "--max-body", "0"])
        .output().unwrap();
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(!bad.status.success(), "--max-body 0 exited 0: {bad_err}");
    assert!(bad_err.contains("--max-body"), "--max-body 0 stderr: {bad_err}");

    let dir = std::env::temp_dir().join(format!("strata-serve-max-body-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let log_path = dir.join("stderr.log");
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = test_command(&test_state)
        .args(["serve", "--addr", &addr, "--cors-origin", "https://app.example", "--models-dir"]).arg(&dir)
        .stderr(std::fs::File::create(&log_path).unwrap()).spawn().unwrap();

    let wait_up = |a: &str| {
        for _ in 0..100 {
            if let Ok(mut c) = std::net::TcpStream::connect(a) {
                let _ = write!(c, "GET /health HTTP/1.1\r\nHost: {a}\r\nConnection: close\r\n\r\n");
                let mut s = String::new();
                if c.read_to_string(&mut s).is_ok() && s.starts_with("HTTP/1.1 ") { return; }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("server on {a} did not come up");
    };
    let send_raw = |a: &str, req: &[u8]| -> (String, String, String) {
        let mut c = std::net::TcpStream::connect(a).unwrap();
        c.write_all(req).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap_or((&s, ""));
        (head.lines().next().unwrap_or_default().to_string(), head.to_string(), body.to_string())
    };

    let big_body = format!(r#"{{"model":"x","messages":[{{"role":"user","content":"{}"}}]}}"#, "a".repeat(9 << 20));
    let expected_msg = format!("body too large: {} bytes, limit {}", big_body.len(), kitt_inference::serve::MAX_BODY);

    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        wait_up(&addr);
        // Full 9 MiB Content-Length POST written synchronously before reading the reply.
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nOrigin: https://app.example\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{big_body}",
            big_body.len()
        );
        let (status, head, body) = send_raw(&addr, raw.as_bytes());
        assert!(status.contains("413 Content Too Large"), "{status}\n{body}");
        assert!(head.contains("Access-Control-Allow-Origin: https://app.example"), "missing CORS on 413: {head}");
        assert!(body.contains(&expected_msg), "expected {expected_msg:?} in {body:?}");

        // Chunked 9 MiB POST also delivers 413 cleanly without ECONNRESET/EPIPE.
        let chunked = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{big_body}\r\n0\r\n\r\n",
            big_body.len()
        );
        let (status, _, body) = send_raw(&addr, chunked.as_bytes());
        assert!(status.contains("413 Content Too Large"), "{status}\n{body}");
        assert!(body.contains(&format!("body too large: at least {} bytes, limit {}", big_body.len(), kitt_inference::serve::MAX_BODY)), "{body:?}");
    }));
    let _ = p.kill();
    let _ = p.wait();
    let stderr = std::fs::read_to_string(&log_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    r.unwrap();
    assert!(stderr.contains(&expected_msg), "server log missing size/limit ({expected_msg:?}):\n{stderr}");

    // With `--max-body 10`, the same 9 MiB body reaches model validation.
    let dir2 = std::env::temp_dir().join(format!("strata-serve-max-body-raised-{}", std::process::id()));
    std::fs::create_dir_all(&dir2).unwrap();
    let addr2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p2 = test_command(&test_state)
        .args(["serve", "--addr", &addr2, "--max-body", "10", "--models-dir"]).arg(&dir2)
        .stderr(std::process::Stdio::null()).spawn().unwrap();
    let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        wait_up(&addr2);
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr2}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{big_body}",
            big_body.len()
        );
        let (status, _, body) = send_raw(&addr2, raw.as_bytes());
        assert!(status.contains("404"), "9 MiB body should pass --max-body 10: {status} {body}");
        assert!(body.contains("model_not_found"), "{status} {body}");
    }));
    let _ = p2.kill();
    let _ = p2.wait();
    let _ = std::fs::remove_dir_all(&dir2);
    r2.unwrap();
}

/// Headers that claim an 8 MB body (Content-Length, or a first chunk of 0x7a1200 bytes) and then nothing: the body
/// is read as it arrives, so no read asks the socket for the claimed size (a `read_exact` into a buffer of that size,
/// allocated and zeroed first, did) and the request fails.
#[test]
fn a_body_takes_memory_as_it_arrives() {
    use std::io::Read;
    /// Records the largest buffer it was asked to fill.
    struct Peak(std::io::Cursor<Vec<u8>>, usize);
    impl Read for Peak {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> { self.1 = self.1.max(b.len()); self.0.read(b) }
    }
    let peak = |head: &str| {
        let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{head}");
        let mut r = std::io::BufReader::new(Peak(std::io::Cursor::new(raw.into_bytes()), 0));
        assert!(read_request(&mut r).is_err(), "{head:?}");
        r.get_ref().1
    };
    let peaks = [peak("Content-Length: 8000000\r\n\r\n"), peak("Transfer-Encoding: chunked\r\n\r\n7a1200\r\n")];
    assert!(peaks.iter().all(|&p| p <= 64 << 10), "largest reads: {peaks:?}");
}

/// A body shorter than it claims fails as `read_exact` made it fail: an `io::Error` of kind `UnexpectedEof`, with a
/// `Content-Length` and inside a chunk.
#[test]
fn a_cut_off_body_is_an_unexpected_eof() {
    let kind = |raw: &str| read_request(&mut raw.as_bytes()).err().and_then(|e| e.downcast_ref::<std::io::Error>().map(|e| e.kind()));
    assert_eq!(kind("POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc"), Some(std::io::ErrorKind::UnexpectedEof));
    assert_eq!(kind("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab"), Some(std::io::ErrorKind::UnexpectedEof));
}

/// A whole request must arrive by its deadline, though each read may wait 30 s for the next byte: one body byte every
/// 100 ms against a deadline of 400 ms fails at the deadline with `TimedOut`, long before the 100 bytes are in. The
/// same request sent at once is read.
#[test]
fn a_request_that_trickles_in_fails_at_its_deadline() {
    use std::{io::Write, time::{Duration, Instant}};
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n";
    // The body one byte every `gap`; a zero gap sends the whole request in one write.
    let read = |gap: Duration| {
        std::thread::spawn(move || {
            let mut c = std::net::TcpStream::connect(addr).unwrap();
            c.set_nodelay(true).unwrap();
            if gap.is_zero() { c.write_all(&[&head[..], &[b'x'; 100]].concat()).unwrap(); return; }
            c.write_all(head).unwrap();
            // Until the server closes the connection.
            for _ in 0..100 { std::thread::sleep(gap); if c.write_all(b"x").is_err() { break; } }
        });
        let (s, _) = l.accept().unwrap();
        let t = Instant::now();
        let r = read_request(&mut std::io::BufReader::new(Deadline::new(&s, t + Duration::from_millis(400))));
        (r, t.elapsed())
    };
    let (r, took) = read(Duration::from_millis(100));
    let e = r.err().expect("the trickled request was read");
    assert_eq!(e.downcast_ref::<std::io::Error>().map(|e| e.kind()), Some(std::io::ErrorKind::TimedOut), "{e:#}");
    assert!(took < Duration::from_millis(1500), "failed after {took:?}");
    assert_eq!(read(Duration::ZERO).0.unwrap().body, [b'x'; 100]);
}

/// One at a time for the tests that load the whole model on the GPU: two do not fit in 12 GB.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// `serve --auto-unload 2` frees the model after two idle seconds and the next chat request
/// loads it again and is answered, with one slot and with two (the two serve loops). Model- and GPU-gated like
/// `serve_parallel_smoke`.
#[test]
fn serve_auto_unload_loads_again_on_a_chat() {
    let test_state = TestState::new();
    let Some(model) = std::env::var_os("KITT_INFERENCE_MODEL").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no KITT_INFERENCE_MODEL"); return
    };
    if !std::env::var("KITT_INFERENCE_TEST_BACKENDS").is_ok_and(|v| v.split(',').any(|b| b.trim().eq_ignore_ascii_case("cuda"))) {
        eprintln!("SKIP: KITT_INFERENCE_TEST_BACKENDS does not select cuda");
        return
    }
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::{Read, Write};
    for parallel in ["1", "2"] {
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = test_command(&test_state)
        .args(["serve", "--model"]).arg(&model)
        .args(["--gpu", "--backend", "cuda", "--ctx", "512", "--auto-unload", "2", "--parallel", parallel, "--addr", &addr])
        .spawn().unwrap();
    let send = |raw: String| -> String {
        let Ok(mut c) = std::net::TcpStream::connect(&addr) else { return String::new() };
        let _ = c.write_all(raw.as_bytes());
        let mut s = String::new();
        let _ = c.read_to_string(&mut s);
        s
    };
    let health = || send(format!("GET /v1/status HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"));
    let body = r#"{"messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":4}"#;
    let chat = || send(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
    // Poll status (which must not count as use) until `want` holds, for at most 300 s.
    let mut until = |want: &dyn Fn(&str) -> bool| (0..3000).any(|_| {
        if want(&health()) { return true; }
        assert!(p.try_wait().unwrap().is_none(), "server exited");
        std::thread::sleep(std::time::Duration::from_millis(100));
        false
    });
    let result = (|| -> Result<(String, String), String> {
        if !until(&|h| h.contains("\"state\":\"ready\"")) { return Err("server did not become healthy".into()) }
        let first = chat();
        if !until(&|h| h.contains("idle_unloaded")) { return Err("the model was not unloaded".into()) }
        let second = chat();
        if health().contains("idle_unloaded") { return Err("the model is still unloaded after a chat".into()) }
        Ok((first, second))
    })();
    #[cfg(unix)]
    let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
    let _ = p.kill();
    let _ = p.wait();
    let (first, second) = result.unwrap_or_else(|e| panic!("--parallel {parallel}: {e}"));
    for r in [first, second] { assert!(r.contains("200 OK") && r.contains("\"choices\""), "--parallel {parallel}: {r}"); }
    }
}

/// A stream with held text writes an SSE comment once its last write is 15 s old, and nothing before that.
#[test]
fn held_stream_writes_a_comment_after_15_seconds() {
    use kitt_inference::serve::held;
    use std::time::{Duration, Instant};
    let (mut out, mut last) = (Vec::new(), Instant::now());
    assert!(held(&mut out, &mut last) && out.is_empty());
    last = Instant::now().checked_sub(Duration::from_secs(16)).expect("uptime under 16 s");
    assert!(held(&mut out, &mut last));
    assert_eq!(out, b": keep-alive\n\n");
    assert!(held(&mut out, &mut last) && out.len() == 14, "the comment restarts the 15 s");
}

/// A stream whose prompt is still running gets an SSE comment at each interval and nothing after the prompt ends;
/// a request that is not a stream gets nothing.
#[test]
fn a_running_prompt_keeps_the_stream_alive() {
    use kitt_inference::serve::alive_every;
    use std::io::Read;
    use std::time::Duration;
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut peer = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
    let (c, _) = l.accept().unwrap();
    let work = || { std::thread::sleep(Duration::from_millis(330)); 7 };
    assert_eq!(alive_every(&c, None, work), 7);
    assert_eq!(alive_every(&c, Some(Duration::from_millis(100)), work), 7);
    std::thread::sleep(Duration::from_millis(250));
    drop(c);
    let mut got = String::new();
    peer.read_to_string(&mut got).unwrap();
    assert_eq!(got, ": keep-alive\n\n".repeat(3));
}

/// An image the server cannot use is answered with a 400 that names the reason, not a dropped connection: a model
/// served with `--mmproj none` gets an image in a chat request and in `/v1/messages/count_tokens`. Model-gated like
/// `serve_parallel_smoke`, but on the CPU: the request fails before the model runs.
#[test]
fn serve_answers_an_image_it_cannot_use_with_a_400() {
    let test_state = TestState::new();
    let Some(model) = std::env::var_os("KITT_INFERENCE_MODEL").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no KITT_INFERENCE_MODEL"); return
    };
    use std::io::{Read, Write};
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = test_command(&test_state)
        .args(["serve", "--model"]).arg(&model)
        .args(["--mmproj", "none", "--ctx", "512", "--addr", &addr])
        .spawn().unwrap();
    // The whole reply; empty when the server closes the connection without one.
    let send = |raw: String| -> String {
        let Ok(mut c) = std::net::TcpStream::connect(&addr) else { return String::new() };
        let _ = c.write_all(raw.as_bytes());
        let mut s = String::new();
        let _ = c.read_to_string(&mut s);
        s
    };
    let result = (|| -> Result<(), String> {
        // The listener opens before the model is loaded: wait until status is ready.
        for i in 0.. {
            if send(format!("GET /v1/status HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")).contains("\"state\":\"ready\"") { break; }
            if i == 3000 || p.try_wait().unwrap().is_some() { return Err("server exited, or not healthy within 300 s".into()) }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        // A 1x1 PNG, as an OpenAI `image_url` part and as an Anthropic `image` block.
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        let chat = serde_json::json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png}")}}]}], "max_tokens": 4});
        let count = serde_json::json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}]}]});
        // A video part gets the same answer: the missing projector, not the video.
        let video = serde_json::json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "What happens?"},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]}], "max_tokens": 4});
        for (path, body) in [("/v1/chat/completions", chat), ("/v1/chat/completions", video), ("/v1/messages/count_tokens", count)] {
            let body = body.to_string();
            let r = send(format!("POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
            if !r.starts_with("HTTP/1.1 400") || !r.contains("--mmproj") { return Err(format!("{path}: {r:?}")) }
        }
        Ok(())
    })();
    #[cfg(unix)]
    let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
    let _ = p.kill();
    let _ = p.wait();
    result.unwrap_or_else(|e| panic!("{e}"));
}

/// `POST /v1/vram`'s body: MiB to bytes, null or no key for the margin each device loaded with, anything else refused.
#[test]
fn parses_vram_reserve() {
    use kitt_inference::serve::vram_reserve_request as req;
    assert_eq!(req(br#"{"reserve_mib": 4096}"#).unwrap(), Some(4096 << 20));
    assert_eq!(req(br#"{"reserve_mib": 0}"#).unwrap(), Some(0));
    assert_eq!(req(br#"{"reserve_mib": null}"#).unwrap(), None);
    assert_eq!(req(b"{}").unwrap(), None);
    assert_eq!(req(br#"{"reserve_mib": 18446744073709551615}"#).unwrap(), Some(usize::MAX));
    for bad in [&br#"{"reserve_mib": -1}"#[..], br#"{"reserve_mib": 1.5}"#, br#"{"reserve_mib": "8000"}"#, br#"{"reserve_mib": true}"#, b"", b"not json"] {
        assert!(req(bad).is_err(), "{}", String::from_utf8_lossy(bad));
    }
}

/// Duplicate router sections are rejected and administrative routes are unavailable.
#[test]
fn serve_router_dedup_per_model_image_and_load_validation() {
    let test_state = TestState::new();
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("strata-serve-router-{}", std::process::id()));
    let cfg = dir.join("cfg");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&cfg).unwrap();
    for f in ["a.gguf", "b.gguf", "c.gguf"] { std::fs::write(dir.join(f), b"GGUFjunk").unwrap(); }

    // Duplicate-file check must catch `..` aliases for the same file on disk.
    let dup = cfg.join("dup.toml");
    std::fs::write(&dup, "[one]\nmodel = '../a.gguf'\n[two]\nmodel = '../cfg/../a.gguf'\n").unwrap();
    let out = test_command(&test_state)
        .args(["serve", "--router"]).arg(&dup).arg("--models-dir").arg(&dir).output().unwrap();
    assert!(!out.status.success(), "duplicate router file should be refused");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("one section per model file"), "{stderr}");

    let router = cfg.join("router.toml");
    std::fs::write(&router, format!(
        "[vision]\nmodel = '../a.gguf'\nmmproj = '{}'\ndevice = 0\n\n[big]\nmodel = '../b.gguf'\nmmproj = 'none'\ndevice = [0, 1]\n",
        dir.join("mmproj-fake.gguf").display()
    )).unwrap();
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let key = "root-0123456789abcdef";
    let mut p = test_command(&test_state)
        .args(["serve", "--router"]).arg(&router)
        .args(["--addr", &addr, "--api-key", key, "--models-dir"]).arg(&dir)
        .stderr(std::process::Stdio::null()).spawn().unwrap();
    let req = |method: &str, path: &str, body: &str| -> (String, serde_json::Value) {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None }))
            .expect("server up");
        write!(c, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap_or((&s, ""));
        (head.lines().next().unwrap_or_default().to_string(), serde_json::from_str(body).unwrap_or_default())
    };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert!(req("GET", "/api/models", "").0.contains("404"));
        assert!(req("POST", "/api/load", r#"{"model":"big"}"#).0.contains("404"));
        let (st, v) = req("GET", "/v1/models", "");
        assert!(st.contains("200") && v["data"] == serde_json::json!([]), "{st} {v}");
        let (st, h) = req("GET", "/health", "");
        assert!(st.contains("200") && h["status"] == "ok", "{st} {h}");
    }));
    let _ = p.kill();
    let _ = p.wait();
    let _ = std::fs::remove_dir_all(&dir);
    r.unwrap();
}

/// Naming a router section must not implicitly load its file, regardless of section order.
#[test]
fn serve_router_does_not_implicitly_load_a_named_model() {
    let test_state = TestState::new();
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    let dir = std::env::temp_dir().join(format!("strata-router-chat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let router = dir.join("router.toml");
    let legacy = "[legacy]\nmodel = 'fast.gguf'\n";
    let fast = "[fast]\nmodel = 'new.gguf'\n";
    for config in [[fast, legacy], [legacy, fast]] {
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["fast.gguf", "new.gguf"] { std::fs::write(dir.join(f), b"GGUFjunk").unwrap(); }
        std::fs::write(&router, config.concat()).unwrap();
        let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let key = "root-0123456789abcdef";
        let mut p = test_command(&test_state)
            .args(["serve", "--router"]).arg(&router).args(["--addr", &addr.to_string(), "--api-key", key, "--models-dir"]).arg(&dir)
            .stderr(std::process::Stdio::null()).spawn().unwrap();
        let result = std::panic::catch_unwind(|| {
            let mut c = (0..100).find_map(|_| TcpStream::connect_timeout(&addr, Duration::from_millis(100)).ok()
                .or_else(|| { std::thread::sleep(Duration::from_millis(50)); None })).expect("server up");
            c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            c.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
            let body = r#"{"model":"fast","messages":[{"role":"user","content":"Hello"}],"max_tokens":1}"#;
            write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut s = String::new();
            c.read_to_string(&mut s).unwrap();
            let (head, body) = s.split_once("\r\n\r\n").unwrap();
            let v: serde_json::Value = serde_json::from_str(body).unwrap();
            assert!(head.starts_with("HTTP/1.1 404 ") && v["error"]["code"] == "model_not_found", "{config:?}: {s}");
        });
        let _ = p.kill();
        let _ = p.wait();
        let _ = std::fs::remove_dir_all(&dir);
        result.unwrap();
    }
}

/// RFC 9110 media types are ASCII case-insensitive and exact (not prefix matches).
#[test]
fn content_type_matches_exact_media_type_case_insensitively() {
    let parse = |ct: &str| {
        let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: {ct}\r\nContent-Length: 2\r\n\r\n{{}}");
        read_request(&mut raw.as_bytes()).unwrap()
    };
    for ct in ["application/json", "Application/JSON", "APPLICATION/JSON; charset=utf-8", "application/json ; charset=UTF-8"] {
        let r = parse(ct);
        assert!(r.json && !r.form, "{ct}: json={} form={}", r.json, r.form);
    }
    for ct in ["application/json-patch+json", "application/jsonl", "text/plain"] {
        let r = parse(ct);
        assert!(!r.json && !r.form, "{ct}: json={} form={}", r.json, r.form);
    }
    let form = parse("Application/X-WWW-Form-Urlencoded; charset=UTF-8");
    assert!(!form.json && form.form);
}

/// Sampling parameters must stay finite and inside their documented range after casting to `f32`.
#[test]
fn chat_request_rejects_f32_overflow_underflow_and_endpoint_rounding() {
    let mk = |extra: &str| format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],{extra}}}"#);
    for extra in [
        r#""temperature": 1e39"#,
        r#""think_temperature": 1e39"#,
        r#""answer_temperature": 1e39"#,
        r#""top_p": 1e-50"#,
        r#""repeat_penalty": 1e-50"#,
        r#""dry_base": 1.00000001"#,
        // A value outside the request range must not round back into it.
        r#""top_p": 1.00000001"#,
        r#""repeat_penalty": 5.00000001"#,
        r#""temperature": -1e-50"#,
    ] {
        assert!(chat_request(mk(extra).as_bytes()).is_err(), "{extra} should be rejected");
    }
    let ok = chat_request(mk(r#""temperature": 0.0, "top_p": 1.0, "repeat_penalty": 5.0, "dry_base": 1.0001"#).as_bytes()).unwrap();
    assert_eq!(ok.temperature, Some(0.0));
    assert_eq!(ok.top_p, Some(1.0));
    assert_eq!(ok.repeat_penalty, Some(5.0));
    assert!(ok.dry_base.unwrap() > 1.0);
}

/// Inline `GET /slots` at `--parallel 1` distinguishes unloaded/loading/asleep (503), loaded CPU/own backend without
/// slot state (501), and loaded GPU slots (200 with live `is_processing` and customer-key filtering).
#[test]
fn inline_slots_reply_matches_model_state_and_owner_filter() {
    use kitt_inference::serve::{SlotSnapshot, Stats, inline_slots_reply};
    let admin = Who { name: "admin".into(), id: 0, admin: true };
    let owner7 = Who { name: "k7".into(), id: 7, admin: false };
    let owner9 = Who { name: "k9".into(), id: 9, admin: false };

    let (st, v) = inline_slots_reply(&Stats::default(), Some(&admin));
    assert_eq!(st, "503 Service Unavailable");
    assert_eq!(v["error"]["message"], "no model loaded");

    let mut loading = Stats::default();
    loading.unload(Some("m".into()));
    assert_eq!(inline_slots_reply(&loading, Some(&admin)).0, "503 Service Unavailable");

    let mut asleep = Stats::default();
    asleep.model = Some("m".into());
    asleep.unloaded = true;
    assert_eq!(inline_slots_reply(&asleep, Some(&admin)).0, "503 Service Unavailable");

    let mut cpu = Stats::default();
    cpu.model = Some("m".into());
    let (st, v) = inline_slots_reply(&cpu, Some(&admin));
    assert_eq!(st, "501 Not Implemented");
    assert_eq!(v["error"]["type"], "not_supported_error");

    let mut gpu = Stats::default();
    gpu.model = Some("m".into());
    gpu.busy = 1;
    gpu.slot_list = vec![SlotSnapshot {
        id: 0, n_ctx: 4096, is_processing: false, n_ctx_processed: 42,
        n_cache_tokens: 42, owner: 7, search_start: 0, n_evaluated_tokens: 0,
    }];
    let (st, v) = inline_slots_reply(&gpu, Some(&admin));
    assert_eq!(st, "200 OK");
    assert_eq!(v["n_slots"], 1);
    assert_eq!(v["slots"][0]["is_processing"], true);
    assert_eq!(v["slots"][0]["n_cache_tokens"], 42);

    let (st, v) = inline_slots_reply(&gpu, Some(&owner7));
    assert_eq!(st, "200 OK");
    assert_eq!(v["slots"].as_array().unwrap().len(), 1);

    let (st, v) = inline_slots_reply(&gpu, Some(&owner9));
    assert_eq!(st, "200 OK");
    assert!(v["slots"].as_array().unwrap().is_empty());
}

#[test]
fn tokenized_fixture_loads_and_sse_emits_timings_once_with_include_usage() {
    let test_state = TestState::new();
    use kitt_inference::{gguf::Gguf, model::Model, tokenizer::Tokenizer};
    use std::io::{Read, Write};

    let dir = std::env::temp_dir().join(format!("strata-p01-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("tiny.gguf");
    common::make_tokenized_qwen3(&gguf_path, 0);

    let g = Gguf::open(&gguf_path).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let sample = "<|im_start|>user\nHello 🚀 café!<|im_end|>\n";
    let ids = tok.encode(sample).unwrap();
    assert_eq!(tok.decode(&ids).unwrap(), sample);
    let _m = Model::load(&g).unwrap();

    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = test_command(&test_state)
        .args(["serve", "--addr", &addr, "--model"]).arg(&gguf_path)
        .args(["--ctx", "512", "--threads", "2"])
        .env("KITT_INFERENCE_WARMUP", "0")
        .env_remove("KITT_INFERENCE_API_KEY")
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();

    let req_http = |method: &str, path: &str, body: Option<&str>| -> (String, String) {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| {
            std::thread::sleep(std::time::Duration::from_millis(50));
            None
        })).expect("server up");
        let raw = match body {
            Some(b) => format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len()),
            None => format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\n\r\n"),
        };
        c.write_all(raw.as_bytes()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, resp_body) = s.split_once("\r\n\r\n").unwrap();
        (head.lines().next().unwrap().to_string(), resp_body.to_string())
    };

    // Wait until the model is ready.
    for _ in 0..100 {
        let (_, status) = req_http("GET", "/v1/status", None);
        if status.contains("\"state\":\"ready\"") { break; }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    let get_json = |path: &str| {
        let (status, body) = req_http("GET", path, None);
        assert!(status.contains("200"), "{status} {body}");
        serde_json::from_str::<serde_json::Value>(&body).unwrap()
    };
    let status = get_json("/v1/status");
    let props = get_json("/props");
    assert_eq!(status["state"], "ready");
    assert_eq!(status["loaded_model"], "tiny");
    assert_eq!(status["backend"], "cpu");
    assert_eq!(status["memory_placement"]["local_kv_gpu_layers"], 0);
    assert_eq!(status["memory_placement"]["mapped_weight_bytes"], 0);
    assert!(status["memory_placement"]["pinned_host_kv_bytes"].is_null());
    assert!(status["memory_placement"]["local_kv_host_layers"].as_u64().is_some_and(|n| n > 0));
    assert!(status["model_fingerprint"].is_string());
    assert_eq!(status["capabilities"], serde_json::json!(["sse", "full_chat", "grammar", "json_schema", "thinking"]));
    for key in ["state", "loaded_model", "backend", "device", "model_fingerprint", "capabilities", "memory_placement"] {
        assert_eq!(status[key], props[key], "{key}");
    }
    let model = get_json("/v1/models");
    let single_model = get_json("/v1/models/tiny");
    assert_eq!(model["data"][0]["loaded"], true);
    assert_eq!(single_model["loaded"], true);
    for key in ["model_fingerprint", "capabilities"] {
        assert_eq!(status[key], model["data"][0][key], "{key}");
        assert_eq!(status[key], single_model[key], "{key}");
    }

    // A stale client alias is rejected without changing the loaded model.
    let wrong = serde_json::json!({"model": "stale-alias", "messages": [{"role": "user", "content": "hi"}]}).to_string();
    let (rejected_status, rejected_body) = req_http("POST", "/v1/chat/completions", Some(&wrong));
    assert!(rejected_status.contains("404"), "{rejected_status} {rejected_body}");
    let mismatch: serde_json::Value = serde_json::from_str(&rejected_body).unwrap();
    assert_eq!(mismatch["error"]["code"], "model_not_found");
    assert_eq!(mismatch["error"]["available_model"], model["data"][0]["id"]);
    assert_eq!(mismatch["error"]["loaded"], true);
    assert_eq!(get_json("/v1/status")["loaded_model"], "tiny");

    let (status, doc) = req_http("GET", "/.well-known/oecp", None);
    assert!(status.contains("200"), "{status} {doc}");
    let cap: serde_json::Value = serde_json::from_str(&doc).unwrap();
    assert_eq!(cap["models"][0]["model_id"], "tiny");
    assert_eq!(cap["models"][0]["architecture"], "qwen3");
    assert_eq!(cap["models"][0]["max_context"], 512);
    assert_eq!(cap["models"][0]["tokenizer"]["vocab_size"], tok.vocab_size());
    assert_eq!(cap["models"][0]["tokenizer"]["probe_token_ids"], serde_json::json!(
        tok.encode_special("oecp tokenizer probe 0123456789 Αθήνα 東京 🚀\n\t", false).unwrap()));
    assert_eq!(cap["supported_levels"], serde_json::json!([]));

    let body = serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "OK"}],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true}
    }).to_string();
    let (status, sse_body) = req_http("POST", "/v1/chat/completions", Some(&body));
    assert!(status.contains("200"), "{status} {sse_body}");
    let mut timings_count = 0usize;
    let mut usage_count = 0usize;
    for line in sse_body.lines() {
        let Some(data) = line.strip_prefix("data: ") else { continue };
        if data == "[DONE]" { continue; }
        let v: serde_json::Value = serde_json::from_str(data).unwrap();
        assert!(v.get("system_fingerprint").is_some_and(|f| f.is_null()));
        if !v["timings"].is_null() { timings_count += 1; }
        if !v["usage"].is_null() { usage_count += 1; }
    }
    assert_eq!(timings_count, 1, "timings must be emitted exactly once: {sse_body}");
    assert_eq!(usage_count, 1, "usage must be emitted exactly once: {sse_body}");

    let completion = serde_json::json!({"model": "tiny", "prompt": "OK", "max_tokens": 1}).to_string();
    let (status, response) = req_http("POST", "/v1/completions", Some(&completion));
    assert!(status.contains("200"), "{status} {response}");
    let v: serde_json::Value = serde_json::from_str(&response).unwrap();
    assert!(v.get("system_fingerprint").is_some_and(|f| f.is_null()));

    let (st_stats, stats_body) = req_http("GET", "/metrics", None);
    assert!(st_stats.contains("200"), "{st_stats}");
    let encoded = stats_body.lines().find_map(|line| line.strip_prefix("kitt_inference_retokenized_tokens_total ").and_then(|v| v.parse::<u64>().ok())).unwrap();
    assert!(encoded > 0);
    let (status, doc) = req_http("GET", "/v1/oecp/stats", None);
    assert!(status.contains("200"), "{status} {doc}");
    let counts: serde_json::Value = serde_json::from_str(&doc).unwrap();
    let prom = |name: &str| stats_body.lines()
        .find_map(|line| line.strip_prefix(name).and_then(|v| v.parse::<u64>().ok())).unwrap();
    assert_eq!(counts["requests_total"], prom("kitt_inference_requests_total "));
    assert_eq!(counts["prefill_tokens_total"], prom("kitt_inference_prompt_tokens_total ").saturating_sub(prom("kitt_inference_cached_prompt_tokens_total ")));

    let create = serde_json::json!({"model": "tiny", "request_id": "create"}).to_string();
    let (status, response) = req_http("POST", "/v1/sessions", Some(&create));
    assert!(status.contains("201"), "{status} {response}");
    let created: serde_json::Value = serde_json::from_str(&response).unwrap();
    assert!(created["model_fingerprint"].as_str().is_some_and(|s| s.starts_with("sha256:")), "{created}");
    let id = created["id"].as_str().unwrap();
    let path = format!("/v1/sessions/{id}/generate");
    let body = serde_json::json!({"request_id": "turn-1", "base_revision": 0,
        "append": [{"role": "user", "content": "OK"}],
        "generation": {"max_tokens": 4, "temperature": 0}}).to_string();
    let (status, first) = req_http("POST", &path, Some(&body));
    assert!(status.contains("200"), "{status} {first}");
    let terminal = |s: &str| s.lines().filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
        .find(|event| event["committed"] == true).expect("committed terminal event");
    let committed = terminal(&first);
    assert_eq!(committed["revision"], 1);
    let requests = || {
        let (_, metrics) = req_http("GET", "/metrics", None);
        metrics.lines().find_map(|line| line.strip_prefix("kitt_inference_requests_total ")
            .and_then(|value| value.parse::<u64>().ok())).unwrap()
    };
    let before_replay = requests();
    let (status, replay) = req_http("POST", &path, Some(&body));
    assert!(status.contains("200"), "{status} {replay}");
    assert_eq!(terminal(&replay), committed);
    assert_eq!(requests(), before_replay, "replay must not count another inference");
    let stale = serde_json::json!({"request_id": "turn-2", "base_revision": 0,
        "append": [{"role": "user", "content": "more"}], "generation": {"max_tokens": 1}}).to_string();
    let (status, response) = req_http("POST", &path, Some(&stale));
    assert!(status.contains("409"), "{status} {response}");
    assert!(response.contains("revision_conflict"), "{response}");
    let next = serde_json::json!({"request_id": "turn-2", "base_revision": 1,
        "append": [{"role": "user", "content": "more"}], "generation": {"max_tokens": 1}}).to_string();
    let (status, response) = req_http("POST", &path, Some(&next));
    assert!(status.contains("200"), "{status} {response}");
    assert_eq!(terminal(&response)["revision"], 2);
    let reused = serde_json::json!({"request_id": "turn-1", "base_revision": 2,
        "append": [{"role": "user", "content": "different"}], "generation": {"max_tokens": 1}}).to_string();
    let (status, response) = req_http("POST", &path, Some(&reused));
    assert!(status.contains("409"), "{status} {response}");
    assert!(response.contains("request_id_reused"), "{response}");
    let delete_path = format!("/v1/sessions/{id}");
    assert!(req_http("DELETE", &delete_path, None).0.contains("200"));
    assert!(req_http("DELETE", &delete_path, None).0.contains("200"));

    // C01-C10: /props announces kitt-session/1 + model_fingerprint, quotas, UTF-8 fragmented SSE, cancel, KV isolation.
    let (p_status, p_body) = req_http("GET", "/props", None);
    assert!(p_status.contains("200"), "{p_status}");
    let props: serde_json::Value = serde_json::from_str(&p_body).unwrap();
    assert_eq!(props["session_protocols"], serde_json::json!(["kitt-session/1"]));
    assert!(props["model_fingerprint"].as_str().is_some_and(|s| s.starts_with("sha256:")), "{props}");

    // C09: Active session quota (8 per user) + DELETE frees quota + max_tokens bounds.
    let mut ids = Vec::new();
    for i in 0..8 {
        let body = serde_json::json!({"request_id": format!("q-{i}"), "model": "tiny"}).to_string();
        let (status, resp) = req_http("POST", "/v1/sessions", Some(&body));
        assert!(status.contains("201"), "{i}: {status} {resp}");
        let v: serde_json::Value = serde_json::from_str(&resp).unwrap();
        ids.push(v["id"].as_str().unwrap().to_string());
    }
    let ninth = serde_json::json!({"request_id": "q-9", "model": "tiny"}).to_string();
    let (status, resp) = req_http("POST", "/v1/sessions", Some(&ninth));
    assert!(status.contains("429"), "{status} {resp}");
    assert!(resp.contains("session_quota"), "{resp}");
    assert!(req_http("DELETE", &format!("/v1/sessions/{}", ids[7]), None).0.contains("200"));
    // C06: Generate on deleted session -> 410 session_expired.
    let after_del = serde_json::json!({"request_id": "after-del", "base_revision": 0,
        "append": [{"role": "user", "content": "hi"}], "generation": {"max_tokens": 2}}).to_string();
    let (status, resp) = req_http("POST", &format!("/v1/sessions/{}/generate", ids[7]), Some(&after_del));
    assert!(status.contains("410"), "{status} {resp}");
    assert!(resp.contains("session_expired"), "{resp}");

    let sid = &ids[0];
    let gen_path = format!("/v1/sessions/{sid}/generate");
    // C09: max_tokens=0 -> 400 invalid_request, max_tokens=2049 -> 413 session_limit.
    let zero = serde_json::json!({"request_id": "z", "base_revision": 0,
        "append": [{"role": "user", "content": "hi"}], "generation": {"max_tokens": 0}}).to_string();
    assert!(req_http("POST", &gen_path, Some(&zero)).0.contains("400"));
    let huge = serde_json::json!({"request_id": "h", "base_revision": 0,
        "append": [{"role": "user", "content": "hi"}], "generation": {"max_tokens": 2049}}).to_string();
    assert!(req_http("POST", &gen_path, Some(&huge)).0.contains("413"));

    // C10: Fragmented TCP writes + multibyte UTF-8 ("café 🚀 日本語") + replay.
    let utf8_body = serde_json::json!({"request_id": "utf8-1", "base_revision": 0,
        "append": [{"role": "user", "content": "café 🚀 日本語"}], "generation": {"max_tokens": 3, "temperature": 0}}).to_string();
    let mut s = std::net::TcpStream::connect(&addr).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
    let raw = format!("POST {gen_path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{utf8_body}", utf8_body.len());
    for chunk in raw.as_bytes().chunks(7) {
        s.write_all(chunk).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    let (_, body) = out.split_once("\r\n\r\n").unwrap_or(("", ""));
    let committed = terminal(body);
    assert_eq!(committed["revision"], 1);
    let (status, replay) = req_http("POST", &gen_path, Some(&utf8_body));
    assert!(status.contains("200"), "{status} {replay}");
    assert_eq!(terminal(&replay), committed);

    // C05: Cancel during generation -> no commit, revision stays 1.
    let cancel_req_id = "cancel-me";
    let gen_cancel = serde_json::json!({"request_id": cancel_req_id, "base_revision": 1,
        "append": [{"role": "user", "content": "stream long"}], "generation": {"max_tokens": 64, "temperature": 0}}).to_string();
    let gen_cancel_clone = gen_cancel.clone();
    let gen_path_clone = gen_path.clone();
    let addr_clone = addr.clone();
    let h = std::thread::spawn(move || {
        let mut s = std::net::TcpStream::connect(&addr_clone).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
        let raw = format!("POST {gen_path_clone} HTTP/1.1\r\nHost: {addr_clone}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{gen_cancel_clone}", gen_cancel_clone.len());
        s.write_all(raw.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    });
    std::thread::sleep(std::time::Duration::from_millis(5));
    let cancel_body = serde_json::json!({"request_id": cancel_req_id}).to_string();
    let (c_status, _) = req_http("POST", &format!("/v1/sessions/{sid}/cancel"), Some(&cancel_body));
    assert!(c_status.contains("202") || c_status.contains("200") || c_status.contains("409"), "{c_status}");
    let _stream_out = h.join().unwrap();

    // C08: KV isolation across sessions & stateless chat.
    let sid2 = &ids[1];
    let s2_body = serde_json::json!({"request_id": "s2-1", "base_revision": 0,
        "append": [{"role": "user", "content": "café 🚀 日本語"}], "generation": {"max_tokens": 3, "temperature": 0}}).to_string();
    let (status, resp) = req_http("POST", &format!("/v1/sessions/{sid2}/generate"), Some(&s2_body));
    assert!(status.contains("200"), "{status} {resp}");
    assert_eq!(terminal(&resp)["revision"], 1);
    let stateless = serde_json::json!({"model": "tiny", "messages": [{"role": "user", "content": "café 🚀 日本語"}], "max_tokens": 2}).to_string();
    let (status, _) = req_http("POST", "/v1/chat/completions", Some(&stateless));
    assert!(status.contains("200"), "{status}");

    for id in &ids[..7] {
        let _ = req_http("DELETE", &format!("/v1/sessions/{id}"), None);
    }

    let _ = p.kill();
    let _ = p.wait();
    let _ = std::fs::remove_dir_all(&dir);
}

// Native state transfer is opt-in, authenticated and never advertised on an unsupported backend.
struct HandoffServer {
    child: std::process::Child,
    addr: std::net::SocketAddr,
    _state: TestState,
}
const HANDOFF_ADMIN: &str = "handoff-admin-key-at-least-32-bytes";
const HANDOFF_CUSTOMER: &str = "customer-key-0123456789abcdef";
impl Drop for HandoffServer {
    fn drop(&mut self) { let _ = self.child.kill(); let _ = self.child.wait(); }
}
impl HandoffServer {
    fn start(model: Option<&std::path::Path>, gpu: bool) -> Self {
        let state = TestState::new();
        let keys = state.0.join("keys.txt");
        std::fs::write(&keys, format!("customer {HANDOFF_CUSTOMER}\n")).unwrap();
        let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let mut cmd = test_command(&state);
        cmd.args(["serve", "--addr", &addr.to_string(), "--state-handoff", "--api-key", HANDOFF_ADMIN,
            "--ctx", "512", "--threads", "2", "--mtp", "0", "--cache-ram", "64", "--api-keys"])
            .arg(keys).env("KITT_INFERENCE_WARMUP", "0");
        if let Some(path) = model { cmd.arg("--model").arg(path); }
        if gpu { cmd.args(["--gpu", "--backend", "cuda", "--kv", "f16"]); }
        let mut srv = Self { child: cmd.stderr(std::process::Stdio::null()).spawn().unwrap(), addr, _state: state };
        let start = std::time::Instant::now();
        loop {
            if let Some((status, body)) = srv.try_request("GET", "/v1/status", HANDOFF_ADMIN, None, None) {
                if status == 200 && (model.is_none() || body["state"] == "ready") { return srv; }
            }
            assert!(srv.child.try_wait().unwrap().is_none(), "handoff server exited during startup");
            assert!(start.elapsed() < std::time::Duration::from_secs(120), "server not ready");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
    fn try_request(&self, method: &str, path: &str, key: &str, body: Option<&serde_json::Value>, origin: Option<&str>) -> Option<(u16, serde_json::Value)> {
        let body = body.map_or(String::new(), |v| v.to_string());
        let origin = origin.map_or(String::new(), |v| format!("Origin: {v}\r\n"));
        let request = format!("{method} {path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\n{origin}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", self.addr, body.len());
        let (status, _, body) = self.wire_request(request.as_bytes(), b"")?;
        Some((status, serde_json::from_slice(&body).ok()?))
    }
    fn wire_request(&self, head: &[u8], body: &[u8]) -> Option<(u16, String, Vec<u8>)> {
        use std::io::{Read, Write};
        let mut c = std::net::TcpStream::connect(&self.addr).ok()?;
        c.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        c.write_all(head).ok()?;
        c.write_all(body).ok()?;
        let mut answer = Vec::new();
        c.read_to_end(&mut answer).ok()?;
        let end = answer.windows(4).position(|b| b == b"\r\n\r\n")?;
        let header = std::str::from_utf8(&answer[..end]).ok()?.to_owned();
        let status = header.split_whitespace().nth(1)?.parse().ok()?;
        Some((status, header, answer.split_off(end + 4)))
    }
    fn binary_request(&self, path: &str, media_type: &str, body: &[u8]) -> (u16, String, Vec<u8>) {
        let head = format!("POST /v1/kitt/state/{path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {HANDOFF_ADMIN}\r\nContent-Type: {media_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", self.addr, body.len());
        self.wire_request(head.as_bytes(), body).expect("handoff response")
    }
    fn req(&self, method: &str, path: &str, key: &str, body: Option<&serde_json::Value>) -> (u16, serde_json::Value) {
        self.try_request(method, path, key, body, None).expect("server response")
    }
}

#[test]
fn state_handoff_requires_strong_admin_key_and_one_slot() {
    let state = TestState::new();
    for args in [
        vec!["serve", "--state-handoff"],
        vec!["serve", "--state-handoff", "--api-key", "short"],
        vec!["serve", "--state-handoff", "--api-key", HANDOFF_ADMIN, "--parallel", "2"],
    ] {
        let out = test_command(&state).env_remove("KITT_INFERENCE_API_KEY").args(args).output().unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("--state-handoff"));
    }
}

#[test]
fn state_handoff_auth_and_unsupported_cpu() {
    use serde_json::json;
    let state = TestState::new();
    let model = state.0.join("tiny.gguf");
    common::make_tokenized_qwen3(&model, 0);
    let srv = HandoffServer::start(Some(&model), false);
    let (status, props) = srv.req("GET", "/props", HANDOFF_ADMIN, None);
    assert_eq!(status, 200);
    assert!(props["kitt_state_handoff"].is_null());
    let body = json!({"model":"tiny","model_fingerprint":props["model_fingerprint"],"slot":0});
    let path = "/v1/kitt/state/descriptor";
    assert_eq!(srv.req("POST", path, "wrong", Some(&body)).0, 401);
    assert_eq!(srv.req("POST", path, HANDOFF_CUSTOMER, Some(&body)).0, 401);
    assert_eq!(srv.try_request("POST", path, HANDOFF_ADMIN, Some(&body), Some("https://elsewhere.invalid")).unwrap().0, 400);
    let (status, response) = srv.req("POST", path, HANDOFF_ADMIN, Some(&body));
    assert_eq!(status, 501, "{response}");
    assert_eq!(response["error"]["code"], "state_handoff_unsupported");
    assert_eq!(srv.req("GET", path, HANDOFF_ADMIN, None).0, 404);
    let srv = HandoffServer::start(None, false);
    assert_eq!(srv.req("POST", path, HANDOFF_ADMIN, Some(&body)).0, 503);
}

#[test]
fn state_handoff_binary_checks_headers_before_reading_the_body() {
    use kitt_inference::serve::state_handoff::{BINARY_MEDIA_TYPE, BinaryMetadata};
    use serde_json::json;
    let state = TestState::new();
    let model = state.0.join("tiny.gguf");
    common::make_tokenized_qwen3(&model, 0);
    let srv = HandoffServer::start(Some(&model), false);
    let (_, props) = srv.req("GET", "/props", HANDOFF_ADMIN, None);
    let headers = |key, ty, extra| format!("POST /v1/kitt/state/import-binary HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {key}\r\nContent-Type: {ty}\r\n{extra}\r\n", srv.addr);
    let header_status = |key, media, extra| srv.wire_request(headers(key, media, extra).as_bytes(), b"").expect("early response without body").0;
    assert_eq!(header_status("wrong", BINARY_MEDIA_TYPE, "Content-Length: 100000\r\n"), 401);
    assert_eq!(header_status(HANDOFF_CUSTOMER, BINARY_MEDIA_TYPE, "Content-Length: 100000\r\n"), 401);
    assert_eq!(header_status(HANDOFF_ADMIN, BINARY_MEDIA_TYPE, "Origin: https://other.invalid\r\nOrigin:\r\nContent-Length: 100000\r\n"), 400);
    assert_eq!(header_status(HANDOFF_ADMIN, "application/json", "Content-Length: 100000\r\n"), 400);
    assert_eq!(header_status(HANDOFF_ADMIN, BINARY_MEDIA_TYPE, "Content-Encoding: gzip\r\nContent-Length: 100000\r\n"), 400);
    assert_eq!(header_status(HANDOFF_ADMIN, BINARY_MEDIA_TYPE, "Transfer-Encoding: chunked\r\n"), 400);
    assert_eq!(header_status(HANDOFF_ADMIN, BINARY_MEDIA_TYPE, "Content-Length: 9999999\r\n"), 413);
    let (status, head, bytes) = srv.binary_request("import-binary", BINARY_MEDIA_TYPE, b"not a binary state envelope");
    assert_eq!(status, 400);
    assert!(head.contains("Cache-Control: no-store"));
    assert_eq!(serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()["error"]["code"], "invalid_state_handoff_request");
    let state = b"KITTPC02\x01";
    let metadata = BinaryMetadata {
        model: "tiny".into(), model_fingerprint: props["model_fingerprint"].as_str().unwrap().into(),
        layout_fingerprint: "a".repeat(64), prefix_sha256: "b".repeat(64), state_bytes: state.len(),
    };
    let mut packet = metadata.header(state.len(), 1024).unwrap();
    packet.extend_from_slice(state);
    assert_eq!(srv.binary_request("import-binary", BINARY_MEDIA_TYPE, &packet).0, 501);
    let pull = json!({"model":"tiny", "model_fingerprint":props["model_fingerprint"],"slot":0,
        "layout_fingerprint":"a".repeat(64), "prefix_sha256":"b".repeat(64)});
    assert_eq!(srv.req("POST", "/v1/kitt/state/export-binary", HANDOFF_ADMIN, Some(&pull)).0, 501);
}

#[test]
fn state_handoff_gpu_prefill_export_import_decode_parity() {
    state_handoff_gpu_parity(false);
}

#[test]
fn state_handoff_gpu_binary_prefill_export_import_decode_parity() {
    state_handoff_gpu_parity(true);
}

fn state_handoff_gpu_parity(binary: bool) {
    use kitt_inference::serve::state_handoff::{BINARY_MEDIA_TYPE, BINARY_PROTOCOL, BinaryMetadata};
    use serde_json::json;
    if !std::env::var("KITT_INFERENCE_TEST_BACKENDS").is_ok_and(|b| b.split(',').any(|v| v.trim() == "cuda")) {
        eprintln!("SKIP: CUDA backend not selected");
        return;
    }
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let state = TestState::new();
    let model = state.0.join("tiny.gguf");
    common::make_tokenized_qwen3(&model, 0);
    let source = HandoffServer::start(Some(&model), true);
    let (status, props) = source.req("GET", "/props", HANDOFF_ADMIN, None);
    assert_eq!(status, 200);
    let layout = props["kitt_state_handoff"]["layout_fingerprint"].as_str().expect("eligible source");
    let common = json!({"model":"tiny","model_fingerprint":props["model_fingerprint"],"layout_fingerprint":layout,"slot":0});
    let mut prefill = common.clone();
    prefill["tokens"] = json!([1,2,3]);
    prefill["anchor"] = json!(4);
    if binary {
        assert_eq!(props["kitt_state_handoff"]["binary_transport"], BINARY_PROTOCOL);
        prefill["transport"] = json!(BINARY_PROTOCOL);
    }
    let (status, saved) = source.req("POST", "/v1/kitt/state/prefill", HANDOFF_ADMIN, Some(&prefill));
    assert_eq!(status, 200, "{saved}");
    assert_eq!(saved["tokens"], 3);
    let mut pull = common.clone();
    pull["prefix_sha256"] = saved["prefix_sha256"].clone();
    let (packet, legacy) = if binary {
        let (status, headers, packet) = source.binary_request("export-binary", "application/json", &serde_json::to_vec(&pull).unwrap());
        assert_eq!(status, 200);
        assert!(headers.contains(&format!("Content-Type: {BINARY_MEDIA_TYPE}")));
        assert!(headers.contains(&format!("Content-Length: {}", packet.len())));
        assert!(headers.contains("Cache-Control: no-store"));
        let (meta, state) = BinaryMetadata::parse(&packet, 32 << 20).unwrap();
        assert_eq!(meta.state_bytes, saved["state_bytes"].as_u64().unwrap() as usize);
        assert_eq!(meta.prefix_sha256, saved["prefix_sha256"].as_str().unwrap());
        assert!(state.starts_with(b"KITTPC02"));
        (packet, serde_json::Value::Null)
    } else {
        let (status, legacy) = source.req("POST", "/v1/kitt/state/export", HANDOFF_ADMIN, Some(&pull));
        assert_eq!(status, 200);
        (Vec::new(), legacy)
    };
    let mut decode = prefill.clone();
    decode.as_object_mut().unwrap().remove("transport");
    decode["prefix_sha256"] = saved["prefix_sha256"].clone();
    decode["max_tokens"] = json!(4);
    let (status, reference) = source.req("POST", "/v1/kitt/state/decode", HANDOFF_ADMIN, Some(&decode));
    assert_eq!(status, 200, "{reference}");
    assert_eq!(reference["cached_tokens"], 3);
    drop(source);

    let dest = HandoffServer::start(Some(&model), true);
    let (status, response) = dest.req("POST", "/v1/kitt/state/decode", HANDOFF_ADMIN, Some(&decode));
    assert_eq!(status, 409, "{response}"); // no cold fallback
    let (status, response) = if binary {
        let mut corrupt = packet.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        assert_eq!(dest.binary_request("import-binary", BINARY_MEDIA_TYPE, &corrupt).0, 409);
        assert_eq!(dest.req("POST", "/v1/kitt/state/decode", HANDOFF_ADMIN, Some(&decode)).0, 409);
        let (status, _, response) = dest.binary_request("import-binary", BINARY_MEDIA_TYPE, &packet);
        (status, serde_json::from_slice(&response).unwrap())
    } else {
        let mut push = pull.clone();
        push.as_object_mut().unwrap().remove("slot");
        push["state"] = legacy["state"].clone();
        dest.req("POST", "/v1/kitt/state/import", HANDOFF_ADMIN, Some(&push))
    };
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["imported_tokens"], 3);
    let mut wrong = decode.clone();
    wrong["prefix_sha256"] = json!("a".repeat(64));
    assert_eq!(dest.req("POST", "/v1/kitt/state/decode", HANDOFF_ADMIN, Some(&wrong)).0, 409);
    let (status, result) = dest.req("POST", "/v1/kitt/state/decode", HANDOFF_ADMIN, Some(&decode));
    assert_eq!(status, 200, "{result}");
    assert_eq!(result["cached_tokens"], 3);
    assert_eq!(result["token_ids"], reference["token_ids"]);
    drop(dest);
    // Independent cold, serial reference uses the actual CLI and the same
    // native device/layout. A warm-to-warm comparison alone is insufficient.
    let input = state.0.join("reference.json");
    let candidate = state.0.join("candidate.json");
    std::fs::write(&input, br#"{"prompt":[1,2,3,4],"max_tokens":4}"#).unwrap();
    std::fs::write(&candidate, serde_json::to_vec(&result).unwrap()).unwrap();
    let out = test_command(&state).args(["reference", "--model"]).arg(&model)
        .arg("--input").arg(&input).arg("--expect").arg(&candidate)
        .args(["--gpu", "--backend", "cuda", "--kv", "f16", "--ctx", "512", "--threads", "2", "--mtp", "0"])
        .output().unwrap();
    assert!(out.status.success(), "cold reference: {}", String::from_utf8_lossy(&out.stderr));
}
