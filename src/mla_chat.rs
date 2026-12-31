//! Youtu's native chat protocol over the shared serial decoder.
use crate::{chat::{Jinja, Json, Msg, Template}, gguf::Gguf, mla_model::{MlaModel, MlaState}, nemotron_chat::SerialModel};
use anyhow::{Context, ensure};
pub const ARCH: &str = "deepseek2";
pub fn is_arch(g: &Gguf) -> bool { crate::mla_model::is_youtu(g) }
pub use crate::nemotron_chat::{chat, decode, generate, prefill};
impl SerialModel for MlaModel<'_> {
    type State = MlaState;
    fn architecture(&self) -> &'static str { ARCH }
    fn vocab(&self) -> usize { self.cfg.n_vocab }
    fn state(&self, ctx: usize) -> anyhow::Result<Self::State> { self.new_state(ctx) }
    fn reset(st: &mut Self::State) { st.reset(); }
    fn private_archive(&self) -> bool { self.has_private_archive() }
    fn rewind(st: &mut Self::State, len: usize) -> anyhow::Result<bool> { st.truncate(len)?; Ok(true) }
    fn step(&self, id: u32, st: &mut Self::State) -> anyhow::Result<Vec<f32>> { self.forward(id, st) }
    fn prompt(&self, ids: &[u32], st: &mut Self::State) -> anyhow::Result<Vec<f32>> { self.prefill(ids, st) }
}
pub fn serve<'a>(m: MlaModel<'a>, tok: &'a crate::tokenizer::Tokenizer, name: &'a str, j: Jinja, ctx: usize,
    sampler: crate::ops::Sampler, think_default: bool, preserve_default: bool) -> anyhow::Result<(crate::serve::Own<'a>, usize)> {
    let state = m.new_state(ctx)?;
    let gpu_layers = state.gpu_layers();
    let handler = crate::nemotron_chat::serve_with_state(m, state, tok, name, j, ctx, sampler, think_default, preserve_default)?;
    Ok((handler, gpu_layers))
}
pub fn compile_template(g: &Gguf) -> anyhow::Result<Jinja> {
    let source = g.get("tokenizer.chat_template")?.as_str().context("Youtu requires embedded chat template")?;
    ensure!(source.contains("<|User|>") && source.contains("<|Assistant|>") && source.contains("<tool_call>") && source.contains("enable_thinking") && source.contains("forced_thinking"), "unqualified Youtu chat template");
    let tokens = g.get("tokenizer.ggml.tokens")?.as_arr().context("Youtu tokenizer tokens")?;
    let token = |key: &str| -> anyhow::Result<&str> {
        let id = g.get(key)?.as_u64().context("Youtu special token ID")?;
        tokens.get(usize::try_from(id)?).and_then(|v| v.as_str()).context("Youtu special token")
    };
    Jinja::new("Youtu GGUF", source.to_owned(), token("tokenizer.ggml.bos_token_id")?, token("tokenizer.ggml.eos_token_id")?, false)
}
/// Youtu's published template receives reasoning inline in assistant content,
/// not in a separate reasoning_content field.
pub fn render(j: &Jinja, msgs: &[Msg], tools: &[Json], think: bool, preserve: bool) -> anyhow::Result<String> {
    let msgs: Vec<_> = msgs.iter().cloned().map(|mut m| {
        if m.role == "assistant" && let Some(r) = m.reasoning.take().filter(|r| !r.is_empty()) {
            if preserve && !m.content.contains("</think>") { m.content = format!("<think>\n{r}\n</think>\n\n{}", m.content); }
        }
        m
    }).collect();
    let mut prompt = j.render(&msgs, tools, think, preserve, None, true)?;
    // The official Jinja template leaves forced_thinking undefined unless
    // requested; its explicit true branch appends exactly this prefix.
    if think && prompt.ends_with("<|Assistant|>") { prompt.push_str("<think>\n"); }
    Ok(prompt)
}
/// Tool calls are JSON frames and may only name a declared function.
pub fn parse_calls(text: &str, tools: &[Json]) -> Option<(String, Vec<(String, String)>)> {
    let (content, calls) = Template::Json {reasoning:true,hybrid:true}.parse_calls(text, tools)?;
    if calls.iter().all(|(name,args)| tools.iter().any(|t| t.get("function").get("name").as_str() == Some(name.as_str()))
        && serde_json::from_str::<serde_json::Value>(args).is_ok_and(|v| v.is_object())) {
        Some((content,calls))
    } else { None }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unsupported_deepseek2_is_not_youtu() -> anyhow::Result<()> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes()); bytes.extend(value.as_bytes());
        }
        string(&mut bytes,"general.architecture"); bytes.extend(8u32.to_le_bytes()); string(&mut bytes,ARCH);
        string(&mut bytes,"t"); bytes.extend(1u32.to_le_bytes()); bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes()); bytes.extend(0u64.to_le_bytes());
        while bytes.len()%32 != 0 { bytes.push(0); } bytes.extend(0f32.to_le_bytes());
        let path = std::env::temp_dir().join(format!("kitt-youtu-unsupported-{}.gguf",std::process::id()));
        std::fs::write(&path,bytes)?;
        let g = Gguf::open(&path);
        let result = g.map(|g| {
            assert!(!is_arch(&g));
            assert!(MlaModel::load(&g).is_err());
        });
        std::fs::remove_file(&path)?;
        result
    }
    #[test]
    fn json_calls_are_declared_and_complete() {
        let tools = [serde_json::from_str(r#"{"type":"function","function":{"name":"ping"}}"#).unwrap()];
        assert!(parse_calls(r#"<tool_call>{"name":"ping","arguments":{"host":"localhost"}}</tool_call>"#, &tools).is_some());
        assert!(parse_calls(r#"<tool_call>{"name":"unlisted","arguments":{}}</tool_call>"#, &tools).is_none());
        assert!(parse_calls(r#"<tool_call>{"name":"ping","arguments":{}}"#, &tools).is_none());
    }
}

#[cfg(test)]
mod real_template {
    use super::*;
    #[test]
    #[ignore = "requires pinned official Youtu Q8_0 GGUF"]
    fn official_template_and_tokenizer() -> anyhow::Result<()> {
        let path = std::env::var("KITT_YOUTU_GGUF")?;
        let g = Gguf::open(std::path::Path::new(&path))?;
        let j = compile_template(&g)?;
        let t = crate::tokenizer::Tokenizer::from_gguf(&g)?;
        let msgs = [Msg::new("user","Olá!")];
        let on = render(&j,&msgs,&[],true,false)?;
        let off = render(&j,&msgs,&[],false,false)?;
        assert_eq!(on,"<|begin_of_text|><|User|>Olá!<|Assistant|><think>\n");
        assert_eq!(off,"<|begin_of_text|><|User|>Olá!<|Assistant|><think>\n\n</think>\n\n");
        assert_eq!(t.encode(&on)?.first().copied(), Some(128000));
        assert_eq!(t.eos_ids()[0],128001);
        let tools = [serde_json::from_str(r#"{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}"#)?];
        let p = render(&j,&msgs,&tools,true,false)?;
        assert!(p.contains("<|begin_of_tool_description|>"));
        assert!(p.contains("\"name\": \"ping\""));
        Ok(())
    }
}
