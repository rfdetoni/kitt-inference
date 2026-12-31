//! Nemotron-H's native recurrent forward uses the same ChatML XML tool
//! protocol, sampler, stop handling and OpenAI reply framing as the main engine.
use crate::{chat::{Hold, Jinja, Msg, Template, Think}, gguf::Gguf, nemotron::{NemotronModel, NemotronState}, ops::Sampler, tokenizer::Tokenizer};
use anyhow::{Context, ensure};
use serde_json::json;
use std::{io::{BufRead, Write}, time::Instant};

pub const ARCH: &str = "nemotron_h_moe";
pub fn is_arch(g: &Gguf) -> bool { g.meta.get("general.architecture").and_then(|v| v.as_str()) == Some(ARCH) }

pub fn compile_template(g: &Gguf) -> anyhow::Result<Jinja> {
    let source = g.get("tokenizer.chat_template")?.as_str().context("Nemotron requires its embedded chat template")?;
    ensure!(source.contains("<|im_start|>") && source.contains("truncate_history_thinking") && source.contains("<function="), "unqualified Nemotron chat template");
    // The original tokenizer uses no automatic BOS for ChatML.
    Jinja::new("Nemotron GGUF", source.to_owned(), "", "", false)
}

/// Shared serial decoder contract for native host-state models.
pub trait SerialModel {
    type State;
    fn architecture(&self) -> &'static str;
    fn vocab(&self) -> usize;
    fn state(&self, ctx: usize) -> anyhow::Result<Self::State>;
    fn reset(st: &mut Self::State);
    fn private_archive(&self) -> bool { false }
    fn rewind(_st: &mut Self::State, _len: usize) -> anyhow::Result<bool> { Ok(false) }
    fn step(&self, token: u32, st: &mut Self::State) -> anyhow::Result<Vec<f32>>;
    fn prompt(&self, ids: &[u32], st: &mut Self::State) -> anyhow::Result<Vec<f32>>;
}
impl SerialModel for NemotronModel<'_> {
    type State = NemotronState;
    fn architecture(&self) -> &'static str { ARCH }
    fn vocab(&self) -> usize { self.cfg.n_vocab }
    fn state(&self, ctx: usize) -> anyhow::Result<Self::State> { self.new_state(ctx) }
    fn reset(st: &mut Self::State) { st.reset(); }
    fn step(&self, id: u32, st: &mut Self::State) -> anyhow::Result<Vec<f32>> { self.forward(id, st) }
    fn prompt(&self, ids: &[u32], st: &mut Self::State) -> anyhow::Result<Vec<f32>> { self.prefill(ids, st) }
}
fn render<M: SerialModel>(m: &M, j: &Jinja, msgs: &[Msg], tools: &[crate::chat::Json], think: bool, preserve: bool) -> anyhow::Result<String> {
    if m.architecture() == crate::mla_chat::ARCH {
        crate::mla_chat::render(j, msgs, tools, think, preserve)
    } else { j.render(msgs, tools, think, preserve, None, true) }
}
fn thinking(think: bool, prompt: &str) -> Think {
    Think::new(think && prompt.trim_end().ends_with("<think>"))
}
pub fn prefill<M: SerialModel>(m: &M, st: &mut M::State, ids: &[u32]) -> anyhow::Result<Vec<f32>> {
    ensure!(!ids.is_empty(), "cannot encode empty prompt");
    m.prompt(ids, st)
}

/// Fresh request state is deliberate: Mamba cannot rewind a token without
/// restoring its recurrent state, and prefix snapshots are not yet qualified.
pub fn decode<M: SerialModel>(m: &M, st: &mut M::State, tok: &Tokenizer, mut logits: Vec<f32>, n: usize,
    smp: &mut Sampler, mut emit: impl FnMut(&str) -> anyhow::Result<bool>) -> anyhow::Result<(usize, bool)> {
    let mut pending = vec![];
    let eos = tok.eos_ids();
    let end = tok.token_id("<|im_end|>");
    let mut count = 0;
    for i in 0..n {
        let id = smp.pick_mut(&mut logits)? as u32;
        if eos.contains(&id) || end == Some(id) { return Ok((count, true)); }
        count += 1;
        pending.push(id);
        let text = tok.decode(&pending)?;
        if !text.ends_with('\u{fffd}') {
            pending.clear();
            if emit(&text)? { return Ok((count, true)); }
        }
        if i + 1 < n { logits = m.step(id, st)?; }
    }
    if !pending.is_empty() { let _ = emit(&tok.decode(&pending)?)?; }
    Ok((count, false))
}

pub fn generate<M: SerialModel>(m: &M, tok: &Tokenizer, prompt: &str, ctx: usize, n: usize, mut smp: Sampler) -> anyhow::Result<()> {
    let ids = tok.encode_special(prompt, true)?;
    ensure!(ids.len() < ctx, "{}", crate::serve::too_long(ids.len(), ctx));
    let mut st = m.state(ctx)?;
    let logits = prefill(m, &mut st, &ids)?;
    decode(m, &mut st, tok, logits, n.min(ctx-ids.len()), &mut smp, |s| {
        print!("{s}"); std::io::stdout().flush()?; Ok(false)
    })?;
    println!();
    Ok(())
}

pub fn chat<M: SerialModel>(m: &M, tok: &Tokenizer, j: &Jinja, system: Option<String>, ctx: usize, n: usize,
    think: bool, preserve: bool, sampler: Sampler) -> anyhow::Result<()> {
    let mut msgs = Vec::new();
    if let Some(s) = system { msgs.push(Msg::new("system", &s)); }
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if line.trim() == "/exit" || line.trim() == "/quit" { break; }
        if line.trim() == "/reset" { msgs.retain(|m| m.role == "system"); continue; }
        msgs.push(Msg::new("user", &line));
        let prompt = render(m, j, &msgs, &[], think, preserve)?;
        let ids = tok.encode(&prompt)?;
        ensure!(ids.len() < ctx, "{}", crate::serve::too_long(ids.len(), ctx));
        let mut st = m.state(ctx)?;
        let logits = prefill(m, &mut st, &ids)?;
        let mut split = thinking(think, &prompt);
        let (mut reasoning, mut answer) = (String::new(), String::new());
        let mut sampler = sampler.clone();
        decode(m, &mut st, tok, logits, n.min(ctx-ids.len()), &mut sampler, |piece| {
            let (r, a) = split.feed(piece); reasoning += &r; answer += &a;
            print!("{a}"); std::io::stdout().flush()?; Ok(false)
        })?;
        let (r,a) = split.finish(); reasoning += &r; answer += &a; println!("{a}");
        let mut msg = Msg::new("assistant", &answer);
        msg.reasoning = (!reasoning.is_empty()).then_some(reasoning);
        msgs.push(msg);
    }
    Ok(())
}

pub fn serve<'a, M: SerialModel + 'a>(m: M, tok: &'a Tokenizer, name: &'a str, j: Jinja, ctx: usize,
    sampler: Sampler, think_default: bool, preserve_default: bool) -> anyhow::Result<crate::serve::Own<'a>> where M::State: 'a {
    let state = m.state(ctx)?;
    serve_with_state(m, state, tok, name, j, ctx, sampler, think_default, preserve_default)
}
pub(crate) fn serve_with_state<'a, M: SerialModel + 'a>(m: M, mut state: M::State, tok: &'a Tokenizer, name: &'a str, j: Jinja, ctx: usize,
    sampler: Sampler, think_default: bool, preserve_default: bool) -> anyhow::Result<crate::serve::Own<'a>> where M::State: 'a {
    ensure!(m.vocab() == tok.vocab_size(), "tokenizer size differs from head");
    let mut seq = 0u64;
    let mut previous_prompt = Vec::<u32>::new();
    let mut previous_owner = None;
    Ok(Box::new(move |c, q| {
        ensure!(!q.messages.iter().any(|m| !m.images.is_empty()), "native serial model is text-only");
        ensure!(q.thinking_budget.unwrap_or(0) == 0, "native serial model does not support forced thinking budget");
        ensure!(q.think_temperature.is_none() && q.answer_temperature.is_none(), "native serial phase-specific temperature not qualified");
        ensure!(q.messages.last().is_none_or(|m| m.role != "assistant"), "native serial assistant continuation not qualified");
        let think = q.think.unwrap_or_else(|| q.reasoning_effort.as_deref().map_or(think_default, |e| !matches!(e, "none" | "off" | "0")));
        let preserve = q.preserve_thinking.unwrap_or(preserve_default);
        let tools = if q.tool_calls { &q.tools[..] } else { &[] };
        let prompt = render(&m, &j, &q.messages, tools, think, preserve)?;
        let ids = tok.encode(&prompt)?;
        ensure!(ids.len() < ctx, "{}", crate::serve::too_long(ids.len(), ctx));
        let mut smp = sampler.clone();
        if let Some(v) = q.temperature { smp.temp = v; }
        if let Some(v) = q.top_k { smp.top_k = v; }
        if let Some(v) = q.top_p { smp.top_p = v; }
        if let Some(v) = q.min_p { smp.min_p = v; }
        if let Some(v) = q.seed { smp.rng = v.max(1); }
        if let Some(v) = q.presence_penalty { smp.presence = v; }
        if let Some(v) = q.frequency_penalty { smp.frequency = v; }
        if let Some(v) = q.repeat_penalty { smp.repeat = v; }
        if let Some(v) = q.penalty_last_n { smp.last_n = v; }
        if let Some(v) = q.dry_multiplier { smp.dry_mult = v; }
        if let Some(v) = q.dry_base { smp.dry_base = v; }
        if let Some(v) = q.dry_allowed_length { smp.dry_allowed = v; }
        smp.limit = crate::grammar::Constraint::new(q, tok)?;
        let t = Instant::now();
        if q.cache_owner.is_none() || previous_owner != q.cache_owner {
            previous_prompt.clear();
            if m.private_archive() && (previous_owner.is_some() || q.cache_owner.is_none()) { state=m.state(ctx)?; }
        }
        previous_owner=q.cache_owner;
        let common = previous_prompt.iter().zip(&ids).take_while(|(a,b)| a == b).count().min(ids.len()-1);
        previous_prompt.clear();
        let cached = if common > 0 && M::rewind(&mut state, common)? { common } else { M::reset(&mut state); 0 };
        let logits = crate::serve::alive(c, q.stream && q.head_sent, || prefill(&m, &mut state, &ids[cached..]))?;
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(ctx-ids.len());
        seq = seq.wrapping_add(1);
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object":"chat.completion.chunk","model":name,"choices":[{"index":0,"delta":d,"finish_reason":fin}]});
        if q.stream && !q.head_sent { write!(c, "{}", crate::serve::sse_head(c))?; }
        let mut parts = thinking(think, &prompt);
        let mut hold = Hold::new(!tools.is_empty(), q.stop.clone());
        let mut reasoning = String::new();
        let mut alive = Instant::now();
        let mut send = |r: String, a: String| -> anyhow::Result<bool> {
            reasoning += &r;
            if q.stream && !r.is_empty() { write!(c,"data: {}\n\n",chunk(json!({"reasoning_content":r}),None))?; }
            let visible = hold.push(&a);
            if q.stream && !visible.is_empty() { write!(c,"data: {}\n\n",chunk(json!({"content":visible}),None))?; }
            if q.stream && visible.is_empty() && !crate::serve::held(c, &mut alive) { return Ok(true); }
            Ok(hold.stopped)
        };
        let result = decode(&m, &mut state, tok, logits, n, &mut smp, |p| { let (r,a)=parts.feed(p); send(r,a) });
        let (r,a) = parts.finish();
        let finish_send = send(r,a);
        drop(send);
        if result.is_ok() && finish_send.is_ok() && M::rewind(&mut state, ids.len())? {
            previous_prompt.extend_from_slice(&ids);
        } else { M::reset(&mut state); }
        let (count, stopped) = match result.and_then(|res| finish_send.map(|_| res)) {
            Ok(res) => res,
            Err(err) if q.stream => {
                let _ = write!(c, "data: {}\n\n", json!({"error":{"type":"server_error","message":format!("{err:#}")}}));
                return Ok(crate::serve::Done { prompt:ids.len(), cached, completion:0, prefill_s, finish:"error", drafts:None });
            }
            Err(err) => return Err(err),
        };
        // Parse only complete calls from the answer phase, never from reasoning.
        let parsed = (!tools.is_empty()).then(|| {
            if m.architecture() == crate::mla_chat::ARCH { crate::mla_chat::parse_calls(&hold.text, tools) }
            else { Template::Xml.parse_calls(&hold.text, tools) }
        }).flatten();
        let (content, calls) = parsed.unwrap_or_else(|| (hold.text.clone(), vec![]));
        let finish = if !calls.is_empty() { "tool_calls" } else if stopped || hold.stopped { "stop" } else { "length" };
        let done = crate::serve::Done { prompt: ids.len(), cached, completion: count, prefill_s, finish, drafts: None };
        let usage = json!({"prompt_tokens":ids.len(),"completion_tokens":count,"total_tokens":ids.len()+count,"prompt_tokens_details":{"cached_tokens":cached}});
        let calls: Vec<_> = calls.into_iter().enumerate().map(|(i,(name,args))| {
            let mut v = json!({"id":format!("call_{seq}_{i}"),"type":"function","function":{"name":name,"arguments":args}});
            if q.stream { v["index"] = i.into(); } v
        }).collect();
        if q.stream {
            let stream_finish = (|| -> anyhow::Result<()> {
            let rest = hold.rest_of(&content);
            if !rest.is_empty() { write!(c,"data: {}\n\n",chunk(json!({"content":rest}),None))?; }
            if !calls.is_empty() { write!(c,"data: {}\n\n",chunk(json!({"tool_calls":calls}),None))?; }
            let mut last = chunk(json!({}), Some(finish)); last["usage"]=usage.clone(); last["timings"]=done.timings(t);
            write!(c,"data: {last}\n\n")?;
            if q.include_usage { write!(c,"data: {}\n\n",json!({"object":"chat.completion.chunk","model":name,"choices":[],"usage":usage}))?; }
            write!(c,"data: [DONE]\n\n")?;
            Ok(())
            })();
            if stream_finish.is_err() { return Ok(crate::serve::Done { finish:"cut", ..done }); }
        } else {
            let mut msg = json!({"role":"assistant","content":content});
            if !reasoning.is_empty() { msg["reasoning_content"]=reasoning.into(); }
            if !calls.is_empty() { msg["tool_calls"]=calls.into(); }
            crate::serve::send(c,"200 OK","application/json",&json!({"object":"chat.completion","model":name,"choices":[{"index":0,"message":msg,"finish_reason":finish}],"usage":usage,"timings":done.timings(t)}).to_string());
        }
        Ok(done)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn template() -> Jinja {
        // NVIDIA Nemotron-Labs-Cascade-3-30B-A3B chat_template.jinja,
        // OpenMDW-1.1, initial model revision 6598d93.
        Jinja::new("Nemotron GGUF", include_str!("../tests/fixtures/nemotron-cascade3-chat-template.jinja").into(), "", "", false).unwrap()
    }
    #[test]
    fn official_chatml_thinking_switch_and_history() {
        let j = template();
        let msgs = [Msg::new("user","Hello")];
        assert_eq!(j.render(&msgs,&[],true,true,None,true).unwrap(),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>");
        assert!(j.render(&msgs,&[],false,true,None,true).unwrap().ends_with("<think></think>"));
        let mut a = Msg::new("assistant","answer");a.reasoning=Some("old reasoning".into());
        let msgs = [Msg::new("user","Hello"),a,Msg::new("user","again")];
        assert!(j.render(&msgs,&[],true,true,None,true).unwrap().contains("old reasoning"));
        let stripped = j.render(&msgs,&[],true,false,None,true).unwrap();
        assert!(!stripped.contains("old reasoning"));assert!(stripped.contains("answer"));
    }
    #[test]
    fn official_template_tools_and_reasoning_boundary() {
        let j = template();
        let tools = [serde_json::from_str(r#"{"type":"function","function":{"name":"ping","description":"ping","parameters":{"type":"object","properties":{"host":{"type":"string"}},"required":["host"]}}}"#).unwrap()];
        let prompt = j.render(&[Msg::new("user","ping")],&tools,true,true,None,true).unwrap();
        assert!(prompt.contains("<name>ping</name>"));
        let call = "<tool_call>\n<function=ping>\n<parameter=host>\nlocalhost\n</parameter>\n</function>\n</tool_call>";
        let mut think=Think::new(true);
        let (r,a)=think.feed(&format!("{call}</think>{call}"));
        assert_eq!(r,call);
        let parsed = Template::Xml.parse_calls(&a,&tools).unwrap().1;
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "ping");
        assert_eq!(serde_json::from_str::<serde_json::Value>(&parsed[0].1).unwrap(), json!({"host":"localhost"}));
        assert!(Template::Xml.parse_calls("<tool_call>",&tools).is_none());
    }
}
