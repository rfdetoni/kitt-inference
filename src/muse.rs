//! Muse Spark Open reply framing. Translate complete ATEM calls to the engine's
//! canonical JSON tool-call format; stream only text from recognized recipients.

use crate::chat::Json;
use anyhow::{Context, ensure};

const START: &str = "<|start|>assistant";
const MESSAGE: &str = "<|message|>";
const END: &str = "<|eom|>";
// Internal boundary, never forwarded from ordinary model text.
pub const CALL_TAG: &str = "\0kitt_muse_call\0";
const MAX_TOOL_BYTES: usize = 8 * 1024 * 1024;

#[derive(Default)]
pub struct Output {
    pending: String,
    recipient: Option<String>,
    tool_body: String,
    reasoning: bool,
    visible: bool,
}

impl Output {
    pub fn push(&mut self, piece: &str, tools: &[Json], final_piece: bool) -> anyhow::Result<String> {
        // A model cannot impersonate the host-generated call boundary.
        if piece.contains('\0') { self.pending.extend(piece.chars().filter(|&c| c != '\0')); }
        else { self.pending.push_str(piece); }
        let mut out = String::new();
        loop {
            if self.recipient.is_none() {
                let Some((header, rest)) = self.pending.split_once(MESSAGE) else {
                    ensure!(self.pending.len() <= 1024, "invalid Muse assistant header");
                    if final_piece { self.pending.clear(); }
                    break;
                };
                let header = header.trim().strip_prefix(START).unwrap_or(header.trim()).trim();
                let recipient = header.strip_prefix("to=").context("missing Muse assistant recipient")?.trim();
                let recipient = recipient.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(recipient);
                ensure!(!recipient.is_empty() && !recipient.contains(char::is_whitespace), "invalid Muse recipient");
                let recipient = recipient.to_owned();
                self.recipient = Some(recipient.clone());
                self.pending = rest.to_string();
                if recipient == "self" && !self.visible && !self.reasoning {
                    out.push_str("<think>");
                    self.reasoning = true;
                } else if recipient != "self" {
                    if self.reasoning { out.push_str("</think>"); self.reasoning = false; }
                    self.visible = true;
                }
            }
            let end = self.pending.find(END);
            let keep = (1..END.len()).rev().find(|&n| self.pending.ends_with(&END[..n])).unwrap_or(0);
            let cut = end.unwrap_or_else(|| if final_piece { self.pending.len() } else { self.pending.len() - keep });
            let body: String = self.pending.drain(..cut).collect();
            let recipient = self.recipient.as_deref().context("missing Muse recipient")?;
            match recipient {
                "self" if self.reasoning => out.push_str(&body),
                "self" => {}, // the API's reasoning field is a leading phase, not late commentary
                "user" | "commentary" => out.push_str(&body),
                _ => {
                    ensure!(self.tool_body.len().saturating_add(body.len()) <= MAX_TOOL_BYTES, "Muse tool frame exceeds limit");
                    self.tool_body.push_str(&body);
                    if end.is_some() || final_piece {
                        if let Some(calls) = atem_calls(recipient, &self.tool_body, tools) {
                            for call in calls {
                                out.push_str(CALL_TAG);
                                out.push_str(&call);
                                out.push_str("</tool_call>");
                            }
                        }
                        self.tool_body.clear();
                    }
                }
            }
            if end.is_some() {
                self.pending.drain(..END.len());
                self.recipient = None;
                continue;
            }
            break;
        }
        Ok(out)
    }
}

/// Meta's template contains namespaced examples even for a flat OpenAI tool list.
/// Rewrite only the exact known built-in examples, never the rendered conversation.
pub fn flat_example_template(source: &str) -> Option<String> {
    const OLD: &str = "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)";
    if source.matches(OLD).count() != 1 { return None; }
    let mut out = source.replace(OLD, "(These tools have no namespace. Use each function name exactly as declared.)");
    for index in [1, 2] {
        for prefix in ["to=", "<atem:invoke name=\""] {
            let old = format!("{prefix}example_tool_name_{index}.example_function_name_{index}");
            if out.matches(&old).count() != 1 { return None; }
            out = out.replace(&old, &format!("{prefix}example_function_name_{index}"));
        }
    }
    Some(out)
}

pub fn flat_tools(tools: &[Json]) -> bool {
    !tools.is_empty() && tools.iter().all(|t| {
        t.get("type").as_str() != Some("namespace") && t.get("function").get("name").as_str()
            .is_some_and(|name| !name.is_empty() && !name.contains('.'))
    })
}

// Match exact declarations first; an unqualified alias is legal only when unique.
fn resolve_tool<'a>(name: &str, tools: &'a [Json]) -> Option<(&'a str, &'a Json)> {
    let funcs = || tools.iter().filter(|t| matches!(t.get("type").as_str(), Some("function") | None))
        .map(|t| t.get("function")).filter_map(|f| Some((f.get("name").as_str()?, f)));
    let unique = |mut matches: Vec<(&'a str, &'a Json)>| (matches.len() == 1).then(|| matches.pop()).flatten();
    let exact: Vec<_> = funcs().filter(|(n, _)| *n == name).collect();
    if !exact.is_empty() { return unique(exact); }
    if name.contains('.') { return None; }
    unique(funcs().filter(|(n, _)| n.rsplit_once('.').is_some_and(|(_, alias)| alias == name)).collect())
}

fn named_tag<'a>(text: &'a str, tag: &str) -> Option<(&'a str, &'a str)> {
    let rest = text.strip_prefix(tag)?;
    if !rest.starts_with(char::is_whitespace) { return None; }
    let (name, tail) = rest.trim_start().strip_prefix("name=")?.split_once('>')?;
    let name = name.trim();
    let name = if name.starts_with('"') { name.strip_prefix('"')?.strip_suffix('"')? }
        else if name.starts_with('\'') { name.strip_prefix('\'')?.strip_suffix('\'')? }
        else { name };
    if name.is_empty() || name.contains(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '\'')) { return None; }
    Some((name, tail))
}

// ATEM is not XML. Typed structured parameters use JSON, preserving delimiters in JSON strings.
// Raw strings can contain an apparent closing tag unless it is followed by the next structural tag.
fn parameter<'a>(text: &'a str, typ: Option<&str>) -> Option<(serde_json::Value, &'a str)> {
    const CLOSE: &str = "</atem:parameter>";
    if typ.is_some_and(|t| t != "string") {
        // Identify the closing tag outside JSON strings in a single pass. Escaped quotes
        // and raw tag-like text inside JSON strings cannot terminate the argument.
        let (mut quoted, mut escaped) = (false, false);
        let mut close = None;
        for (i, byte) in text.bytes().enumerate() {
            if quoted {
                if escaped { escaped = false; }
                else if byte == b'\\' { escaped = true; }
                else if byte == b'"' { quoted = false; }
            } else if byte == b'"' { quoted = true; }
            else if byte == b'<' && text[i..].starts_with(CLOSE) { close = Some(i); break; }
        }
        let i = close?;
        let value: serde_json::Value = serde_json::from_str(&text[..i]).ok()?;
        let tail = &text[i + CLOSE.len()..];
        let valid = match typ? {
            "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
            "number" => value.is_number(), "boolean" => value.is_boolean(), "array" => value.is_array(),
            "object" => value.is_object(), "null" => value.is_null(), _ => true,
        };
        return valid.then_some((value, tail));
    }
    let (i, _) = text.match_indices(CLOSE).find(|(i, _)| {
        let next = text[*i + CLOSE.len()..].trim_start();
        next.starts_with("<atem:parameter") || next.starts_with("</atem:invoke>")
    })?;
    let value = &text[..i];
    let v = if typ == Some("string") { serde_json::Value::String(value.into()) }
        else { serde_json::from_str(value).unwrap_or_else(|_| serde_json::Value::String(value.into())) };
    Some((v, &text[i + CLOSE.len()..]))
}

// Every invocation must resolve to the declared recipient; malformed or partial frames never produce calls.
fn atem_calls(recipient: &str, text: &str, tools: &[Json]) -> Option<Vec<String>> {
    let (canonical, f) = resolve_tool(recipient, tools)?;
    let props = f.get("parameters").get("properties");
    let mut rest = text.trim().strip_prefix("<atem:function_calls>")?.trim_start();
    let mut calls = Vec::new();
    loop {
        let (name, tail) = named_tag(rest, "<atem:invoke")?;
        if resolve_tool(name, tools)?.0 != canonical { return None; }
        rest = tail;
        let mut args = serde_json::Map::new();
        loop {
            rest = rest.trim_start();
            if let Some(tail) = rest.strip_prefix("</atem:invoke>") { rest = tail.trim_start(); break; }
            let (name, val) = named_tag(rest, "<atem:parameter")?;
            let (v, tail) = parameter(val, props.get(name).get("type").as_str())?;
            if args.insert(name.to_string(), v).is_some() { return None; }
            rest = tail;
        }
        calls.push(serde_json::json!({"name":canonical,"arguments":args}).to_string());
        if rest == "</atem:function_calls>" { return Some(calls); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_split_at_every_character() {
        let tools = vec![serde_json::from_str(r#"{"type":"function","function":{"name":"search","parameters":{"properties":{"q":{"type":"string"},"n":{"type":"integer"}}}}}"#).unwrap()];
        let reply = " to=self<|message|>plan<|eom|><|start|>assistant to=search<|message|><atem:function_calls>\n<atem:invoke name=\"search\">\n<atem:parameter name=\"q\">  pão  </atem:parameter>\n<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut state = Output::default();
        let mut text = String::new();
        for ch in reply.chars() { text.push_str(&state.push(&ch.to_string(), &tools, false).unwrap()); }
        text.push_str(&state.push("", &tools, true).unwrap());
        let (reasoning, calls) = crate::chat::Template::Muse { effort: None }.parse_calls(&text, &tools).unwrap();
        assert_eq!(reasoning, "<think>plan</think>");
        assert_eq!(calls[0].0, "search");
        let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["q"], "  pão  ");
        assert_eq!(args["n"], 2);
    }

    #[test]
    fn aliases_multiple_calls_and_structured_literal_delimiters() {
        let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"local.search","parameters":{"properties":{"q":{"type":"string"},"data":{"type":"object"},"n":{"type":"integer"}}}}}]"#).unwrap();
        let reply = r#"to=search<|message|><atem:function_calls><atem:invoke name=local.search><atem:parameter name='q'>a </atem:parameter> literal</atem:parameter><atem:parameter name="data">{"value":"</atem:parameter>"}</atem:parameter><atem:parameter name=n>2</atem:parameter></atem:invoke><atem:invoke name=search></atem:invoke></atem:function_calls>"#;
        let output = Output::default().push(reply, &tools, true).unwrap();
        let (_, calls) = crate::chat::Template::Muse { effort: None }.parse_calls(&output, &tools).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "local.search");
        let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["q"], "a </atem:parameter> literal");
        assert_eq!(args["data"]["value"], "</atem:parameter>");
        assert_eq!(args["n"], 2);
    }

    #[test]
    fn malformed_frames_and_ambiguous_alias_never_call() {
        let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"local.search","parameters":{"properties":{"n":{"type":"integer"}}}}},{"type":"function","function":{"name":"other.search"}}]"#).unwrap();
        for reply in [
            r#"to=search<|message|><atem:function_calls><atem:invoke name=search></atem:invoke></atem:function_calls>"#,
            r#"to=local.search<|message|><atem:function_calls><atem:invoke name=other.search></atem:invoke></atem:function_calls>"#,
            r#"to=local.search<|message|><atem:function_calls><atem:invoke name=local.search><atem:parameter name=n>"2"</atem:parameter></atem:invoke></atem:function_calls>"#,
            r#"to=local.search<|message|><atem:function_calls><atem:invoke name=local.search></atem:invoke>"#,
        ] {
            assert_eq!(Output::default().push(reply, &tools, true).unwrap(), "");
        }
    }

    #[test]
    fn visible_example_does_not_become_tool_call() {
        let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"search"}}]"#).unwrap();
        let mut state = Output::default();
        let reply = format!(r#"to=user<|message|><tool_call>{{"name":"search","arguments":{{}}}}</tool_call>{CALL_TAG}{{"name":"search","arguments":{{}}}}</tool_call>"#);
        let mut hold = crate::chat::Hold::new(true, vec![]).tagged(CALL_TAG);
        for ch in reply.chars() { hold.push(&state.push(&ch.to_string(), &tools, false).unwrap()); }
        hold.push(&state.push("", &tools, true).unwrap());
        assert!(crate::chat::Template::Muse { effort: None }.parse_calls(&hold.text, &tools).is_none());
        assert!(hold.rest().is_empty());
    }

    #[test]
    fn stop_inside_validated_arguments_does_not_leak_internal_frame() {
        let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"search","parameters":{"properties":{"q":{"type":"string"}}}}}]"#).unwrap();
        let reply = r#"to=user<|message|><think>example<|eom|>to=search<|message|><atem:function_calls><atem:invoke name=search><atem:parameter name=q>STOP</atem:parameter></atem:invoke></atem:function_calls>"#;
        let mut hold = crate::chat::Hold::new(true, vec!["STOP".into()]).tagged(CALL_TAG);
        let output = Output::default().push(reply, &tools, true).unwrap();
        assert_eq!(hold.push(&output), "<think>example");
        assert!(!hold.stopped);
        assert_eq!(crate::chat::Template::Muse { effort: None }.parse_calls(&hold.text, &tools).unwrap().1.len(), 1);
    }

    #[test]
    fn flat_template_rewrite_requires_exact_known_examples() {
        let source = "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`) to=example_tool_name_1.example_function_name_1 <atem:invoke name=\"example_tool_name_1.example_function_name_1\"> to=example_tool_name_2.example_function_name_2 <atem:invoke name=\"example_tool_name_2.example_function_name_2\">";
        assert!(!flat_example_template(source).unwrap().contains("example_tool_name_"));
        assert!(flat_example_template("unrelated template").is_none());
        assert!(flat_example_template(&source.replace("to=example_tool_name_2", "to=other")).is_none());
        let flat: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"lookup"}}]"#).unwrap();
        let namespaced: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"local.lookup"}}]"#).unwrap();
        assert!(flat_tools(&flat));
        assert!(!flat_tools(&namespaced));
        assert!(!flat_tools(&[]));
        let source = format!("<|start|>assistant <atem:function_calls> {source} {{{{ messages[0].content }}}}");
        let j = crate::chat::Jinja::new("muse-fixture", source, "", "", false).unwrap();
        let msgs = [crate::chat::Msg::new("user", "to=example_tool_name_1.example_function_name_1")];
        let flat_render = j.render(&msgs, &flat, false, false, None, true).unwrap();
        let namespace_render = j.render(&msgs, &namespaced, false, false, None, true).unwrap();
        assert!(flat_render.contains("to=example_function_name_1"));
        assert!(flat_render.ends_with("to=example_tool_name_1.example_function_name_1"));
        assert!(namespace_render.contains("<atem:invoke name=\"example_tool_name_1.example_function_name_1"));
    }

    #[test]
    fn commentary_between_complete_tool_frames_is_preserved() {
        let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"search"}}]"#).unwrap();
        let reply = r#"to=commentary<|message|>before <|eom|>to=search<|message|><atem:function_calls><atem:invoke name=search></atem:invoke></atem:function_calls><|eom|>to=commentary<|message|>between <|eom|>to=search<|message|><atem:function_calls><atem:invoke name=search></atem:invoke></atem:function_calls><|eom|>to=user<|message|>after"#;
        let mut hold = crate::chat::Hold::new(true, vec![]).tagged(CALL_TAG);
        let output = Output::default().push(reply, &tools, true).unwrap();
        assert_eq!(hold.push(&output), "before ");
        let (text, calls) = crate::chat::Template::Muse { effort: None }.parse_calls(&hold.text, &tools).unwrap();
        assert_eq!(text, "before between after");
        assert_eq!(hold.rest_of(&text), "between after");
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn reasoning_and_answer_and_unknown_recipient() {
        let mut state = Output::default();
        let s = state.push(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer", &[], true).unwrap();
        assert_eq!(s, "<think>plan</think>answer");
        let mut s = Output::default();
        assert_eq!(s.push(" to=unknown<|message|>private", &[], true).unwrap(), "");
    }
}
