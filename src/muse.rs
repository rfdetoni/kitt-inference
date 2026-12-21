//! Muse Spark Open reply framing. Translate complete ATEM calls to the engine's
//! canonical JSON tool-call format; stream only text from recognized recipients.

use crate::chat::Json;
use anyhow::{Context, ensure};

const START: &str = "<|start|>assistant";
const MESSAGE: &str = "<|message|>";
const END: &str = "<|eom|>";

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
        self.pending.push_str(piece);
        let mut out = String::new();
        loop {
            if self.recipient.is_none() {
                let Some((header, rest)) = self.pending.split_once(MESSAGE) else {
                    ensure!(self.pending.len() <= 1024, "invalid Muse assistant header");
                    if final_piece { self.pending.clear(); }
                    break;
                };
                let header = header.trim().strip_prefix(START).unwrap_or(header.trim()).trim();
                let recipient = header.strip_prefix("to=").context("missing Muse assistant recipient")?;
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
                    self.tool_body.push_str(&body);
                    if end.is_some() || final_piece {
                        if let Some(call) = atem_call(recipient, &self.tool_body, tools) {
                            out.push_str("<tool_call>");
                            out.push_str(&call);
                            out.push_str("</tool_call>");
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

// ATEM is not XML: scalar values are raw text and structured values are JSON.
// Only a declared tool with the matching recipient is accepted.
fn atem_call(recipient: &str, text: &str, tools: &[Json]) -> Option<String> {
    let f = tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some(recipient))?;
    let props = f.get("parameters").get("properties");
    let mut rest = text.trim().strip_prefix("<atem:function_calls>")?.trim_start();
    rest = rest.strip_prefix("<atem:invoke name=\"")?;
    let (name, tail) = rest.split_once("\">")?;
    if name != recipient { return None; }
    rest = tail;
    let mut args = serde_json::Map::new();
    loop {
        rest = rest.trim_start();
        if let Some(tail) = rest.strip_prefix("</atem:invoke>") {
            if tail.trim() != "</atem:function_calls>" { return None; }
            break;
        }
        let (name, val) = rest.strip_prefix("<atem:parameter name=\"")?.split_once("\">")?;
        let (value, tail) = val.split_once("</atem:parameter>")?;
        let typ = props.get(name).get("type").as_str();
        let v = if typ == Some("string") { serde_json::Value::String(value.into()) }
            else if typ.is_none() { serde_json::from_str(value).unwrap_or_else(|_| serde_json::Value::String(value.into())) } else { serde_json::from_str(value).ok()? };
        if args.insert(name.to_string(), v).is_some() { return None; }
        rest = tail;
    }
    Some(serde_json::json!({"name":recipient,"arguments":args}).to_string())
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
    fn reasoning_and_answer_and_unknown_recipient() {
        let mut state = Output::default();
        let s = state.push(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer", &[], true).unwrap();
        assert_eq!(s, "<think>plan</think>answer");
        let mut s = Output::default();
        assert_eq!(s.push(" to=unknown<|message|>private", &[], true).unwrap(), "");
    }
}
