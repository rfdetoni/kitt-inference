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

/// GPU matrix residency for the shared CPU reference forward. Matrices that do
/// not fit remain on the host; attention and the bounded KV cache stay on CPU.
/// Each device owns its weights and two reusable activation buffers.
pub(crate) struct Offload {
    parts: Vec<Part>,
    index: std::collections::HashMap<usize, usize>,
    pub(crate) bytes: usize,
}

struct Part {
    weights: std::collections::HashMap<usize, crate::backend::GpuTensor>,
    x: crate::backend::Buf,
    y: crate::backend::Buf,
    remaining: usize,
    gpu: Box<dyn crate::backend::Backend>,
}

impl Offload {
    const BATCH: usize = 4;

    pub(crate) fn load(m: &crate::model::Model<'_>, devices: Vec<Box<dyn crate::backend::Backend>>, margins: &[usize]) -> anyhow::Result<Self> {
        use crate::backend::upload_type;
        ensure!(!devices.is_empty() && devices.len() == margins.len(), "Muse offload device/margin mismatch");
        let c = &m.cfg;
        let max_in = c.n_embd.max(c.n_ff).max(c.n_head * c.head_dim);
        let max_out = c.n_vocab.max(max_in);
        let mut parts = Vec::new();
        for (gpu, &margin) in devices.into_iter().zip(margins) {
            gpu.set_vram_margin(margin);
            let (free, _) = gpu.mem_info()?;
            let scratch = (max_in + max_out) * Self::BATCH * 4;
            // Leave room for driver and kernel scratch, in addition to the requested margin.
            let remaining = free.saturating_sub(margin).saturating_sub(scratch + (128 << 20));
            let x = gpu.alloc(max_in * Self::BATCH * 4)?;
            let y = gpu.alloc(max_out * Self::BATCH * 4)?;
            parts.push(Part { weights: Default::default(), x, y, remaining, gpu });
        }
        let mut matrices = vec![m.w.get("output.weight")?];
        for il in 0..c.n_layer {
            for suffix in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                matrices.push(m.w.layer(il, suffix)?);
            }
        }
        let mut index = std::collections::HashMap::new();
        let mut bytes = 0;
        for t in matrices {
            let key = t.data.as_ptr() as usize;
            if index.contains_key(&key) { continue; }
            let ty = upload_type(t.ty);
            let size = ty.row_bytes(t.cols as u64) * t.rows;
            let Some(i) = parts.iter().position(|p| p.remaining >= size && ty.gpu(p.gpu.name())) else { continue; };
            let p = &mut parts[i];
            // Budget before each upload; a device's driver may have taken memory since the initial query.
            if p.gpu.mem_info()?.0 < size + (128 << 20) + margins[i] { p.remaining = 0; continue; }
            let w = p.gpu.upload(&t)?;
            p.remaining -= size;
            bytes += w.bytes();
            index.insert(key,i);
            p.weights.insert(key,w);
        }
        ensure!(!index.is_empty(), "no Muse Glimmer matrix fits the selected GPU budget");
        for p in &parts { p.gpu.sync()?; }
        Ok(Self { parts, index, bytes })
    }

    pub(crate) fn names(&self) -> (&'static str, String) {
        (self.parts[0].gpu.name(), self.parts.iter().map(|p| p.gpu.device()).collect::<Vec<_>>().join(" + "))
    }

    pub(crate) fn matmul(&self, t: &crate::weights::Tensor<'_>, xs: &[&[f32]]) -> anyhow::Result<Option<Vec<Vec<f32>>>> {
        let key = t.data.as_ptr() as usize;
        let Some(&i) = self.index.get(&key) else { return Ok(None); };
        let p = &self.parts[i];
        let w = p.weights.get(&key).context("missing resident Muse matrix")?;
        let mut result = Vec::with_capacity(xs.len());
        for group in xs.chunks(Self::BATCH) {
            let input: Vec<f32> = group.iter().flat_map(|v| v.iter().copied()).collect();
            p.gpu.put(&input, &p.x, 0)?;
            if group.len() == 1 {
                p.gpu.gemv(w,p.x.addr(),p.y.addr())?;
            } else {
                p.gpu.gemvn(w,p.x.addr(),w.cols,p.y.addr(),w.rows,group.len())?;
            }
            p.gpu.sync()?;
            let ys = p.gpu.get::<f32>(&p.y,0,w.rows * group.len())?;
            result.extend(ys.chunks_exact(w.rows).map(<[f32]>::to_vec));
        }
        Ok(Some(result))
    }
}
