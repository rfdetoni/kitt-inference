//! Bounded XKV1 framing for full-prefix dense f16/bf16/f32 KV.
//!
//! This is the xkv-bridge binary format, not the OECP control plane. A decoded
//! sequence is staged data; its presence does not authorize loading it into an
//! engine or prove parity with a cold decode. CRC-32 detects damaged frames,
//! not an untrusted sender. See NeuralSplice xkv-bridge/SPEC.md.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{self, Read, Write};

const HEADER: usize = 24;
const CHUNK_HEADER: usize = 16;
const MAGIC: &[u8; 4] = b"XKV1";
const DESCRIPTOR: u8 = 1;
const TOKENS: u8 = 2;
const CHUNK: u8 = 3;
const END: u8 = 4;
const STATE: u8 = 5;
const MAX_DESCRIPTOR: usize = 1 << 20;

#[derive(Debug)]
pub enum Error {
    Format(&'static str),
    Unsupported(&'static str),
    Capacity(&'static str),
    Integrity(&'static str),
    Mismatch(&'static str),
    Io(io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Format(why) => write!(f, "invalid XKV1 format: {why}"),
            Self::Unsupported(why) => write!(f, "unsupported XKV1 state: {why}"),
            Self::Capacity(why) => write!(f, "XKV1 capacity exceeded: {why}"),
            Self::Integrity(why) => write!(f, "damaged XKV1 stream: {why}"),
            Self::Mismatch(why) => write!(f, "XKV1 identity mismatch: {why}"),
            Self::Io(err) => write!(f, "XKV1 I/O: {err}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Io(err) = self {
            Some(err)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Maximum logical KV bytes, not including one staging frame and coverage bookkeeping.
    pub max_state_bytes: usize,
    pub max_frame_bytes: usize,
    pub max_tokens: usize,
    pub max_layers: usize,
    pub max_frames: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_state_bytes: 256 << 20,
            max_frame_bytes: 4 << 20,
            max_tokens: 8192,
            max_layers: 256,
            max_frames: 65536,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RopeStyle {
    SplitHalf,
    Interleaved,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DimOrder {
    #[default]
    Hf,
    GgmlLlamaPermuted,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorFormat {
    pub bits: u32,
    #[serde(default)]
    pub dim_order: DimOrder,
    pub encoding: String,
    #[serde(default)]
    pub group_size: u32,
    #[serde(default)]
    pub hadamard: u32,
    #[serde(default)]
    pub scale_dtype: String,
}

impl TensorFormat {
    pub fn f16(dim_order: DimOrder) -> Self {
        Self {
            bits: 0,
            dim_order,
            encoding: "f16".into(),
            group_size: 0,
            hadamard: 0,
            scale_dtype: String::new(),
        }
    }

    fn element_bytes(&self, head_dim: u32) -> Result<usize, Error> {
        if self.hadamard != 0
            || self.group_size != 0
            || self.bits != 0
            || !self.scale_dtype.is_empty()
        {
            return Err(Error::Unsupported("quantized or Hadamard-rotated KV"));
        }
        if self.dim_order == DimOrder::GgmlLlamaPermuted && !head_dim.is_multiple_of(2) {
            return Err(Error::Format("a permuted head dimension must be even"));
        }
        match self.encoding.as_str() {
            "f16" | "bf16" => Ok(2),
            "f32" => Ok(4),
            _ => Err(Error::Unsupported(
                "only f16, bf16 and f32 wire encodings are implemented",
            )),
        }
    }
}

/// KITT's optional XKV extension, embedded in upstream's open `extra`
/// object. `model_sha256` uses KITT's `kitt-checkpoint/1` digest over the
/// exact GGUF shard bytes and auxiliary-state marker, not the model alias.
/// For engine import, check this object against local, independently derived
/// identity on a trusted transport. An ordinary upstream frame may omit it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    pub model_sha256: String,
    pub rope_dim: u32,
    pub vocab_fingerprint: String,
    pub vocab_size: u32,
}

fn lower_hex(text: &str, n: usize) -> bool {
    text.len() == n
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn default_next_token() -> i64 {
    -1
}
fn zero(n: &u32) -> bool {
    *n == 0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Descriptor {
    #[serde(default)]
    pub extra: Extra,
    pub head_dim: u32,
    pub head_dim_v: u32,
    pub k: TensorFormat,
    #[serde(default)]
    pub kv_layers: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_formats: Vec<serde_json::Value>,
    pub model_id: String,
    pub n_head_kv: u32,
    pub n_layer: u32,
    pub n_tokens: u32,
    #[serde(default = "default_next_token")]
    pub next_token: i64,
    pub pos0: u32,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub prefix_hash: String,
    pub rope_style: RopeStyle,
    pub rope_theta: f64,
    #[serde(default)]
    pub state_layers: Vec<u32>,
    #[serde(default)]
    pub state_shapes: BTreeMap<String, Vec<u32>>,
    #[serde(default, skip_serializing_if = "zero")]
    pub tail_offset_tokens: u32,
    pub v: TensorFormat,
    pub version: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Extra {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kitt_identity: Option<Identity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix_hit: Option<bool>,
    #[serde(flatten)]
    pub annotations: BTreeMap<String, serde_json::Value>,
}

impl<'de> Deserialize<'de> for Extra {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Map;
        impl<'de> serde::de::Visitor<'de> for Map {
            type Value = Extra;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an XKV1 extra object")
            }

            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> Result<Extra, M::Error> {
                use serde::de::Error as _;
                let mut extra = Extra::default();
                let mut count = 0;
                while let Some(key) = map.next_key::<String>()? {
                    count += 1;
                    if count > 64 {
                        return Err(M::Error::custom("too many extra keys"));
                    }
                    match key.as_str() {
                        "kitt_identity" if extra.kitt_identity.is_none() => {
                            extra.kitt_identity = Some(map.next_value()?)
                        }
                        "prefix_hit" if extra.prefix_hit.is_none() => {
                            extra.prefix_hit = Some(map.next_value()?)
                        }
                        "kitt_identity" | "prefix_hit" => {
                            return Err(M::Error::custom("duplicate extra key"));
                        }
                        _ if extra.annotations.contains_key(&key) => {
                            return Err(M::Error::custom("duplicate extra key"));
                        }
                        _ => {
                            extra.annotations.insert(key, map.next_value()?);
                        }
                    }
                }
                Ok(extra)
            }
        }
        d.deserialize_map(Map)
    }
}

impl Descriptor {
    /// Construct the non-extended full-prefix baseline. Identity, when independently
    /// available, can be supplied later as `extra.kitt_identity`.
    pub fn dense_f16(
        model_id: String,
        n_layer: u32,
        n_head_kv: u32,
        head_dims: [u32; 2],
        n_tokens: u32,
        rope: (RopeStyle, f64),
    ) -> Self {
        Self {
            extra: Extra::default(),
            head_dim: head_dims[0],
            head_dim_v: head_dims[1],
            k: TensorFormat::f16(DimOrder::Hf),
            kv_layers: Vec::new(),
            layer_formats: Vec::new(),
            model_id,
            n_head_kv,
            n_layer,
            n_tokens,
            next_token: -1,
            pos0: 0,
            prefix_hash: String::new(),
            rope_style: rope.0,
            rope_theta: rope.1,
            state_layers: Vec::new(),
            state_shapes: BTreeMap::new(),
            tail_offset_tokens: 0,
            v: TensorFormat::f16(DimOrder::Hf),
            version: 1,
        }
    }

    /// Validate and return the logical bytes for full dense coverage.
    pub fn validate(&self, limits: Limits) -> Result<usize, Error> {
        Ok(self.shape(limits)?.total_bytes)
    }

    fn shape(&self, limits: Limits) -> Result<Shape, Error> {
        if self.version != 1 {
            return Err(Error::Unsupported("descriptor version"));
        }
        if self.model_id.is_empty()
            || self.model_id.len() > 1024
            || self.model_id.chars().any(char::is_control)
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !(-1..=i64::from(u32::MAX)).contains(&self.next_token)
            || self.n_layer == 0
            || self.n_head_kv == 0
            || self.head_dim == 0
            || self.head_dim_v == 0
            || self.n_tokens == 0
        {
            return Err(Error::Format(
                "invalid descriptor dimensions, model, RoPE theta or next token",
            ));
        }
        if !self.state_layers.is_empty()
            || !self.state_shapes.is_empty()
            || !self.layer_formats.is_empty()
            || self.pos0 != 0
            || self.tail_offset_tokens != 0
            || !self.prefix_hash.is_empty()
            || self.extra.prefix_hit == Some(true)
            || (!self.kv_layers.is_empty()
                && (self.kv_layers.len() != self.n_layer as usize
                    || !self.kv_layers.iter().copied().eq(0..self.n_layer)))
        {
            return Err(Error::Unsupported(
                "only full-prefix contiguous dense layers are implemented",
            ));
        }
        let k_elem = self.k.element_bytes(self.head_dim)?;
        let v_elem = self.v.element_bytes(self.head_dim_v)?;
        if self.extra.annotations.len()
            > 64 - usize::from(self.extra.kitt_identity.is_some())
                - usize::from(self.extra.prefix_hit.is_some())
            || self
                .extra
                .annotations
                .keys()
                .any(|k| k == "kitt_identity" || k == "prefix_hit")
            || self
                .extra
                .annotations
                .values()
                .any(|v| !extra_value_depth(v, 1))
        {
            return Err(Error::Format("invalid extra metadata"));
        }
        if let Some(identity) = &self.extra.kitt_identity {
            if !lower_hex(&identity.model_sha256, 64)
                || !identity
                    .vocab_fingerprint
                    .strip_prefix("0x")
                    .is_some_and(|s| lower_hex(s, 16))
                || identity.vocab_size == 0
                || self.next_token >= i64::from(identity.vocab_size)
                || identity.rope_dim == 0
                || identity.rope_dim > self.head_dim
                || !identity.rope_dim.is_multiple_of(2)
            {
                return Err(Error::Format("invalid KITT identity metadata"));
            }
        }
        let tokens = self.n_tokens as usize;
        let layers = self.n_layer as usize;
        let heads = self.n_head_kv as usize;
        if tokens > limits.max_tokens || layers > limits.max_layers {
            return Err(Error::Capacity("descriptor tokens or layers"));
        }
        let row = |dim: u32, elem| (dim as usize).checked_mul(elem);
        let (Some(k_row), Some(v_row)) = (row(self.head_dim, k_elem), row(self.head_dim_v, v_elem))
        else {
            return Err(Error::Capacity("head width"));
        };
        let row_bytes = [k_row, v_row];
        let total_bytes = k_row
            .checked_add(v_row)
            .and_then(|n| n.checked_mul(heads))
            .and_then(|n| n.checked_mul(tokens))
            .and_then(|n| n.checked_mul(layers))
            .filter(|&n| n <= limits.max_state_bytes && n <= isize::MAX as usize)
            .ok_or(Error::Capacity("descriptor tensor bytes"))?;
        Ok(Shape {
            tokens,
            layers,
            heads,
            row_bytes,
            total_bytes,
        })
    }

    /// An exact match requires explicit identity, not just an upstream model alias.
    pub fn require_identity(&self, expected: &Identity) -> Result<(), Error> {
        if self.extra.kitt_identity.as_ref() == Some(expected) {
            Ok(())
        } else {
            Err(Error::Mismatch(
                "checkpoint, vocabulary, or rotary dimensions",
            ))
        }
    }
}

fn extra_value_depth(value: &serde_json::Value, depth: usize) -> bool {
    if depth > 4 {
        return false;
    }
    match value {
        serde_json::Value::Array(xs) => xs.iter().all(|v| extra_value_depth(v, depth + 1)),
        serde_json::Value::Object(xs) => xs.values().all(|v| extra_value_depth(v, depth + 1)),
        _ => true,
    }
}

#[derive(Clone, Copy)]
struct Shape {
    tokens: usize,
    layers: usize,
    heads: usize,
    row_bytes: [usize; 2],
    total_bytes: usize,
}

impl Shape {
    fn tensor_bytes(self, which: usize) -> usize {
        // Checked in aggregate before constructing a Shape.
        self.heads * self.tokens * self.row_bytes[which]
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Layer {
    /// Little-endian bytes in the descriptor's [head, token, dim] encoding.
    pub k: Vec<u8>,
    /// Little-endian bytes in the descriptor's [head, token, dim] encoding.
    pub v: Vec<u8>,
}

#[derive(Debug, PartialEq)]
pub struct Sequence {
    pub descriptor: Descriptor,
    pub tokens: Option<Vec<u32>>,
    pub layers: Vec<Layer>,
}

fn read_exact(input: &mut impl Read, buf: &mut [u8]) -> Result<(), Error> {
    input.read_exact(buf).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            Error::Integrity("truncated frame or missing END")
        } else {
            Error::Io(e)
        }
    })
}

struct Frame {
    kind: u8,
    bytes: usize,
    crc: u32,
}

// Offsets below always refer to fixed wire headers or an exact four-byte token.
fn u32_at(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}

fn read_frame(input: &mut impl Read, seq: u32, max_bytes: usize) -> Result<Frame, Error> {
    let mut header = [0; HEADER];
    read_exact(input, &mut header)?;
    if &header[..4] != MAGIC || header[5..8] != [0; 3] || u32_at(&header, 8) != seq {
        return Err(Error::Integrity(
            "bad frame magic, reserved bytes or sequence",
        ));
    }
    let len = u64::from(u32_at(&header, 16)) | (u64::from(u32_at(&header, 20)) << 32);
    let bytes = usize::try_from(len)
        .ok()
        .filter(|&n| n <= max_bytes)
        .ok_or(Error::Capacity("frame payload"))?;
    Ok(Frame {
        kind: header[4],
        bytes,
        crc: u32_at(&header, 12),
    })
}

// For chunks, `prefix` is the geometry header validated before reading any KV.
fn read_payload(
    input: &mut impl Read,
    frame: &Frame,
    prefix: &[u8],
    payload: &mut Vec<u8>,
) -> Result<(), Error> {
    let bytes = frame
        .bytes
        .checked_sub(prefix.len())
        .ok_or(Error::Format("frame payload length"))?;
    payload.clear();
    payload
        .try_reserve_exact(bytes)
        .map_err(|_| Error::Capacity("frame allocation"))?;
    payload.resize(bytes, 0);
    read_exact(input, payload)?;
    let mut crc = crc32fast::Hasher::new();
    crc.update(prefix);
    crc.update(payload);
    if crc.finalize() != frame.crc {
        return Err(Error::Integrity("CRC-32 mismatch"));
    }
    Ok(())
}

#[derive(Default)]
struct Slot {
    tensor: Vec<u8>,
    covered: Vec<u64>,
    count: usize,
}

impl Slot {
    fn cover(&mut self, chunk: &Chunk, tokens: usize) -> Result<(), Error> {
        if self.count == tokens {
            return Err(Error::Integrity("overlapping token chunks"));
        }
        if self.covered.is_empty() && chunk.count() != tokens {
            let words = tokens.div_ceil(64);
            self.covered
                .try_reserve_exact(words)
                .map_err(|_| Error::Capacity("coverage allocation"))?;
            self.covered.resize(words, 0);
        }
        if !self.covered.is_empty() {
            let (first, last) = (chunk.start / 64, (chunk.end - 1) / 64);
            for i in first..=last {
                let left = if i == first { chunk.start % 64 } else { 0 };
                let right = if i == last { (chunk.end - 1) % 64 } else { 63 };
                let mask = (u64::MAX << left) & (u64::MAX >> (63 - right));
                if self.covered[i] & mask != 0 {
                    return Err(Error::Integrity("overlapping token chunks"));
                }
                self.covered[i] |= mask;
            }
        }
        self.count += chunk.count();
        if self.count == tokens {
            self.covered = Vec::new();
        }
        Ok(())
    }

    // Read straight into a disposable staged tensor. The CRC passes before
    // the full layer can be delivered; a failed stream cannot commit anything.
    fn read_values(
        &mut self,
        input: &mut impl Read,
        chunk: &Chunk,
        shape: Shape,
        crc: &mut crc32fast::Hasher,
    ) -> Result<(), Error> {
        if self.tensor.is_empty() {
            let sz = shape.tensor_bytes(chunk.which);
            self.tensor
                .try_reserve_exact(sz)
                .map_err(|_| Error::Capacity("tensor allocation"))?;
            self.tensor.resize(sz, 0);
        }
        let row = shape.row_bytes[chunk.which];
        if chunk.count() == shape.tokens {
            // The common whole-layer frame is already one contiguous tensor.
            read_exact(input, &mut self.tensor)?;
            crc.update(&self.tensor);
            return Ok(());
        }
        for head in 0..shape.heads {
            let offset = (head * shape.tokens + chunk.start) * row;
            let dest = &mut self.tensor[offset..offset + chunk.count() * row];
            read_exact(input, dest)?;
            crc.update(dest);
        }
        Ok(())
    }
}

fn drain(
    input: &mut impl Read,
    scratch: &mut [u8],
    mut bytes: usize,
    crc: &mut crc32fast::Hasher,
) -> Result<(), Error> {
    while bytes > 0 {
        let n = bytes.min(scratch.len());
        read_exact(input, &mut scratch[..n])?;
        crc.update(&scratch[..n]);
        bytes -= n;
    }
    Ok(())
}

struct Chunk {
    layer: usize,
    which: usize,
    start: usize,
    end: usize,
}

impl Chunk {
    fn count(&self) -> usize {
        self.end - self.start
    }

    fn read(header: [u8; CHUNK_HEADER], shape: Shape, frame_bytes: usize) -> Result<Self, Error> {
        let layer = u32_at(&header, 0) as usize;
        let which = header[4] as usize;
        let start = u32_at(&header, 8) as usize;
        let count = u32_at(&header, 12) as usize;
        let end = start
            .checked_add(count)
            .filter(|&n| n <= shape.tokens)
            .ok_or(Error::Format("chunk token range"))?;
        if header[5..8] != [0; 3] || layer >= shape.layers || which > 1 || count == 0 {
            return Err(Error::Format(
                "chunk layer, tensor, count, or reserved bytes",
            ));
        }
        let expected = (shape.heads * count * shape.row_bytes[which]).checked_add(CHUNK_HEADER);
        if expected != Some(frame_bytes) {
            return Err(Error::Format("chunk tensor length"));
        }
        Ok(Self {
            layer,
            which,
            start,
            end,
        })
    }
}

/// Validate a complete, EOF-delimited/bounded stream and retain all layers.
/// Socket clients should pass a content-length-limited body, not a persistent
/// connection; one extra byte after END is an integrity failure.
pub fn read(input: impl Read, limits: Limits) -> Result<Sequence, Error> {
    read_checked(input, limits, |_| Ok(()))
}

/// Run a caller's identity/layout guard before any KV tensor allocation.
/// No state is exposed before a complete END.
pub fn read_checked(
    input: impl Read,
    limits: Limits,
    guard: impl FnOnce(&Descriptor) -> Result<(), Error>,
) -> Result<Sequence, Error> {
    let mut layers = Vec::new();
    let metadata = read_layers(input, limits, limits.max_layers, None, guard, |i, layer| {
        layers.push((i, layer));
        Ok(())
    })?;
    layers.sort_unstable_by_key(|(i, _)| *i);
    Ok(Sequence {
        descriptor: metadata.descriptor,
        tokens: metadata.tokens,
        layers: layers.into_iter().map(|(_, layer)| layer).collect(),
    })
}

pub struct StreamMetadata {
    pub descriptor: Descriptor,
    pub tokens: Option<Vec<u32>>,
}

pub struct Inspection {
    pub descriptor: Descriptor,
    pub tokens_present: bool,
}

/// Verify CRC and complete token coverage without retaining any KV or prompt IDs.
/// The payload uses a 64 KiB scratch window irrespective of the state size.
pub fn inspect(input: impl Read, limits: Limits) -> Result<Inspection, Error> {
    let metadata = read_body(input, limits, 0, None, |_| Ok(()), |_, _| Ok(()))?;
    Ok(Inspection {
        descriptor: metadata.descriptor,
        tokens_present: metadata.tokens.is_some(),
    })
}

/// Deliver completed layers to private staging as soon as their last CRC
/// passes. Layer order may differ from model order. A later frame can still
/// fail: callers MUST NOT publish any staged layer before successful return
/// (END plus EOF), exact token IDs and engine admission checks. The receiving
/// codec holds at most `max_pending_layers` unfinished layers. Out-of-order
/// streams exceeding that allowance are rejected before allocating another.
/// `expected_tokens` requires the TOKENS frame and exact IDs before any
/// tensor allocation; use it when the caller supplies a known prompt.
pub fn read_layers(
    input: impl Read,
    limits: Limits,
    max_pending_layers: usize,
    expected_tokens: Option<&[u32]>,
    guard: impl FnOnce(&Descriptor) -> Result<(), Error>,
    on_layer: impl FnMut(usize, Layer) -> Result<(), Error>,
) -> Result<StreamMetadata, Error> {
    if max_pending_layers == 0 {
        return Err(Error::Capacity("pending layers"));
    }
    read_body(
        input,
        limits,
        max_pending_layers,
        expected_tokens,
        guard,
        on_layer,
    )
}

fn read_body(
    mut input: impl Read,
    limits: Limits,
    max_pending_layers: usize,
    expected_tokens: Option<&[u32]>,
    guard: impl FnOnce(&Descriptor) -> Result<(), Error>,
    mut on_layer: impl FnMut(usize, Layer) -> Result<(), Error>,
) -> Result<StreamMetadata, Error> {
    if limits.max_frames < 2 {
        return Err(Error::Capacity("frame count"));
    }
    let frame = read_frame(&mut input, 0, MAX_DESCRIPTOR.min(limits.max_frame_bytes))?;
    if frame.kind != DESCRIPTOR || frame.bytes == 0 {
        return Err(Error::Format("DESCRIPTOR must be first"));
    }
    let mut payload = Vec::new();
    read_payload(&mut input, &frame, &[], &mut payload)?;
    let descriptor: Descriptor =
        serde_json::from_slice(&payload).map_err(|_| Error::Format("descriptor JSON"))?;
    let shape = descriptor.shape(limits)?;
    if expected_tokens.is_some_and(|expected| expected.len() != shape.tokens) {
        return Err(Error::Mismatch("prompt length"));
    }
    guard(&descriptor)?;
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(shape.layers)
        .map_err(|_| Error::Capacity("layer table"))?;
    slots.resize_with(shape.layers, || [Slot::default(), Slot::default()]);
    let retain = max_pending_layers != 0;
    let token_bytes = shape
        .tokens
        .checked_mul(4)
        .ok_or(Error::Capacity("token bytes"))?;
    let max_chunk = shape
        .tensor_bytes(0)
        .max(shape.tensor_bytes(1))
        .saturating_add(CHUNK_HEADER);
    let mut tokens = None;
    let mut pending = 0;
    let mut complete = 0;
    for seq in 1..limits.max_frames {
        let frame = read_frame(
            &mut input,
            seq,
            limits.max_frame_bytes.min(max_chunk.max(token_bytes)),
        )?;
        match frame.kind {
            TOKENS if seq == 1 && frame.bytes == token_bytes => {
                read_payload(&mut input, &frame, &[], &mut payload)?;
                let mut ids = Vec::new();
                if retain {
                    ids.try_reserve_exact(shape.tokens)
                        .map_err(|_| Error::Capacity("token allocation"))?;
                }
                for (i, bytes) in payload.chunks_exact(4).enumerate() {
                    let id = u32_at(bytes, 0);
                    if expected_tokens.is_some_and(|expected| id != expected[i]) {
                        return Err(Error::Mismatch("prompt token IDs"));
                    }
                    if descriptor
                        .extra
                        .kitt_identity
                        .as_ref()
                        .is_some_and(|i| id >= i.vocab_size)
                    {
                        return Err(Error::Format("token outside declared vocabulary"));
                    }
                    if retain {
                        ids.push(id);
                    }
                }
                tokens = Some(ids);
            }
            CHUNK if frame.bytes >= CHUNK_HEADER => {
                if expected_tokens.is_some() && tokens.is_none() {
                    return Err(Error::Mismatch("required TOKENS frame is missing"));
                }
                let mut header = [0; CHUNK_HEADER];
                read_exact(&mut input, &mut header)?;
                let chunk = Chunk::read(header, shape, frame.bytes)?;
                let layer = &mut slots[chunk.layer];
                if retain && layer.iter().all(|slot| slot.count == 0) {
                    if pending >= max_pending_layers {
                        return Err(Error::Capacity("pending layers"));
                    }
                    pending += 1;
                }
                let slot = &mut layer[chunk.which];
                slot.cover(&chunk, shape.tokens)?;
                let mut crc = crc32fast::Hasher::new();
                crc.update(&header);
                if retain {
                    slot.read_values(&mut input, &chunk, shape, &mut crc)?;
                } else {
                    payload.resize(64 << 10, 0);
                    drain(
                        &mut input,
                        &mut payload,
                        frame.bytes - CHUNK_HEADER,
                        &mut crc,
                    )?;
                }
                if crc.finalize() != frame.crc {
                    return Err(Error::Integrity("CRC-32 mismatch"));
                }
                if layer.iter().all(|slot| slot.count == shape.tokens) {
                    complete += 1;
                    if retain {
                        pending -= 1;
                        let [k, v] = layer;
                        on_layer(
                            chunk.layer,
                            Layer {
                                k: std::mem::take(&mut k.tensor),
                                v: std::mem::take(&mut v.tensor),
                            },
                        )?;
                    }
                }
            }
            END if frame.bytes == 0 && frame.crc == 0 => {
                if complete != shape.layers {
                    return Err(Error::Integrity("incomplete K/V token coverage"));
                }
                let mut trailing = [0];
                match input.read_exact(&mut trailing) {
                    Ok(()) => return Err(Error::Integrity("bytes after END")),
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {}
                    Err(e) => return Err(Error::Io(e)),
                }
                return Ok(StreamMetadata { descriptor, tokens });
            }
            STATE => return Err(Error::Unsupported("recurrent STATE frames")),
            _ => return Err(Error::Format("frame order, kind, or payload length")),
        }
    }
    Err(Error::Capacity("frame count"))
}

fn write_frame<'a>(
    out: &mut impl Write,
    kind: u8,
    seq: u32,
    parts: impl Iterator<Item = &'a [u8]> + Clone,
) -> Result<(), Error> {
    let mut crc = crc32fast::Hasher::new();
    let mut bytes = 0u64;
    for part in parts.clone() {
        crc.update(part);
        bytes = bytes
            .checked_add(part.len() as u64)
            .ok_or(Error::Capacity("frame bytes"))?;
    }
    let mut header = [0; HEADER];
    header[..4].copy_from_slice(MAGIC);
    header[4] = kind;
    header[8..12].copy_from_slice(&seq.to_le_bytes());
    header[12..16].copy_from_slice(&crc.finalize().to_le_bytes());
    header[16..].copy_from_slice(&bytes.to_le_bytes());
    out.write_all(&header).map_err(Error::Io)?;
    for part in parts {
        out.write_all(part).map_err(Error::Io)?;
    }
    Ok(())
}

/// Encode full coverage with bounded token chunks. Prefer a buffered writer
/// for files/sockets: each head of a chunk is emitted without copying its KV.
pub fn write(out: impl Write, state: &Sequence, limits: Limits) -> Result<(), Error> {
    let shape = state.descriptor.shape(limits)?;
    if state.layers.len() != shape.layers
        || state.layers.iter().any(|layer| !valid_layer(layer, shape))
    {
        return Err(Error::Format("K/V tensor size or layer count"));
    }
    write_layers(
        out,
        &state.descriptor,
        state.tokens.as_deref(),
        limits,
        |i| Ok(&state.layers[i]),
    )
}

fn valid_layer(layer: &Layer, shape: Shape) -> bool {
    layer.k.len() == shape.tensor_bytes(0) && layer.v.len() == shape.tensor_bytes(1)
}

/// Obtain one layer at a time. A producer or write error stops immediately
/// and no END is emitted; a receiver must discard the incomplete transfer.
pub fn write_layers<L: std::borrow::Borrow<Layer>, E: From<Error>>(
    mut out: impl Write,
    d: &Descriptor,
    tokens: Option<&[u32]>,
    limits: Limits,
    mut produce: impl FnMut(usize) -> Result<L, E>,
) -> Result<(), E> {
    let shape = d.shape(limits)?;
    let mut json = serde_json::to_value(d).map_err(|_| Error::Format("descriptor JSON"))?;
    json.sort_all_objects();
    let json = serde_json::to_vec(&json).map_err(|_| Error::Format("descriptor JSON"))?;
    if json.len() > MAX_DESCRIPTOR.min(limits.max_frame_bytes) {
        return Err(Error::Capacity("descriptor frame").into());
    }
    let max_payload = limits
        .max_frame_bytes
        .checked_sub(CHUNK_HEADER)
        .ok_or(Error::Capacity("chunk frame"))?;
    let counts = shape.row_bytes.map(|row| max_payload / (row * shape.heads));
    if counts.contains(&0) {
        return Err(Error::Capacity("single token chunk").into());
    }
    let frame_count = shape
        .tokens
        .div_ceil(counts[0])
        .checked_add(shape.tokens.div_ceil(counts[1]))
        .and_then(|n| n.checked_mul(shape.layers))
        .and_then(|n| n.checked_add(2 + usize::from(tokens.is_some())))
        .ok_or(Error::Capacity("frame count"))?;
    if frame_count > limits.max_frames as usize {
        return Err(Error::Capacity("frame count").into());
    }
    let mut token_payload = Vec::new();
    if let Some(ids) = tokens {
        if ids.len() != shape.tokens
            || d.extra
                .kitt_identity
                .as_ref()
                .is_some_and(|i| ids.iter().any(|&t| t >= i.vocab_size))
        {
            return Err(Error::Format("TOKENS count or vocabulary").into());
        }
        let bytes = ids
            .len()
            .checked_mul(4)
            .filter(|&n| n <= limits.max_frame_bytes)
            .ok_or(Error::Capacity("TOKENS frame"))?;
        token_payload
            .try_reserve_exact(bytes)
            .map_err(|_| Error::Capacity("TOKENS allocation"))?;
        for id in ids {
            token_payload.extend_from_slice(&id.to_le_bytes());
        }
    }
    write_frame(&mut out, DESCRIPTOR, 0, std::iter::once(json.as_slice()))?;
    let mut seq = 1;
    if tokens.is_some() {
        write_frame(
            &mut out,
            TOKENS,
            seq,
            std::iter::once(token_payload.as_slice()),
        )?;
        seq += 1;
    }
    for layer in 0..shape.layers {
        let values = produce(layer)?;
        let l = values.borrow();
        if !valid_layer(l, shape) {
            return Err(Error::Format("K/V tensor size").into());
        }
        for (which, tensor) in [&l.k, &l.v].into_iter().enumerate() {
            let row = shape.row_bytes[which];
            for start in (0..shape.tokens).step_by(counts[which]) {
                let count = counts[which].min(shape.tokens - start);
                let mut head = [0; CHUNK_HEADER];
                head[..4].copy_from_slice(&(layer as u32).to_le_bytes());
                head[4] = which as u8;
                head[8..12].copy_from_slice(&(start as u32).to_le_bytes());
                head[12..].copy_from_slice(&(count as u32).to_le_bytes());
                let parts = std::iter::once(head.as_slice()).chain((0..shape.heads).map(|h| {
                    let offset = (h * shape.tokens + start) * row;
                    &tensor[offset..offset + count * row]
                }));
                write_frame(&mut out, CHUNK, seq, parts)?;
                seq += 1;
            }
        }
    }
    Ok(write_frame(&mut out, END, seq, std::iter::empty())?)
}

/// Encode layers while their successor is produced on the calling thread.
/// A rendezvous bounds live wire layers to one writing and one being produced.
/// The GPU/model stays on its original thread. This does not overlap prefill.
/// The caller must bound blocking network writes with a transport deadline.
pub fn write_layers_pipelined(
    out: impl Write + Send,
    d: &Descriptor,
    tokens: Option<&[u32]>,
    limits: Limits,
    mut produce: impl FnMut(usize) -> anyhow::Result<Layer>,
) -> anyhow::Result<()> {
    use std::sync::{atomic::{AtomicBool, Ordering}, mpsc::sync_channel};

    let shape = d.shape(limits)?;
    if shape.layers < 2 {
        return write_layers(out, d, tokens, limits, produce);
    }
    let stopped = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (tx, rx) = sync_channel(0);
        let stopped = &stopped;
        let writer = std::thread::Builder::new().name("kitt-xkv-writer".into())
            .spawn_scoped(scope, move || {
                let result = write_layers(out, d, tokens, limits, |_| {
                    rx.recv().map_err(|_| anyhow::anyhow!("XKV layer producer stopped"))
                });
                stopped.store(true, Ordering::Release);
                result
            })?;
        let mut production = Ok(());
        for i in 0..shape.layers {
            if stopped.load(Ordering::Acquire) { break; }
            match produce(i) {
                Ok(layer) => if tx.send(layer).is_err() { break; },
                Err(err) => { production = Err(err); break; }
            }
        }
        // Either side can fail without leaving the peer waiting at the rendezvous.
        // No END is emitted on producer failure or if the writer rejects a layer.
        drop(tx);
        let written = writer.join().map_err(|_| anyhow::anyhow!("XKV writer panicked"))?;
        production.and(written)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pipeline_fixture() -> Sequence {
        read(include_bytes!("../tests/fixtures/xkv_dense_f16.xkv").as_slice(), Limits::default()).unwrap()
    }

    fn duplicate_layer(l: &Layer) -> Layer {
        Layer { k: l.k.clone(), v: l.v.clone() }
    }

    #[test]
    fn xkv_pipeline_produces_the_next_layer_during_writing() {
        use std::sync::mpsc::{Receiver, Sender, channel};
        use std::time::Duration;

        struct GateWriter {
            bytes: Vec<u8>,
            started: Option<Sender<()>>,
            resume: Receiver<()>,
        }
        impl Write for GateWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if buf.starts_with(MAGIC) && buf.get(4) == Some(&CHUNK) {
                    if let Some(notify) = self.started.take() {
                        notify.send(()).unwrap();
                        self.resume.recv_timeout(Duration::from_secs(5))
                            .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "producer did not overlap"))?;
                    }
                }
                self.bytes.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }

        let fixture = pipeline_fixture();
        assert!(fixture.layers.len() > 1);
        let (started, before) = channel();
        let (resume, ready) = channel();
        let mut out = GateWriter { bytes: Vec::new(), started: Some(started), resume: ready };
        let mut baseline = Vec::new();
        write(&mut baseline, &fixture, Limits::default()).unwrap();
        write_layers_pipelined(&mut out, &fixture.descriptor, fixture.tokens.as_deref(), Limits::default(), |i| {
            if i == 1 {
                before.recv_timeout(Duration::from_secs(5))?;
                resume.send(())?;
            }
            Ok(duplicate_layer(&fixture.layers[i]))
        }).unwrap();
        assert_eq!(out.bytes, baseline);
    }

    #[test]
    fn xkv_pipeline_producer_failure_never_emits_end() {
        let fixture = pipeline_fixture();
        let mut partial = Vec::new();
        let result = write_layers_pipelined(&mut partial, &fixture.descriptor, fixture.tokens.as_deref(), Limits::default(), |i| {
            anyhow::ensure!(i == 0, "source read failed");
            Ok(duplicate_layer(&fixture.layers[i]))
        });
        assert_eq!(result.unwrap_err().to_string(), "source read failed");
        assert!(inspect(partial.as_slice(), Limits::default()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn xkv_pipeline_roundtrips_over_a_real_socket_and_stops_on_disconnect() {
        use std::os::unix::net::UnixStream;
        use std::time::Duration;

        let fixture = pipeline_fixture();
        let (sender, receiver) = UnixStream::pair().unwrap();
        sender.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        receiver.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| read(receiver, Limits::default()).unwrap());
            write_layers_pipelined(sender, &fixture.descriptor, fixture.tokens.as_deref(), Limits::default(), |i| {
                Ok(duplicate_layer(&fixture.layers[i]))
            }).unwrap();
            assert_eq!(reader.join().unwrap(), fixture);
        });

        let (sender, receiver) = UnixStream::pair().unwrap();
        drop(receiver);
        let mut produced = 0;
        let result = write_layers_pipelined(sender, &fixture.descriptor, fixture.tokens.as_deref(), Limits::default(), |i| {
            produced += 1;
            Ok(duplicate_layer(&fixture.layers[i]))
        });
        assert!(result.is_err());
        assert!(produced <= 1, "a disconnected writer must stop the producer");
    }

    // Produced by NeuralSplice at 035e537e5d60ee01ced95b55b817dafb5a951a4e,
    // xkv-bridge/xkv/wire.py Writer. Two layers and heads, asymmetric K/V
    // dimensions, two out-of-order chunks per tensor, generated f16 values.
    const UPSTREAM: &[u8] = include_bytes!("../tests/fixtures/xkv_dense_f16.xkv");

    fn decoded() -> Sequence {
        read(UPSTREAM, Limits::default()).unwrap()
    }

    fn descriptor_stream(json: &[u8]) -> Vec<u8> {
        let mut result = Vec::new();
        write_frame(&mut result, DESCRIPTOR, 0, std::iter::once(json)).unwrap();
        result
    }

    fn bounds(bytes: &[u8], frame: usize) -> std::ops::Range<usize> {
        let mut offset = 0;
        for n in 0..=frame {
            let bytes_here =
                u64::from_le_bytes(bytes[offset + 16..offset + HEADER].try_into().unwrap())
                    as usize;
            let end = offset + HEADER + bytes_here;
            if n == frame {
                return offset..end;
            }
            offset = end;
        }
        unreachable!()
    }

    #[test]
    fn upstream_wire_decodes_exactly_and_reencodes() {
        let state = decoded();
        assert_eq!(state.tokens.as_deref(), Some(&[2, 5, 6][..]));
        assert_eq!(state.descriptor.next_token, 7);
        assert_eq!(state.descriptor.validate(Limits::default()).unwrap(), 120);
        assert_eq!(state.descriptor.extra.annotations["prefill_ms"], 2.25);
        for (i, layer) in state.layers.iter().enumerate() {
            for (j, (data, dim)) in [(&layer.k, 2), (&layer.v, 3)].into_iter().enumerate() {
                let expected: Vec<u8> = (0..6 * dim)
                    .flat_map(|n| half::f16::from_f32((n + 20 * i + 50 * j) as f32).to_le_bytes())
                    .collect();
                assert_eq!(data, &expected, "layer {i}, tensor {j}");
            }
        }
        let mut encoded = Vec::new();
        write(&mut encoded, &state, Limits::default()).unwrap();
        assert_eq!(read(encoded.as_slice(), Limits::default()).unwrap(), state);
    }

    #[test]
    fn empty_optional_token_frame_is_not_written() {
        let mut state = decoded();
        state.tokens = None;
        state.descriptor.extra.kitt_identity = None;
        state.descriptor.next_token = -1;
        let mut encoded = Vec::new();
        write(&mut encoded, &state, Limits::default()).unwrap();
        assert_eq!(read(encoded.as_slice(), Limits::default()).unwrap(), state);
    }

    #[test]
    fn inspect_validates_all_bytes_without_retaining_layers_or_prompt() {
        let inspected = inspect(UPSTREAM, Limits::default()).unwrap();
        assert!(inspected.tokens_present);
        assert_eq!(inspected.descriptor, decoded().descriptor);
        let mut damaged = UPSTREAM.to_vec();
        let last_chunk = bounds(&damaged, 9);
        damaged[last_chunk.end - 1] ^= 1;
        assert!(matches!(
            inspect(damaged.as_slice(), Limits::default()),
            Err(Error::Integrity("CRC-32 mismatch"))
        ));
        assert!(matches!(
            inspect(&UPSTREAM[..UPSTREAM.len() - 1], Limits::default()),
            Err(Error::Integrity(_))
        ));
    }

    #[test]
    fn staged_layers_are_bounded_and_no_success_is_reported_before_eof() {
        let limits = Limits::default();
        let mut staged = Vec::new();
        let result = read_layers(
            UPSTREAM,
            limits,
            1,
            None,
            |_| Ok(()),
            |i, layer| {
                staged.push((i, layer));
                Ok(())
            },
        );
        assert!(matches!(result, Err(Error::Capacity("pending layers"))));
        assert!(staged.is_empty());
        let mut bytes = UPSTREAM.to_vec();
        bytes.push(0);
        let result = read_layers(
            bytes.as_slice(),
            limits,
            2,
            None,
            |_| Ok(()),
            |i, layer| {
                staged.push((i, layer));
                Ok(())
            },
        );
        assert_eq!(staged.len(), 2, "complete layers stayed in private staging");
        assert!(matches!(result, Err(Error::Integrity("bytes after END"))));
        staged.clear();
        let result = read_layers(
            UPSTREAM,
            limits,
            2,
            None,
            |_| Ok(()),
            |i, layer| {
                staged.push((i, layer));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(result.tokens.as_deref(), Some(&[2, 5, 6][..]));
        staged.sort_unstable_by_key(|(i, _)| *i);
        assert_eq!(
            staged
                .into_iter()
                .map(|(_, layer)| layer)
                .collect::<Vec<_>>(),
            decoded().layers
        );
    }

    #[test]
    fn exact_requested_prompt_is_checked_before_any_layer() {
        let limit = Limits::default();
        let truncated_before_kv = &UPSTREAM[..bounds(UPSTREAM, 1).end];
        let bad = read_layers(
            truncated_before_kv,
            limit,
            2,
            Some(&[2, 5, 7]),
            |_| Ok(()),
            |_, _| panic!("never accept a layer for mismatched tokens"),
        );
        assert!(matches!(bad, Err(Error::Mismatch("prompt token IDs"))));
        let mut no_tokens = decoded();
        no_tokens.tokens = None;
        let mut wire = Vec::new();
        write(&mut wire, &no_tokens, limit).unwrap();
        assert!(matches!(
            read_layers(
                wire.as_slice(),
                limit,
                2,
                Some(&[2, 5, 6]),
                |_| Ok(()),
                |_, _| { panic!("require exact TOKENS before any layer") }
            ),
            Err(Error::Mismatch("required TOKENS frame is missing"))
        ));
    }

    #[test]
    fn producer_stops_on_consumer_cancellation_and_never_sends_end() {
        struct Cut {
            remaining: usize,
            out: Vec<u8>,
        }
        impl Write for Cut {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.remaining == 0 {
                    return Err(io::ErrorKind::BrokenPipe.into());
                }
                let n = bytes.len().min(self.remaining);
                self.remaining -= n;
                self.out.extend_from_slice(&bytes[..n]);
                Ok(n)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let limits = Limits::default();
        let state = decoded();
        let mut out = Cut {
            remaining: bounds(UPSTREAM, 1).end + 26,
            out: Vec::new(),
        };
        let mut produced = Vec::new();
        let result: Result<(), Error> = write_layers(
            &mut out,
            &state.descriptor,
            state.tokens.as_deref(),
            limits,
            |i| {
                produced.push(i);
                Ok(&state.layers[i])
            },
        );
        assert!(matches!(result, Err(Error::Io(e)) if e.kind() == io::ErrorKind::BrokenPipe));
        assert_eq!(produced, vec![0]);
        assert!(matches!(
            inspect(out.out.as_slice(), limits),
            Err(Error::Integrity(_))
        ));
    }

    #[test]
    fn upstream_f32_and_bf16_pass_through_bit_exactly() {
        // Produced by the upstream Python Writer, intentionally nonsymmetric
        // bytes, -0 and a BF16 NaN payload. No casts are made by the codec.
        let fixture = include_bytes!("../tests/fixtures/xkv_dense_mixed_float.xkv");
        let limits = Limits::default();
        let parsed = read(fixture.as_slice(), limits).unwrap();
        assert_eq!(parsed.descriptor.k.dim_order, DimOrder::GgmlLlamaPermuted);
        assert_eq!(parsed.descriptor.k.encoding, "f32");
        assert_eq!(parsed.descriptor.v.encoding, "bf16");
        assert_eq!(parsed.descriptor.validate(limits).unwrap(), 56);
        assert_eq!(&parsed.layers[0].k[24..28], &(-0.0f32).to_le_bytes());
        assert_eq!(&parsed.layers[0].v[22..24], &0x7fc5u16.to_le_bytes());
        let mut written = Vec::new();
        write(&mut written, &parsed, limits).unwrap();
        assert_eq!(read(written.as_slice(), limits).unwrap(), parsed);
    }

    #[test]
    fn writer_chunks_coherent_heads_with_asymmetric_rows() {
        let descriptor = Descriptor::dense_f16(
            "synthetic/tiled".into(),
            1,
            2,
            [16, 32],
            29,
            (RopeStyle::SplitHalf, 10000.0),
        );
        let state = Sequence {
            descriptor,
            tokens: Some((0..29).collect()),
            layers: vec![Layer {
                k: (0..1856).map(|n| (n % 251) as u8).collect(),
                v: (0..3712).map(|n| (n % 239) as u8).collect(),
            }],
        };
        let limits = Limits {
            max_frame_bytes: 512,
            ..Limits::default()
        };
        let mut bytes = Vec::new();
        write(&mut bytes, &state, limits).unwrap();
        assert_eq!(read(bytes.as_slice(), limits).unwrap(), state);
        let limit = Limits {
            max_frames: 5,
            ..limits
        };
        bytes.clear();
        assert!(matches!(
            write(&mut bytes, &state, limit),
            Err(Error::Capacity("frame count"))
        ));
        assert!(bytes.is_empty());
    }

    #[test]
    fn crc_truncation_sequence_and_trailing_data_rejected() {
        let mut corrupt = UPSTREAM.to_vec();
        let chunk = bounds(&corrupt, 2);
        corrupt[chunk.end - 1] ^= 1;
        assert!(matches!(
            read(corrupt.as_slice(), Limits::default()),
            Err(Error::Integrity("CRC-32 mismatch"))
        ));
        corrupt = UPSTREAM.to_vec();
        corrupt[chunk.start + 8] += 1;
        assert!(matches!(
            read(corrupt.as_slice(), Limits::default()),
            Err(Error::Integrity(_))
        ));
        for end in [
            0,
            HEADER - 1,
            chunk.start,
            chunk.end - 1,
            UPSTREAM.len() - 1,
        ] {
            assert!(matches!(
                read(&UPSTREAM[..end], Limits::default()),
                Err(Error::Integrity(_))
            ));
        }
        corrupt = UPSTREAM.to_vec();
        corrupt.push(0);
        assert!(matches!(
            read(corrupt.as_slice(), Limits::default()),
            Err(Error::Integrity("bytes after END"))
        ));
    }

    #[test]
    fn overlapping_or_incomplete_chunks_rejected() {
        let chunk = bounds(UPSTREAM, 2);
        let mut bad = UPSTREAM[..chunk.end].to_vec();
        write_frame(
            &mut bad,
            CHUNK,
            3,
            std::iter::once(&UPSTREAM[chunk.start + HEADER..chunk.end]),
        )
        .unwrap();
        assert!(matches!(
            read(bad.as_slice(), Limits::default()),
            Err(Error::Integrity("overlapping token chunks"))
        ));
        bad.truncate(chunk.end);
        write_frame(&mut bad, END, 3, std::iter::empty()).unwrap();
        assert!(matches!(
            read(bad.as_slice(), Limits::default()),
            Err(Error::Integrity("incomplete K/V token coverage"))
        ));
    }

    #[test]
    fn header_budget_and_chunk_shape_checked_before_payload() {
        let mut bad = UPSTREAM[..HEADER].to_vec();
        bad[16..].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            read(bad.as_slice(), Limits::default()),
            Err(Error::Capacity("frame payload"))
        ));
        let chunk = bounds(UPSTREAM, 2);
        bad = UPSTREAM[..chunk.start + HEADER + CHUNK_HEADER].to_vec();
        bad[chunk.start + HEADER + 12..][..4].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            read(bad.as_slice(), Limits::default()),
            Err(Error::Format(
                "chunk layer, tensor, count, or reserved bytes"
            ))
        ));
        assert!(matches!(
            read(
                UPSTREAM,
                Limits {
                    max_state_bytes: 119,
                    ..Limits::default()
                }
            ),
            Err(Error::Capacity("descriptor tensor bytes"))
        ));
        assert!(matches!(
            read(
                UPSTREAM,
                Limits {
                    max_frames: 3,
                    ..Limits::default()
                }
            ),
            Err(Error::Capacity("frame count"))
        ));
    }

    #[test]
    fn identity_is_checked_after_descriptor_before_next_frame() {
        let state = decoded();
        let first = bounds(UPSTREAM, 0);
        let mut expected = state.descriptor.extra.kitt_identity.clone().unwrap();
        expected.model_sha256 = "b".repeat(64);
        let result = read_checked(&UPSTREAM[first], Limits::default(), |d| {
            d.require_identity(&expected)
        });
        assert!(
            matches!(result, Err(Error::Mismatch(_))),
            "must fail before reading further"
        );
        assert!(matches!(
            read_checked(UPSTREAM, Limits::default(), |d| {
                let mut no_identity = d.clone();
                no_identity.extra.kitt_identity = None;
                no_identity.require_identity(&expected)
            }),
            Err(Error::Mismatch(_))
        ));
    }

    #[test]
    fn malformed_or_unsupported_descriptor_fails_closed() {
        let mut d = decoded().descriptor;
        d.k.encoding = "q8_0".into();
        assert!(matches!(
            read(
                descriptor_stream(&serde_json::to_vec(&d).unwrap()).as_slice(),
                Limits::default()
            ),
            Err(Error::Unsupported(_))
        ));
        d.k = TensorFormat::f16(DimOrder::GgmlLlamaPermuted);
        d.v = TensorFormat::f16(DimOrder::GgmlLlamaPermuted);
        assert!(matches!(
            d.validate(Limits::default()),
            Err(Error::Format(_))
        ));
        d.v = TensorFormat::f16(DimOrder::Hf);
        d.pos0 = 1;
        assert!(matches!(
            d.validate(Limits::default()),
            Err(Error::Unsupported(_))
        ));
        let bad_json = serde_json::to_string(&decoded().descriptor)
            .unwrap()
            .replacen(
                "\"extra\":{",
                "\"extra\":{\"prefix_hit\":false,\"prefix_hit\":false,",
                1,
            );
        assert!(matches!(
            read(
                descriptor_stream(bad_json.as_bytes()).as_slice(),
                Limits::default()
            ),
            Err(Error::Format("descriptor JSON"))
        ));
    }

    #[test]
    fn encoder_rejects_bad_size_and_invalid_ids_before_writing() {
        let mut state = decoded();
        state.tokens.as_mut().unwrap()[0] = 32;
        let mut result = Vec::new();
        assert!(matches!(
            write(&mut result, &state, Limits::default()),
            Err(Error::Format(_))
        ));
        assert!(result.is_empty());
        state.tokens = None;
        state.layers[0].v.pop();
        assert!(matches!(
            write(&mut result, &state, Limits::default()),
            Err(Error::Format(_))
        ));
        assert!(result.is_empty());
    }
}
