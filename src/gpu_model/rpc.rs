//! Layer stages on other machines (`--rpc`, `rpc-worker`). A worker runs the first layers of the model; the main
//! machine embeds the tokens, sends the rows through the workers in layer order, and runs the rest of the layers,
//! the head and sampling itself. One forward costs one round trip per worker.
//!
//! Plain TCP. A frame is a u32 LE body length, a u8 op and the body (little-endian fields), at most 1 GiB. The worker
//! answers HELLO, LOAD, STEP and PREFILL; RESET, SAVE_STATE, RESTORE_STATE and ROLLBACK have no answer. An error is
//! answered with ERR, in place of the next answer for a message without one, and the connection stays.

use super::{gq_min, prefill::HandOut, GpuModel};
use crate::backend::Backend;
use crate::model::{CpuStage, Model};
use anyhow::{bail, ensure, Context};
use std::io::{self, IoSlice, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::ops::Range;
use std::time::Duration;

/// Bumped when a frame changes: both machines must run the same protocol.
pub const VERSION: u32 = 3;
/// Pinned installers embed the exact source revision. Unpinned local builds
/// can interoperate only at the same package version and RPC version.
fn build_id() -> String {
    format!("{}:{}", env!("CARGO_PKG_VERSION"), option_env!("KITT_INFERENCE_BUILD_REVISION").unwrap_or("local"))
}
/// The cached digest covers every byte of every mapped GGUF shard.
pub fn model_identity(g: &crate::gguf::Gguf) -> &str {
    g.standalone_checkpoint_identity()
}
/// Raw RPC is not encrypted. NodexLM uses authenticated, encrypted tunnels
/// with both endpoints bound to loopback. Direct LAN is explicitly opt-in.
fn address_allowed(addr: std::net::SocketAddr, direct_lan: bool, key_len: usize) -> bool {
    addr.ip().is_loopback() || direct_lan && key_len >= 32
}

/// Optional app-owned native child lifecycle fence. No effect on ordinary CLI users.
pub fn guard_parent() -> anyhow::Result<()> {
    let Some(raw) = std::env::var_os("NODEXLM_PARENT_PID") else { return Ok(()); };
    guard_expected_parent(raw.to_str().context("invalid NODEXLM_PARENT_PID")?)
}

fn guard_expected_parent(raw: &str) -> anyhow::Result<()> {
    let expected: i32 = raw.parse()?;
    ensure!(expected > 1, "invalid NODEXLM_PARENT_PID");
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        unsafe extern "C" { fn prctl(option: std::ffi::c_int, ...) -> std::ffi::c_int; fn getppid() -> std::ffi::c_int; }
        // PR_SET_PDEATHSIG, SIGKILL. Check the parent again after registering to
        // close the race where it died immediately before prctl.
        ensure!(unsafe { getppid() } == expected, "RPC app parent PID does not match");
        ensure!(unsafe { prctl(1, 9usize, 0usize, 0usize, 0usize) } == 0, "cannot register RPC parent-death signal");
        ensure!(unsafe { getppid() } == expected, "RPC app parent disappeared");
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    bail!("RPC parent-death signal is unsupported on this platform");
}
pub fn check_address(addr: std::net::SocketAddr) -> anyhow::Result<()> {
    ensure!(address_allowed(addr, std::env::var("KITT_INFERENCE_RPC_INSECURE_LAN").as_deref() == Ok("1"), key().len()),
        "RPC requires loopback via a secure tunnel (direct LAN needs explicit opt-in and a 32-byte STRATA_RPC_KEY)");
    Ok(())
}
const MAGIC: &[u8] = b"STRATA-RPC";

/// The shared key from `STRATA_RPC_KEY`, empty when unset. A worker with a key takes only clients that send the same.
pub fn key() -> Vec<u8> { std::env::var("STRATA_RPC_KEY").unwrap_or_default().into_bytes() }

/// Compares in time that does not depend on where the keys differ.
fn same_key(a: &[u8], b: &[u8]) -> bool { a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0 }

/// A first frame is a HELLO with the magic and, when the worker has a key, the same key.
fn hello_ok(b: &[u8], want: &[u8]) -> bool {
    let mut r = Rd(b);
    r.bytes().is_ok_and(|m| m == MAGIC) && r.u32().is_ok_and(|v| v == VERSION)
        && r.bytes().is_ok_and(|k| same_key(k, want))
        && r.str().is_ok_and(|id| id == build_id()) && r.0.is_empty()
}
const MAX_FRAME: usize = 1 << 30;

pub const HELLO: u8 = 1;
pub const HELLO_OK: u8 = 2;
pub const LOAD: u8 = 3;
pub const LOADED: u8 = 4;
pub const STEP: u8 = 5;
pub const ROWS: u8 = 6;
pub const PREFILL: u8 = 7;
pub const RESET: u8 = 8;
pub const SAVE_STATE: u8 = 9;
pub const RESTORE_STATE: u8 = 10;
pub const ROLLBACK: u8 = 11;
pub const ERR: u8 = 12;

pub fn write_frame(w: &mut impl Write, op: u8, body: &[u8]) -> io::Result<()> {
    if body.len() > MAX_FRAME { return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("message of {} bytes", body.len()))); }
    let mut header = [0u8; 5];
    header[..4].copy_from_slice(&(body.len() as u32).to_le_bytes());
    header[4] = op;
    // Send header and body without making a second full-size frame copy. A
    // short vectored write may end inside either slice.
    let mut iov = [IoSlice::new(&header), IoSlice::new(body)];
    let mut pending = &mut iov[..];
    while !pending.is_empty() {
        match w.write_vectored(pending) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => IoSlice::advance_slices(&mut pending, n),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub fn read_frame(r: &mut impl Read) -> io::Result<(u8, Vec<u8>)> { read_frame_max(r, MAX_FRAME) }

fn read_frame_max(r: &mut impl Read, max: usize) -> io::Result<(u8, Vec<u8>)> {
    let mut b = Vec::new();
    let op = read_frame_into(r, max, &mut b)?;
    Ok((op, b))
}

fn read_frame_into(r: &mut impl Read, max: usize, b: &mut Vec<u8>) -> io::Result<u8> {
    let mut h = [0u8; 5];
    r.read_exact(&mut h)?;
    let n = u32::from_le_bytes(h[..4].try_into().unwrap()) as usize;
    if n > max { return Err(io::Error::new(io::ErrorKind::InvalidData, format!("message of {n} bytes"))); }
    b.resize(n, 0);
    r.read_exact(b)?;
    Ok(h[4])
}

/// A frame body being written.
#[derive(Default)]
pub struct Body(pub Vec<u8>);

impl Body {
    pub fn new() -> Self { Self::default() }
    pub fn u8(mut self, v: u8) -> Self { self.0.push(v); self }
    pub fn u32(mut self, v: u32) -> Self { self.0.extend_from_slice(&v.to_le_bytes()); self }
    pub fn u64(mut self, v: u64) -> Self { self.0.extend_from_slice(&v.to_le_bytes()); self }
    pub fn bytes(self, v: &[u8]) -> Self { let mut s = self.u32(v.len() as u32); s.0.extend_from_slice(v); s }
    pub fn str(self, v: &str) -> Self { self.bytes(v.as_bytes()) }
    pub fn u32s(self, v: &[u32]) -> Self { let mut s = self.u32(v.len() as u32); for x in v { s.0.extend_from_slice(&x.to_le_bytes()); } s }
    pub fn f32s(self, v: &[f32]) -> Self { let mut s = self.u32(v.len() as u32); for x in v { s.0.extend_from_slice(&x.to_le_bytes()); } s }
}

/// A frame body being read: every field checks that the bytes are there.
struct Rd<'a>(&'a [u8]);

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        ensure!(n <= self.0.len(), "truncated message");
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u8(&mut self) -> anyhow::Result<u8> { Ok(self.take(1)?[0]) }
    fn u32(&mut self) -> anyhow::Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> anyhow::Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn bytes(&mut self) -> anyhow::Result<&'a [u8]> { let n = self.u32()? as usize; self.take(n) }
    fn str(&mut self) -> anyhow::Result<String> { Ok(String::from_utf8_lossy(self.bytes()?).into_owned()) }
    fn words(&mut self) -> anyhow::Result<impl ExactSizeIterator<Item = [u8; 4]> + use<'a>> {
        let n = self.u32()? as usize;
        let b = self.take(n.checked_mul(4).context("truncated message")?)?;
        Ok(b.chunks_exact(4).map(|c| c.try_into().unwrap()))
    }
    fn u32s(&mut self) -> anyhow::Result<Vec<u32>> { Ok(self.words()?.map(u32::from_le_bytes).collect()) }
    fn f32s(&mut self) -> anyhow::Result<Vec<f32>> { Ok(self.words()?.map(f32::from_le_bytes).collect()) }
}

/// What a worker says about itself.
#[derive(Debug, Clone, PartialEq)]
pub struct Hello {
    pub version: u32,
    pub model_sha256: String,
    pub n_layer: u32,
    pub free_vram: u64,
    pub backend: String,
    pub device: String,
}

/// The main machine's connection to one worker, which runs the layers `range`.
pub struct Remote {
    s: TcpStream,
    pub addr: String,
    pub range: Range<usize>,
    /// The worker's prefill chunk (0: it has none, the prompt goes through its decode step).
    chunk: usize,
    tx: Vec<u8>,
    rx: Vec<u8>,
}

impl Remote {
    pub fn connect(addr: &str) -> anyhow::Result<Remote> {
        let sa = addr.to_socket_addrs().with_context(|| format!("worker address {addr}"))?.next()
            .with_context(|| format!("worker address {addr}: no such host"))?;
        check_address(sa)?;
        let s = TcpStream::connect_timeout(&sa, Duration::from_secs(10)).with_context(|| format!("cannot reach worker {addr}"))?;
        s.set_nodelay(true)?;
        let secs = std::env::var("STRATA_RPC_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
        s.set_read_timeout(Some(Duration::from_secs(secs)))?;
        s.set_write_timeout(Some(Duration::from_secs(secs)))?;
        Ok(Remote { s, addr: addr.to_string(), range: 0..0, chunk: 0, tx: Vec::new(), rx: Vec::new() })
    }

    fn lost(&self, e: io::Error) -> anyhow::Error {
        // A partial frame cannot be retried on the same stream.
        let _ = self.s.shutdown(std::net::Shutdown::Both);
        if e.kind() == io::ErrorKind::UnexpectedEof { anyhow::anyhow!("lost connection to worker {}: it closed the connection", self.addr) }
        else { anyhow::anyhow!("lost connection to worker {}: {e}", self.addr) }
    }

    pub fn send(&mut self, op: u8, body: &[u8]) -> anyhow::Result<()> {
        write_frame(&mut self.s, op, body).map_err(|e| self.lost(e))
    }

    fn recv(&mut self, want: u8) -> anyhow::Result<Vec<u8>> {
        let (op, b) = read_frame(&mut self.s).map_err(|e| self.lost(e))?;
        if op == ERR { bail!("worker {}: {}", self.addr, Rd(&b).str().unwrap_or_else(|_| "error".into())); }
        ensure!(op == want, "worker {}: unexpected answer {op}", self.addr);
        Ok(b)
    }

    pub fn hello(&mut self) -> anyhow::Result<Hello> {
        self.send(HELLO, &Body::new().bytes(MAGIC).u32(VERSION).bytes(&key()).str(&build_id()).0)?;
        let b = self.recv(HELLO_OK)?;
        let mut r = Rd(&b);
        let version = r.u32()?;
        ensure!(version == VERSION, "worker speaks another protocol version ({version}, this machine {VERSION}): update RustingStrata on both");
        ensure!(r.str()? == build_id(), "worker has a different engine build; install the same pinned revision on both");
        let model_sha256 = r.str()?;
        ensure!(model_sha256.len() == 64 && model_sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "invalid checkpoint identity");
        let hello = Hello { version, model_sha256, n_layer: r.u32()?, free_vram: r.u64()?, backend: r.str()?, device: r.str()? };
        ensure!(r.0.is_empty(), "unexpected HELLO_OK fields");
        Ok(hello)
    }

    /// Load the layers `range` on the worker. Returns its rollback snapshots and draft length, which can be lower
    /// than asked (its backend verifies fewer rows).
    #[allow(clippy::too_many_arguments)]
    pub fn load(&mut self, range: Range<usize>, ctx: usize, chunk: usize, k: usize, kv: &str, llama_numerics: bool, spec_snap: bool) -> anyhow::Result<(usize, usize)> {
        self.send(LOAD, &Body::new().u32(range.start as u32).u32(range.end as u32).u64(ctx as u64).u64(chunk as u64)
            .u32(k as u32).str(kv).u8(llama_numerics as u8).u8(spec_snap as u8).0)?;
        let b = self.recv(LOADED)?;
        let mut r = Rd(&b);
        let (nsnap, chunk, k) = (r.u32()? as usize, r.u64()? as usize, r.u32()? as usize);
        (self.range, self.chunk) = (range, chunk);
        Ok((nsnap, k))
    }

    /// Exchange rows using reusable buffers and decode directly into the
    /// caller's allocation. Error responses retain the same wire contract.
    fn exchange_rows(&mut self, op: u8, pos: usize, nt: usize, toks: &[u32], rows: &mut [f32]) -> anyhow::Result<()> {
        let mut body = Body(std::mem::take(&mut self.tx));
        body.0.clear();
        body = body.u64(pos as u64);
        body = if op == STEP { body.u32(nt as u32) } else { body.u32s(toks) };
        body = body.f32s(rows);
        let sent = write_frame(&mut self.s, op, &body.0);
        self.tx = body.0;
        sent.map_err(|e| self.lost(e))?;
        let limit = rows.len().checked_mul(4).and_then(|n| n.checked_add(4)).context("RPC rows overflow")?.max(65536);
        let op = read_frame_into(&mut self.s, limit.min(MAX_FRAME), &mut self.rx).map_err(|e| self.lost(e))?;
        if op == ERR { bail!("worker {}: {}", self.addr, Rd(&self.rx).str().unwrap_or_else(|_| "error".into())); }
        ensure!(op == ROWS, "worker {}: unexpected answer {op}", self.addr);
        let mut rd = Rd(&self.rx);
        let words = rd.words()?;
        ensure!(rd.0.is_empty(), "worker {}: unexpected ROWS fields", self.addr);
        // Validate the count before touching the caller's rows.
        ensure!(self.rx.len() == 4 + 4 * rows.len(), "worker {}: incorrect row count", self.addr);
        for (row, word) in rows.iter_mut().zip(words) { *row = f32::from_le_bytes(word); }
        Ok(())
    }

    /// Run `nt` rows at position `pos` through the worker's layers: `rows` becomes their output.
    pub fn step(&mut self, pos: usize, nt: usize, rows: &mut [f32]) -> anyhow::Result<()> {
        self.exchange_rows(STEP, pos, nt, &[], rows)
    }

    /// `step` for a prompt's `toks` at `pos`, in the worker's prefill chunks.
    pub fn prefill(&mut self, pos: usize, toks: &[u32], rows: &mut [f32]) -> anyhow::Result<()> {
        if toks.is_empty() { ensure!(rows.is_empty(), "RPC rows without tokens"); return Ok(()); }
        ensure!(!rows.is_empty() && rows.len() % toks.len() == 0, "RPC row width mismatch");
        let d = rows.len() / toks.len();
        let n = self.chunk.max(1).min(toks.len());
        for (i, (ch, r)) in toks.chunks(n).zip(rows.chunks_mut(n * d)).enumerate() {
            let op = if self.chunk == 0 { STEP } else { PREFILL };
            self.exchange_rows(op, pos + i * n, ch.len(), ch, r)?;
        }
        Ok(())
    }

}

/// A CPU worker may negotiate a much smaller microbatch than the Host's
/// GPU buffer. Use that size to expose overlap even for shorter prompts.
pub(super) fn pipeline_chunk(remotes: &[Remote], host_chunk: usize) -> usize {
    remotes.iter().filter_map(|r| (r.chunk > 0).then_some(r.chunk)).fold(host_chunk, usize::min)
}

/// A bounded FIFO per stage allows worker k to compute chunk i+1 while
/// worker k+1 or the host computes chunk i. Each connection has exactly one
/// owner and no more than one outstanding RPC, preserving its KV order.
pub(super) fn pipeline(
    remotes: &mut [Remote], pos: usize, tokens: &[u32], chunk: usize,
    mut embed: impl FnMut(&[u32]) -> Vec<f32> + Send,
    mut consume: impl FnMut(&[u32], &[f32]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    use std::sync::mpsc::sync_channel;
    ensure!(chunk > 0, "zero RPC pipeline chunk");
    std::thread::scope(|scope| {
        let (tx, mut rx) = sync_channel::<(usize, Vec<f32>)>(1);
        let source = scope.spawn(move || {
            for (i, toks) in tokens.chunks(chunk).enumerate() {
                if tx.send((i, embed(toks))).is_err() { break; }
            }
        });
        let mut workers = Vec::with_capacity(remotes.len());
        for remote in remotes {
            let input = rx;
            let (tx, output) = sync_channel(1);
            rx = output;
            workers.push(scope.spawn(move || -> anyhow::Result<()> {
                for (i, mut rows) in input {
                    let start = i * chunk;
                    remote.prefill(pos + start, &tokens[start..(start + chunk).min(tokens.len())], &mut rows)?;
                    if tx.send((i, rows)).is_err() { break; }
                }
                Ok(())
            }));
        }
        let mut count = 0;
        let mut result = Ok(());
        for (i, rows) in &rx {
            let start = i * chunk;
            result = consume(&tokens[start..(start + chunk).min(tokens.len())], &rows);
            if result.is_err() { break; }
            count += 1;
        }
        // Dropping the last receiver propagates cancellation back through
        // all bounded queues, so joining never waits for a blocked sender.
        drop(rx);
        for worker in workers.into_iter().rev() {
            let r = worker.join().unwrap_or_else(|_| Err(anyhow::anyhow!("RPC pipeline stage panicked")));
            if result.is_ok() { result = r; }
        }
        if source.join().is_err() && result.is_ok() { bail!("RPC pipeline embedding stage panicked"); }
        result?;
        ensure!(count == tokens.len().div_ceil(chunk), "RPC pipeline stopped before last chunk");
        Ok(())
    })
}

/// Check exact model weight bytes, rather than only file size and metadata.
pub fn check_model(addr: &str, h: &Hello, hash: &str) -> anyhow::Result<()> {
    ensure!(h.model_sha256 == hash,
        "worker {addr} has a different model file (checkpoint digest differs). Both machines need the same verified GGUF.");
    Ok(())
}

/// Worker stage assignment excludes the final layer, reserved for the main
/// engine. The optional pin prevents a coordinator reassigning other layers.
fn check_layers(range: Range<usize>, layers: usize, allowed: Option<&Range<usize>>) -> anyhow::Result<()> {
    ensure!(range.start < range.end && range.end < layers,
        "layers {}..{} of {layers}: a worker runs some of the layers before the last", range.start, range.end);
    ensure!(allowed.is_none_or(|pin| pin == &range), "requested layers outside pinned stage");
    Ok(())
}

/// What the worker's command line fixes; LOAD must ask for the same.
pub struct WorkerOpts {
    /// `--kv` as `effective_kv` resolves it ("q8_0/q8_0").
    pub kv: String,
    pub llama_numerics: bool,
    pub fixed_experts: bool,
    pub vram_margin: usize,
    pub allowed_layers: Option<Range<usize>>,
}

/// Serve the layers of `m` to clients on `listener`, forever. `open` opens the GPU for a client's load.
pub fn serve_worker<'a>(m: &'a Model<'a>, open: &dyn Fn() -> anyhow::Result<Box<dyn Backend>>, opts: &WorkerOpts, listener: TcpListener) -> anyhow::Result<()> {
    serve_worker_impl(m, Some(open), opts, None, listener)
}

pub fn serve_cpu_worker(m: &Model<'_>, opts: &WorkerOpts, max_ram: u64, listener: TcpListener) -> anyhow::Result<()> {
    CpuStage::supported(m)?;
    ensure!(opts.kv == "f16/f16" && !opts.llama_numerics, "CPU RPC requires F16 KV without --llama-numerics");
    ensure!(cpu_budget(max_ram, opts.vram_margin, m.ram_estimate())? > 0, "no available CPU RPC RAM");
    serve_worker_impl(m, None, opts, Some(max_ram), listener)
}

fn cpu_budget(max_ram: u64, reserve: usize, owned: usize) -> anyhow::Result<u64> {
    let available = crate::memory::available_ram().context("CPU RPC needs measured available RAM")?.saturating_sub(reserve as u64);
    Ok(if max_ram == 0 { available } else { available.min(max_ram.saturating_sub(owned as u64)) })
}

fn serve_worker_impl<'a>(m: &'a Model<'a>, open: Option<&dyn Fn() -> anyhow::Result<Box<dyn Backend>>>, opts: &WorkerOpts, cpu_max: Option<u64>, listener: TcpListener) -> anyhow::Result<()> {
    check_address(listener.local_addr()?)?;
    // ponytail: one client at a time; a second one waits in the accept queue until the first leaves.
    for s in listener.incoming() {
        let s = match s { Ok(s) => s, Err(e) => { crate::say!("rpc-worker: {e}"); continue } };
        let peer = s.peer_addr().map_or_else(|_| "?".into(), |a| a.to_string());
        crate::say!("client {peer} connected");
        if let Err(e) = serve_client(m, open, opts, cpu_max, s) { crate::say!("client {peer}: {e:#}"); }
        crate::say!("client left, waiting");
    }
    Ok(())
}

/// One client's connection: its model lives until the client leaves.
fn serve_client<'a>(m: &'a Model<'a>, open: Option<&dyn Fn() -> anyhow::Result<Box<dyn Backend>>>, opts: &WorkerOpts, cpu_max: Option<u64>, mut s: TcpStream) -> anyhow::Result<()> {
    s.set_nodelay(true)?;
    // A main machine that goes away without closing the connection (WiFi drop, sleep) is noticed in about a minute.
    socket2::SockRef::from(&s).set_tcp_keepalive(&socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(30)).with_interval(Duration::from_secs(10)).with_retries(3))?;
    // The first message comes soon; after it, main may stay idle for hours between requests.
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    let (mut gpu, mut g): (Option<Box<dyn Backend>>, Option<GpuModel<'a>>) = (None, None);
    let mut cpu = None;
    let (mut first, mut pending, want) = (true, None::<String>, key());
    let mut b = Vec::new();
    let mut cpu_rows = Vec::new();
    let r = loop {
        let is_first = std::mem::take(&mut first);
        let f = if is_first { read_frame_into(&mut s, 256 + want.len().max(256), &mut b) } else if cpu_max.is_some() {
            read_frame_into(&mut s, m.cfg.n_embd.saturating_mul(32 * 4).saturating_add(4096).min(MAX_FRAME), &mut b)
        } else { read_frame_into(&mut s, MAX_FRAME, &mut b) };
        if is_first {
            // Anyone on the network can connect: only a HELLO gets further.
            let op = f.as_ref().map_err(|e| match e.kind() {
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => anyhow::anyhow!("sent nothing for 10 s"),
                _ => anyhow::anyhow!("{e}"),
            })?;
            if !(*op == HELLO && hello_ok(&b, &want)) {
                let msg = "RPC HELLO rejected: protocol, build or key mismatch";
                let _ = write_frame(&mut s, ERR, &Body::new().str(msg).0);
                bail!("{msg}");
            }
            s.set_read_timeout(None)?;
        }
        let op = match f {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break Ok(()),
            Err(e) => break Err(e.into()),
        };
        // An error keeps the connection and the layers. One of a message without an answer waits for the next
        // message that has one, which it answers instead, so main sees it and the two stay in step.
        ensure!(is_first || op != HELLO, "duplicate RPC HELLO");
        let answered = matches!(op, HELLO | LOAD | STEP | PREFILL);
        let (r, old) = match pending.take() {
            Some(e) if answered => (Err(anyhow::anyhow!(e)), true),
            p => { pending = p; (if let Some(max_ram) = cpu_max { handle_cpu(m, opts, max_ram, &mut cpu, op, &mut b, &mut cpu_rows) } else { handle(m, open.expect("GPU worker has backend"), opts, &mut gpu, &mut g, op, &b) }, false) }
        };
        let w = match r {
            Ok(Some((op, body))) => {
                let sent = write_frame(&mut s, op, &body);
                // CPU ROWS is encoded in the request allocation. Recycle it for the next read.
                if cpu_max.is_some() && op == ROWS { b = body; }
                sent
            }
            Ok(None) => Ok(()),
            Err(e) => {
                if !old { crate::say!("error: {e:#}"); }
                if answered { write_frame(&mut s, ERR, &Body::new().str(&format!("{e:#}")).0) }
                else { pending.get_or_insert(format!("{e:#}")); Ok(()) }
            }
        };
        if let Err(e) = w { break Err(e.into()); }
    };
    if let Some(c) = g.as_ref().and_then(|g| g.cache.as_ref()) { c.save_profile()?; }
    r
}

/// CPU stages already receive embeddings, so PREFILL needs the token count,
/// not another copy of the token IDs. Reuse both the decoded rows and wire buffer.
fn cpu_forward_rows(
    op: u8, packet: &mut Vec<u8>, rows: &mut Vec<f32>,
    forward: impl FnOnce(usize, usize, &mut [f32]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let mut r = Rd(packet);
    let pos = usize::try_from(r.u64()?)?;
    let nt = if op == STEP { r.u32()? as usize } else { r.words()?.len() };
    let words = r.words()?;
    ensure!(r.0.is_empty(), "unexpected CPU RPC STEP fields");
    rows.clear();
    rows.extend(words.map(f32::from_le_bytes));
    forward(pos, nt, rows)?;
    // ROWS contains only the length and transformed f32 values; its body
    // always fits the original STEP/PREFILL packet. Keep little-endian on every host.
    packet.truncate(4 + rows.len() * 4);
    packet[..4].copy_from_slice(&(rows.len() as u32).to_le_bytes());
    for (dst, value) in packet[4..].chunks_exact_mut(4).zip(rows.iter()) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn handle_cpu(m: &Model<'_>, opts: &WorkerOpts, max_ram: u64, stage: &mut Option<CpuStage>, op: u8, b: &mut Vec<u8>, rows: &mut Vec<f32>) -> anyhow::Result<Option<(u8, Vec<u8>)>> {
    let mut r = Rd(b);
    let result = match op {
        HELLO => {
            ensure!(hello_ok(b,&key()), "invalid CPU RPC HELLO");
            return Ok(Some((HELLO_OK, Body::new().u32(VERSION).str(&build_id()).str(model_identity(m.w.g))
                .u32(m.cfg.n_layer as u32).u64(cpu_budget(max_ram,opts.vram_margin,m.ram_estimate())?).str("cpu").str(std::env::consts::ARCH).0)));
        }
        LOAD => {
            let a = r.u32()? as usize; let e = r.u32()? as usize;
            let ctx = usize::try_from(r.u64()?)?; let chunk = usize::try_from(r.u64()?)?;
            let k = r.u32()?; let kv = r.str()?; let llama = r.u8()?; let snap = r.u8()?;
            ensure!(kv == "f16/f16" && kv == opts.kv && k == 0 && llama == 0 && snap == 0, "CPU RPC requires F16 KV without speculation or llama numerics");
            check_layers(a..e, m.cfg.n_layer, opts.allowed_layers.as_ref())?;
            ensure!(r.0.is_empty() && chunk <= ctx, "invalid CPU RPC LOAD");
            *stage = None;
            let next = CpuStage::new(m, a..e, ctx, chunk, cpu_budget(max_ram,opts.vram_margin,m.ram_estimate())?)?;
            let chunk = next.chunk;
            *stage = Some(next);
            Some((LOADED, Body::new().u32(0).u64(chunk as u64).u32(0).0))
        }
        STEP | PREFILL => {
            let stage = stage.as_mut().context("no CPU RPC layers loaded")?;
            cpu_forward_rows(op, b, rows, |pos, nt, xs| stage.forward(m, pos, nt, xs))?;
            Some((ROWS, std::mem::take(b)))
        }
        RESET | SAVE_STATE | RESTORE_STATE | ROLLBACK => {
            let g = stage.as_mut().context("no CPU RPC layers loaded")?;
            let target = if op == ROLLBACK { Some(usize::try_from(r.u64()?)?.checked_add(usize::try_from(r.u64()?)?).context("CPU rollback overflow")?) } else { None };
            ensure!(r.0.is_empty(),"unexpected CPU RPC state fields");
            match op {
                RESET => g.reset(),
                SAVE_STATE => g.saved = Some(g.pos),
                RESTORE_STATE => g.rewind(g.saved.context("no saved CPU RPC state")?)?,
                ROLLBACK => g.rewind(target.unwrap())?,
                _ => unreachable!(),
            }
            None
        }
        _ => bail!("unknown CPU RPC message {op}"),
    };
    Ok(result)
}

fn loaded<'b, 'a>(g: &'b mut Option<GpuModel<'a>>) -> anyhow::Result<&'b mut GpuModel<'a>> { g.as_mut().context("no layers loaded") }

fn handle<'a>(m: &'a Model<'a>, open: &dyn Fn() -> anyhow::Result<Box<dyn Backend>>, opts: &WorkerOpts,
              gpu: &mut Option<Box<dyn Backend>>, g: &mut Option<GpuModel<'a>>, op: u8, b: &[u8]) -> anyhow::Result<Option<(u8, Vec<u8>)>> {
    let mut r = Rd(b);
    Ok(match op {
        HELLO => {
            ensure!(r.bytes()? == MAGIC, "not a RustingStrata client");
            ensure!(r.u32()? == VERSION, "wrong RPC protocol");
            if gpu.is_none() && g.is_none() { *gpu = Some(open()?); }
            let free = match (gpu.as_ref(), g.as_ref()) { (Some(d), _) => d.mem_info()?.0, (None, Some(g)) => g.gpu.mem_info()?.0, _ => 0 };
            let name = gpu.as_ref().map(|d| (d.name().to_string(), d.device())).or_else(|| g.as_ref().map(|g| (g.gpu.name().to_string(), g.gpu.device()))).unwrap_or_default();
            Some((HELLO_OK, Body::new().u32(VERSION).str(&build_id()).str(model_identity(m.w.g)).u32(m.cfg.n_layer as u32).u64(free as u64).str(&name.0).str(&name.1).0))
        }
        LOAD => {
            let (a, e, ctx, chunk, k) = (r.u32()? as usize, r.u32()? as usize, r.u64()? as usize, r.u64()? as usize, r.u32()? as usize);
            let (kv, llama, snap) = (r.str()?, r.u8()? != 0, r.u8()? != 0);
            ensure!(kv == opts.kv, "the worker runs --kv {} and the main machine {kv}: give both the same --kv", opts.kv);
            ensure!(llama == opts.llama_numerics, "give both machines the same --llama-numerics");
            check_layers(a..e, m.cfg.n_layer, opts.allowed_layers.as_ref())?;
            ensure!(r.0.is_empty(), "unexpected LOAD fields");
            ensure!((1..=1 << 24).contains(&ctx) && chunk <= ctx && k <= 64, "load of {ctx} positions, chunk {chunk}, {k} drafts: out of range");
            // A reload frees the old layers first.
            if let Some(old) = g.take() { drop(old); *gpu = Some(open()?); }
            let dev = match gpu.take() { Some(d) => d, None => open()? };
            // `snap`: the snapshots a verify writes when the drafts come from n-grams.
            let mut gm = GpuModel::load_part_snap(m, dev, ctx, chunk, opts.vram_margin, k, a..e, 1, None, snap, 0)?;
            gm.kv_window_on = false;
            if opts.fixed_experts { gm.adapt_every = 0; }
            crate::say!("layers {a}-{} loaded", e - 1);
            let reply = Body::new().u32(gm.nsnap as u32).u64(gm.pf_chunk() as u64).u32(gm.k as u32).0;
            *g = Some(gm);
            Some((LOADED, reply))
        }
        STEP => {
            let (pos, nt, rows) = (r.u64()? as usize, r.u32()? as usize, r.f32s()?);
            Some((ROWS, Body::new().f32s(&loaded(g)?.rpc_step(pos, nt, &rows)?).0))
        }
        PREFILL => {
            let (pos, toks, rows) = (r.u64()? as usize, r.u32s()?, r.f32s()?);
            Some((ROWS, Body::new().f32s(&loaded(g)?.rpc_prefill(pos, &toks, &rows)?).0))
        }
        RESET => { loaded(g)?.reset()?; None }
        SAVE_STATE => { loaded(g)?.save_state()?; None }
        RESTORE_STATE => { loaded(g)?.restore_state()?; None }
        ROLLBACK => { let (start, keep) = (r.u64()? as usize, r.u64()? as usize); loaded(g)?.rollback(start, keep)?; None }
        _ => bail!("unknown message {op}"),
    })
}

/// The models `--rpc` cannot split: a draft head that reads hidden states of several layers, a second draft model,
/// and the PLE layers' shared history ring.
pub fn refuse(m: &Model<'_>) -> anyhow::Result<()> {
    ensure!(m.loras.is_empty(), "LoRA adapters are not supported with --rpc");
    ensure!(m.cfg.eagle3.is_none(), "the EAGLE3 draft head does not work with --rpc");
    ensure!(m.cfg.dflash.is_none() && m.draft_model.is_none(), "draft models do not work with --rpc");
    ensure!((0..m.cfg.n_layer).all(|il| m.w.layer(il, "ple_key.weight").is_err()), "models with PLE layers do not work with --rpc");
    Ok(())
}

impl GpuModel<'_> {
    /// Put the workers in front of this model's layers (`load_split_from`'s `start`), in layer order, each with the
    /// rollback snapshots and draft length its LOAD answered. Returns the draft length every machine can run.
    pub fn set_rpc(&mut self, remotes: Vec<(Remote, usize, usize)>) -> usize {
        let nsnap = remotes.iter().fold(self.nsnap, |n, r| n.min(r.1));
        let k = remotes.iter().fold(self.k, |k, r| k.min(r.2));
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            (q.nsnap, q.kv_window_on) = (q.nsnap.min(nsnap), false);
            p = q.next.as_deref_mut();
        }
        self.rpc = remotes.into_iter().map(|r| r.0).collect();
        self.cap_k(k)
    }

    fn rpc_check(&mut self, pos: usize, nt: usize, rows: usize) -> anyhow::Result<()> {
        let d = self.m.cfg.hc_n.max(1) * self.m.cfg.n_embd;
        // Main's own layers failed after this worker ran its step, and main runs it again: the K/V rows are written
        // again, so going back is enough. Recurrent states cannot go back.
        if pos < self.pos && !self.has_delta() { self.pos = pos; }
        ensure!(pos == self.pos, "out of step (position {pos}, the worker is at {})", self.pos);
        ensure!(nt > 0 && rows == nt * d, "{rows} values for {nt} rows");
        ensure!(pos + nt <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        Ok(())
    }

    /// The worker's forward of `nt` rows at `pos`, as `pass` runs a part before the last.
    pub fn rpc_step(&mut self, pos: usize, nt: usize, rows: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.rpc_check(pos, nt, rows.len())?;
        ensure!(nt <= self.tmax(), "a step of {nt} rows, the worker takes {}", self.tmax());
        self.kv_room(nt)?;
        let seq = self.begin_seq();
        self.gpu.put(rows, &self.x, 0)?;
        let steps: Vec<i32> = (0..nt).flat_map(|t| [self.kv_row(pos + t) as i32, seq as i32]).collect();
        let rope: Vec<i32> = (0..nt).flat_map(|t| [(pos + t) as i32 + self.rope_offset, seq as i32]).collect();
        self.gpu.put(&steps, &self.step_buf, 0)?;
        self.gpu.put(&rope, &self.rope_buf, 0)?;
        self.run(nt)?;
        self.gpu.sync()?;
        self.finish(nt, gq_min(self.pos, nt), None)?;
        let xs = self.gpu.get::<f32>(&self.x, 0, rows.len())?;
        self.after_forward(nt)?;
        Ok(xs)
    }

    /// The worker's prefill chunk of `toks` at `pos`, as a part before the last runs it.
    fn rpc_prefill(&mut self, pos: usize, toks: &[u32], rows: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.rpc_check(pos, toks.len(), rows.len())?;
        self.kv_room(toks.len())?;
        let mut o = HandOut::default();
        self.prefill_chunk_to(toks, Some((rows, &[])), None, Some(&mut o))?;
        Ok(o.xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(op: u8, body: &[u8]) -> Vec<u8> { let mut v = vec![]; write_frame(&mut v, op, body).unwrap(); v }

    #[test]
    fn cpu_rows_reuse_buffers_and_preserve_wire_bits() {
        let vals = [1.25, -0.0, f32::from_bits(1), -7.5];
        let mut packet = Vec::with_capacity(64);
        let mut scratch = Vec::new();
        let mut scratch_ptr = None;
        for (op, count) in [(PREFILL, 2), (STEP, 1), (PREFILL, 2)] {
            let n = count * 2;
            let mut req = Body(std::mem::take(&mut packet));
            req.0.clear();
            req = req.u64(5);
            req = if op == STEP { req.u32(count as u32) } else { req.u32s(&[17, 19]) };
            packet = req.f32s(&vals[..n]).0;
            let wire_ptr = packet.as_ptr();
            cpu_forward_rows(op, &mut packet, &mut scratch, |pos, nt, xs| {
                assert_eq!((pos, nt), (5, count));
                assert_eq!(xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), vals[..n].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                xs.reverse();
                Ok(())
            }).unwrap();
            let expected = vals[..n].iter().copied().rev().collect::<Vec<_>>();
            assert_eq!(packet, Body::new().f32s(&expected).0);
            assert_eq!(packet.as_ptr(), wire_ptr);
            assert_eq!(*scratch_ptr.get_or_insert(scratch.as_ptr()), scratch.as_ptr());
        }
        let mut invalid = Body::new().u64(0).u32s(&[42]).f32s(&[1.0]).u8(0).0;
        let snapshot = invalid.clone();
        assert!(cpu_forward_rows(PREFILL, &mut invalid, &mut scratch, |_,_,_| panic!("invalid frame reached stage")).is_err());
        assert_eq!(invalid, snapshot);
    }

    #[test]
    #[ignore = "requires real dense Qwen2/Qwen3 GGUF via KITT_CPU_RPC_TEST_MODEL"]
    fn cpu_worker_wire_real_model() {
        let path = std::env::var("KITT_CPU_RPC_TEST_MODEL").unwrap();
        let g = crate::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
        let m = Model::load(&g).unwrap();
        let opts = WorkerOpts { kv: "f16/f16".into(), llama_numerics: false, fixed_experts: false,
            vram_margin: 0, allowed_layers: Some(0..1) };
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        std::thread::scope(|scope| {
            let t = scope.spawn(|| {
                let (s,_) = l.accept().unwrap();
                // Build model on worker thread: Model is not necessarily Sync.
                let g = crate::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
                let m = Model::load(&g).unwrap();
                serve_client(&m, None, &opts, Some(512 << 20), s).unwrap();
            });
            let mut r = Remote::connect(&addr).unwrap();
            let hello = r.hello().unwrap();
            assert_eq!(hello.backend,"cpu");
            assert!(hello.free_vram > 0 && hello.free_vram <= 512 << 20);
            check_model(&addr,&hello,model_identity(&g)).unwrap();
            assert!(r.load(0..1,16,4,1,"f16/f16",false,false).is_err());
            assert_eq!(r.load(0..1,16,4,0,"f16/f16",false,false).unwrap(),(0,0));
            let mut stage = CpuStage::new(&m,0..1,16,4,u64::MAX).unwrap();
            let mut row = m.embed(123);
            let mut expected = row.clone();
            stage.forward(&m,0,1,&mut expected).unwrap();
            r.step(0,1,&mut row).unwrap();
            assert_eq!(row,expected);
            r.send(RESET,&[]).unwrap();
            let mut row = m.embed(123);
            r.step(0,1,&mut row).unwrap();
            assert_eq!(row,expected);
            drop(r);
            t.join().unwrap();
        });
    }

    #[test]
    #[ignore = "requires real dense Qwen2/Qwen3 GGUF via KITT_CPU_RPC_TEST_MODEL"]
    fn cpu_pipeline_wire_real_model() {
        let path = std::env::var("KITT_CPU_RPC_TEST_MODEL").unwrap();
        let g = crate::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
        let m = Model::load(&g).unwrap();
        let tokens = [123, 42, 11, 17, 19];
        let mut first = CpuStage::new(&m, 0..1, 16, 2, u64::MAX).unwrap();
        let mut second = CpuStage::new(&m, 1..2, 16, 2, u64::MAX).unwrap();
        let mut expected = Vec::new();
        for (i, ch) in tokens.chunks(2).enumerate() {
            let mut rows: Vec<f32> = ch.iter().flat_map(|&t| m.embed(t)).collect();
            first.forward(&m, i * 2, ch.len(), &mut rows).unwrap();
            second.forward(&m, i * 2, ch.len(), &mut rows).unwrap();
            expected.extend(rows);
        }
        std::thread::scope(|scope| {
            let mut remote = Vec::new();
            let mut handles = Vec::new();
            for layer in 0..2 {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let addr = listener.local_addr().unwrap().to_string();
                let path = &path;
                handles.push(scope.spawn(move || {
                    let (socket, _) = listener.accept().unwrap();
                    let gguf = crate::gguf::Gguf::open(std::path::Path::new(path)).unwrap();
                    let model = Model::load(&gguf).unwrap();
                    let opts = WorkerOpts { kv: "f16/f16".into(), llama_numerics: false, fixed_experts: false,
                        vram_margin: 0, allowed_layers: Some(layer..layer+1) };
                    serve_client(&model, None, &opts, Some(512 << 20), socket).unwrap();
                }));
                let mut r = Remote::connect(&addr).unwrap();
                r.hello().unwrap();
                r.load(layer..layer+1, 16, 2, 0, "f16/f16", false, false).unwrap();
                remote.push(r);
            }
            let mut actual = Vec::new();
            pipeline(&mut remote, 0, &tokens, 2, |ch| ch.iter().flat_map(|&t| m.embed(t)).collect(),
                |_, rows| { actual.extend_from_slice(rows); Ok(()) }).unwrap();
            assert_eq!(actual, expected);
            drop(remote);
            for handle in handles { handle.join().unwrap(); }
        });
    }

    #[test]
    fn parent_guard_rejects_invalid_pid() {
        for v in ["", "0", "1", "-2", "invalid"] { assert!(guard_expected_parent(v).is_err()); }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert!(guard_expected_parent(&std::process::id().to_string()).is_err());
    }

    #[test]
    fn frame_round_trip() {
        let body = Body::new().u8(7).u32(1 << 20).u64(u64::MAX - 3).str("q8_0").u32s(&[1, 2, 3]).f32s(&[1.5, -0.0, f32::MIN_POSITIVE]).0;
        let v = frame(STEP, &body);
        assert_eq!(&v[..4], &(body.len() as u32).to_le_bytes());
        let (op, b) = read_frame(&mut &v[..]).unwrap();
        assert_eq!((op, &b), (STEP, &body));
        let mut r = Rd(&b);
        assert_eq!((r.u8().unwrap(), r.u32().unwrap(), r.u64().unwrap()), (7, 1 << 20, u64::MAX - 3));
        assert_eq!(r.str().unwrap(), "q8_0");
        assert_eq!(r.u32s().unwrap(), vec![1, 2, 3]);
        let f = r.f32s().unwrap();
        assert_eq!(f.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [1.5f32, -0.0, f32::MIN_POSITIVE].map(f32::to_bits));
        assert!(r.0.is_empty());
    }

    #[test]
    fn vectored_short_writes_keep_exact_frame() {
        struct Short(Vec<u8>);
        impl Write for Short {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                let n = data.len().min(2);
                self.0.extend_from_slice(&data[..n]);
                Ok(n)
            }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
        for data in [&b""[..], &b"abcdef"[..]] {
            let mut w = Short(Vec::new());
            write_frame(&mut w, RESET, data).unwrap();
            assert_eq!(w.0, frame(RESET, data));
        }
    }

    #[test]
    fn bounded_rpc_pipeline_overlaps_stages_and_preserves_order() {
        use std::sync::mpsc::channel;
        let a = TcpListener::bind("127.0.0.1:0").unwrap();
        let b = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut r = [Remote::connect(&a.local_addr().unwrap().to_string()).unwrap(),
                     Remote::connect(&b.local_addr().unwrap().to_string()).unwrap()];
        for remote in &mut r { remote.chunk = 2; }
        assert_eq!(pipeline_chunk(&r, 4096), 2);
        assert_eq!(pipeline_chunk(&r, 1), 1);
        let (progress_tx, progress_rx) = channel();
        let tokens = [10, 11, 12, 13, 14];
        std::thread::scope(|scope| {
            let left = scope.spawn(move || {
                let (mut socket, _) = a.accept().unwrap();
                for (i, ch) in tokens.chunks(2).enumerate() {
                    let (op, body) = read_frame(&mut socket).unwrap();
                    assert_eq!(op, PREFILL);
                    let mut rd = Rd(&body);
                    assert_eq!(rd.u64().unwrap(), 4 + (i * 2) as u64);
                    assert_eq!(rd.u32s().unwrap(), ch);
                    let mut rows = rd.f32s().unwrap();
                    if i == 1 { progress_tx.send(()).unwrap(); }
                    for x in &mut rows { *x += 1.0; }
                    write_frame(&mut socket, ROWS, &Body::new().f32s(&rows).0).unwrap();
                }
            });
            let right = scope.spawn(move || {
                let (mut socket, _) = b.accept().unwrap();
                for (i, ch) in tokens.chunks(2).enumerate() {
                    let (op, body) = read_frame(&mut socket).unwrap();
                    assert_eq!(op, PREFILL);
                    let mut rd = Rd(&body);
                    assert_eq!(rd.u64().unwrap(), 4 + (i * 2) as u64);
                    assert_eq!(rd.u32s().unwrap(), ch);
                    let mut rows = rd.f32s().unwrap();
                    // Stage 2 deliberately cannot finish its first chunk until
                    // stage 1 starts the second one: sequential execution fails.
                    if i == 0 { progress_rx.recv_timeout(Duration::from_secs(5)).unwrap(); }
                    for x in &mut rows { *x *= 2.0; }
                    write_frame(&mut socket, ROWS, &Body::new().f32s(&rows).0).unwrap();
                }
            });
            let mut seen = Vec::new();
            pipeline(&mut r, 4, &tokens, 2, |ch| ch.iter().map(|&t| t as f32).collect(), |ch, rows| {
                assert_eq!(rows, ch.iter().map(|&t| 2.0 * (t as f32 + 1.0)).collect::<Vec<_>>());
                seen.extend_from_slice(ch);
                Ok(())
            }).unwrap();
            assert_eq!(seen, tokens);
            left.join().unwrap();
            right.join().unwrap();
        });
    }

    #[test]
    fn rpc_pipeline_worker_failure_drains_without_hanging() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut remote = Remote::connect(&listener.local_addr().unwrap().to_string()).unwrap();
        remote.chunk = 1;
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                read_frame(&mut socket).unwrap();
                write_frame(&mut socket, ERR, &Body::new().str("injected failure").0).unwrap();
            });
            let result = pipeline(&mut [remote], 0, &[1; 100], 1, |ch| vec![0.0; ch.len()], |_, _| {
                panic!("must not consume an errored row")
            });
            assert!(result.unwrap_err().to_string().contains("injected failure"));
        });
    }

    #[test]
    fn truncated_frames_and_bodies_are_errors() {
        let v = frame(ROWS, &Body::new().f32s(&[1.0, 2.0]).0);
        for n in 0..v.len() { assert!(read_frame(&mut &v[..n]).is_err(), "{n} bytes"); }
        // A count past the body.
        let b = Body::new().u32(1000).0;
        assert!(Rd(&b).f32s().unwrap_err().to_string().contains("truncated"));
        assert!(Rd(&b).u32s().is_err());
        assert!(Rd(&[1, 2]).u32().is_err());
        // A count whose bytes overflow.
        assert!(Rd(&u32::MAX.to_le_bytes()).f32s().is_err());
    }

    #[test]
    fn oversized_frames_are_refused() {
        let mut v = ((MAX_FRAME + 1) as u32).to_le_bytes().to_vec();
        v.push(STEP);
        assert_eq!(read_frame(&mut &v[..]).unwrap_err().kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn raw_lan_requires_explicit_opt_in_and_key() {
        for addr in ["127.0.0.1:50052", "[::1]:50052"] {
            assert!(address_allowed(addr.parse().unwrap(), false, 0));
        }
        for addr in ["0.0.0.0:50052", "192.168.0.2:50052", "[::]:50052"] {
            let addr = addr.parse().unwrap();
            assert!(!address_allowed(addr, false, 64));
            assert!(!address_allowed(addr, true, 31));
            assert!(address_allowed(addr, true, 32));
        }
    }

    #[test]
    fn worker_scope_rejects_unassigned_or_final_layers() {
        assert!(check_layers(0..4, 8, Some(&(0..4))).is_ok());
        assert!(check_layers(2..4, 8, None).is_ok());
        for range in [0..8, 4..4, 3..2, 1..4, 0..5] {
            assert!(check_layers(range, 8, Some(&(0..4))).is_err());
        }
    }

    #[test]
    fn hello_checks_the_key() {
        let hello = |k: &[u8]| Body::new().bytes(MAGIC).u32(VERSION).bytes(k).str(&build_id()).0;
        assert!(hello_ok(&hello(b""), b""));
        assert!(!hello_ok(&hello(b"abc"), b""));
        assert!(hello_ok(&hello(b"abc"), b"abc"));
        assert!(!hello_ok(&hello(b"abd"), b"abc"));
        assert!(!hello_ok(&hello(b""), b"abc"));
        assert!(!hello_ok(&Body::new().bytes(MAGIC).u32(VERSION + 1).bytes(b"").str(&build_id()).0, b""));
        assert!(!hello_ok(&Body::new().bytes(MAGIC).u32(VERSION).bytes(b"").str("wrong").0, b""));
        assert!(!hello_ok(&Body::new().bytes(MAGIC).u32(VERSION).bytes(b"").str(&build_id()).u8(0).0, b""));
        assert!(!hello_ok(&Body::new().bytes(b"OTHER").u32(VERSION).bytes(b"abc").0, b"abc"));
    }

    /// A fake worker on a local socket: it answers HELLO with `version`, then reads one frame and closes.
    fn fake_worker(version: u32, reply: Option<(u8, Vec<u8>)>) -> (String, std::thread::JoinHandle<()>) {
        fake_worker_identity(version, build_id(), "a".repeat(64), reply)
    }

    fn fake_worker_identity(version: u32, build: String, digest: String, reply: Option<(u8, Vec<u8>)>) -> (String, std::thread::JoinHandle<()>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let (op, b) = read_frame(&mut s).unwrap();
            assert_eq!(op, HELLO);
            let mut r = Rd(&b);
            assert_eq!(r.bytes().unwrap(), MAGIC);
            assert_eq!(r.u32().unwrap(), VERSION);
            write_frame(&mut s, HELLO_OK, &Body::new().u32(version).str(&build).str(&digest).u32(4).u64(1 << 30).str("cuda").str("test").0).unwrap();
            let _ = read_frame(&mut s);
            if let Some((op, b)) = reply { write_frame(&mut s, op, &b).unwrap(); }
        });
        (addr, t)
    }

    #[test]
    fn hello_checks_version_and_model() {
        let (addr, t) = fake_worker(VERSION, None);
        let mut r = Remote::connect(&addr).unwrap();
        let h = r.hello().unwrap();
        assert_eq!((h.n_layer, h.backend.as_str()), (4, "cuda"));
        assert!(check_model(&addr, &h, &"a".repeat(64)).is_ok());
        assert!(check_model(&addr, &h, &"b".repeat(64)).unwrap_err().to_string().contains("different model file"));
        drop(r);
        t.join().unwrap();
        let (addr, t) = fake_worker(VERSION + 1, None);
        let e = Remote::connect(&addr).unwrap().hello().unwrap_err().to_string();
        assert!(e.contains("another protocol version"), "{e}");
        t.join().unwrap();
    }

    #[test]
    fn hello_rejects_wrong_build_and_malformed_digest() {
        for (build, digest, message) in [
            ("wrong".into(), "a".repeat(64), "different engine build"),
            (build_id(), "invalid".into(), "invalid checkpoint identity"),
        ] {
            let (addr, t) = fake_worker_identity(VERSION, build, digest, None);
            let e = Remote::connect(&addr).unwrap().hello().unwrap_err().to_string();
            assert!(e.contains(message), "{e}");
            t.join().unwrap();
        }
    }

    #[test]
    fn a_closed_worker_is_a_lost_connection_and_err_is_its_message() {
        let (addr, t) = fake_worker(VERSION, None);
        let mut r = Remote::connect(&addr).unwrap();
        r.hello().unwrap();
        let e = r.step(0, 1, &mut vec![0.0; 4]).unwrap_err().to_string();
        assert!(e.starts_with(&format!("lost connection to worker {addr}")), "{e}");
        t.join().unwrap();
        let (addr, t) = fake_worker(VERSION, Some((ERR, Body::new().str("out of step").0)));
        let mut r = Remote::connect(&addr).unwrap();
        r.hello().unwrap();
        let e = r.step(0, 1, &mut vec![0.0; 4]).unwrap_err().to_string();
        assert_eq!(e, format!("worker {addr}: out of step"));
        t.join().unwrap();
    }
}
