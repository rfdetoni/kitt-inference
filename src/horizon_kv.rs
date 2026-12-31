//! Bounded, exact F16 latent pages with private encrypted cold storage.
//! Inspired by HorizonKV (Ash Hart, MIT); independent Rust implementation.
use anyhow::{Context, ensure};
use ring::aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey};
use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Mutex,
};
use zeroize::Zeroizing;

pub const PAGE_TOKENS: usize = 32;
const TAG_BYTES: usize = 16;

#[derive(Clone, Debug)]
pub struct Config {
    pub directory: PathBuf,
    pub hot_tokens: usize,
    pub disk_bytes: usize,
    pub prefetch: bool,
    /// Optional per-head absolute L2 tolerance; otherwise exact F16.
    pub epsilon: Option<f64>,
}

impl Config {
    /// Conservative aggregate cache plan. Includes cold record tags, in-memory
    /// nonce table, hot pages, and eight staging pages per layer.
    pub fn estimate(&self, ctx: usize, width: usize, layers: usize) -> Option<(usize, usize)> {
        if self
            .epsilon
            .is_some_and(|e| !e.is_finite() || e <= 0. || e > 1.)
            || ctx == 0
            || width == 0
            || layers == 0
            || self.hot_tokens < PAGE_TOKENS
            || self.hot_tokens % PAGE_TOKENS != 0
        {
            return None;
        }
        let pages = ctx.div_ceil(PAGE_TOKENS);
        let hot = pages.min(self.hot_tokens / PAGE_TOKENS);
        let cold = pages.checked_sub(hot)?;
        let page_bytes = width.checked_mul(PAGE_TOKENS)?.checked_mul(2)?;
        let disk = cold
            .checked_mul(page_bytes.checked_add(TAG_BYTES)?)?
            .checked_mul(layers)?;
        let summary = if self.epsilon.is_some() {
            width.checked_mul(8)?.checked_add(32)?
        } else {
            0
        };
        let metadata = 8usize.checked_add(summary)?;
        let ram = hot
            .checked_add(8)?
            .checked_mul(page_bytes)?
            .checked_add(cold.checked_mul(metadata)?.checked_mul(2)?)?
            .checked_mul(layers)?;
        (disk <= self.disk_bytes).then_some((ram, disk))
    }
}

struct Archive {
    file: Mutex<File>,
    // Unix unlinks immediately; Windows retains a random name until drop.
    key: LessSafeKey,
    high_nonce: u64,
    nonces: Vec<u64>,
    page_bytes: usize,
}

fn random<const N: usize>() -> anyhow::Result<[u8; N]> {
    let mut bytes = [0; N];
    getrandom::getrandom(&mut bytes).map_err(|e| anyhow::anyhow!("HKV entropy: {e}"))?;
    Ok(bytes)
}

fn nonce(counter: u64) -> Nonce {
    let mut bytes = [0; 12];
    bytes[4..].copy_from_slice(&counter.to_be_bytes());
    Nonce::assume_unique_for_key(bytes)
}

impl Archive {
    fn new(dir: &Path, page_bytes: usize) -> anyhow::Result<Self> {
        ensure!(dir.is_dir(), "HKV directory must exist");
        let mut secret = Zeroizing::new([0u8; 32]);
        getrandom::getrandom(&mut *secret).map_err(|e| anyhow::anyhow!("HKV key entropy: {e}"))?;
        let key = LessSafeKey::new(
            UnboundKey::new(&AES_256_GCM, &*secret)
                .map_err(|_| anyhow::anyhow!("HKV AEAD initialization failed"))?,
        );
        let path = dir.join(format!(".kitt-hkv-{:032x}", u128::from_le_bytes(random()?)));
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.custom_flags(0x04000000);
        }
        let file = options.open(&path).context("create private HKV archive")?;
        #[cfg(unix)]
        std::fs::remove_file(&path).context("unlink temporary HKV archive")?;
        Ok(Self {
            file: Mutex::new(file),
            key,
            high_nonce: 0,
            nonces: Vec::new(),
            page_bytes,
        })
    }

    fn offset(&self, page: usize) -> anyhow::Result<u64> {
        page.checked_mul(
            self.page_bytes
                .checked_add(TAG_BYTES)
                .context("HKV stride overflow")?,
        )
        .and_then(|x| u64::try_from(x).ok())
        .context("HKV offset overflow")
    }
    fn write(&mut self, page: usize, words: &[u16]) -> anyhow::Result<()> {
        ensure!(
            words.len().checked_mul(2) == Some(self.page_bytes) && page == self.nonces.len(),
            "HKV requires complete chronological pages"
        );
        let offset = self.offset(page)?;
        // Consume the nonce even when I/O fails; never reuse after rewind or reset.
        self.high_nonce = self
            .high_nonce
            .checked_add(1)
            .context("HKV nonce exhausted")?;
        let n = self.high_nonce;
        let mut bytes = Zeroizing::new(Vec::with_capacity(self.page_bytes + TAG_BYTES));
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        self.key
            .seal_in_place_append_tag(
                nonce(n),
                Aad::from((page as u64).to_be_bytes()),
                &mut *bytes,
            )
            .map_err(|_| anyhow::anyhow!("HKV encryption failed"))?;
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow::anyhow!("HKV archive lock poisoned"))?;
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(&bytes).context("HKV archive write failed")?;
        self.nonces.push(n);
        Ok(())
    }

    fn read(&self, page: usize) -> anyhow::Result<Vec<u16>> {
        let n = *self
            .nonces
            .get(page)
            .context("HKV page not in live prefix")?;
        let mut bytes = Zeroizing::new(vec![0; self.page_bytes + TAG_BYTES]);
        {
            let mut file = self
                .file
                .lock()
                .map_err(|_| anyhow::anyhow!("HKV archive lock poisoned"))?;
            file.seek(SeekFrom::Start(self.offset(page)?))?;
            file.read_exact(&mut bytes)
                .context("HKV archive truncated")?;
        }
        let plaintext = self
            .key
            .open_in_place(nonce(n), Aad::from((page as u64).to_be_bytes()), &mut bytes)
            .map_err(|_| anyhow::anyhow!("HKV archive authentication failed"))?;
        Ok(plaintext
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect())
    }
}

/// Hot pages are stored in exactly the same F16 representation as the
/// contiguous cache; cold pages are encrypted, never lossy or shared.
pub(crate) struct Pages {
    width: usize,
    hot_limit: usize,
    hot: VecDeque<Vec<u16>>,
    archive: Archive,
    prefetch: bool,
    len: usize,
    epsilon: Option<f64>,
    summaries: Vec<Summary>,
}
impl Pages {
    pub fn new(width: usize, ctx: usize, config: &Config) -> anyhow::Result<Self> {
        config
            .estimate(ctx, width, 1)
            .context("invalid HKV page or disk budget")?;
        let page_bytes = width
            .checked_mul(PAGE_TOKENS * 2)
            .context("HKV page overflow")?;
        Ok(Self {
            width,
            hot_limit: config.hot_tokens / PAGE_TOKENS,
            hot: VecDeque::new(),
            archive: Archive::new(&config.directory, page_bytes)?,
            prefetch: config.prefetch,
            len: 0,
            epsilon: config.epsilon,
            summaries: Vec::new(),
        })
    }

    pub fn push(&mut self, row: impl Iterator<Item = u16>) -> anyhow::Result<()> {
        if self.len % PAGE_TOKENS == 0 {
            if self.hot.len() == self.hot_limit {
                let page = self.hot.front().context("HKV hot page missing")?;
                let summary = self.epsilon.map(|_| Summary::new(page, self.width));
                self.archive.write(self.archive.nonces.len(), page)?;
                if let Some(summary) = summary {
                    self.summaries.push(summary);
                }
                self.hot.pop_front();
            }
            self.hot
                .push_back(Vec::with_capacity(PAGE_TOKENS * self.width));
        }
        let page = self.hot.back_mut().context("HKV hot tail missing")?;
        page.extend(row);
        self.len += 1;
        Ok(())
    }

    pub fn truncate(&mut self, len: usize) -> anyhow::Result<()> {
        ensure!(len <= self.len, "HKV cannot grow by truncating");
        if len == self.len {
            return Ok(());
        }
        let keep = len.div_ceil(PAGE_TOKENS);
        let tail = len % PAGE_TOKENS;
        let cold = self.archive.nonces.len();
        if len == 0 {
            self.hot.clear();
            self.archive.nonces.clear();
            self.summaries.clear();
        } else if keep <= cold {
            // Promote the last retained cold page, even when complete, so
            // future re-appends always have a valid chronological hot tail.
            let mut last = self.archive.read(keep - 1)?;
            if tail != 0 {
                last.truncate(tail * self.width);
            }
            self.hot.clear();
            self.hot.push_back(last);
            self.archive.nonces.truncate(keep - 1);
            self.summaries.truncate(keep - 1);
        } else {
            self.hot.truncate(keep - cold);
            if tail != 0 {
                self.hot
                    .back_mut()
                    .context("HKV missing last page")?
                    .truncate(tail * self.width);
            }
        }
        self.len = len;
        Ok(())
    }

    /// Attempt an explicitly configured residual approximation. Exact hot
    /// rows and up to four highest-priority cold pages participate normally.
    /// Discard the approximation entirely if any head exceeds the tolerance.
    pub fn residual(&self, q: &[f32], rank: usize, scale: f32) -> anyhow::Result<Option<Vec<f32>>> {
        let Some(epsilon) = self.epsilon else {
            return Ok(None);
        };
        if self.summaries.len() <= 4 {
            return Ok(None);
        }
        let scale = scale as f64;
        let heads = q.len() / self.width;
        let mut priority = vec![0f64; self.summaries.len()];
        for query in q.chunks_exact(self.width) {
            let norm = query
                .iter()
                .map(|&x| (x as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let max = self
                .summaries
                .iter()
                .map(|s| s.log_bounds(query, norm, scale).2)
                .fold(f64::NEG_INFINITY, f64::max);
            for (p, s) in priority.iter_mut().zip(&self.summaries) {
                let upper = s.log_bounds(query, norm, scale).2;
                *p = p.max((upper - max).exp() * s.radius);
            }
        }
        let mut picked = Vec::with_capacity(4);
        for _ in 0..4.min(priority.len()) {
            let Some((p, _)) = priority
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
            else {
                break;
            };
            picked.push(p);
            priority[p] = f64::NEG_INFINITY;
        }
        picked.sort_unstable();
        let fetched = picked
            .iter()
            .map(|&p| self.archive.read(p))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut out = Vec::with_capacity(heads * rank);
        for query in q.chunks_exact(self.width) {
            let norm = query
                .iter()
                .map(|&x| (x as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let score = |row: &[u16]| {
                row.iter()
                    .zip(query)
                    .map(|(&v, &x)| half::f16::from_bits(v).to_f64() * x as f64)
                    .sum::<f64>()
                    * scale
            };
            let mut max = f64::NEG_INFINITY;
            for p in self.hot.iter().chain(&fetched) {
                for row in p.chunks_exact(self.width) {
                    max = max.max(score(row));
                }
            }
            for (i, s) in self.summaries.iter().enumerate() {
                if picked.binary_search(&i).is_err() {
                    max = max.max(s.log_bounds(query, norm, scale).2);
                }
            }
            if !max.is_finite() {
                return Ok(None);
            }
            let mut exact_num = vec![0f64; rank];
            let mut exact_den = 0.;
            for p in self.hot.iter().chain(&fetched) {
                for row in p.chunks_exact(self.width) {
                    let w = (score(row) - max).exp();
                    exact_den += w;
                    for (d, &v) in exact_num.iter_mut().zip(row) {
                        *d += w * half::f16::from_bits(v).to_f64();
                    }
                }
            }
            let mut den = exact_den;
            let mut lower = exact_den;
            let mut num = exact_num;
            for (i, s) in self.summaries.iter().enumerate() {
                if picked.binary_search(&i).is_ok() {
                    continue;
                }
                let (lo, mid, _) = s.log_bounds(query, norm, scale);
                let w = PAGE_TOKENS as f64 * (mid - max).exp();
                lower += PAGE_TOKENS as f64 * (lo - max).exp();
                den += w;
                for (d, &v) in num.iter_mut().zip(&s.mean) {
                    *d += w * v;
                }
            }
            if !den.is_finite() || den <= 0. || lower <= f64::MIN_POSITIVE {
                return Ok(None);
            }
            for v in &mut num {
                *v /= den;
            }
            let mut error = 0.;
            for (i, s) in self.summaries.iter().enumerate() {
                if picked.binary_search(&i).is_ok() {
                    continue;
                }
                let (lo, mid, hi) = s.log_bounds(query, norm, scale);
                let n = PAGE_TOKENS as f64;
                let low = n * (lo - max).exp();
                let est = n * (mid - max).exp();
                let high = n * (hi - max).exp().max(f64::MIN_POSITIVE);
                let gap = num
                    .iter()
                    .zip(&s.mean)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                error += high * s.radius + (high - est).max(est - low) * gap;
            }
            // Guard the floating-point implementation. This is a local
            // attention estimate, not a guarantee on model logits or tokens.
            let rounded = num
                .iter()
                .map(|&v| (v - v as f32 as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            if !error.is_finite() || error / lower * 1.000001 + rounded + 1e-8 > epsilon {
                return Ok(None);
            }
            out.extend(num.iter().map(|&v| v as f32));
        }
        Ok(Some(out))
    }

    pub fn for_pages(
        &self,
        mut apply: impl FnMut(&[u16]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let cold = self.archive.nonces.len();
        if self.prefetch && cold >= 8 {
            // Exactly one page can be read ahead; no unbounded I/O queue.
            std::thread::scope(|scope| -> anyhow::Result<()> {
                let (tx, rx) = std::sync::mpsc::sync_channel(0);
                std::thread::Builder::new()
                    .name("hkv-read".into())
                    .spawn_scoped(scope, move || {
                        for p in 0..cold {
                            if tx.send(self.archive.read(p)).is_err() {
                                break;
                            }
                        }
                    })?;
                // The receiver is dropped on any error before scope joins.
                for page in rx {
                    apply(&page?)?;
                }
                Ok(())
            })?;
        } else {
            for p in 0..cold {
                apply(&self.archive.read(p)?)?;
            }
        }
        for page in &self.hot {
            apply(page)?;
        }
        Ok(())
    }
}

// Stored F16 values are finite and bounded by construction. The full latent
// plus RoPE Euclidean radius overbounds the value-only latent radius.
struct Summary {
    mean: Vec<f64>,
    radius: f64,
}
impl Summary {
    fn new(page: &[u16], width: usize) -> Self {
        let mut mean = vec![0f64; width];
        for row in page.chunks_exact(width) {
            for (m, &v) in mean.iter_mut().zip(row) {
                *m += half::f16::from_bits(v).to_f64() / PAGE_TOKENS as f64;
            }
        }
        let radius = page
            .chunks_exact(width)
            .map(|row| {
                row.iter()
                    .zip(&mean)
                    .map(|(&v, &m)| (half::f16::from_bits(v).to_f64() - m).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0f64, f64::max)
            * 1.000000001
            + 1e-12;
        Self { mean, radius }
    }
    fn log_bounds(&self, q: &[f32], norm: f64, scale: f64) -> (f64, f64, f64) {
        let mid = q
            .iter()
            .zip(&self.mean)
            .map(|(&a, &b)| a as f64 * b)
            .sum::<f64>()
            * scale;
        let round = q
            .iter()
            .zip(&self.mean)
            .map(|(&a, &b)| (a as f64 * b).abs())
            .sum::<f64>()
            * scale
            * 1e-10
            + 1e-12;
        let rad = norm * self.radius * scale * 1.000000001 + round;
        (mid - round, mid, mid + rad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config(epsilon: Option<f64>) -> Config {
        Config {
            directory: std::env::temp_dir(),
            hot_tokens: 32,
            disk_bytes: 16 << 20,
            prefetch: true,
            epsilon,
        }
    }

    #[test]
    fn encrypted_archive_rejects_tampering_and_never_reuses_nonce() {
        let mut a = Archive::new(&std::env::temp_dir(), 64).unwrap();
        let page = [123u16; 32];
        a.write(0, &page).unwrap();
        assert_eq!(a.read(0).unwrap(), page);
        let first = a.nonces[0];
        a.nonces.clear();
        a.write(0, &page).unwrap();
        assert!(a.nonces[0] > first);
        {
            let mut f = a.file.lock().unwrap();
            f.seek(SeekFrom::Start(0)).unwrap();
            let mut b = [0];
            f.read_exact(&mut b).unwrap();
            b[0] ^= 1;
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&b).unwrap();
        }
        assert!(
            a.read(0)
                .unwrap_err()
                .to_string()
                .contains("authentication")
        );
    }

    #[test]
    fn tiered_prefetch_rewind_and_context_budget() {
        let mut c = config(None);
        let (ram, disk) = c.estimate(320, 8, 32).unwrap();
        assert_eq!(disk, 9 * (32 * 8 * 2 + 16) * 32);
        assert!(ram > 32 * 8 * 2 * 32);
        c.disk_bytes = disk - 1;
        assert!(c.estimate(320, 8, 32).is_none());
        c.disk_bytes = 16 << 20;
        let mut pages = Pages::new(8, 320, &c).unwrap();
        for i in 0..320 {
            pages.push(std::iter::repeat_n(i as u16, 8)).unwrap();
        }
        assert_eq!(pages.hot.len(), 1);
        assert_eq!(pages.archive.nonces.len(), 9);
        let mut actual = Vec::new();
        pages
            .for_pages(|page| {
                actual.extend_from_slice(page);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            actual,
            (0..320)
                .flat_map(|i| std::iter::repeat_n(i as u16, 8))
                .collect::<Vec<_>>()
        );
        let n = pages.archive.high_nonce;
        pages.truncate(17).unwrap();
        for i in 17..128 {
            pages
                .push(std::iter::repeat_n((i + 1000) as u16, 8))
                .unwrap();
        }
        assert!(pages.archive.high_nonce > n);
        actual.clear();
        pages
            .for_pages(|page| {
                actual.extend_from_slice(page);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            actual,
            (0..128)
                .flat_map(|i| std::iter::repeat_n(if i < 17 { i } else { i + 1000 } as u16, 8))
                .collect::<Vec<_>>()
        );
        pages.truncate(0).unwrap();
        assert_eq!(pages.archive.nonces.len(), 0);
        assert!(pages.hot.is_empty());
    }

    #[test]
    fn residual_accepts_constant_pages_and_refuses_diffuse_nonuniform_pages() {
        let mut p = Pages::new(2, 320, &config(Some(0.0001))).unwrap();
        for _ in 0..320 {
            p.push([half::f16::from_f32(2.).to_bits(), 0].into_iter())
                .unwrap();
        }
        let actual = p
            .residual(&[0.25, 0.5], 1, 1.)
            .unwrap()
            .expect("constant page residual should qualify");
        assert!((actual[0] - 2.).abs() < 1e-6);
        p.truncate(0).unwrap();
        for i in 0..320 {
            let v = if i % 2 == 0 { 1. } else { -1. };
            p.push([half::f16::from_f32(v).to_bits(), 0].into_iter())
                .unwrap();
        }
        assert!(p.residual(&[0.25, 0.5], 1, 1.).unwrap().is_none());
    }
}
