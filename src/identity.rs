//! Persistent server identity and per-process boot identity.

use anyhow::{Context, bail};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct Identity {
    pub server_id: String,
    pub boot_id: String,
    _lock: fs::File,
}

fn uuid() -> anyhow::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::getrandom(&mut bytes)
        .map_err(|e| anyhow::anyhow!("secure random source failed: {e}"))?;
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Ok(format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    ))
}

fn valid_uuid(s: &str) -> bool {
    s.len() == 36
        && s.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            14 => b == b'4',
            19 => matches!(b, b'8' | b'9' | b'a' | b'b'),
            _ => b.is_ascii_digit() || (b'a'..=b'f').contains(&b),
        })
}

/// Resolve the per-installation state directory; no existing upstream directory is reused.
pub fn state_dir() -> anyhow::Result<PathBuf> {
    let nonempty = |key: &str| {
        std::env::var_os(key)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if let Some(dir) = nonempty("KITT_INFERENCE_STATE_DIR") {
        return Ok(dir);
    }
    if let Some(dir) = nonempty("XDG_STATE_HOME") {
        return Ok(dir.join("kitt-inference"));
    }
    if let Some(dir) = nonempty("LOCALAPPDATA") {
        return Ok(dir.join("kitt-inference").join("state"));
    }
    let home = nonempty("HOME")
        .or_else(|| nonempty("USERPROFILE"))
        .context("no state directory; set KITT_INFERENCE_STATE_DIR")?;
    Ok(home.join(".local").join("state").join("kitt-inference"))
}

fn read_id(path: &Path) -> anyhow::Result<String> {
    let meta = fs::symlink_metadata(path).context("cannot inspect server identity")?;
    anyhow::ensure!(
        meta.file_type().is_file() && meta.len() == 36,
        "invalid server identity file"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        anyhow::ensure!(
            meta.permissions().mode() & 0o077 == 0,
            "server identity file must be private"
        );
    }
    let mut id = String::new();
    fs::File::open(path)
        .context("cannot open server identity")?
        .take(37)
        .read_to_string(&mut id)
        .context("cannot read server identity")?;
    anyhow::ensure!(valid_uuid(&id), "invalid server identity contents");
    Ok(id)
}

struct TempFile(PathBuf);
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl Identity {
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        if !dir.is_absolute() {
            bail!("state directory must be an absolute path");
        }
        if let Some(parent) = dir.parent() {
            fs::create_dir_all(parent).context("cannot create state parent")?;
        }
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(dir) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
            Err(e) => return Err(e).context("cannot create state directory"),
        }
        let meta = fs::symlink_metadata(dir).context("cannot inspect state directory")?;
        anyhow::ensure!(
            meta.file_type().is_dir(),
            "state directory must not be a symlink"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            anyhow::ensure!(
                meta.permissions().mode() & 0o077 == 0,
                "state directory must be private"
            );
        }

        let path = dir.join("server-id");
        let server_id = match fs::symlink_metadata(&path) {
            Ok(_) => read_id(&path)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let id = uuid()?;
                let temp_path = dir.join(format!(".server-id-{}", uuid()?));
                let mut options = OpenOptions::new();
                options.write(true).create_new(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    options.mode(0o600);
                }
                let mut file = options
                    .open(&temp_path)
                    .context("cannot create temporary server identity")?;
                let temp = TempFile(temp_path);
                file.write_all(id.as_bytes())
                    .context("cannot write server identity")?;
                file.sync_all()
                    .context("cannot synchronize server identity")?;
                drop(file);
                match fs::hard_link(&temp.0, &path) {
                    Ok(()) => {
                        #[cfg(unix)]
                        fs::File::open(dir)
                            .context("cannot open state directory for synchronization")?
                            .sync_all()
                            .context("cannot synchronize state directory")?;
                        id
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => read_id(&path)?,
                    Err(e) => return Err(e).context("cannot publish server identity atomically"),
                }
            }
            Err(e) => return Err(e).context("cannot inspect server identity"),
        };
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .context("cannot open server identity for locking")?;
        lock.try_lock().map_err(|e| {
            anyhow::anyhow!("state directory is already in use or cannot be locked: {e}")
        })?;
        Ok(Self {
            server_id,
            boot_id: uuid()?,
            _lock: lock,
        })
    }
}

/// Incremental SHA-256 hasher (FIPS 180-4) for deterministic semantic fingerprints.
pub struct Sha256 {
    state: [u32; 8],
    len: u64,
    buf: [u8; 64],
    pos: usize,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            len: 0,
            buf: [0; 64],
            pos: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        if self.pos > 0 {
            let take = (64 - self.pos).min(data.len());
            self.buf[self.pos..self.pos + take].copy_from_slice(&data[..take]);
            self.pos += take;
            data = &data[take..];
            if self.pos == 64 {
                let block = self.buf;
                self.compress(&block);
                self.pos = 0;
            }
        }
        while data.len() >= 64 {
            let (block, rest) = data.split_at(64);
            self.compress(block.try_into().unwrap());
            data = rest;
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.pos = data.len();
        }
    }

    pub fn finish_hex(mut self) -> String {
        let bits = self.len * 8;
        self.update(&[0x80]);
        if self.pos > 56 {
            let pad = [0u8; 64];
            self.update(&pad[..64 - self.pos]);
        }
        if self.pos < 56 {
            let pad = [0u8; 56];
            self.update(&pad[..56 - self.pos]);
        }
        self.update(&bits.to_be_bytes());
        self.state.iter().map(|w| format!("{w:08x}")).collect()
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(chunk.try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g; g = f; f = e; e = d.wrapping_add(temp1);
            d = c; c = b; b = a; a = temp1.wrapping_add(temp2);
        }
        for (s, v) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Sha256;

    #[test]
    fn sha256_matches_nist_vectors() {
        let mut h = Sha256::new();
        h.update(b"");
        assert_eq!(h.finish_hex(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(h.finish_hex(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
