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
