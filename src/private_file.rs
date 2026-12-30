//! Private persistence for files that hold conversation content (chat history, lookup caches, usage logs,
//! sandbox files): the same pattern the prompt cache (`gpu_model::write_states`), the calibration commit and
//! the XKV export already use — a uniquely named temporary file created with `create_new` and mode `0o600`
//! on Unix, flushed and synced, then renamed over the destination. A link planted at the destination is
//! replaced, never written through, and a failed write leaves the previous file intact. On non-Unix the
//! mode is not applied (no ACL handling), as in the existing call sites.
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Creates `path` and any missing ancestors; directories this creates get mode `0o700` on Unix. A directory
/// that already exists (a path the user chose) keeps its permissions.
pub fn create_private_dir_all(path: &Path) -> io::Result<()> {
    if path.as_os_str().is_empty() { return Ok(()); }
    let mut missing = Vec::new();
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p.as_os_str().is_empty() { break; }
        match std::fs::metadata(p) {
            Ok(m) if m.is_dir() => break,
            Ok(_) => return Err(io::Error::new(io::ErrorKind::NotADirectory, format!("{}: not a directory", p.display()))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => { missing.push(p.to_path_buf()); cur = p.parent(); }
            Err(e) => return Err(e),
        }
    }
    for dir in missing.iter().rev() {
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        { use std::os::unix::fs::DirBuilderExt; builder.mode(0o700); }
        match builder.create(dir) {
            Ok(()) => {}
            // Another writer created it meanwhile; accept a directory, refuse anything else.
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && dir.is_dir() => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Opens a new private temporary file beside `path` (`<name>.tmp-<random>`): `create_new`, so a link planted
/// at the temporary name is refused, and mode `0o600` on Unix. Returns the file and its path.
fn create_private_temp(path: &Path) -> io::Result<(File, std::path::PathBuf)> {
    let name = path.file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("{}: no file name", path.display())))?;
    for _ in 0..4 {
        let mut random = [0u8; 16];
        getrandom::getrandom(&mut random).map_err(|e| io::Error::other(format!("secure random: {e}")))?;
        let mut tmp_name = name.to_os_string();
        tmp_name.push(format!(".tmp-{:032x}", u128::from_le_bytes(random)));
        let tmp = path.with_file_name(tmp_name);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        { use std::os::unix::fs::OpenOptionsExt; options.mode(0o600); }
        match options.open(&tmp) {
            Ok(f) => return Ok((f, tmp)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{}: could not create a private temporary file", path.display())))
}

/// Writes `path` through a private temporary file renamed into place, creating missing parent directories
/// with [`create_private_dir_all`]. The renamed file keeps the temporary's `0o600` (Unix), so a restriction
/// set by hand is not dropped by the next save; a file left at `0o644` by an older version is replaced at
/// `0o600` on its next write. If `write` fails, the previous file is left intact and no temporary remains.
pub fn write_private_atomic(path: &Path, write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>) -> io::Result<()> {
    if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() {
        create_private_dir_all(parent)?;
    }
    let (file, tmp) = create_private_temp(path)?;
    let result = (|| {
        let mut out = BufWriter::new(file);
        write(&mut out)?;
        out.flush()?;
        out.get_ref().sync_all()?;
        drop(out);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() { let _ = std::fs::remove_file(&tmp); }
    result
}

/// [`write_private_atomic`] for a whole in-memory payload.
pub fn write_private_atomic_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_private_atomic(path, |out| out.write_all(bytes))
}

/// Opens `path` for appending, creating it with mode `0o600` on Unix when it does not exist yet. An
/// existing file keeps its permissions (an older `0o644` log needs a one-time `chmod`).
pub fn open_private_append(path: &Path) -> io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    { use std::os::unix::fs::OpenOptionsExt; options.mode(0o600); }
    options.open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("kitt-private-file-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    #[test]
    fn atomic_write_round_trip_and_failure_keeps_previous() {
        let root = root("atomic");
        let path = root.join("deep/nested/file.json");
        write_private_atomic_bytes(&path, b"one").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"one");
        let failed = write_private_atomic(&path, |out| { out.write_all(b"partial")?; Err(io::Error::other("boom")) });
        assert!(failed.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"one");
        let leftover: Vec<_> = std::fs::read_dir(path.parent().unwrap()).unwrap().flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-")).collect();
        assert!(leftover.is_empty(), "leftover tmp files: {leftover:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn modes_are_private_and_existing_dirs_are_left_alone() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let root = root("modes");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = root.join("chats/chat0001.json");
        write_private_atomic_bytes(&path, b"secret").unwrap();
        assert_eq!(mode(&path), 0o600);
        assert_eq!(mode(&root.join("chats")), 0o700, "directory created by the app");
        assert_eq!(mode(&root), 0o755, "pre-existing directory untouched");
        // A rewrite keeps 0o600 even over a file an older version left at 0o644.
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_private_atomic_bytes(&path, b"again").unwrap();
        assert_eq!(mode(&path), 0o600);
        // The append log is born private; an existing file keeps its mode.
        let log = root.join("usage.log");
        drop(open_private_append(&log).unwrap());
        assert_eq!(mode(&log), 0o600);
        std::fs::set_permissions(&log, std::fs::Permissions::from_mode(0o644)).unwrap();
        drop(open_private_append(&log).unwrap());
        assert_eq!(mode(&log), 0o644);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_at_the_destination_is_replaced_never_followed() {
        let root = root("link");
        std::fs::create_dir_all(&root).unwrap();
        let outside = root.join("outside.txt");
        std::fs::write(&outside, "keep").unwrap();
        let path = root.join("file.json");
        std::os::unix::fs::symlink(&outside, &path).unwrap();
        write_private_atomic_bytes(&path, b"new").unwrap();
        assert!(std::fs::symlink_metadata(&path).unwrap().is_file());
        assert_eq!(std::fs::read_to_string(&outside).unwrap(), "keep");
        let _ = std::fs::remove_dir_all(&root);
    }
}
