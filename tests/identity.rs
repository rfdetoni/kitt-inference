use kitt_inference::identity::Identity;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        loop {
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("kitt-identity-{}-{n}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("cannot create test directory: {e}"),
            }
        }
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn concurrent_initialization_allows_one_server_and_preserves_identity() {
    let temp = Temp::new();
    let dir = temp.0.join("state");
    let barrier = Arc::new(Barrier::new(8));
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let dir = dir.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                Identity::load(&dir)
            })
        })
        .collect();
    let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    let identities: Vec<_> = results.into_iter().filter_map(Result::ok).collect();
    assert_eq!(identities.len(), 1);
    let first_id = identities[0].server_id.clone();
    let first_boot = identities[0].boot_id.clone();
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    assert!(Identity::load(&dir).is_err());
    drop(identities);
    let restart = Identity::load(&dir).unwrap();
    assert_eq!(restart.server_id, first_id);
    assert_ne!(restart.boot_id, first_boot);
    assert_ne!(
        Identity::load(&temp.0.join("second")).unwrap().server_id,
        first_id
    );
}

#[test]
fn corrupt_or_linked_identity_is_rejected_without_overwriting() {
    let temp = Temp::new();
    let dir = temp.0.join("state");
    let id = Identity::load(&dir).unwrap();
    #[cfg(unix)]
    let original_id = id.server_id.clone();
    drop(id);
    let path = dir.join("server-id");
    std::fs::write(&path, "invalid").unwrap();
    assert!(Identity::load(&dir).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "invalid");
    #[cfg(unix)]
    {
        std::fs::remove_file(&path).unwrap();
        let target = temp.0.join("target");
        std::fs::write(&target, &original_id).unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();
        assert!(Identity::load(&dir).is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), original_id);
    }
}

#[cfg(unix)]
#[test]
fn insecure_or_symlinked_state_directory_is_rejected() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let temp = Temp::new();
    let dir = temp.0.join("insecure");
    std::fs::create_dir(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(Identity::load(&dir).is_err());
    let link = temp.0.join("link");
    symlink(&dir, &link).unwrap();
    assert!(Identity::load(&link).is_err());
    assert!(!dir.join("server-id").exists());
}
