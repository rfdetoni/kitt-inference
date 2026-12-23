//! The source installer pins each build to one commit. Never self-replace a
//! running executable or download executable release assets from another fork.
use anyhow::{Context, ensure};
use std::process::Command;

const REPO: &str = "https://github.com/rfdetoni/kitt-inference.git";
const RAW: &str = "https://raw.githubusercontent.com/rfdetoni/kitt-inference";

fn main_revision(stdout: &str) -> anyhow::Result<&str> {
    let line = stdout.trim_end_matches(['\r', '\n']);
    let (sha, name) = line.split_once('\t').context("missing main ref")?;
    ensure!(
        name == "refs/heads/main" && sha.len() == 40
            && sha.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "unexpected main ref"
    );
    Ok(sha)
}

pub fn run(check: bool) -> anyhow::Result<()> {
    let output = Command::new("git")
        .args(["ls-remote", "--exit-code", "--heads", REPO, "refs/heads/main"])
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()
        .context("git is required to check the source revision")?;
    ensure!(output.status.success(), "could not resolve the KITT Inference main revision");
    let stdout = std::str::from_utf8(&output.stdout)?;
    let latest = main_revision(stdout)?;
    match option_env!("KITT_INFERENCE_BUILD_REVISION") {
        Some(rev) if rev == latest => {
            println!("Source revision is current: {latest}");
            return Ok(());
        }
        Some(rev) => println!("Installed source: {rev}; current main: {latest}"),
        None => println!("Installed source revision unknown; current main: {latest}"),
    }
    if !check {
        println!("Stop inference before updating. Download and review the installer from the pinned commit, then run:");
        #[cfg(windows)]
        println!("Invoke-WebRequest '{RAW}/{latest}/install.ps1' -OutFile install.ps1\n.\\install.ps1 -Rev {latest}");
        #[cfg(not(windows))]
        println!("curl -fsSLo install.sh {RAW}/{latest}/install.sh\nbash install.sh --rev {latest}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_only_exact_main_ref() {
        let sha = "0123456789abcdef0123456789abcdef01234567";
        assert_eq!(main_revision(&format!("{sha}\trefs/heads/main\n")).unwrap(), sha);
        for invalid in [
            format!("{sha}\trefs/heads/main\n{sha}\trefs/heads/other"),
            format!("{sha}\trefs/tags/main"),
            "HEAD\trefs/heads/main".to_string(),
            format!("{}\trefs/heads/main", sha.to_uppercase()),
        ] {
            assert!(main_revision(&invalid).is_err());
        }
    }
}
