//! Explicitly configured persistent Core ML policy helper. No model tokens or
//! paths are sent over the pipe; the helper can only suggest a draft ceiling.
//! The worker owns all blocking process I/O, with one outstanding request.

use std::{io::{Read, Write}, process::{Child, ChildStdin, Command, Stdio}, sync::mpsc::{self, Receiver}, time::Duration};

const TIMEOUT: Duration = Duration::from_secs(2);

pub(crate) struct Helper {
    child: Child,
    input: ChildStdin,
    result: Receiver<u8>,
}

impl Helper {
    pub(crate) fn configured() -> Option<Self> {
        // Apple Core ML is optional, not a portable NPU API.
        if !cfg!(target_os = "macos") { return None; }
        let exe = std::path::PathBuf::from(std::env::var_os("KITT_ANE_HELPER")?);
        let model = std::path::PathBuf::from(std::env::var_os("KITT_ANE_MODEL")?);
        if !exe.is_absolute() || !model.is_absolute() || !exe.is_file() || !model.exists() { return None; }
        Self::spawn(Command::new(exe).arg(model)).ok()
    }

    fn spawn(command: &mut Command) -> std::io::Result<Self> {
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
        let (Some(input), Some(mut output)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill(); let _ = child.wait();
            return Err(std::io::Error::other("helper pipes unavailable"));
        };
        let (send, result) = mpsc::sync_channel(1);
        let reader = std::thread::Builder::new().name("kitt-ane-reader".into()).spawn(move || {
            let mut byte = [0u8; 1];
            while output.read_exact(&mut byte).is_ok() {
                if send.try_send(byte[0]).is_err() { break; }
            }
        });
        if let Err(e) = reader { let _ = child.kill(); let _ = child.wait(); return Err(e); }
        Ok(Self { child, input, result })
    }

    /// Exactly one byte, 0..16 or 255 for unavailable. A timeout or malformed
    /// response disables this helper for the process; never queue more requests.
    pub(crate) fn advise(&mut self, features: [f32; 4]) -> Result<Option<u8>, ()> {
        if self.result.try_recv().is_ok() { return Err(()); }
        let [a, b, c, d] = features;
        writeln!(self.input, "{a:.4} {b:.4} {c:.4} {d:.4}").map_err(|_| ())?;
        self.input.flush().map_err(|_| ())?;
        match self.result.recv_timeout(TIMEOUT).map_err(|_| ())? {
            n @ 0..=16 => Ok(Some(n)),
            255 => Ok(None),
            _ => Err(()),
        }
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn timeout_bounds_missing_reply() {
        let mut helper = Helper::spawn(Command::new("/bin/sh").args(["-c",
            "read line; exec sleep 30"])).unwrap();
        let now = std::time::Instant::now();
        assert_eq!(helper.advise([0.0; 4]), Err(()));
        assert!(now.elapsed() < Duration::from_secs(10));
        drop(helper);
    }

    #[test]
    fn persistent_protocol_and_bad_response() {
        let mut helper = Helper::spawn(Command::new("/bin/sh").args(["-c",
            "read line; printf '\\003'; read line; printf '\\377'; read line; printf '\\021'"])).unwrap();
        assert_eq!(helper.advise([0.5; 4]), Ok(Some(3)));
        assert_eq!(helper.advise([0.0; 4]), Ok(None));
        assert_eq!(helper.advise([1.0; 4]), Err(()));
    }
}
