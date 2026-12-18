"""Exercise the curl installer's clone, build, and installation without network."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class InstallerTest(unittest.TestCase):
    def test_installs_binary_built_from_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            log = root / "git.log"
            git = fake_bin / "git"
            git.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$TEST_GIT_LOG"\n')
            cargo = fake_bin / "cargo"
            cargo.write_text('#!/bin/sh\nmkdir -p "$CARGO_TARGET_DIR/release"\n'
                             'printf "#!/bin/sh\\necho test-version\\n" > "$CARGO_TARGET_DIR/release/kitt-inference"\n')
            git.chmod(0o755)
            cargo.chmod(0o755)
            env = dict(os.environ, HOME=str(root), TMPDIR=str(root), TEST_GIT_LOG=str(log),
                       PATH=f"{fake_bin}:{os.environ['PATH']}")
            script = Path(__file__).resolve().parents[1] / "install.sh"
            subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
            args = log.read_text().splitlines()
            self.assertEqual(args[:6], ["clone", "--depth", "1", "--single-branch", "--branch", "main"])
            self.assertEqual(args[6], "https://github.com/rfdetoni/kitt-inference.git")
            binary = root / ".local/bin/kitt-inference"
            self.assertEqual(subprocess.check_output([binary], text=True).strip(), "test-version")
            self.assertFalse(list(root.glob("kitt-inference-install.*")))


if __name__ == "__main__":
    unittest.main()
