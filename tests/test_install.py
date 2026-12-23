"""Exercise source install/update without network, compilers or model files."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SHA = "0123456789abcdef0123456789abcdef01234567"
SCRIPT = Path(__file__).resolve().parents[1] / "install.sh"


class InstallerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        self.log = self.root / "git.log"
        git = fake_bin / "git"
        git.write_text(
            '#!/bin/sh\nprintf "%s\\n" "$*" >> "$TEST_GIT_LOG"\n'
            'case "$1" in\n'
            'ls-remote) printf "%s\\trefs/heads/main\\n" "$TEST_SHA";;\n'
            'init) mkdir -p "$3";;\n'
            '-C) case "$3" in rev-parse) echo "${TEST_HEAD:-$TEST_SHA}";; esac;;\n'
            'esac\n'
        )
        cargo = fake_bin / "cargo"
        cargo.write_text(
            '#!/bin/sh\n'
            '[ "$*" = "build --release --locked" ] || exit 3\n'
            '[ "$KITT_INFERENCE_BUILD_REVISION" = "$TEST_SHA" ] || exit 4\n'
            '[ -z "$TEST_FAIL" ] || exit 9\n'
            'mkdir -p "$CARGO_TARGET_DIR/release"\n'
            'printf "#!/bin/sh\\necho kitt-inference 0.2.2\\n" > "$CARGO_TARGET_DIR/release/kitt-inference"\n'
            'chmod +x "$CARGO_TARGET_DIR/release/kitt-inference"\n'
        )
        git.chmod(0o755)
        cargo.chmod(0o755)
        self.env = dict(os.environ, HOME=str(self.root), TMPDIR=str(self.root), TEST_GIT_LOG=str(self.log),
                        TEST_SHA=SHA, PATH=f"{fake_bin}:{os.environ['PATH']}")
        self.binary = self.root / ".local/bin/kitt-inference"

    def install(self, *args, **extra):
        result = subprocess.run(["bash", str(SCRIPT), *args], env=dict(self.env, **extra),
                                capture_output=True, text=True)
        self.assertFalse(list(self.root.glob("kitt-inference-install.*")))
        return result

    def test_installs_from_resolved_main_commit(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = self.log.read_text()
        self.assertIn("ls-remote --exit-code --heads https://github.com/rfdetoni/kitt-inference.git refs/heads/main", commands)
        self.assertIn(f"fetch --depth 1 https://github.com/rfdetoni/kitt-inference.git {SHA}", commands)
        self.assertEqual(subprocess.check_output([self.binary], text=True).strip(), "kitt-inference 0.2.2")
        self.assertIn(SHA, result.stdout)

    def test_explicit_revision_and_custom_destination(self):
        dest = self.root / "custom bin"
        result = self.install("--rev", SHA, "--bin-dir", str(dest))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("ls-remote", self.log.read_text())
        self.assertTrue((dest / "kitt-inference").is_file())
        self.assertFalse(self.binary.exists())

    def test_failed_build_and_wrong_revision_preserve_existing_binary(self):
        self.binary.parent.mkdir(parents=True)
        self.binary.write_text("original executable")
        for changes in ({"TEST_FAIL": "1"}, {"TEST_HEAD": "f" * 40}):
            with self.subTest(changes=changes):
                result = self.install(**changes)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.binary.read_text(), "original executable")

    def test_update_does_not_touch_data(self):
        data = self.root / ".local/share/kitt-inference/models/model.gguf"
        data.parent.mkdir(parents=True)
        data.write_bytes(b"personal model")
        self.binary.parent.mkdir(parents=True, exist_ok=True)
        self.binary.write_text("original executable")
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(data.read_bytes(), b"personal model")
        self.assertEqual(subprocess.check_output([self.binary], text=True).strip(), "kitt-inference 0.2.2")

    def test_rejects_symbolic_destination_and_invalid_sha(self):
        self.binary.parent.mkdir(parents=True)
        target = self.root / "original"
        target.write_text("untouched")
        self.binary.symlink_to(target)
        self.assertNotEqual(self.install("--rev", "main").returncode, 0)
        self.assertNotEqual(self.install("--rev", SHA).returncode, 0)
        self.assertTrue(self.binary.is_symlink())
        self.assertEqual(target.read_text(), "untouched")


if __name__ == "__main__":
    unittest.main()
