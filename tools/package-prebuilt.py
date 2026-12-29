#!/usr/bin/env python3
"""Package only the executable and required notices for the CI build."""
import pathlib
import platform
import zipfile

root = pathlib.Path(__file__).resolve().parents[1]
system = platform.system().lower()
if system not in ("linux", "windows") or platform.machine().lower() not in ("x86_64", "amd64"):
    raise SystemExit("unsupported prebuilt platform")
name = "kitt-inference" + (".exe" if system == "windows" else "")
dist = root / "dist"
dist.mkdir(exist_ok=True)
with zipfile.ZipFile(dist / f"kitt-inference-{system}-amd64-v3.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
    bundle.write(root / "target/release" / name, name)
    for notice in ("LICENSE.md", "NOTICE.md", "UPSTREAM.md"):
        bundle.write(root / notice, notice)
