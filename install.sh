#!/usr/bin/env bash
set -euo pipefail

for tool in git cargo install mktemp; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'Missing required command: %s\n' "$tool" >&2
        exit 1
    fi
done

work_dir=$(mktemp -d "${TMPDIR:-/tmp}/kitt-inference-install.XXXXXXXX")
staged_binary=
trap 'rm -rf -- "$work_dir"; if [[ -n "$staged_binary" ]]; then rm -f -- "$staged_binary"; fi' EXIT
git clone --depth 1 --single-branch --branch main \
    https://github.com/rfdetoni/kitt-inference.git "$work_dir/source"

CARGO_TARGET_DIR="$work_dir/target" cargo build \
    --manifest-path "$work_dir/source/Cargo.toml" --release --locked

bin_dir="${HOME:?HOME must be set}/.local/bin"
mkdir -p -- "$bin_dir"
staged_binary=$(mktemp "$bin_dir/.kitt-inference.XXXXXXXX")
install -m 755 "$work_dir/target/release/kitt-inference" "$staged_binary"
mv -f -- "$staged_binary" "$bin_dir/kitt-inference"
staged_binary=
printf 'Installed kitt-inference to %s/kitt-inference\n' "$bin_dir"
