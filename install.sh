#!/usr/bin/env bash
# Source install/update; never alter models, configuration, or caches.
set -euo pipefail

repo=https://github.com/rfdetoni/kitt-inference.git
rev=
bin_dir="${HOME:?HOME must be set}/.local/bin"
usage() { printf 'Usage: bash install.sh [--rev COMMIT_SHA] [--bin-dir DIRECTORY]\n'; }
while (( $# )); do
    case "$1" in
        --rev) [[ $# -ge 2 && -n "$2" ]] || { usage >&2; exit 2; }; rev=$2; shift 2 ;;
        --bin-dir) [[ $# -ge 2 && -n "$2" ]] || { usage >&2; exit 2; }; bin_dir=$2; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
for tool in git cargo install mktemp; do
    command -v "$tool" >/dev/null 2>&1 || { printf 'Missing required command: %s\n' "$tool" >&2; exit 1; }
done
if [[ -z "$rev" ]]; then
    ref=$(git ls-remote --exit-code --heads "$repo" refs/heads/main)
    rev=${ref%%$'\t'*}
    [[ "$ref" == "$rev"$'\t'refs/heads/main ]] || { echo 'Unexpected main ref' >&2; exit 1; }
fi
[[ "$rev" =~ ^[0-9a-f]{40}$ ]] || { echo 'Expected a full lowercase commit SHA' >&2; exit 2; }

work_dir=$(mktemp -d "${TMPDIR:-/tmp}/kitt-inference-install.XXXXXXXX")
staged_binary=
trap 'rm -rf -- "$work_dir"; if [[ -n "$staged_binary" ]]; then rm -f -- "$staged_binary"; fi' EXIT
git init -q "$work_dir/source"
git -C "$work_dir/source" fetch --depth 1 "$repo" "$rev"
git -C "$work_dir/source" checkout --detach FETCH_HEAD
[[ "$(git -C "$work_dir/source" rev-parse HEAD)" == "$rev" ]] || { echo 'Source revision mismatch' >&2; exit 1; }

(
    cd "$work_dir/source"
    KITT_INFERENCE_BUILD_REVISION="$rev" CARGO_TARGET_DIR="$work_dir/target" cargo build --release --locked
)
binary="$work_dir/target/release/kitt-inference"
version=$("$binary" --version)
[[ "$version" == kitt-inference\ * ]] || { echo 'Unexpected binary version' >&2; exit 1; }

mkdir -p -- "$bin_dir"
dest="$bin_dir/kitt-inference"
[[ ! -d "$dest" && ! -L "$dest" ]] || { echo 'Refusing directory/symlink executable destination' >&2; exit 1; }
staged_binary=$(mktemp "$bin_dir/.kitt-inference.XXXXXXXX")
install -m 755 "$binary" "$staged_binary"
mv -f -- "$staged_binary" "$dest"
staged_binary=
printf 'Installed %s (%s) to %s\n' "$version" "$rev" "$dest"
