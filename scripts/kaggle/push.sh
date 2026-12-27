#!/bin/zsh
# Usage: zsh scripts/kaggle/push.sh <kernel-dir> <timeout-seconds>
# Fills in the Kaggle username and always sets a time cap on T4 x2.
set -eu
export PATH="$HOME/.local/bin:$PATH"
[[ $# -eq 2 ]] || { echo "usage: $0 <kernel-dir> <timeout-seconds>" >&2; exit 2; }
user=$(kaggle config view | awk -F': ' '/username/{print $2}')
[[ -n "$user" ]] || { echo "not signed in to Kaggle" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -R "$1"/. "$tmp"
sed -i.bak "s/__KAGGLE_USER__/$user/" "$tmp/kernel-metadata.json" && rm "$tmp/kernel-metadata.json.bak"
kaggle kernels push -p "$tmp" -t "$2" --accelerator NvidiaTeslaT4
