#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 6 )); then
    printf 'Usage: %s MODEL.gguf PROMPT.txt [output-dir] [repeats] [generated] [threads]\n' "$0" >&2
    exit 2
fi
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
model=$1
prompt=$2
out=${3:-$project_dir/results/$(date -u +%Y%m%dT%H%M%SZ)-$$}
if (( $# >= 3 )); then shift 3; else shift 2; fi
if [[ ${1:-3} =~ ^[[:space:]]*[+]?0+$ ]]; then
    printf 'Comparison requires at least one measured repeat. Use bench.sh with 0 for a single inference.\n' >&2
    exit 2
fi
if [[ -e $out ]]; then
    printf 'Output path already exists: %s\n' "$out" >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"

for mode in cpu int8 fp16; do
    printf 'Running %s...\n' "$mode" >&2
    if ! bash "$project_dir/scripts/bench.sh" "$mode" "$model" "$prompt" "$@" >"$out/$mode.jsonl" 2>"$out/$mode.log"; then
        printf '%s failed; see %s\n' "$mode" "$out/$mode.log" >&2
        exit 1
    fi
done

python3 "$project_dir/scripts/summarize.py" "$out"
