#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 6 )); then
    printf 'Usage: %s {cpu|int8|fp16} MODEL.gguf PROMPT.txt [repeats] [generated] [threads]\n' "$0" >&2
    exit 2
fi
mode=$1
model=$2
prompt=$3
shift 3
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build_dir=${TSPI_BUILD_DIR:-$project_dir/build}
runner=$build_dir/bin/ffn_runner

[[ -x $runner ]] || { printf 'Runner not built: %s\n' "$runner" >&2; exit 1; }
[[ -r $model ]] || { printf 'Model not readable: %s\n' "$model" >&2; exit 1; }
[[ -r $prompt ]] || { printf 'Prompt file not readable: %s\n' "$prompt" >&2; exit 1; }

case "$mode" in
    cpu)
        loader=(env -u LD_PRELOAD)
        ;;
    int8|fp16)
        # Resolve the preload path before setting the dynamic loader environment.
        library=$(cd -- "$build_dir/bin" && pwd)/libtspi_qwen_ffn_$mode.so
        [[ -r $library ]] || { printf 'Backend not built: %s\n' "$library" >&2; exit 1; }
        if [[ $library =~ [[:space:]:] ]]; then
            printf 'For LD_PRELOAD, build under a path without whitespace or colons: %s\n' "$library" >&2
            exit 2
        fi
        loader=(env "LD_PRELOAD=$library")
        ;;
    *)
        printf 'Unknown mode: %s\n' "$mode" >&2
        exit 2
        ;;
esac

ulimit -c 0
exec "${loader[@]}" "$runner" "$model" "$prompt" "$@"
