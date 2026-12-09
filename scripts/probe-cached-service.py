#!/usr/bin/env python3
"""Measure fixed-prefix reuse on the resident Q4_0 ROS diagnosis server."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from statistics import median
import time

from ros_common import (
    COMPACT_EXPECTED,
    EVENT_CASES,
    EVENT_GRAMMAR,
    EVENT_INSTRUCTIONS,
    chatml,
    post,
    probe,
    slot_lock,
)

DEFAULT_LOCK = Path("/run/tspi-qwen-ros/slot.lock")
COMPACT_CASES = (
    "compact_first_full_prefill",
    "compact_second_full_prefill",
    "compact_3_full_prefill",
)
COMPACT_SNAPSHOT = "ros-compact-prefix.bin"
EVENT_SNAPSHOT = "ros-events-prefix.bin"


def probe_cached(base, name, prompt, snapshot, baseline, **probe_settings):
    start = time.monotonic()
    with post(base, "/slots/0?action=restore", {"filename": snapshot}) as response:
        restore = json.load(response)
    restore_seconds = time.monotonic() - start
    if not isinstance(restore.get("n_restored"), int) or restore["n_restored"] <= 0:
        raise RuntimeError(f"No fixed prefix restored for {name}: {restore}")

    with redirect_stdout(StringIO()):
        result = probe(base, name, prompt, cache=True, **probe_settings)
    reused = result["prompt_tokens"] - result["prefill_tokens"]
    if not 0 < reused <= restore["n_restored"] < result["prompt_tokens"]:
        raise RuntimeError(f"Unexpected prefix reuse for {name}: reused {reused}, "
                           f"restored {restore['n_restored']}, prompt {result['prompt_tokens']}")
    result.update(
        snapshot=snapshot,
        restored_tokens=restore["n_restored"],
        cached_tokens=reused,
        restore_seconds=round(restore_seconds, 3),
        restore_plus_ttft_seconds=round(restore_seconds + result["ttft_seconds"], 3),
    )
    if baseline is not None:
        reference = baseline[name]
        if reference["cache_prompt"] or reference["prefill_tokens"] != result["prompt_tokens"]:
            raise RuntimeError(f"Baseline {name} does not match the uncached request")
        result.update(
            baseline_ttft_seconds=reference["ttft_seconds"],
            same_answer_as_baseline=result["answer"] == reference["answer"],
            same_content_as_baseline=result["content"] == reference["content"],
        )
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def measure(base, compact, baseline):
    compact_results = [
        probe_cached(base, name, chatml(compact), COMPACT_SNAPSHOT, baseline,
                     expected=COMPACT_EXPECTED)
        for name in COMPACT_CASES
    ]
    event_results = [
        probe_cached(base, f"events_{name}", chatml(log, EVENT_INSTRUCTIONS),
                     EVENT_SNAPSHOT, baseline, expected=expected, grammar=EVENT_GRAMMAR)
        for name, log, expected in EVENT_CASES
    ]
    unique_cases = compact_results[:1] + event_results
    summary = {
        "compact_warm_ttft_median_seconds": median(result["ttft_seconds"] for result in compact_results[1:]),
        "compact_warm_restore_plus_ttft_median_seconds": median(
            result["restore_plus_ttft_seconds"] for result in compact_results[1:]
        ),
        "events_ttft_seconds": {result["case"]: result["ttft_seconds"] for result in event_results},
        "semantic_correct_cases": sum(result["semantic_fields"] for result in unique_cases),
        "total_unique_cases": len(unique_cases),
    }
    if baseline is not None:
        summary["compact_uncached_warm_ttft_median_seconds"] = median(
            baseline[name]["ttft_seconds"] for name in COMPACT_CASES[1:]
        )
        summary["same_answer_as_baseline_cases"] = sum(
            result["same_answer_as_baseline"] for result in unique_cases
        )
    print(json.dumps({"summary": summary}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", type=Path, help="original 199-token ROS fixture")
    parser.add_argument("--port", type=int, default=18765, help="llama-server loopback port")
    parser.add_argument("--baseline", type=Path, help="uncached Q4_0 quant-compare JSONL")
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK,
                        help="shared lock with the resident ROS client")
    args = parser.parse_args()

    baseline = None
    if args.baseline is not None:
        rows = (json.loads(line) for line in args.baseline.read_text(encoding="utf-8").splitlines())
        baseline = {row["case"]: row for row in rows if "case" in row}
    base = f"http://127.0.0.1:{args.port}"
    compact = args.prompt.read_text(encoding="utf-8").rstrip("\n") + "\n"
    with slot_lock(args.lock, create=(args.lock != DEFAULT_LOCK)):
        measure(base, compact, baseline)


if __name__ == "__main__":
    main()
