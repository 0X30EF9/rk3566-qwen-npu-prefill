#!/usr/bin/env python3
"""Summarize JSONL benchmark records. The core tools otherwise need no Python."""

import json
import re
import statistics
import sys
from pathlib import Path


def main(root: Path) -> None:
    reference = None
    cpu_prefill = None
    for mode in ("cpu", "int8", "fp16"):
        rows = [json.loads(line) for line in (root / f"{mode}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        cold = next((row for row in rows if row["phase"] == "warmup"), None)
        warm = [row for row in rows if row["phase"] == "measured"]
        if cold is None or not warm:
            raise ValueError(f"{mode} did not produce cold and warm measurements")
        prefill = statistics.median(row["prefill_tps"] for row in warm)
        first = statistics.median(row["first_token_seconds"] for row in warm)
        decode_values = [row["decode_tps"] for row in warm if row["decode_steps"] > 0]
        decode = f"{statistics.median(decode_values):.2f} tok/s" if decode_values else "n/a"
        tokens = [(row["first_token_id"], tuple(row["token_ids"])) for row in warm]
        if mode == "cpu":
            reference, cpu_prefill = tokens, prefill
        speedup = f"{prefill / cpu_prefill:.2f}x" if cpu_prefill else "n/a"
        print(f"{mode:4}  prompt={cold['prompt_tokens']}  repeats={len(warm)}  "
              f"cold prefill={cold['prefill_seconds']:.3f}s  warm prefill={prefill:.2f} tok/s ({speedup})  "
              f"warm first token={first:.3f}s  decode={decode}")
        if mode != "cpu":
            log = (root / f"{mode}.log").read_text(encoding="utf-8", errors="replace")
            counts = re.findall(r"distinct_executed_weights=(\d+)", log)
            if counts and int(counts[-1]):
                print(f"      NPU weights exercised: {counts[-1]}; exact greedy token ID sequences vs CPU: "
                      + ("match" if tokens == reference else "differ"))
            else:
                print("      No NPU weights reported. Check that the prompt reaches the configured minimum batch size.")
    print(f"Logs: {root}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} BENCHMARK_OUTPUT_DIR")
    main(Path(sys.argv[1]))
