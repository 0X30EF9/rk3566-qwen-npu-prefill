#!/usr/bin/env python3
"""Measure visible TTFT from a local llama.cpp b6051 server."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

from ros_common import (
    COMPACT_EXPECTED,
    EVENT_CASES,
    EVENT_GRAMMAR,
    EVENT_INSTRUCTIONS,
    REASON_ALIASES,
    chatml,
    normalized_reason,
    post,
    probe,
    read_answer,
)


def repeats(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("repeat count must be an integer") from None
    if not 1 <= number <= 100:
        raise argparse.ArgumentTypeError("repeat count must be between 1 and 100")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt", type=Path)
    parser.add_argument("server_log", type=Path)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--override")
    parser.add_argument("--tests", choices=("all", "prefill", "events", "quant-compare"), default="all",
                        help="quant-compare measures original compact prompt then four event cases, all uncached")
    parser.add_argument("--full-prefill-repeats", "--repeats", type=repeats,
                        help="number of full prompt requests (default: 3 for quant-compare, otherwise 2)")
    parser.add_argument("--preload", type=Path,
                        help="set this single LD_PRELOAD library for the server child only")
    parser.add_argument("--env", action="append", default=[], metavar="NAME=VALUE",
                        help="set a server-only environment variable; may be repeated")
    args = parser.parse_args()
    full_prefill_repeats = args.full_prefill_repeats or (3 if args.tests == "quant-compare" else 2)
    child_env = os.environ.copy()
    child_env.pop("LD_PRELOAD", None)
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            parser.error("--env requires NAME=VALUE")
        if key == "LD_PRELOAD":
            parser.error("set the server's LD_PRELOAD using --preload")
        child_env[key] = value
    if args.preload is not None:
        lib = args.preload.resolve()
        if not lib.is_file() or re.search(r"[\s:]", str(lib)):
            parser.error("--preload must name one existing file without whitespace or colons")
        child_env["LD_PRELOAD"] = str(lib)
    compact = args.prompt.read_text(encoding="utf-8").rstrip("\n") + "\n"
    changed = compact.replace("no new goal received", "new goal accepted; navigation restarted")
    if args.tests == "all" and changed == compact:
        raise ValueError("Expected the archived compact ROS log prompt")
    base = f"http://127.0.0.1:{args.port}"
    flags = [str(args.server.resolve()), "-m", str(args.model.resolve()), "--host", "127.0.0.1",
             "--port", str(args.port), "-c", "512", "-b", "256", "-ub", "128",
             "-np", "1", "-t", str(args.threads), "-tb", str(args.threads),
             "-ngl", "0", "--no-warmup"]
    if args.override:
        flags.extend(("-ot", args.override))
    with args.server_log.open("wb") as log:
        before_start = time.monotonic()
        with subprocess.Popen(flags, stdout=log, stderr=subprocess.STDOUT, env=child_env) as server:
            try:
                while time.monotonic() - before_start < 100:
                    if server.poll() is not None:
                        raise RuntimeError(f"Server exited with {server.returncode}")
                    try:
                        with urlopen(base + "/health", timeout=2) as r:
                            if json.load(r)["status"] == "ok":
                                break
                    except URLError:
                        pass
                    time.sleep(0.2)
                else:
                    raise RuntimeError("Server did not become ready")
                ready_seconds = round(time.monotonic() - before_start, 3)
                print(json.dumps({"ready_seconds": ready_seconds,
                                  "process_to_ready_seconds": ready_seconds}), flush=True)

                if args.tests != "events":
                    for i in range(1, full_prefill_repeats + 1):
                        ordinal = {1: "first", 2: "second"}.get(i, str(i))
                        probe(base, f"compact_{ordinal}_full_prefill", chatml(compact), cache=False,
                              process_start=before_start if i == 1 else None,
                              expected=COMPACT_EXPECTED if args.tests == "quant-compare" else None)
                if args.tests in ("events", "quant-compare"):
                    for i, (name, user, expected) in enumerate(EVENT_CASES):
                        probe(base, f"events_{name}", chatml(user, EVENT_INSTRUCTIONS), cache=False,
                              process_start=before_start if args.tests == "events" and i == 0 else None,
                              expected=expected, grammar=EVENT_GRAMMAR)
                if args.tests == "events":
                    for name, user, expected in EVENT_CASES[:2]:
                        probe(base, f"events_cached_{name}", chatml(user, EVENT_INSTRUCTIONS),
                              expected=expected, grammar=EVENT_GRAMMAR)
                if args.tests == "all":
                    probe(base, "compact_changed_tail", chatml(changed))
                    fixed = compact.splitlines()[0]
                    fixed_prefix = f"<|im_start|>system\n{fixed}<|im_end|>\n<|im_start|>user\n"
                    probe(base, "prime_instructions", fixed_prefix, n_predict=0)
                    for name, user in (
                        ("short_scan_timeout", "scan timeout; local costmap update timeout aborted the goal. odom still 30 Hz. Scan recovered; no new goal."),
                        ("short_base_disconnect", "base serial disconnected; odom stopped. Goal aborted due to base disconnect. No new goal."),
                        ("short_new_goal", "scan timeout; local costmap update timeout aborted the goal. odom still 30 Hz. Scan recovered; new goal accepted and navigation restarted."),
                    ):
                        probe(base, name, chatml(user, fixed))
                status = Path(f"/proc/{server.pid}/status").read_text()
                print(json.dumps({"vmhwm_kib": int(next(line for line in status.splitlines()
                                      if line.startswith("VmHWM:")).split()[1])}), flush=True)
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()


if __name__ == "__main__":
    main()
