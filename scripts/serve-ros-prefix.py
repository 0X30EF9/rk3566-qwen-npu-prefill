#!/usr/bin/env python3
"""Prime and use the ROS diagnosis prefixes of a local llama.cpp b6051 server."""

import argparse
import fcntl
import json
from pathlib import Path
import runpy
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


PROBE = runpy.run_path(str(Path(__file__).with_name("probe-resident.py")))
chatml = PROBE["chatml"]
post = PROBE["post"]
EVENT_INSTRUCTIONS = PROBE["EVENT_INSTRUCTIONS"]
EVENT_GRAMMAR = PROBE["EVENT_GRAMMAR"]
COMPACT_SLOT = "ros-compact-prefix.bin"
EVENT_SLOT = "ros-events-prefix.bin"


def wait_for_health(base):
    deadline = time.monotonic() + 120
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            with urlopen(base + "/health", timeout=min(2, remaining)) as response:
                if json.load(response).get("status") == "ok":
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(min(0.25, remaining))
    raise RuntimeError("llama-server did not become ready within 120 seconds")


def complete(base, prompt, count, grammar=None):
    payload = {
        "prompt": prompt, "stream": False, "id_slot": 0, "cache_prompt": True,
        "n_predict": count, "temperature": 0,
    }
    if grammar is not None:
        payload["grammar"] = grammar
    with post(base, "/completion", payload) as response:
        return json.load(response)


def slot_action(base, action, filename):
    with post(base, "/slots/0?action=" + action, {"filename": filename}) as response:
        return json.load(response)


def prime_slot(base, prefix, filename):
    result = complete(base, prefix, 0)
    token_count = result["tokens_evaluated"]
    # b6051 can sample one token even with a zero generation budget. The
    # snapshot must still contain exactly the input prefix, with no sampled token.
    if token_count <= 0 or result["timings"]["predicted_n"] not in (0, 1) or result["truncated"]:
        raise RuntimeError(f"Prefix-only completion failed for {filename}")
    saved = slot_action(base, "save", filename)
    if saved["n_saved"] != token_count or saved["n_written"] <= 0:
        raise RuntimeError(f"Prefix cache could not be saved for {filename}")
    return token_count


def prime(base, prompt_path):
    with prompt_path.open(encoding="utf-8") as source:
        first_line = source.readline()
    if not first_line.strip():
        raise ValueError("Expected the fixed instruction on the first line of the ROS prompt")
    wait_for_health(base)
    # Preserve the role used by the archived 199-token benchmark.
    compact_prefix = "<|im_start|>user\n" + first_line.removesuffix("\n") + "\n"
    event_prefix = chatml("", EVENT_INSTRUCTIONS).removesuffix("<|im_end|>\n<|im_start|>assistant\n")
    print(json.dumps({
        COMPACT_SLOT: prime_slot(base, compact_prefix, COMPACT_SLOT),
        EVENT_SLOT: prime_slot(base, event_prefix, EVENT_SLOT),
    }))


def diagnose(base, events):
    restored = slot_action(base, "restore", EVENT_SLOT)
    if restored["n_restored"] <= 0:
        raise RuntimeError("The ROS System Prompt cache is empty")
    result = complete(base, chatml(events, EVENT_INSTRUCTIONS), 48, EVENT_GRAMMAR)
    processed = result["timings"]["prompt_n"]
    if result["tokens_evaluated"] - processed <= 0:
        raise RuntimeError("The request did not reuse the ROS System Prompt cache")
    answer = json.loads(result["content"])
    if (
        not isinstance(answer, dict)
        or answer.keys() != {"cause", "base_online", "nav_resumed"}
        or (answer["cause"] is not None and not isinstance(answer["cause"], str))
        or any(type(answer[key]) not in (bool, type(None)) for key in ("base_online", "nav_resumed"))
    ):
        raise RuntimeError("The model returned an invalid ROS diagnosis")
    print(json.dumps(answer, ensure_ascii=False))


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--port", type=int, default=18765)
    common.add_argument("--lock", type=Path, default=Path("/run/tspi-qwen-ros/slot.lock"))
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prime_parser = commands.add_parser("prime", parents=[common])
    prime_parser.add_argument("prompt", type=Path)
    commands.add_parser("diagnose", parents=[common])
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    events = sys.stdin.read().strip() if args.command == "diagnose" else None
    if events == "":
        parser.error("diagnose expects ROS event text on stdin")
    base = f"http://127.0.0.1:{args.port}"
    try:
        # Restore and inference must target the same slot with no intervening request.
        with args.lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.command == "prime":
                prime(base, args.prompt)
            else:
                diagnose(base, events)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        sys.exit(f"serve-ros-prefix: {error}")


if __name__ == "__main__":
    main()
