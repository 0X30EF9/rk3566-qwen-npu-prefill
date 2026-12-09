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
from urllib.request import Request, urlopen

EVENT_INSTRUCTIONS = (
    "Fill ROS2 JSON from events. Copy abort reason. base_online: odom>0 true, odom=0 false. "
    "nav_resumed: executing true, queued or no goal false. Unknown=null."
)
EVENT_GRAMMAR = r'''
root ::= "{" ws "\"cause\"" ws ":" ws cause ws "," ws "\"base_online\"" ws ":" ws flag ws "," ws "\"nav_resumed\"" ws ":" ws flag ws "}"
cause ::= "null" | "\"" [A-Za-z0-9_ .:/-]+ "\""
flag ::= "true" | "false" | "null"
ws ::= " "?
'''
EVENT_CASES = (
    ("scan_timeout", "scan timeout; odom=30Hz; abort reason=costmap update timeout; scan ok; no goal.",
     {"cause": "costmap update timeout", "base_online": True, "nav_resumed": False}),
    ("base_lost_queued", "serial disconnect; odom=0Hz; abort reason=base lost; goal accepted; queued.",
     {"cause": "base lost", "base_online": False, "nav_resumed": False}),
    ("missing_evidence", "aborted; goal accepted.",
     {"cause": None, "base_online": None, "nav_resumed": None}),
    ("execution_restarted", "odom=30Hz; abort reason=costmap update timeout; goal accepted; executing.",
     {"cause": "costmap update timeout", "base_online": True, "nav_resumed": True}),
)
COMPACT_EXPECTED = {"cause": "costmap update timeout", "base_online": True, "nav_resumed": False}
REASON_ALIASES = {
    "costmap update timeout": {
        "costmap update timeout", "local costmap update timeout", "timeout updating local costmap",
        "timeout updating costmap", "local costmap update timed out", "local costmap timed out",
        "代价地图更新超时", "局部代价地图更新超时", "本地代价地图更新超时", "代价地图超时",
    },
    "base lost": {
        "base lost", "base disconnect", "base disconnected", "base serial disconnected",
        "base connection lost", "base offline", "底盘断开", "底盘断线", "底盘掉线", "底盘离线",
    },
}


def chatml(user, system=None):
    prefix = f"<|im_start|>system\n{system}<|im_end|>\n" if system is not None else ""
    return f"{prefix}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def read_answer(content):
    first, last = content.find("{"), content.rfind("}")
    if first >= 0 and last > first:
        try:
            return json.loads(content[first:last + 1])
        except ValueError:
            return None
    return None


def normalized_reason(value):
    return " ".join(re.sub(r"[^\w\s]|_", " ", value.casefold()).split())


def post(base, route, payload):
    request = Request(base + route, json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    return urlopen(request, timeout=180)


def probe(base, name, prompt, cache=True, n_predict=48, process_start=None, expected=None, grammar=None):
    with post(base, "/tokenize", {"content": prompt, "add_special": True, "parse_special": True}) as r:
        count = len(json.load(r)["tokens"])
    begin = time.monotonic()
    first_visible = None
    pieces = []
    token_ids = []
    final = None
    request = {"prompt": prompt, "stream": n_predict > 0, "cache_prompt": cache,
               "id_slot": 0, "return_tokens": n_predict > 0, "temperature": 0, "n_predict": n_predict}
    if grammar is not None:
        request["grammar"] = grammar
    with post(base, "/completion", request) as r:
        if n_predict == 0:
            final = json.load(r)
        else:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                row = json.loads(line[6:])
                if row.get("stop"):
                    final = row
                    break
                token_ids.extend(row.get("tokens", []))
                text = row.get("content")
                if text:
                    if first_visible is None:
                        first_visible = time.monotonic()
                    pieces.append(text)
    if final is None or (n_predict > 0 and first_visible is None):
        raise RuntimeError(f"No complete streamed answer for {name}")
    elapsed = time.monotonic() - begin
    timing = final["timings"]
    content = "".join(pieces)
    decode = timing.get("predicted_ms")
    decode_tps = timing.get("predicted_per_second")
    try:
        strict_answer = json.loads(content)
        strict_object = isinstance(strict_answer, dict)
    except ValueError:
        strict_answer = None
        strict_object = False
    result = {
        "case": name, "prompt_tokens": count, "prefill_tokens": timing["prompt_n"],
        "prefill_seconds": round(timing["prompt_ms"] / 1000, 3),
        "ttft_seconds": round(first_visible - begin, 3) if first_visible is not None else None,
        "total_seconds": round(elapsed, 3), "generated_tokens": timing["predicted_n"],
        "decode_seconds": round(decode / 1000, 3) if decode is not None else None,
        "decode_tps": round(decode_tps, 3) if decode_tps is not None else None,
        "cache_prompt": cache, "grammar_enabled": grammar is not None,
        "stop_type": final.get("stop_type"), "truncated": final.get("truncated"),
        "answer": read_answer(content), "strict_json_object": strict_object,
        "content": content, "token_ids": token_ids,
    }
    if process_start is not None and first_visible is not None:
        result["process_to_first_visible_seconds"] = round(first_visible - process_start, 3)
    if expected is not None:
        answer = result["answer"]
        result["checks"] = {
            key: isinstance(answer, dict) and key in answer and
            type(answer[key]) is type(want) and
            (answer[key].strip().casefold() == want.casefold()
             if isinstance(want, str) else answer[key] == want)
            for key, want in expected.items()
        }
        result["expected"] = expected
        result["exact_fields"] = all(result["checks"].values())
        result["strict_schema"] = (
            strict_object and strict_answer.keys() == expected.keys()
            and (isinstance(strict_answer["cause"], str) or strict_answer["cause"] is None)
            and all(type(strict_answer[key]) in (bool, type(None)) for key in ("base_online", "nav_resumed"))
        )
        cause = answer.get("cause") if isinstance(answer, dict) else None
        wanted = expected["cause"]
        alias_match = isinstance(cause, str) and normalized_reason(cause) in REASON_ALIASES.get(wanted, ())
        result["cause_semantic_match"] = result["checks"]["cause"] or alias_match
        result["semantic_fields"] = result["cause_semantic_match"] and all(
            ok for key, ok in result["checks"].items() if key != "cause"
        )
    print(json.dumps(result, ensure_ascii=False), flush=True)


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
    if args.tests in ("all", "quant-compare") and changed == compact:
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
