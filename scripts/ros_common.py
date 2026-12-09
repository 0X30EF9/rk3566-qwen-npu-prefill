"""Shared prompts, HTTP helpers, and slot-lock utilities for Taishan Pi ROS scripts."""

from contextlib import contextmanager
import json
from pathlib import Path
import re
import time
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


def post(base, route, payload, timeout=180):
    request = Request(base + route, json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    return urlopen(request, timeout=timeout)


@contextmanager
def slot_lock(lock_path, create=False):
    """Acquire an exclusive BSD flock on the shared slot lock file.

    Clients should pass create=False so they never create a root-owned lock file
    inside the service's runtime directory before the service primes its slots.
    """
    import fcntl

    path = Path(lock_path)
    mode = "a" if create else "rb"
    try:
        handle = path.open(mode)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Lock file not found: {path}. Start tspi-qwen-ros.service and wait for prefix priming."
        ) from error
    with handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield handle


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
    return result
