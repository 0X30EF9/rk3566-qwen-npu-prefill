#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: sudo bash %s /path/to/llama-server /path/to/qwen2.5-1.5b-instruct-q4_0.gguf\n' "$0"
}

if [[ $# -eq 1 && ( $1 == -h || $1 == --help ) ]]; then
    usage
    exit 0
fi
if [[ $# -ne 2 ]]; then
    usage >&2
    exit 2
fi
if (( EUID != 0 )); then
    printf 'Run this installer as root.\n' >&2
    exit 1
fi
if [[ ! -d /run/systemd/system ]]; then
    printf 'Run this installer on the Linux board with systemd running.\n' >&2
    exit 1
fi

server=$(realpath -e -- "$1")
model=$(realpath -e -- "$2")
if [[ ! -f "$server" || ! -x "$server" ]]; then
    printf 'llama-server must be an executable file: %s\n' "$server" >&2
    exit 1
fi

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
service=tspi-qwen-ros.service
service_user=tspi-qwen
install_dir=/opt/tspi-qwen-ros

if ! getent group "$service_user" >/dev/null; then
    groupadd --system "$service_user"
fi
if ! id -u "$service_user" >/dev/null 2>&1; then
    nologin=/usr/sbin/nologin
    [[ -x $nologin ]] || nologin=/bin/false
    useradd --system --gid "$service_user" --no-create-home --home-dir /nonexistent --shell "$nologin" "$service_user"
fi
if command -v runuser >/dev/null 2>&1; then
    if ! runuser -u "$service_user" -- test -x "$server" -a -r "$model"; then
        printf 'Service user %s cannot access %s or %s. Check directory traversal and read permissions.\n' \
            "$service_user" "$server" "$model" >&2
        exit 1
    fi
fi

stage=$(mktemp -d)
trap 'rm -f -- "$stage/$service"; rmdir -- "$stage"' EXIT

/usr/bin/python3 - "$script_dir/$service" "$stage/$service" "$server" "$model" <<'PY'
from pathlib import Path
import sys

if sys.version_info < (3, 9):
    sys.exit("Python 3.9 or newer is required.")

source, destination, server, model = map(Path, sys.argv[1:])
if not model.is_file() or model.stat().st_size < 4:
    sys.exit(f"Expected a GGUF model file: {model}")
with model.open("rb") as weights:
    if weights.read(4) != b"GGUF":
        sys.exit(f"Expected a GGUF model file: {model}")


def unit_word(path):
    value = str(path)
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        sys.exit(f"Control character in path: {value!r}")
    value = value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    return '"' + value + '"'


unit = source.read_text(encoding="utf-8").splitlines()
for index, line in enumerate(unit):
    if line.startswith("ExecStart="):
        flags = line.split(" --host ", 1)[1]
        model_argument = unit_word(model).replace("$", "$$")
        unit[index] = f"ExecStart={unit_word(server)} -m {model_argument} --host {flags}"
    elif line.startswith("RequiresMountsFor="):
        parents = dict.fromkeys((server.parent, model.parent))
        unit[index] = "RequiresMountsFor=" + " ".join(map(unit_word, parents))
destination.write_text("\n".join(unit) + "\n", encoding="utf-8")
PY

systemd-analyze verify "$stage/$service"
install -d -m 0755 "$install_dir"
mkdir -p /usr/local/bin
install -m 0644 "$script_dir/"{ros_common.py,probe-resident.py,probe-cached-service.py,serve-ros-prefix.py} "$install_dir/"
install -m 0644 "$script_dir/../examples/ros-compact.txt" "$install_dir/"
install -m 0755 "$script_dir/qwen-chat" /usr/local/bin/qwen-chat
install -m 0644 "$stage/$service" "/etc/systemd/system/$service"

systemctl daemon-reload
systemctl enable "$service"
if ! systemctl restart "$service" || ! systemctl is-active --quiet "$service"; then
    systemctl --no-pager --full status "$service" >&2 || true
    exit 1
fi
printf 'Q4_0 is ready on 127.0.0.1:18765. Run qwen-chat as root or add your user to the %s group.\n' "$service_user"
