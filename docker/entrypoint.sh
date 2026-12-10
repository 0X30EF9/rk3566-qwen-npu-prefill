#!/usr/bin/env bash
set -e

if [ -f "/opt/ros/${ROS_DISTRO:-humble}/setup.bash" ]; then
  source "/opt/ros/${ROS_DISTRO:-humble}/setup.bash"
fi

export PYTHONPATH="/workspaces/rk3566-qwen-npu-prefill/scripts:${PYTHONPATH:-}"

exec "$@"
