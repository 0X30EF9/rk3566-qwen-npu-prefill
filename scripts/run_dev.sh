#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_IMAGE="${BASE_IMAGE:-ros:humble-ros-base}"
IMAGE_NAME="${IMAGE_NAME:-rk3566-qwen-npu-prefill:dev}"
CONTAINER_WORKSPACE="/workspaces/rk3566-qwen-npu-prefill"

DO_BUILD=1
USE_GUI=0
CMD_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-build) DO_BUILD=0; shift ;;
    --rebuild) DO_BUILD=1; shift ;;
    --gui) USE_GUI=1; shift ;;
    --no-gui) USE_GUI=0; shift ;;
    -h|--help)
      echo "Usage: $0 [--no-build] [--gui] [-- <command...>]"
      exit 0
      ;;
    --) shift; CMD_ARGS+=("$@"); break ;;
    *) CMD_ARGS+=("$@"); break ;;
  esac
done

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] docker not found. Please install Docker first." >&2
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "[ERROR] Docker daemon is not running or not reachable." >&2
  exit 1
fi

OS_NAME="$(uname -s)"
DOCKER_ARGS=()
case "${OS_NAME}" in
  Linux)
    HOST_UID="$(id -u)"
    HOST_GID="$(id -g)"
    DOCKER_ARGS+=("--network" "host")
    if [ "${USE_GUI}" -eq 1 ]; then
      DOCKER_ARGS+=("-e" "DISPLAY=${DISPLAY:-:0}")
      [ -d /tmp/.X11-unix ] && DOCKER_ARGS+=("-v" "/tmp/.X11-unix:/tmp/.X11-unix:rw")
      [ -d /mnt/wslg ] && DOCKER_ARGS+=("-v" "/mnt/wslg:/mnt/wslg")
    fi
    ;;
  *)
    HOST_UID="1000"
    HOST_GID="1000"
    if [ "${USE_GUI}" -eq 1 ]; then
      DOCKER_ARGS+=("-e" "DISPLAY=${DISPLAY:-host.docker.internal:0}")
    fi
    ;;
esac

if [ "${DO_BUILD}" -eq 1 ] || ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
  echo "[INFO] Building image ${IMAGE_NAME} ..."
  docker build \
    --build-arg BASE_IMAGE="${BASE_IMAGE}" \
    --build-arg USER_ID="${HOST_UID}" \
    --build-arg GROUP_ID="${HOST_GID}" \
    -t "${IMAGE_NAME}" \
    -f "${PROJECT_ROOT}/docker/Dockerfile" \
    "${PROJECT_ROOT}"
fi

TTY_ARGS=()
[ -t 0 ] && [ -t 1 ] && TTY_ARGS+=("-it")

if [ ${#CMD_ARGS[@]} -gt 0 ]; then
  docker run --rm "${TTY_ARGS[@]}" "${DOCKER_ARGS[@]}" \
    -v "${PROJECT_ROOT}:${CONTAINER_WORKSPACE}" \
    -w "${CONTAINER_WORKSPACE}" \
    "${IMAGE_NAME}" "${CMD_ARGS[@]}"
else
  docker run --rm "${TTY_ARGS[@]}" "${DOCKER_ARGS[@]}" \
    -v "${PROJECT_ROOT}:${CONTAINER_WORKSPACE}" \
    -w "${CONTAINER_WORKSPACE}" \
    "${IMAGE_NAME}" /bin/bash
fi
