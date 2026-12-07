#!/usr/bin/env bash
set -Eeuo pipefail

# Start TIAGo simulation container.
#
# Default usage:
#   ./start_tiago.sh
#
# The script automatically detects the graphical session:
#   - if Wayland is available: Wayland native + XWayland fallback
#   - otherwise: X11 / XWayland
#
# Optional debug overrides:
#   GUI_MODE=x11 ./start_tiago.sh
#   GUI_MODE=wayland ./start_tiago.sh
#
# Optional custom image/container:
#   IMAGE_NAME=tiago:latest CONTAINER_NAME=hrai_sim ./start_tiago.sh
#
# Optional HuggingFace token:
#   export HF_TOKEN="..."
#   ./start_tiago.sh

CONTAINER_NAME="${CONTAINER_NAME:-hrai_sim}"
IMAGE_NAME="${IMAGE_NAME:-tiago:latest}"
GUI_MODE="${GUI_MODE:-auto}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

# -------------------------------------------------------------------
# Docker GPU command
# -------------------------------------------------------------------

DOCKER_COMMAND=(docker run)

if dpkg -s nvidia-container-toolkit >/dev/null 2>&1 \
  || command -v nvidia-container-cli >/dev/null 2>&1; then

  docker_major="$(
    docker version --format '{{.Client.Version}}' | cut -d. -f1
  )"

  if [[ "${docker_major}" =~ ^[0-9]+$ ]] && (( docker_major >= 19 )); then
    DOCKER_COMMAND=(docker run --gpus all)
  else
    DOCKER_COMMAND=(docker run --runtime=nvidia)
  fi
else
  echo "WARNING: nvidia-container-toolkit not found, running without explicit NVIDIA runtime."
fi

# -------------------------------------------------------------------
# GUI: automatic Wayland / X11 / XWayland setup
# -------------------------------------------------------------------

GUI_ARGS=()

add_common_gpu_env() {
  GUI_ARGS+=(
    --env __NV_PRIME_RENDER_OFFLOAD=1
    --env __GLX_VENDOR_LIBRARY_NAME=nvidia
    --env NVIDIA_DRIVER_CAPABILITIES=all
  )

  if [[ -e /dev/dri ]]; then
    GUI_ARGS+=(
      --device /dev/dri
    )
  fi
}

add_x11_args() {
  if [[ -z "${DISPLAY:-}" ]]; then
    echo "WARNING: DISPLAY is not set; X11/XWayland GUI may not work."
    return 0
  fi

  GUI_ARGS+=(
    --env "DISPLAY=${DISPLAY}"
    --env QT_X11_NO_MITSHM=1
    --volume /tmp/.X11-unix:/tmp/.X11-unix:rw
  )

  if [[ -f "${HOME}/.Xauthority" ]]; then
    GUI_ARGS+=(
      --volume "${HOME}/.Xauthority:/root/.Xauthority:ro"
    )
  fi

  xhost +local:docker >/dev/null 2>&1 || true
  xhost +local:root >/dev/null 2>&1 || true
  xhost +SI:localuser:root >/dev/null 2>&1 || true
  xhost +si:localuser:root >/dev/null 2>&1 || true
}

add_wayland_args() {
  local wayland_display
  local wayland_socket

  wayland_display="${WAYLAND_DISPLAY:-wayland-0}"
  wayland_socket="${HOST_RUNTIME_DIR}/${wayland_display}"

  if [[ ! -S "${wayland_socket}" ]]; then
    echo "WARNING: Wayland socket not found: ${wayland_socket}"
    return 1
  fi

  GUI_ARGS+=(
    --env "WAYLAND_DISPLAY=${wayland_display}"
    --env XDG_RUNTIME_DIR=/tmp
    --env "QT_QPA_PLATFORM=wayland;xcb"
    --env "GDK_BACKEND=wayland,x11"
    --volume "${wayland_socket}:/tmp/${wayland_display}:rw"
  )

  return 0
}

add_common_gpu_env

case "${GUI_MODE}" in
  auto)
    if [[ -n "${WAYLAND_DISPLAY:-}" && -S "${HOST_RUNTIME_DIR}/${WAYLAND_DISPLAY}" ]]; then
      echo "GUI detected: Wayland native + XWayland fallback"
      add_wayland_args || true
      add_x11_args
    else
      echo "GUI detected: X11 / XWayland"
      add_x11_args
    fi
    ;;

  wayland)
    echo "GUI forced: Wayland native + XWayland fallback"
    add_wayland_args || true
    add_x11_args
    ;;

  x11)
    echo "GUI forced: X11 / XWayland"
    add_x11_args
    ;;

  *)
    echo "ERROR: invalid GUI_MODE='${GUI_MODE}'. Use: auto, wayland, x11."
    exit 1
    ;;
esac

# -------------------------------------------------------------------
# Host PulseAudio / PipeWire discovery
# -------------------------------------------------------------------

find_host_pulse_socket() {
  local candidate
  local server
  local runtime_dir
  local -a candidates=()

  runtime_dir="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

  # Useful if the host already exports a custom Pulse socket.
  if [[ "${PULSE_SERVER:-}" == unix:* ]]; then
    candidates+=("${PULSE_SERVER#unix:}")
  fi

  # Optional: discover the actual socket currently used by pactl.
  if command -v pactl >/dev/null 2>&1; then
    server="$(
      pactl info 2>/dev/null \
        | sed -n 's/^Server String: //p' \
        | head -n 1 \
        || true
    )"

    if [[ "${server}" == unix:* ]]; then
      candidates+=("${server#unix:}")
    fi
  fi

  # Standard PipeWire-Pulse / PulseAudio location.
  candidates+=("${runtime_dir}/pulse/native")

  for candidate in "${candidates[@]}"; do
    if [[ -S "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  return 1
}

find_host_pulse_cookie() {
  local candidate
  local runtime_dir
  local config_home
  local -a candidates=()

  runtime_dir="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  config_home="${XDG_CONFIG_HOME:-${HOME}/.config}"

  [[ -z "${PULSE_COOKIE:-}" ]] || candidates+=("${PULSE_COOKIE}")

  candidates+=(
    "${config_home}/pulse/cookie"
    "${HOME}/.pulse-cookie"
    "${runtime_dir}/pulse/cookie"
  )

  for candidate in "${candidates[@]}"; do
    if [[ -f "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  return 1
}

HOST_PULSE_SOCKET="$(find_host_pulse_socket)" || {
  echo "ERROR: no PulseAudio/PipeWire socket found."
  echo "Expected: ${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/pulse/native"
  echo "Run this script from your normal graphical desktop session."
  exit 1
}

HOST_PULSE_DIR="$(dirname "${HOST_PULSE_SOCKET}")"

CONTAINER_PULSE_DIR="/run/hrai-host-pulse"
CONTAINER_PULSE_SOCKET="${CONTAINER_PULSE_DIR}/$(basename "${HOST_PULSE_SOCKET}")"
CONTAINER_PULSE_SERVER="unix:${CONTAINER_PULSE_SOCKET}"

AUDIO_DOCKER_ARGS=(
  --mount "type=bind,src=${HOST_PULSE_DIR},dst=${CONTAINER_PULSE_DIR}"
  --env "PULSE_SERVER=${CONTAINER_PULSE_SERVER}"
)

HOST_PULSE_COOKIE="$(find_host_pulse_cookie || true)"

if [[ -n "${HOST_PULSE_COOKIE}" ]]; then
  COOKIE_PARENT="$(dirname "${HOST_PULSE_COOKIE}")"

  if [[ "${COOKIE_PARENT}" == "${HOST_PULSE_DIR}" ]]; then
    CONTAINER_PULSE_COOKIE="${CONTAINER_PULSE_DIR}/$(basename "${HOST_PULSE_COOKIE}")"
  else
    CONTAINER_PULSE_COOKIE="/run/hrai-pulse-auth/$(basename "${HOST_PULSE_COOKIE}")"

    AUDIO_DOCKER_ARGS+=(
      --mount "type=bind,src=${COOKIE_PARENT},dst=/run/hrai-pulse-auth,readonly"
    )
  fi

  AUDIO_DOCKER_ARGS+=(
    --env "PULSE_COOKIE=${CONTAINER_PULSE_COOKIE}"
  )
else
  echo "WARNING: Pulse cookie not found."
  echo "Audio may still work, but authentication can fail on some systems."
fi

echo "Host audio socket: ${HOST_PULSE_SOCKET}"
echo "Container audio socket: ${CONTAINER_PULSE_SOCKET}"

# -------------------------------------------------------------------
# Mounts and optional environment variables
# -------------------------------------------------------------------

MOUNT_ARGS=(
  --volume "${SCRIPT_DIR}:/root/exchange"
)

DOCKER_SOCK_ARGS=(
  --volume /var/run/docker.sock:/var/run/docker.sock
)

OPTIONAL_ENV_ARGS=()

if [[ -n "${HF_TOKEN:-}" ]]; then
  OPTIONAL_ENV_ARGS+=(
    --env "HF_TOKEN=${HF_TOKEN}"
  )
fi

# -------------------------------------------------------------------
# Container
# -------------------------------------------------------------------

"${DOCKER_COMMAND[@]}" \
  "${GUI_ARGS[@]}" \
  "${AUDIO_DOCKER_ARGS[@]}" \
  "${MOUNT_ARGS[@]}" \
  "${DOCKER_SOCK_ARGS[@]}" \
  "${OPTIONAL_ENV_ARGS[@]}" \
  --env ROBOT_STACK=tiago \
  --net host \
  --privileged \
  --rm \
  -it \
  --name "${CONTAINER_NAME}" \
  -w /root/exchange \
  "${IMAGE_NAME}" \
  /root/exchange/docker/entrypoint_tiago.sh