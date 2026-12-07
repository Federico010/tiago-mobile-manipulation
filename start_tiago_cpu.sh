#!/usr/bin/env bash
# Start TIAGo simulation container without GPU.
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-tiago:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-hrai_sim}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if command -v xhost >/dev/null 2>&1; then
  xhost +local:docker >/dev/null
fi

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

# AGGIORNATO: Aggiunto l'accesso all'hardware audio (/dev/snd) e permessi per root
AUDIO_DOCKER_ARGS=(
  --device /dev/snd
  --group-add audio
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

# Esegui il container includendo gli argomenti audio aggiornati
exec docker run \
  "${AUDIO_DOCKER_ARGS[@]}" \
  --env DISPLAY \
  --env QT_X11_NO_MITSHM=1 \
  --env LIBGL_ALWAYS_SOFTWARE=1 \
  --env MESA_LOADER_DRIVER_OVERRIDE=llvmpipe \
  --env ROBOT_STACK=tiago \
  --env "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}" \
  --env "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}" \
  ${HF_TOKEN:+--env HF_TOKEN=${HF_TOKEN}} \
  --volume /tmp/.X11-unix:/tmp/.X11-unix:rw \
  --volume /var/run/docker.sock:/var/run/docker.sock \
  --volume "${SCRIPT_DIR}:/root/exchange" \
  --net host \
  --privileged \
  --rm \
  -it \
  --name "${CONTAINER_NAME}" \
  --workdir /root/exchange \
  "${IMAGE_NAME}" \
  /root/exchange/docker/entrypoint_tiago.sh