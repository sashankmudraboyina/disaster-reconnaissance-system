#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if ! command -v gz >/dev/null 2>&1; then
  echo "Error: Gazebo ('gz') is not installed or not in PATH."
  echo "On Ubuntu 24.04 / Linux Mint 22+, install Gazebo Harmonic via:"
  echo "  sudo apt-get update && sudo apt-get install -y gz-harmonic"
  echo ""
  echo "You can still verify the Zenoh + Gazebo Twist bridge offline with:"
  echo "  cargo run --release -- gazebo --dry-run"
  exit 1
fi

export GZ_SIM_RESOURCE_PATH="${SCRIPT_DIR}/models:${GZ_SIM_RESOURCE_PATH:-}"

echo "[1/3] Exporting synchronized Gazebo SDF world & drone models..."
cargo run --release --manifest-path "${ROOT_DIR}/Cargo.toml" -- export-sdf --drones 4

echo "[2/3] Launching Gazebo Harmonic (disaster_zone.sdf)..."
gz sim -r "${SCRIPT_DIR}/worlds/disaster_zone.sdf" &
GZ_PID=$!
trap 'kill "${GZ_PID}" 2>/dev/null || true' EXIT

sleep 3

echo "[3/3] Starting Rust + Zenoh Swarm Controller..."
cargo run --release --manifest-path "${ROOT_DIR}/Cargo.toml" -- gazebo --drones 4 --steps 150 --fail-step 50 --fail-id 2
