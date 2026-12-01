#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Safran vision pipeline — one-shot setup for an EXISTING ROS 2 devcontainer.
#
# Assumes the whole `vision_stack/` folder has been copied into the ROS
# workspace root (the folder that already holds src/, build/, install/), so it
# lands at e.g. /ros2_ws/vision_stack. colcon discovers the two packages
# automatically; this script just builds them and makes the overlay
# auto-source in every future shell. Idempotent: safe to re-run on every
# container (re)create.
#
# Wire it into the robot PC's devcontainer.json:
#     "postCreateCommand": "/ros2_ws/vision_stack/scripts/setup.sh"
#
# Environment overrides:
#     ROS_WS      colcon workspace root   (default: auto-detected, else /ros2_ws)
#     ROS_DISTRO  ROS distribution        (default: jazzy)
# ---------------------------------------------------------------------------
set -eo pipefail

ROS_DISTRO="${ROS_DISTRO:-jazzy}"

# This script lives at <ws>/vision_stack/scripts/setup.sh, so the
# workspace root is two directories up. ROS_WS overrides the auto-detection.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_WS="${ROS_WS:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

echo "[safran-vision] workspace : ${ROS_WS}"

# Build only our two packages. colcon finds them recursively under the
# workspace; build/ install/ log/ are skipped via their COLCON_IGNORE markers.
# ROS 2's own setup.bash references unset vars internally, so nounset (-u)
# must be off while sourcing it.
# shellcheck disable=SC1090
source "/opt/ros/${ROS_DISTRO}/setup.bash"
cd "${ROS_WS}"
colcon build --symlink-install --packages-select safran_vision_msgs safran_vision_ros2

# Auto-source the overlay in interactive shells (idempotent).
SRC_LINE="source ${ROS_WS}/install/setup.bash"
if ! grep -Fqx "${SRC_LINE}" "${HOME}/.bashrc" 2>/dev/null; then
    echo "${SRC_LINE}" >> "${HOME}/.bashrc"
    echo "[safran-vision] added overlay source line to ~/.bashrc"
fi

echo "[safran-vision] done. Open a new shell (or 'source ${ROS_WS}/install/setup.bash')."
echo "[safran-vision] launch:  ros2 launch safran_vision_ros2 vision_node.launch.py"
