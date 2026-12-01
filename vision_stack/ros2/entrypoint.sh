#!/usr/bin/env bash
# Container entrypoint: source ROS + the built workspace, then exec the command.
set -e

source "/opt/ros/${ROS_DISTRO}/setup.bash"
if [ -f /app/ros2/install/setup.bash ]; then
  source /app/ros2/install/setup.bash
fi

exec "$@"
