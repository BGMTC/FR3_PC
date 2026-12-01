# Installing into the FR3 devcontainer (robot PC)

Goal: one container on the robot PC that runs the robot stack **and** the
vision node, so poses don't have to be copied between containers.

Paths below assume the FR3 workspace is `/ros2_ws` — adjust if different.

## 1. Copy the folder

Copy the whole `vision_stack/` folder into the workspace root (next to `src/`):

```
/ros2_ws/
├── src/            # existing FR3 packages
└── vision_stack/   # this folder
```

colcon finds the two vision packages on its own.

## 2. Add dependencies to the FR3 Dockerfile

Near the end (after ROS is installed; build context = workspace root):

```dockerfile
# --- Safran vision ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-cv-bridge ros-jazzy-message-filters ros-jazzy-tf2-ros \
    ros-jazzy-visualization-msgs ros-jazzy-rviz2 \
    ros-jazzy-realsense2-camera \
    && rm -rf /var/lib/apt/lists/*
COPY vision_stack/requirements-ros.txt /tmp/requirements-ros.txt
RUN pip install --no-cache-dir --break-system-packages -r /tmp/requirements-ros.txt
# --- end Safran vision ---
```

Skip any apt package the FR3 image already has. Don't pip-install
`opencv-python` — it clashes with ROS's `cv2`.

## 3. Add to the FR3 `devcontainer.json`

```jsonc
"containerEnv": {
  "PYTHONPATH": "/ros2_ws/vision_stack/src"
},
"postCreateCommand": "bash /ros2_ws/vision_stack/scripts/setup.sh"
```

- `PYTHONPATH` lets the node import the vision core.
- `setup.sh` builds the two packages and adds the `source` line to `~/.bashrc`.
- If a `postCreateCommand` already exists, chain with `&&`.
- The container needs USB access to the camera (`--privileged` +
  `/dev/bus/usb` mount, as in this repo's `.devcontainer/devcontainer.json`).

## 4. Rebuild and check

**Dev Containers: Rebuild Container**, then:

```bash
ros2 pkg list | grep safran_vision
python3 -c "import vision_stack; print('ok')"
```

Run with the same commands as in the [README](../README.md#every-session-this-machine).

## Updating

Copy the new `vision_stack/` over (or `git pull`), then:

```bash
bash /ros2_ws/vision_stack/scripts/setup.sh
```
