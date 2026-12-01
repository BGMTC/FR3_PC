# Safran Vision Stack

Bracket detection + grasp poses for the FR3, as a ROS 2 (Jazzy) service. This
is the day-to-day reference: every command you normally copy-paste is here.
Architecture and the service contract are in the [root README](../README.md).

## Layout

```
vision_stack/
├── Dockerfile                 # dev container image: ROS 2 Jazzy + pipeline + RViz
├── requirements-ros.txt       # pip packages on top of ROS
├── assets/                    # Brackets/ (STL), grasps/grasp_config.yaml, templates/ (generated, git-ignored)
├── certs/                     # corporate root certs (MTC network only, git-ignored)
├── debug/                     # debug images / pose JSON from save_debug (git-ignored)
├── src/vision_stack/          # Python core + CLI (python3 -m vision_stack)
├── ros2/src/                  # safran_vision_msgs (GetGraspPose.srv), safran_vision_ros2 (node)
├── scripts/                   # setup.sh (install into another devcontainer), reliability/ (test runner + reviewer)
└── docs/                      # install-ros.md (FR3 devcontainer), hand-eye-calibration.md
```

---

## Every session (this machine)

### 0. Before opening the container

**Windows** — the camera is attached to WSL automatically when the container
opens (`.devcontainer/attach-realsense.ps1`). After an **unplug/replug**,
re-attach from an admin PowerShell:

```powershell
usbipd list                          # RealSense = 8086:0b07
usbipd attach --wsl --busid 2-13     # or the BUSID from the list
```

**Ubuntu** — once per login, on the host:

```bash
xhost +local:docker
```

Then in VS Code: **Dev Containers: Reopen in Container**. Terminals are
already ROS-sourced.

### 1. Camera driver

```bash
ros2 launch safran_vision_ros2 camera.launch.py
```

Keep the profile 4:3 (templates are 640x480). Exposure / white balance are set
by the vision node per bracket — don't set them here. Check the topics:

```bash
ros2 topic list | grep -E 'color/image_raw|aligned_depth_to_color/image_raw|color/camera_info'
```

### 2. Vision node

```bash
ros2 launch safran_vision_ros2 vision_node.launch.py
```

Starts the camera driver if step 1 wasn't run, publishes the newest hand-eye
calibration from `assets/hand_eye/` (`fr3_hand → camera_link`), then starts
the service. `publish_hand_eye:=false` skips the TF.

### 3. Call the service

```bash
ros2 service call /get_grasp_pose safran_vision_msgs/srv/GetGraspPose \
  "{expected_bracket: '2bracket_curved', require_high_confidence: true}"
```

Add `save_debug: true` to write a 2x2 debug image + a `*_poses.json` to
`vision_stack/debug/`:

```bash
ros2 service call /get_grasp_pose safran_vision_msgs/srv/GetGraspPose \
  "{expected_bracket: '2bracket_curved', save_debug: true}"
```

### 4. RViz

```bash
rviz2
```

- **Fixed Frame**: `camera_color_optical_frame` (or `fr3_link0` on the robot).
- **PointCloud2** → `/camera/camera/depth/color/points`, Color Transformer `RGB8`
  (Reliability `Best Effort` if empty).
- **Marker** → `/vision_pose_server/bracket_marker` (CAD mesh at the detected pose).
- **Pose** (Shape `Axes`) → `/vision_pose_server/grasp_pose`,
  `/vision_pose_server/pregrasp_pose`, `/vision_pose_server/bracket_pose`.
  Blue Z = approach, green Y = finger closing direction.
- Set **Durability Policy = Transient Local** on the Marker/Pose displays so
  they show the last result without re-calling the service.
- **File → Save Config As** to keep the setup.

### 5. Python CLI

```bash
python3 -m vision_stack
# Windows/WSL display: if Open3D fails with GLFW/Wayland errors
env -u WAYLAND_DISPLAY python3 -m vision_stack
```

`[1] Detect bracket` · `[2] Generate templates` · `[3] Edit grasp pose` ·
`[4] Diagnostics (self-test)`

Live capture uses the same ROS RealSense driver as the detection service.
The CLI reuses `/camera/camera` if it is running; otherwise it starts the
driver in the background with the shared camera launch configuration. It
stops only a driver it started itself when the capture window closes or fails.
No separate vision service is needed for CLI detection or template generation.

Exposure and white balance are applied through ROS parameter services and
verified by readback. Template generation saves the effective driver values.
Fresh synchronized images are used after settings settle. Do not call the
detection service or change camera settings from another tool while tuning;
the CLI stops capture if it detects a changed exposure/white-balance profile.
An existing driver's image dimensions must match the templates; the CLI will
report a mismatch rather than restart someone else's driver.

Live actions require a sourced ROS 2 environment and the built workspace
overlay. Template generation offers an explicit **Offline** capture option
using default intrinsics and saved/default HSV; camera startup failures never
silently fall back to offline capture. Grasp editing stays camera-independent.
Use `VISION_CAMERA_NODE` before starting the CLI for a non-default camera node
(its standard color, aligned-depth, and CameraInfo topics are derived from it).

Existing template packs remain readable, but check and retune their HSV
thresholds under ROS capture before relying on them. Verify the change on a
stationary bracket under fixed lighting: generate/tune through the CLI, then
request ROS detection for that same bracket and compare parameter readbacks
and saved images. Small frame-to-frame image differences are expected.

### When to rebuild

| You edited | Do |
| --- | --- |
| Python core / CLI (`src/`) | Restart the CLI or vision node |
| ROS Python (`ros2/src/**/*.py`) | Rebuild below if the install contains copied files; restart the CLI or node |
| `.srv`, `package.xml`, new node or launch file | Rebuild below, then `source` in open terminals and restart the node |
| `Dockerfile`, `requirements-ros.txt` | **Dev Containers: Rebuild Container** |

```bash
cd /workspaces/safran-vision/vision_stack/ros2
colcon build --symlink-install --packages-select safran_vision_msgs safran_vision_ros2
source install/setup.bash
```

---

## Robot PC

The node returns poses in `camera_color_optical_frame`; the robot side needs
the hand-eye TF (`fr3_hand → camera_link`) to use them.

- **Install into the FR3 devcontainer** (one container for robot + vision):
  [docs/install-ros.md](docs/install-ros.md).
- **Run**: same camera / node / service / RViz commands as above.
- **Hand-eye calibration** (camera mount changed, or point cloud drifts
  against the robot): [docs/hand-eye-calibration.md](docs/hand-eye-calibration.md).

---

## One-time setup on a new machine

1. Install Docker, VS Code + **Dev Containers** extension, Git. Clone the repo.
2. **Windows only** — USB passthrough to WSL:

   ```powershell
   winget install usbipd
   wsl --install -d Ubuntu-24.04        # a real distro; docker-desktop's can't use USB
   usbipd list                          # admin PowerShell, camera on a USB 3 port
   usbipd bind --busid <BUSID>          # once per machine
   ```

3. **Ubuntu only** — nothing extra beyond `xhost +local:docker` each login.
4. **MTC network only** — export the corporate root certs into `certs/` before
   the first build, see [certs/README.md](certs/README.md). Not needed outside
   the proxy (e.g. the robot PC); the build works without them.
5. **Reopen in Container**, then check:

   ```bash
   ros2 pkg list | grep safran_vision
   lsusb | grep 8086
   ```

## Troubleshooting

- **Camera not found** — Windows: `usbipd attach --wsl --busid <BUSID>`.
  Linux: `lsusb | grep 8086` inside the container.
- **No window opens** — Ubuntu: `xhost +local:docker` on the host. Windows/WSL:
  `env -u WAYLAND_DISPLAY ...`.
- **`safran_vision_msgs` / launch file not found** — overlay not sourced:
  `source /workspaces/safran-vision/vision_stack/ros2/install/setup.bash`.
- **Service call fails after a `.srv` change** — the running node is still on
  the old interface; restart it.
- **RViz shows nothing after switching topics** — set Durability to
  `Transient Local` on that display.
