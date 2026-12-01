# Hand-eye calibration (camera on the FR3 hand)

Finds the transform `fr3_hand → camera_link` with the `hand_eye_calibrator`
node and the Charuco board (9×7, 25 mm squares, 18 mm markers,
`DICT_4X4_100`). Not part of the normal setup — redo it when the camera mount
changes or detections drift relative to the robot.

**Symptom of a bad calibration:** RViz Fixed Frame `fr3_link0`, robot
moving — the point cloud of a static object (table, bracket) drifts or
rotates instead of staying put.

## 1. Before you start

- [ ] Robot TF live on this PC: robot model moves in RViz when hand-guided.
- [ ] Camera driver running **on its own** — not via `vision_node.launch.py`,
      which would publish the previous calibration on `camera_link`:

  ```bash
  ros2 launch safran_vision_ros2 camera.launch.py
  ```

- [ ] **Stop any other hand-eye `static_transform_publisher`** — it would
      fight the new result on `camera_link`:

  ```bash
  ps aux | grep static_transform_publisher
  ```

- [ ] `camera_color_optical_frame` must have **one** parent (the RealSense
      driver's `camera_link`):

  ```bash
  ros2 run tf2_tools view_frames
  ```

- [ ] Board flat and fixed on the table, ~30–50 cm below the camera. Measure
      the printed squares/markers — they must match the launch arguments.

## 2. Collect samples

```bash
ros2 launch safran_vision_ros2 hand_eye.launch.py
```

In RViz add **Image** → `/hand_eye_calibrator/annotated` (board overlay +
status line) and **TF** (`hand_eye_board`).

Hand-guide the arm to a new pose and **hold it still ~1 s**. A sample is
captured automatically when the robot is still, the board is detected and
the pose differs ≥10° (or ≥5 cm) from previous samples. The log prints the
count and which hand axes still need more rotation.

- [ ] 15–25 samples, ±30–45° about all three hand axes (log says "good").
- [ ] Whole board visible and sharp in each.

```bash
ros2 service call /hand_eye_calibrator/capture std_srvs/srv/Trigger   # manual capture
ros2 service call /hand_eye_calibrator/undo    std_srvs/srv/Trigger   # drop last sample
ros2 service call /hand_eye_calibrator/reset   std_srvs/srv/Trigger   # start over
```

Different board or frames:

```bash
ros2 launch safran_vision_ros2 hand_eye.launch.py \
  squares_x:=9 squares_y:=7 square_length_m:=0.025 marker_length_m:=0.018 \
  robot_effector_frame:=fr3_hand auto_capture:=false
```

## 3. Solve

```bash
ros2 service call /hand_eye_calibrator/solve std_srvs/srv/Trigger
```

Runs Tsai/Park/Horaud/Andreff/Daniilidis and logs, per method:

- **board spread** — how much the fixed board moves in the base frame across
  samples with that result. Good: ≲ 2–3 mm and ≲ 0.5°.
- **vs best** — agreement with the best method. Good: ~1–2 mm / ~0.5°.

Sanity check: the translation is physically plausible (camera a few cm from
the hand). If the spread is large, `reset` and capture with more rotation.

The best result is published as `fr3_hand → camera_link` while the node
runs and saved to `vision_stack/assets/hand_eye/hand_eye_<time>.yaml`: the
frames, translation/quaternion, a ready-to-run `static_transform_publisher`
command, quality metrics and all raw samples.

## 4. Use it

Nothing to copy. `vision_node.launch.py` starts the camera, publishes the
**newest** YAML in `assets/hand_eye/` as `fr3_hand → camera_link`, then
starts the vision node. Stop the calibrator and relaunch:

```bash
ros2 launch safran_vision_ros2 vision_node.launch.py
```

Options:

```bash
ros2 launch safran_vision_ros2 vision_node.launch.py hand_eye_file:=/path/to/hand_eye_X.yaml  # older result
ros2 launch safran_vision_ros2 vision_node.launch.py publish_hand_eye:=false                  # TF comes from elsewhere
ros2 launch safran_vision_ros2 hand_eye_tf.launch.py                                          # TF only
```

The `static_transform_publisher` line in the YAML does the same by hand, e.g.
for adding to the robot bringup. Commit good results so the robot PC gets
them; delete bad ones so they are never picked as "newest".

## 5. Validate

1. **Static cloud** — RViz Fixed Frame `fr3_link0`, point cloud on, move
   the arm and stop at a few poses. Table and bracket must stay put (judge
   when stopped; a brief lag while moving is normal).
2. **Static bracket** — from 3–4 different arm poses call the service. The
   bracket marker must land in the same place on the point cloud each time
   (≤ few mm, ≤ ~2°).
3. **Hover** — send the robot to **pre-pick only**: blue Z (approach) points
   at the intended edge, green Y (fingers) spans the plate thickness.
4. **Slow pick** — reduced speed, hand on the e-stop.

## If picks are still off after a good calibration

- [ ] Robot code transforms the `PoseStamped` using its `header.frame_id`
      (`camera_color_optical_frame`).
- [ ] It commands the pose for `fr3_hand_tcp` (`fr3_link8` → 45° roll,
      `fr3_hand` → 10.3 cm short).
- [ ] Quaternion kept as ROS `x, y, z, w`; no extra rotations/offsets.
- [ ] `2bracket_curved` grasp roll: green Y must span the 5 mm plate; if not,
      re-author with CLI `[3] Edit grasp pose`.
