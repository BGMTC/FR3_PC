from pathlib import Path

from safran_vision_ros2 import hand_eye_tf

DATA = {
    "parent_frame": "fr3_hand",
    "child_frame": "camera_link",
    "translation_xyz_m": [0.01, -0.02, 0.03],
    "rotation_xyzw": [0.0, 0.0, 0.382683, 0.92388],
}


def test_latest_calibration_picks_newest(tmp_path: Path):
    for stamp in ("20261014_090000", "20261014_120000", "20261013_235959"):
        (tmp_path / f"hand_eye_{stamp}.yaml").write_text("{}")
    (tmp_path / "notes.yaml").write_text("{}")
    assert hand_eye_tf.latest_calibration(tmp_path).name == "hand_eye_20261014_120000.yaml"


def test_latest_calibration_empty(tmp_path: Path):
    assert hand_eye_tf.latest_calibration(tmp_path) is None


def test_static_tf_args_and_command():
    args = hand_eye_tf.static_tf_args(DATA)
    assert args[:2] == ["--x", "0.010000"]
    assert args[-4:] == ["--frame-id", "fr3_hand", "--child-frame-id", "camera_link"]
    cmd = hand_eye_tf.static_tf_command(DATA)
    assert cmd.startswith("ros2 run tf2_ros static_transform_publisher --x 0.010000")
    assert "--qz 0.382683 --qw 0.923880" in cmd
