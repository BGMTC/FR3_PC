import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vision_stack import grasp_editor
from vision_stack.core import grasps


def make_editor():
    editor = grasp_editor.GraspEditor.__new__(grasp_editor.GraspEditor)
    editor._point = np.array([0.1, 0.2, 0.3])
    editor._normal = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    editor._roll_deg = 35.0
    editor._depth_mm = 5.0
    editor._backup_mm = 120.0
    editor._flip = False
    editor._align_part_z = False
    return editor


@pytest.mark.parametrize("flip", [False, True])
def test_part_z_changes_approach_without_moving_tcp(flip):
    editor = make_editor()
    editor._flip = flip
    surface_rot, surface_tcp, *_ = editor._pose()
    np.testing.assert_allclose(surface_rot[:, 2], editor._normal * (1 if flip else -1))
    editor._align_part_z = True
    rotation, tcp, pregrasp, *_ = editor._pose()
    np.testing.assert_allclose(tcp, surface_tcp)
    np.testing.assert_allclose(editor._point, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(rotation[:, 2], [0, 0, 1 if flip else -1])
    np.testing.assert_allclose(pregrasp - tcp, -0.12 * rotation[:, 2])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    editor._align_part_z = False
    np.testing.assert_allclose(editor._pose()[0], surface_rot)


def test_part_z_config_roundtrip(tmp_path):
    editor = make_editor()
    editor._align_part_z = True
    rotation, tcp, *_ = editor._pose()
    config = grasps.upsert_grasp(
        {}, "part", "+X", tcp, Rotation.from_matrix(rotation).as_quat(),
        [0, 0, -0.12], align_part_z=True,
    )
    config = grasps.upsert_grasp(
        config, "part", "+Z", tcp, [0, 0, 0, 1], [0, 0, -0.12],
    )
    path = tmp_path / "grasps.yaml"
    grasps.write_grasp_config(path, config)
    entries = grasps.load_grasp_config(path)["grasps"]["part"]
    restored = make_editor()
    restored._seed_from_existing(entries["+X"])
    assert restored._align_part_z is True
    restored._seed_from_existing(entries["+Z"])
    assert restored._align_part_z is False
    saved_rotation = Rotation.from_quat(entries["+X"]["grasp"]["quat_xyzw"]).as_matrix()
    np.testing.assert_allclose(saved_rotation[:, 2], [0, 0, -1], atol=2e-6)