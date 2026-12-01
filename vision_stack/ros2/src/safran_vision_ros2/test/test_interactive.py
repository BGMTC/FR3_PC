from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import open3d as o3d
from open3d.visualization import gui, rendering

from vision_stack import interactive
from vision_stack.core import detection, grasps


def test_pose_overlay_uses_modern_gui_and_preserves_controls(monkeypatch, tmp_path):
    mesh = o3d.geometry.TriangleMesh.create_box(0.06, 0.04, 0.02)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector([
        [0.0, 0.0, 0.5], [0.06, 0.04, 0.52],
    ]))
    pose = np.eye(4)
    pose[2, 3] = 0.5
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    window, scene, widget, app = Mock(), Mock(), Mock(), Mock()
    window.content_rect = SimpleNamespace(x=0, y=0, width=1024, height=768)
    app.create_window.return_value = window
    app.run_one_tick.return_value = True
    monkeypatch.setattr(gui, "Application", SimpleNamespace(instance=app))
    monkeypatch.setattr(gui, "SceneWidget", Mock(return_value=widget))
    monkeypatch.setattr(rendering, "Open3DScene", Mock(return_value=scene))
    legacy = Mock(side_effect=AssertionError("Legacy viewer must not be created"))
    monkeypatch.setattr(o3d.visualization, "VisualizerWithKeyCallback", legacy)
    monkeypatch.setattr(detection, "load_model_mesh_centered", Mock(return_value=mesh))
    monkeypatch.setattr(detection, "build_projected_model_mask", Mock(
        return_value=np.zeros(image.shape[:2], dtype=np.uint8),
    ))
    config = tmp_path / "grasp.yaml"
    config.touch()
    monkeypatch.setattr(grasps, "load_grasp_config", Mock(return_value={}))
    monkeypatch.setattr(grasps, "get_grasp_candidates", Mock(return_value=[
        ("+Z", {"pose": "first"}), ("-Z", {"pose": "second"}),
    ]))
    monkeypatch.setattr(grasps, "get_centered_model_origin", Mock(return_value=np.zeros(3)))
    make_grasp = Mock(return_value=[o3d.geometry.TriangleMesh.create_coordinate_frame()])
    monkeypatch.setattr(grasps, "create_grasp_geometries", make_grasp)
    keys = iter([ord("s"), ord("v"), ord("2"), ord("5"), 13])
    wait_key = Mock(side_effect=lambda *_: next(keys, 13))
    monkeypatch.setattr(interactive.cv, "waitKey", wait_key)
    monkeypatch.setattr(interactive.cv, "imshow", Mock())
    monkeypatch.setattr(interactive.cv, "getWindowProperty", Mock(return_value=1))
    monkeypatch.setattr(interactive.cv, "destroyWindow", Mock())

    def tick():
        if app.run_one_tick.call_count == 1:
            on_key = window.set_on_key.call_args.args[0]
            assert on_key(SimpleNamespace(type=gui.KeyEvent.Type.DOWN, key=gui.KeyName.D))
            window.set_on_layout.call_args.args[0](None)
        return True

    app.run_one_tick.side_effect = tick
    interactive.pose_overlay_ui(
        "test", cloud, image, None, pose, pose, tmp_path / "model.stl",
        grasp_config_path=config,
        icp_stage_history=[{"name": "coarse", "T_after": pose}],
        orientation_tag="+Z",
    )

    legacy.assert_not_called()
    scene.show_geometry.assert_any_call("initial", False)
    scene.show_geometry.assert_any_call("final", False)
    scene.show_geometry.assert_any_call("stage_coarse", True)
    assert make_grasp.call_count == 2
    assert make_grasp.call_args.kwargs["grasp_data"] == {"pose": "second"}
    scene.remove_geometry.assert_called_once_with("base_3")
    assert widget.frame is window.content_rect
    window.close.assert_called_once()
    interactive.cv.destroyWindow.assert_called_once()