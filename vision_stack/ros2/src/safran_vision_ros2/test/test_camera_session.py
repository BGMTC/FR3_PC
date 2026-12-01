import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from rcl_interfaces.msg import ParameterType, ParameterValue

from safran_vision_ros2.camera_profile import (
    ALL_PARAMS, CameraProfile, CameraProfileApplier,
)
from safran_vision_ros2.live_camera import ROSCameraSession


PROFILE = CameraProfile(True, 150.0, True, 3800.0)


def make_applier():
    node = Mock()
    applier = CameraProfileApplier(node, "/camera/camera", 0.0)
    applier._types = dict(zip(ALL_PARAMS, (
        ParameterType.PARAMETER_BOOL, ParameterType.PARAMETER_INTEGER,
        ParameterType.PARAMETER_BOOL, ParameterType.PARAMETER_INTEGER,
    )))
    applier._set_parameters = Mock(return_value=True)
    applier._call = Mock(return_value=SimpleNamespace(values=[
        ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=False),
        ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=150),
        ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=False),
        ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=3800),
    ]))
    return applier


def test_profile_orders_auto_flags_before_manual_values():
    applier = make_applier()
    assert applier.apply(PROFILE)
    batches = [call.args[0] for call in applier._set_parameters.call_args_list]
    assert [parameter.name for parameter in batches[0]] == [ALL_PARAMS[0], ALL_PARAMS[2]]
    assert [parameter.name for parameter in batches[1]] == [ALL_PARAMS[1], ALL_PARAMS[3]]


def test_profile_rejects_missing_parameters():
    applier = make_applier()
    del applier._types[ALL_PARAMS[3]]
    assert not applier.apply(PROFILE)
    applier._set_parameters.assert_not_called()


def test_profile_rejects_wrong_readback():
    applier = make_applier()
    applier._call.return_value.values[1].integer_value = 200
    assert not applier.apply(PROFILE)
    assert applier._active is None


def test_profile_reapplies_after_another_client_changes_settings():
    applier = make_applier()
    assert applier.apply(PROFILE)
    applier._call.return_value.values[1].integer_value = 200
    assert not applier.apply(PROFILE)
    assert applier._set_parameters.call_count == 4


def test_profile_rejects_driver_rejection():
    applier = make_applier()
    applier._set_parameters.return_value = False
    assert not applier.apply(PROFILE)


def test_profile_rejects_incomplete_service_response():
    applier = make_applier()
    del applier._set_parameters
    applier._call.return_value = SimpleNamespace(results=[])
    assert not applier._set_parameters([Mock()])


def test_readback_returns_effective_integer_settings():
    applier = make_applier()
    assert applier.read_profile() == PROFILE


def test_partial_parameter_discovery_is_not_cached():
    applier = make_applier()
    applier._types = None
    applier._call.return_value.values[3] = ParameterValue()
    assert len(applier._resolve_types()) == 3
    assert applier._types is None


def test_driver_waits_for_rgb_parameters_not_just_service():
    session = camera()
    session._camera = Mock()
    session._camera._get.wait_for_service.return_value = True
    session._camera._resolve_types.side_effect = [{}, dict.fromkeys(ALL_PARAMS, 1)]
    session._ensure_driver()
    assert session._camera._resolve_types.call_count == 2


def test_cli_diagnostics_use_ros_session(monkeypatch, capsys):
    from vision_stack import main

    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)
    session.intrinsics = (1.0, 1.0, 1.0, 1.0)
    session.read_aligned.return_value = (
        np.zeros((480, 640, 3), dtype=np.uint8),
        np.zeros((480, 640), dtype=np.float32),
    )
    factory = Mock(return_value=session)
    monkeypatch.setattr(main, "_camera_session", factory)
    main.action_realsense_smoke()
    factory.assert_called_once_with(640, 480)
    assert '"backend": "realsense2_camera"' in capsys.readouterr().out


def test_cli_segmenter_capture_uses_saved_profile(monkeypatch):
    from vision_stack import main

    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)
    factory = Mock(return_value=session)
    monkeypatch.setattr(main, "_camera_session", factory)
    main._capture_realsense_color({
        "lock_exposure": True, "exposure_value": 220,
        "lock_wb": True, "wb_value": 4000,
    })
    factory.assert_called_once_with(
        640, 480, lock_exposure=True, exposure_value=220.0,
        lock_wb=True, wb_value=4000.0,
    )


def test_service_rejects_unverified_profile():
    from safran_vision_ros2.vision_pose_server import VisionPoseServer

    server = SimpleNamespace(_apply_camera_profile=Mock(return_value=False))
    response = SimpleNamespace(success=True, status="")
    request = SimpleNamespace(expected_bracket="test")
    VisionPoseServer._on_request(server, request, response)
    assert not response.success
    assert response.status == "camera_profile_error"


def test_service_does_not_accept_stale_frames(monkeypatch):
    from safran_vision_ros2.vision_pose_server import VisionPoseServer

    server = SimpleNamespace(
        _frames_ready=threading.Condition(), _latest_pair_stamp_ns=10,
    )
    monkeypatch.setattr("safran_vision_ros2.runtime_config.CAMERA_FRAME_TIMEOUT_S", 0.01)
    assert not VisionPoseServer._wait_for_fresh_frames(server, 20)
    server._latest_pair_stamp_ns = 30
    assert VisionPoseServer._wait_for_fresh_frames(server, 20)


def message(stamp):
    return SimpleNamespace(header=SimpleNamespace(
        stamp=SimpleNamespace(sec=0, nanosec=stamp),
    ))


def camera():
    session = ROSCameraSession(2, 2, frame_timeout_s=0.01)
    session.intrinsics = (1.0, 1.0, 1.0, 1.0)
    session._converter = Mock()
    session._converter.image_to_numpy.side_effect = lambda msg: (
        np.zeros((2, 2, 3), dtype=np.uint8) if msg.color else
        np.full((2, 2), 500, dtype=np.uint16)
    )
    return session


def test_read_color_does_not_wait_for_depth():
    session = camera()
    color = message(20)
    color.color = True
    session._on_color(color)
    assert session.read_color().shape == (2, 2, 3)
    assert session.read_color().shape == (2, 2, 3)


def test_depth_average_stops_at_time_budget():
    session = ROSCameraSession(2, 2, frame_timeout_s=0.01, average_budget_s=0.0)
    session._verify_profile = Mock()
    frame = (np.zeros((2, 2, 3), dtype=np.uint8), np.full((2, 2), 0.5, dtype=np.float32))
    session._take_frame = Mock(return_value=frame)
    _, depth = session.read_aligned_averaged(15)
    assert session._take_frame.call_count == 1
    np.testing.assert_allclose(depth, 0.5)


def emit(session, stamp):
    color, depth = message(stamp), message(stamp)
    color.color, depth.color = True, False
    session._on_frames(color, depth)


def test_frames_convert_mm_to_meters_and_are_not_reused():
    session = camera()
    emit(session, 20)
    color, depth = session._take_frame()
    assert color.shape == (2, 2, 3)
    np.testing.assert_allclose(depth, 0.5)
    with pytest.raises(RuntimeError, match="No matched color"):
        session._take_frame()


def test_frames_before_settling_are_discarded():
    session = camera()
    session._min_stamp_ns = 30
    emit(session, 20)
    assert session._latest is None
    emit(session, 40)
    assert session._take_frame()[1][0, 0] == 0.5


def test_depth_average_uses_distinct_frames_and_ignores_invalid_depth():
    session = camera()
    session._verify_profile = Mock()
    color = np.zeros((2, 2, 3), dtype=np.uint8)
    session._take_frame = Mock(side_effect=[
        (color, np.array([[0.0, 0.5], [0.6, 3.0]], dtype=np.float32)),
        (color, np.array([[0.0, 0.7], [0.8, 3.0]], dtype=np.float32)),
    ])
    _, depth = session.read_aligned_averaged(2)
    np.testing.assert_allclose(depth, [[0.0, 0.6], [0.7, 0.0]])
    assert session._take_frame.call_count == 2


def test_dimension_mismatch_fails_instead_of_reconfiguring_driver():
    session = camera()
    session._converter.camera_info_to_intrinsics.return_value = (640, 480, 1, 1, 1, 1)
    session._on_info(Mock())
    with pytest.raises(RuntimeError, match="expected 2x2"):
        session._take_frame()


def test_existing_driver_is_reused():
    session = camera()
    session._camera = Mock()
    session._camera._get.wait_for_service.return_value = True
    session._camera._resolve_types.return_value = dict.fromkeys(ALL_PARAMS, 1)
    session._start_driver = Mock()
    session._ensure_driver()
    session._start_driver.assert_not_called()


def test_missing_driver_is_started():
    session = camera()
    session._camera = Mock()
    session._camera._get.wait_for_service.side_effect = [False, True]
    session._camera._resolve_types.return_value = dict.fromkeys(ALL_PARAMS, 1)
    session._node = Mock()
    session._node.get_node_names_and_namespaces.return_value = []
    session._start_driver = Mock()
    session._ensure_driver()
    session._start_driver.assert_called_once()


def test_close_does_not_stop_external_driver(monkeypatch):
    session = camera()
    kill = Mock()
    monkeypatch.setattr("safran_vision_ros2.live_camera.os.killpg", kill)
    session.close()
    kill.assert_not_called()


def test_close_stops_owned_driver(monkeypatch):
    session = camera()
    session._process = Mock(pid=123)
    process = session._process
    kill = Mock()
    monkeypatch.setattr("safran_vision_ros2.live_camera.os.killpg", kill)
    session.close()
    kill.assert_called_once()
    process.wait.assert_called_once_with(timeout=5.0)