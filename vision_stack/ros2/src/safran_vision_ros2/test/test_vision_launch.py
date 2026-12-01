import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest
from launch import LaunchContext
from launch.actions import GroupAction, IncludeLaunchDescription, OpaqueFunction


spec = importlib.util.spec_from_file_location(
    "vision_launch", Path(__file__).parents[1] / "launch" / "vision_node.launch.py",
)
vision_launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vision_launch)


def launch_context(camera_node="/camera/camera"):
    context = LaunchContext()
    context.launch_configurations["camera_node"] = camera_node
    return context


def test_launch_reuses_existing_camera(monkeypatch):
    exists = Mock(return_value=True)
    monkeypatch.setattr(vision_launch, "_camera_exists", exists)
    actions = vision_launch._start_camera_if_missing(launch_context())
    exists.assert_called_once_with("/camera/camera")
    assert not any(isinstance(action, GroupAction) for action in actions)


@pytest.mark.parametrize("camera_node,namespace,name", [
    ("/camera/camera", "camera", "camera"),
    ("/robot/camera/front", "robot/camera", "front"),
    ("/camera", "", "camera"),
])
def test_launch_starts_missing_camera_with_correct_name(monkeypatch, camera_node, namespace, name):
    monkeypatch.setattr(vision_launch, "_camera_exists", Mock(return_value=False))
    actions = vision_launch._start_camera_if_missing(launch_context(camera_node))
    group = next(action for action in actions if isinstance(action, GroupAction))
    include = next(action for action in group.get_sub_entities()
                   if isinstance(action, IncludeLaunchDescription))
    assert dict(include.launch_arguments) == {
        "camera_namespace": namespace, "camera_name": name,
    }


def test_launch_can_disable_camera_startup(monkeypatch):
    probe = Mock(side_effect=AssertionError("Disabled startup must not probe the graph"))
    monkeypatch.setattr(vision_launch, "_camera_exists", probe)
    context = launch_context()
    context.launch_configurations["auto_start_camera"] = "false"
    launch = vision_launch.generate_launch_description()
    camera = next(action for action in launch.entities if isinstance(action, OpaqueFunction))
    assert not camera.condition.evaluate(context)
    probe.assert_not_called()


def test_launch_rejects_empty_camera_name():
    with pytest.raises(ValueError, match="camera_node must name"):
        vision_launch._start_camera_if_missing(launch_context("/"))


@pytest.mark.parametrize("service_ready,node_present,expected", [
    (True, False, True), (False, True, True), (False, False, False),
])
def test_discovery_checks_service_and_graph_and_cleans_up(monkeypatch, service_ready, node_present, expected):
    import rclpy

    probe = Mock()
    probe.create_client.return_value.wait_for_service.return_value = service_ready
    probe.get_node_names_and_namespaces.return_value = [("camera", "/camera")] if node_present else []
    context = Mock()
    monkeypatch.setattr(rclpy, "init", Mock())
    monkeypatch.setattr(rclpy, "create_node", Mock(return_value=probe))
    monkeypatch.setattr("rclpy.context.Context", Mock(return_value=context))
    assert vision_launch._camera_exists("/camera/camera") is expected
    probe.destroy_node.assert_called_once()
    context.shutdown.assert_called_once()