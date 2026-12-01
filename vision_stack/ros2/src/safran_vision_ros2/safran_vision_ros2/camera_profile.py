"""Per-bracket RealSense photometric settings, pushed to the running driver.

Exposure and white balance are recorded in each bracket's
``color_thresholds.json`` when its template pack is generated, and the HSV
thresholds in that same file are only valid under those settings. Rather than
baking one bracket's values into the ``rs_launch.py`` command line, the vision
node reads them per request and applies them to the ``realsense2_camera`` node
through its parameter services.

Applying is a no-op when the requested profile is already active, so back-to-back
requests for the same bracket pay no latency; only an actual switch costs a
settle delay.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters

# Driver parameter names (realsense2_camera >= 4.55). Older builds expose the
# same librealsense options under the same names, so only the stream *profile*
# parameters differ between versions -- and this module never touches those.
AUTO_EXPOSURE_PARAM = "rgb_camera.enable_auto_exposure"
EXPOSURE_PARAM = "rgb_camera.exposure"
AUTO_WB_PARAM = "rgb_camera.enable_auto_white_balance"
WB_PARAM = "rgb_camera.white_balance"

ALL_PARAMS = (AUTO_EXPOSURE_PARAM, EXPOSURE_PARAM, AUTO_WB_PARAM, WB_PARAM)

_CALL_TIMEOUT_S = 2.0


@dataclass(frozen=True)
class CameraProfile:
    """Photometric settings a template pack was captured under."""

    lock_exposure: bool
    exposure: float
    lock_wb: bool
    white_balance: float

    @classmethod
    def from_thresholds(cls, meta: Dict[str, Any]) -> "CameraProfile":
        return cls(
            lock_exposure=bool(meta.get("lock_exposure", False)),
            exposure=float(meta.get("exposure_value", 0.0)),
            lock_wb=bool(meta.get("lock_wb", False)),
            white_balance=float(meta.get("wb_value", 0.0)),
        )

    def describe(self) -> str:
        exposure = f"{self.exposure:.0f}" if self.lock_exposure else "auto"
        wb = f"{self.white_balance:.0f}K" if self.lock_wb else "auto"
        return f"exposure={exposure} white_balance={wb}"


def load_profile(templates_root: Path, bracket: str) -> Optional[CameraProfile]:
    """Read a bracket's capture settings from its ``color_thresholds.json``."""
    path = Path(templates_root) / bracket / "color_thresholds.json"
    if not path.is_file():
        return None
    try:
        return CameraProfile.from_thresholds(json.loads(path.read_text()))
    except (OSError, ValueError):
        return None


class CameraProfileApplier:
    """Applies a :class:`CameraProfile` to a running ``realsense2_camera`` node."""

    def __init__(self, node, camera_node: str, settle_s: float, callback_group=None) -> None:
        self._log = node.get_logger()
        self._settle_s = max(0.0, float(settle_s))
        camera_node = camera_node.rstrip("/")
        self._get = node.create_client(
            GetParameters, f"{camera_node}/get_parameters", callback_group=callback_group
        )
        self._set = node.create_client(
            SetParameters, f"{camera_node}/set_parameters", callback_group=callback_group
        )
        self._types: Optional[Dict[str, int]] = None
        self._active: Optional[CameraProfile] = None

    def apply(self, profile: Optional[CameraProfile]) -> bool:
        """Push ``profile`` to the driver, skipping the call if already active."""
        if profile is None:
            return True
        if profile == self._active and self._matches(profile):
            return True
        self._active = None

        types = self._resolve_types()
        supported = (ParameterType.PARAMETER_BOOL, ParameterType.PARAMETER_INTEGER,
                     ParameterType.PARAMETER_DOUBLE)
        if any(types.get(name) not in supported for name in ALL_PARAMS):
            self._log.warn(
                "Camera profile not applied: could not read exposure/white-balance "
                "parameters from the driver. Set them on the rs_launch command line "
                "instead, or check the camera_node parameter."
            )
            return False

        auto_batch: List[Parameter] = []
        value_batch: List[Parameter] = []
        _append(auto_batch, types, AUTO_EXPOSURE_PARAM, not profile.lock_exposure)
        _append(auto_batch, types, AUTO_WB_PARAM, not profile.lock_wb)
        if profile.lock_exposure:
            _append(value_batch, types, EXPOSURE_PARAM, profile.exposure)
        if profile.lock_wb:
            _append(value_batch, types, WB_PARAM, profile.white_balance)

        # Auto-exposure/-white-balance must be off before a manual value sticks,
        # so the two batches go out as separate ordered requests.
        for batch in (auto_batch, value_batch):
            if batch and not self._set_parameters(batch):
                return False

        if not self._matches(profile):
            self._log.warn("Camera profile readback does not match the requested settings.")
            return False
        self._active = profile
        self._log.info(f"Applied camera profile: {profile.describe()}")
        time.sleep(self._settle_s)
        return True

    def read_profile(self) -> Optional[CameraProfile]:
        response = self._call(self._get, GetParameters.Request(names=list(ALL_PARAMS)))
        if response is None or len(response.values) != len(ALL_PARAMS):
            return None
        values = []
        for value in response.values:
            if value.type == ParameterType.PARAMETER_BOOL:
                values.append(value.bool_value)
            elif value.type == ParameterType.PARAMETER_INTEGER:
                values.append(value.integer_value)
            elif value.type == ParameterType.PARAMETER_DOUBLE:
                values.append(value.double_value)
            else:
                return None
        return CameraProfile(
            not bool(values[0]), float(values[1]),
            not bool(values[2]), float(values[3]),
        )

    def _matches(self, profile: CameraProfile) -> bool:
        response = self._call(self._get, GetParameters.Request(names=list(ALL_PARAMS)))
        if response is None or len(response.values) != len(ALL_PARAMS):
            return False
        expected = (not profile.lock_exposure, profile.exposure,
                    not profile.lock_wb, profile.white_balance)
        for name, value, target in zip(ALL_PARAMS, response.values, expected):
            if name == EXPOSURE_PARAM and not profile.lock_exposure:
                continue
            if name == WB_PARAM and not profile.lock_wb:
                continue
            if value.type == ParameterType.PARAMETER_BOOL:
                actual = value.bool_value
            elif value.type == ParameterType.PARAMETER_INTEGER:
                actual = value.integer_value
                target = int(round(float(target)))
            elif value.type == ParameterType.PARAMETER_DOUBLE:
                actual = value.double_value
            else:
                return False
            if actual != target:
                return False
        return True

    def _resolve_types(self) -> Dict[str, int]:
        if self._types is not None:
            return self._types
        response = self._call(self._get, GetParameters.Request(names=list(ALL_PARAMS)))
        if response is None or len(response.values) != len(ALL_PARAMS):
            return {}
        types = {
            name: value.type
            for name, value in zip(ALL_PARAMS, response.values)
            if value.type != ParameterType.PARAMETER_NOT_SET
        }
        if all(name in types for name in ALL_PARAMS):
            self._types = types
        return types

    def _set_parameters(self, parameters: List[Parameter]) -> bool:
        response = self._call(self._set, SetParameters.Request(parameters=parameters))
        if response is None or len(response.results) != len(parameters):
            return False
        ok = True
        for parameter, result in zip(parameters, response.results):
            if not result.successful:
                ok = False
                self._log.warn(f"Driver rejected {parameter.name}: {result.reason}")
        return ok

    def _call(self, client, request):
        deadline = time.monotonic() + _CALL_TIMEOUT_S
        while not client.service_is_ready() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not client.service_is_ready():
            self._log.warn(f"Camera parameter service '{client.srv_name}' unavailable.")
            return None
        future = client.call_async(request)
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            self._log.warn(f"Timed out calling '{client.srv_name}'.")
            return None
        return future.result()


def _append(batch: List[Parameter], types: Dict[str, int], name: str, value) -> None:
    """Append ``name=value`` coerced to whatever type the driver declared."""
    ptype = types.get(name)
    if ptype is None:
        return
    parameter_value = ParameterValue(type=ptype)
    if ptype == ParameterType.PARAMETER_BOOL:
        parameter_value.bool_value = bool(value)
    elif ptype == ParameterType.PARAMETER_INTEGER:
        parameter_value.integer_value = int(round(float(value)))
    elif ptype == ParameterType.PARAMETER_DOUBLE:
        parameter_value.double_value = float(value)
    else:
        return
    batch.append(Parameter(name=name, value=parameter_value))
