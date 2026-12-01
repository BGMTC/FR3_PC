"""ROS-free Charuco detection + eye-in-hand calibration math.

Works with OpenCV 4.6 (legacy ``cv2.aruco`` API, Ubuntu 24.04 system cv2) and
4.7+ (``CharucoDetector``). Board pose is solved with ``solvePnP`` so both
paths share the same pose code.

Conventions (all 4x4 homogeneous):
    T_base_hand  robot base -> hand (from TF)
    T_opt_board  camera optical frame -> board (from detection)
    T_hand_opt   hand -> camera optical frame (the calibration result)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def make_T(rot: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(R.from_matrix(Ra.T @ Rb).magnitude()))


# ---------------------------------------------------------------------------
# Board detection
# ---------------------------------------------------------------------------


@dataclass
class BoardDetection:
    T_opt_board: np.ndarray
    n_corners: int
    reproj_err_px: float
    charuco_corners: np.ndarray
    charuco_ids: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray


class CharucoBoardDetector:
    def __init__(
        self,
        squares_x: int,
        squares_y: int,
        square_length_m: float,
        marker_length_m: float,
        dictionary: str,
    ) -> None:
        aruco = cv2.aruco
        self._dict = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
        if hasattr(aruco, "CharucoBoard_create"):  # OpenCV <= 4.6
            self._board = aruco.CharucoBoard_create(
                squares_x, squares_y, square_length_m, marker_length_m, self._dict
            )
            self._corners_3d = np.asarray(self._board.chessboardCorners, dtype=np.float64)
            self._detector = None
        else:
            self._board = aruco.CharucoBoard(
                (squares_x, squares_y), square_length_m, marker_length_m, self._dict
            )
            self._corners_3d = np.asarray(self._board.getChessboardCorners(), dtype=np.float64)
            self._detector = aruco.CharucoDetector(self._board)

    def detect(
        self, gray: np.ndarray, K: np.ndarray, D: np.ndarray, min_corners: int
    ) -> Optional[BoardDetection]:
        aruco = cv2.aruco
        if self._detector is not None:
            cc, cids, _mc, _mids = self._detector.detectBoard(gray)
        else:
            mc, mids, _ = aruco.detectMarkers(gray, self._dict)
            if mids is None or len(mids) == 0:
                return None
            _n, cc, cids = aruco.interpolateCornersCharuco(
                mc, mids, gray, self._board, cameraMatrix=K, distCoeffs=D
            )
        if cids is None or cc is None or len(cids) < min_corners:
            return None

        obj = self._corners_3d[cids.flatten()].reshape(-1, 1, 3)
        img = np.asarray(cc, dtype=np.float64).reshape(-1, 1, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        err = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=2))))
        T = make_T(cv2.Rodrigues(rvec)[0], tvec)
        return BoardDetection(T, len(cids), err, cc, cids, rvec, tvec)

    def draw(self, bgr: np.ndarray, det: BoardDetection, K: np.ndarray, D: np.ndarray) -> None:
        cv2.aruco.drawDetectedCornersCharuco(bgr, det.charuco_corners, det.charuco_ids)
        cv2.drawFrameAxes(bgr, K, D, det.rvec, det.tvec, 0.05)


# ---------------------------------------------------------------------------
# Sample management
# ---------------------------------------------------------------------------


def is_new_pose(
    T_new: np.ndarray, existing: List[np.ndarray], min_rot_deg: float, min_trans_m: float
) -> bool:
    """True if ``T_new`` (base->hand) differs enough from every existing sample."""
    for T in existing:
        rot = rotation_angle_deg(T[:3, :3], T_new[:3, :3])
        trans = float(np.linalg.norm(T[:3, 3] - T_new[:3, 3]))
        if rot < min_rot_deg and trans < min_trans_m:
            return False
    return True


def rotation_coverage_deg(T_base_hand: List[np.ndarray]) -> np.ndarray:
    """Span (max-min) of hand rotation about its own X/Y/Z, relative to sample 0."""
    if len(T_base_hand) < 2:
        return np.zeros(3)
    R0 = T_base_hand[0][:3, :3]
    rv = np.array([R.from_matrix(R0.T @ T[:3, :3]).as_rotvec(degrees=True) for T in T_base_hand])
    return rv.max(axis=0) - rv.min(axis=0)


def coverage_hint(T_base_hand: List[np.ndarray], target_deg: float = 40.0) -> str:
    span = rotation_coverage_deg(T_base_hand)
    short = [axis for axis, s in zip("XYZ", span) if s < target_deg]
    spans = " ".join(f"{a}={s:.0f}°" for a, s in zip("XYZ", span))
    if not short:
        return f"rotation span {spans} (good)"
    return f"rotation span {spans} -> rotate more about hand {'/'.join(short)}"


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------


@dataclass
class MethodResult:
    name: str
    T_hand_opt: np.ndarray
    board_trans_rms_mm: float
    board_rot_rms_deg: float


def _board_consistency(
    T_hand_opt: np.ndarray, T_base_hand: List[np.ndarray], T_opt_board: List[np.ndarray]
) -> Tuple[float, float]:
    """RMS spread of the (static) board pose in the base frame across samples."""
    Tb = [Th @ T_hand_opt @ Tc for Th, Tc in zip(T_base_hand, T_opt_board)]
    t = np.array([T[:3, 3] for T in Tb])
    t_rms = float(np.sqrt(np.mean(np.sum((t - t.mean(axis=0)) ** 2, axis=1)))) * 1000.0
    rots = R.from_matrix(np.array([T[:3, :3] for T in Tb]))
    mean = rots.mean()
    r_rms = float(np.sqrt(np.mean(np.degrees((mean.inv() * rots).magnitude()) ** 2)))
    return t_rms, r_rms


def solve_hand_eye(
    T_base_hand: List[np.ndarray], T_opt_board: List[np.ndarray]
) -> List[MethodResult]:
    """Solve with every OpenCV method; best (lowest board spread) first."""
    Rg = [T[:3, :3] for T in T_base_hand]
    tg = [T[:3, 3].reshape(3, 1) for T in T_base_hand]
    Rt = [T[:3, :3] for T in T_opt_board]
    tt = [T[:3, 3].reshape(3, 1) for T in T_opt_board]

    results: List[MethodResult] = []
    for name, flag in METHODS.items():
        try:
            R_ho, t_ho = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=flag)
        except cv2.error:
            continue
        T = make_T(R_ho, t_ho)
        if not np.all(np.isfinite(T)):
            continue
        t_rms, r_rms = _board_consistency(T, T_base_hand, T_opt_board)
        results.append(MethodResult(name, T, t_rms, r_rms))
    # 1 deg of board-rotation spread weighted like 1 mm of translation spread.
    results.sort(key=lambda r: r.board_trans_rms_mm + r.board_rot_rms_deg)
    return results


def agreement(results: List[MethodResult]) -> Dict[str, Tuple[float, float]]:
    """Per-method (translation mm, rotation deg) difference from the best result."""
    if not results:
        return {}
    best = results[0].T_hand_opt
    return {
        r.name: (
            float(np.linalg.norm(r.T_hand_opt[:3, 3] - best[:3, 3])) * 1000.0,
            rotation_angle_deg(r.T_hand_opt[:3, :3], best[:3, :3]),
        )
        for r in results
    }


def T_to_xyz_quat(T: np.ndarray) -> Tuple[List[float], List[float]]:
    return [float(v) for v in T[:3, 3]], [float(v) for v in R.from_matrix(T[:3, :3]).as_quat()]
