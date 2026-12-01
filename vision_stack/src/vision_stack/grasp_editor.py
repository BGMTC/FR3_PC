"""Interactive 3D grasp-pose editor for authoring ``grasp_config.yaml``.

Opens an Open3D GUI showing the bracket CAD in its *raw* frame (the same
coordinate system grasp poses are stored in) and lets the user:

* place a pick point on the surface (Shift+Click on the mesh, or X/Y/Z
  sliders that snap to the nearest surface point),
* keep the approach perpendicular to the surface, or align it with part Z
    (with a flip toggle),
* roll the two-finger gripper about the approach axis,
* set the pre-grasp back-off distance,

then save the result into ``grasp_config.yaml`` under ``grasps[bracket][tag]``.

The grasp/pre-grasp are authored in the raw CAD frame to match
:func:`vision_stack.core.grasps.compute_grasp_pose`. The TCP convention
matches the Franka ``fr3_hand_tcp`` frame: **+Z is the approach axis** (points
from the gripper toward the part) and **the fingers slide along +/-Y**, so the
grasp-local ``-Z`` is the back-off direction for the pre-grasp.

GUI-only (Open3D ``visualization.gui``); kept out of :mod:`vision_stack.core`
so the core stays headless-importable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from vision_stack.core import grasps as gr


# ---------------------------------------------------------------------------
# Pure geometry helpers (no GUI; unit-testable)
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return v / n


def grasp_rotation_from_normal(
    normal: np.ndarray, roll_deg: float, flip: bool = False
) -> np.ndarray:
    """Build a grasp-TCP rotation (raw CAD frame) from a surface normal + roll.

    The TCP ``+Z`` (approach axis) is aligned *into* the surface, i.e. opposite
    the outward normal, so the gripper moves along +Z toward the part. ``roll``
    spins the frame about that approach axis, sweeping the finger-opening axis
    (local ``Y``, per the Franka hand convention) around the surface normal.
    """
    n = _unit(normal)
    if flip:
        n = -n
    z_axis = -n  # approach axis: toward the part
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(ref, z_axis))) > 0.95:
        ref = np.array([0.0, 1.0, 0.0])
    x0 = _unit(np.cross(ref, z_axis))
    y0 = _unit(np.cross(z_axis, x0))
    r = np.radians(float(roll_deg))
    x_axis = np.cos(r) * x0 + np.sin(r) * y0
    y_axis = -np.sin(r) * x0 + np.cos(r) * y0
    return np.column_stack([_unit(x_axis), _unit(y_axis), z_axis])


def quat_and_pregrasp(
    normal: np.ndarray, roll_deg: float, backup_m: float, flip: bool = False
) -> Tuple[List[float], List[float]]:
    """Return ``(quat_xyzw, pregrasp_offset_m)`` for a normal/roll/back-off.

    The pre-grasp offset is expressed in the grasp-local frame (as consumed by
    :func:`vision_stack.core.grasps.compute_grasp_pose`); backing off along the
    approach axis is ``-Z`` local.
    """
    rot = grasp_rotation_from_normal(normal, roll_deg, flip=flip)
    quat = Rotation.from_matrix(rot).as_quat()  # [x, y, z, w]
    pregrasp = [0.0, 0.0, -float(backup_m)]
    return [float(q) for q in quat], pregrasp


def build_gripper_mesh(
    width_m: float,
    finger_len_m: float = 0.040,
    thickness_m: float = 0.006,
    palm_depth_m: float = 0.012,
):
    """A simple two-finger gripper mesh in the grasp-local frame.

    The TCP (grasp point) sits at the origin between the fingertips; fingers
    open along local Y and approach along local +Z, matching the Franka
    ``fr3_hand_tcp`` frame (``fr3_finger_joint1`` slides along the hand Y).
    Returned as an Open3D ``TriangleMesh`` for visualisation only.
    """
    import open3d as o3d

    half = max(float(width_m), 1e-3) * 0.5
    parts = []

    for sign in (-1.0, 1.0):
        finger = o3d.geometry.TriangleMesh.create_box(
            thickness_m, thickness_m, finger_len_m
        )
        # Centre each finger box on its own axis, then place at +/-half in Y,
        # spanning from the fingertip plane (z=0) back toward the palm (-z).
        finger.translate(
            (
                -thickness_m * 0.5,
                sign * half - thickness_m * 0.5,
                -finger_len_m,
            )
        )
        parts.append(finger)

    palm = o3d.geometry.TriangleMesh.create_box(
        thickness_m, 2.0 * half + thickness_m, palm_depth_m
    )
    palm.translate(
        (
            -thickness_m * 0.5,
            -half - thickness_m * 0.5,
            -finger_len_m - palm_depth_m,
        )
    )
    parts.append(palm)

    gripper = parts[0]
    for p in parts[1:]:
        gripper += p
    gripper.compute_vertex_normals()
    gripper.paint_uniform_color([0.2, 0.6, 1.0])
    return gripper


def grasp_transform(point: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Compose a 4x4 grasp->CAD transform from a point + rotation."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = np.asarray(point, dtype=np.float64)
    return T


# ---------------------------------------------------------------------------
# GUI editor
# ---------------------------------------------------------------------------


class GraspEditor:
    """Open3D-GUI editor that writes one grasp entry to ``grasp_config.yaml``."""

    def __init__(
        self,
        stl_path: Path,
        bracket: str,
        tag: str,
        grasp_config_path: Path,
        existing: Optional[dict] = None,
    ) -> None:
        import open3d as o3d

        self._stl_path = Path(stl_path)
        self._bracket = bracket
        self._tag = tag
        self._grasp_config_path = Path(grasp_config_path)
        self._result: Optional[dict] = None

        self._mesh = o3d.io.read_triangle_mesh(str(self._stl_path))
        if self._mesh.is_empty():
            raise RuntimeError(f"Failed to load STL: {self._stl_path}")
        self._mesh.compute_vertex_normals()
        self._mesh.compute_triangle_normals()
        self._mesh.paint_uniform_color([0.75, 0.75, 0.78])

        self._bbox = self._mesh.get_axis_aligned_bounding_box()
        self._diag = float(np.linalg.norm(self._bbox.get_extent()))

        # Raycasting scene for click picking + nearest-surface snapping.
        mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(self._mesh)
        self._rcs = o3d.t.geometry.RaycastingScene()
        self._rcs.add_triangles(mesh_t)

        # Editable state, seeded from any existing entry.
        self._point = np.asarray(self._bbox.get_center(), dtype=np.float64)
        self._cursor = self._point.copy()  # raw slider position (pre-snap)
        self._normal = np.array([0.0, 0.0, 1.0])
        self._roll_deg = 0.0
        self._backup_mm = 120.0
        self._depth_mm = 5.0
        self._flip = False
        self._align_part_z = False
        self._width_mm = 40.0
        self._seed_from_existing(existing)
        self._snap_to_surface(self._point)
        self._cursor = self._point.copy()

    def _seed_from_existing(self, existing: Optional[dict]) -> None:
        if not existing:
            return
        self._align_part_z = bool(existing.get("align_part_z", False))
        try:
            xyz = existing.get("grasp", {}).get("xyz_m")
            if xyz is not None:
                self._point = np.asarray(xyz, dtype=np.float64)
            offset = existing.get("pregrasp_offset_m")
            if offset is not None:
                self._backup_mm = float(np.linalg.norm(np.asarray(offset))) * 1000.0
        except (AttributeError, TypeError, ValueError):
            pass

    # --- geometry / query helpers -----------------------------------------

    def _snap_to_surface(self, query_xyz: np.ndarray) -> None:
        import open3d as o3d

        q = o3d.core.Tensor(
            [np.asarray(query_xyz, dtype=np.float32)], dtype=o3d.core.Dtype.Float32
        )
        res = self._rcs.compute_closest_points(q)
        self._point = res["points"].numpy()[0].astype(np.float64)
        self._normal = _unit(res["primitive_normals"].numpy()[0].astype(np.float64))

    def _raycast_pick(self, origin: np.ndarray, direction: np.ndarray) -> bool:
        import open3d as o3d

        ray = o3d.core.Tensor(
            [[*origin.astype(np.float32), *_unit(direction).astype(np.float32)]],
            dtype=o3d.core.Dtype.Float32,
        )
        res = self._rcs.cast_rays(ray)
        t_hit = float(res["t_hit"].numpy()[0])
        if not np.isfinite(t_hit):
            return False
        self._point = (origin + _unit(direction) * t_hit).astype(np.float64)
        self._normal = _unit(res["primitive_normals"].numpy()[0].astype(np.float64))
        return True

    def _current_rotation(self) -> np.ndarray:
        normal = np.array([0.0, 0.0, 1.0]) if self._align_part_z else self._normal
        return grasp_rotation_from_normal(normal, self._roll_deg, self._flip)

    def _pose(self):
        """Resolve the current grasp/pre-grasp geometry from the editor state.

        Returns ``(rot, tcp, pregrasp_pos, outward, backup_m, depth_m)`` in the
        raw CAD frame. The TCP is the pick point advanced into the part along
        the surface-normal approach by the grasp depth, independent of the
        alignment mode. The pre-grasp backs off along the selected approach.
        """
        rot = self._current_rotation()
        approach = rot[:, 2]  # +Z, points into the part
        outward = -approach
        depth_m = self._depth_mm / 1000.0
        backup_m = self._backup_mm / 1000.0
        surface_rot = grasp_rotation_from_normal(self._normal, self._roll_deg, self._flip)
        tcp = self._point + surface_rot[:, 2] * depth_m
        pregrasp_pos = tcp + outward * backup_m
        return rot, tcp, pregrasp_pos, outward, backup_m, depth_m

    # --- UI ----------------------------------------------------------------

    def run(self) -> Optional[dict]:
        import open3d.visualization.gui as gui

        gui.Application.instance.initialize()
        self._window = gui.Application.instance.create_window(
            f"Grasp editor — {self._bracket} [{self._tag}]", 1280, 800
        )
        self._build_scene(gui)
        self._build_panel(gui)
        self._window.set_on_layout(self._on_layout)
        self._window.set_on_key(self._on_key)
        self._refresh_geometry()

        gui.Application.instance.run()
        return self._result

    def _build_scene(self, gui) -> None:
        import open3d.visualization.rendering as rendering

        self._scene = gui.SceneWidget()
        self._scene.scene = rendering.Open3DScene(self._window.renderer)
        self._scene.scene.set_background([0.1, 0.1, 0.12, 1.0])
        self._scene.scene.scene.set_sun_light(
            [-0.3, -0.5, -0.8], [1.0, 1.0, 1.0], 90000
        )
        self._scene.scene.scene.enable_sun_light(True)
        self._scene.setup_camera(60.0, self._bbox, self._bbox.get_center())
        self._scene.set_on_mouse(self._on_mouse)
        self._window.add_child(self._scene)

        self._mat_lit = rendering.MaterialRecord()
        self._mat_lit.shader = "defaultLit"
        self._mat_line = rendering.MaterialRecord()
        self._mat_line.shader = "unlitLine"
        self._mat_line.line_width = 3.0
        self._mat_ghost = rendering.MaterialRecord()
        self._mat_ghost.shader = "defaultLitTransparency"
        self._mat_ghost.base_color = [1.0, 1.0, 1.0, 0.35]
        self._mat_cursor = rendering.MaterialRecord()
        self._mat_cursor.shader = "defaultLitTransparency"
        self._mat_cursor.base_color = [1.0, 1.0, 1.0, 0.6]

    def _build_panel(self, gui) -> None:
        em = self._window.theme.font_size
        panel = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))

        panel.add_child(gui.Label(f"Bracket:  {self._bracket}"))
        panel.add_child(gui.Label(f"Orientation tag:  {self._tag}"))
        panel.add_child(gui.Label("Shift+Click the mesh to place the pick point,"))
        panel.add_child(gui.Label("or use the X/Y/Z sliders (snap to surface)."))
        panel.add_child(gui.Label("Bright yellow = pick point   Pale yellow = cursor"))

        mn = self._bbox.get_min_bound()
        mx = self._bbox.get_max_bound()

        def _mk_slider(lo, hi, val):
            s = gui.Slider(gui.Slider.DOUBLE)
            s.set_limits(float(lo), float(hi))
            s.double_value = float(val)
            return s

        self._sx = _mk_slider(mn[0] * 1000, mx[0] * 1000, self._point[0] * 1000)
        self._sy = _mk_slider(mn[1] * 1000, mx[1] * 1000, self._point[1] * 1000)
        self._sz = _mk_slider(mn[2] * 1000, mx[2] * 1000, self._point[2] * 1000)
        for s in (self._sx, self._sy, self._sz):
            s.set_on_value_changed(self._on_xyz_slider)

        panel.add_child(gui.Label("Pick point X / Y / Z (mm)"))
        panel.add_child(self._sx)
        panel.add_child(self._sy)
        panel.add_child(self._sz)

        self._roll = _mk_slider(0.0, 360.0, self._roll_deg)
        self._roll.set_on_value_changed(self._on_roll)
        panel.add_child(gui.Label("Gripper roll (deg) — fingers close along green (Y)"))
        panel.add_child(self._roll)

        self._depth = _mk_slider(0.0, 35.0, self._depth_mm)
        self._depth.set_on_value_changed(self._on_depth)
        panel.add_child(gui.Label("Grasp depth into gripper (mm)"))
        panel.add_child(self._depth)

        self._backup = _mk_slider(0.0, 250.0, self._backup_mm)
        self._backup.set_on_value_changed(self._on_backup)
        panel.add_child(gui.Label("Pre-grasp back-off (mm)"))
        panel.add_child(self._backup)

        self._widths = _mk_slider(10.0, 150.0, self._width_mm)
        self._widths.set_on_value_changed(self._on_width)
        panel.add_child(gui.Label("Gripper width (mm, visual)"))
        panel.add_child(self._widths)

        self._align_z_cb = gui.Checkbox("Align approach with part Z")
        self._align_z_cb.checked = self._align_part_z
        self._align_z_cb.set_on_checked(self._on_align_part_z)
        panel.add_child(self._align_z_cb)

        self._flip_cb = gui.Checkbox("Flip approach direction")
        self._flip_cb.checked = self._flip
        self._flip_cb.set_on_checked(self._on_flip)
        panel.add_child(self._flip_cb)

        self._info = gui.Label("")
        panel.add_child(self._info)

        buttons = gui.Horiz(0.5 * em)
        save_btn = gui.Button("Save (Enter)")
        save_btn.set_on_clicked(self._on_save)
        cancel_btn = gui.Button("Cancel (Esc)")
        cancel_btn.set_on_clicked(self._on_cancel)
        buttons.add_child(save_btn)
        buttons.add_child(cancel_btn)
        panel.add_child(buttons)

        self._panel = panel
        self._window.add_child(panel)

    def _on_layout(self, ctx) -> None:
        r = self._window.content_rect
        panel_w = int(min(24 * self._window.theme.font_size, r.width * 0.4))
        self._scene.frame = _rect(r.x, r.y, r.width - panel_w, r.height)
        self._panel.frame = _rect(r.get_right() - panel_w, r.y, panel_w, r.height)

    # --- callbacks ---------------------------------------------------------

    def _on_key(self, event):
        import open3d.visualization.gui as gui

        if event.type == gui.KeyEvent.Type.DOWN:
            if event.key == gui.KeyName.ENTER:
                self._on_save()
                return True
            if event.key == gui.KeyName.ESCAPE:
                self._on_cancel()
                return True
        return False

    def _on_mouse(self, event):
        import open3d.visualization.gui as gui

        if event.type != gui.MouseEvent.Type.BUTTON_DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        if not event.is_modifier_down(gui.KeyModifier.SHIFT):
            return gui.Widget.EventCallbackResult.IGNORED

        frame = self._scene.frame
        x = event.x - frame.x
        y = event.y - frame.y
        cam = self._scene.scene.camera
        near = np.asarray(cam.unproject(x, y, 0.0, frame.width, frame.height), dtype=np.float64)
        far = np.asarray(cam.unproject(x, y, 1.0, frame.width, frame.height), dtype=np.float64)
        if not (np.all(np.isfinite(near)) and np.all(np.isfinite(far))):
            return gui.Widget.EventCallbackResult.IGNORED
        if self._raycast_pick(near, far - near):
            self._cursor = self._point.copy()
            self._sync_sliders_to_point()
            gui.Application.instance.post_to_main_thread(
                self._window, self._refresh_geometry
            )
        return gui.Widget.EventCallbackResult.HANDLED

    def _on_xyz_slider(self, _val):
        self._cursor = np.array(
            [self._sx.double_value, self._sy.double_value, self._sz.double_value]
        ) / 1000.0
        self._snap_to_surface(self._cursor)
        self._refresh_geometry()

    def _on_roll(self, val):
        self._roll_deg = float(val)
        self._refresh_geometry()

    def _on_depth(self, val):
        self._depth_mm = float(val)
        self._refresh_geometry()

    def _on_backup(self, val):
        self._backup_mm = float(val)
        self._refresh_geometry()

    def _on_width(self, val):
        self._width_mm = float(val)
        self._refresh_geometry()

    def _on_flip(self, checked):
        self._flip = bool(checked)
        self._refresh_geometry()

    def _on_align_part_z(self, checked):
        self._align_part_z = bool(checked)
        self._refresh_geometry()

    def _sync_sliders_to_point(self) -> None:
        self._sx.double_value = float(self._point[0] * 1000)
        self._sy.double_value = float(self._point[1] * 1000)
        self._sz.double_value = float(self._point[2] * 1000)

    def _on_save(self):
        import open3d.visualization.gui as gui

        rot, tcp, _pregrasp_pos, _outward, backup_m, _depth_m = self._pose()
        quat = [float(q) for q in Rotation.from_matrix(rot).as_quat()]
        pregrasp = [0.0, 0.0, -float(backup_m)]
        config = {}
        if self._grasp_config_path.is_file():
            config = gr.load_grasp_config(self._grasp_config_path)
        config = gr.upsert_grasp(
            config,
            self._bracket,
            self._tag,
            [float(v) for v in tcp],
            quat,
            pregrasp,
            align_part_z=self._align_part_z,
        )
        gr.write_grasp_config(self._grasp_config_path, config)
        self._result = {
            "bracket": self._bracket,
            "tag": self._tag,
            "grasp": {"xyz_m": [float(v) for v in tcp], "quat_xyzw": quat},
            "pregrasp_offset_m": pregrasp,
            "align_part_z": self._align_part_z,
            "path": str(self._grasp_config_path),
        }
        gui.Application.instance.quit()

    def _on_cancel(self):
        import open3d.visualization.gui as gui

        self._result = None
        gui.Application.instance.quit()

    # --- rendering ---------------------------------------------------------

    def _refresh_geometry(self) -> None:
        import open3d as o3d

        rot, tcp, pregrasp_pos, outward, backup_m, _depth_m = self._pose()
        T_grasp = grasp_transform(tcp, rot)
        T_pregrasp = grasp_transform(pregrasp_pos, rot)

        scene = self._scene.scene
        for name in (
            "bracket", "pick", "cursor", "approach",
            "gripper", "gripper_pre", "frame",
        ):
            if scene.has_geometry(name):
                scene.remove_geometry(name)

        scene.add_geometry("bracket", self._mesh, self._mat_lit)

        sphere_r = max(self._diag * 0.018, 0.003)

        # Yellow = snapped pick point on the surface.
        pick = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_r)
        pick.translate(self._point)
        pick.paint_uniform_color([1.0, 0.85, 0.0])
        pick.compute_vertex_normals()
        scene.add_geometry("pick", pick, self._mat_lit)

        # Faded = raw cursor (where the sliders point, before snapping).
        if float(np.linalg.norm(self._cursor - self._point)) > 1e-4:
            cursor = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_r)
            cursor.translate(self._cursor)
            cursor.paint_uniform_color([1.0, 0.92, 0.45])
            cursor.compute_vertex_normals()
            scene.add_geometry("cursor", cursor, self._mat_cursor)

        # Pre-grasp back-off line: TCP -> pre-grasp, outward from the part.
        if backup_m > 1e-4:
            approach = self._make_approach_line(tcp, pregrasp_pos)
            scene.add_geometry("approach", approach, self._mat_line)

        # Solid gripper at the grasp pose; ghost gripper at the pre-grasp pose.
        gripper = build_gripper_mesh(self._width_mm / 1000.0)
        gripper.transform(T_grasp)
        scene.add_geometry("gripper", gripper, self._mat_lit)

        if backup_m > 1e-4:
            gripper_pre = build_gripper_mesh(self._width_mm / 1000.0)
            gripper_pre.transform(T_pregrasp)
            scene.add_geometry("gripper_pre", gripper_pre, self._mat_ghost)

        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=max(self._diag * 0.12, 0.02)
        )
        frame.transform(T_grasp)
        scene.add_geometry("frame", frame, self._mat_lit)

        self._update_info()

    def _make_approach_line(self, start, end):
        import open3d as o3d

        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(np.vstack([start, end]))
        ls.lines = o3d.utility.Vector2iVector(np.array([[0, 1]]))
        ls.colors = o3d.utility.Vector3dVector(np.array([[1.0, 0.4, 0.0]]))
        return ls

    def _update_info(self) -> None:
        rot, tcp, _pregrasp_pos, _outward, backup_m, depth_m = self._pose()
        quat = Rotation.from_matrix(rot).as_quat()
        finger = rot[:, 1]
        approach = rot[:, 2]
        self._info.text = (
            f"xyz_m: [{tcp[0]:.4f}, {tcp[1]:.4f}, {tcp[2]:.4f}]\n"
            f"quat_xyzw: [{quat[0]:.3f}, {quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f}]\n"
            f"pregrasp_offset_m: [0, 0, {-backup_m:.3f}]   depth: {depth_m * 1000:.0f} mm\n"
            f"approach (CAD): [{approach[0]:+.3f}, {approach[1]:+.3f}, {approach[2]:+.3f}]\n"
            f"fingers close along (CAD): "
            f"[{finger[0]:+.3f}, {finger[1]:+.3f}, {finger[2]:+.3f}]"
        )


def _rect(x, y, w, h):
    import open3d.visualization.gui as gui

    return gui.Rect(int(x), int(y), int(w), int(h))


def edit_grasp_pose(
    stl_path: Path,
    bracket: str,
    tag: str,
    grasp_config_path: Path,
    existing: Optional[dict] = None,
) -> Optional[dict]:
    """Launch the editor; return the saved entry dict, or ``None`` if cancelled."""
    editor = GraspEditor(stl_path, bracket, tag, grasp_config_path, existing=existing)
    return editor.run()
