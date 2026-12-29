"""
tools/test_probe_flag.py — Synthetic test of flag tracking and tip calibration.

No cameras and no gVXR needed. Images of the ChArUco board and the probe flag
are rendered from known poses and passed through the real BoardTracker,
ProbeTracker, NavigationEngine and pivot solver, and the answers are compared
with the known truth.

The images are ideal: sharp, flat and evenly lit, with mild blur and noise, and
the camera model is exact. The errors are therefore a best case and do not
replace a check on the real rig.

Usage
-----
    python tools/test_probe_flag.py

Prints one line per check and "ALL TESTS PASSED" at the end (~10 s).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as cfg  # noqa: E402
from core.camera import make_charuco_board  # noqa: E402
from core.markers import (  # noqa: E402
    BoardTracker, ProbeTracker, invert_transform, make_transform, transform_point,
)
from core.navigation import (  # noqa: E402
    FusedPose, NavigationEngine, check_reference_hole,
)
from core.pivot import solve_pivot  # noqa: E402

# Project targets (see the README error budget)
MAX_TIP_MM  = 5.0
MAX_AXIS_DEG = 5.0

# A typical 1280 x 720 webcam with a 70 degree horizontal field of view
K    = np.array([[914.0, 0.0, 640.0], [0.0, 914.0, 360.0], [0.0, 0.0, 1.0]])
DIST = np.zeros(5)
W, H = 1280, 720

TEX   = 8     # texture resolution, px per mm
SS    = 3     # supersampling of the rendered image
FLAG_HALF_MM = 65.5

_results: list[bool] = []


def check(name: str, ok: bool, detail: str) -> None:
    _results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<44} {detail}")


# ── Synthetic scene ──────────────────────────────────────────────────────────

def rot(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    """Rotation about X, then Y, then Z (degrees, fixed axes)."""
    Rx, Ry, Rz = (cv2.Rodrigues(np.radians(np.eye(3)[i] * a))[0]
                  for i, a in enumerate((x, y, z)))
    return Rz @ Ry @ Rx


FACING = np.diag([1.0, -1.0, -1.0])   # flag upright, markers toward the camera


def flag_texture(hidden: tuple = ()) -> np.ndarray:
    """Front view of the flag, +Y up. Hidden markers are left blank."""
    size = int(2 * FLAG_HALF_MM * TEX)
    tex = np.full((size, size), 255, np.uint8)
    n = int(cfg.PROBE_MARKER_MM * TEX)
    for mid, pts in cfg.PROBE_MARKER_OBJ_PTS.items():
        if mid in hidden:
            continue
        x0 = int(round((pts[0, 0] + FLAG_HALF_MM) * TEX))
        y0 = int(round((FLAG_HALF_MM - pts[0, 1]) * TEX))
        tex[y0:y0 + n, x0:x0 + n] = cv2.aruco.generateImageMarker(
            cfg.ARUCO_PROBE_DICT, mid, n)
    return tex


def draw_plane(canvas, tex, origin_mm, y_sign, T) -> None:
    """Paste a flat texture, whose pixel (0,0) is at origin_mm, at pose T."""
    M = np.array([[1 / TEX, 0, origin_mm[0]],
                  [0, y_sign / TEX, origin_mm[1]],
                  [0, 0, 1.0]])
    S = np.array([[SS, 0, (SS - 1) / 2], [0, SS, (SS - 1) / 2], [0, 0, 1.0]])
    Hm = S @ K @ np.column_stack([T[:3, 0], T[:3, 1], T[:3, 3]]) @ M
    # Texture pixel centres sit half a pixel inside the printed edge.
    Hm = Hm @ np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    size = (canvas.shape[1], canvas.shape[0])
    img  = cv2.warpPerspective(tex, Hm, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full_like(tex, 255), Hm, size,
                               flags=cv2.INTER_NEAREST)
    canvas[mask > 0] = img[mask > 0]


def render(rng, T_probe=None, T_board=None, hidden=()) -> np.ndarray:
    """Camera image of the board and the flag, with mild blur and noise."""
    big = np.full((H * SS, W * SS), 150, np.uint8)
    if T_board is not None:
        w, h = (cfg.CHARUCO_COLS * cfg.CHARUCO_SQUARE_MM,
                cfg.CHARUCO_ROWS * cfg.CHARUCO_SQUARE_MM)
        tex = make_charuco_board().generateImage((int(w * TEX), int(h * TEX)))
        draw_plane(big, tex, (0.0, 0.0), +1, T_board)
    if T_probe is not None:
        draw_plane(big, flag_texture(hidden), (-FLAG_HALF_MM, FLAG_HALF_MM),
                   -1, T_probe)
    img = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), 0.7).astype(np.float32)
    img += rng.normal(0.0, 3.0, img.shape).astype(np.float32)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def axis_error_deg(tip, base, tip_true, base_true) -> float:
    a = (tip - base) / np.linalg.norm(tip - base)
    b = (tip_true - base_true) / np.linalg.norm(tip_true - base_true)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


# ── Tests ────────────────────────────────────────────────────────────────────

def test_single_camera(rng) -> None:
    print("\nFlag pose, one camera, rendered images at 450 mm")
    tracker = ProbeTracker()
    cases = [("all visible, tilted 30 deg",      (0, 30, 0),   (),           5),
             ("all visible, tilted 45 deg",      (0, -45, 0),  (),           5),
             ("all visible, rolled 60 deg",      (20, 20, 60), (),           5),
             ("one corner hidden, 30 deg",       (0, 30, 0),   (10,),        4),
             ("two corners hidden, 30 deg",      (0, 30, 0),   (10, 13),     3)]
    for name, angles, hidden, n_expected in cases:
        T = make_transform(FACING @ rot(*angles), [0.0, 0.0, 450.0])
        tips, axes, counts = [], [], []
        for _ in range(5):
            pose = tracker.estimate(render(rng, T, hidden=hidden), K, DIST)
            if pose is None:
                counts.append(0)
                continue
            counts.append(pose.n_markers)
            tip_true  = transform_point(T, cfg.ROD_TIP_IN_PROBE)
            base_true = transform_point(T, cfg.ROD_BASE_IN_PROBE)
            tips.append(np.linalg.norm(pose.tip_cam - tip_true))
            axes.append(axis_error_deg(pose.tip_cam, pose.base_cam,
                                       tip_true, base_true))
        ok = (set(counts) == {n_expected}
              and max(tips) < MAX_TIP_MM and max(axes) < MAX_AXIS_DEG)
        check(name, ok, f"markers {min(counts)}, worst tip "
                        f"{max(tips, default=np.nan):.2f} mm, axis "
                        f"{max(axes, default=np.nan):.2f} deg")

    T = make_transform(FACING @ rot(0, 30, 0), [0.0, 0.0, 450.0])
    pose = tracker.estimate(render(rng, T, hidden=(10, 11, 12, 13)), K, DIST)
    check("single marker is refused", pose is None, "")


def test_full_chain(rng) -> None:
    print("\nBoard + flag, two cameras 45 deg apart, tip in the render frame")
    board, probe = BoardTracker(), ProbeTracker()
    # The camera looks straight at the board centre; the flag is above it.
    centre = np.array([63.0, 36.0, 0.0])
    T_board_a = make_transform(np.eye(3), np.array([0.0, 75.0, 450.0]) - centre)
    pivot = np.array([0.0, 0.0, 450.0])
    turn = make_transform(rot(0, 45, 0), pivot - rot(0, 45, 0) @ pivot)

    tips, axes, n_two = [], [], 0
    for _ in range(12):
        R = FACING @ rot(rng.uniform(-15, 15), 22.5 + rng.uniform(-10, 10),
                         rng.uniform(-15, 15))
        T_probe_a = make_transform(R, [rng.uniform(-20, 20), -75.0, 430.0])
        nav = NavigationEngine(cfg.BOARD_TO_SPINE)
        seen = []
        for view in (np.eye(4), turn):
            img = render(rng, view @ T_probe_a, view @ T_board_a)
            seen += [board.estimate(img, K, DIST), probe.estimate(img, K, DIST)]
        fused = nav.fuse(*seen)
        n_two += fused.n_cameras == 2
        T = cfg.BOARD_TO_SPINE @ invert_transform(T_board_a) @ T_probe_a
        tip_true  = transform_point(T, cfg.ROD_TIP_IN_PROBE)
        base_true = transform_point(T, cfg.ROD_BASE_IN_PROBE)
        tips.append(np.linalg.norm(fused.tip_world - tip_true))
        axes.append(axis_error_deg(fused.tip_world, fused.base_world,
                                   tip_true, base_true))
    check("both cameras see board and flag", n_two == 12, f"{n_two}/12 poses")
    check(f"tip error < {MAX_TIP_MM:.0f} mm", max(tips) < MAX_TIP_MM,
          f"median {np.median(tips):.2f}, worst {max(tips):.2f} mm")
    check(f"trajectory error < {MAX_AXIS_DEG:.0f} deg", max(axes) < MAX_AXIS_DEG,
          f"median {np.median(axes):.2f}, worst {max(axes):.2f} deg")


def test_reference_hole(rng) -> None:
    print("\nReference hole (\"I'm there\"), rod axis along the hole")
    to_board = invert_transform(cfg.BOARD_TO_WORLD)
    end = transform_point(to_board, cfg.REFERENCE_HOLE_END_MM)
    top = transform_point(to_board, cfg.REFERENCE_HOLE_TOP_MM)
    into = (end - top) / np.linalg.norm(end - top)
    check("hole end on the board", np.allclose(end, (61.0, 34.1, 15.0)),
          f"{np.round(end, 2)}, direction {np.round(into, 2)}")

    # Exact poses, so the expected numbers are known.
    def exact(offset_mm=(0, 0, 0), tilt_deg=0.0):
        tip = np.array(cfg.REFERENCE_HOLE_END_MM) + offset_mm
        a = np.radians(tilt_deg)
        base = tip + 100.0 * np.array([np.sin(a), 0.0, np.cos(a)])
        return check_reference_hole(FusedPose(
            transform_point(cfg.WORLD_TO_SPINE, tip),
            transform_point(cfg.WORLD_TO_SPINE, base), 2, 0.0, True),
            cfg.WORLD_TO_SPINE)

    c = exact()
    check("seated exactly", c.ok and c.tip_mm < 1e-6 and c.axis_deg < 1e-3, "")
    c = exact((3.0, 0.0, 4.5))
    check("4.5 mm short and 3 mm sideways is refused",
          not c.ok and np.allclose((c.side_mm, c.depth_mm), (3.0, -4.5)),
          f"sideways {c.side_mm:.1f}, depth {c.depth_mm:+.1f} mm")
    c = exact(tilt_deg=6.0)
    check("6 deg tilt is refused", not c.ok and abs(c.axis_deg - 6) < 1e-6,
          f"angle {c.axis_deg:.1f} deg")

    # Rendered images of the seated probe, both cameras. The hole fixes the
    # flag 66-197 mm above the board edge, so the view is centred between them.
    board, probe = BoardTracker(), ProbeTracker()
    T_board_a = make_transform(np.eye(3), [-63.0, 62.0, 450.0])
    pivot = np.array([0.0, 0.0, 450.0])
    turn = make_transform(rot(0, 45, 0), pivot - rot(0, 45, 0) @ pivot)
    for name, lift_mm, expected in (("fully in", 0.0, True),
                                    ("pulled out by 15 mm", 15.0, False)):
        checks, n_two = [], 0
        for _ in range(6):
            R = FACING @ rot(0, 22.5 + rng.uniform(-10, 10), 0)
            tip = end - lift_mm * into
            T_probe = make_transform(R, tip - R @ cfg.ROD_TIP_IN_PROBE)
            nav = NavigationEngine(cfg.BOARD_TO_SPINE)
            seen = []
            for view in (np.eye(4), turn):
                img = render(rng, view @ T_board_a @ T_probe, view @ T_board_a)
                seen += [board.estimate(img, K, DIST), probe.estimate(img, K, DIST)]
            fused = nav.fuse(*seen)
            n_two += fused.n_cameras == 2
            checks.append(check_reference_hole(fused, cfg.WORLD_TO_SPINE))
        check(f"rendered, {name}",
              n_two == 6 and all(c.ok == expected for c in checks),
              f"tip {min(c.tip_mm for c in checks):.1f}-"
              f"{max(c.tip_mm for c in checks):.1f} mm, angle up to "
              f"{max(c.axis_deg for c in checks):.1f} deg")


def pivot_poses(rng, tip, n, tilt=(25.0, 25.0), noise_px=0.3, slip_mm=0.0):
    """Probe poses estimated by two cameras while the tip stays in a dimple."""
    obj = np.concatenate(list(cfg.PROBE_MARKER_OBJ_PTS.values())).astype(float)
    dimple = np.array([0.0, 120.0, 450.0])
    cameras = ([], [])
    for _ in range(n):
        tilted = rot(rng.uniform(-tilt[0], tilt[0]), 0.0,
                     rng.uniform(-tilt[1], tilt[1]))
        point = dimple + rng.normal(0.0, 1.0, 3) * slip_mm
        for yaw, poses in zip((-22.5, 22.5), cameras):
            R = FACING @ rot(0, yaw, 0) @ tilted
            t = point - R @ tip
            img = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K, DIST)[0]
            img = img.reshape(-1, 2) + rng.normal(0.0, noise_px, (len(obj), 2))
            rvec, tvec, _ = ProbeTracker._solve_planar(obj, img, K, DIST)
            poses.append(make_transform(cv2.Rodrigues(rvec)[0], tvec))
    return list(cameras)


def test_pivot(rng) -> None:
    print("\nPivot calibration, tip displaced from CAD by (2, 6, -1.5) mm")
    nominal = cfg.ROD_TIP_NOMINAL_IN_PROBE.astype(float)
    tip = nominal + [2.0, 6.0, -1.5]

    errors, all_ok = [], True
    for _ in range(20):
        res = solve_pivot(pivot_poses(rng, tip, 40), nominal)
        all_ok &= res.ok
        errors.append(np.linalg.norm(res.tip - tip))
    check("tip recovered, 40 poses per camera", all_ok and max(errors) < 1.0,
          f"median {np.median(errors):.2f}, worst {max(errors):.2f} mm of 20 runs")

    cams = pivot_poses(rng, tip, 40)
    for poses in cams:
        for T in poses[:4]:
            T[:3, 3] += rng.choice([-1, 1], 3) * 10.0
    res = solve_pivot(cams, nominal)
    err = np.linalg.norm(res.tip - tip)
    check("4 of 40 bad poses per camera rejected",
          res.ok and res.n_rejected >= 8 and err < 1.0,
          f"rejected {res.n_rejected}, error {err:.2f} mm")

    refused = {
        "tilt in one plane only is refused":
            pivot_poses(rng, tip, 40, tilt=(25.0, 0.5)),
        "too little tilt is refused":
            pivot_poses(rng, tip, 40, tilt=(6.0, 6.0)),
        "too few poses are refused":
            pivot_poses(rng, tip, 10),
        "tip sliding by 5 mm is refused":
            pivot_poses(rng, tip, 40, slip_mm=5.0),
    }
    for name, cams in refused.items():
        res = solve_pivot(cams, nominal)
        check(name, not res.ok, res.problems[0] if res.problems else
              f"accepted, error {np.linalg.norm(res.tip - tip):.2f} mm")


def main() -> int:
    print("=" * 72)
    print("FluoroSim: probe flag tracking test (synthetic, no hardware)")
    print("=" * 72)
    rng = np.random.default_rng(0)
    test_single_camera(rng)
    test_full_chain(rng)
    test_reference_hole(rng)
    test_pivot(rng)
    n_bad = _results.count(False)
    print("\n" + ("ALL TESTS PASSED" if n_bad == 0
                  else f"{n_bad} of {len(_results)} CHECKS FAILED"))
    return 1 if n_bad else 0


if __name__ == "__main__":
    # sys.exit() only on failure: Spyder shows SystemExit as an exception.
    if main():
        sys.exit(1)
