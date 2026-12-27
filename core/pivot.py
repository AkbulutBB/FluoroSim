"""
core/pivot.py — Pivot calibration: find the K-wire tip in the probe frame.

Principle
---------
The tip rests in a small dimple and stays there while the handle is tilted.
For every pose (R, t) of the probe in a camera, the unknown tip then maps to
the same unknown point c in that camera:

    R · tip + t = c

This is linear in (tip, c) and is solved by least squares over all poses. Each
camera has its own c but shares the tip, so both cameras can contribute
without knowing where they are relative to each other or to the platform.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

# Acceptance limits. A calibration outside them is reported, not saved.
MIN_POSES_PER_CAMERA = 20     # cameras with fewer poses are left out
MIN_TILT_DEG         = 8.0    # see tilt_variation_deg()
MAX_RESIDUAL_MM      = 2.5    # RMS wander of the tip about the fixed point
MAX_TIP_STD_MM       = 0.5    # standard error on any tip coordinate
MAX_SIDEWAYS_MM      = 10.0   # offset from the CAD wire axis
_OUTLIER_FLOOR_MM    = 1.0    # never reject a pose that fits better than this


@dataclass
class PivotResult:
    tip: np.ndarray            # K-wire tip in the probe frame (mm)
    tip_std: np.ndarray        # standard error of each coordinate (mm)
    rms_mm: float              # RMS distance of the tip from the fixed point
    tilt_deg: float            # weakest rotation variation, see below
    n_used: int
    n_rejected: int
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def tilt_variation_deg(poses_by_camera: list[list[np.ndarray]]) -> float:
    """
    RMS angular variation of the probe about its least-varied direction.

    The tip coordinate along a probe axis can only be found if that axis has
    pointed in different directions. This is the variation of the worst axis,
    so tilting in a single plane gives a value near zero however large the tilt.
    """
    scatter, n = np.zeros((3, 3)), 0
    for poses in poses_by_camera:
        if not poses:
            continue
        R = np.stack([T[:3, :3] for T in poses])
        d = R - R.mean(axis=0)
        scatter += np.einsum("nki,nkj->ij", d, d)
        n += len(poses)
    if n == 0:
        return 0.0
    weakest = max(float(np.linalg.eigvalsh(scatter / n)[0]), 0.0)
    return float(np.degrees(np.arcsin(min(np.sqrt(weakest), 1.0))))


def _least_squares(poses_by_camera):
    """Return (tip, tip_std, residual length of every pose, per camera)."""
    n_cam = len(poses_by_camera)
    n_unknown = 3 + 3 * n_cam
    rows, rhs = [], []
    for c, poses in enumerate(poses_by_camera):
        for T in poses:
            A = np.zeros((3, n_unknown))
            A[:, :3] = T[:3, :3]
            A[:, 3 + 3 * c: 6 + 3 * c] = -np.eye(3)
            rows.append(A)
            rhs.append(-T[:3, 3])
    A, b = np.vstack(rows), np.concatenate(rhs)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = A @ x - b
    cov = np.linalg.pinv(A.T @ A) * float(r @ r) / max(len(b) - n_unknown, 1)
    lengths = np.linalg.norm(r.reshape(-1, 3), axis=1)
    splits = np.cumsum([len(p) for p in poses_by_camera])[:-1]
    return x[:3], np.sqrt(np.diag(cov)[:3]), np.split(lengths, splits)


def solve_pivot(
    poses_by_camera: list[list[np.ndarray]], nominal_tip: np.ndarray
) -> PivotResult:
    """
    Solve for the tip from 4×4 probe → camera transforms, one list per camera.

    Poses that miss the fixed point by far more than the rest (a slip out of
    the dimple, a blurred frame) are dropped and the fit is repeated.
    `nominal_tip` is the CAD tip and is only used as a plausibility check.
    """
    groups = [list(p) for p in poses_by_camera if len(p) >= MIN_POSES_PER_CAMERA]
    if not groups:
        nan = np.full(3, np.nan)
        return PivotResult(nan, nan, float("nan"), 0.0, 0, 0, [
            f"Too few poses: at least {MIN_POSES_PER_CAMERA} from one camera "
            f"are needed."])

    n_total = sum(len(g) for g in groups)
    for _ in range(10):
        tip, std, lengths = _least_squares(groups)
        limit = max(4.5 * float(np.median(np.concatenate(lengths))),
                    _OUTLIER_FLOOR_MM)
        kept = [[T for T, d in zip(g, ds) if d <= limit]
                for g, ds in zip(groups, lengths)]
        kept = [g for g in kept if g]
        if sum(map(len, kept)) == sum(map(len, groups)):
            break
        groups = kept
    tip, std, lengths = _least_squares(groups)

    n_used = sum(len(g) for g in groups)
    result = PivotResult(
        tip=tip, tip_std=std,
        rms_mm=float(np.sqrt(np.mean(np.concatenate(lengths) ** 2))),
        tilt_deg=tilt_variation_deg(groups),
        n_used=n_used, n_rejected=n_total - n_used,
    )

    if result.tilt_deg < MIN_TILT_DEG:
        result.problems.append(
            "Not enough tilt: tilt the handle left-right AND toward-away.")
    if n_used < 0.7 * n_total:
        result.problems.append(
            f"{result.n_rejected} of {n_total} poses disagree: the tip "
            f"probably moved.")
    if result.rms_mm > MAX_RESIDUAL_MM:
        result.problems.append(
            f"The tip wandered {result.rms_mm:.1f} mm (limit "
            f"{MAX_RESIDUAL_MM:.1f}): check the dimple and camera calibration.")
    if float(std.max()) > MAX_TIP_STD_MM:
        result.problems.append(
            f"Tip uncertainty is {std.max():.2f} mm (limit "
            f"{MAX_TIP_STD_MM:.1f}): collect more poses.")
    # The wire may legitimately be longer or shorter than the CAD value, so
    # only the sideways offset (X, Z) is checked.
    sideways = float(np.hypot(*(tip - np.asarray(nominal_tip))[[0, 2]]))
    if sideways > MAX_SIDEWAYS_MM:
        result.problems.append(
            f"The tip is {sideways:.0f} mm off the wire axis: check the wire, "
            f"the marker positions and the camera calibration.")
    return result


def save_tip(path: Path, result: PivotResult, nominal_tip: np.ndarray) -> None:
    """Write the measured tip where config.py reads it at start-up."""
    if not result.ok:
        raise ValueError("Refusing to save a rejected pivot calibration.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "rod_tip_in_probe": [round(float(v), 3) for v in result.tip],
        "nominal_tip":      [round(float(v), 3) for v in nominal_tip],
        "tip_std_mm":       [round(float(v), 3) for v in result.tip_std],
        "residual_rms_mm":  round(result.rms_mm, 3),
        "tilt_deg":         round(result.tilt_deg, 1),
        "poses_used":       result.n_used,
        "poses_rejected":   result.n_rejected,
        "calibrated_at":    datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
