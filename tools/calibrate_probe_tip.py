"""
tools/calibrate_probe_tip.py — Measure the K-wire tip by pivot calibration.

Why
---
The CAD tip assumes an exact exposed wire length and a perfectly straight wire.
This measures where the tip of the assembled probe really is and saves it to
data/probe_tip.json, which config.py loads at start-up.

How
---
1. Fix a block with a small dimple (about 1 mm deep) where both cameras see the
   flag. Do not use the platform hole: it stops the wire from tilting.
2. Rest the K-wire tip in the dimple and keep it there throughout. The tip must
   be pointed or rounded. Do not press: a bent rod gives a wrong tip.
3. Slowly tilt the handle about 20-30 degrees left-right and toward-away, with
   the markers facing the cameras. Poses are captured automatically whenever
   the probe is still, so pause briefly at each new angle.
4. Press ENTER to compute. A result that fails the checks is not saved, and you
   can carry on collecting. Q cancels.

Neither the cameras nor the block may move during the calibration. The ChArUco
board is not needed.

Usage
-----
From the launcher (step 5), or on its own:

    python tools/calibrate_probe_tip.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import config as cfg  # noqa: E402
from core.camera import CameraStream, load_intrinsics  # noqa: E402
from core.markers import ProbePose, ProbeTracker  # noqa: E402
from core.pivot import (  # noqa: E402
    MIN_TILT_DEG, PivotResult, save_tip, solve_pivot, tilt_variation_deg,
)

TARGET_POSES       = 40     # per camera; ENTER works earlier if the checks pass
MIN_MARKERS        = 4      # of 5, so that every pose is a well-supported one
NEW_POSE_DEG       = 3.0    # rotation from every kept pose to count as new
STILL_DEG          = 1.0    # largest change between frames to count as still
STILL_MM           = 2.0
MAX_ASPECT_ERROR   = 0.03   # webcam pixels are square, so fx and fy must agree
WINDOW             = "Probe tip calibration"


def _angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle of the rotation between two rotation matrices."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def intrinsics_warning(cam_mtx: np.ndarray, label: str) -> Optional[str]:
    """Describe an implausible focal length pair, or return None."""
    fx, fy = float(cam_mtx[0, 0]), float(cam_mtx[1, 1])
    if abs(fx / fy - 1.0) <= MAX_ASPECT_ERROR:
        return None
    return (f"{label}: fx={fx:.0f} and fy={fy:.0f} differ by "
            f"{abs(fx / fy - 1.0) * 100:.0f}%. Recalibrate this camera.")


class PoseCollector:
    """Keeps the still, clearly different probe poses of one camera."""

    def __init__(self):
        self.poses: list[np.ndarray] = []
        self._previous: Optional[ProbePose] = None

    def add(self, pose: Optional[ProbePose]) -> bool:
        """Offer the pose of a new frame. True if it was kept."""
        previous, self._previous = self._previous, pose
        if pose is None or previous is None:
            return False
        if (pose.n_markers < MIN_MARKERS
                or pose.rms_reproj > cfg.PROBE_RMS_WARN_PX):
            return False
        if (_angle_deg(previous.R, pose.R) > STILL_DEG
                or np.linalg.norm(pose.tvec - previous.tvec) > STILL_MM):
            return False
        if any(_angle_deg(T[:3, :3], pose.R) < NEW_POSE_DEG for T in self.poses):
            return False
        self.poses.append(pose.T_probe_cam)
        return True


class TipCalibrationSession:
    """
    Interactive pivot calibration in an OpenCV window.

    cameras : list of (label, device index, intrinsics path)
    run()   : returns the accepted PivotResult, or None if cancelled. An
              accepted tip is saved and is used by this process immediately.
    """

    def __init__(self, cameras: list[tuple[str, int, str]]):
        self._cameras = cameras

    def run(self) -> Optional[PivotResult]:
        tracker = ProbeTracker()
        views = []
        try:
            for label, device, path in self._cameras:
                intrinsics = load_intrinsics(path)
                if intrinsics is None:
                    print(f"{label}: no intrinsics at {path}.")
                    return None
                warning = intrinsics_warning(intrinsics[0], label)
                if warning:
                    print(f"WARNING  {warning}")
                stream = CameraStream(device, cfg.CAMERA_WIDTH,
                                      cfg.CAMERA_HEIGHT, cfg.CAMERA_FPS)
                views.append({"label": label, "stream": stream,
                              "mtx": intrinsics[0], "dist": intrinsics[1],
                              "warning": warning, "collector": PoseCollector(),
                              "frame": None, "panel": None})
                if not stream.start():
                    print(f"{label}: could not open device {device}.")
                    return None
            return self._loop(tracker, views)
        finally:
            for v in views:
                v["stream"].stop()
            cv2.destroyAllWindows()

    def _loop(self, tracker, views) -> Optional[PivotResult]:
        message = "Rest the tip in the dimple, then tilt slowly"
        while True:
            for v in views:
                frame = v["stream"].read()
                # The stream can hand out the same frame twice, which would
                # always look "still".
                if frame is None or (v["frame"] is not None
                                     and np.array_equal(frame, v["frame"])):
                    continue
                v["frame"] = frame
                pose = tracker.estimate(frame, v["mtx"], v["dist"])
                v["collector"].add(pose)
                v["panel"] = self._panel(tracker, v, pose)

            panels = [v["panel"] for v in views if v["panel"] is not None]
            if panels:
                cv2.imshow(WINDOW, self._compose(panels, views, message))

            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                return None
            if key in (13, 10):
                result = solve_pivot([v["collector"].poses for v in views],
                                     cfg.ROD_TIP_NOMINAL_IN_PROBE)
                if result.ok:
                    save_tip(cfg.PROBE_TIP_PATH, result,
                             cfg.ROD_TIP_NOMINAL_IN_PROBE)
                    cfg.ROD_TIP_IN_PROBE = result.tip.astype(np.float32)
                    cfg.PROBE_TIP_CALIBRATED = True
                    return result
                message = "Not saved. " + result.problems[0]
                for problem in result.problems:
                    print(f"Not saved: {problem}")

    @staticmethod
    def _panel(tracker, view, pose) -> np.ndarray:
        """Annotated half-size preview of one camera."""
        img = tracker.annotate(view["frame"], pose, view["mtx"], view["dist"])
        n = len(view["collector"].poses)
        cv2.putText(img, f"{view['label']}: {n}/{TARGET_POSES} poses", (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 60), 2)
        if view["warning"]:
            cv2.putText(img, view["warning"], (16, img.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 255), 2)
        return cv2.resize(img, (640, 640 * img.shape[0] // img.shape[1]),
                          interpolation=cv2.INTER_AREA)

    @staticmethod
    def _compose(panels, views, message) -> np.ndarray:
        """Camera panels side by side above a status strip."""
        height = min(p.shape[0] for p in panels)
        row = np.hstack([p[:height] for p in panels])
        strip = np.full((64, row.shape[1], 3), 30, np.uint8)
        tilt = tilt_variation_deg([v["collector"].poses for v in views])
        colour = (80, 220, 80) if tilt >= MIN_TILT_DEG else (0, 140, 255)
        cv2.putText(strip, f"Tilt variety {tilt:.0f}/{MIN_TILT_DEG:.0f} deg   "
                           f"ENTER = compute   Q = cancel", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
        cv2.putText(strip, message, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (230, 230, 230), 1, cv2.LINE_AA)
        return np.vstack([row, strip])


def _ask_device(label: str, default: int) -> int:
    """Device index from the keyboard; Enter accepts the default."""
    try:
        raw = input(f"OS device index for {label} [{default}]: ").strip()
        return int(raw) if raw else default
    except (EOFError, ValueError):
        return default


def main() -> int:
    # The intrinsics paths in config.py are relative to the project folder,
    # while Spyder runs a script from the script's own folder.
    os.chdir(REPO_ROOT)
    paths = (cfg.INTRINSICS_PATH_0, cfg.INTRINSICS_PATH_1)
    cameras = [(label, _ask_device(label, dev), path) for label, dev, path
               in zip(cfg.CAMERA_LABELS, cfg.CAMERA_IDS, paths)]

    result = TipCalibrationSession(cameras).run()
    if result is None:
        print("Cancelled. The tip position was not changed.")
        return 1
    shift = result.tip - cfg.ROD_TIP_NOMINAL_IN_PROBE
    print(f"Tip in probe frame : {np.round(result.tip, 2)} mm")
    print(f"Shift from CAD     : {np.round(shift, 2)} mm")
    print(f"Standard error     : {np.round(result.tip_std, 2)} mm")
    print(f"Residual RMS       : {result.rms_mm:.2f} mm over {result.n_used} "
          f"poses ({result.n_rejected} rejected)")
    print(f"Saved to {cfg.PROBE_TIP_PATH}")
    return 0


if __name__ == "__main__":
    # No sys.exit(): Spyder shows SystemExit as an exception (see
    # calibrate_probe_yaw.py). This script is meant to be F5-runnable.
    main()
