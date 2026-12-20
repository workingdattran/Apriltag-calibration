"""Stage 4: Thales parallax correction, yaw extraction, and rear-axle kinematics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


@dataclass(slots=True)
class VehicleMeasurement:
    """Instantaneous kinematic measurement of a vehicle in World frame {W} (SI units)."""

    tag_id: int
    x_m: float                  # Rear-axle X position in meters
    y_m: float                  # Rear-axle Y position in meters
    yaw_rad: float              # Heading in [-pi, pi], +X_w = 0, CCW positive
    tag_center_cm: np.ndarray   # Parallax-corrected tag center (X_tag, Y_tag) in cm
    tag_corners_cm: np.ndarray  # Parallax-corrected tag corners (4, 2) in cm
    rear_axle_cm: np.ndarray    # Rear-axle position (X_rear, Y_rear) in cm


def wrap_angle_pi(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return float(math.atan2(math.sin(angle_rad), math.cos(angle_rad)))


class ParallaxKinematics:
    """Corrects elevated-tag perspective parallax and computes rear-axle pose in SI meters."""

    def __init__(
        self,
        nadir_xy_cm: Tuple[float, float],
        H_cam_cm: float,
        h_tag_cm: float,
        rear_axle_offset_cm: Tuple[float, float] = (0.0, 0.0),
        front_edge_indices: Sequence[int] = (2, 3),
        back_edge_indices: Sequence[int] = (0, 1),
        yaw_offset_rad: float = 0.0,
    ) -> None:
        if H_cam_cm <= 0.0:
            raise ValueError(f"H_cam_cm must be positive; got {H_cam_cm}")
        if h_tag_cm < 0.0 or h_tag_cm >= H_cam_cm:
            raise ValueError(
                f"h_tag_cm ({h_tag_cm}) must satisfy 0 <= h_tag_cm < H_cam_cm ({H_cam_cm})."
            )

        self.X_cam_cm = float(nadir_xy_cm[0])
        self.Y_cam_cm = float(nadir_xy_cm[1])
        self.H_cam_cm = float(H_cam_cm)
        self.h_tag_cm = float(h_tag_cm)
        self.alpha = 1.0 - (self.h_tag_cm / self.H_cam_cm)

        self.l_x_cm = float(rear_axle_offset_cm[0])
        self.l_y_cm = float(rear_axle_offset_cm[1])
        self.front_edge_indices = (int(front_edge_indices[0]), int(front_edge_indices[1]))
        self.back_edge_indices = (int(back_edge_indices[0]), int(back_edge_indices[1]))
        self.yaw_offset_rad = float(yaw_offset_rad)

    def correct_parallax(self, raw_floor_cm: np.ndarray) -> np.ndarray:
        """Apply Thales parallax correction to 2D floor-projected points (cm).

        Formula:
            alpha = 1.0 - (h_tag / H_cam)
            X_tag = X_cam + (X_raw - X_cam) * alpha
            Y_tag = Y_cam + (Y_raw - Y_cam) * alpha
        """
        pts = np.asarray(raw_floor_cm, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = pts.reshape(-1, 2)

        corrected = np.empty_like(pts_2d)
        corrected[:, 0] = self.X_cam_cm + (pts_2d[:, 0] - self.X_cam_cm) * self.alpha
        corrected[:, 1] = self.Y_cam_cm + (pts_2d[:, 1] - self.Y_cam_cm) * self.alpha

        return corrected[0] if single else corrected

    def compute_vehicle_pose(
        self,
        tag_id: int,
        raw_center_cm: np.ndarray,
        raw_corners_cm: np.ndarray,
    ) -> VehicleMeasurement:
        """Transform floor-projected tag center and corners into SI rear-axle pose."""
        tag_center_cm = self.correct_parallax(raw_center_cm)
        tag_corners_cm = self.correct_parallax(raw_corners_cm)

        # Compute front and back edge midpoints from parallax-corrected corners
        i0, i1 = self.front_edge_indices
        b0, b1 = self.back_edge_indices
        front_mid = 0.5 * (tag_corners_cm[i0] + tag_corners_cm[i1])
        back_mid = 0.5 * (tag_corners_cm[b0] + tag_corners_cm[b1])

        yaw_raw = float(
            np.arctan2(front_mid[1] - back_mid[1], front_mid[0] - back_mid[0])
        )
        yaw_rad = wrap_angle_pi(yaw_raw + self.yaw_offset_rad)

        # Transform from tag center to vehicle rear-axle kinematic center
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        x_rear_cm = float(
            tag_center_cm[0] + self.l_x_cm * cos_y - self.l_y_cm * sin_y
        )
        y_rear_cm = float(
            tag_center_cm[1] + self.l_x_cm * sin_y + self.l_y_cm * cos_y
        )

        # Convert cm -> SI meters
        return VehicleMeasurement(
            tag_id=int(tag_id),
            x_m=x_rear_cm * 0.01,
            y_m=y_rear_cm * 0.01,
            yaw_rad=yaw_rad,
            tag_center_cm=tag_center_cm,
            tag_corners_cm=tag_corners_cm,
            rear_axle_cm=np.array([x_rear_cm, y_rear_cm], dtype=np.float64),
        )
