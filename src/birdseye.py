"""Bird's-eye (top-down) rectified view of the arena floor.

Warps the undistorted camera image through the floor homography H so that
+X_w is image-right and +Y_w is image-up. Every straight line parallel to the
arena edges becomes exactly horizontal or vertical in the output image.
Optionally crops away the black (out-of-FOV) border automatically.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def _largest_valid_rect(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Greedy trim of image edges until the remaining axis-aligned rectangle has no invalid pixels.

    Returns (x0, y0, x1, y1) with exclusive x1, y1.
    """
    valid = mask > 0
    y0, y1 = 0, valid.shape[0]
    x0, x1 = 0, valid.shape[1]

    while y1 - y0 > 2 and x1 - x0 > 2:
        sub = valid[y0:y1, x0:x1]
        bad = {
            "top": float((~sub[0, :]).mean()),
            "bottom": float((~sub[-1, :]).mean()),
            "left": float((~sub[:, 0]).mean()),
            "right": float((~sub[:, -1]).mean()),
        }
        side, worst = max(bad.items(), key=lambda kv: kv[1])
        if worst <= 0.0:
            break
        if side == "top":
            y0 += 1
        elif side == "bottom":
            y1 -= 1
        elif side == "left":
            x0 += 1
        else:
            x1 -= 1
    return x0, y0, x1, y1


class BirdseyeRectifier:
    """Top-down rectifier mapping undistorted pixels -> metric floor image."""

    def __init__(
        self,
        H_pix_to_floor_cm: np.ndarray,
        undist_size: Tuple[int, int],
        x_range_cm: Tuple[float, float] = (-20.0, 506.0),
        y_range_cm: Tuple[float, float] = (-20.0, 323.0),
        px_per_cm: float = 2.0,
        crop_valid: bool = True,
    ) -> None:
        self.px_per_cm = float(px_per_cm)
        self.x_min, self.x_max = float(x_range_cm[0]), float(x_range_cm[1])
        self.y_min, self.y_max = float(y_range_cm[0]), float(y_range_cm[1])

        out_w = int(round((self.x_max - self.x_min) * self.px_per_cm))
        out_h = int(round((self.y_max - self.y_min) * self.px_per_cm))

        # A: floor cm -> output pixel, with +Y_w pointing UP in the image
        s = self.px_per_cm
        A = np.array(
            [
                [s, 0.0, -self.x_min * s],
                [0.0, -s, self.y_max * s],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.M_full = A @ np.asarray(H_pix_to_floor_cm, dtype=np.float64)
        self.full_size = (out_w, out_h)

        # Valid-pixel mask: which output pixels come from inside the camera image
        src_mask = np.full((undist_size[1], undist_size[0]), 255, dtype=np.uint8)
        mask = cv2.warpPerspective(
            src_mask, self.M_full, self.full_size, flags=cv2.INTER_NEAREST
        )

        if crop_valid and mask.any():
            x0, y0, x1, y1 = _largest_valid_rect(mask)
        else:
            x0, y0, x1, y1 = 0, 0, out_w, out_h

        # Fold the crop into the warp matrix so only one warpPerspective is needed per frame
        T = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
        self.M = T @ self.M_full
        self.size = (x1 - x0, y1 - y0)
        self.crop_offset_px = (x0, y0)

        # Visible floor extent in cm after cropping
        self.visible_x_cm = (self.x_min + x0 / s, self.x_min + x1 / s)
        self.visible_y_cm = (self.y_max - y1 / s, self.y_max - y0 / s)

    def warp(self, undistorted_img: np.ndarray) -> np.ndarray:
        """Warp an undistorted image (gray or BGR) into the top-down view."""
        return cv2.warpPerspective(
            undistorted_img, self.M, self.size, flags=cv2.INTER_LINEAR
        )

    def floor_to_view(self, pts_cm: np.ndarray) -> np.ndarray:
        """Convert floor coordinates (N, 2) in cm -> top-down view pixels (N, 2)."""
        pts = np.asarray(pts_cm, dtype=np.float64).reshape(-1, 2)
        u = (pts[:, 0] - self.x_min) * self.px_per_cm - self.crop_offset_px[0]
        v = (self.y_max - pts[:, 1]) * self.px_per_cm - self.crop_offset_px[1]
        return np.column_stack([u, v])

    def draw_metric_grid(
        self,
        view_bgr: np.ndarray,
        step_cm: float = 50.0,
        color: Tuple[int, int, int] = (0, 200, 0),
        label: bool = True,
        offset_xy_cm: Tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """Overlay a world-aligned metric grid (every step_cm) on the top-down view."""
        out = view_bgr if view_bgr.ndim == 3 else cv2.cvtColor(view_bgr, cv2.COLOR_GRAY2BGR)
        h, w = out.shape[:2]
        ox, oy = float(offset_xy_cm[0]), float(offset_xy_cm[1])
        x_start = np.ceil((self.visible_x_cm[0] - ox) / step_cm) * step_cm + ox
        y_start = np.ceil((self.visible_y_cm[0] - oy) / step_cm) * step_cm + oy

        x = x_start
        while x <= self.visible_x_cm[1]:
            u = int(round(self.floor_to_view(np.array([[x, 0.0]]))[0, 0]))
            cv2.line(out, (u, 0), (u, h - 1), color, 1)
            if label:
                cv2.putText(out, f"{x:.0f}", (u + 2, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            x += step_cm

        y = y_start
        while y <= self.visible_y_cm[1]:
            v = int(round(self.floor_to_view(np.array([[0.0, y]]))[0, 1]))
            cv2.line(out, (0, v), (w - 1, v), color, 1)
            if label:
                cv2.putText(out, f"{y:.0f}", (3, v - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            y += step_cm
        return out


def build_rectifier_from_config(
    H: np.ndarray,
    undist_size: Tuple[int, int],
    cfg: Optional[dict] = None,
) -> BirdseyeRectifier:
    """Construct a BirdseyeRectifier using the 'birdseye' config section (with defaults)."""
    cfg = cfg or {}
    return BirdseyeRectifier(
        H_pix_to_floor_cm=H,
        undist_size=undist_size,
        x_range_cm=tuple(cfg.get("x_range_cm", (-20.0, 506.0))),
        y_range_cm=tuple(cfg.get("y_range_cm", (-20.0, 323.0))),
        px_per_cm=float(cfg.get("px_per_cm", 2.0)),
        crop_valid=bool(cfg.get("crop_valid", True)),
    )
