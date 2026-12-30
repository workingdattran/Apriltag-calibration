"""Stage 1: Grayscale conversion and precomputed LUT lens undistortion."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np


class ImagePreprocessor:
    """Fast Stage 1 preprocessor using precomputed cv2.remap() lookup tables.

    Computes optimal new camera matrix and fixed-point undistortion maps once
    during initialization. Never calls cv2.undistort() inside the real-time loop.
    """

    def __init__(
        self,
        K: np.ndarray,
        D: np.ndarray,
        image_size: Tuple[int, int],
        alpha: float = 0.0,
        clahe_enabled: bool = False,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid: Tuple[int, int] = (8, 8),
        anti_glare_enabled: bool = False,
        glare_threshold: int = 225,
        glare_target: int = 190,
    ) -> None:
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.D = np.asarray(D, dtype=np.float64).ravel()
        self.width, self.height = int(image_size[0]), int(image_size[1])
        self.alpha = float(alpha)
        self.anti_glare_enabled = bool(anti_glare_enabled)
        self.glare_threshold = int(np.clip(glare_threshold, 150, 250))
        self.glare_target = int(np.clip(glare_target, 120, self.glare_threshold))
        self._glare_lut = self._build_glare_lut(self.glare_threshold, self.glare_target) if self.anti_glare_enabled else None
        self._clahe = (
            cv2.createCLAHE(
                clipLimit=float(clahe_clip_limit),
                tileGridSize=(int(clahe_tile_grid[0]), int(clahe_tile_grid[1])),
            )
            if clahe_enabled
            else None
        )

        # Precompute optimal new camera matrix and remap LUTs once
        self.new_K, self.roi = cv2.getOptimalNewCameraMatrix(
            self.K,
            self.D,
            (self.width, self.height),
            self.alpha,
            (self.width, self.height),
        )
        self.map_x, self.map_y = cv2.initUndistortRectifyMap(
            self.K,
            self.D,
            None,
            self.new_K,
            (self.width, self.height),
            cv2.CV_16SC2,
        )

    @classmethod
    def from_npz(
        cls,
        calib_path: Union[str, Path],
        image_size: Tuple[int, int],
        alpha: float = 0.0,
    ) -> "ImagePreprocessor":
        """Load camera intrinsics K and D from a calibration .npz file."""
        data = np.load(str(calib_path))
        if "K" not in data or "D" not in data:
            raise KeyError(
                f"Calibration file {calib_path} must contain 'K' and 'D' arrays."
            )
        return cls(K=data["K"], D=data["D"], image_size=image_size, alpha=alpha)

    @property
    def principal_point(self) -> Tuple[float, float]:
        """Return principal point (c_x, c_y) of the undistorted image."""
        return (float(self.new_K[0, 2]), float(self.new_K[1, 2]))

    def undistort_points(self, raw_px: np.ndarray) -> np.ndarray:
        """Map raw (distorted) pixel coordinates (N, 2) -> undistorted pixel coordinates (N, 2)."""
        pts = np.asarray(raw_px, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.undistortPoints(pts, self.K, self.D, P=self.new_K)
        return out.reshape(-1, 2)

    def distort_points(self, undist_px: np.ndarray) -> np.ndarray:
        """Map undistorted pixel coordinates (N, 2) -> raw (distorted) pixel coordinates (N, 2)."""
        pts = np.asarray(undist_px, dtype=np.float64).reshape(-1, 2)
        ones = np.ones((pts.shape[0], 1), dtype=np.float64)
        norm = (np.linalg.inv(self.new_K) @ np.hstack([pts, ones]).T).T
        obj = np.hstack([norm[:, :2], np.ones((pts.shape[0], 1))]).reshape(-1, 1, 3)
        zero = np.zeros(3, dtype=np.float64)
        raw, _ = cv2.projectPoints(obj, zero, zero, self.K, self.D)
        return raw.reshape(-1, 2)

    @staticmethod
    def _build_glare_lut(threshold: int, target: int) -> np.ndarray:
        """Build 256-entry soft-knee highlight compression LUT to suppress specular floor glare."""
        x = np.arange(256, dtype=np.float64)
        lut = x.copy()
        # Keep dark & mid-tones (0..target) untouched; softly compress highlights above target
        hi = x > target
        span = max(255.0 - target, 1.0)
        t = (x[hi] - target) / span
        # Smoothly compress [target..255] into [target..target + 18] so glare bars don't blow out local contrast
        compressed = target + 18.0 * (1.0 - np.exp(-2.5 * t))
        # Extra gentle roll-off for fully saturated glare >= threshold
        sat = x > threshold
        lut[hi] = compressed
        lut[sat] = np.minimum(lut[sat], target + 16.0)
        return np.clip(np.round(lut), 0, 255).astype(np.uint8)

    def process_glare_fallback(self, gray_undist: np.ndarray) -> np.ndarray:
        """Aggressive local illumination normalization (Retinex-lite) used only when primary pass misses tag."""
        bg = cv2.GaussianBlur(gray_undist, (51, 51), 0)
        norm = cv2.divide(gray_undist, np.maximum(bg, 1), scale=175.0)
        if self._clahe is not None:
            return self._clahe.apply(norm)
        return norm

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Convert BGR frame to Grayscale, undistort via precomputed LUT remap, and apply anti-glare + CLAHE."""
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        undist = cv2.remap(
            gray,
            self.map_x,
            self.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        if self._glare_lut is not None:
            undist = cv2.LUT(undist, self._glare_lut)
        if self._clahe is not None:
            return self._clahe.apply(undist)
        return undist
