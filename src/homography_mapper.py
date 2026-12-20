"""Stage 3: Planar homography mapping from undistorted pixels to arena floor (cm)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union

import cv2
import numpy as np

if TYPE_CHECKING:
    from src.preprocessor import ImagePreprocessor


class HomographyMapper:
    """Maps undistorted pixel coordinates (u, v) to floor-plane coordinates (X_raw, Y_raw) in cm.

    Supports calibration from any >= 4 known interior reference points inside the
    camera's field of view (does not require the 4 outer arena corners to be visible).
    """

    def __init__(self, H: np.ndarray) -> None:
        self.H = np.asarray(H, dtype=np.float64).reshape(3, 3)
        self.H_inv = np.linalg.inv(self.H)

    @classmethod
    def from_npz(cls, calib_path: Union[str, Path]) -> "HomographyMapper":
        """Load homography matrix H from calibration_data.npz."""
        data = np.load(str(calib_path))
        if "H" not in data:
            raise KeyError(f"Calibration file {calib_path} does not contain 'H'.")
        return cls(H=data["H"])

    @classmethod
    def from_calibration(
        cls,
        calib_data: Dict[str, np.ndarray],
        preprocessor: Optional["ImagePreprocessor"] = None,
        verbose: bool = True,
    ) -> "HomographyMapper":
        """Build H consistent with the CURRENT preprocessor (K, D, alpha).

        If raw-pixel reference points were saved by tools/calibrate_homography.py,
        H is recomputed for the current undistortion, so changing K, D or alpha
        never silently invalidates H. Otherwise the stored H is used as-is.
        """
        has_refs = "ref_pixels_raw" in calib_data and "ref_world_cm" in calib_data
        if preprocessor is not None and has_refs:
            raw_px = np.asarray(calib_data["ref_pixels_raw"], dtype=np.float64)
            world = np.asarray(calib_data["ref_world_cm"], dtype=np.float64)
            undist_px = preprocessor.undistort_points(raw_px)
            H, _ = cv2.findHomography(
                undist_px.astype(np.float32), world.astype(np.float32), 0
            )
            if H is not None:
                return cls(H=H)

        if "H" not in calib_data:
            raise KeyError("Calibration data does not contain 'H'. Run tools/calibrate_homography.py.")
        if verbose and preprocessor is not None and not has_refs:
            print(
                "[WARN] calibration_data.npz chưa có điểm tham chiếu gốc (ref_pixels_raw). "
                "Nếu đã đổi K, D hoặc undistort_alpha, hãy chạy lại tools/calibrate_homography.py."
            )
        return cls(H=calib_data["H"])

    @staticmethod
    def diagnose_points(
        pixel_points: np.ndarray,
        world_points_cm: np.ndarray,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Per-point residuals (least-squares fit on all points) and leave-one-out errors (cm).

        Leave-one-out errors are only returned when >= 5 points are available.
        """
        src = np.asarray(pixel_points, dtype=np.float32).reshape(-1, 2)
        dst = np.asarray(world_points_cm, dtype=np.float32).reshape(-1, 2)
        H_all, _ = cv2.findHomography(src, dst, 0)
        proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H_all).reshape(-1, 2)
        residuals = np.linalg.norm(proj - dst, axis=1)

        loo: Optional[np.ndarray] = None
        n = src.shape[0]
        if n >= 5:
            loo = np.zeros(n, dtype=np.float64)
            for i in range(n):
                idx = [j for j in range(n) if j != i]
                H_i, _ = cv2.findHomography(src[idx], dst[idx], 0)
                pred = cv2.perspectiveTransform(src[i : i + 1].reshape(-1, 1, 2), H_i).reshape(2)
                loo[i] = float(np.linalg.norm(pred - dst[i]))
        return residuals.astype(np.float64), loo

    @staticmethod
    def calibrate(
        pixel_points: np.ndarray,
        world_points_cm: np.ndarray,
        ransac_reproj_threshold: float = 3.0,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Compute homography H (pixel -> floor cm) via RANSAC from >= 4 points.

        Args:
            pixel_points: Array of shape (N, 2) undistorted image coordinates (u, v).
            world_points_cm: Array of shape (N, 2) known floor coordinates (X_w, Y_w) in cm.
            ransac_reproj_threshold: RANSAC inlier threshold in cm.

        Returns:
            (H, inlier_mask, rms_error_cm)
        """
        src = np.asarray(pixel_points, dtype=np.float32).reshape(-1, 2)
        dst = np.asarray(world_points_cm, dtype=np.float32).reshape(-1, 2)

        if src.shape[0] < 4 or src.shape != dst.shape:
            raise ValueError(
                f"Need at least 4 matching point pairs; got src={src.shape}, dst={dst.shape}."
            )

        H, mask = cv2.findHomography(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_reproj_threshold
        )
        if H is None:
            raise RuntimeError("cv2.findHomography failed to find a valid homography.")

        # Compute reprojection RMS error in cm across all provided correspondences
        projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
        errors = np.linalg.norm(projected - dst, axis=1)
        rms_error_cm = float(np.sqrt(np.mean(errors**2)))

        return H.astype(np.float64), mask, rms_error_cm

    def pixel_to_floor(self, points_px: np.ndarray) -> np.ndarray:
        """Transform pixel points (N, 2) -> floor plane (N, 2) in cm via cv2.perspectiveTransform."""
        pts = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
        mapped = cv2.perspectiveTransform(pts, self.H)
        return mapped.reshape(-1, 2).astype(np.float64)

    def pixel_point_to_floor(self, u: float, v: float) -> Tuple[float, float]:
        """Transform a single pixel (u, v) -> floor plane (X_raw, Y_raw) in cm."""
        pt = self.pixel_to_floor(np.array([[u, v]], dtype=np.float32))
        return (float(pt[0, 0]), float(pt[0, 1]))

    def floor_to_pixel(self, points_cm: np.ndarray) -> np.ndarray:
        """Transform floor plane points (N, 2) in cm -> undistorted pixel coordinates (N, 2)."""
        pts = np.asarray(points_cm, dtype=np.float32).reshape(-1, 1, 2)
        mapped = cv2.perspectiveTransform(pts, self.H_inv)
        return mapped.reshape(-1, 2).astype(np.float64)

    def compute_nadir_point(self, c_x: float, c_y: float) -> Tuple[float, float]:
        """Project camera principal point (c_x, c_y) through H to find floor Nadir (X_cam, Y_cam)."""
        return self.pixel_point_to_floor(c_x, c_y)
