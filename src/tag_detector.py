"""Stage 2: AprilTag (tag36h11) detection with sub-pixel corner localization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Set

import cv2
import numpy as np

try:
    from pupil_apriltags import Detector as PupilAprilTagDetector

    HAS_PUPIL_APRILTAGS = True
except ImportError:
    PupilAprilTagDetector = None  # type: ignore[assignment,misc]
    HAS_PUPIL_APRILTAGS = False


@dataclass(slots=True)
class TagDetection:
    """Detected AprilTag in undistorted image pixel coordinates."""

    tag_id: int
    center: np.ndarray          # shape (2,), float64: (u_c, v_c)
    corners: np.ndarray         # shape (4, 2), float64: sub-pixel corners
    decision_margin: float
    hamming: int


class AprilTagDetector:
    """Wrapper around pupil-apriltags (tag36h11) optimized for >= 30 FPS tracking."""

    def __init__(
        self,
        families: str = "tag36h11",
        nthreads: int = 4,
        quad_decimate: float = 2.0,
        quad_sigma: float = 0.0,
        refine_edges: int = 1,
        decode_sharpening: float = 0.25,
        min_decision_margin: float = 25.0,
        max_hamming: int = 0,
        target_tag_ids: Optional[Iterable[int]] = None,
        allow_opencv_fallback: bool = False,
    ) -> None:
        self.families = families
        self.min_decision_margin = float(min_decision_margin)
        self.max_hamming = int(max_hamming)
        self.target_tag_ids: Optional[Set[int]] = (
            {int(t) for t in target_tag_ids} if target_tag_ids else None
        )
        self._backend = "pupil_apriltags"
        self._detector = None
        self._aruco_detector = None

        if HAS_PUPIL_APRILTAGS and PupilAprilTagDetector is not None:
            self._detector = PupilAprilTagDetector(
                families=families,
                nthreads=int(nthreads),
                quad_decimate=float(quad_decimate),
                quad_sigma=float(quad_sigma),
                refine_edges=int(refine_edges),
                decode_sharpening=float(decode_sharpening),
            )
        elif allow_opencv_fallback and hasattr(cv2, "aruco"):
            self._backend = "opencv_aruco_fallback"
            aruco_dict = cv2.aruco.getPredefinedDictionary(
                cv2.aruco.DICT_APRILTAG_36h11
            )
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        else:
            raise ImportError(
                "pupil-apriltags is required for Stage 2 detection. "
                "Install it with: pip install pupil-apriltags"
            )

    @property
    def backend(self) -> str:
        """Return active detection backend name."""
        return self._backend

    def detect(self, gray_undistorted: np.ndarray) -> List[TagDetection]:
        """Detect AprilTags in an undistorted grayscale image."""
        if gray_undistorted.ndim != 2:
            raise ValueError("AprilTagDetector expects a 2D grayscale image.")

        results: List[TagDetection] = []

        if self._backend == "pupil_apriltags" and self._detector is not None:
            raw_detections = self._detector.detect(
                gray_undistorted,
                estimate_tag_pose=False,
                camera_params=None,
                tag_size=None,
            )
            for det in raw_detections:
                tag_id = int(det.tag_id)
                margin = float(det.decision_margin)
                hamming = int(det.hamming)

                if hamming > self.max_hamming or margin < self.min_decision_margin:
                    continue
                if self.target_tag_ids is not None and tag_id not in self.target_tag_ids:
                    continue

                results.append(
                    TagDetection(
                        tag_id=tag_id,
                        center=np.asarray(det.center, dtype=np.float64).reshape(2),
                        corners=np.asarray(det.corners, dtype=np.float64).reshape(4, 2),
                        decision_margin=margin,
                        hamming=hamming,
                    )
                )
        elif self._aruco_detector is not None:
            corners_list, ids, _ = self._aruco_detector.detectMarkers(gray_undistorted)
            if ids is not None:
                for raw_corners, raw_id in zip(corners_list, ids.ravel()):
                    tag_id = int(raw_id)
                    if (
                        self.target_tag_ids is not None
                        and tag_id not in self.target_tag_ids
                    ):
                        continue
                    # OpenCV ArUco returns corners in order [TL, TR, BR, BL].
                    # pupil-apriltags order is [TR, TL, BL, BR] (verified on an upright printed tag).
                    c = np.asarray(raw_corners, dtype=np.float64).reshape(4, 2)
                    corners_reordered = np.array([c[1], c[0], c[3], c[2]], dtype=np.float64)
                    center = corners_reordered.mean(axis=0)
                    results.append(
                        TagDetection(
                            tag_id=tag_id,
                            center=center,
                            corners=corners_reordered,
                            decision_margin=100.0,
                            hamming=0,
                        )
                    )

        return results
