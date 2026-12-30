"""Threaded video capture with high-resolution timestamping and mock simulation."""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, Union

import cv2
import numpy as np


@dataclass(slots=True)
class FramePacket:
    """Container for a captured camera frame and its capture timestamp."""

    frame: np.ndarray
    timestamp_s: float
    frame_id: int
    ground_truth: Optional[dict[str, float]] = None


class CameraHandler:
    """Threaded OpenCV video capture minimizing buffer latency for real-time NMPC."""

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 60,
        fourcc: Optional[str] = "MJPG",
        auto_exposure: Optional[float] = 1.0,
        exposure: Optional[float] = -6.0,
        gain: Optional[float] = None,
        buffer_size: int = 1,
        loop_video: bool = True,
    ) -> None:
        self.source = source
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.fourcc = fourcc
        self.auto_exposure = auto_exposure
        self.exposure = exposure
        self.gain = gain
        self.buffer_size = int(buffer_size)
        self.loop_video = loop_video

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._new_frame_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_packet: Optional[FramePacket] = None
        self._frame_count = 0
        self._is_file_source = isinstance(source, str) and not source.startswith(
            ("rtsp://", "http://", "https://")
        )

    def start(self) -> None:
        """Open video source, configure hardware parameters, and start capture thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        if not self._is_file_source and isinstance(self.source, int) and sys.platform == "win32":
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                self._cap.release()
                self._cap = cv2.VideoCapture(self.source)
        else:
            self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source!r}")

        if not self._is_file_source:
            if self.fourcc and len(self.fourcc) == 4:
                self._cap.set(
                    cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc)
                )
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)

            if self.auto_exposure is not None:
                self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, float(self.auto_exposure))
            if self.exposure is not None:
                self._cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
            if self.gain is not None:
                self._cap.set(cv2.CAP_PROP_GAIN, float(self.gain))

            try:
                backend_name = self._cap.getBackendName()
            except Exception:
                backend_name = "unknown"
            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
            actual_exp = self._cap.get(cv2.CAP_PROP_EXPOSURE)
            print(
                f"[CAM] Backend={backend_name} | {actual_w}x{actual_h} @ {actual_fps:.1f} FPS | "
                f"exp={actual_exp}"
            )

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop, name="CameraCaptureThread", daemon=True
        )
        self._thread.start()

    def _capture_loop(self) -> None:
        """Continuously grab the newest frame and stamp with time.perf_counter()."""
        assert self._cap is not None
        file_period = 1.0 / max(self.fps, 1) if self._is_file_source else 0.0

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            ret, frame = self._cap.read()
            t_k = time.perf_counter()

            if not ret or frame is None:
                if self._is_file_source and self.loop_video:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.002)
                continue

            self._frame_count += 1
            packet = FramePacket(
                frame=frame,
                timestamp_s=t_k,
                frame_id=self._frame_count,
            )
            with self._lock:
                self._latest_packet = packet
            self._new_frame_event.set()

            if file_period > 0.0:
                elapsed = time.perf_counter() - loop_start
                remaining = file_period - elapsed
                if remaining > 0.0:
                    time.sleep(remaining)

    def get_latest_frame(self, timeout_s: float = 0.1) -> Optional[FramePacket]:
        """Return the most recent captured frame packet, waiting up to timeout_s."""
        if not self._new_frame_event.wait(timeout=timeout_s):
            return None
        self._new_frame_event.clear()
        with self._lock:
            return self._latest_packet

    @property
    def frame_size(self) -> tuple[int, int]:
        """Return actual capture resolution (width, height)."""
        if self._cap is not None and self._cap.isOpened():
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if w > 0 and h > 0:
                return (w, h)
        return (self.width, self.height)

    def stop(self) -> None:
        """Stop the capture thread and release the OpenCV capture device."""
        self._stop_event.set()
        self._new_frame_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraHandler":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


class MockCameraHandler:
    """Synthetic overhead camera generator rendering a moving AprilTag (tag36h11).

    Generates realistic 1280x720 BGR frames of a vehicle moving along a smooth
    elliptical trajectory inside the 486.0 cm x 303.0 cm arena, including periodic
    short occlusions to validate Kalman Filter prediction and occlusion handling.
    """

    def __init__(
        self,
        H_pix_to_floor: np.ndarray,
        nadir_cm: tuple[float, float],
        H_cam_cm: float = 320.0,
        h_tag_cm: float = 18.5,
        rear_axle_offset_cm: tuple[float, float] = (-12.0, 0.0),
        width: int = 1280,
        height: int = 720,
        fps: int = 40,
        tag_id: int = 0,
        tag_size_cm: float = 22.0,
        enable_occlusion_test: bool = True,
    ) -> None:
        self.H_floor_to_pix = np.linalg.inv(H_pix_to_floor.astype(np.float64))
        self.X_cam_cm, self.Y_cam_cm = float(nadir_cm[0]), float(nadir_cm[1])
        self.H_cam_cm = float(H_cam_cm)
        self.h_tag_cm = float(h_tag_cm)
        self.alpha = 1.0 - (self.h_tag_cm / self.H_cam_cm)
        self.l_x_cm, self.l_y_cm = float(rear_axle_offset_cm[0]), float(
            rear_axle_offset_cm[1]
        )
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.tag_id = int(tag_id)
        self.tag_size_cm = float(tag_size_cm)
        self.enable_occlusion_test = enable_occlusion_test

        self._frame_count = 0
        self._start_time = 0.0
        self._next_frame_time = 0.0
        self._running = False
        self._tag_texture = self._build_apriltag_texture(self.tag_id, size_px=200)

    @staticmethod
    def _build_apriltag_texture(tag_id: int, size_px: int = 200) -> np.ndarray:
        """Render a valid tag36h11 AprilTag image with a crisp white quiet zone."""
        border_px = max(16, size_px // 8)
        inner_px = size_px - 2 * border_px
        marker_gray = np.full((size_px, size_px), 245, dtype=np.uint8)

        if hasattr(cv2, "aruco") and hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
            aruco_dict = cv2.aruco.getPredefinedDictionary(
                cv2.aruco.DICT_APRILTAG_36h11
            )
            tag_img = cv2.aruco.generateImageMarker(aruco_dict, tag_id, inner_px)
            marker_gray[
                border_px : border_px + inner_px, border_px : border_px + inner_px
            ] = tag_img
        else:
            # Deterministic high-contrast fallback square
            marker_gray[
                border_px : border_px + inner_px, border_px : border_px + inner_px
            ] = 20

        return cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)

    def start(self) -> None:
        self._running = True
        self._frame_count = 0
        self._start_time = time.perf_counter()
        self._next_frame_time = self._start_time

    def stop(self) -> None:
        self._running = False

    @property
    def frame_size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def _compute_ground_truth(self, elapsed_s: float) -> dict[str, float]:
        """Smooth elliptical trajectory inside the 486 cm x 303 cm arena."""
        cx_cm, cy_cm = 243.0, 151.5
        rx_cm, ry_cm = 140.0, 80.0
        w_traj = 0.9  # rad/s

        theta = w_traj * elapsed_s
        x_rear_cm = cx_cm + rx_cm * math.cos(theta)
        y_rear_cm = cy_cm + ry_cm * math.sin(theta)
        vx_cm = -rx_cm * w_traj * math.sin(theta)
        vy_cm = ry_cm * w_traj * math.cos(theta)
        ax_cm = -rx_cm * (w_traj**2) * math.cos(theta)
        ay_cm = -ry_cm * (w_traj**2) * math.sin(theta)

        yaw_rad = math.atan2(vy_cm, vx_cm)
        speed_cm_s = math.hypot(vx_cm, vy_cm)
        omega_radps = (vx_cm * ay_cm - vy_cm * ax_cm) / max(vx_cm**2 + vy_cm**2, 1e-6)

        # Invert rear-axle offset to get tag center at height h_tag
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        x_tag_cm = x_rear_cm - (self.l_x_cm * cos_y - self.l_y_cm * sin_y)
        y_tag_cm = y_rear_cm - (self.l_x_cm * sin_y + self.l_y_cm * cos_y)

        return {
            "x_m": x_rear_cm * 0.01,
            "y_m": y_rear_cm * 0.01,
            "yaw_rad": yaw_rad,
            "v_mps": speed_cm_s * 0.01,
            "omega_radps": omega_radps,
            "x_tag_cm": x_tag_cm,
            "y_tag_cm": y_tag_cm,
        }

    def get_latest_frame(self, timeout_s: float = 0.1) -> Optional[FramePacket]:
        """Generate the next synthetic frame paced at target FPS."""
        if not self._running:
            return None

        period = 1.0 / max(self.fps, 1)
        now = time.perf_counter()
        if now < self._next_frame_time:
            sleep_s = min(self._next_frame_time - now, timeout_s)
            if sleep_s > 0:
                time.sleep(sleep_s)
        t_k = time.perf_counter()
        self._next_frame_time = max(self._next_frame_time + period, t_k)

        elapsed_s = t_k - self._start_time
        self._frame_count += 1
        gt = self._compute_ground_truth(elapsed_s)

        # Neutral light-gray arena floor background
        frame = np.full((self.height, self.width, 3), 185, dtype=np.uint8)

        # Simulate brief occlusion (0.10 s) at t in [1.0, 1.1] to test KF prediction
        occluded = self.enable_occlusion_test and (1.0 <= (elapsed_s % 3.0) <= 1.10)

        if not occluded:
            half = self.tag_size_cm * 0.5
            # Tag local corners matching [back-left, back-right, front-right, front-left]
            # in vehicle body frame (+x forward, +y left)
            local_corners_cm = np.array(
                [
                    [-half, +half],  # corner 0 (back)
                    [-half, -half],  # corner 1 (back)
                    [+half, -half],  # corner 2 (front)
                    [+half, +half],  # corner 3 (front)
                ],
                dtype=np.float64,
            )
            cos_y, sin_y = math.cos(gt["yaw_rad"]), math.sin(gt["yaw_rad"])
            rot = np.array([[cos_y, -sin_y], [sin_y, cos_y]], dtype=np.float64)
            tag_corners_cm = (local_corners_cm @ rot.T) + np.array(
                [gt["x_tag_cm"], gt["y_tag_cm"]]
            )

            # Apply inverse Thales parallax: elevated tag projects outward from Nadir
            raw_floor_cm = np.empty_like(tag_corners_cm)
            raw_floor_cm[:, 0] = self.X_cam_cm + (
                tag_corners_cm[:, 0] - self.X_cam_cm
            ) / self.alpha
            raw_floor_cm[:, 1] = self.Y_cam_cm + (
                tag_corners_cm[:, 1] - self.Y_cam_cm
            ) / self.alpha

            # Project floor coordinates to pixel coordinates using H^-1
            pts_in = raw_floor_cm.astype(np.float32).reshape(-1, 1, 2)
            dst_px = cv2.perspectiveTransform(pts_in, self.H_floor_to_pix).reshape(
                4, 2
            )

            tex_h, tex_w = self._tag_texture.shape[:2]
            # Map texture corners so top of texture (y=0) maps to front edge [2, 3]
            src_px = np.array(
                [
                    [0.0, tex_h - 1.0],
                    [tex_w - 1.0, tex_h - 1.0],
                    [tex_w - 1.0, 0.0],
                    [0.0, 0.0],
                ],
                dtype=np.float32,
            )
            warp_m = cv2.getPerspectiveTransform(src_px, dst_px.astype(np.float32))
            warped = cv2.warpPerspective(
                self._tag_texture, warp_m, (self.width, self.height)
            )
            mask = cv2.warpPerspective(
                np.full((tex_h, tex_w), 255, dtype=np.uint8),
                warp_m,
                (self.width, self.height),
            )
            frame[mask > 127] = warped[mask > 127]

        return FramePacket(
            frame=frame,
            timestamp_s=t_k,
            frame_id=self._frame_count,
            ground_truth=gt,
        )

    def __enter__(self) -> "MockCameraHandler":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()
