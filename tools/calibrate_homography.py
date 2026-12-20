"""Homography & Nadir calibration using >= 4 interior reference points inside camera FOV.

Works even when the 4 outer corners of the 486.0 cm x 303.0 cm arena fall outside
the camera's field of view. Supports both interactive clicking and automatic
AprilTag-on-floor reference detection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.homography_mapper import HomographyMapper
from src.preprocessor import ImagePreprocessor
from src.tag_detector import AprilTagDetector


def _load_single_frame(source: str, width: int, height: int) -> np.ndarray:
    path = Path(source)
    if path.exists() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Failed to read image: {source}")
        return img

    src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source!r}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Flush a few warm-up frames for auto-white-balance / buffer stability
    frame = None
    for _ in range(10):
        ret, f = cap.read()
        if ret and f is not None:
            frame = f
    cap.release()

    if frame is None:
        raise RuntimeError(f"Could not grab frame from source: {source!r}")
    return frame


def _collect_points_by_click(
    undistorted_gray: np.ndarray,
    preset_world_cm: List[Tuple[float, float]] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interactive OpenCV window to click >= 4 interior reference points."""
    vis = cv2.cvtColor(undistorted_gray, cv2.COLOR_GRAY2BGR)
    clicked_px: List[Tuple[float, float]] = []
    world_pts: List[Tuple[float, float]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked_px.append((float(x), float(y)))
            idx = len(clicked_px)
            cv2.circle(vis, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(
                vis,
                f"P{idx}",
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Homography Calibration (Click >= 4 points, ENTER to finish)", vis)

    win = "Homography Calibration (Click >= 4 points, ENTER to finish)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    cv2.imshow(win, vis)
    print(
        "Click >= 4 known interior floor reference points in order.\n"
        "Press [ENTER] when done, or [ESC] to cancel."
    )

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10):  # Enter
            break
        if key == 27:  # Esc
            cv2.destroyAllWindows()
            raise SystemExit("Calibration cancelled by user.")
    cv2.destroyAllWindows()

    if len(clicked_px) < 4:
        raise ValueError(f"Need at least 4 clicked points; got {len(clicked_px)}.")

    if preset_world_cm is not None:
        if len(preset_world_cm) != len(clicked_px):
            raise ValueError(
                f"Clicked {len(clicked_px)} points, but preset file has {len(preset_world_cm)}."
            )
        world_pts = list(preset_world_cm)
    else:
        print("\nEnter known world coordinates (X_w_cm, Y_w_cm) for each clicked point:")
        for idx, (u, v) in enumerate(clicked_px, start=1):
            raw = input(f"  P{idx} at pixel ({u:.1f}, {v:.1f}) -> X_cm, Y_cm: ").strip()
            x_str, y_str = raw.replace(" ", "").split(",")
            world_pts.append((float(x_str), float(y_str)))

    return np.array(clicked_px, dtype=np.float64), np.array(world_pts, dtype=np.float64)


def _collect_points_by_apriltags(
    undistorted_gray: np.ndarray,
    tag_world_map_cm: Dict[int, Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Automatically match detected floor AprilTags (h=0) to their known world (X, Y) cm."""
    detector = AprilTagDetector(
        families="tag36h11",
        quad_decimate=1.0,  # Full resolution for maximum calibration accuracy
        refine_edges=1,
        min_decision_margin=20.0,
    )
    detections = detector.detect(undistorted_gray)
    px_pts: List[np.ndarray] = []
    world_pts: List[Tuple[float, float]] = []

    for det in detections:
        if det.tag_id in tag_world_map_cm:
            px_pts.append(det.center)
            world_pts.append(tag_world_map_cm[det.tag_id])
            print(
                f"  Matched Tag {det.tag_id}: px=({det.center[0]:.2f}, {det.center[1]:.2f}) "
                f"-> world={tag_world_map_cm[det.tag_id]} cm"
            )

    if len(px_pts) < 4:
        raise RuntimeError(
            f"Matched only {len(px_pts)} reference AprilTags; need >= 4 visible inside FOV."
        )

    return np.array(px_pts, dtype=np.float64), np.array(world_pts, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate floor homography H & Nadir point from >= 4 interior reference points."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index, RTSP URL, or path to a still calibration image.",
    )
    parser.add_argument(
        "--calib",
        type=str,
        default="config/calibration_data.npz",
        help="Path to calibration_data.npz containing intrinsics K, D (updated in-place).",
    )
    parser.add_argument(
        "--mode",
        choices=("click", "tags"),
        default="click",
        help="Reference point acquisition mode: interactive 'click' or floor AprilTag 'tags'.",
    )
    parser.add_argument(
        "--ref-points",
        type=str,
        default=None,
        help=(
            "YAML file with reference floor points in cm. "
            "For 'tags' mode: {tag_id: [X_cm, Y_cm], ...}. "
            "For 'click' mode: [[X_cm, Y_cm], ...]."
        ),
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--config", type=str, default="config/system_config.yaml",
        help="Đọc calibration.undistort_alpha từ file cấu hình (để đồng bộ với main.py).",
    )
    parser.add_argument("--alpha", type=float, default=None, help="Ghi đè undistort_alpha (mặc định lấy từ config).")
    parser.add_argument("--ransac-thresh-cm", type=float, default=3.0)
    args = parser.parse_args()

    alpha = args.alpha
    if alpha is None:
        cfg_path = Path(args.config)
        alpha = 0.0
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as fp:
                cfg = yaml.safe_load(fp) or {}
            alpha = float(cfg.get("calibration", {}).get("undistort_alpha", 0.0))

    calib_path = Path(args.calib)
    if not calib_path.exists():
        raise FileNotFoundError(
            f"Calibration file {calib_path} not found. Run tools/calibrate_intrinsics.py first."
        )

    frame = _load_single_frame(args.source, args.width, args.height)
    img_h, img_w = frame.shape[:2]

    preprocessor = ImagePreprocessor.from_npz(
        calib_path, image_size=(img_w, img_h), alpha=alpha
    )
    undistorted_gray = preprocessor.process(frame)

    if args.mode == "tags":
        if not args.ref_points:
            raise ValueError("--ref-points YAML mapping {tag_id: [X_cm, Y_cm]} is required for --mode tags.")
        with open(args.ref_points, "r", encoding="utf-8") as fp:
            raw_map = yaml.safe_load(fp)
        if not isinstance(raw_map, dict):
            raise ValueError(
                f"File {args.ref_points} sai định dạng YAML (thiếu dấu cách sau dấu ':'). "
                "Ví dụ đúng: '10: [76.4, 2.1]'"
            )
        tag_world_map = {
            int(k): (float(v[0]), float(v[1])) for k, v in raw_map.items()
        }
        pixel_pts, world_pts = _collect_points_by_apriltags(undistorted_gray, tag_world_map)
    else:
        preset = None
        if args.ref_points:
            with open(args.ref_points, "r", encoding="utf-8") as fp:
                raw_list = yaml.safe_load(fp)
            preset = [(float(p[0]), float(p[1])) for p in raw_list]
        pixel_pts, world_pts = _collect_points_by_click(undistorted_gray, preset)

    H, inlier_mask, rms_err_cm = HomographyMapper.calibrate(
        pixel_points=pixel_pts,
        world_points_cm=world_pts,
        ransac_reproj_threshold=args.ransac_thresh_cm,
    )
    mapper = HomographyMapper(H)
    cx, cy = preprocessor.principal_point
    nadir_xy = mapper.compute_nadir_point(cx, cy)

    # Chẩn đoán từng điểm: phát hiện điểm đo sai toạ độ
    residuals, loo = HomographyMapper.diagnose_points(pixel_pts, world_pts)
    print("\n=== Chẩn đoán từng điểm tham chiếu ===")
    print(f"{'#':>3} | {'World (cm)':>18} | {'Residual (cm)':>13} | {'Leave-one-out (cm)':>18} | RANSAC")
    for i in range(len(pixel_pts)):
        loo_str = f"{loo[i]:18.2f}" if loo is not None else f"{'n/a':>18}"
        inl = "inlier" if (inlier_mask is None or inlier_mask.ravel()[i]) else "OUTLIER"
        print(
            f"{i + 1:>3} | ({world_pts[i, 0]:7.1f}, {world_pts[i, 1]:7.1f}) | "
            f"{residuals[i]:13.2f} | {loo_str} | {inl}"
        )
    if loo is None:
        print("  [!] Chỉ có 4 điểm -> không thể kiểm tra chéo. Nên dùng >= 5-6 điểm.")
    elif float(np.max(loo)) > 2.0:
        worst = int(np.argmax(loo))
        print(
            f"  [!] Điểm #{worst + 1} có sai số kiểm tra chéo {loo[worst]:.1f} cm -> "
            "rất có thể toạ độ đo tay của điểm này (hoặc điểm góc) bị sai. Hãy đo lại."
        )

    # Lưu điểm tham chiếu (inlier) ở toạ độ ảnh GỐC để H tự tính lại khi đổi K, D, alpha
    keep = (
        inlier_mask.ravel().astype(bool)
        if inlier_mask is not None
        else np.ones(len(pixel_pts), dtype=bool)
    )
    ref_pixels_raw = preprocessor.distort_points(pixel_pts[keep])

    # Save into calibration_data.npz preserving K, D
    with np.load(str(calib_path)) as data:
        payload = {k: data[k] for k in data.files}
    payload["H"] = H
    payload["nadir_xy"] = np.array(nadir_xy, dtype=np.float64)
    payload["homography_rms_cm"] = np.array(rms_err_cm, dtype=np.float64)
    payload["homography_alpha"] = np.array(alpha, dtype=np.float64)
    payload["ref_pixels_raw"] = ref_pixels_raw.astype(np.float64)
    payload["ref_world_cm"] = np.asarray(world_pts, dtype=np.float64)[keep]
    np.savez(str(calib_path), **payload)

    inliers = int(inlier_mask.sum()) if inlier_mask is not None else len(pixel_pts)
    print("\n=== Homography Calibration Complete ===")
    print(f"Points used        : {len(pixel_pts)} (RANSAC inliers: {inliers})")
    print(f"RMS reprojection   : {rms_err_cm:.4f} cm")
    print(f"Principal point    : ({cx:.2f}, {cy:.2f}) px")
    print(f"Nadir (X_cam,Y_cam): ({nadir_xy[0]:.2f}, {nadir_xy[1]:.2f}) cm")
    print(f"H:\n{H}")
    print(f"Updated            : {calib_path.resolve()}")
    print("\nXem ảnh nhìn thẳng từ trên xuống: python tools/preview_birdseye.py --source <cam>")


if __name__ == "__main__":
    main()
