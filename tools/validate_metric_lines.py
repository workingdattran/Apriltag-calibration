"""Cross-validation tool: measures floor distances between reference tags/segments.

Prints a formatted comparison table of Real Length vs. Measured Length with a
PASS/FAIL check against the < 0.5 cm target metric error specification.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.homography_mapper import HomographyMapper
from src.parallax_kinematics import ParallaxKinematics
from src.preprocessor import ImagePreprocessor
from src.tag_detector import AprilTagDetector


@dataclass(slots=True)
class SegmentResult:
    name: str
    real_cm: float
    measured_cm: float

    @property
    def error_cm(self) -> float:
        return self.measured_cm - self.real_cm

    @property
    def abs_error_cm(self) -> float:
        return abs(self.error_cm)


def print_validation_table(results: List[SegmentResult], tolerance_cm: float = 0.5) -> bool:
    """Print metric cross-validation table and return True if all segments pass."""
    header = (
        f"{'Segment':<22} | {'Real (cm)':>10} | {'Measured (cm)':>13} | "
        f"{'Error (cm)':>10} | {'Abs Err (cm)':>12} | {'Status':<6}"
    )
    sep = "-" * len(header)
    print("\n=== Metric Floor-Plane Cross-Validation ===")
    print(sep)
    print(header)
    print(sep)

    all_pass = True
    abs_errors: List[float] = []
    for r in results:
        passed = r.abs_error_cm < tolerance_cm
        all_pass = all_pass and passed
        abs_errors.append(r.abs_error_cm)
        status = "PASS" if passed else "FAIL"
        print(
            f"{r.name:<22} | {r.real_cm:>10.2f} | {r.measured_cm:>13.2f} | "
            f"{r.error_cm:>+10.3f} | {r.abs_error_cm:>12.3f} | {status:<6}"
        )

    print(sep)
    if abs_errors:
        mean_err = float(np.mean(abs_errors))
        max_err = float(np.max(abs_errors))
        print(
            f"Summary: Mean Abs Error = {mean_err:.3f} cm | Max Abs Error = {max_err:.3f} cm "
            f"| Target < {tolerance_cm:.2f} cm -> {'ALL PASS' if all_pass else 'FAILED'}"
        )
    return all_pass


def _measure_by_clicks(
    undistorted_gray: np.ndarray,
    mapper: HomographyMapper,
    kinematics: ParallaxKinematics,
) -> List[SegmentResult]:
    """Interactively click pairs of endpoints on the undistorted frame."""
    vis = cv2.cvtColor(undistorted_gray, cv2.COLOR_GRAY2BGR)
    pts: List[Tuple[float, float]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((float(x), float(y)))
            cv2.circle(vis, (x, y), 5, (0, 255, 0), -1)
            if len(pts) % 2 == 0:
                p1 = (int(pts[-2][0]), int(pts[-2][1]))
                p2 = (int(pts[-1][0]), int(pts[-1][1]))
                cv2.line(vis, p1, p2, (255, 180, 0), 2)
            cv2.imshow("Metric Validation (Click endpoint pairs, ENTER to finish)", vis)

    win = "Metric Validation (Click endpoint pairs, ENTER to finish)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    cv2.imshow(win, vis)
    print("Click pairs of points (P1, P2) for each known floor segment. Press ENTER when done.")

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10):
            break
        if key == 27:
            cv2.destroyAllWindows()
            return []
    cv2.destroyAllWindows()

    results: List[SegmentResult] = []
    num_pairs = len(pts) // 2
    for i in range(num_pairs):
        raw_floor = mapper.pixel_to_floor(np.array([pts[2 * i], pts[2 * i + 1]]))
        corr_floor = kinematics.correct_parallax(raw_floor)
        measured_cm = float(np.linalg.norm(corr_floor[1] - corr_floor[0]))
        real_cm = float(
            input(f"Enter real physical length (cm) for Segment #{i + 1} (measured {measured_cm:.2f} cm): ")
        )
        results.append(SegmentResult(f"Segment_{i + 1}", real_cm, measured_cm))
    return results


def _measure_by_tags(
    undistorted_gray: np.ndarray,
    mapper: HomographyMapper,
    kinematics: ParallaxKinematics,
    segments_yaml: str,
) -> List[SegmentResult]:
    """Measure distances between pairs of detected AprilTags defined in YAML."""
    with open(segments_yaml, "r", encoding="utf-8") as fp:
        spec = yaml.safe_load(fp)

    detector = AprilTagDetector(
        families="tag36h11",
        quad_decimate=1.0,
        refine_edges=1,
        min_decision_margin=20.0,
    )
    detections = {d.tag_id: d for d in detector.detect(undistorted_gray)}

    results: List[SegmentResult] = []
    for seg in spec.get("segments", []):
        id_a, id_b = int(seg["tag_a"]), int(seg["tag_b"])
        real_cm = float(seg["real_length_cm"])
        name = str(seg.get("name", f"Tag{id_a}-Tag{id_b}"))

        if id_a not in detections or id_b not in detections:
            print(f"[WARN] Missing Tag {id_a} or Tag {id_b} for {name}; skipping.")
            continue

        raw_pts = mapper.pixel_to_floor(
            np.array([detections[id_a].center, detections[id_b].center])
        )
        corr_pts = kinematics.correct_parallax(raw_pts)
        measured_cm = float(np.linalg.norm(corr_pts[1] - corr_pts[0]))
        results.append(SegmentResult(name, real_cm, measured_cm))

    return results


def _run_mock_validation(
    mapper: HomographyMapper,
    kinematics: ParallaxKinematics,
) -> List[SegmentResult]:
    """Synthetic self-check projecting known arena segments through H^-1 and back."""
    rng = np.random.default_rng(42)
    test_segments = [
        ("Interior_X_100cm", np.array([100.0, 100.0]), np.array([200.0, 100.0])),
        ("Interior_Y_150cm", np.array([243.0, 75.0]), np.array([243.0, 225.0])),
        ("Diagonal_250cm", np.array([120.0, 60.0]), np.array([320.0, 210.0])),
        ("Long_Span_350cm", np.array([68.0, 151.5]), np.array([418.0, 151.5])),
    ]
    results: List[SegmentResult] = []
    for name, p1_cm, p2_cm in test_segments:
        real_cm = float(np.linalg.norm(p2_cm - p1_cm))
        px = mapper.floor_to_pixel(np.vstack([p1_cm, p2_cm]))
        # Inject realistic +/- 0.25 px sub-pixel corner jitter
        px_noisy = px + rng.normal(0.0, 0.25, size=px.shape)
        raw_floor = mapper.pixel_to_floor(px_noisy)
        corr_floor = kinematics.correct_parallax(raw_floor)
        measured_cm = float(np.linalg.norm(corr_floor[1] - corr_floor[0]))
        results.append(SegmentResult(name, real_cm, measured_cm))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-validate floor metric accuracy (< 0.5 cm target error)."
    )
    parser.add_argument("--calib", type=str, default="config/calibration_data.npz")
    parser.add_argument("--config", type=str, default="config/system_config.yaml")
    parser.add_argument("--source", type=str, default="0")
    parser.add_argument("--mode", choices=("click", "tags"), default="click")
    parser.add_argument(
        "--segments",
        type=str,
        default=None,
        help="YAML file with segments: [{name, tag_a, tag_b, real_length_cm}, ...]",
    )
    parser.add_argument(
        "--tag-height-cm",
        type=float,
        default=0.0,
        help="Height of validation targets above floor in cm (0.0 for floor-level targets).",
    )
    parser.add_argument("--tolerance-cm", type=float, default=0.5)
    parser.add_argument("--width", type=int, default=None, help="Override capture width (default from system_config.yaml).")
    parser.add_argument("--height", type=int, default=None, help="Override capture height (default from system_config.yaml).")
    parser.add_argument("--mock", action="store_true", help="Run synthetic validation test.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    calib_path = Path(args.calib)
    data = np.load(str(calib_path))
    mapper = HomographyMapper(data["H"])
    H_cam_cm = float(cfg["geometry"]["H_cam_cm"])
    nadir_xy = tuple(float(v) for v in data["nadir_xy"])
    kinematics = ParallaxKinematics(
        nadir_xy_cm=nadir_xy,
        H_cam_cm=H_cam_cm,
        h_tag_cm=args.tag_height_cm,
    )

    if args.mock:
        results = _run_mock_validation(mapper, kinematics)
        ok = print_validation_table(results, tolerance_cm=args.tolerance_cm)
        sys.exit(0 if ok else 1)

    path = Path(args.source)
    if path.exists() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
        frame = cv2.imread(str(path))
    else:
        src: int | str = int(args.source) if args.source.isdigit() else args.source
        cam_w = int(args.width if args.width is not None else cfg["camera"]["width"])
        cam_h = int(args.height if args.height is not None else cfg["camera"]["height"])
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
        frame = None
        for _ in range(8):
            ret, f = cap.read()
            if ret and f is not None:
                frame = f
        cap.release()

    if frame is None:
        raise RuntimeError(f"Failed to capture frame from {args.source!r}")

    h, w = frame.shape[:2]
    print(f"[INFO] Captured validation frame: {w}x{h}")
    if "image_size" in data:
        cal_w, cal_h = int(data["image_size"][0]), int(data["image_size"][1])
        if (w, h) != (cal_w, cal_h):
            print(
                f"[WARN] Frame size ({w}x{h}) != calibration size ({cal_w}x{cal_h})! "
                "Kết quả đo mét sẽ bị sai tỷ lệ."
            )
    alpha = float(cfg.get("calibration", {}).get("undistort_alpha", 0.0))
    pre = ImagePreprocessor.from_npz(calib_path, image_size=(w, h), alpha=alpha)
    calib_dict = {k: data[k] for k in data.files}
    mapper = HomographyMapper.from_calibration(calib_dict, pre)
    cx, cy = pre.principal_point
    kinematics = ParallaxKinematics(
        nadir_xy_cm=mapper.compute_nadir_point(cx, cy),
        H_cam_cm=H_cam_cm,
        h_tag_cm=args.tag_height_cm,
    )
    undist_gray = pre.process(frame)

    if args.mode == "tags":
        if not args.segments:
            raise ValueError("--segments YAML is required for --mode tags.")
        results = _measure_by_tags(undist_gray, mapper, kinematics, args.segments)
    else:
        results = _measure_by_clicks(undist_gray, mapper, kinematics)

    ok = print_validation_table(results, tolerance_cm=args.tolerance_cm)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
