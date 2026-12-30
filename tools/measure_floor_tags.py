"""Đo tự động toạ độ (X_cm, Y_cm) của tất cả AprilTag đang đặt trên sàn (h = 0)
theo hệ toạ độ {W} đã hiệu chuẩn hiện tại, giúp bạn đối chiếu hoặc cập nhật lại YAML.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdseye import build_rectifier_from_config
from src.homography_mapper import HomographyMapper
from src.parallax_kinematics import ParallaxKinematics
from src.preprocessor import ImagePreprocessor
from src.tag_detector import AprilTagDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo toạ độ các AprilTag trên sàn theo H hiện tại.")
    parser.add_argument("--source", type=str, default="1", help="Chỉ số camera, video hoặc file ảnh.")
    parser.add_argument("--config", type=str, default="config/system_config.yaml")
    parser.add_argument("--calib", type=str, default="config/calibration_data.npz")
    parser.add_argument("--tag-height-cm", type=float, default=0.0, help="Độ cao của các tag so với mặt phẳng H (cm). Để 0.0 nếu H đã calib ở 15 cm.")
    parser.add_argument("--live", action="store_true", help="Mở cửa sổ Top-Down trực tiếp để di chuyển Tag 0 đo tọa độ các vùng khác nhau (SPACE=ghi mốc, Q=thoát).")
    parser.add_argument("--save", type=str, default=None, help="Lưu kết quả ra file YAML (vd: config/ref_tags_example.yaml).")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    alpha = float(cfg.get("calibration", {}).get("undistort_alpha", 0.0))
    cam_w = int(cfg["camera"]["width"])
    cam_h = int(cfg["camera"]["height"])

    with np.load(args.calib) as npz:
        calib = {k: npz[k] for k in npz.files}

    if args.live:
        src_live: int | str = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(src_live)
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được camera: {args.source!r}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
        ok, first = cap.read()
        if not ok or first is None:
            cap.release()
            raise RuntimeError("Không đọc được khung hình.")

        h, w = first.shape[:2]
        pre = ImagePreprocessor(calib["K"], calib["D"], (w, h), alpha=alpha)
        mapper = HomographyMapper.from_calibration(calib, pre)
        rect = build_rectifier_from_config(mapper.H, (w, h), cfg.get("birdseye", {}))
        cx, cy = pre.principal_point
        kinematics = ParallaxKinematics(
            nadir_xy_cm=mapper.compute_nadir_point(cx, cy),
            H_cam_cm=float(cfg.get("geometry", {}).get("H_cam_cm", 310.0)),
            h_tag_cm=args.tag_height_cm,
        )
        detector = AprilTagDetector(
            families="tag36h11",
            quad_decimate=float(cfg.get("apriltag", {}).get("quad_decimate", 1.0)),
            refine_edges=1,
            min_decision_margin=20.0,
            allow_opencv_fallback=True,
        )
        print("Live đo tọa độ các tag: [SPACE] in mốc hiện tại ra terminal | [Q]/[ESC] thoát")
        win = "Do toa do AprilTag Live (SPACE=Ghi moc | Q=Thoat)"
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                und_bgr = cv2.remap(frame, pre.map_x, pre.map_y, cv2.INTER_LINEAR)
                gray = cv2.cvtColor(und_bgr, cv2.COLOR_BGR2GRAY)
                dets = sorted(detector.detect(gray), key=lambda d: d.tag_id)

                view = rect.draw_metric_grid(rect.warp(und_bgr), step_cm=60.0)
                snapshot_coords = []
                for det in dets:
                    raw_xy = mapper.pixel_to_floor(det.center.reshape(1, 2))[0]
                    xy = kinematics.correct_parallax(raw_xy)
                    snapshot_coords.append((det.tag_id, float(xy[0]), float(xy[1])))
                    p_v = tuple(rect.floor_to_view(xy.reshape(1, 2))[0].astype(int))
                    col = (0, 255, 0) if det.tag_id == 0 else (0, 165, 255)
                    cv2.circle(view, p_v, 6, col, -1)
                    cv2.putText(
                        view,
                        f"ID{det.tag_id}: ({xy[0]:.3f}, {xy[1]:.3f}) cm | ({xy[0]/100.0:.5f}, {xy[1]/100.0:.5f}) m",
                        (p_v[0] + 8, p_v[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        col,
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow(win, view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    print(
                        "  [MOC]",
                        " | ".join(
                            f"ID{t}=({x:.3f}, {y:.3f}) cm / ({x/100.0:.5f}, {y/100.0:.5f}) m"
                            for t, x, y in snapshot_coords
                        ),
                    )
                elif key in (ord("q"), ord("Q"), 27):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
        return

    is_image = Path(args.source).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    if is_image:
        frame = cv2.imread(args.source)
    else:
        src: int | str = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được camera: {args.source!r}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
        frame = None
        for _ in range(10):
            ret, f = cap.read()
            if ret and f is not None:
                frame = f
        cap.release()

    if frame is None:
        raise RuntimeError("Không đọc được khung hình.")

    h, w = frame.shape[:2]
    pre = ImagePreprocessor(calib["K"], calib["D"], (w, h), alpha=alpha)
    mapper = HomographyMapper.from_calibration(calib, pre)
    cx, cy = pre.principal_point
    H_cam_cm = float(cfg.get("geometry", {}).get("H_cam_cm", 320.0))
    kinematics = ParallaxKinematics(
        nadir_xy_cm=mapper.compute_nadir_point(cx, cy),
        H_cam_cm=H_cam_cm,
        h_tag_cm=args.tag_height_cm,
    )
    gray = pre.process(frame)

    detector = AprilTagDetector(
        families="tag36h11",
        quad_decimate=1.0,
        refine_edges=1,
        min_decision_margin=20.0,
        allow_opencv_fallback=True,
    )
    detections = sorted(detector.detect(gray), key=lambda d: d.tag_id)

    if not detections:
        print("Không phát hiện AprilTag nào trên khung hình!")
        return

    print(f"\n=== Toạ độ các AprilTag đo được (h_tag = {args.tag_height_cm:.1f} cm) ===")
    yaml_lines = [f"# Toa do AprilTag do tu dong theo he truc H hien tai (cm, h_tag={args.tag_height_cm:.1f} cm)"]
    coords: dict[int, np.ndarray] = {}
    for det in detections:
        raw_xy = mapper.pixel_to_floor(det.center.reshape(1, 2))[0]
        xy = kinematics.correct_parallax(raw_xy)
        coords[det.tag_id] = xy
        line = f"{det.tag_id}: [{xy[0]:.3f}, {xy[1]:.3f}]"
        yaml_lines.append(line)
        print(
            f"  Tag {det.tag_id:>2d} | px=({det.center[0]:8.3f}, {det.center[1]:8.3f}) -> "
            f"world=({xy[0]:9.3f}, {xy[1]:9.3f}) cm | ({xy[0]/100.0:.5f}, {xy[1]/100.0:.5f}) m"
        )

    if args.save:
        out_path = Path(args.save)
        out_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        print(f"\n[SAVED] Đã ghi toạ độ chuẩn vào: {out_path}")


if __name__ == "__main__":
    main()
