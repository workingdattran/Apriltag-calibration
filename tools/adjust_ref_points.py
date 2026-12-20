"""Chỉnh sửa trực quan các điểm mốc Homography (P1..P4) với xem trước Top-Down tức thì.

Điều khiển:
  - Phím [1], [2], [3], [4] : Chọn điểm mốc cần chỉnh
      P1 = dưới-trái (0, 0)     | P2 = trên-trái (0, 240)
      P3 = trên-phải (420, 240) | P4 = dưới-phải (420, 0)
  - Click chuột trái          : Đặt điểm đang chọn vào vị trí vừa click
  - Phím [W/A/S/D]            : Nhích điểm đang chọn từng 1 pixel (lên/trái/xuống/phải)
  - Phím [ENTER] hoặc [SPACE] : Lưu kết quả vào config/calibration_data.npz và thoát
  - Phím [Q] hoặc [ESC]       : Thoát không lưu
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
from src.preprocessor import ImagePreprocessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Chỉnh lại các điểm mốc Homography trực quan.")
    parser.add_argument("--source", type=str, default="1", help="Chỉ số camera, video hoặc file ảnh.")
    parser.add_argument("--config", type=str, default="config/system_config.yaml")
    parser.add_argument("--calib", type=str, default="config/calibration_data.npz")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--grid-cm", type=float, default=60.0, help="Kích thước ô lưới ngang/dọc kiểu bàn cờ (cm), mặc định 60 cm theo ô gạch.")
    parser.add_argument("--grid-ox", type=float, default=0.0, help="Dịch gốc lưới theo trục X (cm).")
    parser.add_argument("--grid-oy", type=float, default=0.0, help="Dịch gốc lưới theo trục Y (cm).")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    alpha = float(cfg.get("calibration", {}).get("undistort_alpha", 0.0))
    be_cfg = dict(cfg.get("birdseye", {}))

    calib_path = Path(args.calib)
    with np.load(str(calib_path)) as data:
        payload = {k: data[k] for k in data.files}

    if "ref_pixels_raw" not in payload or "ref_world_cm" not in payload:
        raise RuntimeError(
            "calibration_data.npz chưa có ref_pixels_raw / ref_world_cm. "
            "Hãy chạy tools/calibrate_homography.py trước."
        )

    # Lấy 1 khung hình sắc nét từ camera hoặc file ảnh
    is_image = Path(args.source).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    if is_image:
        frame = cv2.imread(args.source)
    else:
        src: int | str = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được camera: {args.source!r}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        frame = None
        for _ in range(10):
            ret, f = cap.read()
            if ret and f is not None:
                frame = f
        cap.release()

    if frame is None:
        raise RuntimeError("Không đọc được khung hình.")

    h, w = frame.shape[:2]
    pre = ImagePreprocessor(payload["K"], payload["D"], (w, h), alpha=alpha)
    undist_bgr = cv2.remap(frame, pre.map_x, pre.map_y, cv2.INTER_LINEAR)

    world_pts = np.asarray(payload["ref_world_cm"], dtype=np.float64).copy()
    undist_pts = pre.undistort_points(payload["ref_pixels_raw"]).copy()

    # Mặc định chọn P3 (trên-phải) nếu có >= 3 điểm
    state = {"active_idx": 2 if len(undist_pts) >= 3 else 0}
    labels = ["duoi-trai", "tren-trai", "tren-phai", "duoi-phai"]

    win_edit = "1. Chinh diem moc (Phim 1-4 chon diem | Click dat vi tri | WASD nhich 1px | ENTER=Luu)"
    win_prev = "2. Top-Down Preview (Cap nhat tuc thi)"
    cv2.namedWindow(win_edit, cv2.WINDOW_NORMAL)
    cv2.namedWindow(win_prev, cv2.WINDOW_NORMAL)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            idx = state["active_idx"]
            undist_pts[idx] = [float(x), float(y)]
            print(f"  P{idx + 1} ({labels[idx] if idx < 4 else ''}) -> ({x}, {y}) px")

    cv2.setMouseCallback(win_edit, on_mouse)

    print("\n=== Chỉnh điểm mốc Homography ===")
    print("  [1..4] : Chọn điểm P1(duoi-trai), P2(tren-trai), P3(tren-phai), P4(duoi-phai)")
    print("  [Click]: Di chuyển điểm đang chọn tới vị trí chuột")
    print("  [WASD] : Nhích điểm đang chọn 1 px (lên/trái/xuống/phải)")
    print("  [ENTER]/[SPACE]: Lưu vào calibration_data.npz | [Q]/[ESC]: Thoát không lưu\n")

    while True:
        vis = undist_bgr.copy()
        for i, pt in enumerate(undist_pts):
            px_i = (int(round(pt[0])), int(round(pt[1])))
            is_act = i == state["active_idx"]
            col = (0, 255, 255) if is_act else (0, 0, 255)
            cv2.drawMarker(vis, px_i, col, cv2.MARKER_CROSS, 22 if is_act else 16, 2)
            lbl = f"P{i + 1}" + ("*" if is_act else "")
            cv2.putText(vis, lbl, (px_i[0] + 10, px_i[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

        act = state["active_idx"]
        act_name = labels[act] if act < len(labels) else ""
        cv2.putText(
            vis,
            f"Dang chon: P{act + 1} ({act_name}) = ({undist_pts[act, 0]:.0f}, {undist_pts[act, 1]:.0f}) px",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imshow(win_edit, vis)

        # Tính nhanh Homography và hiển thị Top-Down Preview tức thì
        H_cur, _, _ = HomographyMapper.calibrate(undist_pts, world_pts)
        rect = build_rectifier_from_config(H_cur, (w, h), be_cfg)
        view = rect.warp(undist_bgr)
        view = rect.draw_metric_grid(
            view,
            step_cm=args.grid_cm,
            offset_xy_cm=(args.grid_ox, args.grid_oy),
        )
        for p in rect.floor_to_view(world_pts):
            cv2.drawMarker(view, (int(round(p[0])), int(round(p[1]))), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.imshow(win_prev, view)

        key = cv2.waitKey(20) & 0xFF
        if key in (ord("1"), ord("2"), ord("3"), ord("4")):
            idx = key - ord("1")
            if idx < len(undist_pts):
                state["active_idx"] = idx
        elif key in (ord("w"), ord("W")):
            undist_pts[act, 1] -= 1.0
        elif key in (ord("s"), ord("S")):
            undist_pts[act, 1] += 1.0
        elif key in (ord("a"), ord("A")):
            undist_pts[act, 0] -= 1.0
        elif key in (ord("d"), ord("D")):
            undist_pts[act, 0] += 1.0
        elif key in (13, 10, 32):  # ENTER or SPACE -> Save
            H_new, _, rms_cm = HomographyMapper.calibrate(undist_pts, world_pts)
            mapper = HomographyMapper(H_new)
            cx, cy = pre.principal_point
            nadir_xy = mapper.compute_nadir_point(cx, cy)

            payload["H"] = H_new
            payload["nadir_xy"] = np.array(nadir_xy, dtype=np.float64)
            payload["homography_rms_cm"] = np.array(rms_cm, dtype=np.float64)
            payload["homography_alpha"] = np.array(alpha, dtype=np.float64)
            payload["ref_pixels_raw"] = pre.distort_points(undist_pts).astype(np.float64)
            payload["ref_world_cm"] = world_pts.astype(np.float64)
            np.savez(str(calib_path), **payload)
            print(f"[SAVED] Đã cập nhật {calib_path} | Nadir={np.round(nadir_xy, 2).tolist()} cm")
            break
        elif key in (ord("q"), ord("Q"), 27):
            print("Thoát không lưu.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
