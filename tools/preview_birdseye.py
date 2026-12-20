"""Xem ảnh camera nhìn THẲNG TỪ TRÊN XUỐNG (bird's-eye / top-down).

- Khử méo ống kính (K, D) với alpha = 0 (không viền đen).
- Nắn phối cảnh qua Homography H: +X_w nằm ngang sang phải, +Y_w thẳng đứng lên trên.
  => Các cạnh sân song song trục X/Y hiển thị đúng ngang/dọc, vuông góc với hệ toạ độ 2D.
- Tự cắt bỏ vùng đen nằm ngoài tầm nhìn camera.
- Vẽ lưới mét (mặc định 50 cm) để so với vạch thật trên sàn.

Phím: [Q]/[ESC] thoát | [G] bật/tắt lưới | [S] lưu ảnh birdseye_snapshot.png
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
from src.trajectory_overlay import TrajectoryOverlayManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Xem ảnh nhìn thẳng từ trên xuống (top-down).")
    parser.add_argument("--source", type=str, default="1", help="Chỉ số camera, RTSP, video hoặc file ảnh.")
    parser.add_argument("--config", type=str, default="config/system_config.yaml")
    parser.add_argument("--calib", type=str, default="config/calibration_data.npz")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--grid-cm", type=float, default=60.0, help="Bước lưới ngang/dọc kiểu bàn cờ (cm), mặc định 60 cm theo ô gạch.")
    parser.add_argument("--grid-ox", type=float, default=0.0, help="Dịch gốc lưới theo trục X (cm).")
    parser.add_argument("--grid-oy", type=float, default=0.0, help="Dịch gốc lưới theo trục Y (cm).")
    parser.add_argument("--no-crop", action="store_true", help="Không cắt viền đen ngoài tầm nhìn.")
    parser.add_argument("--traj", type=str, default=None, help="Quỹ đạo tham chiếu (A, B, C, D hoặc file CSV).")
    parser.add_argument("--traj-dir", type=str, default=None, help="Thư mục chứa các file quỹ đạo *.csv (mặc định lấy từ system_config.yaml).")
    parser.add_argument("--save", type=str, default=None, help="Chỉ lưu 1 ảnh top-down ra file rồi thoát.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp) or {}
    alpha = float(cfg.get("calibration", {}).get("undistort_alpha", 0.0))
    be_cfg = dict(cfg.get("birdseye", {}))
    if args.no_crop:
        be_cfg["crop_valid"] = False

    with np.load(args.calib) as npz:
        calib = {k: npz[k] for k in npz.files}

    # Nguồn: file ảnh tĩnh hoặc camera/video
    is_image = Path(args.source).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    cap = None
    if is_image:
        first = cv2.imread(args.source)
        if first is None:
            raise RuntimeError(f"Không đọc được ảnh: {args.source}")
    else:
        src: int | str = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được nguồn: {args.source!r}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        ok, first = cap.read()
        if not ok or first is None:
            raise RuntimeError("Không đọc được khung hình.")

    h, w = first.shape[:2]
    pre = ImagePreprocessor(calib["K"], calib["D"], (w, h), alpha=alpha)
    mapper = HomographyMapper.from_calibration(calib, pre)
    rect = build_rectifier_from_config(mapper.H, (w, h), be_cfg)
    traj_cfg = cfg.get("trajectory", {})
    traj_off = traj_cfg.get("offset_xy_cm", [0.0, 0.0])
    traj_mgr = TrajectoryOverlayManager(
        traj_dir=args.traj_dir or str(traj_cfg.get("dir", "csv")),
        initial=args.traj,
        offset_xy_cm=(float(traj_off[0]), float(traj_off[1])),
    )
    if traj_mgr.keys:
        print(f"Quỹ đạo có sẵn: {traj_mgr.keys} (phím 1-4 chuyển A-D, 0 tắt)")

    print(f"Top-down {rect.size[0]}x{rect.size[1]} px @ {rect.px_per_cm} px/cm")
    print(f"Vùng sàn nhìn thấy: X = {rect.visible_x_cm[0]:.1f} .. {rect.visible_x_cm[1]:.1f} cm, "
          f"Y = {rect.visible_y_cm[0]:.1f} .. {rect.visible_y_cm[1]:.1f} cm")

    def render(frame: np.ndarray, grid: bool) -> np.ndarray:
        undist = cv2.remap(frame, pre.map_x, pre.map_y, cv2.INTER_LINEAR)
        view = rect.warp(undist)
        if grid:
            view = rect.draw_metric_grid(
                view,
                step_cm=args.grid_cm,
                offset_xy_cm=(args.grid_ox, args.grid_oy),
            )
        view = traj_mgr.draw(view, rect)
        # Đánh dấu điểm tham chiếu (nếu có) để kiểm tra trực quan
        if "ref_world_cm" in calib:
            for p in rect.floor_to_view(calib["ref_world_cm"]):
                cv2.drawMarker(view, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
        return view

    if args.save or is_image:
        out = render(first, True)
        out_path = args.save or "birdseye_snapshot.png"
        cv2.imwrite(out_path, out)
        print(f"Đã lưu: {out_path}")
        if args.save:
            return
        cv2.imshow("Top-down (nhan phim bat ky de dong)", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    grid_on = True
    win = "Top-down view ([G] luoi, [S] luu, [Q] thoat)"
    try:
        frame = first
        while True:
            view = render(frame, grid_on)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("g"), ord("G")):
                grid_on = not grid_on
            traj_mgr.handle_key(key)
            if key in (ord("s"), ord("S")):
                cv2.imwrite("birdseye_snapshot.png", view)
                print("Đã lưu birdseye_snapshot.png")
            assert cap is not None
            ok, nxt = cap.read()
            if ok and nxt is not None:
                frame = nxt
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
