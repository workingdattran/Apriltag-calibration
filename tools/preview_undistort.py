"""Hiển thị trực tiếp ảnh camera Gốc vs. Sau khi khử méo (K, D) kèm lưới tham chiếu."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessor import ImagePreprocessor


def draw_grid(img: np.ndarray, step: int = 80) -> np.ndarray:
    """Vẽ lưới đường thẳng xanh lá nhạt để dễ kiểm tra độ thẳng sau khử méo."""
    out = img.copy()
    h, w = out.shape[:2]
    for x in range(step, w, step):
        cv2.line(out, (x, 0), (x, h), (0, 180, 0), 1)
    for y in range(step, h, step):
        cv2.line(out, (0, y), (w, y), (0, 180, 0), 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Xem trước ảnh gốc vs sau hiệu chỉnh K, D.")
    parser.add_argument("--source", type=str, default="1")
    parser.add_argument("--calib", type=str, default="config/calibration_data.npz")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--no-grid", action="store_true", help="Tắt lưới xanh kiểm tra.")
    args = parser.parse_args()

    src: int | str = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được camera: {args.source!r}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    ret, first = cap.read()
    if not ret or first is None:
        cap.release()
        raise RuntimeError("Không đọc được khung hình từ camera.")

    h, w = first.shape[:2]
    pre = ImagePreprocessor.from_npz(args.calib, image_size=(w, h), alpha=args.alpha)

    with np.load(args.calib) as data:
        rms = float(data["intrinsic_rms_px"]) if "intrinsic_rms_px" in data else -1.0
        K = data["K"]

    print(f"Đang mở preview {w}x{h} | fx={K[0,0]:.1f}, fy={K[1,1]:.1f}, RMS={rms:.3f} px")
    print("Nhấn [Q] hoặc [ESC] để thoát.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            undist_gray = pre.process(frame)
            undist_bgr = cv2.cvtColor(undist_gray, cv2.COLOR_GRAY2BGR)

            left = frame.copy()
            right = undist_bgr
            if not args.no_grid:
                left = draw_grid(left)
                right = draw_grid(right)

            cv2.putText(left, "RAW (Truoc khu meo)", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(
                right,
                f"UNDISTORTED (RMS={rms:.2f} px)",
                (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0) if 0 <= rms < 0.8 else (0, 140, 255),
                2,
            )

            combined = np.hstack([left, right])
            combined_small = cv2.resize(combined, (0, 0), fx=0.5, fy=0.5)
            cv2.imshow("Preview K, D (Nhan Q/ESC de thoat)", combined_small)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
