"""Công cụ tinh chỉnh trực quan hệ số khử méo k1, k2 bằng thanh trượt (live trackbar).

Nhấn [S] để lưu K, D đang hiển thị vào config/calibration_data.npz.
Nhấn [Q] hoặc [ESC] để thoát không lưu.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def draw_grid(img: np.ndarray, step: int = 80) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for x in range(step, w, step):
        cv2.line(out, (x, 0), (x, h), (0, 180, 0), 1)
    for y in range(step, h, step):
        cv2.line(out, (0, y), (w, y), (0, 180, 0), 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Chỉnh thanh trượt k1, k2 trực tiếp trên camera.")
    parser.add_argument("--source", type=str, default="1")
    parser.add_argument("--calib", type=str, default="config/calibration_data.npz")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--alpha", type=float, default=0.0)
    args = parser.parse_args()

    calib_path = Path(args.calib)
    with np.load(str(calib_path)) as data:
        payload = {k: data[k] for k in data.files}
    K = payload["K"].astype(np.float64)
    D_init = payload["D"].astype(np.float64).ravel()

    src: int | str = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được camera: {args.source!r}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    win = "Tune Distortion (Keo thanh truot -> S de luu, Q de thoat)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    # k1 trong [-0.150, +0.050], bước 0.001 (slider 0..200, 150 = 0.000)
    # k2 trong [-0.100, +0.100], bước 0.001 (slider 0..200, 100 = 0.000)
    init_k1_slider = int(np.clip(round(D_init[0] * 1000) + 150, 0, 200))
    init_k2_slider = int(np.clip(round(D_init[1] * 1000) + 100, 0, 200))

    cv2.createTrackbar("k1 (x0.001, 150=0)", win, init_k1_slider, 200, lambda _: None)
    cv2.createTrackbar("k2 (x0.001, 100=0)", win, init_k2_slider, 200, lambda _: None)

    print("Hướng dẫn:")
    print("  - Kéo thanh trượt 'k1' sang TRÁI (< 150) để TĂNG khử méo 4 góc.")
    print("  - Kéo sang PHẢI (về 150) để GIẢM khử méo.")
    print("  - Nhấn [S] để lưu vào calibration_data.npz | [Q]/[ESC] để thoát.")

    last_vals = None
    map_x = map_y = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            h, w = frame.shape[:2]
            s1 = cv2.getTrackbarPos("k1 (x0.001, 150=0)", win)
            s2 = cv2.getTrackbarPos("k2 (x0.001, 100=0)", win)
            k1 = (s1 - 150) * 0.001
            k2 = (s2 - 100) * 0.001

            if last_vals != (k1, k2, w, h):
                D = np.array([[k1, k2, 0.0, 0.0, 0.0]], dtype=np.float64)
                new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), args.alpha, (w, h))
                map_x, map_y = cv2.initUndistortRectifyMap(K, D, None, new_K, (w, h), cv2.CV_16SC2)
                last_vals = (k1, k2, w, h)

            undist = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
            vis = draw_grid(undist)
            cv2.putText(
                vis,
                f"k1={k1:+.3f}  k2={k2:+.3f}  |  [S]=Save  [Q]=Quit",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 0),
                2,
            )
            cv2.imshow(win, cv2.resize(vis, (0, 0), fx=0.75, fy=0.75))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("s"), ord("S")):
                payload["K"] = K
                payload["D"] = np.array([[k1, k2, 0.0, 0.0, 0.0]], dtype=np.float64)
                np.savez(str(calib_path), **payload)
                print(f"[SAVED] Đã lưu k1={k1:+.4f}, k2={k2:+.4f} vào {calib_path}")
                break
            elif key in (ord("q"), ord("Q"), 27):
                print("Thoát không lưu.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
