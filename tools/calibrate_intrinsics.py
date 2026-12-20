"""Offline checkerboard camera intrinsic calibration tool -> saves K, D to calibration_data.npz."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _load_existing_npz(path: Path) -> Dict[str, np.ndarray]:
    if path.exists():
        with np.load(str(path)) as data:
            return {k: data[k] for k in data.files}
    return {}


def calibrate_from_images(
    images: List[np.ndarray],
    board_size: Tuple[int, int],
    square_size_cm: float,
    fix_k3: bool = False,
    fix_aspect: bool = False,
    model: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], float]:
    """Run OpenCV checkerboard calibration on a list of BGR/gray images."""
    cols, rows = board_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_cm)

    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []
    image_size: Tuple[int, int] = (0, 0)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for idx, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        image_size = (gray.shape[1], gray.shape[0])

        found, corners_subpix = cv2.findChessboardCornersSB(
            gray,
            board_size,
            flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY,
        )
        if not found:
            found, corners = cv2.findChessboardCorners(
                gray,
                board_size,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
            )
            if not found:
                print(f"[WARN] Checkerboard not found in image #{idx + 1}; skipping.")
                continue
            corners_subpix = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        objpoints.append(objp)
        imgpoints.append(corners_subpix)

    if len(objpoints) < 5:
        raise RuntimeError(
            f"Only {len(objpoints)} valid checkerboard images found; need at least 5."
        )

    flags = 0
    if fix_k3:
        flags |= cv2.CALIB_FIX_K3
    if fix_aspect:
        flags |= cv2.CALIB_FIX_ASPECT_RATIO

    rms_err, K, D, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None, flags=flags
    )

    # Tính sai số từng ảnh (dùng numpy để tương thích mọi phiên bản OpenCV 4.x / 5.x)
    per_view_err: List[float] = []
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, D)
        diff = imgpoints[i].reshape(-1, 2) - proj.reshape(-1, 2)
        err = float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))
        per_view_err.append(err)

    good_indices = [i for i, e in enumerate(per_view_err) if e <= 1.0]
    if 8 <= len(good_indices) < len(objpoints):
        dropped = len(objpoints) - len(good_indices)
        print(
            f"[INFO] Tự động loại bỏ {dropped} ảnh mờ/sai số cao (> 1.0 px), "
            f"tính lại trên {len(good_indices)} ảnh tốt nhất..."
        )
        objpoints = [objpoints[i] for i in good_indices]
        imgpoints = [imgpoints[i] for i in good_indices]
        rms_err, K, D, _, _ = cv2.calibrateCamera(
            objpoints, imgpoints, image_size, None, None, flags=flags
        )

    # Chọn mô hình: nếu mô hình không méo (D=0) khớp gần bằng mô hình đầy đủ,
    # dùng D=0 để tránh "khử méo quá tay" (bàn cờ nhỏ không đủ ràng buộc k1, k2).
    if model in ("auto", "zero"):
        zero_flags = (
            cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
            | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO
        )
        rms_zero, K_zero, D_zero, _, _ = cv2.calibrateCamera(
            objpoints, imgpoints, image_size, None, None, flags=zero_flags
        )
        print(f"[INFO] RMS mô hình có méo = {rms_err:.4f} px | RMS mô hình D=0 = {rms_zero:.4f} px")
        if model == "zero" or (rms_zero - rms_err) < 0.05:
            print("[INFO] Chọn mô hình D=0 (ống kính gần như không méo).")
            K, D, rms_err = K_zero, D_zero, rms_zero

    return K.astype(np.float64), D.astype(np.float64), image_size, float(rms_err)


def capture_live_images(
    source: str,
    board_size: Tuple[int, int],
    width: int,
    height: int,
    save_dir: Path | None = None,
) -> List[np.ndarray]:
    """Interactive live capture of checkerboard frames (SPACE=capture, C=calibrate, Q=quit)."""
    src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera source: {source!r}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for old in save_dir.glob("frame_*.png"):
            old.unlink(missing_ok=True)

    captured: List[np.ndarray] = []
    print("Controls: [SPACE] capture frame | [C] finish & calibrate | [Q] quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            vis = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, board_size, None)
            if found:
                cv2.drawChessboardCorners(vis, board_size, corners, found)

            cv2.putText(
                vis,
                f"Captured: {len(captured)} | Found: {found} | SPACE=cap C=cal Q=quit",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if found else (0, 128, 255),
                2,
            )
            cv2.imshow("Intrinsic Calibration", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and found:
                captured.append(frame.copy())
                idx = len(captured)
                if save_dir is not None:
                    cv2.imwrite(str(save_dir / f"frame_{idx:03d}.png"), frame)
                print(f"Captured frame #{idx}")
            elif key in (ord("c"), ord("C")):
                break
            elif key in (ord("q"), ord("Q")):
                captured.clear()
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return captured


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline checkerboard calibration -> saves K, D to calibration_data.npz"
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=None,
        help="Directory containing checkerboard calibration images (*.png, *.jpg).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index or video path for live capture (used if --images-dir is omitted).",
    )
    parser.add_argument(
        "--cols", type=int, default=9, help="Inner checkerboard corners per row."
    )
    parser.add_argument(
        "--rows", type=int, default=6, help="Inner checkerboard corners per column."
    )
    parser.add_argument(
        "--square-cm",
        type=float,
        default=2.5,
        help="Checkerboard square side length in cm.",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--fix-k3",
        action="store_true",
        help="Khóa hệ số méo bậc cao k3=0 (khuyên dùng cho cam góc rộng để tránh cong mép).",
    )
    parser.add_argument(
        "--model",
        choices=("auto", "full", "zero"),
        default="auto",
        help="auto: tự chọn D=0 nếu ống kính gần như không méo; full: luôn dùng k1,k2,p1,p2; zero: ép D=0.",
    )
    parser.add_argument(
        "--fix-aspect",
        action="store_true",
        help="Khóa tỉ lệ fx = fy (khuyên dùng cho cảm biến pixel vuông chuẩn).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="calib_captures",
        help="Thư mục tự động lưu lại các ảnh đã chụp bằng SPACE để tái sử dụng.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="config/calibration_data.npz",
        help="Output .npz path.",
    )
    args = parser.parse_args()

    board_size = (args.cols, args.rows)

    if args.images_dir:
        patterns = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        paths: List[str] = []
        for pat in patterns:
            paths.extend(glob.glob(str(Path(args.images_dir) / pat)))
        paths.sort()
        images = [img for p in paths if (img := cv2.imread(p)) is not None]
        if not images:
            raise FileNotFoundError(f"No readable images found in {args.images_dir}")
    else:
        images = capture_live_images(
            args.source,
            board_size,
            args.width,
            args.height,
            save_dir=Path(args.save_dir),
        )
        if not images:
            print("Calibration cancelled.")
            return

    K, D, image_size, rms_err = calibrate_from_images(
        images,
        board_size=board_size,
        square_size_cm=args.square_cm,
        fix_k3=args.fix_k3,
        fix_aspect=args.fix_aspect,
        model=args.model,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_npz(out_path)
    existing["K"] = K
    existing["D"] = D
    existing["image_size"] = np.array(image_size, dtype=np.int32)
    existing["intrinsic_rms_px"] = np.array(rms_err, dtype=np.float64)
    np.savez(str(out_path), **existing)

    print("\n=== Intrinsic Calibration Complete ===")
    print(f"Image size         : {image_size}")
    print(f"RMS reprojection   : {rms_err:.4f} px")
    print(f"K:\n{K}")
    print(f"D:\n{D.ravel()}")
    print(f"Saved to           : {out_path.resolve()}")

    fx, fy = float(K[0, 0]), float(K[1, 1])
    aspect_diff = abs(fx - fy) / max(fx, fy, 1e-6)
    if rms_err > 0.8 or aspect_diff > 0.05:
        print(
            "\n[WARNING] Chất lượng hiệu chuẩn chưa đạt chuẩn!"
            f" (RMS={rms_err:.3f} px, |fx-fy|/max={aspect_diff*100:.1f}%)."
        )
        print(
            "  Hãy chụp lại 20-25 ảnh bàn cờ: nghiêng 30-45 độ theo nhiều hướng,"
            " phủ đều cả 4 góc/mép khung hình, và thử thêm cờ --fix-k3."
        )

    # Hiển thị nhanh ảnh đã khử méo để kiểm tra trực quan
    sample = images[0]
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, image_size, 0.0, image_size)
    undist = cv2.undistort(sample, K, D, None, new_K)
    cv2.imshow("Undistorted Preview (Nhan phim bat ky de dong)", undist)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
