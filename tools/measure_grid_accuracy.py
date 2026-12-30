"""Đo tự động lưới 45 điểm chuẩn (0..480 x 0..240 cm, bước 60 cm) bằng AprilTag (mặc định ID 11).

Cách hoạt động:
  - Di chuyển Tag 11 đến gần một giao điểm lưới (X-real, Y-real) bất kỳ.
  - Giữ yên Tag 11 khoảng 5 giây (tự động đếm ngược trên màn hình + phát tiếng bíp khi xong).
  - Script lấy trung bình toàn bộ mẫu trong 5 giây (làm tròn 4 chữ số sau dấu phẩy)
    và tự động cập nhật ngay vào bảng CSV (X-real, Y-real, X-cam, Y-cam, ...).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


def _beep(freq: int = 1200, dur_ms: int = 180) -> None:
    try:
        import winsound

        winsound.Beep(freq, dur_ms)
    except Exception:
        pass


def build_grid_points(
    x_max: int = 480, y_max: int = 240, step: int = 60
) -> List[Tuple[int, int]]:
    pts: List[Tuple[int, int]] = []
    for x in range(0, x_max + 1, step):
        for y in range(0, y_max + 1, step):
            pts.append((x, y))
    return pts


def save_grid_csv(
    out_path: Path,
    grid_pts: List[Tuple[int, int]],
    results: Dict[Tuple[int, int], Dict[str, float]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "X-real",
        "Y-real",
        "X-cam",
        "Y-cam",
        "Err-X",
        "Err-Y",
        "Err-Norm",
        "Std-X",
        "Std-Y",
        "Samples",
    ]
    with out_path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for gx, gy in grid_pts:
            rec = results.get((gx, gy))
            if rec is None:
                writer.writerow(
                    {
                        "X-real": gx,
                        "Y-real": gy,
                        "X-cam": "",
                        "Y-cam": "",
                        "Err-X": "",
                        "Err-Y": "",
                        "Err-Norm": "",
                        "Std-X": "",
                        "Std-Y": "",
                        "Samples": "",
                    }
                )
            else:
                writer.writerow(
                    {
                        "X-real": gx,
                        "Y-real": gy,
                        "X-cam": f"{rec['x_cam']:.4f}",
                        "Y-cam": f"{rec['y_cam']:.4f}",
                        "Err-X": f"{rec['err_x']:+.4f}",
                        "Err-Y": f"{rec['err_y']:+.4f}",
                        "Err-Norm": f"{rec['err_norm']:.4f}",
                        "Std-X": f"{rec['std_x']:.4f}",
                        "Std-Y": f"{rec['std_y']:.4f}",
                        "Samples": int(rec["samples"]),
                    }
                )


def load_existing_csv(csv_path: Path) -> Dict[Tuple[int, int], Dict[str, float]]:
    loaded: Dict[Tuple[int, int], Dict[str, float]] = {}
    if not csv_path.exists():
        return loaded
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            if not row.get("X-cam") or not row.get("Y-cam"):
                continue
            gx, gy = int(float(row["X-real"])), int(float(row["Y-real"]))
            xc, yc = float(row["X-cam"]), float(row["Y-cam"])
            ex = xc - gx
            ey = yc - gy
            loaded[(gx, gy)] = {
                "x_cam": xc,
                "y_cam": yc,
                "err_x": ex,
                "err_y": ey,
                "err_norm": math.hypot(ex, ey),
                "std_x": float(row["Std-X"]) if row.get("Std-X") else 0.0,
                "std_y": float(row["Std-Y"]) if row.get("Std-Y") else 0.0,
                "samples": int(float(row["Samples"])) if row.get("Samples") else 0,
            }
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đo tự động bảng tọa độ lưới 60x60 cm (0..480 x 0..240 cm) bằng Tag 11 (giữ 5s/điểm)."
    )
    parser.add_argument("--source", type=str, default="1", help="Chỉ số camera (mặc định: 1).")
    parser.add_argument("--config", type=str, default="config/system_config.yaml")
    parser.add_argument("--calib", type=str, default="config/calibration_data.npz")
    parser.add_argument("--tag-id", type=int, default=11, help="ID của AprilTag dùng để đo (mặc định: 11).")
    parser.add_argument("--tag-height-cm", type=float, default=0.0, help="Độ cao so với mặt phẳng H (cm). Mặc định 0.0.")
    parser.add_argument("--hold-seconds", type=float, default=5.0, help="Thời gian giữ cố định mỗi điểm (giây). Mặc định 5.0.")
    parser.add_argument("--snap-radius-cm", type=float, default=20.0, help="Bán kính nhận diện gần điểm lưới (cm). Mặc định 20.0.")
    parser.add_argument("--still-tol-cm", type=float, default=1.8, help="Ngưỡng rung tối đa để tính là đang giữ yên (cm). Mặc định 1.8.")
    parser.add_argument("--step-cm", type=int, default=60, help="Bước lưới (cm). Mặc định 60.")
    parser.add_argument("--output", type=str, default=None, help="Đường dẫn file CSV kết quả (mặc định runs/grid_tag11_<ts>.csv).")
    parser.add_argument("--resume", type=str, default=None, help="Đọc tiếp từ file CSV đã đo dở trước đó.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    calib_cfg = cfg.get("calibration", {})
    cam_cfg = cfg.get("camera", {})
    alpha = float(calib_cfg.get("undistort_alpha", 0.0))
    cam_w = int(cam_cfg.get("width", 1280))
    cam_h = int(cam_cfg.get("height", 720))

    with np.load(args.calib) as npz:
        calib = {k: npz[k] for k in npz.files}

    grid_pts = build_grid_points(480, 240, args.step_cm)
    grid_arr = np.asarray(grid_pts, dtype=np.float64)

    if args.output:
        out_path = Path(args.output)
    elif args.resume:
        out_path = Path(args.resume)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path("runs") / f"grid_tag{args.tag_id}_{stamp}.csv"

    results: Dict[Tuple[int, int], Dict[str, float]] = {}
    if args.resume:
        results = load_existing_csv(Path(args.resume))
        print(f"[RESUME] Đã nạp sẵn {len(results)}/{len(grid_pts)} điểm từ {args.resume}")
    save_grid_csv(out_path, grid_pts, results)

    src: int | str = int(args.source) if args.source.isdigit() else args.source
    if isinstance(src, int) and sys.platform == "win32":
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(src)
    else:
        cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        raise RuntimeError(f"Không mở được camera: {args.source!r}")

    if cam_cfg.get("fourcc"):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(cam_cfg["fourcc"])))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
    cap.set(cv2.CAP_PROP_FPS, int(cam_cfg.get("fps", 30)))
    if cam_cfg.get("auto_exposure") is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, float(cam_cfg["auto_exposure"]))
    if cam_cfg.get("exposure") is not None:
        cap.set(cv2.CAP_PROP_EXPOSURE, float(cam_cfg["exposure"]))

    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        raise RuntimeError("Không đọc được khung hình từ camera.")

    h, w = first.shape[:2]
    clahe_grid = calib_cfg.get("clahe_tile_grid", [8, 8])
    pre = ImagePreprocessor(
        calib["K"],
        calib["D"],
        (w, h),
        alpha=alpha,
        clahe_enabled=bool(calib_cfg.get("clahe_enabled", False)),
        clahe_clip_limit=float(calib_cfg.get("clahe_clip_limit", 2.0)),
        clahe_tile_grid=(int(clahe_grid[0]), int(clahe_grid[1])),
    )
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
        nthreads=int(cfg.get("apriltag", {}).get("nthreads", 4)),
        quad_decimate=float(cfg.get("apriltag", {}).get("quad_decimate", 1.0)),
        refine_edges=1,
        decode_sharpening=float(cfg.get("apriltag", {}).get("decode_sharpening", 0.5)),
        min_decision_margin=float(cfg.get("apriltag", {}).get("min_decision_margin", 15.0)),
        target_tag_ids=[args.tag_id],
        allow_opencv_fallback=True,
    )

    print("=== DO LUOI TOA DO TU DONG (60x60 cm) ===")
    print(f"  Tag theo doi : ID {args.tag_id}")
    print(f"  Tong so diem : {len(grid_pts)} diem (0..480 x 0..240 cm, buoc {args.step_cm} cm)")
    print(f"  Thoi gian giu: {args.hold_seconds:.1f} giay / diem (ban kinh nhan <= {args.snap_radius_cm:.1f} cm)")
    print(f"  File luu CSV : {out_path.resolve()}")
    print("  Phim nong    : [R]=Do lai diem hien tai | [D]=Xoa diem gan nhat | [Q]/[ESC]=Thoat\n")

    active_pt: Optional[Tuple[int, int]] = None
    anchor_xy: Optional[np.ndarray] = None
    hold_start_t: Optional[float] = None
    samples: List[Tuple[float, float]] = []
    locked_pt: Optional[Tuple[int, int]] = None
    last_status_msg = "Dua Tag 11 vao diem luoi bat ky va giu yen 5 giay..."
    last_capture_flash_t = 0.0

    win = f"Do Luoi 60x60 cm - Tag {args.tag_id} ([R]=Do lai | [D]=Xoa | [Q]=Thoat)"
    scale = float(cfg.get("display", {}).get("scale", 0.8))

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            now = time.perf_counter()
            gray = pre.process(frame)
            dets = detector.detect(gray)

            view = cv2.cvtColor(rect.warp(gray), cv2.COLOR_GRAY2BGR)
            view = rect.draw_metric_grid(view, step_cm=float(args.step_cm))

            tag_xy: Optional[np.ndarray] = None
            nearest_pt: Optional[Tuple[int, int]] = None
            nearest_dist_cm = 1e9

            if dets:
                det = dets[0]
                raw_xy = mapper.pixel_to_floor(det.center.reshape(1, 2))[0]
                tag_xy = kinematics.correct_parallax(raw_xy)
                dists = np.linalg.norm(grid_arr - tag_xy[None, :], axis=1)
                idx = int(np.argmin(dists))
                nearest_dist_cm = float(dists[idx])
                nearest_pt = grid_pts[idx]

            # Logic tự động giữ 5 giây và ghi nhận điểm lưới
            progress = 0.0
            if tag_xy is not None and nearest_pt is not None and nearest_dist_cm <= args.snap_radius_cm:
                if locked_pt is not None and nearest_pt != locked_pt:
                    locked_pt = None

                if locked_pt == nearest_pt:
                    last_status_msg = (
                        f"DA LUU ({nearest_pt[0]}, {nearest_pt[1]})! "
                        f"Di chuyen sang diem tiep theo (hoac nhan [R] de do lai)."
                    )
                else:
                    if active_pt != nearest_pt or anchor_xy is None or hold_start_t is None:
                        active_pt = nearest_pt
                        anchor_xy = tag_xy.copy()
                        hold_start_t = now
                        samples = [(float(tag_xy[0]), float(tag_xy[1]))]
                    else:
                        move_cm = float(np.linalg.norm(tag_xy - anchor_xy))
                        if move_cm > args.still_tol_cm:
                            anchor_xy = tag_xy.copy()
                            hold_start_t = now
                            samples = [(float(tag_xy[0]), float(tag_xy[1]))]
                        else:
                            samples.append((float(tag_xy[0]), float(tag_xy[1])))

                    elapsed = now - (hold_start_t or now)
                    progress = min(1.0, elapsed / max(args.hold_seconds, 0.1))
                    last_status_msg = (
                        f"DANG DO ({nearest_pt[0]}, {nearest_pt[1]}) ... "
                        f"{elapsed:.1f}/{args.hold_seconds:.1f}s ({len(samples)} mau) - GIU YEN!"
                    )

                    if elapsed >= args.hold_seconds and len(samples) >= 5:
                        arr = np.asarray(samples, dtype=np.float64)
                        mx = float(np.mean(arr[:, 0]))
                        my = float(np.mean(arr[:, 1]))
                        sx = float(np.std(arr[:, 0]))
                        sy = float(np.std(arr[:, 1]))
                        ex = mx - nearest_pt[0]
                        ey = my - nearest_pt[1]
                        en = math.hypot(ex, ey)
                        results[nearest_pt] = {
                            "x_cam": mx,
                            "y_cam": my,
                            "err_x": ex,
                            "err_y": ey,
                            "err_norm": en,
                            "std_x": sx,
                            "std_y": sy,
                            "samples": len(samples),
                        }
                        save_grid_csv(out_path, grid_pts, results)
                        _beep(1300, 180)
                        print(
                            f"[{len(results):2d}/{len(grid_pts)}] "
                            f"Real=({nearest_pt[0]:3d}, {nearest_pt[1]:3d}) -> "
                            f"Cam=({mx:8.4f}, {my:8.4f}) cm | "
                            f"Err=({ex:+.4f}, {ey:+.4f}) norm={en:.4f} cm | "
                            f"std=({sx:.4f}, {sy:.4f}) n={len(samples)}"
                        )
                        locked_pt = nearest_pt
                        active_pt = None
                        anchor_xy = None
                        hold_start_t = None
                        samples = []
                        last_capture_flash_t = now
                        progress = 1.0
            else:
                if tag_xy is None:
                    # Cho phép rớt 1-2 frame lóa mà không reset ngay, nhưng nếu quá lâu thì dừng
                    if hold_start_t is not None and (now - hold_start_t) > args.hold_seconds + 1.5:
                        active_pt = None
                        anchor_xy = None
                        hold_start_t = None
                        samples = []
                    last_status_msg = f"Chua thay Tag {args.tag_id}..."
                else:
                    active_pt = None
                    anchor_xy = None
                    hold_start_t = None
                    samples = []
                    locked_pt = None
                    last_status_msg = (
                        f"Tag {args.tag_id} o ({tag_xy[0]:.2f}, {tag_xy[1]:.2f}) cm "
                        f"(cach diem gan nhat {nearest_dist_cm:.1f} cm > {args.snap_radius_cm:.0f} cm)"
                    )

            # Vẽ tất cả 45 điểm lưới lên bản đồ
            px_grid = rect.floor_to_view(grid_arr).astype(int)
            for (gx, gy), (px, py) in zip(grid_pts, px_grid):
                is_done = (gx, gy) in results
                is_curr = active_pt == (gx, gy)
                if is_curr:
                    cv2.circle(view, (px, py), 11, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(view, (px, py), 5, (0, 255, 255), -1, cv2.LINE_AA)
                elif is_done:
                    cv2.circle(view, (px, py), 6, (0, 220, 0), -1, cv2.LINE_AA)
                else:
                    cv2.circle(view, (px, py), 4, (140, 140, 140), -1, cv2.LINE_AA)

            # Vẽ vị trí hiện tại của Tag 11
            if tag_xy is not None:
                p_t = tuple(rect.floor_to_view(tag_xy.reshape(1, 2))[0].astype(int))
                cv2.circle(view, p_t, 7, (0, 140, 255), -1, cv2.LINE_AA)
                cv2.putText(
                    view,
                    f"ID{args.tag_id} ({tag_xy[0]:.4f}, {tag_xy[1]:.4f})",
                    (p_t[0] + 10, p_t[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Thanh header thông tin & thanh tiến trình 5 giây ở phía trên
            header_h = 74
            header = np.full((header_h, view.shape[1], 3), (26, 26, 30), dtype=np.uint8)
            done_txt = f"TIEN DO: {len(results)}/{len(grid_pts)} diem  |  File: {out_path.name}"
            cv2.putText(header, done_txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 255, 120), 2, cv2.LINE_AA)

            msg_col = (0, 255, 255) if progress > 0 else (220, 220, 220)
            if (now - last_capture_flash_t) < 1.2:
                msg_col = (80, 255, 80)
            cv2.putText(header, last_status_msg, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.56, msg_col, 2, cv2.LINE_AA)

            # Thanh progress bar 5s
            bar_w = int((view.shape[1] - 24) * progress)
            cv2.rectangle(header, (12, 60), (view.shape[1] - 12, 69), (60, 60, 65), -1)
            if bar_w > 0:
                bar_col = (0, 230, 0) if progress >= 1.0 else (0, 210, 255)
                cv2.rectangle(header, (12, 60), (12 + bar_w, 69), bar_col, -1)

            hud = np.vstack([header, view])
            if scale != 1.0:
                hud = cv2.resize(hud, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            cv2.imshow(win, hud)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("r"), ord("R")):
                locked_pt = None
                active_pt = None
                anchor_xy = None
                hold_start_t = None
                samples = []
                print("[INFO] Cho phep do lai diem hien tai.")
            elif key in (ord("d"), ord("D")) and nearest_pt is not None:
                if nearest_pt in results:
                    del results[nearest_pt]
                    save_grid_csv(out_path, grid_pts, results)
                    locked_pt = None
                    print(f"[INFO] Da xoa diem ({nearest_pt[0]}, {nearest_pt[1]}).")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        save_grid_csv(out_path, grid_pts, results)

    print(f"\n=== HOAN THANH DO LUOI ({len(results)}/{len(grid_pts)} diem) ===")
    print(f"File CSV da luu: {out_path.resolve()}")
    if results:
        errs = [r["err_norm"] for r in results.values()]
        print(
            f"Sai so tong hop: Mean = {np.mean(errs):.4f} cm | "
            f"RMSE = {np.sqrt(np.mean(np.square(errs))):.4f} cm | "
            f"Max = {np.max(errs):.4f} cm"
        )


if __name__ == "__main__":
    main()
