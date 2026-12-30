"""Quản lý quỹ đạo tham chiếu (csv/), luồng thực nghiệm 2 trạng thái (ALIGN -> RUNNING),
cảnh báo đặt xe xuất phát, vẽ vệt xe di chuyển, và xuất kết quả (.csv + ảnh frame .png + video .mp4).
"""

from __future__ import annotations

import csv
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.birdseye import BirdseyeRectifier


def _wrap_pi(rad: float) -> float:
    return float(math.atan2(math.sin(rad), math.cos(rad)))


@dataclass(slots=True)
class StartAlignmentStatus:
    """Kết quả kiểm tra vị trí & góc hướng đặt xe tại vạch xuất phát."""

    tag_id: int
    pos_err_cm: float
    dx_cm: float        # x_start - x_veh
    dy_cm: float        # y_start - y_veh
    yaw_err_deg: float  # yaw_start - yaw_veh trong [-180, 180] (dương = xoay CCW)
    pos_ok: bool
    yaw_ok: bool
    ready: bool
    message: str


@dataclass(slots=True)
class ReferenceTrajectory:
    """Quỹ đạo tham chiếu nạp từ file CSV (x_m, y_m, [yaw_rad, s_m, t_ref_s])."""

    key: str
    name: str
    path: Path
    points_m: np.ndarray      # shape (N, 2), float64
    points_cm: np.ndarray     # shape (N, 2), float64
    start_yaw_rad: float
    total_length_m: float

    @classmethod
    def from_csv(
        cls,
        csv_path: Union[str, Path],
        key: Optional[str] = None,
        offset_xy_cm: Tuple[float, float] = (0.0, 0.0),
    ) -> "ReferenceTrajectory":
        p = Path(csv_path)
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy file quỹ đạo: {p}")

        pts_m: List[Tuple[float, float]] = []
        s_vals: List[float] = []
        first_yaw: Optional[float] = None
        with p.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            if reader.fieldnames is None or "x_m" not in reader.fieldnames or "y_m" not in reader.fieldnames:
                raise ValueError(f"File {p} phải có cột 'x_m' và 'y_m'.")
            for row in reader:
                if not row or not row.get("x_m") or not row.get("y_m"):
                    continue
                pts_m.append((float(row["x_m"]), float(row["y_m"])))
                if first_yaw is None and row.get("yaw_rad"):
                    first_yaw = _wrap_pi(float(row["yaw_rad"]))
                if row.get("s_m"):
                    s_vals.append(float(row["s_m"]))

        if len(pts_m) < 2:
            raise ValueError(f"File {p} có ít hơn 2 điểm quỹ đạo hợp lệ.")

        arr_m = np.asarray(pts_m, dtype=np.float64)
        ox_cm, oy_cm = float(offset_xy_cm[0]), float(offset_xy_cm[1])
        if ox_cm != 0.0 or oy_cm != 0.0:
            arr_m = arr_m + np.array([[ox_cm * 0.01, oy_cm * 0.01]], dtype=np.float64)
        if first_yaw is None:
            first_yaw = float(
                math.atan2(arr_m[1, 1] - arr_m[0, 1], arr_m[1, 0] - arr_m[0, 0])
            )

        if s_vals:
            total_len = float(s_vals[-1])
        else:
            diffs = np.diff(arr_m, axis=0)
            total_len = float(np.sum(np.linalg.norm(diffs, axis=1)))

        stem = p.stem
        short_key = key or (stem.split("_")[0].upper() if "_" in stem else stem)
        return cls(
            key=short_key,
            name=stem,
            path=p,
            points_m=arr_m,
            points_cm=arr_m * 100.0,
            start_yaw_rad=first_yaw,
            total_length_m=total_len,
        )

    @property
    def start_xy_cm(self) -> np.ndarray:
        return self.points_cm[0]

    def nearest_point_and_error_cm(self, xy_cm: np.ndarray) -> Tuple[np.ndarray, float]:
        """Tính điểm gần nhất trên quỹ đạo và khoảng cách sai số (Cross-Track Error, cm)."""
        p = np.asarray(xy_cm, dtype=np.float64).reshape(2)
        seg_a = self.points_cm[:-1]
        seg_ab = self.points_cm[1:] - seg_a
        seg_len2 = np.sum(seg_ab * seg_ab, axis=1)
        valid = seg_len2 > 1e-12
        seg_a = seg_a[valid]
        seg_ab = seg_ab[valid]
        seg_len2 = seg_len2[valid]

        ap = p[None, :] - seg_a
        t = np.sum(ap * seg_ab, axis=1) / seg_len2
        t = np.clip(t, 0.0, 1.0)
        nearest = seg_a + t[:, None] * seg_ab
        dists = np.linalg.norm(p[None, :] - nearest, axis=1)
        idx = int(np.argmin(dists))
        return nearest[idx], float(dists[idx])

    def check_start_alignment(
        self,
        tag_id: int,
        x_cm: float,
        y_cm: float,
        yaw_rad: float,
        max_pos_err_cm: float = 5.0,
        max_yaw_err_deg: float = 8.0,
    ) -> StartAlignmentStatus:
        """Kiểm tra sai số vị trí & góc hướng của xe so với điểm xuất phát của quỹ đạo."""
        sx, sy = float(self.points_cm[0, 0]), float(self.points_cm[0, 1])
        dx_cm = sx - float(x_cm)
        dy_cm = sy - float(y_cm)
        pos_err_cm = float(math.hypot(dx_cm, dy_cm))

        dyaw_rad = _wrap_pi(self.start_yaw_rad - float(yaw_rad))
        yaw_err_deg = float(math.degrees(dyaw_rad))

        pos_ok = pos_err_cm <= float(max_pos_err_cm)
        yaw_ok = abs(yaw_err_deg) <= float(max_yaw_err_deg)
        ready = pos_ok and yaw_ok

        if ready:
            msg = f"READY! Pos={pos_err_cm:.1f}cm, Yaw={yaw_err_deg:+.1f}deg -> Nhan [R] de chay"
        else:
            parts: List[str] = []
            if not pos_ok:
                parts.append(f"Pos={pos_err_cm:.1f}cm (dX:{dx_cm:+.1f}, dY:{dy_cm:+.1f})")
            if not yaw_ok:
                turn = "CCW" if yaw_err_deg > 0 else "CW"
                parts.append(f"Yaw={yaw_err_deg:+.1f}deg (xoay {turn})")
            msg = "DAT LAI XE! " + " | ".join(parts)

        return StartAlignmentStatus(
            tag_id=int(tag_id),
            pos_err_cm=pos_err_cm,
            dx_cm=dx_cm,
            dy_cm=dy_cm,
            yaw_err_deg=yaw_err_deg,
            pos_ok=pos_ok,
            yaw_ok=yaw_ok,
            ready=ready,
            message=msg,
        )

    def check_path_deviation(
        self,
        x_cm: float,
        y_cm: float,
        max_cte_cm: float = 20.0,
    ) -> Tuple[np.ndarray, float, bool]:
        """Kiểm tra xe có bị lệch khỏi quỹ đạo quá ngưỡng max_cte_cm không."""
        nearest_cm, cte_cm = self.nearest_point_and_error_cm(np.array([x_cm, y_cm], dtype=np.float64))
        return nearest_cm, cte_cm, (cte_cm > float(max_cte_cm))


def load_trajectories(
    traj_dir: Union[str, Path] = "csv",
    offset_xy_cm: Tuple[float, float] = (0.0, 0.0),
) -> Dict[str, ReferenceTrajectory]:
    """Tự động nạp tất cả file *.csv trong thư mục quỹ đạo."""
    d = Path(traj_dir)
    result: Dict[str, ReferenceTrajectory] = {}
    if not d.exists():
        return result
    for p in sorted(d.glob("*.csv")):
        traj = ReferenceTrajectory.from_csv(p, offset_xy_cm=offset_xy_cm)
        result[traj.key] = traj
    return result


RUN_CSV_COLUMNS = [
    "time_s",
    "timestamp_s",
    "tag_id",
    "x_m",
    "y_m",
    "x_cm",
    "y_cm",
    "yaw_rad",
    "yaw_deg",
    "v_mps",
    "omega_radps",
    "cte_cm",
    "tracking_valid",
]


class TrajectoryOverlayManager:
    """Quản lý 2 trạng thái thực nghiệm:
    - STATE 1 (ALIGN)  : Calib vị trí & góc đặt xe xuất phát (chưa vẽ vệt, chưa ghi quỹ đạo).
    - STATE 2 (RUNNING): Nhấn [R] để khởi hành -> vẽ vệt quỹ đạo thực tế & ghi dữ liệu.
                         Nhấn [F] (hoặc [S]) khi chạy xong -> lưu .csv + ảnh frame .png và về ALIGN.
    """

    STATE_ALIGN = "ALIGN"
    STATE_RUNNING = "RUNNING"

    def __init__(
        self,
        traj_dir: Union[str, Path] = "csv",
        initial: Optional[str] = None,
        trail_maxlen: int = 5000,
        start_pos_tol_cm: float = 5.0,
        start_yaw_tol_deg: float = 8.0,
        max_cte_warn_cm: float = 20.0,
        runs_dir: Union[str, Path] = "runs",
        offset_xy_cm: Tuple[float, float] = (0.0, 0.0),
        record_video: bool = True,
        video_fps: float = 25.0,
    ) -> None:
        self.offset_xy_cm = (float(offset_xy_cm[0]), float(offset_xy_cm[1]))
        self.trajectories: Dict[str, ReferenceTrajectory] = load_trajectories(
            traj_dir, offset_xy_cm=self.offset_xy_cm
        )
        self.keys: List[str] = list(self.trajectories.keys())
        self.active_key: Optional[str] = None
        self.runs_dir = Path(runs_dir)

        self.start_pos_tol_cm = float(start_pos_tol_cm)
        self.start_yaw_tol_deg = float(start_yaw_tol_deg)
        self.max_cte_warn_cm = float(max_cte_warn_cm)
        self.record_video = bool(record_video)
        self.video_fps = max(1.0, float(video_fps))

        # 2-State machine: ALIGN (State 1) -> RUNNING (State 2)
        self.state: str = self.STATE_ALIGN
        self.run_start_ts: Optional[float] = None
        self.run_stamp: Optional[str] = None
        self.run_records: List[Dict[str, Any]] = []
        self.trails_cm: Dict[int, Deque[Tuple[float, float]]] = {}
        self.trail_maxlen = int(trail_maxlen)

        self._video_writer: Optional[cv2.VideoWriter] = None
        self._video_path: Optional[Path] = None
        self._video_size: Optional[Tuple[int, int]] = None
        self._video_frames: int = 0
        self._video_failed: bool = False

        self.last_cte_cm: Dict[int, float] = {}
        self.last_start_status: Dict[int, StartAlignmentStatus] = {}
        self.last_rendered_view: Optional[np.ndarray] = None

        if initial:
            self.select(initial)

    @property
    def is_aligning(self) -> bool:
        return self.state == self.STATE_ALIGN

    @property
    def is_running(self) -> bool:
        return self.state == self.STATE_RUNNING

    def select(self, spec: str) -> Optional[ReferenceTrajectory]:
        """Chọn quỹ đạo theo phím tắt (A/B/C/D), tên stem, hoặc đường dẫn file CSV."""
        s = spec.strip()
        if not s or s.lower() in ("none", "off", "0"):
            self.active_key = None
            return None

        up = s.upper()
        if up in self.trajectories:
            self.active_key = up
            return self.trajectories[up]

        for k, t in self.trajectories.items():
            if t.name.lower() == s.lower() or s.lower() in t.name.lower():
                self.active_key = k
                return t

        p = Path(s)
        if p.exists():
            traj = ReferenceTrajectory.from_csv(p, offset_xy_cm=self.offset_xy_cm)
            self.trajectories[traj.key] = traj
            if traj.key not in self.keys:
                self.keys.append(traj.key)
            self.active_key = traj.key
            return traj

        raise FileNotFoundError(
            f"Không tìm thấy quỹ đạo {spec!r}. Các quỹ đạo có sẵn: {self.keys}"
        )

    @property
    def active(self) -> Optional[ReferenceTrajectory]:
        return self.trajectories.get(self.active_key) if self.active_key else None

    def _release_video_writer(self) -> Tuple[Optional[Path], int]:
        """Đóng VideoWriter nếu đang mở và trả về (đường dẫn file, số frame đã ghi)."""
        path = self._video_path
        frames = self._video_frames
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        self._video_path = None
        self._video_size = None
        self._video_frames = 0
        self._video_failed = False
        return path, frames

    def close(self) -> None:
        """Giải phóng tài nguyên VideoWriter khi tắt chương trình."""
        self._release_video_writer()

    def write_video_frame(self, frame_bgr: Optional[np.ndarray]) -> None:
        """Lưu lại frame HUD hoàn chỉnh và ghi vào file .mp4 khi đang ở STATE 2 (RUNNING)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return
        self.last_rendered_view = frame_bgr

        if not self.is_running or not self.record_video or self._video_failed:
            return

        if self._video_writer is None:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            if not self.run_stamp:
                self.run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            traj_tag = self.active.name if self.active is not None else "free_run"
            mp4_path = self.runs_dir / f"run_{traj_tag}_{self.run_stamp}.mp4"
            h, w = frame_bgr.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_path), fourcc, self.video_fps, (w, h))
            if not writer.isOpened():
                print(f"[WARN] Không thể mở VideoWriter cho {mp4_path}; bỏ qua quay video lượt này.")
                self._video_failed = True
                return
            self._video_writer = writer
            self._video_path = mp4_path
            self._video_size = (w, h)
            self._video_frames = 0

        if self._video_size is not None:
            tw, th = self._video_size
            if frame_bgr.shape[1] != tw or frame_bgr.shape[0] != th:
                frame_out = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
            else:
                frame_out = frame_bgr
            self._video_writer.write(frame_out)
            self._video_frames += 1

    def start_run(self) -> None:
        """Chuyển từ State 1 (ALIGN) sang State 2 (RUNNING): xóa vệt cũ & bắt đầu ghi quỹ đạo + video."""
        self._release_video_writer()
        self.trails_cm.clear()
        self.run_records.clear()
        self.last_cte_cm.clear()
        self.run_start_ts = None
        self.run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.state = self.STATE_RUNNING

        traj_name = self.active.name if self.active is not None else "free_run"
        warn_note = ""
        if self.last_start_status:
            st = next(iter(self.last_start_status.values()))
            if not st.ready:
                warn_note = f" (Luu y: sai so xuat phat Pos={st.pos_err_cm:.1f}cm, Yaw={st.yaw_err_deg:+.1f}deg)"
        rec_txt = "CSV + anh + video MP4" if self.record_video else "CSV + anh"
        print(f"\n[STATE 2: RUNNING] Khoi hanh quy dao '{traj_name}'! Nhan [F] khi chay xong de luu {rec_txt}.{warn_note}")

    def record_running_state(
        self,
        timestamp_s: float,
        tag_id: int,
        x_m: float,
        y_m: float,
        yaw_rad: float,
        v_mps: float,
        omega_radps: float,
        tracking_valid: bool,
    ) -> Optional[float]:
        """Chỉ gọi khi đang ở State 2 (RUNNING): lưu vệt vẽ và ghi 1 dòng quỹ đạo."""
        if not self.is_running:
            return None

        if self.run_start_ts is None:
            self.run_start_ts = float(timestamp_s)

        x_cm, y_cm = float(x_m) * 100.0, float(y_m) * 100.0
        q = self.trails_cm.get(tag_id)
        if q is None:
            q = deque(maxlen=self.trail_maxlen)
            self.trails_cm[tag_id] = q
        q.append((x_cm, y_cm))

        cte_cm: float = float("nan")
        if self.active is not None:
            _, cte_cm = self.active.nearest_point_and_error_cm(np.array([x_cm, y_cm], dtype=np.float64))
            self.last_cte_cm[tag_id] = cte_cm

        self.run_records.append(
            {
                "time_s": float(timestamp_s) - self.run_start_ts,
                "timestamp_s": float(timestamp_s),
                "tag_id": int(tag_id),
                "x_m": float(x_m),
                "y_m": float(y_m),
                "x_cm": x_cm,
                "y_cm": y_cm,
                "yaw_rad": float(yaw_rad),
                "yaw_deg": float(math.degrees(yaw_rad)),
                "v_mps": float(v_mps),
                "omega_radps": float(omega_radps),
                "cte_cm": cte_cm,
                "tracking_valid": int(tracking_valid),
            }
        )
        return None if math.isnan(cte_cm) else cte_cm

    def finish_and_save_run(
        self, final_frame_bgr: Optional[np.ndarray] = None
    ) -> Optional[Tuple[Path, Optional[Path]]]:
        """Kết thúc State 2 (RUNNING): lưu file quỹ đạo .csv + ảnh frame .png + video .mp4 rồi quay về State 1 (ALIGN)."""
        video_path, video_frames = self._release_video_writer()

        if not self.run_records:
            if video_path is not None and video_path.exists() and video_frames == 0:
                video_path.unlink(missing_ok=True)
            print("[INFO] Chưa có điểm quỹ đạo nào được ghi; quay về State 1 (ALIGN).")
            self.state = self.STATE_ALIGN
            self.run_stamp = None
            return None

        self.runs_dir.mkdir(parents=True, exist_ok=True)
        stamp = self.run_stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        traj_tag = self.active.name if self.active is not None else "free_run"

        csv_path = self.runs_dir / f"run_{traj_tag}_{stamp}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=RUN_CSV_COLUMNS)
            writer.writeheader()
            for r in self.run_records:
                writer.writerow(
                    {
                        "time_s": f"{r['time_s']:.6f}",
                        "timestamp_s": f"{r['timestamp_s']:.6f}",
                        "tag_id": r["tag_id"],
                        "x_m": f"{r['x_m']:.6f}",
                        "y_m": f"{r['y_m']:.6f}",
                        "x_cm": f"{r['x_cm']:.3f}",
                        "y_cm": f"{r['y_cm']:.3f}",
                        "yaw_rad": f"{r['yaw_rad']:.6f}",
                        "yaw_deg": f"{r['yaw_deg']:.3f}",
                        "v_mps": f"{r['v_mps']:.5f}",
                        "omega_radps": f"{r['omega_radps']:.5f}",
                        "cte_cm": "" if math.isnan(r["cte_cm"]) else f"{r['cte_cm']:.3f}",
                        "tracking_valid": r["tracking_valid"],
                    }
                )

        # Tính thống kê tóm tắt
        ctes = [r["cte_cm"] for r in self.run_records if not math.isnan(r["cte_cm"])]
        xs = np.array([r["x_m"] for r in self.run_records], dtype=np.float64)
        ys = np.array([r["y_m"] for r in self.run_records], dtype=np.float64)
        dist_m = float(np.sum(np.hypot(np.diff(xs), np.diff(ys)))) if len(xs) >= 2 else 0.0
        dur_s = float(self.run_records[-1]["time_s"])
        mad_cm = float(np.mean(ctes)) if ctes else float("nan")
        max_cte_cm = float(np.max(ctes)) if ctes else float("nan")

        # Lưu lại ảnh frame cuối cùng có trọn bộ quỹ đạo đã chạy
        frame_to_save = final_frame_bgr if final_frame_bgr is not None else self.last_rendered_view
        png_path: Optional[Path] = None
        if frame_to_save is not None:
            snapshot = frame_to_save.copy()
            summary_txt = (
                f"SAVED: {traj_tag} | pts={len(self.run_records)} | "
                f"dist={dist_m:.2f}m | t={dur_s:.1f}s"
            )
            if ctes:
                summary_txt += f" | MAD={mad_cm:.2f}cm | MaxCTE={max_cte_cm:.2f}cm"
            cv2.rectangle(snapshot, (6, snapshot.shape[0] - 42), (snapshot.shape[1] - 6, snapshot.shape[0] - 6), (25, 25, 25), -1)
            cv2.putText(
                snapshot,
                summary_txt,
                (12, snapshot.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            png_path = self.runs_dir / f"run_{traj_tag}_{stamp}.png"
            cv2.imwrite(str(png_path), snapshot)

        print("\n=== KET THUC CHUYEN CHAY & DA LUU ===")
        print(f"  Quy dao      : {traj_tag}")
        print(f"  So diem ghi  : {len(self.run_records)} diem | Thoi gian: {dur_s:.2f} s | Quang duong: {dist_m:.2f} m")
        if ctes:
            print(f"  Sai so bam   : MAD = {mad_cm:.2f} cm | Max CTE = {max_cte_cm:.2f} cm")
        print(f"  File CSV     : {csv_path.resolve()}")
        if png_path is not None:
            print(f"  Anh frame    : {png_path.resolve()}")
        if video_path is not None and video_frames > 0:
            print(f"  Video MP4    : {video_path.resolve()} ({video_frames} frames @ {self.video_fps:.0f} FPS)")
        print("  -> Da quay ve STATE 1 (ALIGN) cho luot chay tiep theo.\n")

        self.state = self.STATE_ALIGN
        self.run_records.clear()
        self.run_start_ts = None
        self.run_stamp = None
        return (csv_path, png_path)

    def check_start_pose(
        self, tag_id: int, x_cm: float, y_cm: float, yaw_rad: float
    ) -> Optional[StartAlignmentStatus]:
        """Kiểm tra sai số đặt xe xuất phát so với quỹ đạo đang chọn."""
        traj = self.active
        if traj is None:
            return None
        st = traj.check_start_alignment(
            tag_id=tag_id,
            x_cm=x_cm,
            y_cm=y_cm,
            yaw_rad=yaw_rad,
            max_pos_err_cm=self.start_pos_tol_cm,
            max_yaw_err_deg=self.start_yaw_tol_deg,
        )
        self.last_start_status[tag_id] = st
        return st

    def handle_key(self, key: int) -> bool:
        """Phím nóng:
          [1-4] Chọn quỹ đạo A-D (chỉ khi đang ở State 1 ALIGN)
          [R]   Chuyển từ State 1 (ALIGN) -> State 2 (RUNNING) để khởi hành
          [F]/[S] Kết thúc State 2 (RUNNING), lưu .csv + ảnh .png và quay về State 1 (ALIGN)
          [C]   Xóa vệt đã vẽ
          [0]   Tắt quỹ đạo tham chiếu
        """
        if key in (ord("r"), ord("R")):
            if self.is_aligning:
                self.start_run()
            else:
                print("[INFO] Đang ở STATE 2 (RUNNING). Nhấn [F] hoặc [S] để kết thúc & lưu.")
            return True

        if key in (ord("f"), ord("F"), ord("s"), ord("S")):
            if self.is_running:
                self.finish_and_save_run()
            else:
                print("[INFO] Đang ở STATE 1 (ALIGN). Nhấn [R] để bắt đầu chạy trước khi lưu.")
            return True

        if key in (ord("1"), ord("2"), ord("3"), ord("4")):
            if self.is_running:
                print("[WARN] Đang chạy! Hãy nhấn [F] để lưu chuyến hiện tại trước khi đổi quỹ đạo.")
                return True
            idx = key - ord("1")
            if idx < len(self.keys):
                self.active_key = self.keys[idx]
                self.trails_cm.clear()
                t = self.active
                if t is not None:
                    print(f"[TRAJ] Chuyển sang: {t.name} ({t.total_length_m:.2f} m) [STATE 1: ALIGN]")
                return True

        if key == ord("0"):
            if self.is_aligning:
                self.active_key = None
                print("[TRAJ] Đã tắt hiển thị quỹ đạo.")
            return True

        if key in (ord("c"), ord("C")):
            self.trails_cm.clear()
            print("[TRAJ] Đã xóa vệt xe chạy.")
            return True

        return False

    def draw(
        self,
        view_bgr: np.ndarray,
        rectifier: BirdseyeRectifier,
        vehicle_poses: Optional[List[Tuple[int, float, float, float]]] = None,
    ) -> np.ndarray:
        """Vẽ quỹ đạo, trạng thái 2-state (ALIGN / RUNNING), cảnh báo đặt xe và vệt xe chạy."""
        out = view_bgr
        traj = self.active

        # 1. Vẽ quỹ đạo tham chiếu (Start + vòng dung sai + mũi tên xuất phát + End)
        if traj is not None:
            px_pts = rectifier.floor_to_view(traj.points_cm).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [px_pts], isClosed=False, color=(240, 180, 120), thickness=6, lineType=cv2.LINE_AA)
            cv2.polylines(out, [px_pts], isClosed=False, color=(200, 90, 0), thickness=2, lineType=cv2.LINE_AA)

            p_start = tuple(px_pts[0, 0].tolist())
            p_end = tuple(px_pts[-1, 0].tolist())
            tol_px = max(6, int(round(self.start_pos_tol_cm * rectifier.px_per_cm)))
            cv2.circle(out, p_start, tol_px, (0, 220, 0), 2, cv2.LINE_AA)

            sx, sy = float(traj.points_cm[0, 0]), float(traj.points_cm[0, 1])
            tip_cm = np.array(
                [[sx + 30.0 * math.cos(traj.start_yaw_rad), sy + 30.0 * math.sin(traj.start_yaw_rad)]]
            )
            p_tip = tuple(rectifier.floor_to_view(tip_cm)[0].astype(int))
            cv2.arrowedLine(out, p_start, p_tip, (0, 180, 0), 2, tipLength=0.3)
            cv2.circle(out, p_start, 5, (0, 220, 0), -1, cv2.LINE_AA)
            cv2.rectangle(out, (p_end[0] - 6, p_end[1] - 6), (p_end[0] + 6, p_end[1] + 6), (0, 0, 220), -1)

        # 2. Banner hiển thị State hiện tại ở góc trên-phải
        if self.is_aligning:
            st_txt = "STATE 1: ALIGN START  |  [R]=Khoi hanh  [1-4]=Doi quy dao"
            st_bg = (180, 100, 0)
        else:
            rec_badge = " [REC MP4]" if self.record_video else ""
            save_hint = "CSV+PNG+MP4" if self.record_video else "CSV+PNG"
            st_txt = f"STATE 2: RUNNING{rec_badge} ({len(self.run_records)} pts)  |  [F]=Ket thuc & Luu {save_hint}"
            st_bg = (0, 140, 0)
        (sw, sh), _ = cv2.getTextSize(st_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        cv2.rectangle(out, (out.shape[1] - sw - 20, 6), (out.shape[1] - 6, sh + 18), st_bg, -1)
        cv2.putText(out, st_txt, (out.shape[1] - sw - 13, sh + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

        # 3. Vẽ vệt đường đi thực tế (chỉ có dữ liệu khi đang RUNNING hoặc vừa hoàn thành)
        for _, q in self.trails_cm.items():
            if len(q) >= 2:
                arr = np.asarray(q, dtype=np.float64)
                trail_px = rectifier.floor_to_view(arr).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [trail_px], isClosed=False, color=(0, 140, 255), thickness=3, lineType=cv2.LINE_AA)

        # 4. Hiển thị theo từng State
        if traj is not None and vehicle_poses:
            y_cursor = 48
            for tag_id, x_cm, y_cm, yaw_rad in vehicle_poses:
                p_veh = tuple(rectifier.floor_to_view(np.array([[x_cm, y_cm]]))[0].astype(int))

                if self.is_aligning:
                    # STATE 1: chỉ tập trung kiểm tra & cảnh báo đặt xe xuất phát
                    st = self.check_start_pose(tag_id, x_cm, y_cm, yaw_rad)
                    if st is not None:
                        banner_bg = (0, 150, 0) if st.ready else (0, 0, 210)
                        if not st.ready:
                            p_start_px = tuple(
                                rectifier.floor_to_view(traj.start_xy_cm.reshape(1, 2))[0].astype(int)
                            )
                            cv2.arrowedLine(out, p_veh, p_start_px, (0, 0, 255), 2, tipLength=0.15)
                        txt = f"[ID{tag_id}] {st.message}"
                        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                        cv2.rectangle(out, (8, y_cursor - th - 6), (16 + tw, y_cursor + 6), banner_bg, -1)
                        cv2.putText(out, txt, (12, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                        y_cursor += 28
                else:
                    # STATE 2 (RUNNING): hiển thị CTE & cảnh báo OFF-TRACK
                    nearest_cm, cte_cm, off_track = traj.check_path_deviation(
                        x_cm, y_cm, max_cte_cm=self.max_cte_warn_cm
                    )
                    self.last_cte_cm[tag_id] = cte_cm
                    p_ref = tuple(rectifier.floor_to_view(nearest_cm.reshape(1, 2))[0].astype(int))
                    cv2.line(out, p_veh, p_ref, (0, 0, 255), 1, cv2.LINE_AA)
                    cv2.circle(out, p_ref, 4, (0, 0, 255), -1)

                    cte_color = (0, 0, 255) if off_track else (200, 90, 0)
                    cte_txt = f"ID{tag_id} CTE: {cte_cm:.1f} cm" + (" [OFF-TRACK!]" if off_track else "")
                    cv2.putText(out, cte_txt, (10, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.58, cte_color, 2, cv2.LINE_AA)
                    y_cursor += 24

        self.last_rendered_view = out.copy()
        return out
