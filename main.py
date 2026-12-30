"""Main real-time 5-stage Overhead AprilTag Localization pipeline for NMPC."""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import yaml

from src.async_logger import AsyncCSVLogger
from src.birdseye import BirdseyeRectifier, build_rectifier_from_config
from src.trajectory_overlay import TrajectoryOverlayManager
from src.camera_handler import CameraHandler, MockCameraHandler
from src.homography_mapper import HomographyMapper
from src.parallax_kinematics import ParallaxKinematics, VehicleMeasurement
from src.preprocessor import ImagePreprocessor
from src.state_estimator import MultiVehicleStateEstimator, VehicleState
from src.tag_detector import AprilTagDetector, TagDetection
from src.udp_broadcaster import UDPBroadcaster


def generate_default_calibration(
    calib_path: Path,
    arena_w_cm: float = 486.0,
    arena_h_cm: float = 303.0,
    img_w: int = 1280,
    img_h: int = 720,
) -> Dict[str, np.ndarray]:
    """Generate a physically consistent overhead calibration_data.npz for mock/testing."""
    K = np.array(
        [
            [800.0, 0.0, img_w * 0.5],
            [0.0, 800.0, img_h * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    D = np.zeros(5, dtype=np.float64)

    # Interior reference points mapped so +X_w -> +u (right), +Y_w -> -v (up, right-hand rule)
    # Scale ~ 2.2 px/cm with generous margin around the 486 cm x 303 cm arena
    scale = min((img_w * 0.88) / arena_w_cm, (img_h * 0.88) / arena_h_cm)
    cx_w, cy_w = arena_w_cm * 0.5, arena_h_cm * 0.5

    world_pts = np.array(
        [
            [80.0, 60.0],
            [406.0, 60.0],
            [406.0, 243.0],
            [80.0, 243.0],
            [243.0, 151.5],
        ],
        dtype=np.float64,
    )
    pixel_pts = np.column_stack(
        [
            img_w * 0.5 + (world_pts[:, 0] - cx_w) * scale,
            img_h * 0.5 - (world_pts[:, 1] - cy_w) * scale,
        ]
    )

    H, _, _ = HomographyMapper.calibrate(pixel_pts, world_pts)
    mapper = HomographyMapper(H)
    nadir_xy = np.array(mapper.compute_nadir_point(K[0, 2], K[1, 2]), dtype=np.float64)

    calib_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "K": K,
        "D": D,
        "H": H,
        "nadir_xy": nadir_xy,
        "image_size": np.array([img_w, img_h], dtype=np.int32),
    }
    np.savez(str(calib_path), **payload)
    return payload


def draw_hud(
    gray_undist: np.ndarray,
    detections: List[TagDetection],
    states: List[VehicleState],
    mapper: HomographyMapper,
    fps: float,
    latency_ms: float,
    scale: float = 0.8,
) -> np.ndarray:
    """Render a lightweight OpenCV HUD overlay for live debugging."""
    vis = cv2.cvtColor(gray_undist, cv2.COLOR_GRAY2BGR)

    # Draw detected AprilTag quads
    for det in detections:
        pts = det.corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        cx, cy = int(det.center[0]), int(det.center[1])
        cv2.circle(vis, (cx, cy), 4, (0, 255, 255), -1)

    # Draw filtered vehicle rear-axle poses and heading arrows
    for idx, st in enumerate(states):
        rear_cm = np.array([[st.x_m * 100.0, st.y_m * 100.0]], dtype=np.float64)
        tip_cm = np.array(
            [
                [
                    st.x_m * 100.0 + 35.0 * math.cos(st.yaw_rad),
                    st.y_m * 100.0 + 35.0 * math.sin(st.yaw_rad),
                ]
            ],
            dtype=np.float64,
        )
        p0 = tuple(mapper.floor_to_pixel(rear_cm)[0].astype(int))
        p1 = tuple(mapper.floor_to_pixel(tip_cm)[0].astype(int))
        color = (0, 255, 0) if st.tracking_valid else (0, 0, 255)
        if st.occluded and st.tracking_valid:
            color = (0, 165, 255)

        cv2.arrowedLine(vis, p0, p1, color, 2, tipLength=0.25)
        cv2.circle(vis, p0, 5, color, -1)

        status_str = "OCCL" if st.occluded else "LOCK"
        if not st.tracking_valid:
            status_str = "LOST"
        text = (
            f"ID {st.tag_id} [{status_str}] "
            f"x={st.x_m:.3f}m y={st.y_m:.3f}m yaw={math.degrees(st.yaw_rad):+.1f}deg "
            f"v={st.v_mps:.2f}m/s w={st.omega_radps:+.2f}rad/s"
        )
        cv2.putText(
            vis,
            text,
            (16, 56 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    header = f"FPS: {fps:5.1f} | Latency: {latency_ms:5.2f} ms | Tags: {len(detections)}"
    cv2.putText(
        vis,
        header,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )

    if scale != 1.0:
        vis = cv2.resize(
            vis,
            (int(vis.shape[1] * scale), int(vis.shape[0] * scale)),
            interpolation=cv2.INTER_NEAREST,
        )
    return vis


def draw_birdseye_hud(
    gray_undist: np.ndarray,
    rectifier: BirdseyeRectifier,
    states: List[VehicleState],
    fps: float,
    latency_ms: float,
    scale: float = 1.0,
    traj_mgr: Optional[TrajectoryOverlayManager] = None,
) -> np.ndarray:
    """Top-down HUD: arena edges are exactly horizontal/vertical, with a metric grid & optional trajectory."""
    view = cv2.cvtColor(rectifier.warp(gray_undist), cv2.COLOR_GRAY2BGR)
    view = rectifier.draw_metric_grid(view, step_cm=60.0)

    veh_poses: List[Tuple[int, float, float, float]] = [
        (st.tag_id, st.x_m * 100.0, st.y_m * 100.0, st.yaw_rad) for st in states
    ]

    if traj_mgr is not None:
        view = traj_mgr.draw(view, rectifier, vehicle_poses=veh_poses)

    for st in states:
        x_cm, y_cm = st.x_m * 100.0, st.y_m * 100.0
        tip = np.array([[x_cm + 35.0 * math.cos(st.yaw_rad), y_cm + 35.0 * math.sin(st.yaw_rad)]])
        p0 = tuple(rectifier.floor_to_view(np.array([[x_cm, y_cm]]))[0].astype(int))
        p1 = tuple(rectifier.floor_to_view(tip)[0].astype(int))
        color = (0, 255, 0) if st.tracking_valid else (0, 0, 255)
        if st.occluded and st.tracking_valid:
            color = (0, 165, 255)
        cv2.arrowedLine(view, p0, p1, color, 2, tipLength=0.25)
        cv2.circle(view, p0, 5, color, -1)

    cv2.putText(
        view,
        f"TOP-DOWN | FPS: {fps:5.1f} | Latency: {latency_ms:5.2f} ms",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # Thanh header riêng phía trên cùng để hiển thị rõ tọa độ X, Y, yaw (không bị đè lên quỹ đạo/mũi tên)
    bar_h = max(42, 34 * max(1, len(states)))
    header = np.full((bar_h, view.shape[1], 3), (28, 28, 32), dtype=np.uint8)
    if not states:
        cv2.putText(
            header,
            "CAMERA POSE | Chua nhan dien duoc AprilTag (ID0)",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (140, 140, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        for idx, st in enumerate(states):
            color = (80, 255, 80) if st.tracking_valid else (80, 80, 255)
            if st.occluded and st.tracking_valid:
                color = (0, 190, 255)
            yaw_deg = math.degrees(st.yaw_rad)
            pose_txt = (
                f"ID{st.tag_id}  |  X = {st.x_m:.4f} m   "
                f"Y = {st.y_m:.4f} m   "
                f"Yaw = {yaw_deg:+.2f} deg   "
                f"(v={st.v_mps:.2f} m/s)"
            )
            cv2.putText(
                header,
                pose_txt,
                (12, 28 + idx * 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                color,
                2,
                cv2.LINE_AA,
            )

    view = np.vstack([header, view])
    if scale != 1.0:
        view = cv2.resize(view, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return view


def parse_source(raw_source: Optional[str], cfg_source: Any) -> Union[int, str]:
    src = cfg_source if raw_source is None else raw_source
    if isinstance(src, str) and src.isdigit():
        return int(src)
    return src


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time 5-stage Overhead AprilTag Localization System for NMPC."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/system_config.yaml",
        help="Path to YAML system configuration file.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Camera index (e.g. 0), RTSP URL, video file path, or 'mock'.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run built-in synthetic 5-stage mock mode without a physical camera.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = run until interrupted).",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Enable lightweight OpenCV HUD overlay.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV HUD overlay (overrides config).",
    )
    parser.add_argument(
        "--birdseye",
        action="store_true",
        help="HUD hiển thị ảnh nhìn thẳng từ trên xuống (cạnh sân nằm ngang/dọc, không viền đen).",
    )
    parser.add_argument(
        "--traj",
        type=str,
        default=None,
        help="Quỹ đạo tham chiếu vẽ đè lên --birdseye (A, B, C, D hoặc đường dẫn file CSV).",
    )
    parser.add_argument(
        "--traj-dir",
        type=str,
        default=None,
        help="Thư mục chứa các file quỹ đạo *.csv (mặc định lấy từ system_config.yaml).",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default="runs",
        help="Thư mục lưu file quỹ đạo .csv, ảnh frame .png và video .mp4 sau mỗi lượt chạy.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Tắt tự động quay video MP4 khung hình HUD khi chạy STATE 2 (RUNNING).",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=None,
        help="Tốc độ khung hình (FPS) của file video MP4 xuất ra (mặc định lấy từ system_config.yaml).",
    )
    parser.add_argument(
        "--udp-format",
        choices=("binary", "json"),
        default=None,
        help="Override UDP packet format from config.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable asynchronous CSV logging.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as fp:
        cfg: Dict[str, Any] = yaml.safe_load(fp)

    is_mock = bool(args.mock or (args.source is not None and args.source.lower() == "mock"))

    arena_cfg = cfg["arena"]
    cam_cfg = cfg["camera"]
    calib_cfg = cfg["calibration"]
    tag_cfg = cfg["apriltag"]
    geom_cfg = cfg["geometry"]
    kf_cfg = cfg["kalman_filter"]
    udp_cfg = cfg["udp"]
    log_cfg = cfg["logging"]
    disp_cfg = cfg["display"]

    # Load or auto-generate calibration data
    calib_path = Path(calib_cfg["data_path"])
    if not calib_path.exists():
        if is_mock:
            print(f"[INFO] Generating default mock calibration at {calib_path} ...")
            calib_data = generate_default_calibration(
                calib_path=calib_path,
                arena_w_cm=float(arena_cfg["width_cm"]),
                arena_h_cm=float(arena_cfg["height_cm"]),
                img_w=int(cam_cfg["width"]),
                img_h=int(cam_cfg["height"]),
            )
        else:
            raise FileNotFoundError(
                f"Calibration file not found: {calib_path}. "
                "Run tools/calibrate_intrinsics.py and tools/calibrate_homography.py first."
            )
    else:
        with np.load(str(calib_path)) as npz:
            calib_data = {k: npz[k] for k in npz.files}

    # Initialize Camera (Real or Mock)
    if is_mock:
        nadir_init = tuple(float(v) for v in calib_data["nadir_xy"])
        rear_off = geom_cfg["rear_axle_offset_cm"]
        camera: Union[CameraHandler, MockCameraHandler] = MockCameraHandler(
            H_pix_to_floor=calib_data["H"],
            nadir_cm=nadir_init,
            H_cam_cm=float(geom_cfg["H_cam_cm"]),
            h_tag_cm=float(geom_cfg["h_tag_cm"]),
            rear_axle_offset_cm=(float(rear_off["l_x"]), float(rear_off["l_y"])),
            width=int(cam_cfg["width"]),
            height=int(cam_cfg["height"]),
            fps=max(int(cam_cfg["fps"]), 35),
        )
    else:
        source = parse_source(args.source, cam_cfg["source"])
        camera = CameraHandler(
            source=source,
            width=int(cam_cfg["width"]),
            height=int(cam_cfg["height"]),
            fps=int(cam_cfg["fps"]),
            fourcc=cam_cfg.get("fourcc"),
            auto_exposure=cam_cfg.get("auto_exposure"),
            exposure=cam_cfg.get("exposure"),
            gain=cam_cfg.get("gain"),
            buffer_size=int(cam_cfg.get("buffer_size", 1)),
        )

    camera.start()
    frame_size = camera.frame_size

    # Stage 1: Preprocessor (precomputed LUT remap + anti-glare + optional CLAHE)
    clahe_grid = calib_cfg.get("clahe_tile_grid", [8, 8])
    preprocessor = ImagePreprocessor(
        K=calib_data["K"],
        D=calib_data["D"],
        image_size=frame_size,
        alpha=0.0 if is_mock else float(calib_cfg.get("undistort_alpha", 0.0)),
        clahe_enabled=bool(calib_cfg.get("clahe_enabled", False)),
        clahe_clip_limit=float(calib_cfg.get("clahe_clip_limit", 2.0)),
        clahe_tile_grid=(int(clahe_grid[0]), int(clahe_grid[1])),
        anti_glare_enabled=bool(calib_cfg.get("anti_glare_enabled", False)),
        glare_threshold=int(calib_cfg.get("glare_threshold", 225)),
        glare_target=int(calib_cfg.get("glare_target", 190)),
    )

    # Stage 2: AprilTag Detector (tag36h11)
    detector = AprilTagDetector(
        families=str(tag_cfg.get("families", "tag36h11")),
        nthreads=int(tag_cfg.get("nthreads", 4)),
        quad_decimate=float(tag_cfg.get("quad_decimate", 2.0)),
        quad_sigma=float(tag_cfg.get("quad_sigma", 0.0)),
        refine_edges=int(tag_cfg.get("refine_edges", 1)),
        decode_sharpening=float(tag_cfg.get("decode_sharpening", 0.25)),
        min_decision_margin=float(tag_cfg.get("min_decision_margin", 25.0)),
        max_hamming=int(tag_cfg.get("max_hamming", 0)),
        target_tag_ids=tag_cfg.get("target_tag_ids") or None,
        allow_opencv_fallback=is_mock,
    )

    # Stage 3: Homography Mapper (pixel -> floor plane cm)
    # (tự tính lại H từ điểm tham chiếu gốc nếu có, để luôn khớp với K, D, alpha hiện tại)
    mapper = HomographyMapper.from_calibration(calib_data, preprocessor)

    # Stage 4: Parallax & Rear-Axle Kinematics (floor cm -> SI meters)
    cx, cy = preprocessor.principal_point
    nadir_xy_cm = mapper.compute_nadir_point(cx, cy)
    rear_off = geom_cfg["rear_axle_offset_cm"]
    kinematics = ParallaxKinematics(
        nadir_xy_cm=nadir_xy_cm,
        H_cam_cm=float(geom_cfg["H_cam_cm"]),
        h_tag_cm=float(geom_cfg["h_tag_cm"]),
        rear_axle_offset_cm=(float(rear_off["l_x"]), float(rear_off["l_y"])),
        front_edge_indices=geom_cfg.get("front_edge_indices", [2, 3]),
        back_edge_indices=geom_cfg.get("back_edge_indices", [0, 1]),
        yaw_offset_rad=float(geom_cfg.get("yaw_offset_rad", 0.0)),
    )

    # Stage 5: 6-State Kalman Filter, UDP Broadcaster, Async CSV Logger
    estimator = MultiVehicleStateEstimator(kf_cfg)
    udp_broadcaster = UDPBroadcaster(
        target_ip=str(udp_cfg["target_ip"]),
        target_port=int(udp_cfg["target_port"]),
        fmt=args.udp_format or str(udp_cfg.get("format", "binary")),
        enabled=bool(udp_cfg.get("enabled", True)),
    )
    csv_logger = AsyncCSVLogger(
        output_dir=str(log_cfg.get("output_dir", "logs")),
        filename_prefix=str(log_cfg.get("filename_prefix", "nmpc_localization")),
        queue_maxsize=int(log_cfg.get("queue_maxsize", 4096)),
        flush_interval_rows=int(log_cfg.get("flush_interval_rows", 50)),
        enabled=bool(log_cfg.get("enabled", True)) and not args.no_log,
    )
    log_path = csv_logger.start()

    show_display = bool(disp_cfg.get("enabled", False))
    if args.display:
        show_display = True
    if args.no_display:
        show_display = False
    window_name = str(disp_cfg.get("window_name", "Overhead AprilTag Localization"))
    hud_scale = float(disp_cfg.get("scale", 0.8))
    rectifier: Optional[BirdseyeRectifier] = None
    traj_mgr: Optional[TrajectoryOverlayManager] = None
    traj_cfg = cfg.get("trajectory", {})
    if (show_display and args.birdseye) or args.traj:
        traj_off = traj_cfg.get("offset_xy_cm", [0.0, 0.0])
        record_video = bool(traj_cfg.get("record_video", True)) and not args.no_video
        video_fps = float(args.video_fps) if args.video_fps is not None else float(traj_cfg.get("video_fps", 25.0))
        traj_mgr = TrajectoryOverlayManager(
            traj_dir=args.traj_dir or str(traj_cfg.get("dir", "csv")),
            initial=args.traj,
            start_pos_tol_cm=float(traj_cfg.get("start_pos_tol_cm", 5.0)),
            start_yaw_tol_deg=float(traj_cfg.get("start_yaw_tol_deg", 8.0)),
            max_cte_warn_cm=float(traj_cfg.get("max_cte_warn_cm", 20.0)),
            runs_dir=args.runs_dir,
            offset_xy_cm=(float(traj_off[0]), float(traj_off[1])),
            record_video=record_video,
            video_fps=video_fps,
        )
    if show_display and args.birdseye:
        rectifier = build_rectifier_from_config(
            mapper.H, frame_size, cfg.get("birdseye", {})
        )
        if traj_mgr is not None and traj_mgr.keys:
            rec_note = f" + video MP4 ({traj_mgr.video_fps:.0f} FPS)" if traj_mgr.record_video else ""
            print(
                f"  Trajectories : {traj_mgr.keys} (STATE 1 ALIGN: [1-4]=doi A-D, [R]=khoi hanh | STATE 2 RUNNING: [F]=luu CSV+anh{rec_note})"
            )

    stop_requested = False

    def _handle_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    print("=== Overhead AprilTag Localization Pipeline Started ===")
    print(f"  Mode         : {'MOCK' if is_mock else 'LIVE/VIDEO'}")
    print(f"  Resolution   : {frame_size[0]}x{frame_size[1]}")
    print(f"  Detector     : {detector.backend} ({tag_cfg.get('families', 'tag36h11')})")
    print(f"  Nadir (cm)   : ({nadir_xy_cm[0]:.2f}, {nadir_xy_cm[1]:.2f})")
    print(f"  Parallax a   : {kinematics.alpha:.5f} (H_cam={geom_cfg['H_cam_cm']} cm, h_tag={geom_cfg['h_tag_cm']} cm)")
    print(f"  UDP Target   : {udp_broadcaster.target_ip}:{udp_broadcaster.target_port} ({udp_broadcaster.fmt})")
    print(f"  CSV Log      : {log_path if log_path else 'disabled'}")

    frames_processed = 0
    latencies_ms: List[float] = []
    pos_errors_cm: List[float] = []
    yaw_errors_deg: List[float] = []
    occluded_frames = 0
    last_align_print_t = 0.0
    t_run_start = time.perf_counter()

    try:
        while not stop_requested:
            packet = camera.get_latest_frame(timeout_s=0.1)
            if packet is None:
                continue

            # Stage 1: Grayscale + precomputed LUT undistortion
            gray_undist = preprocessor.process(packet.frame)

            # Stage 2: AprilTag detection (+ automatic glare-rescue fallback if missed)
            detections = detector.detect(gray_undist)
            if not detections and preprocessor.anti_glare_enabled:
                detections = detector.detect(
                    preprocessor.process_glare_fallback(gray_undist)
                )

            # Stage 3 & Stage 4: Homography -> Thales Parallax -> Rear-Axle SI Pose
            measurements: List[VehicleMeasurement] = []
            for det in detections:
                pts_px = np.vstack([det.center.reshape(1, 2), det.corners])
                pts_floor_cm = mapper.pixel_to_floor(pts_px)
                meas = kinematics.compute_vehicle_pose(
                    tag_id=det.tag_id,
                    raw_center_cm=pts_floor_cm[0],
                    raw_corners_cm=pts_floor_cm[1:5],
                )
                measurements.append(meas)

            # Stage 5: 6-State Kalman Filter, UDP Streaming, Async CSV Logging
            states = estimator.step(packet.timestamp_s, measurements)
            latency_ms = (time.perf_counter() - packet.timestamp_s) * 1000.0
            latencies_ms.append(latency_ms)

            for st in states:
                udp_broadcaster.send(st)
                csv_logger.log(st, latency_ms)
                if st.occluded:
                    occluded_frames += 1

                if traj_mgr is not None:
                    if traj_mgr.is_running:
                        traj_mgr.record_running_state(
                            timestamp_s=st.timestamp_s,
                            tag_id=st.tag_id,
                            x_m=st.x_m,
                            y_m=st.y_m,
                            yaw_rad=st.yaw_rad,
                            v_mps=st.v_mps,
                            omega_radps=st.omega_radps,
                            tracking_valid=st.tracking_valid,
                        )
                    elif (
                        traj_mgr.is_aligning
                        and traj_mgr.active is not None
                        and (packet.timestamp_s - last_align_print_t) >= 1.0
                    ):
                        align = traj_mgr.check_start_pose(
                            st.tag_id, st.x_m * 100.0, st.y_m * 100.0, st.yaw_rad
                        )
                        if align is not None:
                            tag_prefix = "[OK]" if align.ready else "[WARN]"
                            print(f"{tag_prefix} ID{st.tag_id} -> {align.message}")
                            last_align_print_t = packet.timestamp_s

                if packet.ground_truth is not None and frames_processed >= 5:
                    gt = packet.ground_truth
                    pos_err_cm = math.hypot(st.x_m - gt["x_m"], st.y_m - gt["y_m"]) * 100.0
                    dyaw = math.atan2(
                        math.sin(st.yaw_rad - gt["yaw_rad"]),
                        math.cos(st.yaw_rad - gt["yaw_rad"]),
                    )
                    pos_errors_cm.append(pos_err_cm)
                    yaw_errors_deg.append(abs(math.degrees(dyaw)))

            frames_processed += 1
            elapsed = max(time.perf_counter() - t_run_start, 1e-6)
            avg_fps = frames_processed / elapsed

            if show_display:
                if rectifier is not None:
                    hud = draw_birdseye_hud(
                        gray_undist, rectifier, states, avg_fps, latency_ms, hud_scale, traj_mgr=traj_mgr
                    )
                    if traj_mgr is not None:
                        traj_mgr.write_video_frame(hud)
                else:
                    hud = draw_hud(
                        gray_undist, detections, states, mapper, avg_fps, latency_ms, hud_scale
                    )
                cv2.imshow(window_name, hud)
                key = cv2.waitKey(1) & 0xFF
                if traj_mgr is not None and traj_mgr.handle_key(key):
                    continue
                if key in (ord("q"), 27):
                    break

            if args.max_frames > 0 and frames_processed >= args.max_frames:
                break
    finally:
        if traj_mgr is not None:
            if traj_mgr.is_running and traj_mgr.run_records:
                traj_mgr.finish_and_save_run()
            traj_mgr.close()
        camera.stop()
        udp_broadcaster.close()
        csv_logger.stop()
        if show_display:
            cv2.destroyAllWindows()

    total_elapsed = max(time.perf_counter() - t_run_start, 1e-6)
    avg_fps = frames_processed / total_elapsed
    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    print("\n=== Pipeline Shutdown Summary ===")
    print(f"  Frames processed : {frames_processed} in {total_elapsed:.2f} s ({avg_fps:.1f} FPS)")
    print(f"  Pipeline latency : mean={mean_lat:.2f} ms, p95={p95_lat:.2f} ms")
    print(f"  UDP packets sent : {udp_broadcaster.packets_sent}")
    print(f"  CSV rows written : {csv_logger.rows_written} (dropped={csv_logger.rows_dropped})")
    if occluded_frames > 0:
        print(f"  Occluded frames  : {occluded_frames} (KF predicted continuously)")
    if pos_errors_cm:
        print(
            f"  Mock Accuracy    : Pos RMSE={math.sqrt(float(np.mean(np.square(pos_errors_cm)))):.3f} cm, "
            f"Mean Yaw Err={float(np.mean(yaw_errors_deg)):.2f} deg"
        )


if __name__ == "__main__":
    main()
