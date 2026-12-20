# Overhead Camera & AprilTag (`tag36h11`) Autonomous Vehicle Localization System

Production-ready, low-latency 5-stage computer vision localization pipeline designed to stream SI-unit state estimates `[x_m, y_m, yaw_rad, v_mps, omega_radps]` at **>= 30 FPS** to an **NMPC (Nonlinear Model Predictive Control)** controller.

## Arena & Coordinate Frame `{W}`
- **Dimensions:** `486.0 cm x 303.0 cm` (`4.86 m x 3.03 m`)
- **Origin `O_w(0, 0)`:** Arena corner with `+X_w` along the `486.0 cm` edge, `+Y_w` along the `303.0 cm` edge, and `+Z_w` pointing vertically upward (right-hand rule).
- **Heading (`yaw_rad`):** `[-pi, pi]`, aligned with `+X_w = 0`, counter-clockwise positive.

## Project Structure

```text
overhead_apriltag_localization/
├── config/
│   ├── system_config.yaml        # Camera, arena, geometry, KF noise, UDP & logging config
│   └── calibration_data.npz      # Auto-generated K, D, H, and Nadir point (X_cam, Y_cam)
├── src/
│   ├── __init__.py
│   ├── camera_handler.py         # Threaded capture + perf_counter() timestamping + MockCameraHandler
│   ├── preprocessor.py           # Stage 1: Grayscale + precomputed LUT cv2.remap() undistortion
│   ├── tag_detector.py           # Stage 2: pupil-apriltags (tag36h11) sub-pixel detector
│   ├── homography_mapper.py      # Stage 3: RANSAC Homography + cv2.perspectiveTransform()
│   ├── parallax_kinematics.py    # Stage 4: Thales parallax, atan2 yaw, rear-axle offset -> SI m
│   ├── state_estimator.py        # Stage 5: 6-state KF [x,y,vx,vy,yaw,omega] + +/-pi unwrapping + occlusion
│   ├── udp_broadcaster.py        # Low-latency struct.pack binary / JSON UDP sender
│   └── async_logger.py           # Non-blocking queue.Queue CSV logger
├── tools/
│   ├── calibrate_intrinsics.py   # Offline checkerboard calibration -> K, D
│   ├── calibrate_homography.py   # Interior-point / AprilTag Homography + Nadir calibration
│   └── validate_metric_lines.py  # Floor-plane metric cross-validation (< 0.5 cm target)
├── main.py                       # Real-time 5-stage pipeline orchestrator + optional HUD
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Calibration Workflow

### 1. Camera Intrinsics (`K`, `D`)
Capture checkerboard images (or point to an existing folder):
```bash
python tools/calibrate_intrinsics.py --source 0 --cols 9 --rows 6 --square-cm 2.5
# Or from saved images:
python tools/calibrate_intrinsics.py --images-dir ./calib_imgs --cols 9 --rows 6 --square-cm 2.5
```
This saves `K` and `D` into `config/calibration_data.npz`.

### 2. Floor-Plane Homography (`H`) & Nadir Point (`X_cam, Y_cam`)
Works with **any >= 4 interior reference points inside the camera FOV** (even when the 4 outer arena corners are outside the FOV):

- **Interactive click mode:**
  ```bash
  python tools/calibrate_homography.py --source 0 --mode click
  ```
- **Automatic floor AprilTag mode:**
  Create `ref_tags.yaml` mapping floor tag IDs (`h = 0`) to measured `(X_w_cm, Y_w_cm)`:
  ```yaml
  10: [80.0, 60.0]
  11: [406.0, 60.0]
  12: [406.0, 243.0]
  13: [80.0, 243.0]
  ```
  Run:
  ```bash
  python tools/calibrate_homography.py --source 0 --mode tags --ref-points ref_tags.yaml
  ```
This computes `H` via `cv2.findHomography(..., cv2.RANSAC)` and projects the undistorted principal point `(c_x, c_y)` through `H` to save `nadir_xy = (X_cam, Y_cam)`.

### 3. Metric Cross-Validation (`< 0.5 cm` Target)
```bash
# Interactive line-segment verification on floor:
python tools/validate_metric_lines.py --source 0 --mode click

# Synthetic self-test:
python tools/validate_metric_lines.py --mock
```

## Running the Real-Time Pipeline

### Top-down (bird's-eye) check
Lens undistortion only straightens lens curvature; it cannot make the arena edges horizontal/vertical
if the camera is tilted. The floor homography `H` does that:
```bash
python tools/preview_birdseye.py --source 1          # live top-down view + 50 cm grid
python main.py --source 1 --display --birdseye       # HUD in top-down view
```
`calibrate_homography.py` now prints per-point residual and leave-one-out errors; a large value means
that tag's measured coordinates are wrong. Fallback without absolute measurements:
`config/ref_rect_example.yaml` (click 4 corners of one known rectangle).

### Immediate Test Without a Camera (`--mock`)
```bash
python main.py --mock --max-frames 100
# With live HUD overlay:
python main.py --mock --display
```

### Live Camera / RTSP / Video File
```bash
# USB overhead camera index 0
python main.py --source 0

# With lightweight OpenCV HUD overlay
python main.py --source 0 --display

# Video file or RTSP stream
python main.py --source path/to/recording.mp4
python main.py --source rtsp://192.168.1.50:554/stream
```

## NMPC UDP Packet Format

Default binary format (`struct.pack("<dIdddddB", ...)`, **53 bytes**, little-endian):

| Offset | Type     | Field            | Units / Notes                     |
|--------|----------|------------------|-----------------------------------|
| 0      | `double` | `timestamp_s`    | `time.perf_counter()` capture ts  |
| 8      | `uint32` | `tag_id`         | AprilTag ID                       |
| 12     | `double` | `x_m`            | Rear-axle X in `{W}` (meters)     |
| 20     | `double` | `y_m`            | Rear-axle Y in `{W}` (meters)     |
| 28     | `double` | `yaw_rad`        | Heading in `[-pi, pi]` (rad)      |
| 36     | `double` | `v_mps`          | Longitudinal speed (m/s)          |
| 44     | `double` | `omega_radps`    | Yaw rate (rad/s)                  |
| 52     | `uint8`  | `tracking_valid` | `1` = valid, `0` = occluded > 0.2s|

JSON mode is also available via `udp.format: "json"` in `config/system_config.yaml` or `--udp-format json`.

## CSV Log Format
Written asynchronously via `queue.Queue` to `logs/nmpc_localization_<timestamp>.csv`:
```text
timestamp_s,dt_s,tag_id,x_m,y_m,yaw_rad,v_mps,omega_radps,tracking_valid,latency_ms
```
