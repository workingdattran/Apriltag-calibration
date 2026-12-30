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

---

## Tổng hợp các lệnh Terminal thường dùng (Thực nghiệm sân `480 × 240 cm`)

### 1. Chạy theo dõi xe + vẽ quỹ đạo + quay video MP4 (2 trạng thái `ALIGN -> RUNNING`)
```powershell
# Chạy chính thức với quỹ đạo A (đổi A/B/C/D bằng phím 1/2/3/4 trên cửa sổ HUD)
python main.py --source 1 --display --birdseye --traj A

# Tắt tự động quay video MP4 (chỉ lưu CSV + PNG)
python main.py --source 1 --display --birdseye --traj A --no-video

# Chỉnh FPS cho file video MP4 xuất ra
python main.py --source 1 --display --birdseye --traj A --video-fps 25
```
**Phím nóng trong cửa sổ HUD:**
- `1`, `2`, `3`, `4`: Đổi quỹ đạo tham chiếu `A`, `B`, `C`, `D` (khi đang ở `STATE 1: ALIGN`).
- `R`: Chuyển sang `STATE 2: RUNNING [REC MP4]` (bắt đầu vẽ vệt cam, ghi CSV và quay video MP4).
- `F` (hoặc `S`): Kết thúc lượt chạy, tự động lưu đồng bộ `.csv` + `.png` + `.mp4` vào `runs/` và quay về `STATE 1: ALIGN`.
- `C`: Xóa vệt cam đã vẽ trên màn hình.
- `Q` / `ESC`: Thoát chương trình.

### 2. Đo độ chính xác toàn sân (lưới 45 điểm `60 × 60 cm`) & đo tọa độ Tag
```powershell
# Đo tự động lưới 45 điểm (0..480 x 0..240 cm, bước 60 cm) bằng Tag 11, giữ 5 giây/điểm
python tools/measure_grid_accuracy.py --source 1 --tag-id 11 --hold-seconds 5

# Đo nối tiếp từ file CSV đang đo dở
python tools/measure_grid_accuracy.py --source 1 --tag-id 11 --resume runs/grid_tag11_YYYYMMDD_HHMMSS.csv

# Xem trực tiếp tọa độ tất cả AprilTag đang có trên sàn (3 số lẻ cm / 5 số lẻ m, bấm SPACE để in mốc)
python tools/measure_floor_tags.py --source 1 --live --tag-height-cm 0.0

# Chụp 1 lần in ra terminal tọa độ các tag đang thấy
python tools/measure_floor_tags.py --source 1 --tag-height-cm 0.0
```

### 3. Đo khoảng cách 2 điểm & kiểm tra bản đồ Top-Down
```powershell
# Đo khoảng cách giữa 2 điểm bất kỳ trên map (click chuột chọn 2 điểm)
python tools/validate_metric_lines.py --source 1 --mode click --tag-height-cm 0.0

# Xem trước ảnh Top-Down kèm lưới ô gạch
python tools/preview_birdseye.py --source 1
```

### 4. Hiệu chỉnh (Calibration) & tạo AprilTag in
```powershell
# Hiệu chỉnh méo ống kính (K, D) từ ảnh bàn cờ
python tools/calibrate_intrinsics.py --source 1 --cols 9 --rows 6 --square-cm 2.5

# Hiệu chỉnh Homography (H) bằng click 4 góc hoặc tự động bằng tag sàn
python tools/calibrate_homography.py --source 1 --mode click
python tools/calibrate_homography.py --source 1 --mode tags --ref-points config/ref_tags_example.yaml

# Tinh chỉnh lại vị trí 4 điểm mốc trên lưới bàn cờ
python tools/adjust_ref_points.py --source 1

# Tạo file ảnh/PDF AprilTag in chuẩn kích thước 15.1 x 15.1 cm
python tools/generate_printable_markers.py
```

### 5. Lệnh phía Raspberry Pi 4 (chạy NMPC/RL V11.3 & tải log về Windows)
```bash
# Trên Pi 4: kích hoạt venv có CasADi & cập nhật nhánh mới nhất
cd ~/Documents/nmpc_rl_V112/deployment_cpp14
source ~/venvs/nmpc_rl/bin/activate
git fetch origin
git checkout -B experimental_deployment origin/experimental_deployment

# Kiểm tra offline trước khi chạy xe thật
bash tools/check_v113.sh

# Chạy thực nghiệm từng lượt (nhập X Y YAW từ thanh tọa độ trên cùng của HUD AprilTag)
# run_test fixed A | run_test actor_adapt A | run_test critic_adapt A | run_test full_adapt A
# (tương tự cho B, C-extended, D)

# Nén toàn bộ kết quả trên Pi
tar --exclude='*.tar.gz' -czf "${OUT}.tar.gz" "$OUT"
```
```powershell
# Trên Windows: tải file log nén từ Pi về máy
scp pi@192.168.1.139:/home/pi/Documents/nmpc_rl_V112/deployment_cpp14/hardware_runs/V114B2_ABCD_4MODE_*.tar.gz .
```
