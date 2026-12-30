# Nhật ký thay đổi mã nguồn (CHANGELOG)

Theo dõi ngắn gọn các lần cập nhật code của dự án **`overhead_apriltag_localization`**.

| Thời gian | Nơi thay đổi | Lý do ngắn gọn |
|-----------|--------------|----------------|
| `2026-12-30 17:10` | `src/preprocessor.py`, `src/state_estimator.py`, `main.py`, `config/system_config.yaml`, `README.md` | Thêm bộ lọc chống lóa 3 lớp (nén vùng cháy sáng `> 225` bằng LUT + tự động lọc lại khi mất tag + cổng chặn nhảy giả `> 35 cm` trên Kalman Filter) và bổ sung bảng tổng hợp đầy đủ các lệnh Terminal thường dùng vào `README.md`. |
| `2026-12-30 16:48` | `config/calibration_data.npz`, `tools/measure_grid_accuracy.py`, `tools/measure_floor_tags.py` | Thêm tool tự đo lưới 45 điểm (60×60 cm, giữ 5s/điểm); backup calib 5 điểm sang `config/calibration_data_backup_5pt_20261230.npz` và tối ưu lại `D` (5 hệ số) + `H` trên đủ 45 điểm (`RMSE` giảm từ `1.63 cm` → **`0.52 cm`**, `Max` từ `3.04 cm` → **`1.15 cm`**). |
| `2026-12-28 13:30` | `src/trajectory_overlay.py`, `main.py`, `config/system_config.yaml` | Tự động quay video **MP4** (`runs/run_<traj>_<timestamp>.mp4`) toàn bộ khung hình HUD top-down (kèm thanh tọa độ, quỹ đạo xanh & vệt cam xe chạy) khi ở `STATE 2: RUNNING` (bấm `R` bắt đầu quay, bấm `F` lưu đồng bộ `.csv` + `.png` + `.mp4`); thêm cờ `--no-video` và `--video-fps`. |
| `2026-12-24 20:22` | `src/preprocessor.py`, `main.py`, `config/system_config.yaml` | Bổ sung bộ cân bằng tương phản cục bộ **CLAHE** (`clip_limit=2.0`, `tile_grid=[8,8]`) sau `cv2.remap()`, giảm `camera.exposure` xuống `-7.0`, chỉnh `decode_sharpening: 0.5`, `min_decision_margin: 15.0`, và `max_occlusion_s: 0.35` để chống lóa đèn trần phản chiếu dưới sàn. |
| `2026-12-24 15:40` | `main.py` (`draw_birdseye_hud`) | Đưa tọa độ xe (`X, Y, Yaw, v`) lên thanh nền tối riêng ở phía trên cùng (`4` số thập phân cho `X, Y`, `2` số cho `Yaw`), tránh chữ đè lên mũi tên xanh và đường quỹ đạo để dễ đọc/copy sang Pi. |
| `2026-12-24` | `runs/24.12/`, `runs/C_*.csv/.png`, `logs/`, `pi_logs/` | Lưu dữ liệu chạy thực nghiệm ngày 24/12 (A × 4 mode, B × 4 mode, C × 4 mode) và log Pi (`log A+B+C_fixed`) phục vụ đối chiếu Camera vs Pi EKF. |
| `2026-12-23` | `config/system_config.yaml`, `csv/`, `csv_480x240/`, `runs/23.12/`, `tools/compare_4_modes_map_check.py` | Đồng bộ 4 quỹ đạo A–D về chuẩn gốc map `480 × 240 cm` (commit `904daf7`). |
| `2026-12-20` | `src/trajectory_overlay.py`, `main.py`, `tools/measure_floor_tags.py`, `config/system_config.yaml` | Thêm luồng 2 trạng thái (`ALIGN` → `RUNNING`), cảnh báo đặt xe xuất phát, tự lưu `.csv` + `.png` sau mỗi lượt chạy, chế độ đo tag live, và lọc chỉ track `Tag 0`. |
| `2026-12-19` | `tools/generate_printable_markers.py`, `tools/adjust_ref_points.py`, `src/birdseye.py` | Xuất AprilTag chuẩn `15.1 × 15.1 cm` (PNG 300 DPI + PDF A4) và thêm lưới bàn cờ `60 × 60 cm` theo ô gạch để tinh chỉnh 4 góc mốc. |
| `2026-12-16` | Toàn bộ `src/`, `tools/`, `main.py`, `config/` | Khởi tạo pipeline định vị 5 giai đoạn (`cv2.remap` → `pupil-apriltags` → Homography → Thales parallax → KF 6 trạng thái + UDP 53B + Async CSV). |
