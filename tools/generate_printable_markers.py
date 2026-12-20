"""Sinh ảnh bàn cờ checkerboard và các mã AprilTag (tag36h11) độ phân giải cao để in ra giấy."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image


def generate_checkerboard_png(
    output_path: Path,
    inner_cols: int = 9,
    inner_rows: int = 6,
    square_px: int = 200,
    margin_px: int = 120,
) -> None:
    """Tạo ảnh bàn cờ (inner_cols x inner_rows góc trong -> (inner_cols+1) x (inner_rows+1) ô)."""
    squares_x = inner_cols + 1
    squares_y = inner_rows + 1
    board_w = squares_x * square_px
    board_h = squares_y * square_px

    img = np.full(
        (board_h + 2 * margin_px, board_w + 2 * margin_px), 255, dtype=np.uint8
    )
    for r in range(squares_y):
        for c in range(squares_x):
            if (r + c) % 2 == 0:
                y0 = margin_px + r * square_px
                x0 = margin_px + c * square_px
                img[y0 : y0 + square_px, x0 : x0 + square_px] = 0

    cv2.putText(
        img,
        f"Checkerboard {inner_cols}x{inner_rows} inner corners - Measure printed square size in cm!",
        (margin_px, board_h + margin_px + int(margin_px * 0.6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        60,
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_path), img)


def generate_apriltag_a4(
    output_path: Path,
    tag_id: int,
    tag_cm: float = 15.1,
    dpi: int = 300,
) -> Image.Image:
    """Tạo trang A4 (21.0 x 29.7 cm) chứa AprilTag tag36h11 kích thước vật lý chính xác tag_cm x tag_cm."""
    if not (hasattr(cv2, "aruco") and hasattr(cv2.aruco, "DICT_APRILTAG_36h11")):
        raise RuntimeError("OpenCV hiện tại không có cv2.aruco.DICT_APRILTAG_36h11.")

    px_per_cm = dpi / 2.54
    a4_w = int(round(21.0 * px_per_cm))
    a4_h = int(round(29.7 * px_per_cm))
    tag_px = int(round(tag_cm * px_per_cm))

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    # generateImageMarker mặc định dùng nội suy nearest-neighbor nên giữ cạnh ô bit sắc nét
    marker = cv2.aruco.generateImageMarker(aruco_dict, tag_id, tag_px)

    canvas = np.full((a4_h, a4_w), 255, dtype=np.uint8)
    x0 = (a4_w - tag_px) // 2
    y0 = (a4_h - tag_px) // 2
    canvas[y0 : y0 + tag_px, x0 : x0 + tag_px] = marker

    # Ghi nhãn kích thước & hướng đầu xe ở phía trên (cách xa vùng quiet zone của tag)
    cv2.putText(
        canvas,
        f"tag36h11 ID={tag_id} | Size: {tag_cm:.1f} x {tag_cm:.1f} cm | FRONT (+X) -> UP",
        (120, max(140, y0 - 140)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        80,
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "In o che do Actual Size / 100% (khong chon Fit to Page)",
        (120, min(a4_h - 100, y0 + tag_px + 180)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        100,
        2,
        cv2.LINE_AA,
    )

    pil_img = Image.fromarray(canvas, mode="L").convert("RGB")
    pil_img.save(str(output_path), dpi=(dpi, dpi))
    return pil_img


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sinh file PNG bàn cờ hiệu chuẩn và AprilTag tag36h11 sẵn sàng để in."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="printable_markers",
        help="Thư mục lưu ảnh PNG đầu ra.",
    )
    parser.add_argument("--cols", type=int, default=9, help="Số góc trong theo chiều ngang.")
    parser.add_argument("--rows", type=int, default=6, help="Số góc trong theo chiều dọc.")
    parser.add_argument(
        "--tag-cm",
        type=float,
        default=15.1,
        help="Kích thước vật lý cạnh phần đen của tag (cm), mặc định 15.1 cm.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Độ phân giải in A4 (DPI).")
    parser.add_argument(
        "--tag-ids",
        type=int,
        nargs="+",
        default=[0, 10, 11, 12, 13, 14],
        help="Danh sách ID AprilTag cần tạo (mặc định: 0 cho xe, 10..14 cho sàn).",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cb_path = out_dir / f"checkerboard_{args.cols}x{args.rows}.png"
    generate_checkerboard_png(cb_path, inner_cols=args.cols, inner_rows=args.rows)
    print(f"[OK] Đã tạo bàn cờ: {cb_path}")

    tag_ids: List[int] = args.tag_ids
    pdf_pages: List[Image.Image] = []
    for tid in tag_ids:
        tag_path = out_dir / f"tag36h11_id{tid:02d}.png"
        pil_page = generate_apriltag_a4(
            tag_path, tag_id=tid, tag_cm=args.tag_cm, dpi=args.dpi
        )
        pdf_pages.append(pil_page)
        print(f"[OK] Đã tạo AprilTag {args.tag_cm:.1f}x{args.tag_cm:.1f} cm (A4 {args.dpi} DPI): {tag_path}")

    if pdf_pages:
        pdf_path = out_dir / f"tag36h11_A4_{args.tag_cm:.1f}cm.pdf"
        pdf_pages[0].save(
            str(pdf_path),
            save_all=True,
            append_images=pdf_pages[1:],
            resolution=float(args.dpi),
        )
        print(f"[OK] Đã tạo file PDF in chuẩn A4: {pdf_path}")

    print("\nLưu ý khi in: Mở file PDF (hoặc PNG) trên A4, chọn 'Actual Size / 100%' (KHÔNG chọn Fit to Page).")


if __name__ == "__main__":
    main()
