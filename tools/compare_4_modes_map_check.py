"""Doi chieu 4 luot chay thuc te (fix, actor, critic, full) tren quy dao A_figure_eight
giua 2 map:
  1) csv/A_figure_eight.csv        (goc 420x240, tam X=2.100, Y=1.200)
  2) csv_480x240/A_figure_eight.csv (da dich +47.5 cm X, tam X=2.575, Y=1.185)
  3) Can chinh theo map 480x240 dung tam thuc te (tinh chinh dx, dy, dyaw toi uu)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent.parent
REF_ORIG = BASE / "csv" / "A_figure_eight.csv"
REF_480 = BASE / "csv_480x240" / "A_figure_eight.csv"

RUNS = [
    ("Fixed NMPC", BASE / "runs" / "fix_nmpc_A.csv", "tab:blue"),
    ("Actor-only", BASE / "runs" / "actor_nmpc_A.csv", "tab:orange"),
    ("Critic-only", BASE / "runs" / "critic_nmpc_A.csv", "tab:green"),
    ("Full Actor-Critic", BASE / "runs" / "full_nmpc_A.csv", "tab:red"),
]

LATEST = BASE / "runs" / "run_A_figure_eight_20261220_174211.csv"


def nearest_errors_cm(pts: np.ndarray, ref: np.ndarray):
    dists = np.sqrt(((pts[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    return dists * 100.0


def best_rigid_2d(src: np.ndarray, dst: np.ndarray, max_iter: int = 12):
    """ICP 2D don gian de tim phep tinh tien + xoay nho giup src khop dst nhat."""
    cur = src.copy()
    total_R = np.eye(2)
    total_t = np.zeros(2)
    for _ in range(max_iter):
        idx = np.argmin(((cur[:, None, :] - dst[None, :, :]) ** 2).sum(axis=2), axis=1)
        matched = dst[idx]
        # Loai 10% outlier lon nhat (nhieu anh sang)
        d = np.linalg.norm(cur - matched, axis=1)
        keep = d <= np.quantile(d, 0.90)
        c_src = cur[keep].mean(axis=0)
        c_dst = matched[keep].mean(axis=0)
        H = (cur[keep] - c_src).T @ (matched[keep] - c_dst)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t = c_dst - R @ c_src
        cur = cur @ R.T + t
        total_R = R @ total_R
        total_t = R @ total_t + t
    yaw_deg = float(np.rad2deg(np.arctan2(total_R[1, 0], total_R[0, 0])))
    return cur, total_t, yaw_deg


def main():
    ref_orig = pd.read_csv(REF_ORIG)[["x_m", "y_m"]].to_numpy(float)
    ref_480 = pd.read_csv(REF_480)[["x_m", "y_m"]].to_numpy(float)

    print("=== SO SANH SAI SO MAD / MAX CTE (cm) ===")
    print(f"{'Case':20s} | {'vs csv/ (420)':>18s} | {'vs csv_480x240/':>18s} | {'Best-fit (dx,dy,deg -> MAD)':>34s}")
    print("-" * 100)

    loaded = []
    for label, path, color in RUNS:
        df = pd.read_csv(path)
        xy = df[["x_m", "y_m"]].dropna().to_numpy(float)
        e_orig = nearest_errors_cm(xy, ref_orig)
        e_480 = nearest_errors_cm(xy, ref_480)
        aligned, t_vec, yaw_deg = best_rigid_2d(xy, ref_orig)
        e_fit = nearest_errors_cm(aligned, ref_orig)
        print(
            f"{label:20s} | "
            f"{e_orig.mean():5.2f} / {e_orig.max():6.2f} cm | "
            f"{e_480.mean():5.2f} / {e_480.max():6.2f} cm | "
            f"({t_vec[0]*100:+5.1f},{t_vec[1]*100:+5.1f}cm, {yaw_deg:+5.2f}deg) -> {e_fit.mean():4.2f} cm"
        )
        loaded.append((label, xy, aligned, e_orig, e_480, e_fit, color))

    if LATEST.exists():
        df = pd.read_csv(LATEST)
        xy = df[["x_m", "y_m"]].dropna().to_numpy(float)
        e_orig = nearest_errors_cm(xy, ref_orig)
        e_480 = nearest_errors_cm(xy, ref_480)
        aligned, t_vec, yaw_deg = best_rigid_2d(xy, ref_orig)
        e_fit = nearest_errors_cm(aligned, ref_orig)
        print(
            f"{'latest_174211':20s} | "
            f"{e_orig.mean():5.2f} / {e_orig.max():6.2f} cm | "
            f"{e_480.mean():5.2f} / {e_480.max():6.2f} cm | "
            f"({t_vec[0]*100:+5.1f},{t_vec[1]*100:+5.1f}cm, {yaw_deg:+5.2f}deg) -> {e_fit.mean():4.2f} cm"
        )

    # ---------- Hinh 1: 3 cot so sanh map ----------
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))

    # Panel 1: vs csv/ (420x240)
    axes[0].plot(ref_orig[:, 0], ref_orig[:, 1], "k--", lw=2.0, label="csv/ (cx=2.10m)")
    for label, xy, _, e_orig, _, _, color in loaded:
        axes[0].plot(xy[:, 0], xy[:, 1], color=color, lw=1.2, alpha=0.85,
                     label=f"{label} ({e_orig.mean():.1f}cm)")
    axes[0].set_title("1) vs csv/ goc (420x240)")
    axes[0].set_xlim(0, 4.8)
    axes[0].set_ylim(0, 2.4)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[0].set_xlabel("X [m]")
    axes[0].set_ylabel("Y [m]")

    # Panel 2: vs csv_480x240/
    axes[1].plot(ref_480[:, 0], ref_480[:, 1], "k--", lw=2.0, label="csv_480x240/ (cx=2.58m)")
    for label, xy, _, _, e_480, _, color in loaded:
        axes[1].plot(xy[:, 0], xy[:, 1], color=color, lw=1.2, alpha=0.85,
                     label=f"{label} ({e_480.mean():.1f}cm)")
    axes[1].set_title("2) vs csv_480x240/ (dich +47.5cm X)")
    axes[1].set_xlim(0, 4.8)
    axes[1].set_ylim(0, 2.4)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="lower right")
    axes[1].set_xlabel("X [m]")

    # Panel 3: Sau khi can chinh Rigid 2D (ICP)
    axes[2].plot(ref_orig[:, 0], ref_orig[:, 1], "k--", lw=2.0, label="Reference")
    for label, _, aligned, _, _, e_fit, color in loaded:
        axes[2].plot(aligned[:, 0], aligned[:, 1], color=color, lw=1.2, alpha=0.85,
                     label=f"{label} ({e_fit.mean():.2f}cm)")
    axes[2].set_title("3) Sau khi can chinh ICP (so thuc luc 4 case)")
    axes[2].set_xlim(0, 4.8)
    axes[2].set_ylim(0, 2.4)
    axes[2].set_aspect("equal", adjustable="box")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=7.5, loc="lower right")
    axes[2].set_xlabel("X [m]")

    fig.suptitle("Kiem tra do khop map 480x240 vs 4 luot chay thuc te (A_figure_eight)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = BASE / "runs" / "compare_4_modes_map_check.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"\nDa luu anh: {out_path}")


if __name__ == "__main__":
    main()
