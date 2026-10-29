"""校正の図（予測確率 vs 実際のデフォルト率）を作る

使い方（リポジトリのルートで）：
    python train.py --with_spw
    cp outputs/oof.csv outputs/oof_with_spw.csv  # 旧設定（重み付けあり）の OOF を退避
    python train.py                              # 本設定（重み付けなし）
    python scripts/plot_calibration.py           # → docs/calibration.png

outputs/oof_main.csv（なければ oof.csv）の列 y（正解 0/1）と oof（OOF 予測確率）を使う。
outputs/oof_with_spw.csv（なければ oof_spw.csv）がなければ、本設定の 1 本だけを描く。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e7e6e2", "#fcfcfb"
SERIES = [(("oof_main.csv", "oof.csv"), "No class weight (final)", "#2a78d6"),
          (("oof_with_spw.csv", "oof_spw.csv"), "scale_pos_weight (initial)", "#eb6834")]


def calibration_points(y, p, bins=10):
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"], q=bins, labels=False, duplicates="drop")   # 等人数で 10 分割
    g = df.groupby("bin").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    ece = float((g["n"] / g["n"].sum() * (g["pred"] - g["actual"]).abs()).sum())
    return g, ece


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--save", default=str(ROOT / "docs" / "calibration.png"))
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(6.4, 5.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    top = 0.0
    found = 0
    for fnames, label, color in SERIES:
        path = next((Path(args.outputs) / f for f in fnames if (Path(args.outputs) / f).exists()), None)
        if path is None:
            continue
        oof = pd.read_csv(path)
        g, ece = calibration_points(oof["y"].to_numpy(), oof["oof"].to_numpy())
        ax.plot(g["pred"], g["actual"], color=color, linewidth=1.8, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=f"{label}  ECE {ece:.3f}")
        print(f"{label:<28} ECE = {ece:.4f}   予測平均 {oof['oof'].mean():.4f} / 実際 {oof['y'].mean():.4f}")
        top = max(top, g["pred"].max(), g["actual"].max())
        found += 1
    if not found:
        raise SystemExit(f"{args.outputs} に oof.csv がありません。先に python train.py を実行してください。")

    lim = top * 1.05
    ax.plot([0, lim], [0, lim], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("perfect calibration", xy=(lim * 0.62, lim * 0.62), xytext=(4, -12), textcoords="offset points",
                fontsize=8.5, color=MUTED, rotation=0)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Mean predicted default probability (10 equal-size bins)", color=MUTED, fontsize=9)
    ax.set_ylabel("Actual default rate", color=MUTED, fontsize=9)
    ax.set_title("Calibration of out-of-fold predictions", loc="left", fontsize=11, color=INK)
    ax.grid(color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b9b8b2")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.save, dpi=150, facecolor=SURFACE)
    print("saved:", args.save)


if __name__ == "__main__":
    main()
