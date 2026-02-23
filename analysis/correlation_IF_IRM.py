#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
from typing import List, Iterable, Any, Optional
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


# ----------------------------
# I/O & utilities
# ----------------------------
def read_jsonl(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            yield json.loads(line)


def get_by_path(d: dict, key_path: str) -> Any:
    cur = d
    for k in key_path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def to_float_or_none(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def read_values(path: str, key_path: str, max_items: Optional[int] = None) -> List[float]:
    vals: List[float] = []
    for i, row in enumerate(tqdm(read_jsonl(path), desc=f"Reading {os.path.basename(path)}")):
        if max_items is not None and i >= max_items:
            break
        v = get_by_path(row, key_path)
        v = to_float_or_none(v)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    return vals


# ----------------------------
# Correlations
# ----------------------------
def average_ranks(a: np.ndarray) -> np.ndarray:
    idx = np.argsort(a, kind="mergesort")
    sorted_a = a[idx]
    n = len(a)
    ranks = np.empty(n, dtype=float)
    i = 0
    rank = 1.0
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (rank + (rank + (j - i)))
        ranks[idx[i: j + 1]] = avg_rank
        rank += (j - i + 1)
        i = j + 1
    return ranks


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = average_ranks(x)
    ry = average_ranks(y)
    return pearson_corr(rx, ry)


# ----------------------------
# Plot
# ----------------------------
def _loc_to_xy(loc: str):
    """把 'upper left' 等语义位置映射到 axes 坐标系 (0..1) 上的 (x, y)。"""
    loc = (loc or "upper left").lower().strip()
    table = {
        "upper left":  (0.02, 0.98),
        "upper right": (0.98, 0.98),
        "lower left":  (0.02, 0.02),
        "lower right": (0.98, 0.02),
        "center":      (0.50, 0.50),
        "upper center":(0.50, 0.98),
        "lower center":(0.50, 0.02),
        "center left": (0.02, 0.50),
        "center right":(0.98, 0.50),
        "best":        (0.02, 0.98),  # 简单兜底
    }
    return table.get(loc, (0.02, 0.98))


def plot_scatter(
    x: np.ndarray, y: np.ndarray, title: str, subtitle: str, out_path: str,
    figsize=(4, 4),
    font_family="Times New Roman",
    font_size=14,
    title_size=18,
    label_size=16,
    tick_size=12,
    show_legend=False,
    legend_loc="lower right",
    box_loc="lower right",
):
    # ---- 统一字体 ----
    plt.rcParams["font.family"] = font_family
    plt.rcParams["font.size"] = font_size
    plt.rcParams["savefig.bbox"] = "standard"   # 关键：不要 tight 裁剪

    # ---- 固定画布尺寸（方形）----
    fig, ax = plt.subplots(figsize=figsize)

    # 散点
    ax.scatter(x, y, s=25, alpha=0.5, color="limegreen",
               edgecolors="black", linewidths=0.3,
               label="Samples" if show_legend else None)

    # 拟合线（按 x 排序绘制）
    if np.std(x) > 0:
        coeffs = np.polyfit(x, y, deg=1)
        xs = np.linspace(np.min(x), np.max(x), 200)
        ys = coeffs[0] * xs + coeffs[1]
        ax.plot(xs, ys, color="red", linewidth=2,
                label="Linear Fit" if show_legend else None)

    # 轴/标题
    ax.set_xlabel("Influence Function (IF)", fontsize=label_size)
    ax.set_ylabel("Implicit Reward Margin (IRM)", fontsize=label_size)
    ax.set_title(title, fontsize=title_size, fontweight="bold")
    ax.tick_params(axis="both", labelsize=tick_size)

    # ---- 固定轴域为正方形（可选，但有助于统一外观）----
    ax.set_box_aspect(1.0)

    # ---- 固定边距，避免不同内容导致版心变化 ----
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.18, top=0.90)

    # 统计框（右下角）
    ax.text(
        0.98, 0.02, subtitle,
        transform=ax.transAxes, va="bottom", ha="right",
        fontsize=font_size,
        bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8)
    )

    if show_legend:
        ax.legend(fontsize=max(font_size - 2, 8), loc=legend_loc)

    ax.grid(True, linestyle="--", alpha=0.6)

    # ---- 不再使用 bbox_inches="tight" ----
    fig.savefig(out_path, dpi=300)  # 保持固定画布 + 固定边距
    print(f"[INFO] Saved scatter with fit line to {out_path}")


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="画 IF vs LossDiff 的散点图并拟合直线")
    ap.add_argument("--file1", type=str,
                    default="../correlation/influence_vs_lossdiff/Qwen3-0.6B-Base/step2/influence_step-2.jsonl",
                    help="第一个 .jsonl 文件路径 (包含 influence)")
    ap.add_argument("--file2", type=str,
                    default="../correlation/influence_vs_reward_margin/Qwen3-0.6B-Base/step2/reward_margin.jsonl",
                    help="第二个 .jsonl 文件路径 (包含 delta_dpo_loss)")
    ap.add_argument("--out", type=str,
                    default="../correlation/fig/Qwen3-0.6B-Base_inf_lossdiff_step2.pdf",
                    help="输出图片路径 (pdf/png)")
    ap.add_argument("--model", type=str, default="Llama-3.2-1B",
                    help="Qwen3-0.6B-Base or Llama-3.2-1B")
    ap.add_argument("--step", type=int, default=1, help="1,2,3,4,5")

    # 画图样式相关可配
    ap.add_argument("--figsize", type=str, default="4,4", help="图尺寸，形如 W,H（英寸）")
    ap.add_argument("--font", type=str, default="Times New Roman", help="全局字体")
    ap.add_argument("--font_size", type=int, default=10, help="基础字号")
    ap.add_argument("--title_size", type=int, default=12, help="标题字号")
    ap.add_argument("--label_size", type=int, default=12, help="坐标轴标签字号")
    ap.add_argument("--tick_size", type=int, default=8, help="刻度字号")

    # legend 与统计框位置
    ap.add_argument("--show_legend", action="store_true", help="是否显示 legend（默认不显示）")
    ap.add_argument("--legend_loc", type=str, default="lower right",
                    help="legend 位置，例如: best, upper left, lower right, upper center 等")
    ap.add_argument("--box_loc", type=str, default="lower right",
                    help="统计信息框位置：upper/lower + left/right/center，比如 'lower right'")

    args = ap.parse_args()

    # 固定 key
    key1 = "influence"
    key2 = "reward_margin"

    # 读取数据
    v1 = read_values(args.file1, key1)
    v2 = read_values(args.file2, key2)

    n = min(len(v1), len(v2))
    x_raw = np.asarray(v1[:n], dtype=float)
    y_raw = np.asarray(v2[:n], dtype=float)

    spear = spearman_corr(x_raw, y_raw)
    pear = pearson_corr(x_raw, y_raw)

    print("\n[RESULT] Correlations")
    print(f"Samples: {n}")
    print(f"Spearman ρ: {spear:.6f}")
    print(f"Pearson r: {pear:.6f}")

    title = f"IF vs IRM ({args.model} Epoch {args.step})"
    subtitle = f"Pearson r = {pear:.4f}\nSpearman ρ = {spear:.4f}"

    # 解析 figsize
    w, h = 4.0, 4.0

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    plot_scatter(
        x_raw, y_raw, title, subtitle, args.out,
        figsize=(w, h),
        font_family=args.font,
        font_size=args.font_size,
        title_size=args.title_size,
        label_size=args.label_size,
        tick_size=args.tick_size,
        show_legend=args.show_legend,
        legend_loc=args.legend_loc,
        box_loc=args.box_loc,
    )


if __name__ == "__main__":
    main()
