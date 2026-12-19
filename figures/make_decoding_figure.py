import json
import math
from pathlib import Path

import numpy as np
from orx_figstyle import BASELINE, WIDE, family, figure_grid, panel_labels, save, use_style

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "data" / "decoding_summary.json"
STEM = ROOT / "figures" / "decoding_paired_differences"

PRIMARY_ORDER = [
    "qwen_gsm8k_base",
    "qwen_csqa_base",
    "mistral_gsm8k_base",
    "mistral_csqa_base",
    "llama_gsm8k",
    "llama_csqa",
]
TITLES = {
    "qwen_gsm8k_base": "Qwen2.5-7B GSM8K",
    "qwen_csqa_base": "Qwen2.5-7B CSQA",
    "mistral_gsm8k_base": "Mistral-7B-v0.3 GSM8K",
    "mistral_csqa_base": "Mistral-7B-v0.3 CSQA",
    "llama_gsm8k": "Llama3.1-8B GSM8K",
    "llama_csqa": "Llama3.1-8B CSQA",
}
ROW_ORDER = ["none", "top_p", "min_p", "p_less", "top_h", "upper", "lower", "empirical"]
ROW_LABELS = {
    "none": "None",
    "top_p": "Top-P",
    "min_p": "Min-P",
    "p_less": "P-Less",
    "top_h": "Top-H",
    "upper": "Upper",
    "lower": "Lower",
    "empirical": "Empirical",
}
BLUE_SHADES = family("blue", 2)
GREEN_SHADES = family("green", 2)
ORANGE_SHADES = family("orange", 3)
COLORS = {
    "none": "#4D4D4D",
    "top_p": BLUE_SHADES[0],
    "min_p": BLUE_SHADES[1],
    "p_less": GREEN_SHADES[0],
    "top_h": GREEN_SHADES[1],
    "upper": ORANGE_SHADES[0],
    "lower": ORANGE_SHADES[1],
    "empirical": ORANGE_SHADES[2],
}


def load():
    experiments = json.loads(SUMMARY.read_text(encoding="utf-8"))
    by_key = {item["key"]: item for item in experiments if item["key"] in TITLES}
    return [by_key[key] for key in PRIMARY_ORDER if key in by_key]


def main():
    use_style()
    experiments = load()
    count = len(experiments)
    cols = 3 if count >= 6 else 2
    rows = max(1, math.ceil(count / cols))
    fig, axes = figure_grid(
        nrows=rows,
        ncols=cols,
        width=WIDE,
        ratio=0.60 if rows > 1 else 0.46,
        sharex=True,
        sharey=True,
    )
    axes_flat = list(np.ravel(axes))
    all_low = []
    all_high = []
    for item in experiments:
        for strategy in ROW_ORDER:
            stats = item["paired_vs_top_k"][strategy]
            all_low.append(stats["ci_low_points"])
            all_high.append(stats["ci_high_points"])
    x_lo = min(all_low) - 1.5
    x_hi = max(all_high) + 3.8
    for ax, item in zip(axes_flat, experiments):
        y_positions = np.arange(len(ROW_ORDER))
        for y, strategy in zip(y_positions, ROW_ORDER):
            stats = item["paired_vs_top_k"][strategy]
            color = COLORS[strategy]
            low = stats["ci_low_points"]
            high = stats["ci_high_points"]
            delta = stats["delta_points"]
            ax.plot(
                [low, high],
                [y, y],
                color=color,
                linewidth=1.1,
                solid_capstyle="round",
                zorder=2,
            )
            ax.plot([delta], [y], "o", color=color, markersize=3.6, zorder=3)
            ax.annotate(
                f"{delta:+.1f}",
                xy=(high, y),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=6.5,
                color=color,
            )
        ax.axvline(0, color=BASELINE, linewidth=0.9, zorder=1)
        ax.set_yticks(y_positions, [ROW_LABELS[name] for name in ROW_ORDER])
        ax.set_xlim(x_lo, x_hi)
        ax.grid(axis="x", color="#E6E6E6", linewidth=0.4)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    for ax in axes_flat[count:]:
        ax.set_visible(False)
    labels = [f"({chr(ord('a') + index)}) {TITLES[item['key']]}" for index, item in enumerate(experiments)]
    for ax, label in zip(axes_flat[:count], labels):
        ax.annotate(
            label,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=7,
            fontweight="bold",
        )
    for ax in axes_flat[count:]:
        ax.set_visible(False)
    for row in range(rows):
        row_axes = list(np.ravel(axes[row])) if rows > 1 else list(np.ravel(axes))
        for col_index, ax in enumerate(row_axes):
            if col_index > 0:
                ax.tick_params(axis="y", labelleft=False)
            if row == rows - 1 and ax.get_visible() and col_index == cols // 2:
                ax.set_xlabel("Accuracy change vs. Top-K decoding (percentage points)")
    if count:
        axes_flat[0].invert_yaxis()
    for row in range(rows):
        left = axes[row][0] if rows > 1 else axes[0]
        left.set_ylabel("Decoding strategy", fontsize=8)
    save(fig, str(STEM))


if __name__ == "__main__":
    main()
