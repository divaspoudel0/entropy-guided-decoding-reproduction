import json
from pathlib import Path

import numpy as np
from orx_figstyle import BASELINE, PALETTE, WIDE, figure_grid, panel_labels, save, use_style

ROOT = Path(__file__).resolve().parent.parent
POINTS = ROOT / "data" / "correlation_base_points.json"
RESULTS = ROOT / "data" / "correlation_base_results.json"
STEM = ROOT / "figures" / "correlation_base_scatter"

PANELS = [
    ("upper", "hmm_upper", "Upper bound", PALETTE["blue"]),
    ("lower", "hmm_lower", "Lower bound", PALETTE["orange"]),
    ("empirical", "hmm_empirical", "Empirical (midpoint)", PALETTE["green"]),
]


def load():
    points = json.loads(POINTS.read_text(encoding="utf-8"))
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    x = np.array([row["llm_mc_entropy"] for row in points], dtype=float)
    values = {key: np.array([row[key] for row in points], dtype=float) for _, key, _, _ in PANELS}
    return x, values, results


def main():
    use_style()
    x, values, results = load()
    fig, axes = figure_grid(nrows=1, ncols=3, width=WIDE, ratio=0.36, sharex=True, sharey=True)
    all_y = np.concatenate([values[key] for _, key, _, _ in PANELS])
    x_lo, x_hi = float(x.min()), float(x.max())
    y_lo, y_hi = float(all_y.min()), float(all_y.max())
    pad_x = 0.04 * (x_hi - x_lo)
    pad_y = 0.05 * (y_hi - y_lo)
    for ax, (name, key, label, color) in zip(axes, PANELS):
        stats = results["correlations"][name]
        ax.scatter(x, values[key], s=4, color=color, alpha=0.16, linewidths=0, rasterized=True)
        grid = np.array([x_lo, x_hi])
        ax.plot(grid, stats["slope"] * grid + stats["intercept"], color=BASELINE, linewidth=0.9)
        ax.set_xlim(x_lo - pad_x, x_hi + pad_x)
        ax.set_ylim(y_lo - pad_y, y_hi + pad_y)
        ax.grid(axis="x", color="#E6E6E6", linewidth=0.4)
        ax.annotate(
            f"r = {stats['pearson']:.3f}\n\u03c1 = {stats['spearman']:.3f}",
            xy=(0.04, 0.96),
            xycoords="axes fraction",
            ha="left",
            va="top",
            fontsize=7,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    panel_labels(axes)
    axes[0].set_ylabel("HMM future 8-step entropy bound (nats)")
    axes[1].set_xlabel("LLM Monte-Carlo future 8-step entropy (nats)")
    save(fig, str(STEM))


if __name__ == "__main__":
    main()
