"""
Figure 5.2  Ablation Study: Positional Encoding under Shuffling
Two-panel approach:
  - Top: individual seed curves (thin) + mean (bold) for both conditions
  - Uses shaded bands (mean  std) behind individual curves
"""

import os
import re
import csv
from typing import List, Tuple, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = "results/logs/ablation"
OUT_FIG_DIR = "results/figures"
OUT_CSV_DIR = "results/csv"

SEEDS = [42, 1234, 2024]

EXPERIMENTS: Dict[int, Tuple[str, str]] = {
    seed: (
        os.path.join(BASE_DIR, f"checkpoints_hybrid_slot_implicit_bs_512_seed_{seed}_epochs_25"),
        os.path.join(BASE_DIR, f"checkpoints_hybrid_slot_implicit_bs_512_seed_{seed}_with_PE"),
    )
    for seed in SEEDS
}


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def parse_verify_log(path: str) -> Tuple[List[int], List[float]]:
    epochs: List[int] = []
    ge_vals: List[float] = []
    epoch_re = re.compile(r"^Epoch\s+(\d+):")
    ge_re = re.compile(r"Bytes Global Rank Avg:\s*([0-9.]+)")
    current_epoch = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            m_epoch = epoch_re.match(line)
            if m_epoch:
                current_epoch = int(m_epoch.group(1))
                continue
            m_ge = ge_re.search(line)
            if m_ge and current_epoch is not None:
                epochs.append(current_epoch)
                ge_vals.append(float(m_ge.group(1)))
                current_epoch = None
    if not epochs:
        raise ValueError(f"No epoch/GE pairs found in {path}")
    return epochs, ge_vals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    # ---- Parse all logs ----
    no_pe_data: Dict[int, Tuple[List[int], List[float]]] = {}
    with_pe_data: Dict[int, Tuple[List[int], List[float]]] = {}
    for seed in SEEDS:
        no_pe_dir, with_pe_dir = EXPERIMENTS[seed]
        no_pe_data[seed]   = parse_verify_log(os.path.join(no_pe_dir, "verify_log.txt"))
        with_pe_data[seed] = parse_verify_log(os.path.join(with_pe_dir, "verify_log.txt"))

    # ---- Build aligned arrays ----
    max_ep = 25
    epochs_arr = np.arange(1, max_ep + 1)

    no_pe_matrix   = np.full((len(SEEDS), max_ep), np.nan)
    with_pe_matrix = np.full((len(SEEDS), max_ep), np.nan)

    for i, seed in enumerate(SEEDS):
        for ep, ge in zip(*no_pe_data[seed]):
            if ep <= max_ep:
                no_pe_matrix[i, ep - 1] = ge
        for ep, ge in zip(*with_pe_data[seed]):
            if ep <= max_ep:
                with_pe_matrix[i, ep - 1] = ge

    no_pe_mean   = np.nanmean(no_pe_matrix, axis=0)
    no_pe_std    = np.nanstd(no_pe_matrix, axis=0)
    with_pe_mean = np.nanmean(with_pe_matrix, axis=0)
    with_pe_std  = np.nanstd(with_pe_matrix, axis=0)

    # ---- Colours ----
    COLOR_NO_PE   = "#2ca02c"   # rich green
    COLOR_WITH_PE = "#d62728"   # rich red
    ALPHA_BAND    = 0.15
    ALPHA_INDIV   = 0.45

    # Individual-seed styling
    seed_markers = {42: "o", 1234: "s", 2024: "D"}
    seed_labels  = {42: "seed 42", 1234: "seed 1234", 2024: "seed 2024"}

    # ---- Figure ----
    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Shaded bands (mean  std)
    ax.fill_between(
        epochs_arr,
        no_pe_mean - no_pe_std,
        no_pe_mean + no_pe_std,
        color=COLOR_NO_PE, alpha=ALPHA_BAND,
    )
    ax.fill_between(
        epochs_arr,
        with_pe_mean - with_pe_std,
        with_pe_mean + with_pe_std,
        color=COLOR_WITH_PE, alpha=ALPHA_BAND,
    )

    # Individual seed curves (thin, semi-transparent)
    for i, seed in enumerate(SEEDS):
        ax.plot(
            epochs_arr, no_pe_matrix[i],
            color=COLOR_NO_PE, alpha=ALPHA_INDIV,
            linewidth=1, linestyle="--",
            marker=seed_markers[seed], markersize=7,
        )
        ax.plot(
            epochs_arr, with_pe_matrix[i],
            color=COLOR_WITH_PE, alpha=ALPHA_INDIV,
            linewidth=1, linestyle="--",
            marker=seed_markers[seed], markersize=7,
        )

    # Bold mean curves
    ax.plot(
        epochs_arr, no_pe_mean,
        color=COLOR_NO_PE, linewidth=2.5, marker="o", markersize=8,
        label="w/o PE  (mean  std)", zorder=5,
    )
    ax.plot(
        epochs_arr, with_pe_mean,
        color=COLOR_WITH_PE, linewidth=2.5, marker="^", markersize=8,
        label="w/ PE  (mean  std)", zorder=5,
    )

    # ---- Annotations ----
    # Mark convergence epoch for no-PE mean (first epoch where mean GE < 1)
    conv_epochs = np.where(no_pe_mean < 1)[0]
    if len(conv_epochs) > 0:
        conv_ep = conv_epochs[0] + 1  # 1-indexed
        ax.axvline(x=conv_ep, color=COLOR_NO_PE, linestyle=":", alpha=0.6, linewidth=1.2)
        ax.annotate(
            f"GE < 1\n(epoch {conv_ep})",
            xy=(conv_ep, no_pe_mean[conv_ep - 1]),
            xytext=(conv_ep + 2, 15),
            fontsize=9,
            color=COLOR_NO_PE,
            arrowprops=dict(arrowstyle="->", color=COLOR_NO_PE, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLOR_NO_PE, alpha=0.8),
        )

    # Annotate with-PE final GE
    final_ge_with_pe = with_pe_mean[-1]
    ax.annotate(
        f"final GE  {final_ge_with_pe:.1f}",
        xy=(25, final_ge_with_pe),
        xytext=(21, final_ge_with_pe + 30),
        fontsize=9,
        color=COLOR_WITH_PE,
        arrowprops=dict(arrowstyle="->", color=COLOR_WITH_PE, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLOR_WITH_PE, alpha=0.8),
    )

    # ---- Axes styling ----
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Guessing Entropy (GE)", fontsize=13)
    ax.set_title(
        "Ablation: Positional Encoding under Shuffling",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.set_xlim(0.5, 25.5)
    ax.set_ylim(-5, 175)
    ax.grid(True, which="major", alpha=0.25, linewidth=0.8)
    ax.grid(True, which="minor", alpha=0.10, linewidth=0.5)

    # Legend
    ax.legend(
        loc="upper right", fontsize=11,
        framealpha=0.9, edgecolor="#cccccc",
    )

    # Seed marker mini-legend (bottom-left)
    from matplotlib.lines import Line2D
    seed_handles = [
        Line2D([0], [0], marker=seed_markers[s], color="gray", linestyle="None",
               markersize=8, label=seed_labels[s])
        for s in SEEDS
    ]
    seed_leg = ax.legend(
        handles=seed_handles, loc="lower left",
        fontsize=8, framealpha=0.8, edgecolor="#cccccc",
        title="Individual seeds", title_fontsize=9,
    )
    ax.add_artist(seed_leg)

    # Re-add main legend (it gets overwritten)
    main_handles = [
        Line2D([0], [0], color=COLOR_NO_PE, linewidth=2.5, marker="o", markersize=8,
               label="w/o PE  (mean  std)"),
        Line2D([0], [0], color=COLOR_WITH_PE, linewidth=2.5, marker="^", markersize=8,
               label="w/ PE  (mean  std)"),
    ]
    ax.legend(
        handles=main_handles,
        loc="upper right", fontsize=11,
        framealpha=0.9, edgecolor="#cccccc",
    )

    fig.tight_layout()

    # ---- Save ----
    os.makedirs(OUT_FIG_DIR, exist_ok=True)
    out_png = os.path.join(OUT_FIG_DIR, "fig5_2_ablation_all_seeds.png")
    out_pdf = os.path.join(OUT_FIG_DIR, "fig5_2_ablation_all_seeds.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")

    # ---- Combined CSV ----
    os.makedirs(OUT_CSV_DIR, exist_ok=True)
    out_csv = os.path.join(OUT_CSV_DIR, "fig5_2_ablation_all_seeds.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["epoch"]
        for seed in SEEDS:
            header += [f"no_pe_seed{seed}", f"with_pe_seed{seed}"]
        header += ["no_pe_mean", "no_pe_std", "with_pe_mean", "with_pe_std"]
        writer.writerow(header)
        for ep_idx in range(max_ep):
            row = [ep_idx + 1]
            for i, seed in enumerate(SEEDS):
                row.append(no_pe_matrix[i, ep_idx])
                row.append(with_pe_matrix[i, ep_idx])
            row += [
                no_pe_mean[ep_idx], no_pe_std[ep_idx],
                with_pe_mean[ep_idx], with_pe_std[ep_idx],
            ]
            writer.writerow(row)
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
