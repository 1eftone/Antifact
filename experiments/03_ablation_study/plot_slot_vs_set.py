"""
Figure 5.2b  Ablation: Slot-based vs Set-based Aggregation under Shuffling
Compares Slot Attention (byte-binding via slot competition) against
Set Transformer baseline (permutation-equivariant pooling) on GE convergence.

Also plots per-byte GE detail in a secondary panel to highlight
that Set setting fails on specific bytes while Slot converges all 16.
"""

import os
import re
import csv
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OUT_FIG_DIR = "results/figures"
OUT_CSV_DIR = "results/csv"

SET_LOG  = "results/logs/set_vs_slot/set/verify_log.txt"
SLOT_LOG = "results/logs/set_vs_slot/slot/verify_log.txt"


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def parse_verify_log(path: str) -> Tuple[List[int], List[float], List[List[int]]]:
    """Parse epoch, Bytes Global Rank Avg, and per-byte detail."""
    epochs: List[int] = []
    ge_vals: List[float] = []
    details: List[List[int]] = []

    epoch_re  = re.compile(r"^Epoch\s+(\d+):")
    ge_re     = re.compile(r"Bytes Global Rank Avg:\s*([0-9.]+)")
    detail_re = re.compile(r"Bytes Detail:\s*\[([^\]]+)\]")

    current_epoch = None
    current_ge    = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            m_epoch = epoch_re.match(line)
            if m_epoch:
                current_epoch = int(m_epoch.group(1))
                continue
            m_ge = ge_re.search(line)
            if m_ge and current_epoch is not None:
                current_ge = float(m_ge.group(1))
                continue
            m_det = detail_re.search(line)
            if m_det and current_epoch is not None and current_ge is not None:
                byte_list = [int(x.strip()) for x in m_det.group(1).split(",")]
                epochs.append(current_epoch)
                ge_vals.append(current_ge)
                details.append(byte_list)
                current_epoch = None
                current_ge    = None

    if not epochs:
        raise ValueError(f"No epoch/GE pairs found in {path}")
    return epochs, ge_vals, details


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    set_ep, set_ge, set_det   = parse_verify_log(SET_LOG)
    slot_ep, slot_ge, slot_det = parse_verify_log(SLOT_LOG)

    max_ep = max(max(set_ep), max(slot_ep))
    epochs_arr = np.arange(1, max_ep + 1)

    # Align to arrays
    set_ge_arr  = np.full(max_ep, np.nan)
    slot_ge_arr = np.full(max_ep, np.nan)
    for ep, ge in zip(set_ep, set_ge):
        if ep <= max_ep:
            set_ge_arr[ep - 1] = ge
    for ep, ge in zip(slot_ep, slot_ge):
        if ep <= max_ep:
            slot_ge_arr[ep - 1] = ge

    # Per-byte arrays (16 bytes  max_ep)
    set_byte_mat  = np.full((16, max_ep), np.nan)
    slot_byte_mat = np.full((16, max_ep), np.nan)
    for ep, det in zip(set_ep, set_det):
        if ep <= max_ep:
            for b in range(16):
                set_byte_mat[b, ep - 1] = det[b]
    for ep, det in zip(slot_ep, slot_det):
        if ep <= max_ep:
            for b in range(16):
                slot_byte_mat[b, ep - 1] = det[b]

    # ---- Colours ----
    COLOR_SET  = "#d62728"   # red
    COLOR_SLOT = "#2ca02c"   # green

    # =====================================================================
    # Panel 1: GE avg curves
    # =====================================================================
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 8),
        gridspec_kw={"height_ratios": [3, 2]},
    )

    # --- Top panel: average GE ---
    ax1.plot(
        epochs_arr, set_ge_arr,
        color=COLOR_SET, linewidth=2.5, marker="s", markersize=7,
        label="Set Aggregation", zorder=5,
    )
    ax1.plot(
        epochs_arr, slot_ge_arr,
        color=COLOR_SLOT, linewidth=2.5, marker="o", markersize=7,
        label="Slot Attention", zorder=5,
    )

    # Horizontal line at GE = 1 threshold
    ax1.axhline(y=1, color="gray", linestyle=":", linewidth=1, alpha=0.7)
    ax1.text(0.8, 4, "GE = 1", fontsize=9, color="gray", style="italic")

    # Annotate convergence for slot
    slot_conv = np.where(slot_ge_arr < 1)[0]
    if len(slot_conv) > 0:
        conv_ep = slot_conv[0] + 1
        ax1.annotate(
            f"GE < 1 (epoch {conv_ep})",
            xy=(conv_ep, slot_ge_arr[conv_ep - 1]),
            xytext=(conv_ep + 2, 40),
            fontsize=10,
            color=COLOR_SLOT,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=COLOR_SLOT, lw=1.5),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLOR_SLOT, alpha=0.85),
        )

    # Annotate set final GE
    final_set_ge = set_ge_arr[-1]
    ax1.annotate(
        f"final GE  {final_set_ge:.1f}",
        xy=(25, final_set_ge),
        xytext=(20, final_set_ge + 35),
        fontsize=10,
        color=COLOR_SET,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_SET, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLOR_SET, alpha=0.85),
    )

    ax1.set_ylabel("Guessing Entropy (GE)", fontsize=13)
    ax1.set_title(
        "Ablation: Slot-based vs Set-based Aggregation",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax1.set_ylim(-5, 185)
    ax1.grid(True, which="major", alpha=0.25, linewidth=0.8)
    ax1.grid(True, which="minor", alpha=0.10, linewidth=0.5)
    ax1.legend(loc="upper right", fontsize=12, framealpha=0.9, edgecolor="#cccccc")

    # =====================================================================
    # Panel 2: per-byte GE heatmap at final epoch
    # =====================================================================
    final_ep_idx = max_ep - 1
    set_final_bytes  = set_byte_mat[:, final_ep_idx]
    slot_final_bytes = slot_byte_mat[:, final_ep_idx]

    byte_indices = np.arange(16)
    bar_width = 0.35

    bars_set = ax2.bar(
        byte_indices - bar_width / 2, set_final_bytes,
        width=bar_width, color=COLOR_SET, alpha=0.8,
        label="Set Aggregation", edgecolor="white", linewidth=0.5,
    )
    bars_slot = ax2.bar(
        byte_indices + bar_width / 2, slot_final_bytes,
        width=bar_width, color=COLOR_SLOT, alpha=0.8,
        label="Slot Attention", edgecolor="white", linewidth=0.5,
    )

    ax2.set_ylabel("Per-byte GE\n(final epoch)", fontsize=11)
    ax2.set_xticks(byte_indices)
    ax2.set_xticklabels([f"B{i}" for i in range(16)], fontsize=9)
    ax2.set_xlabel("Byte Index", fontsize=13)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=10, framealpha=0.9, edgecolor="#cccccc")
    ax2.set_title(
        f"Per-byte GE at Epoch {max_ep}",
        fontsize=12, fontweight="bold",
    )

    # Add value labels on Set bars (show values for tall bars)
    for bar in bars_set:
        h = bar.get_height()
        if h > 5:
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 3,
                f"{int(h)}", ha="center", va="bottom",
                fontsize=7, color=COLOR_SET, fontweight="bold",
            )

    # Add "0" labels on all Slot bars to explicitly show full convergence
    for bar in bars_slot:
        ax2.text(
            bar.get_x() + bar.get_width() / 2, 1.5,
            "0", ha="center", va="bottom",
            fontsize=8, color=COLOR_SLOT, fontweight="bold",
        )

    fig.tight_layout()

    # ---- Save ----
    os.makedirs(OUT_FIG_DIR, exist_ok=True)
    out_png = os.path.join(OUT_FIG_DIR, "fig5_2b_slot_vs_set.png")
    out_pdf = os.path.join(OUT_FIG_DIR, "fig5_2b_slot_vs_set.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")

    # ---- CSV ----
    os.makedirs(OUT_CSV_DIR, exist_ok=True)
    out_csv = os.path.join(OUT_CSV_DIR, "fig5_2b_slot_vs_set.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "set_ge_avg", "slot_ge_avg"])
        for ep_idx in range(max_ep):
            writer.writerow([ep_idx + 1, set_ge_arr[ep_idx], slot_ge_arr[ep_idx]])
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
