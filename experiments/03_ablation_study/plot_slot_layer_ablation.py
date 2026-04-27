"""
Slot layer ablation: validation GE vs. training epoch.

Compares 1, 2, and 3 Slot Attention layers using Bytes Global Rank Avg from
verify_log.txt. The visual style follows the top panel of fig5_2b_slot_vs_set.
"""

import csv
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", ".matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_FIG_DIR = "results/figures"
OUT_CSV_DIR = "results/csv"
MAX_EPOCH_TO_PLOT = 30
ANNOTATION_POSITIONS = {
    "1 Slot Layer": (22.5, 82),
    "2 Slot Layers": (24.1, 28),
    "3 Slot Layers": (23.2, 55),
}


@dataclass(frozen=True)
class RunConfig:
    label: str
    color: str
    marker: str
    log_path: str


RUNS = [
    RunConfig(
        label="1 Slot Layer",
        color="#d62728",
        marker="s",
        log_path="results/logs/ablation/slot_layers/layers_1/verify_log.txt",
    ),
    RunConfig(
        label="2 Slot Layers",
        color="#1f77b4",
        marker="o",
        log_path="results/logs/ablation/slot_layers/layers_2/verify_log.txt",
    ),
    RunConfig(
        label="3 Slot Layers",
        color="#2ca02c",
        marker="^",
        log_path="results/logs/ablation/slot_layers/layers_3/verify_log.txt",
    ),
]


def parse_verify_log(path: str) -> Tuple[List[int], List[float], List[List[int]]]:
    """Parse epoch, Bytes Global Rank Avg, and per-byte detail."""
    epochs: List[int] = []
    ge_vals: List[float] = []
    details: List[List[int]] = []

    epoch_re = re.compile(r"^Epoch\s+(\d+):")
    ge_re = re.compile(r"Bytes Global Rank Avg:\s*([0-9.]+)")
    detail_re = re.compile(r"Bytes Detail:\s*\[([^\]]+)\]")

    current_epoch = None
    current_ge = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            m_epoch = epoch_re.match(line)
            if m_epoch:
                current_epoch = int(m_epoch.group(1))
                current_ge = None
                continue

            m_ge = ge_re.search(line)
            if m_ge and current_epoch is not None:
                current_ge = float(m_ge.group(1))
                continue

            m_detail = detail_re.search(line)
            if m_detail and current_epoch is not None and current_ge is not None:
                byte_detail = [int(x.strip()) for x in m_detail.group(1).split(",")]
                epochs.append(current_epoch)
                ge_vals.append(current_ge)
                details.append(byte_detail)
                current_epoch = None
                current_ge = None

    if not epochs:
        raise ValueError(f"No epoch/GE pairs found in {path}")
    return epochs, ge_vals, details


def align_series(max_epoch: int, epochs: List[int], values: List[float]) -> np.ndarray:
    arr = np.full(max_epoch, np.nan)
    for epoch, value in zip(epochs, values):
        if 1 <= epoch <= max_epoch:
            arr[epoch - 1] = value
    return arr


def first_epoch_below(values: np.ndarray, threshold: float) -> int | None:
    valid = np.where(values < threshold)[0]
    if len(valid) == 0:
        return None
    return int(valid[0] + 1)


def main() -> None:
    parsed: Dict[str, Tuple[List[int], List[float], List[List[int]]]] = {}
    for run in RUNS:
        parsed[run.label] = parse_verify_log(run.log_path)

    max_epoch = min(MAX_EPOCH_TO_PLOT, max(max(epochs) for epochs, _, _ in parsed.values()))
    epoch_axis = np.arange(1, max_epoch + 1)

    ge_by_label = {
        label: align_series(max_epoch, epochs, ge_vals)
        for label, (epochs, ge_vals, _) in parsed.items()
    }

    fig, ax = plt.subplots(figsize=(9, 5))

    for run in RUNS:
        ge_arr = ge_by_label[run.label]
        ax.plot(
            epoch_axis,
            ge_arr,
            color=run.color,
            linewidth=2.4,
            marker=run.marker,
            markersize=5.5,
            markevery=2,
            label=run.label,
            zorder=4,
        )

    ax.axhline(y=1, color="gray", linestyle=":", linewidth=1.1, alpha=0.75)
    ax.text(1.0, 5.5, "GE = 1", fontsize=9, color="gray", style="italic")

    for run in RUNS:
        ge_arr = ge_by_label[run.label]
        conv_epoch = first_epoch_below(ge_arr, threshold=1.0)
        text_xy = ANNOTATION_POSITIONS[run.label]
        if conv_epoch is None:
            finite_idx = np.where(np.isfinite(ge_arr))[0]
            final_epoch = int(finite_idx[-1] + 1)
            final_ge = ge_arr[final_epoch - 1]
            ax.annotate(
                f"no GE < 1\nfinal {final_ge:.1f}",
                xy=(final_epoch, final_ge),
                xytext=text_xy,
                fontsize=9,
                color=run.color,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=run.color, lw=1.3),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=run.color, alpha=0.96),
                zorder=10,
            )
            continue

        ax.annotate(
            f"GE < 1\n(epoch {conv_epoch})",
            xy=(conv_epoch, ge_arr[conv_epoch - 1]),
            xytext=text_xy,
            fontsize=9,
            color=run.color,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=run.color, lw=1.3),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=run.color, alpha=0.96),
            zorder=10,
        )

    ax.set_title(
        "Ablation: Number of Slot Layers",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Guessing Entropy (GE)", fontsize=13)
    ax.set_xlim(0.5, max_epoch + 0.5)
    ax.set_ylim(-5, 185)
    ax.grid(True, which="major", alpha=0.25, linewidth=0.8)
    ax.grid(True, which="minor", alpha=0.10, linewidth=0.5)
    ax.minorticks_on()
    ax.legend(loc="upper right", fontsize=11, framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout()

    os.makedirs(OUT_FIG_DIR, exist_ok=True)
    out_png = os.path.join(OUT_FIG_DIR, "slot_layer_ablation_ge.png")
    out_pdf = os.path.join(OUT_FIG_DIR, "slot_layer_ablation_ge.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")

    os.makedirs(OUT_CSV_DIR, exist_ok=True)
    out_csv = os.path.join(OUT_CSV_DIR, "slot_layer_ablation_ge.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "slot_layers_1_ge", "slot_layers_2_ge", "slot_layers_3_ge"])
        for idx in range(max_epoch):
            row_values = [
                ge_by_label["1 Slot Layer"][idx],
                ge_by_label["2 Slot Layers"][idx],
                ge_by_label["3 Slot Layers"][idx],
            ]
            writer.writerow(
                [
                    idx + 1,
                    *[value if np.isfinite(value) else "" for value in row_values],
                ]
            )
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
