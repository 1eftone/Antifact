import argparse
import csv
import os
import re
from typing import List, Tuple


def parse_verify_log(path: str) -> Tuple[List[int], List[float]]:
    """Parse epoch index and Bytes Global Rank Avg from verify_log.txt."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 5.1 (Epoch vs GE)")
    parser.add_argument(
        "--exp2_log",
        default="results/logs/main/exp2/verify_log.txt",
        help="verify_log.txt for Exp2 (CNN known shuffle)",
    )
    parser.add_argument(
        "--exp3_log",
        default="results/logs/main/exp3/verify_log.txt",
        help="verify_log.txt for Exp3 (CNN unknown shuffle)",
    )
    parser.add_argument(
        "--exp4_log",
        default="results/logs/main/exp4/verify_log.txt",
        help="verify_log.txt for Exp4 (Slot Attention no PE)",
    )
    parser.add_argument(
        "--out_png",
        default="fig5_1_epochs_ge.png",
        help="output figure path",
    )
    parser.add_argument(
        "--out_csv",
        default="fig5_1_epochs_ge.csv",
        help="output csv path for plotting data",
    )
    args = parser.parse_args()

    e2_x, e2_y = parse_verify_log(args.exp2_log)
    e3_x, e3_y = parse_verify_log(args.exp3_log)
    e4_x, e4_y = parse_verify_log(args.exp4_log)

    max_epoch = max(max(e2_x), max(e3_x), max(e4_x))
    e2_map = dict(zip(e2_x, e2_y))
    e3_map = dict(zip(e3_x, e3_y))
    e4_map = dict(zip(e4_x, e4_y))

    out_dir = os.path.dirname(os.path.abspath(args.out_csv))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "exp2_ge", "exp3_ge", "exp4_ge"])
        for ep in range(1, max_epoch + 1):
            writer.writerow([
                ep,
                e2_map.get(ep, ""),
                e3_map.get(ep, ""),
                e4_map.get(ep, ""),
            ])
    print(f"Saved plotting data: {args.out_csv}")

    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available in current environment, skipped PNG generation.")
        return

    plt.figure(figsize=(10, 6))
    # plt.plot(e2_x, e2_y, color="tab:blue", marker="o", linewidth=2, label="Recombination CNN+MLP (slot-indexed)")
    plt.plot(e3_x, e3_y, color="tab:red", marker="s", linewidth=2, label="Recomb CNN+MLP")
    plt.plot(e4_x, e4_y, color="tab:green", marker="^", linewidth=2, label="CBRM")

    plt.title("Performance Comparison (Epoch vs GE)")
    plt.xlabel("Epoch")
    plt.ylabel("Guessing Entropy (GE)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=200)
    print(f"Saved: {args.out_png}")


if __name__ == "__main__":
    main()
