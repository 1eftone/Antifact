import argparse
import csv
import os
from typing import List, Tuple


def resolve_path(explicit: str, default_path: str, name: str) -> str:
    path = explicit if explicit else default_path
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {name} image: {path}")
    return path


def write_manifest_csv(out_csv: str, rows: List[Tuple[str, str]]) -> None:
    out_dir = os.path.dirname(os.path.abspath(out_csv))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["panel", "image_path"])
        for panel, image_path in rows:
            writer.writerow([panel, image_path])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Figure 5.4 by stacking SNR, Integrated Gradients, and Attention maps."
    )
    parser.add_argument(
        "--dataset_path",
        default="data/Ascad_v2_dataset_extracted.h5",
        help="Dataset path metadata for this figure (existence check only).",
    )
    parser.add_argument("--target_byte", type=int, default=0, help="Target byte index.")
    parser.add_argument("--target_slot", type=int, default=0, help="Target slot index.")

    parser.add_argument("--snr_png", default="", help="Optional explicit SNR image path.")
    parser.add_argument("--ig_png", default="", help="Optional explicit IG image path.")
    parser.add_argument("--attn_png", default="", help="Optional explicit Attention image path.")

    parser.add_argument(
        "--out_csv",
        default="fig5_4_snr_ig_attn_manifest.csv",
        help="Output CSV that records the 3 source images.",
    )
    parser.add_argument(
        "--out_png",
        default="fig5_4_snr_ig_attn.png",
        help="Output composed Figure 5.4 PNG.",
    )
    args = parser.parse_args()

    base = "results/figures/interpretability/components"
    default_snr = os.path.join(base, f"snr_byte{args.target_byte}_slot{args.target_slot}.png")
    default_ig = os.path.join(base, f"ig_map_byte{args.target_byte}_slot{args.target_slot}.png")
    default_attn = os.path.join(
        base, f"attention_map_byte{args.target_byte}_slot{args.target_slot}.png"
    )

    snr_path = resolve_path(args.snr_png, default_snr, "SNR")
    ig_path = resolve_path(args.ig_png, default_ig, "Integrated Gradients")
    attn_path = resolve_path(args.attn_png, default_attn, "Attention")

    rows = [
        ("Top: Physical SNR", snr_path),
        ("Middle: Integrated Gradients", ig_path),
        ("Bottom: Attention Map", attn_path),
    ]
    write_manifest_csv(args.out_csv, rows)
    print(f"Saved manifest CSV: {args.out_csv}")

    try:
        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available in current environment, skipped PNG generation.")
        return

    fig, axes = plt.subplots(3, 1, figsize=(12, 12))
    for ax, (panel_title, image_path) in zip(axes, rows):
        img = mpimg.imread(image_path)
        ax.imshow(img)
        ax.axis("off")
        #ax.set_title(panel_title)

    # fig.suptitle(
    #     f"Figure 5.4: Multi-perspective Explainability (byte={args.target_byte}, slot={args.target_slot})",
    #     y=0.995,
    # )
    fig.tight_layout()

    out_dir = os.path.dirname(os.path.abspath(args.out_png))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(args.out_png, dpi=200, bbox_inches="tight")
    print(f"Saved: {args.out_png}")


if __name__ == "__main__":
    main()
