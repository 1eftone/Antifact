import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compose Figure 5.3 by stacking 3 attention maps (slot0/7/15)."
    )
    parser.add_argument(
        "--source_dir",
        default="results/figures/interpretability/components",
        help="Directory containing attention_map_byte*_slot*.png files.",
    )
    parser.add_argument("--target_byte", type=int, default=0, help="Target byte index.")
    parser.add_argument(
        "--slots",
        nargs=3,
        type=int,
        default=[0, 7, 15],
        help="Three slot indices to compose (top/middle/bottom).",
    )
    parser.add_argument(
        "--out_png",
        default="fig5_3_attention_dynamic_alignment.png",
        help="Output composed PNG path.",
    )
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
        import matplotlib.image as mpimg
    except Exception as e:
        raise RuntimeError(
            "matplotlib is required for this script. Please install it in your local env."
        ) from e

    slot_files = []
    for slot in args.slots:
        img_path = os.path.join(
            args.source_dir, f"attention_map_byte{args.target_byte}_slot{slot}.png"
        )
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Missing source image: {img_path}")
        slot_files.append((slot, img_path))

    fig, axes = plt.subplots(3, 1, figsize=(12, 12))
    for ax, (slot, img_path) in zip(axes, slot_files):
        img = mpimg.imread(img_path)
        ax.imshow(img)
        ax.axis("off")
        #ax.set_title(f"Head {args.target_byte}: Byte {args.target_byte} at Slot {slot}")

    #fig.suptitle("Figure 5.3: Dynamic Alignment of Attention Peak Across Slots", y=0.995)
    fig.tight_layout()

    out_dir = os.path.dirname(os.path.abspath(args.out_png))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(args.out_png, dpi=200, bbox_inches="tight")
    print(f"Saved: {args.out_png}")


if __name__ == "__main__":
    main()
