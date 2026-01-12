import argparse
import csv
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt


def load_monitor_rewards(monitor_csv: Path) -> List[float]:
    rewards: List[float] = []
    with monitor_csv.open("r", newline="") as f:
        # Skip comment lines starting with '#'
        pos = f.tell()
        line = f.readline()
        while line.startswith("#"):
            pos = f.tell()
            line = f.readline()
        f.seek(pos)

        reader = csv.DictReader(f)
        if reader.fieldnames is None or "r" not in reader.fieldnames:
            raise ValueError(f"Monitor CSV missing 'r' column. Found: {reader.fieldnames}")

        for row in reader:
            try:
                rewards.append(float(row["r"]))
            except Exception:
                pass

    if not rewards:
        raise ValueError(f"No rewards parsed from {monitor_csv}")
    return rewards


def take_last_frac(vals: List[float], frac: float) -> List[float]:
    if frac <= 0 or frac > 1:
        raise ValueError("--final_frac must be in (0, 1].")
    n = max(1, int(len(vals) * frac))
    return vals[-n:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--monitor_file_a", required=True, help="Monitor CSV for eps A")
    p.add_argument("--monitor_file_b", required=True, help="Monitor CSV for eps B")
    p.add_argument("--label_a", default="eps = A")
    p.add_argument("--label_b", default="eps = B")
    p.add_argument("--final_frac", type=float, default=0.2, help="Final fraction of training to summarise")
    p.add_argument("--out_dir", default="./plots")
    p.add_argument("--outfile", default="eps_comparison.png")
    p.add_argument("--scatter", action="store_true", help="Overlay jittered points on top of the boxplots")
    args = p.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.outfile

    # Load rewards
    rewards_a = load_monitor_rewards(Path(args.monitor_file_a))
    rewards_b = load_monitor_rewards(Path(args.monitor_file_b))

    # Final window
    perf_a = take_last_frac(rewards_a, args.final_frac)
    perf_b = take_last_frac(rewards_b, args.final_frac)

    # Plot: both on the same axis, with color + alpha
    plt.figure(figsize=(7.8, 4.6))
    ax = plt.gca()

    bp = ax.boxplot(
        [perf_a, perf_b],
        labels=[args.label_a, args.label_b],
        patch_artist=True,   # filled boxes
        widths=0.55,
        showfliers=True,
        medianprops=dict(linewidth=2.0),
        whiskerprops=dict(linewidth=1.5),
        capprops=dict(linewidth=1.5),
    )

    # Colour + alpha (transparent fills)
    colors = ["tab:blue", "tab:orange"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
        patch.set_linewidth(1.5)

    # Match whiskers/caps/medians to box colour (polished look)
    for i, c in enumerate(colors):
        for key in ("whiskers", "caps"):
            bp[key][2 * i].set_color(c)
            bp[key][2 * i + 1].set_color(c)
        bp["medians"][i].set_color(c)

    # Make outliers a bit subtler
    for flier in bp["fliers"]:
        flier.set_alpha(0.35)
        flier.set_markersize(4)

    # Optional: overlay jittered points (nice for showing the actual distribution)
    if args.scatter:
        try:
            import numpy as np

            rng = np.random.default_rng(0)
            xs_a = 1 + rng.normal(0.0, 0.045, size=len(perf_a))
            xs_b = 2 + rng.normal(0.0, 0.045, size=len(perf_b))
            ax.scatter(xs_a, perf_a, alpha=0.25, s=14)
            ax.scatter(xs_b, perf_b, alpha=0.25, s=14)
        except Exception:
            # If numpy isn't available, just skip scatter overlay
            pass

    # Shared y-limits for fair comparison
    all_vals = perf_a + perf_b
    y_min, y_max = min(all_vals), max(all_vals)
    pad = 0.05 * (y_max - y_min if y_max > y_min else 1.0)
    ax.set_ylim(y_min - pad, y_max + pad)

    # Cosmetics
    ax.set_title("Final Performance Comparison (Higher is Better)")
    ax.set_ylabel("Episode return (Monitor)")
    ax.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
