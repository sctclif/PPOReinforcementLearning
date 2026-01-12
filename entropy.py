import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def find_event_file(run_dir: Path) -> Path:
    event_files = list(run_dir.glob("events.out.tfevents.*"))
    if len(event_files) == 0:
        raise FileNotFoundError(f"No event file found in {run_dir}")
    if len(event_files) > 1:
        raise RuntimeError(f"Multiple event files found in {run_dir}")
    return event_files[0]


def load_scalar_series(event_file: Path, tag: str) -> Tuple[List[int], List[float]]:
    ea = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    ea.Reload()

    if tag not in ea.Tags().get("scalars", []):
        raise ValueError(f"Tag '{tag}' not found in {event_file.name}")

    events = ea.Scalars(tag)
    return [e.step for e in events], [float(e.value) for e in events]


def moving_average(y: List[float], window: int) -> List[float]:
    if window <= 1 or len(y) < window:
        return y
    out = []
    half = window // 2
    for i in range(len(y)):
        lo = max(0, i - half)
        hi = min(len(y), i + half + 1)
        out.append(sum(y[lo:hi]) / (hi - lo))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tb_dir", required=True, help="Path to a single TensorBoard run directory")
    p.add_argument("--tag", default="train/std")
    p.add_argument("--out_dir", default="./plots")
    p.add_argument("--smooth", type=int, default=25)
    p.add_argument("--negate", action="store_true")
    p.add_argument("--label", type=str, default=None)
    args = p.parse_args()

    run_dir = Path(args.tb_dir).resolve()
    event_file = find_event_file(run_dir)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    steps, vals = load_scalar_series(event_file, args.tag)

    if args.negate:
        vals = [-v for v in vals]

    vals = moving_average(vals, args.smooth)

    label = args.label if args.label else run_dir.name

    plt.figure()
    plt.plot(steps, vals, label=label)
    plt.xlabel("Timesteps (SB3 step)")
    plt.ylabel(args.tag)
    plt.title(f"{args.tag} — {label}")
    plt.legend()
    plt.tight_layout()

    out_path = out_dir / f"{label.replace(' ', '_')}_{args.tag.replace('/', '_')}.png"
    plt.savefig(out_path, dpi=200)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
