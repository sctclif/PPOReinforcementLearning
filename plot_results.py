import os
import pandas as pd
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
clipping_rates = [0.01, 0.2, 0.8]
log_dir = "./logs/training_logs/"
window_size = 50
output_path = "./ppo_clip_comparison.png"

# --- LIGHT DOCUMENT-FRIENDLY TUNING ---
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "lines.linewidth": 2.0,
})

plt.figure(figsize=(10, 5), dpi=200)

for epsilon in clipping_rates:
    run_name = f"ppo_reacher_eps_{epsilon}"
    file_path = os.path.join(log_dir, f"{run_name}.monitor.csv")

    if os.path.exists(file_path):
        df = pd.read_csv(file_path, skiprows=1)
        df["timesteps"] = df["l"].cumsum()
        df["smoothed_reward"] = df["r"].rolling(window=window_size).mean()

        plt.plot(
            df["timesteps"],
            df["smoothed_reward"],
            label=f"ε = {epsilon}"
        )
    else:
        print(f"Warning: Missing log file for epsilon {epsilon}")

plt.title("PPO Training Progress: Clip Range Comparison")
plt.xlabel("Timesteps")
plt.ylabel(f"Average Reward (Moving Avg {window_size})")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

# --- SAVE LOCALLY ---
plt.savefig(output_path, bbox_inches="tight")
plt.show()

print(f"Saved figure to {output_path}")
