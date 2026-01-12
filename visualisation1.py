import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3.common.results_plotter import load_results, ts2xy

# -------------------------
# Global style adjustments
# -------------------------
plt.rcParams.update({
    "font.size": 16,          # Base font size
    "axes.titlesize": 22,     # Title font size
    "axes.labelsize": 20,     # Axis label font size
    "legend.fontsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "lines.linewidth": 2.5,   # Thicker lines
})

log_dir = "./logs/reacher_experiment/"
epsilon_values = [0.1, 0.2, 0.3, 0.5]

# Bigger figure + higher DPI for print/readability
plt.figure(figsize=(14, 8), dpi=150)

for eps in epsilon_values:
    try:
        df = pd.read_csv(f"{log_dir}/ppo_eps_{eps}.monitor.csv", skiprows=1)

        # Rolling average for smoothing
        window_size = 100
        df['r_smooth'] = df['r'].rolling(window=window_size).mean()

        # X-axis: cumulative timesteps
        x = df['l'].cumsum()
        y = df['r_smooth']

        plt.plot(x, y, label=f'Clip Range = {eps}')

    except FileNotFoundError:
        print(f"Could not find log file for eps={eps}")

# Labels and title
plt.xlabel('Timesteps')
plt.ylabel('Average Reward (Smoothed)')
plt.title('PPO Performance on Reacher-v4\nEffect of Clipping Epsilon')

# Legend and grid
plt.legend(frameon=True)
plt.grid(True, alpha=0.3)

# Improve spacing
plt.tight_layout()

# Save high-quality figure
plt.savefig("learning_curve_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
