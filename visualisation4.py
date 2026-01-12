import numpy as np
import matplotlib.pyplot as plt

# Load the saved data
data_path = "./logs/training_logs/value_history_eps_0.2.npy"
value_data = np.load(data_path)

# Extract dimensions
n_trials, max_steps = value_data.shape

# Setup Grid
x = np.arange(0, max_steps)
y = np.arange(0, n_trials)
X, Y = np.meshgrid(x, y)
Z = value_data

# Plot
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='k', linewidth=0.1, alpha=0.9)

ax.set_xlabel('Time (Steps)')
ax.set_ylabel('Trial (Episode #)')
ax.set_zlabel('Value (V)')
ax.set_title('Regenerated Value Function Surface')

fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
ax.view_init(elev=30, azim=-120)

plt.tight_layout()
plt.show()