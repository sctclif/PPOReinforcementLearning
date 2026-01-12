import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
import torch

# --- CONFIGURATION ---
# 1. Point this to one of the zip files created by your training script
model_path = "./logs/models/ppo_reacher_eps_0.2" 
env_id = "Reacher-v4"

# 2. Setup the grid for the plot
# Reacher observations are 11-dimensional. We can only plot 2 dimensions in 3D.
# We will vary Dimension 0 and Dimension 1 (usually angles or positions)
# and keep the other 9 dimensions at 0.
x_min, x_max = -1.0, 1.0
y_min, y_max = -1.0, 1.0
resolution = 50  # Higher number = smoother graph but slower

# --- GENERATE DATA ---
print(f"Loading model from {model_path}...")
model = PPO.load(model_path)

# Create a grid of X and Y values
x = np.linspace(x_min, x_max, resolution)
y = np.linspace(y_min, y_max, resolution)
X, Y = np.meshgrid(x, y)

# We need to create valid observations for the model. 
# Flatten X and Y to create a list of coordinate pairs.
flat_x = X.flatten()
flat_y = Y.flatten()

# Create a batch of observations (Batch Size, Obs_Dim)
# Reacher-v4 has 11 obs dimensions. We fill them with zeros initially.
# You might need to adjust '11' if using a different env.
dummy_env = gym.make(env_id)
obs_dim = dummy_env.observation_space.shape[0]
batch_obs = np.zeros((len(flat_x), obs_dim))

# Fill the first two columns with our grid data
batch_obs[:, 0] = flat_x
batch_obs[:, 1] = flat_y

# If the env requires specific ranges for other values, set them here.
# For Reacher, 0 is generally a safe neutral state for velocities/targets.

print("Querying the Critic network (Value Function)...")
# Convert numpy array to PyTorch tensor
obs_tensor = torch.as_tensor(batch_obs).to(model.device)

# Query the Value Network (Critic)
# We don't need gradients for plotting
with torch.no_grad():
    # model.policy.predict_values returns the Value estimate (V(s))
    values = model.policy.predict_values(obs_tensor)

# Reshape values back to the grid shape (50x50) for plotting
Z = values.cpu().numpy().reshape(X.shape)

# --- PLOTTING (Style matches your image) ---
print("Generating Plot...")
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot the surface
# cmap='viridis' gives the purple-to-yellow gradient from your image
surf = ax.plot_surface(X, Y, Z, cmap='viridis', 
                       edgecolor='none', alpha=0.9, antialiased=True)

# Labels
ax.set_title(f"Value Function Surface\n{env_id} (Model: {model_path})", fontsize=14)
ax.set_xlabel('Observation Dim 0', fontsize=11)
ax.set_ylabel('Observation Dim 1', fontsize=11)
ax.set_zlabel('Predicted Value', fontsize=11)

# Add the color bar on the right
cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
cbar.set_label('Value', rotation=270, labelpad=15)

# Adjust viewing angle for better look
ax.view_init(elev=30, azim=-45)

plt.tight_layout()
plt.show()

dummy_env.close()