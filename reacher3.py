import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

# --- CONFIGURATION ---
env_id = "Reacher-v4"
n_trials = 50           # How many times we check progress (The "Trial" Axis)
steps_per_trial = 50    # Length of one episode
train_steps_per_epoch = 2000 # How much to train between checks
fixed_seed = 42         # <--- KEY: Forces the target to stay in one spot for the graph

# --- SETUP ---
# 1. Create a FRESH model (not loaded) so we can see the learning curve
env = gym.make(env_id)
model = PPO("MlpPolicy", env, verbose=0, seed=fixed_seed)

# 2. Create a separate environment just for testing the graph
# We will keep resetting this one to the SAME seed.
eval_env = gym.make(env_id)

# Matrix to store data: [Trials (Learning Progress) x Time (Steps in Episode)]
value_history = np.zeros((n_trials, steps_per_trial))

print("--- Starting Training & Recording Loop ---")

for trial in range(n_trials):
    # A. RECORDING PHASE (The "Probe")
    # We reset with the SAME seed every time to fix the target position
    obs, _ = eval_env.reset(seed=fixed_seed)
    
    for step in range(steps_per_trial):
        # Get the Value estimate (Critic)
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).to(model.device).unsqueeze(0)
        with torch.no_grad():
            value = model.policy.predict_values(obs_tensor).item()
        
        value_history[trial, step] = value
        
        # Step the agent (Deterministic = Best behavior known so far)
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = eval_env.step(action)
        
        if terminated or truncated:
            # Fill remaining steps with 0 or last value if it ends early
            value_history[trial, step+1:] = value 
            break

    # B. TRAINING PHASE
    # Now we let the agent practice on random targets to actually learn
    model.learn(total_timesteps=train_steps_per_epoch, progress_bar=False)
    print(f"Trial {trial+1}/{n_trials} complete.")

eval_env.close()
env.close()

# --- PLOTTING ---
print("Generating Smooth Surface Plot...")

x = np.arange(0, steps_per_trial)
y = np.arange(0, n_trials)
X, Y = np.meshgrid(x, y)
Z = value_history

fig = plt.figure(figsize=(14, 9))
ax = fig.add_subplot(111, projection='3d')

# 'viridis' or 'plasma' usually look best for these surfaces
surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none', alpha=0.9, antialiased=True)

ax.set_xlabel('Time (Steps within Episode)')
ax.set_ylabel('Trial (Training Progress)')
ax.set_zlabel('Predicted Value')
ax.set_title(f'Value Function Evolution\n(Fixed Target Seed: {fixed_seed})')

# Add colorbar
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Value')

# Set view angle to see the "Waterfall"
ax.view_init(elev=30, azim=-125)

plt.tight_layout()
plt.show()