import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

# 1. Load the Environment with 'human' rendering
# This opens a window so you can watch
env = gym.make("Reacher-v4", render_mode="human")

# 2. Load your trained model
# Ensure you have 'ppo_reacher_arm.zip' from the previous training step
try:
    model = PPO.load("ppo_reacher_agent")
except:
    print("Error: Could not find trained model. Make sure you trained it first!")
    exit()

# 3. Define a list of test targets (X, Y coordinates)
# The reacher usually operates in a range roughly between -0.2 and 0.2
test_targets = [
    [0.1, 0.1],   # Top Right
    [-0.1, -0.1], # Bottom Left
    [0.1, -0.1],  # Bottom Right
    [-0.1, 0.1],  # Top Left
    [0.2, 0.0]    # Extreme Right
]

print("Starting manual test... (Press 'q' in the viewer to quit)")

for target_x, target_y in test_targets:
    print(f"Testing Target at: X={target_x}, Y={target_y}")
    
    # Reset environment to start fresh
    obs, _ = env.reset()
    
    # --- THE HACK: Manually set the target position ---
    # In Reacher-v4, qpos[2] and qpos[3] are the target's X and Y coordinates.
    # We access 'unwrapped' to touch the raw MuJoCo data.
    qpos = env.unwrapped.data.qpos.copy()
    qpos[2] = target_x 
    qpos[3] = target_y 
    
    # We must also set the velocity of the target to 0 so it stays still
    qvel = env.unwrapped.data.qvel.copy()
    qvel[2] = 0
    qvel[3] = 0
    
    # Apply the changes to the physics engine
    env.unwrapped.set_state(qpos, qvel)
    # --------------------------------------------------

    # Run the simulation for 100 steps (or until it reaches it)
    for _ in range(100):
        # Render the current state (updates the window)
        env.render()
        
        # Predict the action using your trained brain
        action, _ = model.predict(obs, deterministic=True)
        
        # Take the step
        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated or truncated:
            break

print("Test complete.")
env.close()