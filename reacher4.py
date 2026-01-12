import gymnasium as gym
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

# --- CONFIGURATION ---
clipping_rates = [0.01, 0.2, 0.8] 
total_timesteps = 1000000
env_id = "Reacher-v4"

# Directories
models_dir = "./logs/models/"
log_dir = "./logs/training_logs/"
tensorboard_dir = "./logs/tensorboard/"

os.makedirs(models_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)
os.makedirs(tensorboard_dir, exist_ok=True)

TRAINING_SEED = 42 

# --- MAIN EXPERIMENT LOOP ---
for epsilon in clipping_rates:
    print(f"\n--- Training PPO with Clip Range (Epsilon) = {epsilon} ---")
    
    # 1. Setup Environment with Monitor Wrapper
    # Monitor writes a CSV file with reward/length per episode (Crucial for Learning Curves)
    run_name = f"ppo_reacher_eps_{epsilon}"
    env = gym.make(env_id, render_mode="rgb_array")
    env = Monitor(env, filename=os.path.join(log_dir, run_name))
    vec_env = DummyVecEnv([lambda: env])

    # 2. Initialize Model
    model = PPO(
        "MlpPolicy", 
        vec_env, 
        clip_range=epsilon, 
        verbose=0,
        seed=TRAINING_SEED,
        tensorboard_log=tensorboard_dir  # <--- Logs Value, Loss, Entropy to Tensorboard
    )

    # 3. Train
    # tb_log_name organizes the runs in Tensorboard
    model.learn(total_timesteps=total_timesteps, tb_log_name=run_name, progress_bar=True)
    
    # 4. Save the Model
    save_path = os.path.join(models_dir, run_name)
    model.save(save_path)
    print(f"Model saved to {save_path}.zip")
    print(f"Logs saved to {log_dir}")

    env.close()

print("\nAll training complete.")
print(f"To view Value/Loss graphs, run: tensorboard --logdir={tensorboard_dir}")