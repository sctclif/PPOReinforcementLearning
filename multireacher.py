import gymnasium as gym
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

# Create log directory
log_dir = "./logs/reacher_experiment/"
os.makedirs(log_dir, exist_ok=True)

# Define the hyperparameter values you want to test
# In PPO, "epsilon" usually refers to the clip_range (e.g., 0.1, 0.2, 0.3)
epsilon_values = [0.5, 0.7, 0.9] 
total_timesteps = 1000000  # Reduced for demonstration; keep 1M for final results

for eps in epsilon_values:
    print(f"--- Training with Clip Range (Epsilon): {eps} ---")
    
    # 1. Create and Wrap the Environment
    # The Monitor wrapper records reward data to a .monitor.csv file
    env = gym.make("Reacher-v4", render_mode="rgb_array")
    env = Monitor(env, filename=f"{log_dir}/ppo_eps_{eps}") 
    vec_env = DummyVecEnv([lambda: env])

    # 2. Initialize PPO with the specific clip_range
    model = PPO(
        "MlpPolicy", 
        vec_env, 
        verbose=0, 
        clip_range=eps,          # Varying this parameter
        learning_rate=3e-4,
        ent_coef=0.0             # You could also vary this for exploration experiments
    )

    # 3. Train
    print("learning...")
    model.learn(total_timesteps=total_timesteps)
    model.save(f"{log_dir}/model_eps_{eps}")
    
    env.close()

print("All training runs complete.")