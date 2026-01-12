import gymnasium as gym
from stable_baselines3 import PPO

# 1. Load the model you want to test
model_path = "./logs/models/ppo_reacher_eps_0.01"  # Change to 0.01 or 0.8
model = PPO.load(model_path)

# 2. Create the environment for recording
env_id = "Reacher-v4"
video_folder = "./logs/test_videos/"
env = gym.make(env_id, render_mode="rgb_array")

# Wrap for recording
env = gym.wrappers.RecordVideo(
    env, 
    video_folder=video_folder,
    name_prefix="test_run_0.01",
    episode_trigger=lambda x: True # Record every episode
)

# 3. Run with different seeds to test different target points
test_seeds = [5] # Test 3 different scenarios

for seed in test_seeds:
    obs, _ = env.reset(seed=seed)
    done = False
    truncated = False
    
    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, _ = env.step(action)

env.close()
print("Videos generated.")