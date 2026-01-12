
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecVideoRecorder

# 1. Create the Environment
# "Reacher-v4" is a double pendulum arm reaching for a target
env_id = "Reacher-v4" 
env = gym.make(env_id, render_mode="rgb_array")

# 2. Train the PPO Agent
# We wrap the env in a DummyVecEnv as PPO expects a vectorized environment
vec_env = DummyVecEnv([lambda: env])

model = PPO("MlpPolicy", vec_env, verbose=1)

print("Training PPO agent...")
model.learn(total_timesteps=1000000) # Increase this for better accuracy
print("Training complete.")

model.save("ppo_reacher_agent")
print("Model saved as ppo_reacher_agent.zip")

# 3. Record the Working Agent (GIF/Video creation)
print("Recording video...")

# We create a new environment specifically for recording
video_folder = "./logs/videos/"
video_length = 500  # How many steps to record

# Wrap the environment to record video
# This will save a video file (mp4) which is easily converted to gif
env = gym.make(env_id, render_mode="rgb_array")
env = gym.wrappers.RecordVideo(
    env, 
    video_folder=video_folder,
    name_prefix="ppo-reacher-agent",
    episode_trigger=lambda x: x == 0 # Record the first episode
)

obs, _ = env.reset()
for _ in range(video_length):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, _ = env.reset()

env.close()
print(f"Video saved to {video_folder}")