import gymnasium as gym
import pygame
import numpy as np
from stable_baselines3 import PPO
import os
from gymnasium.envs.mujoco.reacher_v4 import ReacherEnv
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.utils import EzPickle
# --- TUNING PARAMETERS ---
MODEL_PATH = "ppo_reacher_agent"
WINDOW_SIZE = 480  # Default MuJoCo size is often 480x480
# 1. SCALE: Controls how "fast" the mouse moves across the world.
# If the target falls SHORT of your click, INCREASE this.
# If the target OVERSHOOTS your click, DECREASE this.
SCALE = 0.0009 
# -------------------------
class ButtonReacher(ReacherEnv):
    def __init__(self, xml_file, **kwargs):
        # Initialize serialization (Gym requirement)
        EzPickle.__init__(self, xml_file, **kwargs)
        
        # Initialize the Physics Engine with YOUR file
        # This bypasses the default "reacher.xml" hardcoded in the original class
        MujocoEnv.__init__(
            self,
            model_path=xml_file,  # <--- Loads your "reacher_button.xml"
            frame_skip=2,
            observation_space=None,
            default_camera_config={}
        )

# 2. Define the path to your XML
xml_file_path = os.path.join(os.path.dirname(__file__), "reacher_button.xml")

# 3. Instantiate the class DIRECTLY (Do not use gym.make)
env = ButtonReacher(xml_file=xml_file_path, render_mode="rgb_array")
# We need to increase the frame skip or the arm will feel sluggish in "human" control
env.unwrapped.frame_skip = 2 

# 2. Setup PyGame
pygame.init()
screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
pygame.display.set_caption("PPO Reacher - Click to control!")
clock = pygame.time.Clock()

# 3. Load Model
try:
    model = PPO.load(MODEL_PATH)
except:
    print("Error: Model not found. Make sure you trained and saved it!")
    exit()

# 4. State Variables
# Start with a default target (e.g., top right)
target_world_x = 0.1
target_world_y = 0.1
mouse_x, mouse_y = (WINDOW_SIZE // 2, WINDOW_SIZE // 2)

obs, _ = env.reset()

print("Control Active: Click to move target.")

running = True
while running:
    # --- EVENT LOOP ---
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        
        # ON CLICK: Update the persistent target
        if event.type == pygame.MOUSEBUTTONDOWN:
            mx, my = pygame.mouse.get_pos()
            mouse_x, mouse_y = mx, my # Save for drawing the debug dot
            
            # COORDINATE MAPPING (Visual to Physics)
            # Screen Center (240, 240) -> Physics Center (0, 0)
            # Note: In the visual rotation below, Screen X aligns with Physics Y (inverted)
            # and Screen Y aligns with Physics X. 
            
            center = WINDOW_SIZE / 2
            
            # Map Mouse Y to Physics X (and invert direction if needed)
            # Depending on rotation, one axis usually swaps. 
            # For k=3 rotation (270 deg):
            # Screen X -> Physics Y
            # Screen Y -> Physics X
            
            # Adjust these signs if directions are swapped
            target_world_x = (my - center) * SCALE 
            target_world_y = (mx - center) * SCALE 
            
            print(f"New Target: {target_world_x:.3f}, {target_world_y:.3f}")

    # --- ENFORCE TARGET POSITION ---
    # Every frame, we force the physics engine to put the target where WE want.
    # This prevents the environment from resetting it to a random spot.
    
    qpos = env.unwrapped.data.qpos.copy()
    qvel = env.unwrapped.data.qvel.copy()
    
    # Overwrite Target coords (Indices 2 and 3)
    qpos[2] = target_world_x
    qpos[3] = target_world_y
    
    # Kill target velocity so it doesn't drift
    qvel[2] = 0
    qvel[3] = 0
    
    env.unwrapped.set_state(qpos, qvel)

    # --- PPO PREDICTION ---
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    # --- HANDLING RESET ---
    # When time runs out (50 steps), Gym forces a reset.
    # We allow the reset, BUT we immediately re-apply our target in the next loop 
    # (because of the ENFORCE TARGET block above).
    if terminated or truncated:
        obs, _ = env.reset()

    # --- RENDERING ---
    frame = env.render()
    
    # Rotate frame to match standard view
    frame = np.rot90(frame, k=3) 
    frame = np.fliplr(frame)
    
    surf = pygame.surfarray.make_surface(frame)
    screen.blit(surf, (0, 0))
    
    # Draw a green crosshair where you LAST clicked (for debugging alignment)
    pygame.draw.circle(screen, (0, 255, 0), (mouse_x, mouse_y), 5)
    
    pygame.display.update()
    clock.tick(60)

env.close()
pygame.quit()