import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import os
from typing import Any

# Assuming necessary imports
from src.environment import DINOv3SegEnv
from configs.config import Config

def run_inference(model_path: str) -> None:
    """Runs inference on a trained PPO model."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create a single environment for inference
    eval_env = DummyVecEnv([lambda: DINOv3SegEnv(coco_annotation_file=Config.EVAL_ANNOTATION_FILE, image_dir=Config.EVAL_IMAGE_DIR, device=device)])

    # Load the trained model
    print(f"Loading model from {model_path}...")
    model = PPO.load(model_path, env=eval_env)

    print("Starting inference...")
    obs, info = eval_env.reset()
    
    num_episodes = 5
    for i in range(num_episodes):
        done = False
        episode_reward = 0.0
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = eval_env.step(action)
            
            episode_reward += float(rewards[0])
            done = bool(dones[0])

        current_info: Dict[str, Any] = infos[0]
        print(f"Episode {i+1} finished. Final IoU: {current_info.get('iou', 0.0):.4f}, Total Reward: {episode_reward:.2f}")
        obs, info = eval_env.reset()

    eval_env.close()
    print("Inference finished.")

if __name__ == "__main__":
    # Ensure a trained model exists at this path
    model_to_load = os.path.join(Config.MODEL_DIR, "final_ppo_model.zip")
    if not os.path.exists(model_to_load):
        print("Trained model not found. Please run scripts/train.py first.")
    else:
        run_inference(model_to_load)