# scripts/compare.py
import os
import time
import torch
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from typing import Dict, Any

from src.environment import DINOv3SegEnv
from configs.config import Config
from src.models import QuantizationAwarePolicy
from src.utils import get_model_size

def evaluate_model(model: PPO, env: gym.Env, num_episodes: int) -> tuple[float, float]:
    """
    Evaluates a model's performance over a number of episodes.
    Returns average IoU and average inference time per step.
    """
    total_iou = 0.0
    total_latency = 0.0
    
    # A more robust way to handle multi-env evaluation
    num_eval_steps = 0
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            start_time = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            end_time = time.perf_counter()
            
            total_latency += (end_time - start_time)
            
            obs, _, done, _, info = env.step(action)
            info = info[0] # Get info from the first environment
            
            total_iou += info.get('iou', 0.0)
            num_eval_steps += 1
            
            if done:
                break
    
    avg_iou = total_iou / num_eval_steps if num_eval_steps > 0 else 0
    avg_latency_per_step = total_latency / num_eval_steps if num_eval_steps > 0 else 0

    return avg_iou, avg_latency_per_step

def get_model_size(model_path: str) -> float:
    """Returns the size of the model file in MB."""
    return os.path.getsize(model_path) / (1024 * 1024)

def run_comparison() -> None:
    """Loads and compares the original and quantized models."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    original_model_path = os.path.join(Config.MODEL_DIR, "final_ppo_model.zip")
    quantized_model_path = os.path.join(Config.MODEL_DIR, "quantized_ppo_model.zip")

    if not os.path.exists(original_model_path) or not os.path.exists(quantized_model_path):
        print("Please train both the original and quantized models first by running train.py.")
        return

    eval_env = DummyVecEnv([lambda: DINOv3SegEnv(coco_annotation_file=Config.EVAL_ANNOTATION_FILE, image_dir=Config.EVAL_IMAGE_DIR, device=device)])

    print("Loading and evaluating the original (FP32) model...")
    original_model = PPO.load(original_model_path, env=eval_env, device=device)
    original_iou, original_latency = evaluate_model(original_model, eval_env, Config.N_COMPARISON_EPISODES)
    original_size = get_model_size(original_model_path)

    print("\nLoading and evaluating the quantized (INT8) model...")
    quantized_model = PPO.load(quantized_model_path, env=eval_env, device=device, custom_objects={'policy_class': QuantizationAwarePolicy})
    quantized_iou, quantized_latency = evaluate_model(quantized_model, eval_env, Config.N_COMPARISON_EPISODES)
    quantized_size = get_model_size(quantized_model_path)

    print("\n" + "="*50)
    print("⭐ Model Performance Comparison ⭐")
    print("="*50)
    
    print(f"Metrics over {Config.N_COMPARISON_EPISODES} episodes:")
    print("-" * 30)
    
    print(f"| {'Metric':<25} | {'Original (FP32)':<20} | {'Quantized (INT8)':<20} |")
    print("-" * 70)
    
    print(f"| {'Avg. IoU (Final)':<25} | {original_iou:.4f}{' ':15} | {quantized_iou:.4f}{' ':15} |")
    print(f"| {'Inference Latency (ms/step)':<25} | {original_latency * 1000:.2f}{' ':15} | {quantized_latency * 1000:.2f}{' ':15} |")
    print(f"| {'Model Size (MB)':<25} | {original_size:.2f}{' ':15} | {quantized_size:.2f}{' ':15} |")
    print("-" * 70)
    
    iou_diff = original_iou - quantized_iou
    latency_reduction = (original_latency - quantized_latency) / original_latency * 100
    size_reduction = (original_size - quantized_size) / original_size * 100
    
    print("\nSummary:")
    print(f"- The quantized model shows an IoU difference of **{iou_diff:.4f}** compared to the original.")
    print(f"- The quantized model is **{latency_reduction:.2f}%** faster in inference.")
    print(f"- The quantized model is **{size_reduction:.2f}%** smaller.")
    print("="*50)
    
    eval_env.close()

if __name__ == "__main__":
    run_comparison()