# scripts/train.py
import os
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from configs.config import Config
from src.environment import DINOv3SegEnv
from src.models import QuantizationAwarePolicy
from src.callbacks import TensorboardLoggerCallback
from typing import Dict, Any

def train_model(params: Dict[str, Any], resume_path: str = None) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Define log and model paths
    log_dir = os.path.join(Config.LOG_DIR, "tensorboard_logs")
    os.makedirs(log_dir, exist_ok=True)
    
    # Create training environment
    vec_train_env = make_vec_env(
        DINOv3SegEnv,
        n_envs=Config.NUM_TRAIN_ENVS,
        vec_env_cls=gym.vector.AsyncVectorEnv,
        env_kwargs={'coco_annotation_file': Config.TRAIN_ANNOTATION_FILE, 'image_dir': Config.TRAIN_IMAGE_DIR, 'device': device}
    )

    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=Config.CHECKPOINT_FREQ, 
        save_path=os.path.join(Config.MODEL_DIR, "checkpoints"),
        name_prefix="rl_model"
    )
    stop_training_callback = StopTrainingOnRewardThreshold(
        reward_threshold=Config.REWARD_THRESHOLD, verbose=1
    )
    eval_env = DummyVecEnv([lambda: DINOv3SegEnv(
        coco_annotation_file=Config.EVAL_ANNOTATION_FILE, image_dir=Config.EVAL_IMAGE_DIR, device=device
    )])
    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=os.path.join(Config.MODEL_DIR, "best_model"),
        log_path=os.path.join(Config.LOG_DIR, "final_training"),
        eval_freq=Config.EVAL_FREQ,
        deterministic=True,
        callback_on_new_best=stop_training_callback
    )
    custom_logger_callback = TensorboardLoggerCallback()

    if resume_path and os.path.exists(resume_path):
        print(f"Resuming training from {resume_path}")
        model = PPO.load(resume_path, env=vec_train_env, device=device, custom_objects={'verbose': 1})
    else:
        print("Starting QAT training from scratch.")
        model = PPO(
            QuantizationAwarePolicy,
            vec_train_env,
            **params,
            device=device,
            tensorboard_log=log_dir
        )

    print("Starting final training...")
    model.learn(
        total_timesteps=Config.TOTAL_TIMESTEPS,
        callback=[checkpoint_callback, eval_callback, custom_logger_callback],
        tb_log_name="quantization_aware_run"
    )
    
    # Save both models
    print("Saving the original full-precision model...")
    model.save(os.path.join(Config.MODEL_DIR, "final_ppo_model"))

    print("Converting and saving the quantized model...")
    model.policy.eval()
    quantized_policy = torch.quantization.convert(model.policy.cpu())
    
    original_policy = model.policy
    model.policy = quantized_policy
    model.save(os.path.join(Config.MODEL_DIR, "quantized_ppo_model"))
    model.policy = original_policy
    
    print("Both models saved successfully.")

if __name__ == "__main__":
    train_model(Config.DEFAULT_PPO_PARAMS)