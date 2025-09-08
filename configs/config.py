# configs/config.py
import os
from typing import Dict, Any

class Config:
    """Central configuration for the project."""

    # --- Paths ---
    PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR: str = os.path.join(PROJECT_ROOT, "data")
    MODEL_DIR: str = os.path.join(PROJECT_ROOT, "models")
    LOG_DIR: str = os.path.join(PROJECT_ROOT, "logs")

    # Ensure directories exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # Dataset paths (place your files in these directories)
    TRAIN_ANNOTATION_FILE: str = os.path.join(DATA_DIR, "train_annotations.json")
    TRAIN_IMAGE_DIR: str = os.path.join(DATA_DIR, "train_images")
    EVAL_ANNOTATION_FILE: str = os.path.join(DATA_DIR, "eval_annotations.json")
    EVAL_IMAGE_DIR: str = os.path.join(DATA_DIR, "eval_images")

    # --- Training Parameters ---
    TOTAL_TIMESTEPS: int = 1000000
    NUM_TRAIN_ENVS: int = 4
    
    # --- Evaluation & Callbacks ---
    CHECKPOINT_FREQ: int = 20000
    EVAL_FREQ: int = 5000
    N_EVAL_EPISODES: int = 10
    REWARD_THRESHOLD: float = 0.95 # Threshold for early stopping

    # --- Hyperparameter Tuning ---
    NUM_TUNE_TRIALS: int = 50
    N_STARTUP_TRIALS: int = 5
    TUNE_TIMESTEPS: int = 10000

    # --- Model Configuration ---
    DINO_MODEL_NAME: str = 'facebook/dinov3-vitb16'
    
    # --- Comparison Script ---
    N_COMPARISON_EPISODES: int = 20

    # --- PPO Hyperparameters ---
    DEFAULT_PPO_PARAMS: Dict[str, Any] = {
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "gae_lambda": 0.95,
        "verbose": 1
    }