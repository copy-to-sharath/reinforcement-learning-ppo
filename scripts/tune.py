import gymnasium as gym
import torch
import optuna
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from typing import Any, Dict, Optional

# Assuming necessary imports for DINOv3SegEnv and Config
from src.environment import DINOv3SegEnv
from configs.config import Config

def objective(trial: optuna.Trial) -> float:
    """Optuna objective function for PPO hyperparameter tuning."""
    
    # Define the hyperparameter search space
    hyperparams = {
        "learning_rate": trial.suggest_loguniform("learning_rate", 1e-5, 1e-3),
        "gamma": trial.suggest_uniform("gamma", 0.9, 0.999),
        "n_steps": trial.suggest_categorical("n_steps", [2048, 4096, 8192]),
        "clip_range": trial.suggest_uniform("clip_range", 0.1, 0.4),
        "ent_coef": trial.suggest_loguniform("ent_coef", 1e-8, 1e-2),
        "gae_lambda": trial.suggest_uniform("gae_lambda", 0.9, 0.99),
        "n_epochs": trial.suggest_categorical("n_epochs", [5, 10, 20]),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256])
    }
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create environments
    vec_train_env = make_vec_env(
        DINOv3SegEnv,
        n_envs=Config.NUM_TRAIN_ENVS,
        vec_env_cls=gym.vector.AsyncVectorEnv,
        env_kwargs={'coco_annotation_file': Config.TRAIN_ANNOTATION_FILE, 'image_dir': Config.TRAIN_IMAGE_DIR, 'device': device}
    )
    vec_eval_env = make_vec_env(
        DINOv3SegEnv,
        n_envs=1,
        env_kwargs={'coco_annotation_file': Config.EVAL_ANNOTATION_FILE, 'image_dir': Config.EVAL_IMAGE_DIR, 'device': device}
    )

    # Callback to evaluate and prune unpromising trials
    eval_callback = EvalCallback(
        vec_eval_env,
        n_eval_episodes=Config.N_EVAL_EPISODES,
        eval_freq=Config.EVAL_FREQ,
        log_path=os.path.join(Config.LOG_DIR, f"optuna_trials/{trial.number}"),
        deterministic=True,
        callback_on_eval=lambda local_vars, global_vars: trial.report(local_vars['mean_reward'], global_vars['n_calls']),
        callback_after_eval=lambda local_vars, global_vars: trial.should_prune(local_vars['mean_reward'])
    )

    try:
        model = PPO("MultiInputPolicy", vec_train_env, **hyperparams, verbose=0, device=device)
        model.learn(total_timesteps=Config.TUNE_TIMESTEPS, callback=eval_callback)
        mean_reward = model.evaluate_policy(vec_eval_env, n_eval_episodes=Config.N_EVAL_EPISODES, deterministic=True)[0]
    except Exception as e:
        print(f"Trial {trial.number} failed with error: {e}")
        return float('nan')

    return mean_reward

def run_tuning() -> None:
    """Main function to run the Optuna study."""
    sampler = TPESampler(seed=42)
    pruner = MedianPruner(n_startup_trials=Config.N_STARTUP_TRIALS, n_warmup_steps=Config.EVAL_FREQ)

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner
    )

    print("Starting hyperparameter tuning...")
    study.optimize(objective, n_trials=Config.NUM_TUNE_TRIALS, show_progress_bar=True)
    
    print("\n\n--- Hyperparameter Tuning Complete ---")
    print("Best hyperparameters found:")
    print(study.best_trial.params)

if __name__ == "__main__":
    run_tuning()