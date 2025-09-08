# src/callbacks.py
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Image
from typing import Dict, Any

class TensorboardLoggerCallback(BaseCallback):
    """
    A custom callback for logging additional metrics to TensorBoard, including
    images and gradients.
    """
    def __init__(self, log_image_freq: int = 5000, log_grad_freq: int = 1000, verbose: int = 0):
        super().__init__(verbose)
        self.log_image_freq = log_image_freq
        self.log_grad_freq = log_grad_freq
        
    def _on_step(self) -> bool:
        """Called after each step."""
        if self.locals["dones"][0]:
            infos = self.locals["infos"][0]
            if infos.get("is_success"):
                self.logger.record("info/final_iou", infos.get("iou", 0.0))
                self.logger.record("info/final_area_error", infos.get("area_error", 0.0))
                self.logger.record("info/final_centroid_displacement", infos.get("centroid_displacement", 0.0))
        
        # Log a rendered image of the environment state
        if self.num_timesteps % self.log_image_freq == 0:
            rendered_image = self.training_env.render(mode='rgb_array')
            if rendered_image is not None:
                self.logger.record("environment/state_image", Image(rendered_image, "HWC"), exclude=("stdout", "log", "json", "csv"))

        return True

    def _on_rollout_end(self) -> None:
        """Called after a new rollout is collected, before the policy update."""
        if self.num_timesteps % self.log_grad_freq == 0:
            self._log_gradients()

    def _log_gradients(self):
        """Logs the gradients of the policy network parameters."""
        if self.model.policy.training and self.model.policy.parameters() is not None:
            for name, param in self.model.policy.named_parameters():
                if param.grad is not None:
                    # Log the histogram of gradients and their norm
                    self.logger.record(f"gradients/norm/{name}", torch.norm(param.grad).item(), exclude=("stdout", "log", "json", "csv"))
                    self.logger.record(f"gradients/hist/{name}", param.grad.data.cpu().numpy(), exclude=("stdout", "log", "json", "csv"))
                    
        # Force a dump to see the gradients right away
        self.logger.dump(self.num_timesteps)