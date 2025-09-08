# src/models.py
import torch
import torch.nn as nn
import torch.quantization
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy
from transformers import Dinov3Model
from typing import Dict, Any

class DINOv3FeaturesExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor for DINOv3 features.
    """
    def __init__(self, observation_space: spaces.Dict, dino_model_name: str, device: str):
        super().__init__(observation_space, features_dim=256)
        self.device = torch.device(device)
        
        # Load the DINOv3 backbone and freeze its weights
        self.dino_backbone = Dinov3Model.from_pretrained(dino_model_name).to(self.device)
        for param in self.dino_backbone.parameters():
            param.requires_grad = False
        self.dino_backbone.eval()
        
        self.dino_features_dim = self.dino_backbone.config.hidden_size
        num_patches = observation_space['dino_features'].shape[0]
        
        # Define the layers for the feature extractor
        self.flatten = nn.Flatten()
        self.dino_adapter = nn.Sequential(
            nn.Linear(num_patches * self.dino_features_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        self.mask_adapter = nn.Sequential(
            nn.Flatten(),
            nn.Linear(224*224, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        self.combined_adapter = nn.Sequential(
            nn.Linear(512, self._features_dim),
            nn.ReLU()
        )

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        dino_features_tensor = observations['dino_features']
        mask_tensor = observations['current_mask'].float()
        
        dino_flat = self.flatten(dino_features_tensor)
        mask_flat = self.flatten(mask_tensor)
        
        dino_out = self.dino_adapter(dino_flat)
        mask_out = self.mask_adapter(mask_flat)
        
        combined_features = torch.cat([dino_out, mask_out], dim=1)
        return self.combined_adapter(combined_features)

class QuantizationAwarePolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q_aware_prepare()
        
    def q_aware_prepare(self):
        """Prepares the model for Quantization-Aware Training."""
        # We need to fuse the modules for better quantization results
        torch.quantization.fuse_modules(
            self.features_extractor.dino_adapter, 
            ['0', '1'], inplace=True
        )
        torch.quantization.fuse_modules(
            self.features_extractor.mask_adapter, 
            ['1', '2'], inplace=True
        )
        torch.quantization.fuse_modules(
            self.features_extractor.combined_adapter, 
            ['0', '1'], inplace=True
        )
        
        # Prepare the model for QAT with default quantization configuration
        # This will insert fake quantization modules
        self.q_aware_model = torch.quantization.QuantStub()
        self.dequant_aware_model = torch.quantization.DeQuantStub()
        torch.quantization.prepare_qat(self, inplace=True)
        self.train()

    def forward(self, obs, deterministic=False):
        """This forward pass uses the fake quantization stubs."""
        features = self.q_aware_model(self.features_extractor(obs))
        
        latent_pi, latent_vf = self.mlp_extractor(features)
        
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        values = self.value_net(latent_vf)
        
        return self.dequant_aware_model(actions), self.dequant_aware_model(values)