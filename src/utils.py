# src/utils.py
import torch
import torch.quantization
from typing import Tuple

def quantize_model_dynamic(model: torch.nn.Module) -> torch.nn.Module:
    """
    Applies dynamic quantization to the policy network of an SB3 model.
    """
    model.eval()  # Set the model to evaluation mode
    quantized_model = torch.quantization.quantize_dynamic(
        model, 
        {torch.nn.Linear, torch.nn.Conv2d}, 
        dtype=torch.qint8
    )
    return quantized_model

def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """
    Counts the total and trainable parameters of a PyTorch model.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params