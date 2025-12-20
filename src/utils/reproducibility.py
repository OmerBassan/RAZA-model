"""
Utilities for reproducibility in ML experiments.
"""
import random
import os
import numpy as np
import torch


def set_seed(seed: int = 42):
    """
    Set random seeds for Python, NumPy, and PyTorch to ensure reproducibility.
    
    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
