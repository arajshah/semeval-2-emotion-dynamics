"""Seed Python, NumPy, and Torch, including all available CUDA devices.
CUDA seeding is conditional on CUDA availability.
"""
from __future__ import annotations

"""Seed helpers for reproducible runs.
Sets the Python, NumPy, and Torch random seeds together
so repeated runs see the same data order and model init."""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    Set Python, NumPy, and Torch RNG seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
