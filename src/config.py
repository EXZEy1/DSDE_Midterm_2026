"""Configuration and reproducibility settings."""

import os
import random
import numpy as np
import torch


class CFG:
    seed = 42
    is_kaggle = os.path.exists("/kaggle/input")
    data_dir = "/kaggle/input" if is_kaggle else "."
    output_dir = "/kaggle/working" if is_kaggle else "."

    models = [
        {
            "name": "clicknext/phayathaibert",
            "lr": 2e-5,
            "epochs": 5,
            "micro_batch": 16,
            "max_length": 128,
        },
        {
            "name": "xlm-roberta-large",
            "lr": 1.5e-5,
            "epochs": 5,
            "micro_batch": 12,
            "max_length": 128,
        },
    ]

    head_lr_multiplier = 5
    weight_decay = 0.01
    warmup_ratio = 0.1
    accum_steps = 4
    max_grad_norm = 1.0

    neg_ratio = 1.0
    val_size = 0.1
    min_class_oversample = 500

    focal_gamma = 2.0
    max_pos_weight = 50.0

    dropout = 0.1
    multisample_dropout_n = 5

    threshold_range = np.arange(0.10, 0.76, 0.025)
    threshold_min = 0.35
    threshold_max = 0.75

    num_workers = 4


def set_seed(seed):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
