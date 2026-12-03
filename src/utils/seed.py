import random
import numpy as np
import torch


# Seed Python, NumPy, and PyTorch for reproducibility. deterministic=True forces
# cuDNN into deterministic mode (slightly slower, but identical outputs across runs).
def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
