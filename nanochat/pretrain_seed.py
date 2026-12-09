"""Optional from-scratch initialization seed; the original seed-42 path is untouched."""

import torch


def apply_initialization_seed(seed, device_type):
    if not 0 <= seed < 2**63:
        raise ValueError("Initialization seed must be a nonnegative signed 64-bit integer")
    if seed == 42:
        return False  # compute_init already applied the original seed
    torch.manual_seed(seed)
    if device_type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return True
