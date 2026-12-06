"""Load both the original course checkpoints and compact inference weights."""
import numpy as np
import torch
from numpy._core.multiarray import _reconstruct

from model import build_model


def load_checkpoint(path):
    # Original training checkpoints store NumPy's MT19937 state (a uint32 array).
    numpy_rng_types = [_reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    with torch.serialization.safe_globals(numpy_rng_types):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_for_inference(path, device):
    state = load_checkpoint(path)
    config = state["config"]
    model = build_model(config["normals"], config["variant"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), config, state["epoch"] + 1
