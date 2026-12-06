"""Load both the original course checkpoints and compact inference weights."""
from pathlib import Path
import numpy as np
import torch
from numpy._core.multiarray import _reconstruct

from model import build_model, ProbabilityEnsemble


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


def load_predictor(paths, device):
    if len({Path(path).resolve() for path in paths}) != len(paths):
        raise ValueError("Each ensemble checkpoint must be distinct")
    models, members = [], []
    reference = None
    for path in paths:
        model, config, epoch = load_for_inference(path, device)
        if reference is None:
            reference = config
        elif any(config[key] != reference[key] for key in ("normals", "variant", "points")):
            raise ValueError("Ensemble members must use the same inputs, variant and point count")
        models.append(model)
        members.append(dict(checkpoint=str(path), seed=config["seed"], selected_epoch=epoch))
    predictor = models[0] if len(models) == 1 else ProbabilityEnsemble(models).eval()
    return predictor, reference, members
