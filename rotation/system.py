"""Frozen two-branch inference. Model inputs never include pose metadata or part labels."""

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dod.inference import Predictor
from .network import Joint, Upright, SIGNS, fitnorm, frames, projector, axisrotation

ROOT = Path(__file__).resolve().parent


def load_member(folder, name, lock):
    path = folder / (name + ".pt")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != lock[name]:
            raise ValueError(f"Unexpected weights: {name}")
    return torch.load(path, map_location="cpu", weights_only=True)


class System(nn.Module):
    """Use the exact weights and validation-selected fusion in results/locked.json."""

    def __init__(self, weights=None):
        super().__init__()
        self.lock = json.loads((ROOT / "results/locked.json").read_text())
        self.register_buffer("signs", torch.tensor(SIGNS, dtype=torch.float))
        self.dod = Predictor()
        if weights is None:
            joint = load_member(ROOT / "weights", "joint", self.lock)
            align = load_member(ROOT / "weights", "align", self.lock)
        else:
            # Explicit local retraining run. Preserve the published inference policy.
            joint = torch.load(
                weights / "joint.pt", map_location="cpu", weights_only=True
            )
            align = torch.load(
                weights / "align.pt", map_location="cpu", weights_only=True
            )
            self.lock = {k: self.lock[k] for k in ("gate", "recipe")}
            self.lock["epoch"] = joint["epoch"]
            print("Using local training output", weights, "epoch", joint["epoch"])
        if joint["epoch"] != self.lock["epoch"]:
            raise ValueError("Checkpoint epoch mismatch")
        self.j = Joint()
        self.j.load_state_dict(joint["model"])
        self.g = Upright()
        self.g.load_state_dict(align)
        self.eval()

    @property
    def dd(self):
        return self.dod.members[0], self.dod.members[2]

    @property
    def o(self):
        return self.dod.members[1]

    def orig(self, p, n, c):
        x = torch.cat((p, n), -1).transpose(1, 2).contiguous()
        z = [
            self.dd[0](x.mT.contiguous(), c).mT.contiguous(),
            self.o(x, c),
            self.dd[1](x.mT.contiguous(), c).mT.contiguous(),
        ]
        prob = torch.logsumexp(torch.stack([a.log_softmax(1) for a in z]), 0) - np.log(
            3.0
        )
        return prob.argmax(1), prob.exp().mT

    def dual(self, p, n, c):
        x = torch.cat([p, n], -1)
        q, r = [m(x, c).softmax(-1) for m in self.dd]
        return (q + r) * 0.5

    def invariant(self, p, c, fr):
        """Evaluate the four proper sign choices of a single PCA frame."""
        b = len(p)
        a = (fr[:, None] * self.signs[None, :, None, :]).reshape(-1, 3, 3)
        pts = (p[:, None] @ a.view(b, 4, 3, 3)).flatten(0, 1)
        z, r, w = self.j(pts, c.repeat_interleave(4))
        prob = z.softmax(-1).view(b, 4, 1024, 50)
        m = (a @ r).view(b, 4, 3, 3).mean(1)
        t = w.view(b, 4, 1024, 3).mean(1)
        cross = p.mT @ (t - t.mean(1, keepdim=True))
        cross = cross / cross.square().sum((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
        return prob.mean(1), m, cross, prob[:, 0]

    def robust(self, p, c, ablate=False):
        """The robust branch has no access to supplied normals."""
        n = fitnorm(p)
        rawgate, _ = self.g(p, n, c)
        inv, pose, cross, one = self.invariant(p, c, frames(p))
        # Vary covariance support without looking at any parts or other shapes.
        estimates = [inv]
        mats = [pose]
        coords = [cross]
        for sub in (p[:, ::2], p[:, 1::2]):
            h, a, b, _ = self.invariant(p, c, frames(sub))
            estimates.append(h)
            mats.append(a)
            coords.append(b)
        mean = sum(estimates) / len(estimates)
        mat = sum(mats) / len(mats)
        align = projector(mat + sum(coords) / len(coords) * 1.5)
        p0 = p @ align
        n0 = n @ align
        za = self.dual(p0, torch.zeros_like(p), c)
        _, w = self.g(p0, n0, c)
        corr = axisrotation(w.clamp(-0.35, 0.35))
        p1 = p0 @ corr

        zb = self.dual(p1, torch.zeros_like(p), c)

        # Use the mean of predictions before and after pose correction.
        mixed = mean * 0.6 + 0.5 * (za + zb) * 0.4
        opts = {"xyz40": mixed}
        if ablate:
            zn = self.dual(p1, n0 @ corr, c)
            opts.update(
                single_frame=one,
                inv4=inv,
                inv12=mean,
                restore=za,
                pose_mean=(za + zb + zn) / 3,
            )
        cosine = (align.diagonal(dim1=1, dim2=2).sum(1) - 1) * 0.5
        gate = rawgate + 6 * ((cosine - 0.70) / 0.24).clamp(0.0, 1.0)
        return opts, gate

    @torch.inference_mode()
    def forward(self, x, c, ablate=False):
        """x is [B,3 or 6,1024], c is [B]. Return point labels, plus diagnostics on request."""
        if (
            x.ndim != 3
            or x.shape[1] not in (3, 6)
            or x.shape[2] != 1024
            or c.shape != (len(x),)
        ):
            raise ValueError("Expected [B,3 or 6,1024] and [B]")
        if (
            not len(x)
            or c.dtype != torch.long
            or c.min() < 0
            or c.max() >= 16
            or not x.isfinite().all()
        ):
            raise ValueError("Non-finite input, empty batch or invalid category")
        p = x[:, :3].mT.contiguous()
        n = x[:, 3:].mT.contiguous() if x.shape[1] == 6 else torch.zeros_like(p)
        original, prob = self.orig(p, n, c)
        opts, g = self.robust(p, c, ablate)
        views = voting(self, p, n, c, prob, ablate)
        view, cut, soft = self.lock["gate"]
        mixed = blend(g, views[view], opts[self.lock["recipe"]], cut, soft)
        labels = mixed.argmax(-1)
        if not ablate:
            return labels
        out = {k: v.argmax(-1) for k, v in {**opts, **views}.items()}
        out.update(
            DOD=original,
            automatic=labels,
            hard_original=torch.where((g < cut)[:, None], out["xyz40"], original),
        )
        return out, g


def voting(sysm, p, n, k, original, ablate):
    # Same TTA recipe for every shape (no per-object fitting).
    votes = [original]
    for i, (scale, reflect) in enumerate(
        ((0.93, 1.0), (1.07, 1.0), (1.0, -1.0), (0.97, -1.0), (1.03, 1.0))
    ):
        if not ablate and i in (2, 3):
            # The four-view policy uses the original and transformed views 1,2,5.
            votes.append(None)
            continue
        ix = torch.arange(1024, device=p.device)
        ix = (ix * ([137, 379, 547, 255, 635][i]) + [653, 193, 357, 915, 501][i]) % 1024
        flip = p.new_tensor([1.0, 1.0, reflect])
        _, prob = sysm.orig(p[:, ix] * scale * flip, n[:, ix] * flip, k)
        votes.append(prob[:, ix.argsort()])
    views = {"same": (votes[0] + votes[1] + votes[2] + votes[5]) * 0.25}
    if ablate:
        views["mirror"] = sum(votes) / len(votes)
    return views


def blend(gate, prob, robust, cut, soft):
    if soft == 0:
        w = (gate < cut).float()
    else:
        w = ((cut + soft - gate) / (2 * soft)).clamp(0, 1)
    return torch.lerp(prob, robust, w[:, None, None])
