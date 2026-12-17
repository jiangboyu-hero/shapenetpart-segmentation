"""Geometry, auxiliary pose heads, and upright classifier. Row-vector convention."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from dod.dela import DeLA
from dod.geometry import gather

SIGNS = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))


def frames(x):
    """Right-handed PCA axes, ordered largest, smallest, then intermediate."""
    p = x - x.mean(1, keepdim=True)
    vals, v = np.linalg.eigh((p.mT @ p).cpu().numpy().astype(np.float64))
    v = v[:, :, [2, 0, 1]].copy()
    v[:, :, 2] *= np.sign(np.linalg.det(v))[:, None]
    return torch.tensor(v, device=x.device, dtype=x.dtype)


def channels(x):
    # Radial direction, in intrinsic coordinates. No dataset normals.
    return torch.cat([x, F.normalize(x, dim=-1)], -1)


class Joint(DeLA):
    """Adapt D42 to intrinsic coordinates, predicting orientation and canonical points."""

    def __init__(self):
        super().__init__()
        self.pose = nn.Sequential(
            nn.Linear(320, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Linear(192, 9),
        )
        self.coord = nn.Linear(320, 3)
        self.classifier[0].register_forward_hook(self.capture)

    def capture(self, module, args, out):
        self.f = out

    def forward(self, p, c):
        z = super().forward(channels(p), c, masked=not self.training)
        f = self.f.view(len(c), 1024, 320)
        self.f = None
        a = self.pose(f.mean(1)).view(-1, 3, 3).float()
        return z, a, self.coord(f).float()


def vecmat(w):
    a, b, c = w.unbind(-1)
    z = torch.zeros_like(a)
    return torch.stack([z, -c, b, c, z, -a, -b, a, z], -1).reshape(-1, 3, 3)


def axisrotation(w):
    a = w.norm(dim=1)[:, None, None]
    k = vecmat(F.normalize(w, dim=1))
    return torch.eye(3, device=w.device) + k * a.sin() + (k @ k) * (1 - a.cos())


def random_rotation(n, seed, device="cpu"):
    """Uniform SO(3) via normalized Gaussian quaternions, in x,y,z,w order."""
    q = np.random.default_rng(seed).standard_normal((n, 4))
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    r = np.stack(
        [
            1 - 2 * y * y - 2 * z * z,
            2 * x * y - 2 * w * z,
            2 * x * z + 2 * w * y,
            2 * x * y + 2 * w * z,
            1 - 2 * x * x - 2 * z * z,
            2 * y * z - 2 * w * x,
            2 * x * z - 2 * w * y,
            2 * y * z + 2 * w * x,
            1 - 2 * x * x - 2 * y * y,
        ],
        1,
    ).reshape(n, 3, 3)
    assert np.allclose(r @ r.transpose(0, 2, 1), np.eye(3)) and np.allclose(
        np.linalg.det(r), 1
    )
    return torch.from_numpy(r.astype("float32")).to(device)


def projector(a):
    """Project a matrix onto SO(3), correcting improper rotations."""
    u, s, v = np.linalg.svd(a.double().cpu().numpy())
    u[:, :, -1] *= np.sign(np.linalg.det(u @ v))[:, None]
    return torch.as_tensor(u @ v, dtype=a.dtype, device=a.device)


def fitnorm(p, k=20):
    """Approximate the least-variance local axis using the adjugate of 20-NN covariance."""
    p = p.contiguous()
    sq = p.square().sum(2, keepdim=True)
    idx = (
        torch.baddbmm(sq + sq.mT, p, p.mT, alpha=-2)
        .topk(k, largest=False, sorted=False)
        .indices
    )
    q = gather(p, idx)
    q = q - q.mean(2, keepdim=True)
    a, b, c = (q.transpose(2, 3) @ q).unbind(-2)
    cof = torch.stack(
        (torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)),
        2,
    )
    v = cof.gather(
        2, cof.square().sum(-1).argmax(2)[:, :, None, None].expand(-1, -1, 1, 3)
    ).squeeze(2)
    v = F.normalize(v, dim=-1, eps=1e-13)
    v = F.normalize((cof @ v.unsqueeze(-1)).squeeze(-1), dim=-1, eps=1e-13)
    return torch.where(((v * p).sum(2, keepdim=True) < 0), -v, v)


class Upright(nn.Module):
    """Score alignment and regress a small correction from XYZ-derived features."""

    def __init__(self):
        super().__init__()

        def layer(a, b):
            return nn.Sequential(
                nn.Linear(a, b, bias=False), nn.BatchNorm1d(b), nn.SiLU()
            )

        self.points = nn.Sequential(layer(12, 64), layer(64, 96), layer(96, 160))
        self.pred = nn.Sequential(
            layer(336, 256), nn.Dropout(0.15), layer(256, 128), nn.Linear(128, 4)
        )
        self.register_buffer("cls", torch.eye(16))

    def forward(self, x, n, c):
        q = torch.cat([x, n, n.abs(), n * n.roll(1, dims=2)], -1)
        h = self.points(q.flatten(0, 1)).view(len(c), -1, 160)
        r = self.pred(torch.cat([h.mean(1), h.amax(1), self.cls[c]], 1)).float()
        return r[:, 0], r[:, 1:]
