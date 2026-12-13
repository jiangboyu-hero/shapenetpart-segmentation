"""DeLA, adapted to the 1024-point course protocol.

Based on Chen et al., https://arxiv.org/abs/2308.16532 and the ShapeNetPart
implementation in https://github.com/Matrix-ASC/DeLA/tree/0f427c36/ShapeNetPart
(Copyright 2023 Matrix-ASC, MIT, see DeLA-LICENSE.txt).

Changes: preserve the input order at level zero, use nested FPS centers at
512/192/64, adapt the coordinate scaling to unit-sphere data, and return
per-point logits with an optional known-category mask. During training add
0.25 * 0.003**progress * model.aux_loss to the unmasked smoothed CE loss.
"""
import torch
from torch import nn
from torch.nn import functional as F
from metrics import VALID_PARTS
from .dela_ops import edge_max, gather, graphs

WIDTHS = (96, 192, 320, 512)
# Training-data RMS of a relative coordinate at each scale, rounded.
OFFSET_STD = (1.0, 1.5, 2.5, 4.7)
HEAD = 320


def _bn(width, scale=1.0):
    layer = nn.BatchNorm1d(width, momentum=0.1)
    nn.init.constant_(layer.weight, scale)
    return layer


def _drop(x, rate, training):
    """One multiplier per first-axis entry, shared across the other axes."""
    if not training or rate == 0:
        return x
    keep = 1.0 - rate
    mask = x.new_empty((len(x),) + (1,) * (x.ndim - 1)).bernoulli_(keep)
    return x * mask.div_(keep)


def _mlp(width, scale):
    return nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                         nn.Linear(2 * width, width, bias=False), _bn(width, scale))


class Propagate(nn.Module):
    """Pointwise projection followed by local feature propagation."""
    def __init__(self, in_dim, out_dim, scale):
        super().__init__()
        self.project = nn.Linear(in_dim, out_dim, bias=False)
        self.norm = _bn(out_dim, scale)

    def forward(self, x, idx):
        h = edge_max(self.project(x), idx)
        return self.norm(h.flatten(0, 1)).view_as(h)


class ResidualSteps(nn.Module):
    """Four propagation layers, with channel mixing after every two."""
    def __init__(self, stage, width):
        super().__init__()
        self.initial = _mlp(width, 0.2)
        self.mix = nn.ModuleList(_mlp(width, 0.) for _ in range(2))
        self.local = nn.ModuleList(Propagate(width, width, 0.) for _ in range(4))
        self.rates = tuple((4 * stage + i) * 0.01 for i in range(4))

    def forward(self, h, idx):
        # DropPath is per object inside a stage.
        h = h + _drop(self.initial(h.flatten(0, 1)).view_as(h), self.rates[0], self.training)
        for i, (prop, prob) in enumerate(zip(self.local, self.rates)):
            h = h + _drop(prop(h, idx), prob, self.training)
            if i % 2:
                delta = self.mix[i // 2](h.flatten(0, 1)).view_as(h)
                h = h + _drop(delta, prob, self.training)
        return h


class Scale(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index
        width = WIDTHS[index]
        cin, hidden, out = (7, 24, width) if index == 0 else (3, 12, 48)
        self.encoder = nn.Sequential(
            nn.Linear(cin, hidden, bias=False), _bn(hidden), nn.GELU(),
            nn.Linear(hidden, 2 * hidden, bias=False), _bn(2 * hidden), nn.GELU(),
            nn.Linear(2 * hidden, out, bias=False))
        self.project = nn.Linear(out, width, bias=False) if index else nn.Identity()
        self.spatial_norm = _bn(width, 0.2 if index else 0.8)
        if index:
            prev = WIDTHS[index - 1]
            self.restrict = Propagate(prev, width, 0.3)
            self.shortcut = nn.Sequential(nn.Linear(prev, width, bias=False), _bn(width, 0.3))
        self.steps = ResidualSteps(index, width)
        self.offset = nn.Sequential(nn.Linear(width, 32, bias=False), _bn(32),
                                    nn.GELU(), nn.Linear(32, 3, bias=False))
        self.readout = nn.Sequential(_bn(width, (WIDTHS[0] / width) ** 0.5),
                                     nn.Linear(width, HEAD, bias=False))

    def encode(self, xyz, idx, normal):
        b, n, k = idx.shape
        edges = gather(xyz, idx) - xyz.unsqueeze(2)
        if not self.index:
            height = xyz[..., 1:2] * 0.1
            height = height - height.amin(dim=1, keepdim=True)
            if self.training:
                height = height + height.new_empty((b, 1, 1)).uniform_(-0.4, 0.4)
            extra = gather(torch.cat((normal, height), dim=-1), idx)
            edges = torch.cat((edges, extra), dim=-1)
        values = self.encoder(edges.flatten(0, 2)).view(b * n, k, -1)
        pooled = values.max(dim=1).values
        return self.spatial_norm(self.project(pooled)).view(b, n, -1)

    def forward(self, xyz, idx, normal, previous, prev_idx, centers):
        h = self.encode(xyz, idx, normal)
        if self.index:
            # Normalize on all source points *before* keeping the chosen centers.
            shortcut = self.shortcut(previous.flatten(0, 1)).view(*previous.shape[:2], -1)
            coarse = self.restrict(previous, prev_idx) + shortcut
            coarse = gather(coarse, centers) if self.index == 1 else coarse[:, :xyz.size(1)]
            h = h + coarse
        return self.steps(h, idx)

    def regularizer(self, h, xyz, idx):
        b, n, k = idx.shape
        which = torch.randint(k, (b, n, 1), device=h.device)
        dest = idx.gather(2, which).squeeze(-1)
        target = (gather(xyz, dest) - xyz) / OFFSET_STD[self.index]
        diff = gather(h, dest) - h
        pred = self.offset(diff.flatten(0, 1)).float()
        return F.mse_loss(pred, target.flatten(0, 1))

    def lift(self, h, nearest):
        z = self.readout(h.flatten(0, 1)).view(*h.shape[:2], HEAD)
        if nearest is not None:
            z = gather(z, nearest)
        # Official stage readout uses flattened (batch * points, channels).
        return _drop(z.flatten(0, 1), 0.05 * self.index, self.training).view_as(z)


class DeLA(nn.Module):
    """Frozen geometry, learned edge embedding, 16 propagation layers, 50 logits."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mask', torch.as_tensor(VALID_PARTS))
        self.register_buffer('labels', torch.eye(16))
        self.scales = nn.ModuleList(Scale(i) for i in range(4))
        self.condition = nn.Sequential(nn.Linear(16, 64, bias=False), _bn(64),
                                       nn.Linear(64, HEAD, bias=False))
        self.classifier = nn.Sequential(_bn(HEAD), nn.GELU(), nn.Linear(HEAD, 50))
        self.aux_loss = None
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x, c, masked=True):
        if x.ndim != 3 or x.shape[1:] != (1024, 6) or c.shape != (x.shape[0],):
            raise ValueError("Expected x [B,1024,6] and c [B]")
        # Original raw clouds have a typical radius near 0.5 and are scaled by 40.
        points = (x[..., :3].float() * 20.).contiguous()
        normals = x[..., 3:].float()
        centers, maps = graphs(points)
        features = []
        h = prev_idx = None
        for scale, (xyz, idx, _) in zip(self.scales, maps):
            h = scale(xyz, idx, normals, h, prev_idx, centers)
            features.append(h)
            prev_idx = idx

        # Coarse-to-fine summation follows the original recursive decoder.
        self.aux_loss = points.new_zeros(())
        total = None
        for i in range(3, -1, -1):
            xyz, idx, lift = maps[i]
            scale = self.scales[i]
            if self.training:
                self.aux_loss = self.aux_loss + scale.regularizer(features[i], xyz, idx)
            up = scale.lift(features[i], lift)
            total = up if total is None else total + up

        code = self.condition(self.labels[c])
        fused = total + code[:, None]
        scores = self.classifier(fused.flatten(0, 1)).view(*x.shape[:2], 50).float()
        return scores.masked_fill(~self.mask[c, None, :], -1e4) if masked else scores
