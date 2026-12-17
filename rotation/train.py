"""Recreate the two training runs. Does not write to published model paths."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dod.verify import verify_inputs
from metrics import _shape_scores
from .network import Joint, SIGNS, Upright, axisrotation, fitnorm, frames
from .system import ROOT, load_member


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def reload_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def elapsed():
    return round(time.monotonic() - start, 1)


def read(split):
    with np.load(INPUTS / (split + "_1024_42.npz")) as z:
        return (
            torch.tensor(z["x"], device="cuda").transpose(1, 2).contiguous(),
            torch.tensor(z["categories"], device="cuda"),
            z["y"],
            z["ids"],
        )


def metric(p, c, y):
    if torch.is_tensor(p):
        p = p.cpu().numpy()
    if torch.is_tensor(c):
        c = c.cpu().numpy()
    u, cor = _shape_scores(p, y, c)
    return (
        np.array(
            [
                u.mean(),
                (np.bincount(c, weights=u) / np.bincount(c)).mean(),
                cor / y.size,
            ]
        )
        * 100
    )


def warm_start(net):
    folder = ROOT.parent / "dod"
    info = json.loads((folder / "model.json").read_text())["members"]["D42"]
    weights = load_member(folder / "weights", "D42", {"D42": info["sha256"]})
    return net.load_state_dict(weights, strict=False)


def train_joint(epochs=65):
    trainpath = INPUTS / "train.npz"

    val, vc, vy, vid = read("val")
    with np.load(trainpath) as f:
        assert len(f["ids"]) == 12105 and set(f["ids"]).isdisjoint(vid)
        X, Y, C, L = [
            torch.as_tensor(f[k], device="cuda")
            for k in ["x", "y", "categories", "sizes"]
        ]
    off = L.cumsum(0) - L
    ar = torch.arange(int(L.max()), device="cuda")

    def sample(rows):
        sz = L[rows, None]
        ranks = torch.rand(len(rows), len(ar), device="cuda")
        ids = ranks.masked_fill_(ar[None] >= sz, 2.0).topk(1024, largest=False).indices
        ids = (
            torch.where(
                sz < 1024, (torch.rand_like(ids, dtype=torch.float) * sz).long(), ids
            )
            + off[rows, None]
        )
        p = X[ids, :3] * torch.empty(len(rows), 1, 3, device="cuda").uniform_(
            0.87, 1.13
        )
        p = p + 0.001 * torch.randn_like(p)
        u = frames(p) * signs[torch.randint(4, (len(p),), device="cuda")][:, None]
        return p @ u, C[rows], Y[ids].long(), u.mT, p

    net = Joint()
    missing = warm_start(net)
    assert (
        all(s.startswith(("pose", "coord")) for s in missing.missing_keys)
        and not missing.unexpected_keys
    )
    net.cuda()
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in net.parameters() if p.ndim == 1], weight_decay=0.0),
            dict(
                params=[p for p in net.parameters() if p.ndim != 1], weight_decay=0.04
            ),
        ],
        lr=0.001,
        fused=True,
    )
    batch = 32
    steps = math.ceil(len(C) / batch)
    history = []
    best = -1
    if (OUT / "last.pt").exists():
        d = reload_state(OUT / "last.pt")
        net.load_state_dict(d["model"])
        opt.load_state_dict(d["opt"])
        best = float(d["best"])
        history = d["history"]
        torch.cuda.set_rng_state(d["rng"])
    v = val[:, :, :3].contiguous()
    vf = frames(v)
    vs = vf * signs[torch.arange(len(v), device="cuda") % 4][:, None]
    for ep in range(len(history), epochs):
        net.train()
        avg = torch.zeros(4, device="cuda")
        for j, rows in enumerate(torch.randperm(len(C), device="cuda").split(batch)):
            t = ep + j / steps
            lr = (
                0.0013
                * min(1.0, 0.10 + t / 4)
                * (0.5 + 0.5 * math.cos(math.pi * t / epochs))
                + 0.000006
            )
            for g in opt.param_groups:
                g["lr"] = lr
            p, c, y, pose, xyz = sample(rows)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, a, w = net(p, c)
            ce = F.cross_entropy(z.flatten(0, 1), y.flatten(), label_smoothing=0.12)
            reg = F.smooth_l1_loss(a, pose, beta=0.12)
            co = F.smooth_l1_loss(w, xyz, beta=0.08)
            loss = (
                ce
                + 0.85 * reg
                + 0.6 * co
                + 0.12 * (0.01 ** (t / epochs)) * net.aux_loss
            )
            loss.backward()
            opt.step()
            avg += torch.stack([loss, ce, reg, co]).detach()
        net.eval()
        with torch.no_grad():
            ps = []
            err = []
            for x, c, b in zip(v.split(40), vc.split(40), vs.split(40)):
                z, a, w = net(x @ b, c)
                ps.append(z.argmax(-1))
                err.append((b @ a - torch.eye(3, device="cuda")).abs().mean())
            m = metric(torch.cat(ps), vc, vy)
            pe = float(torch.stack(err).mean())
        assert np.isfinite(m).all() and math.isfinite(pe)
        history.append([ep + 1, *m.tolist(), pe])
        score = m[1] + 0.35 * m[0] - 3 * pe
        print(
            ep + 1,
            "val",
            m.round(3),
            "reg",
            round(pe, 4),
            "losses",
            (avg / steps).cpu().numpy().round(3),
            "s",
            elapsed(),
            "mem",
            torch.cuda.max_memory_allocated() // 1048576,
            flush=True,
        )
        if score > best:
            score = float(score)
            best = score
            save(
                dict(model=net.state_dict(), epoch=ep + 1, score=score),
                OUT / "joint.pt",
            )
        save(
            dict(
                model=net.state_dict(),
                opt=opt.state_dict(),
                best=best,
                rng=torch.cuda.get_rng_state(),
                history=history,
            ),
            OUT / "last.pt",
        )
        (OUT / "history.json").write_text(json.dumps(history))


def fitgate(epochs=32):
    if (OUT / "align.pt").exists():
        return
    trainpath = INPUTS / "train.npz"

    with np.load(trainpath) as f:
        X, C, L = [
            torch.as_tensor(f[k], device="cuda") for k in ["x", "categories", "sizes"]
        ]
    off = L.cumsum(0) - L
    ar = torch.arange(int(L.max()), device="cuda")

    def sample(rows):
        sz = L[rows, None]
        ranks = torch.rand(len(rows), len(ar), device="cuda")
        ids = ranks.masked_fill_(ar[None] >= sz, 2.0).topk(1024, largest=False).indices
        ids = (
            torch.where(
                sz < 1024, (torch.rand_like(ids, dtype=torch.float) * sz).long(), ids
            )
            + off[rows, None]
        )
        p = X[ids, :3] * torch.empty(len(rows), 1, 3, device="cuda").uniform_(
            0.92, 1.08
        )
        return p.contiguous(), C[rows]

    net = Upright().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=True)
    begin = 0
    if (OUT / "align-resume.pt").exists():
        d = reload_state(OUT / "align-resume.pt")
        begin = d["epoch"]
        net.load_state_dict(d["model"])
        opt.load_state_dict(d["opt"])
        torch.cuda.set_rng_state(d["rng"])
    for ep in range(begin, epochs):
        logs = []
        for j, rows in enumerate(torch.randperm(len(C), device="cuda").split(64)):
            opt.param_groups[0]["lr"] = (
                0.002 * 0.5 * (1 + math.cos(ep * math.pi / epochs)) + 0.00004
            )
            p, c = sample(rows)
            n = fitnorm(p)
            b = len(c)

            def rand(*s):
                return torch.rand(*s, device="cuda")

            axis = F.normalize(torch.randn(b, 3, device="cuda"), dim=1)
            typ = rand(b)
            angle = torch.where(
                typ < 0.4,
                0.0,
                torch.where(typ < 0.72, 0.04 + 0.7 * rand(b), 0.55 + 2.59 * rand(b)),
            )
            w = axis * angle[:, None]
            rot = axisrotation(w)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, u = net(p @ rot, n @ rot, c)
            target = (angle < 0.07).float()
            bce = F.binary_cross_entropy_with_logits(s, target)
            small = (angle < 0.64).float()
            reg = (
                F.smooth_l1_loss(u, -w, reduction="none", beta=0.05).mean(-1) * small
            ).sum() / small.sum().clamp_min(1)
            loss = bce + 3 * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            logs.append(
                torch.stack(
                    [
                        loss.detach(),
                        ((s > 0) == (target > 0)).float().mean(),
                        reg.detach(),
                    ]
                )
            )
        if ep % 4 == 3 or ep == 0:
            print(
                "align",
                ep + 1,
                torch.stack(logs).mean(0).cpu().numpy().round(4),
                elapsed(),
                flush=True,
            )
        save(
            dict(
                model=net.state_dict(),
                epoch=ep + 1,
                opt=opt.state_dict(),
                rng=torch.cuda.get_rng_state(),
            ),
            OUT / "align-resume.pt",
        )
    save(net.state_dict(), OUT / "align.pt")


def main():
    global INPUTS, OUT, start, signs
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["joint", "gate", "both"], default="both")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    INPUTS = args.inputs.resolve()
    OUT = args.out.resolve()
    if OUT == ROOT or ROOT in OUT.parents:
        p.error("Choose a separate training directory, e.g. runs/rotation")
    if OUT.exists() and any(OUT.iterdir()) and not args.resume:
        p.error("Use a new directory or --resume")
    OUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        p.error("Training requires an sm_89 or newer CUDA device")
    verify_inputs(INPUTS / "train.npz", INPUTS / "val_1024_42.npz")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    signs = torch.tensor(SIGNS, device="cuda", dtype=torch.float)
    start = time.monotonic()
    if args.stage in ("joint", "both"):
        torch.manual_seed(42)
        train_joint()
    if args.stage in ("gate", "both"):
        torch.manual_seed(42)
        fitgate()


if __name__ == "__main__":
    main()
