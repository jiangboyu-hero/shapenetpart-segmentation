"""CPU checks, no ShapeNet data needed."""

import unittest
import json
import torch
import numpy as np

from metrics import VALID_PARTS
from .report import HERE, METHODS, CASES, read, aggregate
from .network import frames, random_rotation, SIGNS, Joint
from .system import System, blend
from .train import warm_start
from .evaluate import inputs


class RotationTests(unittest.TestCase):
    def test_archive(self):
        u, t, c = read()
        m = json.loads((HERE / "results/metrics.json").read_text())
        for i, case in enumerate(CASES):
            for j, name in enumerate(METHODS):
                np.testing.assert_allclose(
                    aggregate(u[i, j], t[i, j], c),
                    m[case]["metrics"][name],
                    atol=1e-9,
                    rtol=0,
                )

    def test_frame_set(self):
        p = torch.randn(
            2, 1024, 3, generator=torch.Generator().manual_seed(1)
        ) * torch.tensor([4.0, 2.0, 1.0])
        r = random_rotation(2, 42)
        torch.testing.assert_close(
            r[0, 0], torch.tensor([-0.2544484, -0.7800519, -0.5716424])
        )

        def views(p):
            return (
                (p @ frames(p))[:, None] * torch.tensor(SIGNS)[None, :, None, :]
            ).flatten(2)

        a, b = views(p), views(p @ r.mT)
        d = (a[:, :, None] - b[:, None]).abs().amax(-1)
        self.assertTrue(((d < 2e-5).sum(-1) == 1).all())
        x = torch.cat([p, p], 2).mT
        full = inputs(x, "so3_normals")
        torch.testing.assert_close(full[:, :3], inputs(x, "so3_42"))
        torch.testing.assert_close(full[:, 3:], full[:, :3])

    def test_routing(self):
        g = torch.tensor([-0.5, 2.5, 5.5])
        a = torch.zeros(3, 1, 1)
        b = torch.ones_like(a)
        torch.testing.assert_close(
            blend(g, a, b, 2.5, 3.0).flatten(), torch.tensor([1.0, 0.5, 0.0])
        )
        torch.testing.assert_close(
            blend(g, a, b, 2.5, 0.0).flatten(), torch.tensor([1.0, 0.0, 0.0])
        )

    def test_weights_and_prediction(self):
        prev = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prev)
        torch.set_num_threads(2)
        state = warm_start(Joint())
        self.assertFalse(state.unexpected_keys)
        self.assertTrue(
            all(k.startswith(("pose.", "coord.")) for k in state.missing_keys)
        )
        model = System()
        self.assertFalse(model.training)
        x = torch.randn(1, 3, 1024, generator=torch.Generator().manual_seed(42)) * 0.2
        c = torch.tensor([4])
        with self.assertRaises(ValueError):
            model(x[:, :, :500], c)
        labels = model(x, c)
        out, _ = model(torch.cat([x, torch.zeros_like(x)], 1), c, ablate=True)
        self.assertEqual(set(out), set(METHODS))
        self.assertTrue(torch.equal(labels, out["automatic"]))
        self.assertTrue(VALID_PARTS[4, labels.numpy()].all())


if __name__ == "__main__":
    unittest.main()
