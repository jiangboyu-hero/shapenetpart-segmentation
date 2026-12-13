import hashlib
import json
import unittest
import numpy as np
import torch

from metrics import VALID_PARTS
from .compare import ARCHIVE, HERE, measurements, paired_interval
from .inference import Predictor


class TestDOD(unittest.TestCase):
    def test_frozen_model(self):
        lock = HERE / "results/frozen.json"
        meta = json.loads((HERE / "model.json").read_text())
        self.assertEqual(hashlib.sha256(lock.read_bytes()).hexdigest(), meta["lock_sha"])
        frozen = json.loads(lock.read_text())
        model = Predictor()
        self.assertEqual(frozen["choice"]["picked"], "DOD")
        self.assertEqual(model.names, meta["order"])
        for member in model.names:
            item = frozen["identity"][member]
            self.assertEqual(meta["members"][member]["source"], item["sha"])
            self.assertEqual(meta["members"][member]["epoch"], item["epoch"])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 15725486)
        x = torch.randn(2, 6, 1024, generator=torch.Generator().manual_seed(42))
        c = torch.tensor([4, 15])
        labels = model(x, c)
        self.assertEqual(tuple(labels.shape), (2, 1024))
        self.assertTrue(VALID_PARTS[c.numpy()[:, None], labels.numpy()].all())
        with self.assertRaises(ValueError):
            model(x[:, :, :512], c)

    def test_regions(self):
        x = np.random.default_rng(0).normal(size=(2, 6, 1024)).astype(np.float32)
        y = np.zeros((2, 1024), dtype=np.int64)
        y[0, :51] = y[1, :52] = 1
        rows = measurements(x, y, np.array([0, 0]), np.zeros_like(y), y)
        self.assertEqual([r["small"] for r in rows], [51, 0])
        for row in rows:
            self.assertEqual(row["dod_iou"], 1.)
            self.assertEqual(row["boundary"], row["dod_boundary_correct"])
            self.assertGreater(row["boundary"], 0)

    def test_paired_summary(self):
        a = np.genfromtxt(ARCHIVE, names=True, delimiter=",")
        self.assertEqual(len(a), 2874)
        self.assertEqual(int(a["boundary"].sum()), 420957)
        self.assertEqual(int(a["small"].sum()), 15076)
        for key, errors in [("ooo", [156755, 99242, 4142]), ("dod", [146270, 90939, 4058])]:
            self.assertEqual([len(a)*1024 - a[key + "_correct"].sum(),
                              a["boundary"].sum() - a[key + "_boundary_correct"].sum(),
                              a["small"].sum() - a[key + "_small_correct"].sum()], errors)
        ci = paired_interval(a["dod_iou"]-a["ooo_iou"], a["category"])
        np.testing.assert_allclose(ci, [[.807, 1.272], [1.204, 2.555]], atol=.0005)
