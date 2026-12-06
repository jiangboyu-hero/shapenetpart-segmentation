import json, tempfile, unittest
from pathlib import Path
import numpy as np
import torch
from data import ShapeNetPart, NAMES, PARTS, normalize
from metrics import shape_iou, Metrics
from model import PartNet

class Correctness(unittest.TestCase):
    def test_iou_missing_and_unequal_categories(self):
        # Airplane: part 0 IoU=.5, part 1 IoU=0; parts 2 and 3 absent => 1 each.
        self.assertAlmostEqual(shape_iou(np.array([0,0]),np.array([0,1]),0),.625)
        m=Metrics()
        m.update(np.array([[0,0],[0,0],[4,4]]),np.array([[0,1],[0,1],[4,4]]),[0,0,1])
        self.assertAlmostEqual(m.result()['instance_miou'],.75)
        self.assertAlmostEqual(m.result()['class_miou'],.8125)
        self.assertEqual(m.result()['class_count'],2)

    def test_equivariance_and_gradient(self):
        torch.set_num_threads(2); torch.manual_seed(42)
        for normals in (False,True):
            for variant in ('baseline','conditioned'):
                model=PartNet(normals,variant).eval()
                x=torch.randn(2,6 if normals else 3,41); c=torch.tensor([0,4]); perm=torch.randperm(41)
                with torch.no_grad():
                    a=model(x,c); b=model(x[:,:,perm],c)
                torch.testing.assert_close(a[:,:,perm],b,atol=2e-5,rtol=2e-5)
                self.assertTrue((a[0,4:]==-1e4).all())
                model.train(); y=torch.stack([torch.randint(0,4,(41,)),torch.randint(12,16,(41,))])
                loss=torch.nn.functional.cross_entropy(model(x,c),y); loss.backward()
                self.assertTrue(torch.isfinite(loss)); self.assertTrue(torch.isfinite(model.local[0][0].weight.grad).all())

    def test_batched_iou_matches_independent_set_intersections(self):
        rng = np.random.default_rng(18)
        categories = np.array([4] * 7 + list(range(16)))
        target = np.stack([rng.choice(PARTS[NAMES[c]], 53) for c in categories])
        pred = target.copy()
        for i, c in enumerate(categories):
            pred[i, ::3] = rng.choice(PARTS[NAMES[c]], len(pred[i, ::3]))
        metrics = Metrics()
        metrics.update(pred[:9], target[:9], categories[:9])
        metrics.update(pred[9:], target[9:], categories[9:])
        scores = []
        for predicted, truth, c in zip(pred, target, categories):
            parts = []
            for part in PARTS[NAMES[c]]:
                a, b = set(np.flatnonzero(predicted == part)), set(np.flatnonzero(truth == part))
                parts.append(len(a & b) / len(a | b) if a or b else 1.)
            scores.append(np.mean(parts))
        per_class = [np.mean(np.asarray(scores)[categories == c]) for c in range(16)]
        result = metrics.result()
        np.testing.assert_allclose(list(result['per_class_iou'].values()), per_class)
        self.assertAlmostEqual(result['class_miou'], np.mean(per_class))
        self.assertAlmostEqual(result['instance_miou'], np.mean(scores))
        self.assertEqual(result['instance_count'], len(categories))
        self.assertAlmostEqual(result['accuracy'], (pred == target).mean())

    def test_data_alignment_and_sampling(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'000').mkdir(); (root/'train_test_split').mkdir()
            (root/'synsetoffset2category.txt').write_text('Airplane 000\n')
            (root/'train_test_split/shuffled_test_file_list.json').write_text(json.dumps(['shape_data/000/example']))
            xyz=np.array([[1.,0,0],[0,1,0],[-1,0,0],[0,-1,0]],dtype=np.float32)
            np.savetxt(root/'000/example.txt',np.column_stack([xyz,xyz,np.arange(4)]))
            ds=ShapeNetPart(root,'test',12,True)
            x,c,y=ds[0]; x2,_,y2=ds[0]
            self.assertEqual(x.shape,(6,12)); self.assertEqual(c,0)
            np.testing.assert_array_equal(x,x2); np.testing.assert_array_equal(y,y2)
            np.testing.assert_allclose(x[:3].T,xyz[y]); np.testing.assert_allclose(x[3:].T,xyz[y])
            streamed = ShapeNetPart(root, 'test', 12, True, cache=False)
            np.testing.assert_array_equal(streamed[0][0], x)
            self.assertIsNone(streamed.cache)
            np.savetxt(root/'000/example.txt', [[1, 0, 0, 1, 0, 0, 0.5]])
            with self.assertRaisesRegex(ValueError, 'Invalid part labels'):
                streamed[0]
        centered=normalize(np.random.default_rng(0).normal(size=(100,3)))
        np.testing.assert_allclose(centered.mean(0),0,atol=1e-7)
        self.assertAlmostEqual(np.linalg.norm(centered,axis=1).max(),1.)

    def test_split_leakage_prevention(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'train_test_split').mkdir()
            (root/'synsetoffset2category.txt').write_text('Airplane 000\n')
            splits={'train':['a','b','c'], 'val':['b','c','d'], 'test':['c','e']}
            for split,names in splits.items():
                (root/'train_test_split'/f'shuffled_{split}_file_list.json').write_text(json.dumps(['shape_data/000/'+n for n in names]))
            datasets={s:ShapeNetPart(root,s) for s in splits}
            actual={s:{p.stem for p,c in ds.items} for s,ds in datasets.items()}
            self.assertEqual(actual,{'train':{'a'},'val':{'b','d'},'test':{'c','e'}})
            self.assertEqual({p.stem for p,c in ShapeNetPart(root,'trainval').items},{'a','b','d'})

if __name__=='__main__': unittest.main(verbosity=2)
