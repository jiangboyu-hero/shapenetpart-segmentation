import unittest
import torch
from model import build_model, ProbabilityEnsemble

class LocalGeometryTests(unittest.TestCase):
    def test_learned_branch_permutation_and_gradient(self):
        torch.set_num_threads(2); torch.manual_seed(7)
        for normals in [False,True]:
            model=build_model(normals,'local_geometry')
            # Activate the branch to avoid trivially testing its zero initialization.
            with torch.no_grad(): model.geometry_fusion[-1].weight.fill_(.5)
            x=torch.randn(2,6 if normals else 3,47); c=torch.tensor([0,4]); perm=torch.randperm(47)
            model.eval()
            with torch.no_grad():
                torch.testing.assert_close(model(x,c)[:,:,perm],model(x[:,:,perm],c),atol=2e-5,rtol=2e-5)
            model.train(); labels=torch.stack([torch.randint(0,4,(47,)),torch.randint(12,16,(47,))])
            loss=torch.nn.functional.cross_entropy(model(x,c),labels); loss.backward()
            grad=model.edge[0].weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum()>0)

    def test_initial_residual_preserves_pointnet_features(self):
        model=build_model(True,'local_geometry').eval(); x=torch.randn(2,6,32)
        with torch.no_grad(): torch.testing.assert_close(model.encode_local(x),model.local(x))

    def test_ensemble_averages_each_points_probabilities(self):
        torch.manual_seed(19)
        models = [build_model(False, 'baseline').eval(), build_model(False, 'baseline').eval()]
        x = torch.randn(2, 3, 31)
        categories = torch.tensor([0, 4])
        with torch.inference_mode():
            expected = sum(model(x, categories).softmax(1) for model in models) / len(models)
            output = ProbabilityEnsemble(models).eval()(x, categories).exp()
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(output.sum(1), torch.ones((2, 31)))

if __name__=='__main__': unittest.main(verbosity=2)
