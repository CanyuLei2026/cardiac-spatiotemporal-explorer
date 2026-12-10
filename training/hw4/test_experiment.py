"""Small numerical checks for the new windowing, encoders and tied metrics."""
import unittest
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from training.data import CaseArrays
from training.hw4.experiment import natural_windows, metrics
from training.hw4.models import ActivationClassifier
from training.hw4.followup import prepare
from training.hw4.experiment import train, evaluate


class PipelineChecks(unittest.TestCase):
    def test_cached_followup_learning_rates_and_test_guard(self):
        with tempfile.TemporaryDirectory(prefix="hw4-followup-check-") as temporary:
            base = Path(temporary)
            parent = base/"parent"
            parent.mkdir()
            config = json.loads(Path("training/hw4/followup_config.json").read_text())
            config["epochs"] = 1
            config["threads"] = 2
            (parent/"config.json").write_text(json.dumps(config))
            rng = np.random.default_rng(7400)
            x = rng.normal(size=(32,44)).astype(np.float32)
            y = (x[:,39] > 0).astype(np.int64)
            np.savez(parent/"data.npz",train_x=x,train_y=y,val_x=x,val_y=y)
            np.savez(parent/"normalization.npz",mean=np.zeros(44),std=np.ones(44))
            (parent/"data_summary.json").write_text("{}")
            config_path = base/"config.json"
            config_path.write_text(json.dumps(config))
            root = base/"followup"
            prepare(parent, root, config_path)
            self.assertTrue((root/"data.npz").is_symlink())
            for index, name in enumerate(config["models"]):
                train(argparse.Namespace(run_dir=root,index=index))
                result=json.loads((root/name/"results.json").read_text())
                self.assertEqual(result["learningRate"],config["modelLearningRates"][name])
            with self.assertRaisesRegex(ValueError,"disabled"):
                evaluate(argparse.Namespace(run_dir=root))

    def test_natural_windows_and_future_boundary(self):
        signals = np.zeros((3, 100), dtype=np.float32)
        signals[:, 50:] = 1
        case = CaseArrays("synthetic", np.zeros((3, 3), dtype=np.float32), signals, np.arange(100))
        x, y, points, frames = natural_windows(case, 20, None, 7400)
        self.assertEqual(len(y), 9)
        self.assertEqual(list(frames[:3]), [39, 59, 79])
        self.assertEqual(list(y[:3]), [1, 0, 0])
        np.testing.assert_array_equal(x[0, :40], signals[0, :40])
        np.testing.assert_array_equal(x[1, :40], signals[0, 20:60])
        self.assertEqual(int(y.sum()), 3)  # Natural distribution is not balanced.

    def test_tied_ranking_metrics(self):
        result = metrics(np.array([0, 1, 0, 1]), np.full(4, .5), .693)
        self.assertAlmostEqual(result["auroc"], .5)
        self.assertAlmostEqual(result["averagePrecision"], .5)
        self.assertEqual(result["confusionMatrix"], [[0, 2], [0, 2]])

    def test_all_encoders_backward_and_eval(self):
        torch.set_num_threads(2)
        for name in ["mlp", "cnn", "gru", "transformer", "cnn_position", "cnn_dilated_position"]:
            torch.manual_seed(7400)
            model = ActivationClassifier(name)
            x = torch.randn(4, 44)
            logits = model(x)
            self.assertEqual(tuple(logits.shape), (4, 2))
            torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0, 1])).backward()
            for parameter in model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            model.eval()
            with torch.no_grad():
                torch.testing.assert_close(model(x), model(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
