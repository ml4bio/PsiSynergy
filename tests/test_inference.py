"""CPU-only tests using synthetic arrays. No release downloads needed."""

import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from data_processing import Features, labels, read_rows
from Net.model import ComboSynergyNet
from predict import (
    check_output,
    load_model,
    predict_logits,
    probabilities,
    save_predictions,
)
from test import compare, metrics, score_archive


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        torch.set_num_threads(2)
        cls.model = ComboSynergyNet().eval()
        rng = np.random.default_rng(0)
        cls.arrays = {
            "drug_names": np.array(["A", "B", "C"]),
            "strain_names": np.array(["s1", "s2"]),
            "kpgt": rng.normal(size=(3, 2304)).astype("float32"),
            "evo": rng.normal(size=(2, 128, 4096)).astype("float32"),
            "kmer": rng.integers(0, 10000, (2, 512)),
        }

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.csv = self.directory / "input.csv"
        self.csv.write_text(
            "drug1,drug2,strain,id\nA,B,s1,1\nA,C,s2,2\nB,A,s1,3\nA,B,s1,4\n"
        )
        self.rows = read_rows(self.csv)

    def features(self, **overrides):
        path = self.directory / "features.npz"
        np.savez(path, **(self.arrays | overrides))
        return Features.load(path)

    def test_strain_grouping_agrees_with_direct_forward_and_swap(self):
        ft = self.features()
        indices = ft.indices(self.rows)
        observed = predict_logits(self.model, ft, indices, batch_size=2)
        with torch.inference_mode():
            direct = self.model(
                torch.from_numpy(ft.evo[indices[:, 2]]),
                torch.from_numpy(ft.kmer[indices[:, 2]]),
                torch.from_numpy(ft.kpgt[indices[:, :2]].reshape(len(indices), -1)),
            )
        np.testing.assert_allclose(observed, direct.numpy(), atol=2e-6)
        np.testing.assert_array_equal(observed[0], observed[2])
        np.testing.assert_array_equal(observed[0], observed[3])
        scores = probabilities(observed)
        np.testing.assert_allclose(scores.sum(1), 1, atol=1e-6)
        output = self.directory / "sub/predictions.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            save_predictions(output, self.rows, scores)
        self.assertEqual([r["id"] for r in read_rows(output)], ["1", "2", "3", "4"])

    def test_incompatible_checkpoint(self):
        path = self.directory / "other.safetensors"
        save_file({"cls.bias": torch.ones(3)}, str(path))
        with self.assertRaises(RuntimeError):
            load_model(path, "cpu")

    def test_reject_misaligned_features(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.features(drug_names=["A", "A", "C"])
        with self.assertRaisesRegex(ValueError, "shape"):
            self.features(evo=np.zeros((2, 4096)))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.features(kmer=np.full((2, 512), np.nan))
        with self.assertRaisesRegex(ValueError, "unknown strain"):
            self.features(strain_names=["s1", "other"]).indices(self.rows)

    def test_invalid_csv(self):
        for text in (
            "drug1,drug2\nA,B\n",
            "drug1,drug2,strain\n",
            "drug1,drug2,strain\nA,B,\n",
            "drug1,drug2,strain\nA,B,s,x\n",
            "drug1,drug2,strain,drug1\nA,B,s,B\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.csv.write_text(text)
                read_rows(self.csv)

    def test_input_protection(self):
        with self.assertRaisesRegex(ValueError, "differ"):
            check_output(self.csv, self.csv)
        with self.assertRaisesRegex(ValueError, "reserved"):
            save_predictions(self.csv, [{"prediction": "A"}], np.array([[0.4, 0.6]]))

    def test_metrics_and_labels(self):
        target = labels(
            [{"label": value} for value in ("0", "Antagonism", "1", "synergy")]
        )
        result = metrics(target, np.array([0, 0, 0, 1]))
        np.testing.assert_allclose(result, [5 / 6, 0.75, 11 / 15, 0.75])
        np.testing.assert_allclose(
            metrics(np.array([1]), np.array([1])), [0.5, 0.5, 0.5, 1]
        )
        with self.assertRaises(ValueError):
            labels([{"label": "2"}])

    def test_archived_scores(self):
        self.csv.write_text("label,p_antagonism,p_synergy\n0,0.9,0.9\n")
        with self.assertRaises(ValueError):
            score_archive(self.csv)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            compare(np.array([[0.3, 0.7]]), np.array([[0.7, 0.3]]), 1e-5)


if __name__ == "__main__":
    unittest.main()
