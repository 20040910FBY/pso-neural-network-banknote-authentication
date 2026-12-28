import unittest

import numpy as np

from src.ann import MLP
from src.config import ANNConfig
from src.fitness import FitnessEvaluator, SolutionCodec, classification_metrics


class TestSolutionCodec(unittest.TestCase):
    def test_dimensions_without_genes(self):
        codec = SolutionCodec(ANNConfig(hidden_layers=[8], hidden_activations=["tanh"]))
        self.assertEqual(codec.n_params, 49)
        self.assertEqual(codec.n_genes, 0)
        self.assertEqual(codec.dimensions, 49)
        self.assertTrue(np.all(codec.lower == -5.0))
        self.assertTrue(np.all(codec.upper == 5.0))
        self.assertTrue(np.all(codec.init_lower == -1.0))
        self.assertTrue(np.all(codec.init_upper == 1.0))

    def test_dimensions_with_two_activation_genes(self):
        codec = SolutionCodec(
            ANNConfig(
                hidden_layers=[8, 8],
                hidden_activations=["tanh", "tanh"],
                activation_encoding=True,
            )
        )
        self.assertEqual(codec.n_params, 121)
        self.assertEqual(codec.n_genes, 2)
        self.assertEqual(codec.dimensions, 123)
        # Genes live in [0, 1), independently of the weight bounds.
        np.testing.assert_allclose(codec.lower[-2:], [0.0, 0.0])
        np.testing.assert_allclose(codec.upper[-2:], [1.0, 1.0])
        np.testing.assert_allclose(codec.init_lower[-2:], [0.0, 0.0])
        np.testing.assert_allclose(codec.init_upper[-2:], [1.0, 1.0])

    def test_xavier_bounds_are_layer_specific(self):
        codec = SolutionCodec(
            ANNConfig(hidden_layers=[8], hidden_activations=["tanh"]),
            init_kind="xavier",
        )
        # Layer 1: sqrt(6/(4+8)); biases use the 0.1 constant.
        expected_w = np.sqrt(6.0 / 12.0)
        np.testing.assert_allclose(codec.init_upper[:32], expected_w)
        np.testing.assert_allclose(codec.init_upper[32:40], 0.1)
        # Layer 2: sqrt(6/(8+1)).
        np.testing.assert_allclose(codec.init_upper[40:48], np.sqrt(6.0 / 9.0))
        np.testing.assert_allclose(codec.init_upper[48], 0.1)

    def test_decode_applies_genes(self):
        codec = SolutionCodec(
            ANNConfig(
                hidden_layers=[4, 4],
                hidden_activations=["tanh", "tanh"],
                activation_encoding=True,
            )
        )
        theta = np.zeros(codec.dimensions)
        theta[codec.n_params :] = [0.1, 0.9]  # logistic, tanh
        mlp = codec.decode(theta)
        self.assertEqual(mlp.hidden_activations, ["logistic", "tanh"])
        self.assertEqual(mlp.output_activation, "logistic")


class TestFitness(unittest.TestCase):
    def test_accuracy_and_mse_range(self):
        X = np.array(
            [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0],
             [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]]
        )
        y = np.array([0, 0, 1, 1])
        codec = SolutionCodec(ANNConfig(hidden_layers=[3], hidden_activations=["tanh"]))
        evaluator = FitnessEvaluator(X, y, codec)
        theta = np.zeros(codec.dimensions)
        acc, mse = evaluator(theta)
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, 1.0)
        self.assertGreaterEqual(mse, 0.0)
        self.assertLessEqual(mse, 1.0)

    def test_classification_metrics_perfect_predictor(self):
        mlp = MLP([1, 1], None, "logistic")
        # A large positive weight and negative bias pushes the output to 1.
        mlp.set_params(np.array([10.0, -5.0]))
        metrics = classification_metrics(mlp, np.array([[1.0], [1.0]]), np.array([1, 1]))
        self.assertEqual(metrics.accuracy, 1.0)
        self.assertEqual(metrics.precision, 1.0)
        self.assertEqual(metrics.recall, 1.0)
        self.assertEqual(metrics.f1, 1.0)
        self.assertEqual((metrics.tp, metrics.tn, metrics.fp, metrics.fn), (2, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
