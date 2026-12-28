import unittest

import numpy as np

from src.ann import MLP, activation_from_gene, logistic, relu, tanh


class TestANN(unittest.TestCase):
    def test_lecture_forward_pass(self):
        """2-2-1 logistic example from week 2 BP pp. 38-42."""
        mlp = MLP([2, 2, 1], ["logistic"], "logistic")
        # layer 1: W=[[-0.2, 0.1], [-0.1, 0.3]], b=[0.1, 0.1]
        # layer 2: W=[[0.2, 0.3]], b=[0.2]
        theta = np.array(
            [-0.2, 0.1, -0.1, 0.3, 0.1, 0.1, 0.2, 0.3, 0.2], dtype=float
        )
        mlp.set_params(theta)
        out = mlp.forward(np.array([[0.1, 0.9]]))
        self.assertAlmostEqual(float(out[0, 0]), 0.619, places=3)

    def test_hidden_activations_of_lecture_example(self):
        # Hidden values from the same example.
        x = np.array([0.1, 0.9])
        z1 = 0.1 + (-0.2) * x[0] + 0.1 * x[1]
        z2 = 0.1 + (-0.1) * x[0] + 0.3 * x[1]
        self.assertAlmostEqual(float(logistic(np.array([z1]))[0]), 0.542, places=3)
        self.assertAlmostEqual(float(logistic(np.array([z2]))[0]), 0.589, places=3)

    def test_parameter_count_6h_plus_1(self):
        cases = [
            ([4, 4, 1], 25),
            ([4, 8, 1], 49),
            ([4, 16, 1], 97),
            ([4, 32, 1], 193),
            ([4, 8, 8, 1], 121),
            ([4, 16, 16, 1], 369),
        ]
        for layers, expected in cases:
            n_hidden = len(layers) - 2
            mlp = MLP(layers, ["tanh"] * n_hidden)
            self.assertEqual(mlp.n_params, expected, layers)
        # For 4-H-1: (4+1)H + (H+1) = 6H + 1.
        for h in (4, 8, 16, 32):
            self.assertEqual(MLP([4, h, 1], ["tanh"]).n_params, 6 * h + 1)

    def test_flatten_roundtrip(self):
        mlp = MLP([4, 5, 3, 1], ["tanh", "relu"], "logistic")
        theta = np.arange(mlp.n_params, dtype=float)
        mlp.set_params(theta)
        np.testing.assert_allclose(mlp.get_params(), theta)

    def test_activation_values(self):
        x = np.array([-1.0, 0.0, 1.0])
        np.testing.assert_allclose(logistic(x), 1.0 / (1.0 + np.exp(-x)))
        np.testing.assert_allclose(relu(x), [0.0, 0.0, 1.0])
        np.testing.assert_allclose(tanh(x), np.tanh(x))

    def test_activation_gene_bins(self):
        self.assertEqual(activation_from_gene(0.0), "logistic")
        self.assertEqual(activation_from_gene(0.32), "logistic")
        self.assertEqual(activation_from_gene(0.5), "relu")
        self.assertEqual(activation_from_gene(0.9), "tanh")


if __name__ == "__main__":
    unittest.main()
