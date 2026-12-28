import unittest
from pathlib import Path

import numpy as np

from src.config import PSOConfig
from src.pso import PSO


def sphere(x: np.ndarray) -> tuple[float, float]:
    return -float(np.sum(x * x)), 0.0


class RecordingRNG:
    """Generator wrapper that records uniform(size=...)."""

    def __init__(self, rng):
        self.rng = rng
        self.sizes = []

    def uniform(self, low, high, size=None):
        self.sizes.append(size)
        return self.rng.uniform(low, high, size)

    def choice(self, *args, **kwargs):
        return self.rng.choice(*args, **kwargs)


class TestPSO(unittest.TestCase):
    def test_sphere_converges(self):
        cfg = PSOConfig(swarm_size=20, iterations=100, n_informants=5, seed=1)
        pso = PSO(cfg, dimensions=5)
        best, score, history = pso.run(sphere)
        self.assertGreater(score[0], -0.05)
        self.assertEqual(history.size, 100)

    def test_same_seed_is_bit_identical(self):
        cfg = PSOConfig(swarm_size=12, iterations=15, n_informants=3, seed=42)
        a = PSO(cfg, dimensions=4)
        ba, sa, ha = a.run(sphere)
        b = PSO(cfg, dimensions=4)
        bb, sb, hb = b.run(sphere)
        np.testing.assert_array_equal(ba, bb)
        self.assertEqual(sa, sb)
        np.testing.assert_array_equal(ha, hb)

    def test_evaluation_count_is_exact(self):
        cfg = PSOConfig(swarm_size=7, iterations=11, n_informants=2, seed=3)
        pso = PSO(cfg, dimensions=3)
        pso.run(sphere)
        self.assertEqual(pso.evaluations, 7 * 11)
        self.assertEqual(pso.evaluations, pso.expected_evaluations())

    def test_informants_always_include_self(self):
        cfg = PSOConfig(swarm_size=10, iterations=2, n_informants=4, seed=0)
        pso = PSO(cfg, dimensions=3)
        for i, particle in enumerate(pso.particles):
            self.assertIn(i, particle.informants.tolist())
            self.assertEqual(len(particle.informants), 4)

    def test_informant_count_one_is_self_only(self):
        cfg = PSOConfig(swarm_size=6, iterations=2, n_informants=1, seed=0)
        pso = PSO(cfg, dimensions=2)
        for i, particle in enumerate(pso.particles):
            self.assertEqual(particle.informants.tolist(), [i])

    def test_random_coefficients_are_per_dimension(self):
        cfg = PSOConfig(swarm_size=6, iterations=1, n_informants=2, seed=5)
        pso = PSO(cfg, dimensions=4)
        recorder = RecordingRNG(np.random.default_rng(123))
        pso.run(sphere, rng=recorder)
        # b, c and d are each drawn with size = number of dimensions.
        self.assertGreaterEqual(recorder.sizes.count(4), 3)

    def test_pbest_is_updated_before_velocity(self):
        """With one iteration, pbest must be an evaluated initial position."""
        cfg = PSOConfig(swarm_size=8, iterations=1, n_informants=3, seed=6)
        pso = PSO(cfg, dimensions=3)
        seen = []

        def recording_sphere(x):
            seen.append(np.array(x, copy=True))
            return sphere(x)

        pso.run(recording_sphere)
        self.assertEqual(len(seen), 8)  # only the initial positions
        for particle in pso.particles:
            self.assertTrue(
                any(np.allclose(particle.pbest, s) for s in seen),
                "pbest is not one of the evaluated initial positions",
            )

    def test_boundary_clamp_keeps_positions_in_bounds(self):
        cfg = PSOConfig(
            swarm_size=10,
            iterations=20,
            n_informants=3,
            boundary="clamp",
            x_min=-1.0,
            x_max=1.0,
            v_init_fraction=1.0,  # deliberately violent initial velocities
            seed=7,
        )
        pso = PSO(cfg, dimensions=4)
        pso.run(sphere)
        for particle in pso.particles:
            self.assertTrue(np.all(particle.position >= -1.0 - 1e-12))
            self.assertTrue(np.all(particle.position <= 1.0 + 1e-12))
        self.assertGreater(pso.violation_rate, 0.0)

    def test_all_boundary_modes_run(self):
        for mode in ("clamp", "reject", "reflect", "reset"):
            cfg = PSOConfig(
                swarm_size=6,
                iterations=5,
                n_informants=2,
                boundary=mode,
                x_min=-1.0,
                x_max=1.0,
                v_init_fraction=1.0,
                seed=8,
            )
            pso = PSO(cfg, dimensions=3)
            pso.run(sphere)
            for particle in pso.particles:
                self.assertTrue(np.all(np.isfinite(particle.position)))
                self.assertTrue(np.all(particle.position >= -1.0 - 1e-12), mode)
                self.assertTrue(np.all(particle.position <= 1.0 + 1e-12), mode)

    def test_algorithm_39_line_tags_present(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "pso.py").read_text(
            encoding="utf-8"
        )
        missing = [
            n for n in range(1, 29) if f"Algorithm 39, line {n}" not in source
        ]
        self.assertEqual(missing, [], f"missing Algorithm 39 line tags: {missing}")


if __name__ == "__main__":
    unittest.main()
