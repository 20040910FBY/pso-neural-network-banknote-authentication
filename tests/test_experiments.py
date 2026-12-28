import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.config import DATA_PATH, baseline_spec
from src.experiments import _worker_init, build_specs, main, run_one


class TestExperimentMatrix(unittest.TestCase):
    def test_suite_sizes(self):
        self.assertEqual(len(build_specs("baseline")), 1)
        self.assertEqual(len(build_specs("must")), 32)
        self.assertEqual(len(build_specs("should")), 21)
        self.assertEqual(len(build_specs("nice")), 3)
        self.assertEqual(len(build_specs("all")), 56)

    def test_every_spec_validates(self):
        for suite in ("baseline", "must", "should", "nice", "all"):
            for spec in build_specs(suite):
                spec.validate()

    def test_baseline_uses_constriction(self):
        spec = baseline_spec()
        self.assertAlmostEqual(spec.pso.alpha, 0.729)
        self.assertAlmostEqual(spec.pso.beta, 1.49445)
        self.assertAlmostEqual(spec.pso.gamma, 1.49445)
        self.assertEqual(spec.pso.delta, 0.0)
        self.assertEqual(spec.pso.epsilon, 1.0)
        self.assertEqual(spec.pso.swarm_size, 25)
        self.assertEqual(spec.pso.iterations, 20)
        self.assertEqual(spec.pso.n_informants, 5)
        self.assertEqual(spec.ann.layer_sizes, [4, 8, 1])

    def test_allocation_specs_use_500_evaluations(self):
        for spec in build_specs("must"):
            if spec.exp_id == "E3_allocation":
                self.assertEqual(
                    spec.pso.swarm_size * spec.pso.iterations, 500, spec.level
                )

    def test_informant_counts_fit_in_swarm(self):
        for spec in build_specs("should"):
            if spec.exp_id == "E8_informants":
                self.assertLessEqual(spec.pso.n_informants, spec.pso.swarm_size)

    def test_activation_encoding_adds_genes(self):
        specs = [s for s in build_specs("should") if s.exp_id == "E11_activation_encoding"]
        self.assertEqual({s.level for s in specs}, {"fixed", "encoded"})
        self.assertFalse(specs[0].ann.activation_encoding)
        self.assertTrue(specs[1].ann.activation_encoding)

    def test_evaluate_test_requires_one_spec_and_30_runs(self):
        with self.assertRaises(SystemExit):
            main(["--suite", "must", "--runs", "30", "--evaluate-test"])
        with self.assertRaises(SystemExit):
            main(["--suite", "baseline", "--runs", "2", "--evaluate-test"])

    def test_out_redirects_history_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "runs.csv"
            code = main(
                [
                    "--suite", "baseline",
                    "--runs", "1",
                    "--workers", "1",
                    "--out", str(out),
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue(out.exists())
            self.assertTrue((Path(tmp) / "history").is_dir())
            self.assertTrue((Path(tmp) / "last_run.json").exists())

    def test_multiprocessing_matches_sequential(self):
        args = (baseline_spec().to_dict(), 0, False, False, str(DATA_PATH))
        sequential = run_one(args)
        with ProcessPoolExecutor(
            max_workers=2,
            initializer=_worker_init,
            initargs=(str(DATA_PATH),),
        ) as pool:
            parallel = pool.submit(run_one, args).result()
        for key in ("train_accuracy", "val_accuracy", "train_mse", "val_mse",
                    "evaluations", "violation_rate"):
            self.assertAlmostEqual(sequential[key], parallel[key], places=12)
        self.assertEqual(sequential["history"], parallel["history"])


if __name__ == "__main__":
    unittest.main()
