# PROTOCOL — F21BC coursework

Frozen: **2026-11-20**. Do not change these decisions after the main runs
start; if something must change, record it here with a date and a reason.

## 1. Task and deadline

- F21BC Biologically-Inspired Computation coursework, 40% of the course mark.
- Deadline: **2026-11-27, 15:30 local time**.
- Pair-based; the pair is registered on Canvas.

## 2. Data and splits

| Item | Value |
|---|---|
| Dataset | UCI Banknote Authentication (ID 267), 1,372 rows × (4 features + label) |
| Features | variance, skewness, curtosis, entropy (wavelet-transformed image) |
| Labels | 0 = genuine (762), 1 = forged (610) |
| Outer split | stratified 70/30, seed **2026** |
| Training / test | 960 / 412 |
| Training classes | 533 / 427 |
| Test classes | 229 / 183 |
| Inner split | 70/30 of the 960 training rows, seed **2027** |
| Fit / validation | 672 / 288 |
| Fit classes | 373 / 299 |
| Validation classes | 160 / 128 |
| Standardisation | z-score, **fitted on the 672 fit rows only** |

The test set is **never** used to compare particles, choose a configuration,
or select a run. It is evaluated once, after the final configuration is frozen.

## 3. Baseline (one-factor-at-a-time reference)

| Parameter | Value | Justification |
|---|---|---|
| Architecture | 4-8-1; tanh hidden; logistic output; threshold 0.5 | week 2 BP p.16; binary output must be logistic |
| α (inertia) | **0.729** | Clerc & Kennedy (2002) constriction-equivalent |
| β, γ, δ | **1.49445, 1.49445, 0.0** | Clerc & Kennedy (2002); δ = 0 is common (Luke p.60) |
| ε (step) | 1.0 | Luke p.60 |
| Swarm / iterations | 25 / 20 (= 500 evaluations) | brief p.4 example budget |
| Informants | k = 5, fixed at run start, self included | week 7 p.16; García-Nieto & Alba (2011) find 5–8 stable |
| Position bounds | [-5, 5], clamp | avoid sigmoid/tanh saturation |
| Initial position | U(-1, 1) | week 1 GD p.36 |
| Initial velocity | U(-1, 1) (10% of the search range) | week 7 p.52 |
| Velocity clamp | none in the main study | avoid confounding with ε |
| Activation genes | off | core specification; E11 tests on/off |
| Seeds | 0–29, shared across configurations | common random numbers |

### Why the baseline is not α = 0.9, β = γ = 2

The week 7 slide's rule of thumb is β + γ + δ = 4, which pairs with the classic
c₁ = c₂ = 2. A 3-seed, 500-evaluation smoke test on this dataset showed that
this combination is unstable **without velocity clamping**:

| Baseline | Train accuracy | Validation accuracy | Bound-violation rate |
|---|---:|---:|---:|
| α = 0.9, β = γ = 2 | 0.9514 | 0.9653 | 0.1001 |
| α = 0.729, β = γ = 1.49445 | 0.9697 | 0.9850 | 0.0204 |

The constriction-equivalent values are therefore used as the baseline; the
(2, 2, 0) combination remains as a comparison level in E4. The smoke test is
an implementation/stability check, not a reported experiment: the student
must re-run the pilot and all reported experiments themselves.

## 4. Response variables (pre-registered)

| Role | Variable | Why |
|---|---|---|
| Primary | **validation accuracy** | model selection without touching test data |
| Co-primary | **training MSE** | continuous signal when accuracy hits a plateau |
| Secondary | success rate (fraction of runs at 1.000 train accuracy) | exposes the ceiling |
| Secondary | evaluations to 99% (from the per-iteration trace) | convergence speed |
| Diagnostic | bound-violation rate | tells us whether boundary handling can matter |
| Diagnostic | wall time | runtime sanity |

Reported fitness is accuracy; MSE is only a documented tie-break in personal
and global best updates. An accuracy-only vs accuracy+MSE ablation is **not**
part of the main matrix; report it as a limitation rather than claiming it
was run.

## 5. Statistics

- 30 independent runs per configuration, seeds 0–29.
- Report mean, SD, median, IQR and a 95% bootstrap CI (2,000 resamples).
- Normality: Shapiro–Wilk. Homoscedasticity: Levene.
- Omnibus: Kruskal–Wallis per experiment.
- Post-hoc: Dunn's test with Holm correction within each experiment family.
- Effect size: Cliff's delta.
- Do not use a t-test/ANOVA as the primary test; the accuracy distributions
  are bounded and often non-normal.
- Methodological reference: Derrac et al. (2011).

## 6. Test-set rule

1. Select the final configuration by mean **validation** accuracy over 30 runs.
2. Freeze the configuration (date/time recorded in `results/last_run.json`).
3. Run `--evaluate-test` once for that configuration, with 30 seeds.
4. Report the test mean ± SD, precision, recall, F1 and the confusion matrix.
5. Never change the configuration after seeing the test result. If the result
   is disappointing, report it as-is and discuss it as a limitation.

### Frozen final configuration (2026-11-20)

| Item | Value |
|---|---|
| exp_id / level | **E12_budget / N25_T40** |
| Architecture | 4-8-1, tanh hidden, logistic output |
| Swarm x iterations | 25 x 40 = **1000 evaluations** |
| Mean validation accuracy | **0.9928** (SD 0.0053, n=30) |
| Selection rule | highest mean validation accuracy; ties by lower training MSE |
| Final test output | `results/final_test/runs.csv` (run once) |

**Pipeline check (not the final result).** Before freezing, an
`--evaluate-test` run was made on `E5_alpha / alpha0.729` (30 seeds); its
outputs are in `results/pipeline_check_E5/`. It was **not** used to choose the
final configuration. The report must disclose it in the limitations and must
not present its 0.9710 +/- 0.0146 test accuracy as the final result.

## 7. Experiment matrix (56 configurations × 30 runs)

| ID | Factor | Levels |
|---|---|---|
| E1 | hidden widths (tanh) | 4, 8, 16, 32, 8×8, 16×16 |
| E2 | hidden activation (width 8) | logistic, tanh, relu |
| E3 | budget allocation (500 evals) | 5×100, 10×50, 25×20, 50×10, 100×5 |
| E4 | β/γ/δ balance | 11 combinations, including (2,2,0) and (1.494,1.494,0) |
| E5 | inertia α | 0.4, 0.6, 0.729, 0.9 |
| E6 | step ε | 0.5, 1.0, 1.5 |
| E7 | boundary | clamp, reject, reflect, reset |
| E8 | informants | k = 1, 3, 5, 8, 24 × fixed / resampled |
| E9 | initialisation | U(±1), U(±0.5), Xavier |
| E10 | standardisation | on, off |
| E11 | activation encoding | fixed, encoded (one hidden layer, one gene) |
| E12 | budget robustness | 250, 500, 1000 evaluations |

## 8. Runtime and determinism

- Every run has a fixed PSO seed; the split seeds are fixed above.
- The same seed must reproduce bit-identical `runs.csv` rows (tested).
- Multiprocessing splits whole runs across workers; it does not change results.
- Expected runtime: roughly 2–5 minutes for 1,680 runs with 4 workers on a
  modern laptop; measure with `--limit` first.

## 9. AI-use note

The brief allows generative AI for implementation but **not** for writing the
report or carrying out the experimental work. See `ai_usage_log.md` for the
exact prompts, the files generated by Claude Code, and the corrections made.
The student must:

- read and understand every line of submitted code;
- run the final experiments themselves;
- write the report themselves;
- document the AI use in the report appendix.

## 10. Post-freeze change log

| Date | Change | Why |
|---|---|---|
| 2026-11-20 | Baseline changed from α=0.9/β=γ=2 to α=0.729/β=γ=1.49445 | 3-seed pilot: the lecture-style values explode without velocity clamping |
| 2026-11-20 | `PSO.run()` re-seeds from `cfg.seed` | a run is reproducible regardless of prior inspection |
| 2026-11-20 | Pilot table re-measured with the final code | the re-seed changed the random stream |
| 2026-11-20 | Analysis adds Shapiro–Wilk, Levene, evaluations-to-99 and a final-test summary | the protocol promised them |
| 2026-11-20 | E11 uses a single hidden layer (one gene) | true one-factor-at-a-time around the baseline |
| 2026-11-20 | `--out` redirects `history/` and `last_run.json`; `--evaluate-test` requires one spec and 30 runs | prevent overwriting the real run and prevent test-set leakage |

Re-freeze this file before starting the final 30-run study; do not edit it
during the study.
