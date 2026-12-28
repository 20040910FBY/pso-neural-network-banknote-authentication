# F21BC Coursework — PSO-Trained Neural Networks

This repository archives a biologically inspired computation coursework project on the UCI Banknote Authentication dataset. A particle swarm optimisation (PSO) algorithm searches the weights, biases and, in one experiment, activation choices of a small multi-layer perceptron. The controlled study compares network architectures, swarm-size/iteration allocations, acceleration coefficients, activations, initialisation, boundary handling, informant strategies and evaluation budgets.

## Contents

| Path | Description |
|---|---|
| `report/F21BC-report-v22-anonymized.pdf` | Anonymous rebuild of the latest traceable compiled report (`_build_v22_20261122`) |
| `report/source/` | LaTeX source and figures used for that rebuild (`main.tex` author line anonymized) |
| `src/` | Final submitted implementation: ANN, PSO, fitness mapping, experiment matrix, analysis and final selection |
| `tests/` | Unit tests from the working project, included to support reproducibility |
| `data/data_banknote_authentication.txt` | UCI Banknote Authentication data, 1,372 rows |
| `results/` | Formal experiment results from the submitted code package |
| `PROTOCOL.md`, `SUBMISSION_NOTES.md` | Frozen study protocol and the original code-package notes |
| `requirements.txt`, `run_all.py` | Runtime pins and full-matrix entry point |

## Report version

The report is the **latest traceable compiled version found in the working archive (v22 build)**. It was selected for publication as a representative snapshot; it has not been verified as the exact final Canvas submission. The build information is retained in the source and in the root workspace release notes. No result in the report was edited during anonymization: only the author line was replaced with `Anonymous authors`, and the PDF was recompiled from that source.

## Run the checks

The recorded environment is Python 3.14 with NumPy, SciPy and Matplotlib pinned in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t .
```

## Reproduce the study

The full experiment matrix is 56 configurations × 30 runs. From the repository root:

```bash
python run_all.py --runs 30 --workers 4
python -m src.analysis
python -m src.select_final
```

The formal outputs are already included under `results/`. The final frozen configuration (`E12_budget / N25_T40`) was evaluated on the test set once; its outputs are preserved under `results/final_test/`. Do not rerun or retune against that test set unless reproducing the whole study from scratch. See `SUBMISSION_NOTES.md` for the detailed output map and the protocol in `PROTOCOL.md` for the pre-specified decisions.

## Data attribution

The included dataset is UCI Machine Learning Repository, *Banknote Authentication* (dataset ID 267), originally contributed by Volker Lohweg. Source: <https://archive.ics.uci.edu/dataset/267/banknote+authentication>. The data file is redistributed here for reproducibility with attribution; consult the UCI source for its terms.

## Public-release notes

- These are public-release derivatives. The authors' names and student identifiers were removed from the report. Authoring metadata was cleared from rebuilt files. The original submission copies remain untouched outside this repository.
- Virtual environments, caches, superseded report builds, smoke/pilot outputs, the course brief, lecture materials, the signing sheet and the raw AI-use working log are not included.
- `SUBMISSION_NOTES.md` is the author's original code-package note retained as technical documentation. It is not a copy of the course brief.

Unless a separate licence is provided, no permission is granted to reuse the coursework itself. Cited publications and the UCI dataset remain subject to their own terms.
