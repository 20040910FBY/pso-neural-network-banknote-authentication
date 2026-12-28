"""Run the full matrix: python run_all.py --runs 30 --workers 4."""

import sys

from src.experiments import main


if __name__ == "__main__":
    argv = ["--suite", "all"] + sys.argv[1:]
    raise SystemExit(main(argv))
