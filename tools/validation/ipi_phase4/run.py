"""Run one seed per process. Invoke from the repository root with python -m."""

import argparse
import importlib
from pathlib import Path

from .common import SPEC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("suite", choices=["dimer", "pyrazine", "polymer", "orbitals"])
    parser.add_argument("seed", type=int, choices=SPEC["sampling_seeds"])
    args = parser.parse_args()
    importlib.import_module("." + args.suite, __package__).suite(args.folder, args.seed)


if __name__ == "__main__":
    main()
