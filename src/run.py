"""CLI to run one model, one experiment (E1-E4b) or all runs through the unified CV engine."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

import pandas as pd

from .common import DEFAULT_CONFIG, load_config, setup_logging
from .cv import RunSpec, run_cv
from .data import INPUT_KINDS, load_dataset
from .experiments import ALL_RUNS, EXPERIMENTS
from .models.registry import MODEL_SPECS

LOGGER = logging.getLogger(__name__)


def run(config: dict, specs: list[RunSpec], device: str = "auto", overwrite: bool = False) -> pd.DataFrame:
    """Validate all specs first, load the dataset once, then run each spec in order."""
    for spec in specs:
        spec.validate()
    ds = load_dataset(config)
    rows = []
    for spec in specs:
        LOGGER.info("Running %s", spec.run_id)
        rows.append(run_cv(config, ds, spec, device=device, overwrite=overwrite))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifacts", type=Path)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--model", choices=sorted(MODEL_SPECS))
    what.add_argument("--experiment", choices=list(EXPERIMENTS))
    what.add_argument("--all", action="store_true")
    parser.add_argument("--input", choices=list(INPUT_KINDS))
    parser.add_argument("--align", choices=["ea"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.input or args.align) and not args.model:
        parser.error("--input and --align require --model")
    setup_logging()
    config = load_config(args.config)
    if args.artifacts:
        config["paths"]["artifacts"] = str(args.artifacts)
    if args.model:
        specs = [RunSpec(args.model, args.input, args.align)]
    elif args.experiment:
        specs = EXPERIMENTS[args.experiment]
    else:
        specs = ALL_RUNS
    run(config, specs, device=args.device, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
