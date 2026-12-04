"""Combined CLI to train one or all Deep Learning models and aggregate DL results."""
from __future__ import annotations

import argparse
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .common import DEFAULT_CONFIG, load_config, setup_logging
from .compare_dl import run as compare_dl_run
from .dl.models import DL_MODEL_SPECS
from .dl.training import train_dl_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--model", choices=sorted(DL_MODEL_SPECS))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "gpu", "mps"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    if args.artifacts:
        config["paths"]["artifacts"] = str(args.artifacts)
    keys = [args.model] if args.model else list(DL_MODEL_SPECS)
    for key in keys:
        train_dl_one(config, key, device=args.device, resume=args.resume, overwrite=args.overwrite)
    if not args.model:
        compare_dl_run(config)


if __name__ == "__main__":
    main()
