"""CLI to run Quantitative Explainability (XAI) for a trained Deep Learning waveform model."""
from __future__ import annotations

import argparse
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .common import DEFAULT_CONFIG, load_config, setup_logging
from .dl.explain import explain_dl_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--model", default="eegnet", choices=["eegnet", "eegnet_attention", "shallow_convnet"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "gpu", "mps"])
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    if args.artifacts:
        config["paths"]["artifacts"] = str(args.artifacts)
    explain_dl_model(config, key=args.model, device=args.device)


if __name__ == "__main__":
    main()
