"""Run-based XAI (experiment E6): explain a finished CV run from artifacts/runs/<run_id>/.

Epoch-based DL runs: Integrated Gradients + 50 ms temporal occlusion + faithfulness per outer fold.
erp_bins runs: Haufe activation pattern of the out-of-fold scores. Results go to runs/<run_id>/xai/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .common import DEFAULT_CONFIG, LOGGER, artifact_dir, load_config, read_json, setup_logging, write_json
from .cv import RunSpec, config_hash, load_or_create_splits
from .data import load_dataset
from .xai_metrics import json_safe


def explain_run(config: dict, run_id: str, device="auto") -> dict:
    """Explain one completed run and write xai/xai_summary.json plus figures; returns the summary."""
    run_dir = artifact_dir(config) / "runs" / run_id
    if not (run_dir / "run.json").exists():
        raise FileNotFoundError(f"Run {run_id!r} not found at {run_dir}.")
    if not (run_dir / "done.json").exists():
        raise FileNotFoundError(f"Run {run_id!r} at {run_dir} is not complete (no done.json).")
    info = read_json(run_dir / "run.json")
    kind = info["resolved_input"]
    if kind.startswith("features"):
        raise ValueError(f"Run {run_id!r} uses handcrafted '{kind}' input; XAI needs erp_bins or epochs.")
    if kind not in ("erp_bins", "epochs") or (kind == "epochs" and info["family"] != "DL"):
        raise ValueError(f"No XAI method for run {run_id!r} (family {info['family']}, input {kind}).")

    ds = load_dataset(config)
    spec = RunSpec(info["model"], info.get("input"), info.get("align"))
    if config_hash(config, spec, ds) != info["config_hash"]:
        raise RuntimeError(f"Run {run_id!r} was produced with a different config or dataset; re-run it first.")
    if kind == "erp_bins":
        from .explain_ml import explain_erp_run
        result = explain_erp_run(config, run_dir, info, ds)
    else:
        from .dl.explain import explain_dl_run
        result = explain_dl_run(config, run_dir, info, ds, load_or_create_splits(config, ds), device=device)
    summary = json_safe({"run_id": run_id, "model": info["model"], "model_name": info.get("model_name"),
                         "family": info["family"], "input": kind, "align": info.get("align"), **result})
    out_dir = run_dir / "xai"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "xai_summary.json", summary)
    LOGGER.info("XAI summary written to %s", out_dir / "xai_summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--run", required=True, help="Run id, i.e. the folder name under artifacts/runs/.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    if args.artifacts:
        config["paths"]["artifacts"] = str(args.artifacts)
    summary = explain_run(config, args.run, device=args.device)
    LOGGER.info("Top channels: %s | alignment: %s", summary["top_channels"], summary["alignment"])


if __name__ == "__main__":
    main()
