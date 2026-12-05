"""Unified subject-wise cross-validation engine shared by every ML and DL model.

Per outer fold: split outer-train subjects into inner-train / inner-val, fit on inner-train
(inner-val is used for DL early stopping), tune the F1 threshold on inner-val scores, then score
the outer-test subjects with the same fitted model at the default threshold, the tuned threshold, and
a threshold tuned on subject-normalized scores (`_subjnorm`, see subject_normalize).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score)

from .common import LOGGER, artifact_dir, deep_merge, fingerprint, model_grid, read_json, write_json
from .data import Dataset, build_input
from .evaluation import METRICS, classification_metrics, group_splits
from .models.registry import get_spec
from .thresholding import split_inner_subjects, tune_threshold

THRESHOLD_METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1")
TUNED_COLUMNS = tuple(f"{m}_tuned" for m in THRESHOLD_METRICS)
SUBJNORM_COLUMNS = tuple(f"{m}_subjnorm" for m in THRESHOLD_METRICS)
FOLD_INFO_COLUMNS = ("fold", "seed", "params", "n_candidates", "n_test", "threshold_default", "threshold_tuned",
                     "threshold_subjnorm", "inner_train_f1_tuned",
                     "inner_val_f1_tuned", "inner_val_ap", "fit_seconds")
SUBJECT_INFO_COLUMNS = ("subject", "fold", "n_trials", "n_target")
SEED_STD_METRICS = ("f1_tuned", "balanced_accuracy_tuned", "f1_subjnorm", "balanced_accuracy_subjnorm",
                    "roc_auc", "average_precision")
EVALUATION_VERSION = 2  # bump when the saved outputs change schema, so older finished runs are recomputed
SEED_STRIDE = 1000  # model seed of repeat s is base_seed + SEED_STRIDE * s
PARTIAL_DIR = "partial"  # per-(fold, seed) checkpoints of an unfinished run
OOF_COLUMNS = ("trial_index", "subject", "fold", "seed", "y_true", "score", "y_pred", "y_pred_tuned",
               "y_pred_subjnorm")


@dataclass(frozen=True)
class RunSpec:
    """One CV run: a registered model, an input kind (default: the model's) and an optional alignment."""

    model: str
    input: str | None = None
    align: str | None = None

    def resolved_input(self) -> str:
        return self.input or get_spec(self.model).default_input

    @property
    def run_id(self) -> str:
        parts = [self.model]
        if self.resolved_input() != get_spec(self.model).default_input:
            parts.append(self.resolved_input())
        if self.align:
            parts.append(self.align)
        return "__".join(parts)

    def validate(self) -> None:
        """Reject invalid model/input/alignment combinations before any training."""
        spec = get_spec(self.model)
        kind = self.resolved_input()
        if self.align is not None and self.align != "ea":
            raise ValueError(f"Unknown align {self.align!r}; expected None or 'ea'.")
        if kind not in spec.accepts:
            raise ValueError(f"Model '{self.model}' does not accept input '{kind}'; accepts {spec.accepts}.")
        if self.align == "ea" and kind.startswith("features"):
            raise ValueError("Euclidean alignment needs epochs; not valid for handcrafted features.")


def _split_manifest(ds: Dataset, splits) -> list[dict]:
    return [
        {"fold": k, "train_subjects": sorted(np.unique(ds.groups[tr]).tolist()),
         "test_subjects": sorted(np.unique(ds.groups[te]).tolist())}
        for k, (tr, te) in enumerate(splits, start=1)
    ]


def load_or_create_splits(config: dict, ds: Dataset) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shared GroupKFold splits persisted in cv_splits.json; a saved file that disagrees is an error."""
    splits = group_splits(np.zeros(len(ds.y)), ds.y, ds.groups, int(config["training"]["cv_folds"]))
    manifest = _split_manifest(ds, splits)
    path = artifact_dir(config) / "cv_splits.json"
    if path.exists():
        if read_json(path) != manifest:
            raise RuntimeError(f"Saved CV splits in {path} differ from the recomputed splits.")
    else:
        write_json(path, manifest)
    return splits


def _dataset_fingerprint(ds: Dataset) -> dict:
    """Cheap dataset signature: sizes plus a hash of labels and subject ids."""
    digest = hashlib.sha256(np.ascontiguousarray(np.asarray(ds.y, dtype=np.int64)).tobytes())
    digest.update("\x1f".join(map(str, ds.groups)).encode())
    return {"n_trials": int(len(ds.y)), "epochs_shape": list(ds.epochs.shape), "y_groups_sha256": digest.hexdigest()}


RUNTIME_TRAINING_KEYS = ("n_jobs", "device", "save_fold_models", "diagnostics")  # never hashed (last two: retired keys)


def n_seeds(config: dict, model_key: str) -> int:
    """Number of seed repeats: `seeds.n` for stochastic models, 1 otherwise."""
    if not get_spec(model_key).stochastic:
        return 1
    return max(1, int((config.get("seeds") or {}).get("n", 1)))


def config_hash(config: dict, spec: RunSpec, ds: Dataset) -> str:
    """Fingerprint of the run spec, relevant config, the dataset signature and the saved split manifest."""
    training = {k: v for k, v in config["training"].items() if k not in RUNTIME_TRAINING_KEYS}
    payload = {
        "evaluation_version": EVALUATION_VERSION,
        "spec": asdict(spec),
        "input": spec.resolved_input(),
        "dataset": _dataset_fingerprint(ds),
        "training": training,
        "val_fraction": config["deep_learning"]["val_fraction"],  # inner split rule used by every family
        "preprocessing": {k: v for k, v in (config.get("preprocessing") or {}).items() if k != "n_jobs"},
        "features": config.get("features"),
        "seed": config["seed"],
        "n_seeds": n_seeds(config, spec.model),
        "grid": model_grid(config, spec.model),  # resolved candidates: [{}] when tuning is off
    }
    if not get_spec(spec.model).stochastic:
        del payload["n_seeds"]  # deterministic runs keep their hash when seeds.n changes
    if get_spec(spec.model).family == "DL":
        payload["deep_learning"] = config["deep_learning"]
    if spec.model == "xdawn_riemann":
        payload["xdawn"] = config["xdawn"]
    if spec.model == "svm":
        from .models.svm import resolve_backend
        if resolve_backend(config) == "cuml":  # sklearn runs keep their earlier hash; cuML runs never reuse them
            payload["svm_backend"] = "cuml"
    split_path = artifact_dir(config) / "cv_splits.json"
    payload["splits"] = read_json(split_path) if split_path.exists() else None
    return fingerprint(payload)


def _metrics(y, pred, scores) -> dict:
    """classification_metrics; ranking metrics become NaN when only one class is present."""
    if len(np.unique(y)) == 2:
        return classification_metrics(y, pred, scores)
    out = {m: float("nan") for m in METRICS}
    out.update(_threshold_metrics(y, pred))
    return out


def _threshold_metrics(y, pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
    }


def _metric_row(y, scores, pred, pred_tuned, pred_subjnorm) -> dict:
    row = _metrics(y, pred, scores)
    row.update({f"{m}_tuned": v for m, v in _threshold_metrics(y, pred_tuned).items()})
    row.update({f"{m}_subjnorm": v for m, v in _threshold_metrics(y, pred_subjnorm).items()})
    return row


def subject_normalize(scores, groups) -> np.ndarray:
    """Robust z-score of the scores within each subject: (s - median) / IQR of that subject's own trials.

    Uses no labels. It removes the per-subject offset and scale of the decision score, so one threshold
    tuned on the inner-validation subjects transfers to new subjects (transductive: needs the test
    subject's unlabeled trials, like Euclidean Alignment).
    """
    scores = np.asarray(scores, dtype=np.float64)
    groups = np.asarray(groups)
    out = np.empty_like(scores)
    for subject in np.unique(groups):
        m = groups == subject
        q25, q50, q75 = np.percentile(scores[m], [25, 50, 75])
        out[m] = (scores[m] - q50) / max(q75 - q25, 1e-12)
    return out


def _fit_candidate(config, model, candidate, x, y, in_tr, in_val, k, device, seed_offset=0):
    """Fit one candidate (overrides deep-merged into a config copy) on inner-train; returns (est, seconds).

    `seed_offset` shifts only the model's randomness (build seed, DL seeding), never the data split.
    """
    cfg = deep_merge(config, candidate)
    cfg["seed"] = int(cfg["seed"]) + seed_offset
    if model.family == "DL":
        from .dl.estimator import seed_everything
        seed_everything(int(cfg["seed"]) + k)
    started = time.perf_counter()
    est = model.build(cfg, device).fit(x[in_tr], y[in_tr], x[in_val], y[in_val])
    return est, time.perf_counter() - started


def _select_candidate(config, model, x, y, in_tr, in_val, k, device, seed_offset=0):
    """Fit every grid candidate on inner-train and keep the best by inner-val AP (ties -> first, NaN = worst).

    Returns (estimator, candidate, n_candidates, total_fit_seconds, inner-val scores of the winner).
    """
    grid = model_grid(config, model.key)
    best = None
    total = 0.0
    for cand in grid:
        est, seconds = _fit_candidate(config, model, cand, x, y, in_tr, in_val, k, device, seed_offset)
        total += seconds
        s_val = est.score(x[in_val])
        ap = float(average_precision_score(y[in_val], s_val))
        key = -np.inf if np.isnan(ap) else ap
        if best is None or key > best[0]:
            best = (key, est, cand, s_val)
    return best[1], best[2], len(grid), total, best[3]


def _run_fold(config, model, x, y, groups, k, train, test, device, candidate=None, seed_offset=0):
    """Select (or reuse `candidate`) on inner-val, tune the threshold, score outer-test.

    The inner split always uses the base seed; `seed_offset` only changes the model seed.

    Returns (estimator, fold metric row, test scores, default predictions, tuned predictions).
    """
    in_tr_rel, in_val_rel, _ = split_inner_subjects(
        groups[train], y[train], float(config["deep_learning"]["val_fraction"]), int(config["seed"]) + k)
    in_tr, in_val = train[in_tr_rel], train[in_val_rel]
    if candidate is None:
        est, candidate, n_candidates, fit_seconds, s_val = _select_candidate(
            config, model, x, y, in_tr, in_val, k, device, seed_offset)
    else:
        est, fit_seconds = _fit_candidate(config, model, candidate, x, y, in_tr, in_val, k, device, seed_offset)
        n_candidates = 1
        s_val = est.score(x[in_val])
    t, val_f1 = tune_threshold(y[in_val], s_val, "f1")
    t_sn, _ = tune_threshold(y[in_val], subject_normalize(s_val, groups[in_val]), "f1")
    s_tr = est.score(x[in_tr])
    s_test = est.score(x[test])
    row = {
        "fold": k,
        "seed": seed_offset // SEED_STRIDE,
        "params": json.dumps(candidate, sort_keys=True),
        "n_candidates": int(n_candidates),
        "n_test": int(len(test)),
        "threshold_default": float(est.default_threshold),
        "threshold_tuned": float(t),
        "threshold_subjnorm": float(t_sn),
        "inner_train_f1_tuned": float(f1_score(y[in_tr], (s_tr >= t).astype(int), pos_label=1, zero_division=0)),
        "inner_val_f1_tuned": float(val_f1),
        "inner_val_ap": float(average_precision_score(y[in_val], s_val)),
        "fit_seconds": float(fit_seconds),
    }
    pred = (s_test >= est.default_threshold).astype(int)
    pred_tuned = (s_test >= t).astype(int)
    pred_subjnorm = (subject_normalize(s_test, groups[test]) >= t_sn).astype(int)
    row.update(_metric_row(y[test], s_test, pred, pred_tuned, pred_subjnorm))
    return est, row, s_test, pred, pred_tuned, pred_subjnorm


def _fit_fold_seed(config, model, spec, x, y, groups, k, train, test, device, candidate, seed, run_dir) -> dict:
    """Run one (fold, seed) and return everything the run summary needs, as a picklable dict."""
    est, row, s_test, pred, pred_tuned, pred_subjnorm = _run_fold(
        config, model, x, y, groups, k, train, test, device, candidate, seed * SEED_STRIDE)
    oof = pd.DataFrame({"trial_index": test, "subject": groups[test], "fold": k, "seed": seed,
                        "y_true": y[test], "score": s_test, "y_pred": pred, "y_pred_tuned": pred_tuned,
                        "y_pred_subjnorm": pred_subjnorm})
    subjects = []
    for subject in np.unique(groups[test]):
        m = groups[test] == subject
        subjects.append({"subject": subject, "fold": k, "n_trials": int(m.sum()),
                         "n_target": int(y[test][m].sum()),
                         **_metric_row(y[test][m], s_test[m], pred[m], pred_tuned[m], pred_subjnorm[m])})
    history = None
    if model.family == "DL":
        if seed == 0:  # only the seed-0 model is saved (explain reads it)
            (run_dir / "models").mkdir(exist_ok=True)
            est.save(run_dir / "models" / f"fold{k}.pt")
        hist = est.history.assign(fold=k, seed=seed)
        history = hist[["fold", "seed", *est.history.columns]]
    LOGGER.info("%s fold %d seed %d: f1_tuned=%.3f roc_auc=%.3f", spec.run_id, k, seed,
                row["f1_tuned"], row["roc_auc"])
    return {"row": row, "oof": oof, "subjects": subjects, "history": history,
            "n_params": getattr(est, "n_params", None)}


def _write_partial(path, part: dict) -> None:
    """Atomically persist one (fold, seed) result so an interrupted run resumes at the next fold."""
    temporary = path.with_name(path.name + ".tmp")
    pd.to_pickle(part, temporary)
    os.replace(temporary, path)


def run_cv(config: dict, ds: Dataset, spec: RunSpec, device: str = "auto", overwrite: bool = False) -> pd.DataFrame:
    """Run (or resume) one subject-wise CV run and return its one-row summary.

    Each finished (fold, seed) is saved under `partial/`; an interrupted run with the same config hash
    resumes from there instead of starting over. `partial/` is removed once the run completes.
    """
    spec.validate()
    model = get_spec(spec.model)
    splits = load_or_create_splits(config, ds)
    digest = config_hash(config, spec, ds)
    run_dir = artifact_dir(config) / "runs" / spec.run_id
    done_path = run_dir / "done.json"
    if not overwrite and done_path.exists() and read_json(done_path).get("config_hash") == digest:
        LOGGER.info("Skipping %s: completed run with matching config hash.", spec.run_id)
        return pd.read_csv(run_dir / "metrics.csv")
    run_json = run_dir / "run.json"
    resumable = (not overwrite and run_json.exists() and (run_dir / PARTIAL_DIR).is_dir()
                 and read_json(run_json).get("config_hash") == digest)
    if run_dir.exists() and not resumable:
        shutil.rmtree(run_dir)
    partial_dir = run_dir / PARTIAL_DIR
    partial_dir.mkdir(parents=True, exist_ok=True)
    kind = spec.resolved_input()
    write_json(run_json, {**asdict(spec), "run_id": spec.run_id, "resolved_input": kind,
                          "model_name": model.name, "family": model.family, "config_hash": digest})
    started = time.perf_counter()
    x = build_input(ds, kind, spec.align)
    y = np.asarray(ds.y).astype(int)
    groups = np.asarray(ds.groups)
    fold_rows, subject_rows, oof, histories = [], [], [], []
    n_params = None
    n_rep = n_seeds(config, spec.model)
    for k, (train, test) in enumerate(splits, start=1):
        candidate = None
        for seed in range(n_rep):
            part_path = partial_dir / f"fold{k}_seed{seed}.pkl"
            if part_path.exists():
                part = pd.read_pickle(part_path)
                LOGGER.info("%s fold %d seed %d: resumed from saved partial result", spec.run_id, k, seed)
            else:
                part = _fit_fold_seed(config, model, spec, x, y, groups, k, train, test, device,
                                      candidate, seed, run_dir)
                _write_partial(part_path, part)
            row = part["row"]
            if seed == 0:
                candidate = json.loads(row["params"])  # seeds >= 1 reuse the seed-0 choice, no search
                n_params = part["n_params"]
            fold_rows.append(row)
            oof.append(part["oof"])
            subject_rows.extend(part["subjects"])
            if part["history"] is not None:
                histories.append(part["history"])

    folds = pd.DataFrame(fold_rows, columns=[*FOLD_INFO_COLUMNS, *METRICS, *TUNED_COLUMNS, *SUBJNORM_COLUMNS])
    folds.to_csv(run_dir / "metrics_per_fold.csv", index=False)
    subject_cols = [*METRICS, *TUNED_COLUMNS, *SUBJNORM_COLUMNS]
    subjects = pd.DataFrame(subject_rows, columns=[*SUBJECT_INFO_COLUMNS, *subject_cols])
    subjects = subjects.groupby(list(SUBJECT_INFO_COLUMNS), sort=False, as_index=False)[subject_cols].mean()
    subjects.to_csv(run_dir / "metrics_per_subject.csv", index=False)
    pd.concat(oof, ignore_index=True)[list(OOF_COLUMNS)].to_csv(run_dir / "oof_predictions.csv", index=False)
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(run_dir / "history.csv", index=False)
    summary = {"model": model.name, "run_id": spec.run_id, "family": model.family, "input": kind,
               "align": spec.align, "n_params": n_params}
    numeric = folds.select_dtypes("number").columns.drop(["fold", "seed"])
    per_fold = folds.groupby("fold", sort=True)[list(numeric)].mean()  # seeds averaged within each fold
    seed0 = folds[folds["seed"] == 0].set_index("fold")
    per_fold["n_candidates"] = seed0["n_candidates"]  # search happens on seed 0 only
    per_fold["fit_seconds"] = folds.groupby("fold", sort=True)["fit_seconds"].sum()  # total cost per fold
    per_fold["inner_val_ap_select"] = seed0["inner_val_ap"]  # the chosen candidate's own inner-val AP
    for col in per_fold.columns:
        summary[f"{col}_mean"] = float(per_fold[col].mean())
        summary[f"{col}_std"] = float(per_fold[col].std(ddof=1))
    summary["n_seeds"] = n_rep
    seed_means = folds.groupby("seed")[list(SEED_STD_METRICS)].mean()
    for m in SEED_STD_METRICS:
        summary[f"{m}_seed_std"] = float(seed_means[m].std(ddof=1)) if n_rep > 1 else float("nan")
    result = pd.DataFrame([summary])
    result.to_csv(run_dir / "metrics.csv", index=False)
    write_json(done_path, {"config_hash": digest, "run_id": spec.run_id,
                           "seconds": float(time.perf_counter() - started)})  # this session only
    shutil.rmtree(partial_dir, ignore_errors=True)
    return result
