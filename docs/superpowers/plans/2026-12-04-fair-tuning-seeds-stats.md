# Plan: fair ML-vs-DL comparison — inner-val tuning, multi-seed, Holm + effect size

Date: 2026-12-04 · Approved by user ("oke triển khai đi") after the fairness review of the unified CV engine.
Builds on: docs/superpowers/specs/2026-12-04-unified-cv-design.md (D1–D10). This plan adds D11–D14.

## Design decisions

**D11. Equal-budget hyperparameter tuning on inner-val.** New config section `tuning`:

```yaml
tuning:
  enabled: true
  metric: inner_val_ap          # selection criterion, never a test metric
  grids:                        # each candidate = nested config overrides deep-merged into a copy of config
    lda: []                     # shrinkage="auto" already self-tunes -> single default candidate
    svm: [{training: {svm_c: 0.3}}, {training: {svm_c: 1.0}}, {training: {svm_c: 3.0}}, {training: {svm_c: 10.0}}]
    logistic_regression: [{training: {logistic_c: 0.01}}, {training: {logistic_c: 0.1}}, {training: {logistic_c: 1.0}}, {training: {logistic_c: 10.0}}]
    random_forest: [{training: {rf_min_samples_leaf: 1}}, {training: {rf_min_samples_leaf: 2}}, {training: {rf_min_samples_leaf: 5}}, {training: {rf_min_samples_leaf: 10}}]
    xdawn_riemann: [{xdawn: {n_components: 2, logistic_c: 0.1}}, {xdawn: {n_components: 2, logistic_c: 1.0}}, {xdawn: {n_components: 4, logistic_c: 0.1}}, {xdawn: {n_components: 4, logistic_c: 1.0}}]
    mlp: &dl_grid [{deep_learning: {learning_rate: 0.001, dropout: 0.25}}, {deep_learning: {learning_rate: 0.001, dropout: 0.5}}, {deep_learning: {learning_rate: 0.0003, dropout: 0.25}}, {deep_learning: {learning_rate: 0.0003, dropout: 0.5}}]
    eegnet: *dl_grid
    eegnet_attention: *dl_grid
    shallow_convnet: *dl_grid
```

- Per outer fold, each candidate is fit on inner-train and scored on inner-val; the candidate with the highest inner-val AP wins (ties → first listed). The **winning fitted model itself** is used (no refit, consistent with D1); its threshold is tuned on inner-val as before.
- An empty or missing grid, or `tuning.enabled: false`, means one candidate = the base config (today's behaviour).
- Budget is equal: at most 4 candidates per model (LDA 1, because shrinkage is analytic).
- Inner-val is now used for candidate choice, threshold and (DL) early stopping. This is documented as a limitation; the outer test is never touched.

**D12. Multiple seeds for stochastic models.** New key `seeds.n` (default 3) applies to models whose registry spec has `stochastic=True`: `random_forest` and every DL model. Deterministic models run once.
- Seed s (0-based) changes **only the model's randomness**: model build receives a config copy with `seed = base_seed + 1000*s`; DL `seed_everything(base_seed + k + 1000*s)`. The inner subject split always uses the base seed (same split for every seed and every model).
- Tuning (D11) runs on seed 0 only; seeds 1..n-1 retrain the chosen candidate.
- Outputs:
  - `metrics_per_fold.csv`: one row per (fold, seed) with new columns `seed` and `params` (JSON of the chosen overrides, `{}` for base), `n_candidates`.
  - `metrics.csv`: `<col>_mean` / `<col>_std` are computed over folds after averaging seeds within each fold (std stays "across folds", comparable with deterministic models). New columns `<m>_seed_std` for m in (f1_tuned, balanced_accuracy_tuned, roc_auc, average_precision): std (ddof=1) across seeds of the per-seed CV means; NaN when n_seeds = 1. New column `n_seeds`.
  - `metrics_per_subject.csv`: one row per subject, metrics averaged over seeds (Wilcoxon input unchanged in shape).
  - `oof_predictions.csv`: new column `seed`, one block per seed. Consumers (src/explain_ml.py) must filter to `seed == 0`.
  - DL: `models/fold{k}.pt` is the seed-0 model (explain unchanged); other seeds are not saved. `history.csv` gains a `seed` column.

**D13. Statistics.** `wilcoxon.csv` gains `median_diff`, `effect_size_rb` (matched-pairs rank-biserial: (R+ − R−)/(R+ + R−) over non-zero differences, sign = run_b better) and `p_holm` (Holm–Bonferroni across the metrics tested in that file). Summary tables report `<m>_seed_std` where present.

**D14. EEGNet kernel length.** `deep_learning.eegnet.kern_length: 125` (= half of 250 Hz, as in the EEGNet paper's sfreq/2 rule; 64 was the 128 Hz value).

**Hash.** `config_hash` adds the model's resolved grid (list of candidates, or `[]`), `tuning.enabled`, `tuning.metric`, and `n_seeds` if the model is stochastic. Changing a grid of another model must not invalidate this run.

**Tests.** Unit tests that load `configs/config.yaml` should set `config["tuning"]["enabled"] = False` and `config["seeds"]["n"] = 1` unless they test D11/D12, to keep the suite fast.

## Global constraints
- `.venv/bin/python -m unittest discover -s tests` must pass after every task (currently 63 OK).
- Never select, tune or threshold on outer-test data.
- English only in code, notebook and README. Stage only files you changed (untracked output/, reports/, tmp/ stay untouched). Do not push.
- Commit messages end with a blank line then `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

### Task 1: Holm correction and effect size in Wilcoxon (D13)

**Files:** Modify `src/compare.py` (paired_wilcoxon, WILCOXON_COLUMNS, run), `tests/test_compare.py`.

- [ ] Add `median_diff` and `effect_size_rb` to `paired_wilcoxon`'s dict (NaN when no non-zero differences).
- [ ] In `run`, after building the Wilcoxon frame, add `p_holm` (Holm step-down over non-NaN p-values, monotone, capped at 1; NaN stays NaN). Implement in a small pure function `holm(pvalues) -> list[float]`.
- [ ] Tests: `holm` on a known vector (e.g. [0.01, 0.04, 0.03, NaN] → [0.03, 0.06, 0.06, NaN]); rank-biserial = 1.0 when run_b better for every subject, −1.0 when worse; columns present in wilcoxon.csv.
- [ ] Commit: `feat: add Holm-corrected p-values and rank-biserial effect size to Wilcoxon`.

### Task 2: Equal-budget inner-val hyperparameter tuning (D11, D14)

**Files:** Modify `configs/config.yaml` (add `tuning`, set eegnet kern_length 125), `src/cv.py` (candidate loop in `_run_fold`, hash), `src/common.py` only if config validation needs the new keys, `tests/test_cv.py` and other tests that load config (disable tuning there).

- [ ] Add `deep_merge(base, overrides) -> dict` (returns a new dict, no mutation) — put it in `src/common.py` or `src/cv.py`.
- [ ] Add `model_grid(config, model_key) -> list[dict]` returning `[{}]` when tuning disabled or grid empty/missing.
- [ ] `_run_fold`: for each candidate build with `deep_merge(config, cand)`, fit on inner-train with inner-val, compute inner-val AP; keep the best estimator (ties → first). Row gains `params` (JSON, sorted keys) and `n_candidates`; `fit_seconds` = total over candidates. DL seeding per candidate stays `seed_everything(seed + k)` before each fit.
- [ ] Extend `config_hash` per the Hash rule above.
- [ ] Add `params`, `n_candidates` to `FOLD_INFO_COLUMNS` (after `fold`); keep summary aggregation numeric-only (skip non-numeric columns when computing `_mean/_std`).
- [ ] Tests: with a synthetic dataset and a 2-candidate grid for `logistic_regression` where one candidate is clearly worse on inner-val (e.g. `logistic_c: 1e-6`), the chosen `params` in every fold is the better one; changing that model's grid triggers rerun while changing another model's grid does not; `tuning.enabled: false` gives `n_candidates == 1` and `params == "{}"`.
- [ ] Commit: `feat: tune hyperparameters on inner-validation with an equal budget per model`.

### Task 3: Multiple seeds for stochastic models (D12)

**Files:** Modify `src/models/registry.py` (`ModelSpec.stochastic: bool = False`; True for random_forest and all DL), `configs/config.yaml` (`seeds: {n: 3}`), `src/cv.py` (seed loop, outputs, hash), `src/explain_ml.py` (filter oof to seed 0), `src/notebook.py` if it displays per-fold tables (keep working), `tests/test_cv.py`, `tests/test_compare.py`/`tests/test_explain.py` (still pass).

- [ ] In `run_cv`, loop seeds s in range(n) for stochastic models (n=1 otherwise). Seed 0 runs the D11 candidate search; seeds ≥1 reuse the chosen candidate (pass it in; no search). Model config copy gets `seed = base + 1000*s`; inner split keeps the base seed.
- [ ] Outputs exactly as D12. Only seed-0 DL models saved as `models/fold{k}.pt`.
- [ ] Hash includes `n_seeds` for stochastic models only (deterministic runs keep their hash when `seeds.n` changes).
- [ ] Tests: random_forest with n=2 on synthetic data → per-fold file has 2×folds rows with seeds {0,1}, metrics.csv has `n_seeds == 2` and finite `f1_tuned_seed_std`, per-subject file has one row per subject, oof has a `seed` column; lda with n=2 → n_seeds 1, `_seed_std` NaN; changing `seeds.n` reruns random_forest but skips lda.
- [ ] Commit: `feat: repeat stochastic models over seeds and report seed variability`.

### Task 4: Docs, notebook, compare tables, smoke

**Files:** `README.md`, `notebooks/main.ipynb` (markdown only + show `_seed_std`, `p_holm`, `effect_size_rb` if helpers select columns), `src/notebook.py` (EXPERIMENT_COLUMNS: add seed-std columns when present), `src/compare.py` if tables drop new columns.

- [ ] README: describe D11–D14 briefly (tuning grid, seeds, Holm/effect size, kern_length) and the compute cost (DL ≈ 4 candidates + 2 extra seeds = 6 fits per fold; set `tuning.enabled: false` / `seeds.n: 1` for a quick run).
- [ ] Notebook E5 markdown: mention Holm and effect size; Limitations note that inner-val is used for tuning, threshold and early stopping.
- [ ] Smoke on synthetic artifacts with real config but `deep_learning.max_epochs: 2` via a temp config: `src.run --experiment E1`, `--model eegnet`, then `src.compare`; check metrics columns and wilcoxon columns.
- [ ] Commit: `docs: document tuning, seeds and corrected statistics`.
