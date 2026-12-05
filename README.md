# Single-Trial EEG Oddball Classification: Machine Learning vs Explainable Deep Learning

Computational Neuroscience mini-project (Group 12). All numbers below come from the executed notebook
[`notebooks/results_training.ipynb`](notebooks/results_training.ipynb) (full run: 42 subjects, 20 runs); the section
numbers (§) refer to that notebook. The code that produces them is in [`notebooks/main.ipynb`](notebooks/main.ipynb) and `src/`.

---

## 1. Task

In an auditory/visual **oddball** experiment a participant sees a stream of frequent **Standard** stimuli and rare
**Target** stimuli that they must attend to. Targets evoke a **P300**, a positive parietal deflection around
300–600 ms after the stimulus. On a single trial this response is buried in background EEG and artifacts.

**Goal:** classify every single EEG trial as *Standard* (label `0`) or *Target* (label `1`) **on subjects the model has
never seen**, compare classical machine learning (ML) with deep learning (DL), and check what the deep models learn.

### Research questions
- **RQ1:** What is the best single-trial Standard-vs-Target performance, and which inputs and decision thresholds
  achieve it?
- **RQ2:** Does DL outperform ML across subjects, with and without Euclidean Alignment (EA)?
- **RQ3:** Is the DL model explainable: does it rely on the brain activity that separates the two conditions?

### Data
- **Nencki–Symfonia EEG/ERP dataset** ([GigaDB 100990](http://gigadb.org/dataset/100990), Dzianok et al., 2022), mirror
  [`duylplsn/oddball`](https://huggingface.co/datasets/duylplsn/oddball) (BIDS).
- 42 healthy adults, 30 scalp channels. Events: `S5`/standard → 0, `S6`/target → 1; distractors and response markers
  are excluded.
- After preprocessing: **23,221 trials** (19,961 Standard = 86.0 %, 3,260 Target = 14.0 %), each a 30-channel ×
  1.2 s epoch (−200 to 1000 ms, 250 Hz).
- Challenges: low single-trial SNR, 1 : 6 class imbalance, large differences between subjects.

---

## 2. Method

### Preprocessing (§1–2)
MNE-Python, per recording: 30-channel montage → 50 Hz notch → 0.5–30 Hz band-pass → resample to 250 Hz →
FastICA (20 components; ocular components found with Fp1/Fp2 as EOG proxies) → common average reference → epochs
−0.2 to 1.0 s with baseline correction → rejection of epochs with peak-to-peak > 150 µV or flat < 0.1 µV.
95.0 % of the binary events are kept.

### Inputs
| Input | Content | Size |
|---|---|---|
| `features` | band power, spectral/amplitude entropy, db4 wavelet statistics, P300 window statistics per channel + Fz/Cz/Pz average | 785 |
| `features_p300` | P300 window statistics only | 155 |
| `features_p300_power` | P300 statistics + band power | 275 |
| `erp_bins` | mean amplitude in 20 bins of 50 ms × 30 channels | 600 |
| `epochs` | raw epoch 0–1000 ms | 30 × 251 |

**Euclidean Alignment (`__ea`)** whitens each subject's epochs with that subject's mean spatial covariance (no labels).
It uses the unlabeled test-subject data, so it is transductive.

### Models (§5–6)
- **Classical ML:** LDA (Ledoit-Wolf shrinkage), logistic regression (L2), SVM (RBF), random forest,
  xDAWN spatial filters + Riemannian tangent space + logistic regression.
- **Deep learning (PyTorch):** MLP on the 785 features; EEGNet, ShallowConvNet and EEGNet with temporal attention on
  raw epochs.

### Evaluation protocol (§4)
- **Subject-wise 5-fold cross-validation** (GroupKFold, the same folds for every model): test subjects are never seen
  in training.
- Inside each training fold, 20 % of the subjects form an inner-validation set used for hyperparameter choice
  (4 candidates per model, by inner-val average precision), DL early stopping and the decision threshold.
  The outer test fold is never used for any choice.
- Random forest and DL models are repeated with 3 seeds.
- **Three decision thresholds:** *default* (0.5 / 0), *tuned* (F1-optimal on inner-val) and *subjnorm* (scores
  z-scored per subject with median/IQR, then a tuned threshold; transductive like EA).
- Metrics: Target F1, balanced accuracy, ROC-AUC, average precision (AP). A majority-class baseline gives F1 = 0,
  balanced accuracy = 0.5, ROC-AUC = 0.5, AP = 0.14.
- Statistics: paired Wilcoxon signed-rank tests over the 42 subjects with Holm correction; subject-level bootstrap
  95 % confidence intervals (2000 resamples).

---

## 3. Results

### All runs (§5.6, §6.5; mean ± SD over the 5 outer folds)

| Group | Run | F1 default | F1 tuned | F1 subjnorm | Bal. acc. tuned | ROC-AUC | AP |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| ML | `lda` | 0.589 ± 0.034 | 0.604 ± 0.069 | 0.680 | 0.779 | 0.903 ± 0.018 | 0.680 ± 0.071 |
| ML | `logistic_regression` | 0.591 ± 0.049 | 0.606 ± 0.072 | 0.692 | 0.780 | 0.905 ± 0.017 | 0.681 ± 0.079 |
| ML | `svm` | 0.595 ± 0.051 | 0.547 ± 0.121 | 0.683 | 0.749 | 0.896 ± 0.015 | 0.677 ± 0.033 |
| ML | `random_forest` | 0.459 ± 0.067 | 0.476 ± 0.144 | 0.619 | 0.717 | 0.869 ± 0.015 | 0.586 ± 0.024 |
| ML | `lda__features_p300` | 0.539 ± 0.034 | 0.568 ± 0.056 | 0.608 | 0.758 | 0.873 ± 0.025 | 0.607 ± 0.064 |
| ML | `lda__features_p300_power` | 0.589 ± 0.060 | 0.615 ± 0.075 | 0.678 | 0.778 | 0.906 ± 0.021 | 0.687 ± 0.075 |
| ML | `lda__erp_bins` | 0.653 ± 0.051 | 0.675 ± 0.051 | 0.696 | 0.812 | 0.915 ± 0.020 | 0.727 ± 0.072 |
| ML | `svm__features_p300` | 0.558 ± 0.035 | 0.561 ± 0.062 | 0.603 | 0.748 | 0.871 ± 0.029 | 0.617 ± 0.061 |
| ML | `svm__features_p300_power` | 0.603 ± 0.026 | 0.587 ± 0.098 | 0.684 | 0.769 | 0.900 ± 0.017 | 0.689 ± 0.038 |
| ML | `svm__erp_bins` | 0.672 ± 0.035 | 0.662 ± 0.069 | 0.699 | 0.786 | 0.922 ± 0.013 | 0.756 ± 0.043 |
| ML | `lda__erp_bins__ea` | 0.651 ± 0.053 | 0.676 ± 0.076 | 0.694 | 0.802 | 0.919 ± 0.021 | 0.752 ± 0.057 |
| ML | `xdawn_riemann` | 0.629 ± 0.052 | 0.660 ± 0.071 | 0.707 | 0.789 | 0.921 ± 0.022 | 0.739 ± 0.055 |
| ML | `xdawn_riemann__ea` | 0.648 ± 0.024 | 0.674 ± 0.076 | **0.713** | 0.803 | 0.930 ± 0.017 | 0.769 ± 0.046 |
| DL | `mlp` | 0.570 ± 0.060 | 0.613 ± 0.069 | 0.489 | 0.785 | 0.907 ± 0.015 | 0.706 ± 0.045 |
| DL | `eegnet` | 0.688 ± 0.052 | 0.723 ± 0.050 | 0.654 | **0.835** | 0.944 ± 0.015 | 0.791 ± 0.048 |
| DL | `eegnet__ea` | 0.704 ± 0.049 | **0.727 ± 0.087** | 0.670 | 0.831 | **0.950 ± 0.016** | **0.822 ± 0.053** |
| DL | `shallow_convnet` | 0.706 ± 0.065 | 0.713 ± 0.062 | 0.664 | 0.834 | 0.942 ± 0.015 | 0.788 ± 0.073 |
| DL | `shallow_convnet__ea` | **0.725 ± 0.050** | 0.704 ± 0.081 | 0.664 | 0.824 | 0.943 ± 0.018 | 0.810 ± 0.056 |
| DL | `eegnet_attention` | 0.635 ± 0.069 | 0.650 ± 0.047 | 0.621 | 0.795 | 0.918 ± 0.024 | 0.726 ± 0.073 |
| DL | `eegnet_attention__ea` | 0.668 ± 0.040 | 0.693 ± 0.085 | 0.633 | 0.817 | 0.930 ± 0.019 | 0.779 ± 0.052 |

Per-algorithm figures (ROC/PR per fold, confusion matrices at the three thresholds, per-subject results, DL learning
curves) are in §5.1–5.5 and §6.1–6.4.

### Best ML vs best DL (§7)
The best run of each family is chosen by inner-validation AP: **`xdawn_riemann__ea`** (ML) and **`eegnet__ea`** (DL).
Paired Wilcoxon test over the 42 test subjects (per-subject values):

| Metric | xDAWN + Riemann + EA | EEGNet + EA | DL better in | p (Holm) |
|---|:-:|:-:|:-:|:-:|
| F1 tuned | 0.663 | 0.714 | 36 / 42 | 2.5 × 10⁻⁶ |
| Balanced accuracy tuned | 0.803 | 0.831 | 30 / 42 | 3.8 × 10⁻⁵ |
| ROC-AUC | 0.930 | 0.951 | 38 / 42 | 1.0 × 10⁻⁸ |
| AP | 0.779 | 0.833 | 37 / 42 | 7.8 × 10⁻⁸ |

Subject-level bootstrap 95 % CI of AP: EEGNet + EA 0.833 [0.787, 0.871], xDAWN + EA 0.779 [0.733, 0.821].

### Pre-planned contrasts (§7, Holm-corrected over all 40 tests)
| Question | Comparison | Result |
|---|---|---|
| Learned from raw EEG vs handcrafted features | `mlp` → `eegnet` | EEGNet better on all 4 metrics (35–36 / 42 subjects, p ≤ 0.0007) |
| Neural vs linear classifier on the same features | `logistic_regression` → `mlp` | no significant difference (p ≥ 0.40) |
| Temporal attention | `eegnet` → `eegnet_attention` | attention is **worse** on all 4 metrics (better in only 6–9 / 42, p ≤ 0.0003) |
| Features vs ERP time bins | `svm` → `svm__erp_bins` | F1 tuned +0.106 (32 / 42, p = 0.0014); other metrics n.s. |
| Features vs ERP time bins | `lda` → `lda__erp_bins` | F1 tuned +0.076, n.s. after correction (p = 0.31) |
| EA effect | 5 models with / without `__ea` | no significant effect for any model (all p ≥ 0.24) |

### Explainability and brain mapping (§8–9)
- **Cluster permutation test, Target − Standard (42 subjects):** a positive centro-parietal cluster from 292 to
  1000 ms (C3, CP1, Pz, P3, P4, O1/O2, Cz, …; p = 0.001), a negative frontal cluster from 132 to 1000 ms (p = 0.001)
  and an early fronto-central positive cluster from 124 to 360 ms (p = 0.003).
- **LDA on ERP bins (Haufe activation pattern):** peak at **Pz, 525 ms**; top channels Pz, P8, CP2. Agreement with
  the |Target − Standard| ERP map: Spearman 0.94, cosine 0.99, P300-window enrichment 1.45.
- **EEGNet + EA (Integrated Gradients on held-out folds):** peak at **484 ms**; top channels P8, Pz, P3, C3, Fz.
  Agreement with the ERP map: Spearman 0.52, Pearson 0.61, cosine 0.80, P300-window enrichment 1.40.
- **Temporal occlusion:** masking 50 ms windows hurts ROC-AUC most at 450–500 ms and at 250–275 ms.
- **Faithfulness:** masking the 10 % / 20 % most attributed channel-time cells lowers ROC-AUC by 0.064 / 0.116
  (AP by 0.21 / 0.34); masking the same number of random cells lowers it by only 0.001 / 0.003.
- §8 also shows the first-layer spatial filters of EEGNet as scalp maps.

---

## 4. Answers to the research questions

**RQ1 — Best single-trial performance.**
EEGNet with Euclidean Alignment reaches **ROC-AUC 0.950 ± 0.016, AP 0.822 ± 0.053, F1 0.727 and balanced accuracy
0.831** at the tuned threshold on unseen subjects (majority baseline: AP 0.14, balanced accuracy 0.5).
- **Inputs:** raw epochs (CNNs) > 50 ms ERP time bins > all 785 handcrafted features > P300-only features. The
  temporal course of the ERP over all channels carries more information than summary statistics of the P300 window;
  P300 features alone are the weakest input (ROC-AUC ≈ 0.87).
- **Thresholds:** the default threshold is not optimal under 1 : 6 imbalance; the inner-val tuned threshold raises
  F1 for most runs. The per-subject normalized threshold raises F1 of every classical model by 0.02–0.14 (best ML F1:
  xDAWN + EA 0.713), but lowers F1 of every DL model (EEGNet + EA 0.727 → 0.670), whose scores are already comparable
  across subjects. So the best threshold depends on the model family: *tuned* for DL, *subjnorm* for ML (subjnorm and
  EA need the unlabeled data of the test subject).

**RQ2 — Does DL beat ML?**
**Yes.** The best DL model (EEGNet + EA) beats the best ML model (xDAWN + Riemann + EA) for most subjects on all four
metrics (30–38 of 42, Holm p < 10⁻⁴). The gain comes from **learning from
raw epochs**: EEGNet beats the MLP on the same trials, while the MLP is no better than logistic regression on the
handcrafted features. The same ordering holds **without EA**: EEGNet AP 0.791 and ROC-AUC 0.944 vs the best ML run without EA, SVM on ERP bins, 0.756 and 0.922 (fold means).
EA itself gives small, consistent-looking gains for EEGNet, EEGNet + attention and xDAWN, but none is significant
across subjects after Holm correction. Not every DL model wins: the MLP on features is at ML level, and temporal
attention makes EEGNet significantly worse.

**RQ3 — Is the DL model explainable?**
**Largely yes.** Integrated Gradients of EEGNet + EA peak at 484 ms over parietal channels (Pz, P3, P8), inside the
P300 window and the centro-parietal cluster found by the model-free permutation test; occlusion confirms the
450–500 ms window as the most important. The attributions are **faithful**: removing the top 10 % of attributed cells
costs 50× more ROC-AUC than removing random cells. The alignment with the group ERP difference map is moderate
(Spearman 0.52), lower than for the linear LDA pattern (0.94): EEGNet also uses an earlier window (250–275 ms,
N2/P3a period) and fronto-central channels (C3, Fz), consistent with the early fronto-central and frontal clusters of
the permutation test. The model therefore relies on physiologically meaningful P300 activity, but not only on it.

---

## 5. Repository

```text
configs/config.yaml          # all settings (preprocessing, features, models, CV, tuning, seeds)
notebooks/
  main.ipynb                 # the pipeline: data, preprocessing, one block per algorithm, comparison, XAI, mapping
  results_training.ipynb     # main.ipynb with the outputs of the full run (source of every number above)
src/
  preprocess.py, qc.py, features.py, data.py         # data and features
  models/, dl/                                       # ML and DL models, DL training and attribution
  cv.py, evaluation.py, thresholding.py, experiments.py   # CV engine, metrics, thresholds, run definitions
  run.py, compare.py, explain.py, mapping.py, run_figures.py   # command-line entry points
  notebook.py                                        # notebook display helpers
tests/                       # unit tests on a synthetic dataset
```

Reproducing locally (outputs go to `artifacts/`):

```bash
python -m pip install -r requirements-dl.txt
python -m src.preprocess --resume --raw-dir ./temp_raw
python -m src.features
python -m src.run --all --device auto
python -m src.compare
python -m src.explain --run lda__erp_bins
python -m src.explain --run eegnet__ea --device auto
python -m src.mapping
python -m src.run_figures
python -m unittest discover -s tests
```

Each run writes `artifacts/runs/<run_id>/` (metrics per fold and per subject, out-of-fold predictions, figures, DL
models and XAI); `artifacts/comparison/` holds the experiment tables, Wilcoxon tests, contrasts and bootstrap CIs.

## 6. Limitations
- EA and the *subjnorm* threshold use the unlabeled data of the test subject (offline, transductive); the *default* and
  *tuned* results do not.
- The inner-validation split chooses hyperparameters, the threshold and the DL early-stopping epoch, so inner-val
  scores are optimistic; only outer-test scores are unbiased.
- DL results are means over 3 seeds; ML models without randomness use one seed.
- The XAI alignment is measured against the group-average ERP difference, not against each subject's own ERP.
