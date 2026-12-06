# Single-Trial EEG Oddball Classification: From Machine Learning Baselines to Explainable Deep Learning

[![Open Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ok124-droid/mini-project-tinh-toan-than-kinh-version-2/blob/main/notebooks/main.ipynb)

> **Key Deliverables in Repository:**
> - **Full Scientific Report (PDF, 15 pages):** [`Bao_Cao_Miniproject_Tinh_Toan_Than_Kinh.pdf`](Bao_Cao_Miniproject_Tinh_Toan_Than_Kinh.pdf)
> - **Executed 42-Subject Results Notebook:** [`notebooks/results_training.ipynb`](notebooks/results_training.ipynb)
> - **Clean Reproducible Pipeline Notebook:** [`notebooks/main.ipynb`](notebooks/main.ipynb)

A reproducible Computational Neuroscience & EEG decoding framework comparing **feature-based Machine Learning (ML)**, **EEG-specific spatial filtering (xDAWN + Riemannian Geometry)**, and **end-to-end Deep Learning (DL)** with **quantitative explainability (XAI)** under a strictly fair, leakage-free cross-subject evaluation protocol.

---

## 1. Objectives & Research Questions

### Project Objectives
- **EEG Signal Processing & Quality Control:** Build a standardized, artifact-reduced preprocessing pipeline for multi-subject oddball EEG recordings.
- **Brain Activity Mapping:** Characterize evoked responses (ERP waveforms at midline electrodes `Fz`, `Cz`, `Pz`) and group-level spatiotemporal scalp topographies across ERP windows (`N1/P2`, `N2`, `P300`, `Late`).
- **Single-Trial Binary Classification:** Distinguish **Frequent / Standard** (`0`) from **Target** (`1`) stimuli at the single-trial level on unseen participants.
- **Fair ML-to-DL Progression & Comparison:** Evaluate a structured progression from classical handcrafted-feature ML baselines to EEG-specific Riemannian spatial filtering and end-to-end Deep Learning models under identical subject splits and temporal windows.
- **Quantitative Deep Learning Explainability:** Assess whether representations learned by deep models align quantitatively with task-relevant neurophysiology (e.g., parietal P300).

### Core Research Questions
1. **RQ1:** What is the best single-trial cross-subject classification performance distinguishing Frequent (`Standard`) from `Target` stimuli?
2. **RQ2:** Does Deep Learning outperform standard Machine Learning (and EEG-specific spatial filtering) under the exact same subject-wise evaluation design?
3. **RQ3:** Are the spatiotemporal features learned by Deep Learning models quantitatively explainable and aligned with evoked brain responses?

---

## 2. Dataset

- **Original Source:** Nencki–Symfonia EEG/ERP Dataset — [GigaDB Dataset 100990](http://gigadb.org/dataset/100990) (Dzianok et al., 2022).
- **Accessible Mirror:** Hugging Face [`duylplsn/oddball`](https://huggingface.co/datasets/duylplsn/oddball) (BrainVision + BIDS format).
- **Cohort:** **42 healthy adult participants** (`sub-01` to `sub-42`).
- **Stimulus Mapping (from BIDS `events.tsv`, column `event_type`):**
  - `S5` / `standard` / `frequent` $\rightarrow$ **`0` (Standard / Frequent)**
  - `S6` / `target` $\rightarrow$ **`1` (Target)**
  - `S7` / `distractor` / `deviant` $\rightarrow$ **Excluded** from the binary classification task (response/run markers are also excluded).
- **Key Data Challenges:**
  1. **Low single-trial SNR:** Evoked responses (e.g., P300) are obscured by background EEG and ocular/muscular artifacts on individual trials.
  2. **Severe class imbalance:** Target trials account for only **~14.04%** vs **~85.96%** Standard trials.
  3. **Cross-subject variability:** Amplitude, P300 latency, and signal quality vary across participants, requiring subject-disjoint evaluation to prevent data leakage.

---

## 3. Signal Preprocessing Pipeline & Processed Data Format

### Preprocessing Steps (`src/preprocess.py`)
Each participant's recording is downloaded and processed sequentially (raw files are deleted immediately after checkpointing to fit Colab/Kaggle disk limits):

| Step | Operation | Configuration / Rationale |
| :--- | :--- | :--- |
| **1. Event Loading** | Parse BIDS `events.tsv` | Exact mapping (`S5` $\rightarrow 0$, `S6` $\rightarrow 1$, drop `S7` and response markers). |
| **2. Channel Selection** | Select 30 standard scalp EEG channels | Fixed scalp montage (10-05), including midline `Fz`, `Cz`, `Pz` and frontal `Fp1`, `Fp2`. Interpolate channels marked bad in BIDS. |
| **3. Filtering** | 50 Hz notch + 0.5–30 Hz bandpass | Zero-phase FIR filters (MNE defaults) removing power-line noise, slow drift, and high-frequency EMG noise. |
| **4. Resampling** | Anti-aliased resample to **250 Hz** | 4 ms temporal resolution; event sample indices updated jointly to preserve stimulus alignment. |
| **5. Ocular Artifact Reduction** | FastICA (20 components, seed 42) | Fitted on a 1 Hz high-pass copy (up to first 300 s, decim=2) and applied to the 0.5–30 Hz signal. Uses dedicated EOG if present, otherwise `Fp1`/`Fp2` proxies (iterative z-score threshold = 3.0). |
| **6. Referencing & Epoching** | Common average reference + Epoching | Epoch window **`[-0.2, 1.0] s`** (301 samples); prestimulus baseline correction **`[-0.2, 0.0] s`**. |
| **7. Artifact Rejection** | Amplitude & boundary rejection | Drop epochs with peak-to-peak $> 150\,\mu\text{V}$, flat $< 0.1\,\mu\text{V}$, or overlapping bad segments/boundaries. |

### Resulting Data Format (Saved in `artifacts/`)
- **Preprocessed Cohort (`42 subjects`):** **23,221 retained trials** out of 24,440 binary events (**95.01% retention**; 19,961 Standard [85.96%], 3,260 Target [14.04%]).
- **Epoch Tensor (`X.npy`):** shape `(23221, 30, 301)`, `float32`, stored in **volts (V)**, time axis `times.npy` from `-0.2 s` to `+1.0 s` at `250 Hz`.
- **Labels & Groups (`y.npy`, `groups.npy`):** binary labels `{0, 1}` and subject IDs (`sub-01` .. `sub-42`).
- **Handcrafted Feature Matrix (`features.npy`):** shape `(23221, 785)`, `float32`, extracted strictly from the **`[0.0, 1.0] s`** post-stimulus window (`src/features.py`):

| Feature Group | Description | Dimensions |
| :--- | :--- | :---: |
| **Band Power** | $\log_{10}$ Welch PSD power in Delta (`0.5–4`), Theta (`4–8`), Alpha (`8–13`), Beta (`13–30 Hz`) | $30 \times 4 = 120$ |
| **Entropy** | Normalized spectral entropy & 32-bin amplitude-histogram Shannon entropy | $30 \times 2 = 60$ |
| **Wavelets** | Level-4 `db4` DWT (`A4, D4, D3, D2, D1`): mean abs, std, $\log_{10}$ energy | $30 \times 15 = 450$ |
| **Channel-wise P300** | Mean, signed peak, std, peak latency (ms), and signed trapezoidal area ($\mu\text{V}\cdot\text{s}$) in `300–600 ms` | $30 \times 5 = 150$ |
| **Midline ROI P300** | Same 5 P300 statistics computed on the mean `Fz`/`Cz`/`Pz` waveform | $5$ |
| **Total** | Identical feature representation shared by all feature-based ML & MLP models | **785** |

---

## 4. Fair Evaluation Protocol & Baseline Definition

To guarantee an **unbiased comparison between ML and DL**, every model adheres to the same strict evaluation rules:
- **Identical Outer Splits:** 5-fold subject-wise **`GroupKFold`** (`artifacts/cv_splits.json`, created once and reloaded by every run) — all trials of a participant stay strictly in either train or test (~33–34 train subjects, ~8–9 test subjects per fold).
- **Identical Input Window:** Waveform models (`xDAWN+Riemann`, `EEGNet`, `EEGNet+Attention`, `ShallowConvNet`) are sliced to the **exact same `[0.0, 1.0] s` (251-sample) window** used by handcrafted ML features (no extra prestimulus access).
- **Zero Outer-Test Leakage:** Normalization (`StandardScaler` or per-channel mean/std), spatial filters (`xDAWN`), **early stopping**, LR scheduling, and optional **F1 threshold tuning** are fitted **strictly inside the outer training fold** (using a subject-disjoint inner validation split of 20% training subjects).
- **Imbalance Handling:** Balanced class weights / equal priors for ML; `pos_weight = N_neg / N_pos` Weighted BCE (or Focal Loss) for DL. Test-set class proportions are never resampled.
- **Baselines & Metrics:**
  - **Trivial Majority-Class Baseline:** Always predicting Standard yields **~85.96% Accuracy**, **0.5000 Balanced Accuracy**, **0.0000 Target F1 / Recall**, **0.5000 ROC-AUC**, and **~0.1404 Average Precision (AP)**.
  - **Primary Comparison Metric:** **Target F1** (class `1`), reported alongside **Balanced Accuracy**, **Precision**, **Recall**, **ROC-AUC**, and **Average Precision (AP)** as `mean ± sample SD (ddof=1)` across 5 outer folds.
  - **Statistical Significance:** Paired **Wilcoxon signed-rank test** across all 42 participants (`metrics_per_subject.csv`) comparing the best ML vs the best DL run, where "best" is chosen by mean inner-validation AP, never on the outer test set (`src/compare.py`).

---

## 5. Unified Experiment Roadmap (E0–E6)

Every model, ML or DL, goes through **one** cross-validation engine (`src/cv.py`): same subject-wise outer splits, same inner-validation threshold selection, same metrics, same output format. Each run stores default-threshold columns (the E0 view) and `_tuned` columns (the E1 view) from a single execution.

Per outer fold the training subjects are split into inner-train (80% of subjects) and inner-val (20%, seed = `config.seed + fold`). The model is fitted on inner-train, inner-val selects the F1 threshold (and early stopping for DL), and **that same model** scores the outer test fold. There is no refit on 100% of the training subjects.

| Step | Question | Runs (`run_id`) |
| :--- | :--- | :--- |
| **E0 + E1** | Default vs inner-val-tuned threshold for the four feature-based ML models | `lda`, `svm`, `random_forest`, `logistic_regression` |
| **E2** | Which input representation works best for LDA/SVM? | `lda__features_p300`, `lda__features_p300_power`, `lda__erp_bins`, `svm__features_p300`, `svm__features_p300_power`, `svm__erp_bins` (`lda`, `svm` from E1) |
| **E3** | Does Euclidean Alignment or xDAWN + Riemannian help across subjects? | `lda__erp_bins__ea`, `xdawn_riemann`, `xdawn_riemann__ea` (`lda__erp_bins` from E2) |
| **E4a** | Neural classifier on the 785 handcrafted features | `mlp` |
| **E4b** | End-to-end DL on `[0, 1] s` epochs, with and without EA | `eegnet`, `eegnet__ea`, `shallow_convnet`, `shallow_convnet__ea`, `eegnet_attention`, `eegnet_attention__ea` |
| **E5** | Best ML vs best DL (selected by `inner_val_ap_select_mean`), paired Wilcoxon over 42 subjects | no new runs; `src.compare` |
| **E6** | XAI of the best DL run (Integrated Gradients, occlusion, faithfulness) and of `lda__erp_bins` (Haufe patterns), compared with the \|Target − Standard\| ERP map; spatio-temporal cluster permutation test | `src.explain`, `src.mapping` |

That is 20 runs in total over nine models: `lda`, `svm`, `random_forest`, `logistic_regression`, `xdawn_riemann`, `mlp`, `eegnet`, `eegnet_attention`, `shallow_convnet`. A `run_id` is `model[__input][__ea]`; the `__input` part appears only when the input differs from the model default. Inputs: `features` (785), `features_p300` (155), `features_p300_power` (275), `erp_bins` (20 × 50 ms bins × 30 channels = 600), `epochs` (30 × 251).

### Results (5-Fold Subject-Wise CV, 42 Subjects, 23,221 Trials)

| Step | Run | Input | F1 (default) | F1 (tuned) | F1 (subjnorm) | Bal. Acc. (tuned) | ROC-AUC | AP | Inner-val AP |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Majority baseline* | — | — | *0.000* | *0.000* | *0.000* | *0.500* | *0.500* | *0.140* | — |
| E0/E1 | `lda` | `features` | 0.5887 | 0.6044 ± 0.0693 | 0.6803 | 0.7795 | 0.9028 | 0.6801 ± 0.0709 | 0.7050 |
| E0/E1 | `logistic_regression` | `features` | 0.5911 | 0.6058 ± 0.0716 | 0.6924 | 0.7804 | 0.9050 | 0.6813 ± 0.0791 | 0.7103 |
| E0/E1 | `svm` | `features` | 0.5946 | 0.5470 ± 0.1206 | 0.6830 | 0.7492 | 0.8963 | 0.6771 ± 0.0328 | 0.7099 |
| E0/E1 | `random_forest` | `features` | 0.4585 | 0.4764 ± 0.1438 | 0.6189 | 0.7169 | 0.8693 | 0.5861 ± 0.0245 | 0.6097 |
| E2 | `lda__features_p300` | `features_p300` | 0.5393 | 0.5683 ± 0.0564 | 0.6077 | 0.7582 | 0.8726 | 0.6072 ± 0.0638 | 0.5994 |
| E2 | `lda__features_p300_power` | `features_p300_power` | 0.5890 | 0.6151 ± 0.0753 | 0.6783 | 0.7779 | 0.9055 | 0.6872 ± 0.0747 | 0.6990 |
| E2 | `lda__erp_bins` | `erp_bins` | 0.6534 | 0.6753 ± 0.0513 | 0.6959 | 0.8122 | 0.9155 | 0.7268 ± 0.0723 | 0.7398 |
| E2 | `svm__features_p300` | `features_p300` | 0.5579 | 0.5607 ± 0.0617 | 0.6034 | 0.7478 | 0.8711 | 0.6165 ± 0.0613 | 0.6134 |
| E2 | `svm__features_p300_power` | `features_p300_power` | 0.6026 | 0.5870 ± 0.0975 | 0.6843 | 0.7693 | 0.9002 | 0.6888 ± 0.0385 | 0.7069 |
| E2 | `svm__erp_bins` | `erp_bins` | 0.6724 | 0.6620 ± 0.0695 | 0.6991 | 0.7861 | 0.9217 | 0.7557 ± 0.0428 | 0.7723 |
| E3 | `lda__erp_bins__ea` | `erp_bins` + EA | 0.6511 | 0.6759 ± 0.0760 | 0.6939 | 0.8024 | 0.9192 | 0.7515 ± 0.0566 | 0.7564 |
| E3 | `xdawn_riemann` | `epochs` | 0.6289 | 0.6599 ± 0.0708 | 0.7074 | 0.7890 | 0.9208 | 0.7388 ± 0.0550 | 0.7440 |
| E3 | **`xdawn_riemann__ea`** *(Best ML)* | `epochs` + EA | 0.6484 | 0.6737 ± 0.0764 | **0.7126** | 0.8029 | 0.9299 | 0.7694 ± 0.0463 | 0.7741 |
| E4a | `mlp` | `features` | 0.5703 | 0.6133 ± 0.0687 | 0.4887 | 0.7847 | 0.9067 | 0.7056 ± 0.0446 | 0.7377 |
| E4b | `eegnet` | `epochs` | 0.6883 | 0.7228 ± 0.0495 | 0.6536 | 0.8348 | 0.9435 | 0.7907 ± 0.0484 | 0.8196 |
| E4b | `eegnet__ea` | `epochs` + EA | 0.7040 | 0.7267 ± 0.0870 | 0.6700 | 0.8310 | 0.9496 | 0.8216 ± 0.0530 | 0.8348 |
| E4b | `shallow_convnet` | `epochs` | 0.7062 | 0.7131 ± 0.0620 | 0.6643 | 0.8338 | 0.9421 | 0.7878 ± 0.0735 | 0.8199 |
| E4b | `shallow_convnet__ea` | `epochs` + EA | **0.7248** | 0.7038 ± 0.0808 | 0.6644 | 0.8244 | 0.9431 | 0.8100 ± 0.0564 | 0.8249 |
| E4b | **`eegnet_attention`** *(Best Inductive DL)* | `epochs` | 0.6922 | 0.7260 ± 0.0530 | 0.6522 | 0.8343 | 0.9443 | 0.8029 ± 0.0519 | 0.8302 |
| E4b | **`eegnet_attention__ea`** *(Best Overall DL)* | `epochs` + EA | 0.7030 | **0.7446 ± 0.0736** | 0.6544 | **0.8457** | **0.9510** | **0.8333 ± 0.0517** | **0.8435** |

| E5 paired comparison ($N=42$ subjects) | Metric | Mean ML | Mean DL | Mean Diff | Rank-Biserial $r_{rb}$ | DL / ML wins (of 42) | Holm $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xdawn_riemann__ea` vs `eegnet_attention__ea`** *(Transductive EA)* | F1 (tuned) | 0.6630 | **0.7330** | +0.0699 | +0.905 | **38 / 4** | $< 10^{-7}$ |
| | Balanced Acc. (tuned) | 0.8034 | **0.8455** | +0.0422 | +0.914 | **37 / 5** | $< 10^{-7}$ |
| | ROC-AUC | 0.9304 | **0.9514** | +0.0210 | +0.934 | **38 / 4** | $< 10^{-8}$ |
| | Average Precision (AP) | 0.7790 | **0.8403** | +0.0614 | +0.927 | **38 / 4** | $< 10^{-8}$ |
| **`svm__erp_bins` vs `eegnet_attention`** *(Inductive Zero-Calibration)* | F1 (tuned) | 0.6390 | **0.7151** | +0.0762 | +0.728 | **34 / 8** | $1.3 \times 10^{-5}$ |
| | Balanced Acc. (tuned) | 0.7849 | **0.8339** | +0.0490 | +0.821 | **33 / 9** | $1.0 \times 10^{-6}$ |
| | ROC-AUC | 0.9241 | **0.9489** | +0.0248 | +0.918 | **38 / 4** | $< 10^{-7}$ |
| | Average Precision (AP) | 0.7679 | **0.8251** | +0.0572 | +0.858 | **35 / 7** | $< 10^{-7}$ |

### Implementation notes and caveats
- **D1 (protocol change):** because ML models are now trained on inner-train (80% of training subjects) instead of 100%, the E0 numbers differ slightly from the progress report. Cite the old figures as "progress report" and the new ones as "E0 (unified protocol)".
- **D5 (Euclidean Alignment, `__ea` runs):** the alignment matrix R_s = mean(X Xᵀ) / T is computed per subject from that subject's own unlabeled epochs and applied before `erp_bins` / xDAWN / DL. It uses no labels and no data from other subjects, but it is an **offline, transductive** evaluation: the test subject's unlabeled data is used to align it. It is not valid for `features*` inputs (raises `ValueError`).
- **Equal-budget tuning (D11):** per outer fold, each model picks its hyperparameters on inner-val AP (`tuning` in `configs/config.yaml`; never a test metric). Grids have 4 candidates each (SVM `C`, logistic `C`, random-forest `min_samples_leaf`, xDAWN components x `C`, DL learning rate x dropout); LDA self-tunes (`shrinkage="auto"`) and has a single candidate. `n_candidates` and the chosen `params` are stored per fold.
- **Seeds (D12):** stochastic models (`random_forest`, all DL) are repeated over `seeds.n = 3` model seeds; tuning runs on seed 0 only and the chosen candidate is reused for the other seeds. `metrics.csv` reports `n_seeds` and `<metric>_seed_std`; per-fold rows carry the `seed`.
- **Statistics (D13):** `wilcoxon.csv` adds `median_diff`, the rank-biserial effect size `effect_size_rb` and Holm-corrected `p_holm` over the metrics tested.
- **EEGNet kernel (D14):** `kern_length` is 125 (half of the 250 Hz sampling rate).
- **Compute cost:** DL costs about 4 candidates + 2 extra seeds = 6 fits per outer fold. For a quick run set `tuning.enabled: false` and `seeds.n: 1` in the config.
- **GPU and Colab limits:** SVM uses NVIDIA cuML on the GPU when it is installed (`training.device: auto`; `cpu` forces scikit-learn, `gpu` requires cuML). The resolved cuML backend is part of the SVM config hash, so sklearn and cuML results never share a run. DL training keeps inner-train/inner-val on the GPU, evaluates inner-val in one forward pass per epoch and uses float16 mixed precision on CUDA (`deep_learning.amp`).
- **Multi-GPU (Kaggle 2x T4):** `python -m src.run --all --parallel` runs one process per GPU (DL models, cuML SVM) plus one CPU slot for the CPU-only models, longest runs first (`--per-gpu N` packs N runs per GPU). Each process is pinned with `CUDA_VISIBLE_DEVICES` and writes only its own `runs/<run_id>/`, so results and config hashes match a sequential run. On Kaggle enable *Internet* and the *GPU T4 x2* accelerator, then use *Save & Run All*.
- **Selection without the test set (D10):** the best ML and DL runs are picked by `inner_val_ap_select_mean` (the seed-0 chosen candidate's inner-val AP; falls back to `inner_val_ap_mean` for older runs).

---

## 6. Brain Mapping, Dynamic State Discovery & Explainability (RQ3)

- **Static Group Brain Mapping (`src/mapping.py` → `artifacts/mapping/`):** MNE-Python multi-window grand-average scalp topographies (`N1/P2: 100–200 ms`, `N2: 200–300 ms`, `P300: 300–600 ms`, `Late: 600–800 ms`) for Standard, Target, and Target − Standard, a 30-channel spatiotemporal ERP difference map, and a 1,000-permutation spatio-temporal cluster test identifying 3 FWER-significant clusters (primary centro-parietal P300 cluster spanning `292–1000 ms`, $p = 0.001$).
- **Dynamic Brain-State Discovery & Automated QC (`src/osl_analysis.py` → `artifacts/osl/`):**
  - **OSL-ephys Rosner GESD Quality Control:** Verifies a low **1.57%** residual single-trial outlier rate post-ICA across all 42 subjects.
  - **OSL-dynamics 4-State Hidden Markov Model (HMM):** Infers single-trial posterior brain-state probabilities directly from multichannel epochs, revealing a transient centro-parietal task-positive state (**State 1**, mean lifetime `57.9 ms`, peak variance at `Pz`) whose `300–600 ms` occupancy increases significantly on Target vs Standard stimuli ($\Delta = +3.92\%$, Holm-adjusted Wilcoxon $p = 0.0027$) alongside reciprocal suppression of background State 4 ($\Delta = -3.35\%$, $p_{\text{Holm}} = 7.8 \times 10^{-5}$).
- **Run-based XAI (`src/explain.py` → `artifacts/runs/<run_id>/xai/`):**
  - DL runs: **Integrated Gradients** attributions `(channels × time)` on held-out folds, 50 ms sliding temporal occlusion, and quantitative faithfulness (masking top-attributed cells vs random masks).
  - `lda__erp_bins`: **Haufe activation patterns** of the linear ERP-LDA (Spearman $r = 0.944$, Cosine $= 0.989$, P300 enrichment $= 1.45\times$).

### Key Research Takeaways
- **RQ1 (Best Single-Trial Performance):** `eegnet_attention__ea` achieves **Target F1 = 0.7446 ± 0.0736**, **Balanced Accuracy = 0.8457**, **ROC-AUC = 0.9510**, and **Average Precision = 0.8333 ± 0.0517** across 5 subject-disjoint folds. Without unlabeled test-subject alignment (strictly inductive), `eegnet_attention` reaches **Target F1 = 0.7260**, **ROC-AUC = 0.9443**, and **AP = 0.8029**.
- **RQ2 (Does DL Outperform ML?):** **Yes.** Paired across all 42 participants, `eegnet_attention__ea` beats the strongest classical/Riemannian pipeline (`xdawn_riemann__ea`) on **38/42 subjects** in both Target F1 ($+0.0699$, $p_{\text{Holm}} < 10^{-7}$) and AP ($+0.0614$, $p_{\text{Holm}} < 10^{-8}$), and `eegnet_attention` likewise beats the best inductive ML model (`svm__erp_bins`) on **34/42 subjects** in F1 ($+0.0762$, $p_{\text{Holm}} = 1.3 \times 10^{-5}$). Crucially, `mlp` on handcrafted features matches `logistic_regression` ($p_{\text{Holm}} = 1.0$), proving the gain comes from **end-to-end spatio-temporal representation learning** (`mlp` $\rightarrow$ `eegnet`: $+11.5\%$ subject F1, $p_{\text{Holm}} = 8.2 \times 10^{-5}$) and **latency-preserving temporal attention** (`eegnet` $\rightarrow$ `eegnet_attention`: $+1.3\%$ AP, $p_{\text{Holm}} = 0.0185$).
- **RQ3 (Are Learned DL Features Explainable?):** **Yes.** `eegnet_attention__ea` and `eegnet__ea` concentrate $1.55\times$ and $1.40\times$ more Integrated Gradients attribution in the `300–600 ms` P300 window, peak on centro-parietal channels (`P8`, `Pz`, `P3`, `Cz`), align strongly with the grand-average $|\text{Target} - \text{Standard}|$ ERP (Cosine $= 0.804$–$0.805$, Pearson $r = 0.610$), exhibit peak temporal occlusion drop at **475 ms**, and pass faithfulness testing (masking top 20% cells drops ROC-AUC by $-0.138$ vs $-0.0035$ for random cells).

---

## 7. Repository Structure & Quick Start (Colab / Kaggle / Local)

### Repository Layout
```text
Bao_Cao_Miniproject_Tinh_Toan_Than_Kinh.pdf  # 15-page scientific report (Vietnamese, full 42-subject study)
configs/config.yaml
notebooks/
  main.ipynb                             # Clean English pipeline notebook (Colab / Kaggle / Local)
  results_training.ipynb                 # Executed 42-subject notebook with inline figures & tables
requirements.txt                         # Core EEG & ML dependencies (MNE, scikit-learn, pyriemann)
requirements-dl.txt                      # PyTorch dependencies for Deep Learning
requirements-osl.txt                     # OSL-ephys & OSL-dynamics dependencies for GESD QC & HMM states
src/
  common.py, data.py, preprocess.py, qc.py, features.py, thresholding.py
  osl_analysis.py                        # OSL-ephys GESD trial/sensor QC + OSL-dynamics multichannel HMM
  models/                                # lda, svm, random_forest, logistic_regression, xdawn_riemann, registry, estimators
  dl/                                    # estimator.py, explain.py, models/ (mlp, eegnet, eegnet_attention, shallow_convnet)
  cv.py, evaluation.py, experiments.py   # unified CV engine, metrics, E0-E6 definitions
  run.py, compare.py, explain.py, mapping.py, run_figures.py   # CLIs
  explain_ml.py, xai_metrics.py          # XAI helpers
  visualize.py, model_plots.py, data_overview.py, notebook.py
tests/
  synthetic.py, test_pipeline.py, test_notebook.py, test_osl_analysis.py, ... # 104 offline unit tests
```

Outputs live under `artifacts/`: `cv_splits.json` (shared splits), `runs/<run_id>/` (`metrics.csv`, `metrics_per_fold.csv`, `metrics_per_subject.csv`, `oof_predictions.csv`, `run.json`, `done.json`, plus `history.csv` and `models/fold{k}.pt` for DL), `comparison/` (`summary.csv`, experiment tables, `wilcoxon.csv` best ML vs best DL, `wilcoxon_contrasts.csv` pre-planned contrasts with Holm correction, `bootstrap_ci.csv` subject-level 95% CIs) and `mapping/`. Threshold metrics come in three versions: default threshold, `_tuned` (F1-optimal on inner-val) and `_subjnorm` (tuned on per-subject robust-z-scored scores; transductive, like EA). A run is skipped on resume when `done.json.config_hash` matches; use `--overwrite` to force a rerun. An unfinished run saves every completed (fold, seed) under `runs/<run_id>/partial/`; re-running it with the same config continues at the next fold, and `partial/` is deleted when the run completes.

### Running on Google Colab or Kaggle
Open [`notebooks/main.ipynb`](notebooks/main.ipynb) on **Google Colab** or **Kaggle** (GPU recommended for DL). It detects the runtime, clones this repository at a fixed ref and links persistent artifact storage. Sections: data, preprocessing (before/after figures), features, evaluation protocol, one train + results block per algorithm (table, ROC/PR, confusion matrices, per-subject results, DL training curves), comparison and Wilcoxon test, explainability and brain mapping. Per-run figures come from `python -m src.run_figures` and are written to `runs/<run_id>/figures/` without retraining. On a 2x T4 Kaggle runtime, run `python -m src.run --all --parallel` once first; the notebook cells then reuse the finished runs.

### Equivalent CLI Commands
```bash
# 1. Install dependencies (add -r requirements-osl.txt for OSL-ephys & OSL-dynamics)
python -m pip install -r requirements-dl.txt -r requirements-osl.txt

# 2. Preprocess all 42 subjects & extract 785 features (skip if artifacts/ already populated)
python -m src.preprocess --resume --raw-dir ./temp_raw
python -m src.features

# 3. Experiments: one run, one step, or everything
python -m src.run --model eegnet_attention --align ea --device auto
python -m src.run --experiment E2
python -m src.run --all --device auto            # add --parallel --per-gpu 2 on multi-GPU

# 4. Aggregate runs, E5 selection, paired Wilcoxon & trade-offs -> artifacts/comparison/
python -m src.compare
python -m src.run_figures --artifacts ./artifacts

# 5. Static brain mapping & dynamic OSL HMM state discovery -> artifacts/mapping/ & artifacts/osl/
python -m src.mapping
python -m src.osl_analysis --n-states 4 --n-epochs 15

# 6. XAI for a run -> artifacts/runs/<run_id>/xai/
python -m src.explain --run eegnet_attention__ea --device auto
python -m src.explain --run lda__erp_bins

# 7. Run offline unit tests
python -m unittest discover -s tests -t . -v
```

### Limitations
- Tuned models' selection score (`inner_val_ap_select_mean`) is a best-of-4 on inner-val, so it is slightly optimistic relative to LDA (a single analytic candidate); the outer test is unaffected.
- The inner-validation split is used for three things at once: candidate (hyperparameter) choice, the F1 threshold and DL early stopping. Inner-val scores are therefore optimistic; only outer-test scores are unbiased.
