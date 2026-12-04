# Single-Trial EEG Oddball Classification: From Machine Learning Baselines to Explainable Deep Learning

[![Open Unified Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/namkhanhdoan2305/Miniproject-Computational-NeuroScience/blob/main/notebooks/unified_ml_dl_workflow.ipynb)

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
- **Identical Outer Splits:** 5-fold subject-wise **`GroupKFold`** (`cv_splits.json`) — all trials of a participant stay strictly in either train or test (~33–34 train subjects, ~8–9 test subjects per fold).
- **Identical Input Window:** Waveform models (`xDAWN+Riemann`, `EEGNet`, `EEGNet+Attention`, `ShallowConvNet`) are sliced to the **exact same `[0.0, 1.0] s` (251-sample) window** used by handcrafted ML features (no extra prestimulus access).
- **Zero Outer-Test Leakage:** Normalization (`StandardScaler` or per-channel mean/std), spatial filters (`xDAWN`), **early stopping**, LR scheduling, and optional **F1 threshold tuning** are fitted **strictly inside the outer training fold** (using a subject-disjoint inner validation split of 20% training subjects).
- **Imbalance Handling:** Balanced class weights / equal priors for ML; `pos_weight = N_neg / N_pos` Weighted BCE (or Focal Loss) for DL. Test-set class proportions are never resampled.
- **Baselines & Metrics:**
  - **Trivial Majority-Class Baseline:** Always predicting Standard yields **~85.96% Accuracy**, **0.5000 Balanced Accuracy**, **0.0000 Target F1 / Recall**, **0.5000 ROC-AUC**, and **~0.1404 Average Precision (AP)**.
  - **Primary Comparison Metric:** **Target F1** (class `1`), reported alongside **Balanced Accuracy**, **Precision**, **Recall**, **ROC-AUC**, and **Average Precision (AP)** as `mean ± sample SD (ddof=1)` across 5 outer folds.
  - **Statistical Significance:** Paired **Wilcoxon signed-rank test** across all 42 participants (`metrics_per_subject.csv`) comparing Best ML vs Best DL (`src/compare_all.py`).

---

## 5. Branch 1 — Machine Learning Algorithms (`artifacts/ml/`)

### Model Suite
1. **Shrinkage LDA** (`src/train_lda.py`): Linear discriminant with `lsqr` solver, automatic Ledoit–Wolf covariance shrinkage, and equal class priors `[0.5, 0.5]`. Serves as the classical ERP linear baseline.
2. **RBF SVM** (`src/train_svm.py`): Nonlinear kernel margin classifier ($C=1.0$, `gamma=scale`, balanced class weights; optional NVIDIA cuML GPU acceleration).
3. **Random Forest** (`src/train_random_forest.py`): 300 trees, `min_samples_leaf=2`, balanced class weights. Captures nonlinear feature interactions and provides MDI feature importance.
4. **L2 Logistic Regression** (`src/train_logistic_regression.py`): Regularized linear discriminative classifier ($C=1.0$, L-BFGS, balanced class weights).
5. **xDAWN + Riemannian Tangent Space** (`src/train_xdawn_riemann.py`) — *EEG-Specific Bridge Upgrade*: Learns xDAWN spatial filters maximizing ERP SNR on `[0.0, 1.0] s` waveforms, forms ERP-augmented SPD covariance matrices, projects onto the Riemannian tangent space at the Fréchet mean, and classifies via balanced L2 Logistic Regression. Bridges handcrafted ML and end-to-end DL.

### Machine Learning Results (5-Fold Subject-Wise CV, 42 Subjects)

> *Note: Fill in or update the table below after running `python -m src.compare_ml` and `python -m src.train_xdawn_riemann --resume`.*

| Model | Input | Accuracy (%) | Balanced Acc. (%) | Precision (%) | Recall (%) | Target F1 (%) | ROC-AUC | Avg. Precision (AP) | Fit Time / Fold (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Majority Baseline* | — | *85.96* | *50.00* | *0.00* | *0.00* | *0.00* | *0.5000* | *0.1404* | — |
| **Shrinkage LDA** | 785 features | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **RBF SVM** | 785 features | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Random Forest** | 785 features | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **L2 Logistic Regression** | 785 features | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **xDAWN + Riemannian** | `[0, 1]s` epochs | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

**Key Observations (ML):**
- *To be completed after full run (e.g., precision–recall trade-off between RBF SVM and Shrinkage LDA, default-threshold recall behavior of Random Forest, and performance gain from xDAWN spatial filtering).*

---

## 6. Branch 2 — Deep Learning Algorithms, Upgrades & Explainability (`artifacts/dl/`)

### Structured Progression from ML to DL
All DL models are trained with PyTorch (`src/dl/training.py`) using AdamW, `ReduceLROnPlateau`, Weighted BCE loss, inner-subject early stopping (monitoring inner-val AP), and both default (`0.5`) and inner-val F1-tuned thresholds:

1. **MLP** (`src/train_mlp.py`): Simple neural network (`785 -> 256 -> 64 -> 1` with BatchNorm, ELU, Dropout) on the **exact 785 handcrafted features**. Isolates the effect of a neural classifier from end-to-end representation learning.
2. **EEGNet** (`src/train_eegnet.py`): Compact spatio-temporal CNN (Lawhern et al., 2018) operating directly on `(30, 251)` EEG epochs: Temporal Conv $\rightarrow$ Depthwise Spatial Conv $\rightarrow$ Separable Conv. Very low parameter count to mitigate cross-subject overfitting.
3. **EEGNet + Temporal Attention** (`src/train_eegnet_attention.py`) — *Architectural Upgrade*: Extends EEGNet with a learned **Temporal Attention pooling head** over downsampled time steps to adapt dynamically to **cross-subject P300 latency shifts**, while directly exposing temporal attention weights for interpretability.
4. **ShallowConvNet** (`src/train_shallow_convnet.py`): Classic oscillatory/band-power CNN (Schirrmeister et al., 2017: Temporal Conv $\rightarrow$ Spatial Conv $\rightarrow$ Squaring $\rightarrow$ MeanPool $\rightarrow$ Log) providing a complementary inductive bias to EEGNet.

### Deep Learning Results (5-Fold Subject-Wise CV, 42 Subjects)

> *Note: Fill in after running `python -m src.train_dl --device auto --resume` and `python -m src.compare_dl`.*

| Model | Input | Params | Accuracy (%) | Balanced Acc. (%) | Precision (%) | Recall (%) | Target F1 (%) | Target F1 (Tuned, %) | ROC-AUC | Avg. Precision (AP) | Fit Time / Fold (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP** | 785 features | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **EEGNet** | `[0, 1]s` epochs | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **EEGNet + Attention** | `[0, 1]s` epochs | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **ShallowConvNet** | `[0, 1]s` epochs | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 7. Unified ML vs DL Comparison, Brain Mapping & Explainability (RQ1–RQ3)

### ML vs DL Statistical Comparison (`src/compare_all.py`)
Loads completed results from both `artifacts/ml/` and `artifacts/dl/` without retraining, verifies identical `cv_splits.json`, and computes paired **Wilcoxon signed-rank tests** across all 42 subjects:

| Comparison Pair (Best ML vs Best DL) | Metric | Mean ML | Mean DL | Mean Diff (DL − ML) | DL Wins / ML Wins (of 42) | Wilcoxon $p$-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| *TBD vs TBD* | Target F1 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *TBD vs TBD* | Balanced Accuracy | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *TBD vs TBD* | ROC-AUC | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *TBD vs TBD* | Average Precision | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### Brain Activity Mapping (`src/mapping.py`) & Quantitative DL Explainability (`src/explain_dl.py`)
- **Group Brain Mapping (`artifacts/mapping/`):** Multi-window grand-average scalp topographies (`N1/P2: 100–200 ms`, `N2: 200–300 ms`, `P300: 300–600 ms`, `Late: 600–800 ms`) for Standard, Target, and Target − Standard, plus a 30-channel spatiotemporal ERP difference map.
- **Quantitative XAI (`artifacts/dl/<model>/xai/`):**
  - **Input $\times$ Gradient** spatiotemporal attribution map `(channels × time)` on held-out outer test folds.
  - **Sliding 50 ms Temporal Occlusion** measuring ROC-AUC and Target-probability drop across time.
  - **Learned Spatial Filter Topomaps** extracted directly from EEGNet depthwise spatial layers.
  - **Neurophysiological Alignment (RQ3):** Quantitative Spearman $r$, Pearson $r$, Cosine similarity, and P300 enrichment ratio between DL attributions and the grand-average `|Target − Standard|` ERP map.
  - **Faithfulness Verification:** Metric drop when masking the top-10% / top-20% most-attributed `(channel, time)` cells vs random masks of identical size.

| DL Model | Spearman $r$ vs ERP | Cosine Sim. vs ERP | P300 Enrichment Ratio | Peak Occlusion Time (ms) | AUC Drop (Top-10% vs Random) | Top Attributed Channels |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **EEGNet** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **EEGNet + Attention** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

**Overall Discussion & Takeaways (RQ1–RQ3):**
- *RQ1 (Best single-trial performance): To be filled from `artifacts/comparison/ml_vs_dl_benchmark.csv`.*
- *RQ2 (Does DL outperform ML?): To be filled using both fold-level metrics and the 42-subject paired Wilcoxon test (`ml_vs_dl_wilcoxon.csv`).*
- *RQ3 (Are DL features explainable?): To be filled using `xai_summary.json` (alignment correlation, P300 enrichment, peak occlusion latency, and faithfulness drop).*

---

## 8. Repository Structure & Quick Start (Colab / Kaggle / Local)

### Repository Layout
```text
configs/config.yaml
notebooks/
  unified_ml_dl_workflow.ipynb           # Unified Colab & Kaggle notebook (ML + DL + XAI + Compare)
  colab_workflow.ipynb                   # Original Vietnamese ML-only Colab notebook
requirements.txt                         # Core EEG & ML dependencies
requirements-dl.txt                      # PyTorch dependency for Deep Learning
requirements-gpu.txt                     # Optional NVIDIA cuML GPU acceleration for SVM/LR
src/
  common.py, preprocess.py, qc.py, features.py, thresholding.py
  # --- Branch 1: Machine Learning ---
  models/lda.py, svm.py, random_forest.py, logistic_regression.py, xdawn_riemann.py
  train_lda.py, train_svm.py, train_random_forest.py, train_logistic_regression.py
  train_xdawn_riemann.py, train_ml.py, training.py, compare_ml.py
  # --- Branch 2: Deep Learning ---
  dl/models/mlp.py, eegnet.py, eegnet_attention.py, shallow_convnet.py
  dl/training.py, dl/explain.py
  train_mlp.py, train_eegnet.py, train_eegnet_attention.py, train_shallow_convnet.py
  train_dl.py, compare_dl.py, explain_dl.py
  # --- Mapping & Unified Fair Comparison ---
  mapping.py, compare_all.py
  evaluation.py, diagnostics.py, backends.py, visualize.py, model_plots.py, data_overview.py, notebook.py
tests/
  test_pipeline.py, test_modular_workflow.py, test_notebook_reporting.py, test_ml_dl_upgrade.py
```

### Running on Google Colab or Kaggle
Open [`notebooks/unified_ml_dl_workflow.ipynb`](notebooks/unified_ml_dl_workflow.ipynb) directly on **Google Colab** or **Kaggle** (GPU recommended for DL). It automatically detects the runtime, clones/updates this repository, links persistent artifact storage (Google Drive or Kaggle working directory), runs or resumes both ML and DL branches, generates group topographies & XAI figures, and loads everything into the unified comparison section.

### Equivalent CLI Commands
```bash
# 1. Install dependencies
python -m pip install -r requirements-dl.txt

# 2. Preprocess all 42 subjects & extract 785 features (skip if artifacts/ already populated)
python -m src.preprocess --resume --raw-dir ./temp_raw
python -m src.features

# 3. Branch 1: Machine Learning (artifacts/ml/)
python -m src.train_lda --device auto --resume
python -m src.train_svm --device auto --resume
python -m src.train_random_forest --device auto --resume
python -m src.train_logistic_regression --device auto --resume
python -m src.train_xdawn_riemann --resume
python -m src.compare_ml

# 4. Branch 2: Deep Learning (artifacts/dl/)
python -m src.train_mlp --device auto --resume
python -m src.train_eegnet --device auto --resume
python -m src.train_eegnet_attention --device auto --resume
python -m src.train_shallow_convnet --device auto --resume
python -m src.compare_dl

# 5. Group Brain Activity Mapping & Quantitative DL Explainability (RQ3)
python -m src.mapping
python -m src.explain_dl --model eegnet --device auto
python -m src.explain_dl --model eegnet_attention --device auto

# 6. Unified ML vs DL Load & Fair Comparison (no retraining)
python -m src.compare_all

# 7. Run offline unit tests
python -m unittest discover -s tests -v
```
