# Unified CV Engine & E0–E6 Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Gộp ba engine CV hiện có (ML, xDAWN, DL) thành một engine duy nhất để mọi mô hình được đánh giá theo cùng một quy trình, rồi chạy lộ trình thực nghiệm E0–E6 bằng một CLI và một notebook.

**Architecture:** `src/data.py` nạp dữ liệu và tạo các dạng đầu vào (features, ERP theo đoạn thời gian, epochs, có thể kèm Euclidean Alignment). `src/models/registry.py` ánh xạ key → estimator có giao diện chung `fit(x_tr, y_tr, x_val, y_val)` / `score(x)`. `src/cv.py` chạy outer GroupKFold → inner split theo subject → fit → chỉnh ngưỡng → chấm outer test, rồi ghi đầu ra theo một schema cố định vào `artifacts/runs/<run_id>/`. `src/run.py` là CLI, `src/compare.py` tổng hợp và kiểm định Wilcoxon, `src/explain.py` làm XAI.

**Tech Stack:** Python 3.10+, numpy, scipy, scikit-learn, MNE, PyTorch, pandas, matplotlib; test bằng `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-04-unified-cv-design.md` (các quyết định D1–D10 được nhắc lại theo mã trong từng task).

## Global Constraints

- Làm việc trên branch `refactor/unified-cv` tạo từ `main`. Không đụng tới `output/`, `reports/`, `tmp/`. Không commit `artifacts/`.
- Lệnh test: `.venv/bin/python -m unittest <module> -v`. Task 1 cài PyTorch CPU vào `.venv`.
- Giữ nguyên siêu tham số trong `configs/config.yaml` (svm_c=1.0, rf_estimators=300, xdawn n_components=4, deep_learning.*).
- `METRICS = ("accuracy","balanced_accuracy","precision","recall","f1","roc_auc","average_precision")`, `THRESHOLD_METRICS = ("accuracy","balanced_accuracy","precision","recall","f1")`. Lớp dương là target=1.
- Đơn vị: epochs đưa vào mọi mô hình tính bằng µV (`X.npy` lưu bằng volt, nhân 1e6); cửa sổ là `config["features"]["window"]` = [0.0, 1.0] s.
- Seed của inner split ở fold k (đánh số từ 1) là `config["seed"] + k`.
- Docstring và log viết bằng tiếng Anh; notebook viết bằng tiếng Anh.

## Review Focus

1. **EA đặt sai vị trí hoặc dùng nhãn**: EA phải tính R_s từ toàn bộ epoch của subject s và không dùng `y`. Nếu đổi nhãn mà kết quả EA thay đổi thì là lỗi. Test nằm ở Task 2.
2. **Ngưỡng được chọn trên tập test**: ngưỡng `_tuned` chỉ được chọn từ điểm inner-val. Thay đổi nhãn của outer test không được làm `threshold_tuned` thay đổi. Test nằm ở Task 5.
3. **Subject có quá ít Target trong inner-val**: `split_inner_subjects` đã thử 32 lần để đảm bảo cả hai lớp đều có mặt. Với dataset tổng hợp chỉ có 6 subject, engine vẫn phải chạy xong. Test nằm ở Task 5.
4. **Resume với config cũ**: nếu sửa `config["svm_c"]` thì `run_id` không đổi nhưng `config_hash` phải khác, và lần chạy phải được thực hiện lại thay vì tái sử dụng âm thầm. Test nằm ở Task 5.
5. **Tổ hợp input không hợp lệ**: `align="ea"` đi với `features*`, hoặc mô hình DL dạng epoch nhận input `features`, phải báo `ValueError` rõ ràng ngay khi bắt đầu, trước khi train fold nào. Test nằm ở Task 6.

---

### Task 1: Môi trường, branch và module dữ liệu

**Files:**
- Create: `src/data.py`, `tests/synthetic.py`, `tests/test_data.py`
- Modify: `requirements-dl.txt` (giữ nguyên nội dung, chỉ để cài)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Dataset: epochs: np.ndarray (N,C,T float32 µV, đã cắt cửa sổ); features: np.ndarray | None (N,785 float32); feature_names: np.ndarray | None; y: np.ndarray (int8); groups: np.ndarray (str); channels: np.ndarray; times: np.ndarray (s, đã cắt cửa sổ); sfreq: float`
  - `load_dataset(config: dict) -> Dataset`
  - `INPUT_KINDS = ("features", "features_p300", "features_p300_power", "erp_bins", "epochs")`
  - `erp_bins(epochs: np.ndarray, times: np.ndarray, bin_ms: float = 50.0) -> np.ndarray` trả về (N, C·n_bins), sắp theo kênh trước
  - `build_input(ds: Dataset, kind: str, align: str | None = None) -> np.ndarray`
  - `tests/synthetic.py`: `make_dataset(n_subjects=6, trials_per_subject=60, n_channels=4, target_rate=0.2, seed=0) -> Dataset` với `times = np.arange(251)/250`, `sfreq=250`, kênh `["Fz","Cz","Pz","Oz"]`. Trial Target có thêm một bump Gaussian 8 µV tâm ở 0.4 s trên Pz. `features` là ma trận ngẫu nhiên (N, 8) với tên `["Fz__p300_mean_uv","Fz__log10_power_delta","Fz__spectral_entropy","Pz__p300_peak_uv","Pz__log10_power_theta","Pz__wavelet_A4_std_uv","Midline_Fz_Cz_Pz__p300_mean_uv","Cz__shannon_entropy"]`, trong đó cột `Pz__p300_peak_uv` được cộng thêm 2·y.

- [ ] **Step 1: Tạo branch và cài torch**

```bash
git checkout -b refactor/unified-cv
.venv/bin/python -m pip install -q "torch>=2.1,<3" --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -c "import torch; print(torch.__version__)"
```
Expected: in ra phiên bản torch.

- [ ] **Step 2: Viết test thất bại** trong `tests/test_data.py`:

```python
class DataTests(unittest.TestCase):
    def test_feature_subsets_select_by_suffix(self):
        ds = make_dataset()
        self.assertEqual(build_input(ds, "features").shape[1], 8)
        self.assertEqual(build_input(ds, "features_p300").shape[1], 3)        # 2 p300 + Midline
        self.assertEqual(build_input(ds, "features_p300_power").shape[1], 5)  # + 2 power

    def test_erp_bins_are_50ms_channel_major_means(self):
        ds = make_dataset()
        out = erp_bins(ds.epochs, ds.times, 50.0)
        self.assertEqual(out.shape, (len(ds.y), 4 * 20))
        np.testing.assert_allclose(out[0, 0], ds.epochs[0, 0, (ds.times >= 0) & (ds.times < 0.05)].mean(), rtol=1e-5)
        np.testing.assert_allclose(out[0, 20], ds.epochs[0, 1, (ds.times >= 0) & (ds.times < 0.05)].mean(), rtol=1e-5)

    def test_epochs_input_is_float32_and_unknown_kind_rejected(self):
        ds = make_dataset()
        self.assertEqual(build_input(ds, "epochs").dtype, np.float32)
        with self.assertRaises(ValueError):
            build_input(ds, "wavelets_only")
```

- [ ] **Step 3: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_data -v`
Expected: FAIL với `ImportError` (chưa có `src.data`)

- [ ] **Step 4: Cài đặt `src/data.py` và `tests/synthetic.py`**

`load_dataset` gọi `common.load_epochs` và `thresholding.slice_feature_window(..., config["features"]["window"])`, nhân 1e6, rồi gọi `features.load_features` nếu `features.npy` tồn tại. Nếu `y` hoặc `groups` không khớp giữa hai nguồn thì báo `ValueError`. Các đoạn của `erp_bins` là `[t0, t0+bin)`, với `t0` chạy từ `times[0]` theo bước `bin_ms/1000`, chỉ giữ đoạn đầy đủ. Tập con features lọc theo phần sau `"__"`: bắt đầu bằng `p300_`, hoặc `p300_` / `log10_power_`. Tạm thời `build_input(..., align="ea")` báo `NotImplementedError` (sẽ làm ở Task 2).

- [ ] **Step 5: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_data -v`
Expected: 3 test PASS

- [ ] **Step 6: Commit**

```bash
git add src/data.py tests/synthetic.py tests/test_data.py
git commit -m "feat: add dataset loader and input representations (features subsets, ERP bins, epochs)"
```

---

### Task 2: Euclidean Alignment

**Files:**
- Modify: `src/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `Dataset`, `build_input` (Task 1)
- Produces: `euclidean_align(epochs: np.ndarray, groups: np.ndarray) -> np.ndarray` (cùng shape, float32). `build_input(ds, kind, align="ea")` hợp lệ với `"epochs"` và `"erp_bins"` (EA được áp dụng **trước khi** tạo các đoạn ERP). Với `features*` thì báo `ValueError`.

- [ ] **Step 1: Viết test thất bại**

```python
    def test_ea_whitens_each_subject_mean_covariance(self):
        ds = make_dataset()
        x = euclidean_align(ds.epochs, ds.groups)
        for s in np.unique(ds.groups):
            xs = x[ds.groups == s].astype(np.float64)
            r = np.mean([e @ e.T / e.shape[1] for e in xs], axis=0)
            np.testing.assert_allclose(r, np.eye(r.shape[0]), atol=1e-3)

    def test_ea_ignores_labels(self):
        ds = make_dataset()
        flipped = dataclasses.replace(ds, y=1 - ds.y)
        np.testing.assert_array_equal(build_input(ds, "epochs", "ea"), build_input(flipped, "epochs", "ea"))

    def test_ea_rejected_for_handcrafted_features(self):
        with self.assertRaises(ValueError):
            build_input(make_dataset(), "features", "ea")
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_data -v`
Expected: 3 test mới FAIL

- [ ] **Step 3: Cài đặt `euclidean_align`**

Tính R^{-1/2} bằng `scipy.linalg.eigh` trên R_s đã cộng thêm `1e-10·trace(R_s)/C·I` để ổn định số; tính toán bằng float64 rồi trả về float32.

- [ ] **Step 4: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_data -v`
Expected: 6 test PASS

- [ ] **Step 5: Commit**

```bash
git add src/data.py tests/test_data.py
git commit -m "feat: add per-subject Euclidean Alignment for epoch-based inputs"
```

---

### Task 3: Estimator chung và registry cho ML

**Files:**
- Create: `src/models/estimators.py`, `src/models/registry.py`, `tests/test_estimators.py`
- Modify: `src/models/__init__.py` (chỉ giữ docstring; bỏ `MODELS` và `build_pipeline`)

**Interfaces:**
- Consumes: `src/models/{lda,svm,random_forest,logistic_regression,xdawn_riemann}.py::build(config)` và `NAME` (giữ nguyên)
- Produces:
  - `class SklearnEstimator: __init__(self, factory: Callable[[], BaseEstimator], scale: bool = True)`; `fit(self, x_tr, y_tr, x_val=None, y_val=None) -> SklearnEstimator` (bỏ qua val); `score(self, x) -> np.ndarray` (float64); thuộc tính `default_threshold: float`, được gán trong `fit` (0.0 nếu estimator cuối có `decision_function`, ngược lại 0.5 với `predict_proba[:, 1]`); `n_params: int | None = None`
  - `@dataclass(frozen=True) class ModelSpec: key: str; name: str; family: Literal["ML","DL"]; default_input: str; accepts: tuple[str, ...]; build: Callable[[dict, str], object]` (tham số thứ hai là `device`)
  - `MODEL_SPECS: dict[str, ModelSpec]` với key `lda, svm, random_forest, logistic_regression, xdawn_riemann` (DL bổ sung ở Task 4). `accepts`: 4 mô hình sklearn nhận `("features","features_p300","features_p300_power","erp_bins")`; xDAWN nhận `("epochs",)` với `scale=False`
  - `get_spec(key: str) -> ModelSpec` (báo `KeyError` kèm danh sách key hợp lệ)

- [ ] **Step 1: Viết test thất bại**

```python
class EstimatorTests(unittest.TestCase):
    def test_every_ml_model_fits_and_scores_synthetic_inputs(self):
        ds = make_dataset(); config = load_config()
        for key in ("lda", "svm", "random_forest", "logistic_regression", "xdawn_riemann"):
            spec = get_spec(key)
            x = build_input(ds, spec.default_input if key != "xdawn_riemann" else "epochs")
            est = spec.build(config, "cpu").fit(x, ds.y)
            s = est.score(x)
            self.assertEqual(s.shape, (len(ds.y),)); self.assertTrue(np.isfinite(s).all())
            self.assertGreater(roc_auc_score(ds.y, s), 0.6, key)

    def test_default_threshold_matches_score_type(self):
        ds = make_dataset(); config = load_config(); x = build_input(ds, "features")
        self.assertEqual(get_spec("lda").build(config, "cpu").fit(x, ds.y).default_threshold, 0.0)
        self.assertEqual(get_spec("random_forest").build(config, "cpu").fit(x, ds.y).default_threshold, 0.5)
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_estimators -v`
Expected: FAIL với `ImportError`

- [ ] **Step 3: Cài đặt `estimators.py` và `registry.py`**

`SklearnEstimator.fit` dựng `make_pipeline(StandardScaler(), factory())` khi `scale=True`. RF trong test có thể chạy chậm: test được phép set `config["training"]["rf_estimators"]=20`.

- [ ] **Step 4: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_estimators -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/models/ tests/test_estimators.py
git commit -m "feat: add common estimator interface and ML model registry"
```

---

### Task 4: TorchEstimator (chuyển vòng lặp train DL)

**Files:**
- Create: `src/dl/estimator.py`, `tests/test_torch_estimator.py`
- Modify: `src/models/registry.py` (thêm 4 mô hình DL)

**Interfaces:**
- Consumes: `src/dl/models/*::build(config, input_shape) -> (nn.Module, arch_kwargs)`; `thresholding.tune_threshold`
- Produces:
  - `class TorchEstimator: __init__(self, key: str, config: dict, device: str = "auto")`; `fit(self, x_tr, y_tr, x_val, y_val) -> TorchEstimator` (bắt buộc có val; early stopping theo AP trên inner-val, giữ trọng số tốt nhất, `patience`/`max_epochs`/`lr`/`weight_decay`/`loss`/`pos_weight = n_neg/n_pos` lấy từ `config["deep_learning"]`); `score(self, x) -> np.ndarray` trả xác suất sigmoid; `default_threshold = 0.5`; `history: pd.DataFrame` gồm các cột `epoch, train_loss, val_loss, val_ap, lr`; `n_params: int`; `save(self, path: Path) -> None`; `@classmethod load(cls, path: Path, config: dict, device: str = "auto") -> TorchEstimator`
  - Định dạng file `.pt` được giữ để `explain.py` dùng: `{"key", "state_dict", "arch_kwargs", "input_shape", "norm_mean", "norm_std", "best_epoch", "n_params"}`
  - Registry: `mlp` (`accepts=("features","features_p300","features_p300_power","erp_bins")`, `default_input="features"`), `eegnet`, `eegnet_attention`, `shallow_convnet` (`accepts=("epochs",)`)
  - Chuẩn hóa: nếu input 3 chiều thì theo kênh, axis=(0,2); nếu 2 chiều thì theo cột; tính trên `x_tr` (D6)

- [ ] **Step 1: Viết test thất bại**

```python
class TorchEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(); self.config["deep_learning"].update(max_epochs=3, patience=2, batch_size=32)
        self.ds = make_dataset(); tr = np.isin(self.ds.groups, np.unique(self.ds.groups)[:4]); self.tr, self.va = tr, ~tr

    def test_eegnet_fits_scores_and_records_history(self):
        x = build_input(self.ds, "epochs")
        est = get_spec("eegnet").build(self.config, "cpu").fit(x[self.tr], self.ds.y[self.tr], x[self.va], self.ds.y[self.va])
        s = est.score(x[self.va])
        self.assertTrue(((s >= 0) & (s <= 1)).all())
        self.assertLessEqual(len(est.history), 3); self.assertGreater(est.n_params, 0)

    def test_save_load_roundtrip_gives_identical_scores(self):
        x = build_input(self.ds, "features")
        est = get_spec("mlp").build(self.config, "cpu").fit(x[self.tr], self.ds.y[self.tr], x[self.va], self.ds.y[self.va])
        with tempfile.TemporaryDirectory() as d:
            est.save(Path(d) / "m.pt")
            again = TorchEstimator.load(Path(d) / "m.pt", self.config, "cpu")
        np.testing.assert_allclose(est.score(x), again.score(x), rtol=1e-5)

    def test_fit_without_validation_is_rejected(self):
        x = build_input(self.ds, "features")
        with self.assertRaises(ValueError):
            get_spec("mlp").build(self.config, "cpu").fit(x, self.ds.y, None, None)
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_torch_estimator -v`
Expected: FAIL với `ImportError`

- [ ] **Step 3: Cài đặt `TorchEstimator`**

Chuyển `resolve_device`, `seed_everything`, `_make_loss_fn`, `_predict_probs` và vòng lặp epoch trong `src/dl/training.py:200-300` sang file mới (giữ nguyên logic: AdamW, ReduceLROnPlateau theo val AP, clip grad 2.0). Engine sẽ gọi `seed_everything` trước khi build model (Task 5).

- [ ] **Step 4: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_torch_estimator -v`
Expected: 3 test PASS

- [ ] **Step 5: Commit**

```bash
git add src/dl/estimator.py src/models/registry.py tests/test_torch_estimator.py
git commit -m "feat: wrap DL training loop as TorchEstimator with the common interface"
```

---

### Task 5: Engine CV thống nhất

**Files:**
- Create: `src/cv.py`, `tests/test_cv.py`

**Interfaces:**
- Consumes: `Dataset`, `build_input` (Task 1–2); `get_spec`, `SklearnEstimator`, `TorchEstimator` (Task 3–4); `evaluation.group_splits`, `evaluation.classification_metrics`, `thresholding.split_inner_subjects`, `thresholding.tune_threshold`; `common.fingerprint`, `common.write_json`, `common.read_json`
- Produces:
  - `@dataclass(frozen=True) class RunSpec: model: str; input: str | None = None; align: str | None = None`. Property `run_id: str` theo D7. `resolved_input(self) -> str`. `validate(self) -> None` báo `ValueError` nếu input không nằm trong `spec.accepts`, hoặc nếu `align="ea"` đi với input bắt đầu bằng `features`, hoặc nếu `align` khác `None` và khác `"ea"`
  - `THRESHOLD_METRICS` (theo Global Constraints)
  - `load_or_create_splits(config: dict, ds: Dataset) -> list[tuple[np.ndarray, np.ndarray]]`: đọc/ghi `artifacts/cv_splits.json` dạng `[{"fold", "train_subjects", "test_subjects"}]`; nếu file đã có mà khác split tính lại thì báo `RuntimeError` (D9)
  - `run_cv(config: dict, ds: Dataset, spec: RunSpec, device: str = "auto", overwrite: bool = False) -> pd.DataFrame` trả về DataFrame 1 dòng tổng hợp và ghi các file theo D7. Các cột theo D8. Tổng hợp thêm các cột `model, run_id, family, input, align, n_params`
  - `config_hash(config: dict, spec: RunSpec) -> str` = `fingerprint` của `{spec, training, deep_learning nếu là DL, xdawn nếu là xdawn, features.window, seed, splits}`

- [ ] **Step 1: Viết test thất bại**

```python
class CVTests(unittest.TestCase):
    # setUp: tempdir artifacts, config["paths"]["artifacts"]=tmp, config["training"]["cv_folds"]=3, rf_estimators=20, DL max_epochs=2

    def test_outputs_have_fixed_schema_and_every_trial_scored_once(self):
        summary = run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        run = self.root / "runs" / "lda"
        oof = pd.read_csv(run / "oof_predictions.csv")
        self.assertEqual(sorted(oof.trial_index), list(range(len(self.ds.y))))
        self.assertListEqual(list(oof.columns), ["trial_index","subject","fold","y_true","score","y_pred","y_pred_tuned"])
        for m in THRESHOLD_METRICS:
            self.assertIn(f"{m}_tuned_mean", summary.columns)
        for c in ("inner_val_ap_mean", "inner_train_f1_tuned_mean", "threshold_tuned_mean", "roc_auc_mean"):
            self.assertIn(c, summary.columns)

    def test_tuned_threshold_does_not_depend_on_outer_test_labels(self):
        a = run_cv(self.config, self.ds, RunSpec("lda"), device="cpu", overwrite=True)
        folds_a = pd.read_csv(self.root / "runs/lda/metrics_per_fold.csv")
        _, test = load_or_create_splits(self.config, self.ds)[0]
        y = self.ds.y.copy(); y[test] = 1 - y[test]
        run_cv(self.config, dataclasses.replace(self.ds, y=y), RunSpec("lda"), device="cpu", overwrite=True)
        folds_b = pd.read_csv(self.root / "runs/lda/metrics_per_fold.csv")
        self.assertAlmostEqual(folds_a.threshold_tuned[0], folds_b.threshold_tuned[0])

    def test_resume_skips_matching_run_and_reruns_when_config_changes(self):
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        stamp = (self.root / "runs/lda/done.json").stat().st_mtime_ns
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertEqual(stamp, (self.root / "runs/lda/done.json").stat().st_mtime_ns)
        self.config["training"]["lda_priors"] = [0.4, 0.6]
        run_cv(self.config, self.ds, RunSpec("lda"), device="cpu")
        self.assertNotEqual(stamp, (self.root / "runs/lda/done.json").stat().st_mtime_ns)

    def test_dl_run_saves_fold_models_and_history(self):
        run_cv(self.config, self.ds, RunSpec("eegnet", align="ea"), device="cpu")
        run = self.root / "runs" / "eegnet__ea"
        self.assertEqual(len(list((run / "models").glob("fold*.pt"))), 3)
        self.assertTrue((run / "history.csv").exists())

    def test_saved_splits_mismatch_is_rejected(self):
        load_or_create_splits(self.config, self.ds)
        path = self.root / "cv_splits.json"; data = json.loads(path.read_text())
        data[0]["test_subjects"], data[1]["test_subjects"] = data[1]["test_subjects"], data[0]["test_subjects"]
        path.write_text(json.dumps(data))
        with self.assertRaises(RuntimeError):
            load_or_create_splits(self.config, self.ds)

    def test_run_id_and_validation(self):
        self.assertEqual(RunSpec("lda", "erp_bins", "ea").run_id, "lda__erp_bins__ea")
        self.assertEqual(RunSpec("lda", "features").run_id, "lda")
        with self.assertRaises(ValueError):
            RunSpec("eegnet", "features").validate()
        with self.assertRaises(ValueError):
            RunSpec("svm", "features", "ea").validate()
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_cv -v`
Expected: FAIL với `ImportError`

- [ ] **Step 3: Cài đặt `src/cv.py`**

Mỗi fold làm theo thứ tự (D1): (1) `seed_everything(seed+fold)` nếu là DL; (2) inner split; (3) `est = spec.build(config, device).fit(x[in_tr], y[in_tr], x[in_val], y[in_val])`; (4) `s_val = est.score(x[in_val])` rồi `t = tune_threshold(y[in_val], s_val, "f1")`; (5) tính `inner_train_f1_tuned` trên `x[in_tr]` với ngưỡng t, và `inner_val_ap`, `inner_val_f1_tuned`; (6) chấm `x[test]`, dự đoán với `est.default_threshold` và với `t`; (7) tính metric theo fold và theo subject (cả hai loại ngưỡng). Đầu vào được tạo **một lần** cho mỗi lần chạy bằng `build_input(ds, spec.resolved_input(), spec.align)`. `done.json` (chứa `config_hash`, `run_id`, `seconds`) được ghi **sau cùng**. Khi chạy lại, xóa thư mục run cũ trước khi ghi.

- [ ] **Step 4: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_cv -v`
Expected: 6 test PASS

- [ ] **Step 5: Commit**

```bash
git add src/cv.py tests/test_cv.py
git commit -m "feat: add unified subject-wise CV engine with inner-val threshold tuning"
```

---

### Task 6: Định nghĩa thực nghiệm và CLI

**Files:**
- Create: `src/experiments.py`, `src/run.py`, `tests/test_run.py`

**Interfaces:**
- Consumes: `RunSpec`, `run_cv`, `load_dataset` (Task 1, 5)
- Produces:
  - `EXPERIMENTS: dict[str, list[RunSpec]]` với các key `"E1","E2","E3","E4a","E4b"`, nội dung đúng bảng ở mục 3 của spec. Trong E2 chỉ liệt kê 6 run mới, E3 chỉ liệt kê 3 run mới.
  - `ALL_RUNS: list[RunSpec]` là danh sách gộp đã loại trùng theo `run_id`, có đúng 20 phần tử
  - `run(config, specs: list[RunSpec], device="auto", overwrite=False) -> pd.DataFrame`: gọi `validate()` cho **tất cả** spec trước, rồi mới chạy lần lượt
  - CLI: `python -m src.run (--model KEY [--input KIND] [--align ea] | --experiment NAME | --all) [--device auto|cpu|cuda|mps] [--overwrite] [--config PATH] [--artifacts PATH]`

- [ ] **Step 1: Viết test thất bại**

```python
class RunTests(unittest.TestCase):
    def test_experiment_catalogue_matches_spec(self):
        ids = [s.run_id for s in ALL_RUNS]
        self.assertEqual(len(ids), 20); self.assertEqual(len(set(ids)), 20)
        self.assertEqual([s.run_id for s in EXPERIMENTS["E1"]], ["lda","svm","random_forest","logistic_regression"])
        self.assertIn("lda__erp_bins__ea", [s.run_id for s in EXPERIMENTS["E3"]])
        for s in ALL_RUNS: s.validate()

    def test_invalid_combination_fails_before_any_training(self):
        with patch("src.run.run_cv") as fake:
            with self.assertRaises(ValueError):
                run(self.config, [RunSpec("lda"), RunSpec("svm", "features", "ea")])
            fake.assert_not_called()

    def test_cli_runs_one_model_on_synthetic_artifacts(self):
        # ghi make_dataset() ra tmp artifacts (X.npy volt, y, groups, ch_names, times, metadata.json, features)
        subprocess.run([sys.executable, "-m", "src.run", "--model", "lda", "--input", "erp_bins",
                        "--artifacts", str(self.root), "--device", "cpu"], check=True)
        self.assertTrue((self.root / "runs/lda__erp_bins/done.json").exists())
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_run -v`
Expected: FAIL với `ImportError`

- [ ] **Step 3: Cài đặt `experiments.py` và `run.py`**

Hàm ghi dataset tổng hợp ra đĩa đặt trong `tests/synthetic.py` với tên `write_artifacts(ds: Dataset, root: Path) -> None`. Hàm này phải tạo đúng schema mà `load_epochs` và `load_features` kiểm tra, bao gồm `metadata.json` (`shape`, `units="V"`, `sfreq`, `subjects`) và `feature_metadata.json`. Xem các trường bắt buộc trong `src/common.py:129` và `src/features.py:163`.

- [ ] **Step 4: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_run -v`
Expected: 3 test PASS

- [ ] **Step 5: Commit**

```bash
git add src/experiments.py src/run.py tests/synthetic.py tests/test_run.py
git commit -m "feat: add E1-E4 experiment catalogue and single run CLI"
```

---

### Task 7: Tổng hợp và so sánh (E5)

**Files:**
- Create: `src/compare.py`, `tests/test_compare.py`

**Interfaces:**
- Consumes: các file trong `artifacts/runs/*/` (D7, D8); `EXPERIMENTS` (Task 6)
- Produces:
  - `collect_runs(root: Path) -> pd.DataFrame`: gộp `metrics.csv` của mọi run có `done.json`
  - `select_best(summary: pd.DataFrame, family: str) -> str`: trả về `run_id` có `inner_val_ap_mean` lớn nhất (D10)
  - `paired_wilcoxon(root: Path, run_a: str, run_b: str, metric: str) -> dict` với các khóa `run_a, run_b, metric, mean_a, mean_b, mean_diff, wins_b, wins_a, n_subjects, p_value`; dùng `scipy.stats.wilcoxon(zero_method="wilcox")` trên các subject chung của `metrics_per_subject.csv`
  - `run(config) -> None` ghi ra `artifacts/comparison/`: `summary.csv` (mọi run), `E1.csv` … `E4b.csv` (lọc theo catalogue, gồm cả các run tham chiếu lấy từ bước trước như ở mục 3 của spec), `wilcoxon.csv` (4 metric của D10), `f1_tuned_by_experiment.png`
  - CLI: `python -m src.compare [--config] [--artifacts]`

- [ ] **Step 1: Viết test thất bại**

```python
class CompareTests(unittest.TestCase):
    # setUp: chạy run_cv cho RunSpec("lda") và RunSpec("mlp") trên synthetic (3 fold, DL max_epochs=2)

    def test_best_is_selected_by_inner_validation_not_test(self):
        s = collect_runs(self.root)
        s.loc[s.run_id == "lda", "f1_tuned_mean"] = 0.0           # test metric thấp
        s.loc[s.run_id == "lda", "inner_val_ap_mean"] = 1.0       # inner-val cao
        self.assertEqual(select_best(s, "ML"), "lda")

    def test_wilcoxon_uses_paired_subjects(self):
        r = paired_wilcoxon(self.root, "lda", "mlp", "f1_tuned")
        self.assertEqual(r["n_subjects"], 6)
        self.assertEqual(r["wins_a"] + r["wins_b"] <= 6, True)

    def test_run_writes_all_tables(self):
        compare_run(self.config)
        for name in ("summary.csv", "wilcoxon.csv", "E1.csv", "f1_tuned_by_experiment.png"):
            self.assertTrue((self.root / "comparison" / name).exists(), name)
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_compare -v`
Expected: FAIL với `ImportError`

- [ ] **Step 3: Cài đặt `src/compare.py`**

Có thể tái sử dụng logic thắng/thua và p-value trong `src/compare_all.py:43-72`. Khi chỉ có run của một family thì vẫn ghi `summary.csv` và các bảng E, còn `wilcoxon.csv` để trống kèm log cảnh báo.

- [ ] **Step 4: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_compare -v`
Expected: 3 test PASS

- [ ] **Step 5: Commit**

```bash
git add src/compare.py tests/test_compare.py
git commit -m "feat: add unified comparison with inner-val model selection and paired Wilcoxon"
```

---

### Task 8: XAI cho DL và ML (E6)

**Files:**
- Create: `src/xai_metrics.py`, `src/explain_ml.py`, `src/explain.py`, `tests/test_explain.py`
- Modify: `src/dl/explain.py` (đọc mô hình qua `TorchEstimator.load` từ `artifacts/runs/<run_id>/models/`; thêm Integrated Gradients; bỏ phần tự tính đường dẫn và cắt cửa sổ, dùng `build_input` thay thế)

**Interfaces:**
- Consumes: `TorchEstimator.load` (Task 4); `run.json` của run (lưu `RunSpec`); `load_or_create_splits` (Task 5); `mapping.compute_group_erps`
- Produces:
  - `alignment_metrics(attr: np.ndarray, reference: np.ndarray, times_s: np.ndarray, p300=(0.3, 0.6)) -> dict` với các khóa `spearman_r, pearson_r, cosine, p300_enrichment`. Hai mảng cùng shape (C, T) và lấy trị tuyệt đối trước khi so sánh. `p300_enrichment` = tỉ lệ attribution trung bình trong cửa sổ p300 chia cho trung bình toàn cửa sổ. Hàm được tách ra từ phần tính tương tự đang có trong `src/dl/explain.py`.
  - `integrated_gradients(model, x: np.ndarray, steps: int = 32, batch_size: int = 64, device="cpu") -> np.ndarray` (cùng shape với x, baseline là 0)
  - `activation_pattern(x: np.ndarray, scores: np.ndarray) -> np.ndarray` = Cov(x_d, s)/Var(s) với mọi cột d (Haufe 2014)
  - `explain_run(config, run_id: str, device="auto") -> dict` (luôn có khóa `top_channels: list[str]`, gồm 5 kênh có tổng |attribution| lớn nhất, xếp giảm dần; `alignment: dict` lấy từ `alignment_metrics`; với DL có thêm `integrated_gradients`, `occlusion`, `faithfulness`): ghi `xai/xai_summary.json` cùng các hình. Run DL dùng epochs thì làm IG + occlusion + faithfulness trên outer test của từng fold (dùng fold model tương ứng). Run có input `erp_bins` thì làm Haufe pattern trên điểm OOF, reshape về (C, n_bins), rồi so với ERP |Target − Standard| đã gom theo cùng các đoạn. Run có input `features*` thì báo `ValueError`.
  - CLI: `python -m src.explain --run RUN_ID [--device]`

- [ ] **Step 1: Viết test thất bại**

```python
class ExplainTests(unittest.TestCase):
    def test_haufe_pattern_recovers_planted_direction(self):
        rng = np.random.default_rng(0); x = rng.normal(size=(500, 5)); s = x[:, 2] * 3 + rng.normal(size=500) * 0.1
        self.assertEqual(int(np.argmax(np.abs(activation_pattern(x, s)))), 2)

    def test_alignment_metrics_perfect_for_identical_maps(self):
        ref = np.abs(np.random.default_rng(1).normal(size=(4, 251)))
        m = alignment_metrics(ref, ref, np.arange(251) / 250)
        self.assertAlmostEqual(m["spearman_r"], 1.0); self.assertAlmostEqual(m["cosine"], 1.0)

    def test_explain_erp_lda_run_peaks_on_pz(self):
        # run_cv(RunSpec("lda", "erp_bins")) trên synthetic (bump đặt trên Pz)
        summary = explain_run(self.config, "lda__erp_bins", device="cpu")
        self.assertEqual(summary["top_channels"][0], "Pz")

    def test_explain_eegnet_run_writes_summary(self):
        # run_cv(RunSpec("eegnet")) với max_epochs=2
        summary = explain_run(self.config, "eegnet", device="cpu")
        self.assertIn("integrated_gradients", summary); self.assertIn("faithfulness", summary)
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_explain -v`
Expected: FAIL với `ImportError`

- [ ] **Step 3: Cài đặt** các hàm và CLI theo Interfaces. Giữ nguyên cách tính occlusion 50 ms và faithfulness top-10%/top-20% của `src/dl/explain.py:39-112`, chỉ thay nguồn dữ liệu.

- [ ] **Step 4: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_explain -v`
Expected: 4 test PASS

- [ ] **Step 5: Commit**

```bash
git add src/xai_metrics.py src/explain_ml.py src/explain.py src/dl/explain.py tests/test_explain.py
git commit -m "feat: add run-based XAI with Integrated Gradients for DL and Haufe patterns for ERP-LDA"
```

---

### Task 9: Cluster permutation test cho Target − Standard

**Files:**
- Modify: `src/mapping.py`
- Test: `tests/test_mapping.py`

**Interfaces:**
- Consumes: `mapping.compute_group_erps(x, y, groups)` (giữ nguyên)
- Produces: `cluster_test(x: np.ndarray, y: np.ndarray, groups: np.ndarray, channels, sfreq: float, times: np.ndarray, n_permutations: int = 1000, seed: int = 42) -> pd.DataFrame` với các cột `cluster, p_value, t_start_ms, t_end_ms, channels, sum_t`. Hàm dùng `mne.stats.spatio_temporal_cluster_1samp_test` trên hiệu Target − Standard theo từng subject, có shape (S, T, C), với adjacency lấy từ `mne.channels.find_ch_adjacency(info, "eeg")` (montage `standard_1005`). `mapping.run` ghi thêm `artifacts/mapping/cluster_test.csv` và `cluster_test.png` (topomap của các cluster có p < 0.05).

- [ ] **Step 1: Viết test thất bại**

```python
class MappingTests(unittest.TestCase):
    def test_cluster_test_finds_planted_pz_effect_around_400ms(self):
        ds = make_dataset(n_subjects=10)
        df = cluster_test(ds.epochs * 1e-6, ds.y, ds.groups, ds.channels, ds.sfreq, ds.times, n_permutations=200)
        sig = df[df.p_value < 0.05]
        self.assertFalse(sig.empty)
        self.assertIn("Pz", sig.iloc[0].channels)
        self.assertLess(sig.iloc[0].t_start_ms, 400); self.assertGreater(sig.iloc[0].t_end_ms, 400)
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_mapping -v`
Expected: FAIL (`cluster_test` chưa có)

- [ ] **Step 3: Cài đặt `cluster_test`** (theo đúng đơn vị đầu vào của `compute_group_erps`, tức volt, rồi đổi sang µV bên trong hàm) và nối vào `mapping.run`.

- [ ] **Step 4: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_mapping -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mapping.py tests/test_mapping.py
git commit -m "feat: add spatio-temporal cluster permutation test for Target minus Standard"
```

---

### Task 10: Notebook tiếng Anh và helper hiển thị

**Files:**
- Create: `notebooks/main.ipynb`
- Modify: `src/notebook.py` (viết lại để đọc `artifacts/runs` và `artifacts/comparison`)
- Test: `tests/test_notebook.py`

**Interfaces:**
- Consumes: CLI của Task 6–9; `compare.collect_runs`
- Produces:
  - `src/notebook.py`: `setup_environment(repo_url: str) -> tuple[Path, Path, Path]` trả về `(repo_dir, artifacts_dir, raw_dir)` cho Colab/Kaggle/local; **không** chạy `git pull` mà checkout tag hoặc commit cố định qua tham số `ref`. Thêm `run_module(module: str, *args, artifacts: Path) -> None` (stream log), `show_run(artifacts: Path, run_id: str) -> None` (bảng tổng hợp và theo fold, ROC/PR, confusion matrix, training curves nếu có), `show_experiment(artifacts: Path, name: str) -> None` (đọc `comparison/<name>.csv`, hiển thị bảng gồm cột mặc định và cột tuned)
  - `notebooks/main.ipynb` có đúng các section sau (mỗi section gồm 1 cell markdown và tối đa 2 cell code): `0 Setup` · `1 Data & preprocessing QC` · `2 Features` · `3 E0/E1 Baselines & threshold` · `4 E2 Feature ablation` · `5 E3 ERP-LDA, xDAWN, EA` · `6 E4 Deep learning` · `7 E5 ML vs DL` · `8 E6 Explainability` · `9 Brain mapping & cluster test`

- [ ] **Step 1: Viết test thất bại**

```python
class NotebookTests(unittest.TestCase):
    def test_main_notebook_is_english_parses_and_has_required_sections(self):
        nb = json.loads(Path("notebooks/main.ipynb").read_text())
        heads = [c["source"][0] for c in nb["cells"] if c["cell_type"] == "markdown" and c["source"]]
        for tag in ("E0/E1", "E2", "E3", "E4", "E5", "E6", "cluster"):
            self.assertTrue(any(tag in h for h in heads), tag)
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                ast.parse("".join(l for l in c["source"] if not l.lstrip().startswith(("!", "%"))))
        text = json.dumps(nb)
        self.assertNotRegex(text, "[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệ]")
        self.assertNotIn("git\", \"-C", text)

    def test_show_experiment_reads_comparison_table(self):
        # tạo artifacts/comparison/E1.csv giả có cột f1_mean, f1_tuned_mean
        with patch("src.notebook.display") as d:
            show_experiment(self.root, "E1")
        d.assert_called()
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `.venv/bin/python -m unittest tests.test_notebook -v`
Expected: FAIL (chưa có notebook)

- [ ] **Step 3: Viết `src/notebook.py` và `notebooks/main.ipynb`.** Cell code chỉ gọi các helper, ví dụ `run_module("src.run", "--experiment", "E2", artifacts=ARTIFACTS)` rồi `show_experiment(ARTIFACTS, "E2")`.

- [ ] **Step 4: Chạy test để xác nhận đã pass**

Run: `.venv/bin/python -m unittest tests.test_notebook -v`
Expected: 2 test PASS

- [ ] **Step 5: Commit**

```bash
git add notebooks/main.ipynb src/notebook.py tests/test_notebook.py
git commit -m "feat: add English E0-E6 notebook backed by unified runs"
```

---

### Task 11: Dọn dẹp, README và chạy toàn bộ test

**Files:**
- Delete: `src/train_lda.py`, `src/train_svm.py`, `src/train_random_forest.py`, `src/train_logistic_regression.py`, `src/train_mlp.py`, `src/train_eegnet.py`, `src/train_eegnet_attention.py`, `src/train_shallow_convnet.py`, `src/train_ml.py`, `src/train_dl.py`, `src/train_xdawn_riemann.py`, `src/training.py`, `src/dl/training.py`, `src/compare_ml.py`, `src/compare_dl.py`, `src/compare_all.py`, `src/diagnostics.py`, `src/backends.py`, `src/explain_dl.py`, `requirements-gpu.txt`, `notebooks/colab_workflow.ipynb`, `notebooks/unified_ml_dl_workflow.ipynb`, `tests/test_modular_workflow.py`, `tests/test_ml_dl_upgrade.py`, `tests/test_notebook_reporting.py`
- Modify: `tests/test_pipeline.py` (bỏ các test import `train_ml`/các hàm đánh giá cũ của `visualize`; giữ các test cho preprocess, features, ERP CI, metric), `src/visualize.py` (bỏ `validated_evaluation`, `plot_roc_pr`, `plot_confusions`, `plot_importance`, `plot_metrics_table`, `export_all_figures`, `main` nếu không còn ai dùng; giữ `save_figure`, `plot_erp`, `plot_distributions`, `subject_confidence_interval`), `README.md` (mục 5–8: thay bằng bảng E0–E6, danh sách run_id, các lệnh CLI mới, cấu trúc thư mục mới), `src/models/__init__.py`

**Interfaces:**
- Consumes: mọi thứ ở trên. Không còn import nào trỏ tới file đã xóa.

- [ ] **Step 1: Xóa file và sửa import**

```bash
git rm src/train_*.py src/training.py src/dl/training.py src/compare_ml.py src/compare_dl.py src/compare_all.py \
  src/diagnostics.py src/backends.py src/explain_dl.py requirements-gpu.txt \
  notebooks/colab_workflow.ipynb notebooks/unified_ml_dl_workflow.ipynb \
  tests/test_modular_workflow.py tests/test_ml_dl_upgrade.py tests/test_notebook_reporting.py
grep -rnE "train_ml|training import|compare_all|compare_ml|compare_dl|backends|diagnostics|explain_dl|dl\.training" src tests notebooks README.md
```
Expected: lệnh `grep` không in ra dòng nào sau khi đã sửa xong các import còn sót.

- [ ] **Step 2: Chạy toàn bộ test**

Run: `.venv/bin/python -m unittest discover -s tests -v`
Expected: mọi test PASS, 0 lỗi import

- [ ] **Step 3: Smoke test end-to-end trên dataset tổng hợp**

Run (trong cùng một shell): `SMOKE=$(mktemp -d)`, sau đó `.venv/bin/python -c "import sys; from pathlib import Path; from tests.synthetic import make_dataset, write_artifacts; write_artifacts(make_dataset(), Path(sys.argv[1]))" "$SMOKE"`, rồi `.venv/bin/python -m src.run --experiment E1 --artifacts "$SMOKE" --device cpu` và `.venv/bin/python -m src.compare --artifacts "$SMOKE"`.
Expected: file `$SMOKE/comparison/E1.csv` có 4 dòng.

- [ ] **Step 4: Cập nhật README** (thay bảng kết quả bằng khung E0–E6 với các cột default/tuned, thay mọi lệnh cũ bằng `src.run`, `src.compare`, `src.explain`, `src.mapping`). Thêm ghi chú về D1 (E0 chạy lại khác báo cáo tiến độ vì train trên 80% subject) và D5 (EA là offline, transductive theo từng subject).

- [ ] **Step 5: Commit**

```bash
git add -A src tests notebooks README.md requirements*.txt
git commit -m "refactor: remove legacy per-model engines, CLIs and notebooks; document E0-E6 workflow"
```
