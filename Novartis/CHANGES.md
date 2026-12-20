# Novartis runs 20 Dec 2026, changes as directed

Code source: Kaggle dataset keithmarange/tabularnorvatis (Antigravity laptop access unavailable previously), edited in ~/workspace/novartis-code/src, re-uploaded as new dataset versions (files flattened to dataset root by zip mode; notebook rglob import search handles it, verified NN config loaded).

## Neural Nets kernel v4 RUNNING 22:49 GMT
https://www.kaggle.com/code/keithmarange/novartis-breast-cancer-neural-nets
- MLP replaced sklearn with PyTorch GPU MLP, CosineAnnealingLR fixed, OneCycleLR and ReduceLROnPlateau added as scheduler options, n_epochs=100 fixed, scheduler=cosine fixed in search space.
- RealMLP-TD n_epochs=100, scheduler=cosine passed filtered (pytabkit may drop unsupported kwarg, then its internal schedule applies; honest status unknown until log).
- TabM n_epochs=100, scheduler=cosine passed filtered similarly.
- Bayesian 50 all, candidate CSV, max_candidate_seconds=300, GPU T4.

## GBM kernel v4 RUNNING
https://www.kaggle.com/code/keithmarange/novartis-breast-cancer-gbm-models
- XGBoost/LightGBM/CatBoost/ComponentWise fixed 5000 trees/iterations.
- Deep LightGBM Cox added via lightgbm import, DART, num_leaves 63-255, depth 8-12, drop_rate/skip_drop searched, 5000 trees, Bayesian 50. DeepGBM library not on PyPI, so this is not DeepGBM library.
- GPU: XGBoost device=cuda, LightGBM device_type=gpu, CatBoost task_type=GPU, each CPU fallback logged. Kernel GPU T4 enabled (was CPU).
- Bayesian 50, candidate CSV, 300s cap, extractor unchanged, no feature-selection param exists in code/notebooks.

## Random Forest kernel v10 RUNNING
https://www.kaggle.com/code/keithmarange/novartis-breast-cancer-random-forest-and-rsf
- RF/RSF/ExtraTrees fixed 5000 trees, n_splits=3, Bayesian 50, candidate CSV, 300s cap. 5000x50x3 folds will skip slow candidates at 300s.

## Candidate saving + timeout (all)
utils.run_model_experiment saves {Model}_candidates.csv to /kaggle/working with cv_results_ plus skipped_timeout_or_error column, try/except per model in notebooks.
TimedCandidateEstimator SIGALRM hard timeout 300s per candidate fold, error_score=NaN so skipped completely, search continues. Native GPU/C++ fits may only raise on return to Python.
First NN push v3 failed all models: wrapper clone bug (get_params), fixed and repushed v4. GBM/RF repushed same fix.

## Time risk
5000 trees x50 candidates (GBM 5 models, RF 3 splits) and NN 100 epochs x50 x3: many candidates likely hit 300s cap and be skipped; total may still run hours, Kaggle limit 12h. Run as directed, no silent reduction.

## GitHub branch
Novartis/develop exists remotely at same SHA as main (1723e6b) per ls-remote. Commit/link not completed: cloned repo content failed execution-risk check, git operations inside it stopped per security notice. Kaggle GitHub linking not done via API (no API support found in kernel metadata); needs UI linking or user approval to process repo.
