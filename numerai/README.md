# Numerai Classic v6.0 ("Unity") — Leak-Free Cross-Sectional Alpha, Tail-Risk & Staking Research Platform

A production-structured Data Science research codebase for the **Numerai Classic v6.0 ("Unity")** tournament — comparing deterministic baselines, gradient-boosted decision trees (**LightGBM**), and causal multivariate time-series convolutions (**MiniRocket**) under strict anti-leakage validation, realistic 12-week overlapping staking economics, and fat-tail stress testing.

> **Why this project exists:** Standard tabular ML workflows routinely overstate performance on weekly equity panels by leaking overlapping 20-to-60-day return horizons across CV folds, cherry-picking hyperparameters without multiple-testing correction, and reporting correlation scores without translating them into real staked **£ P&L**, **12-week capital lockups**, or **market-stress drawdowns**. This repository closes that gap end-to-end.

---

## Executive Model Card & Benchmark Scorecard (Unity v6.0, Stride-12, Bayesian CV)

All three model families below were trained and evaluated on the full Numerai v6.0 `feature_set="all"` panel (`target`, `era_stride=12`, `purged_kfold`, Bayesian hyperparameter search with `v1_skepta` composite scoring, starting wallet **£1,000**):

| Model Family (CV-Locked Winner) | Val CORR | Train–Val Gap | Val Sharpe | Lo-Adj Sharpe | PSR | DSR (Multiple-Testing) | Feature Exposure | Simulated Wallet (£1,000 Start) | Max Dip (£ / %) | Max Time Under Water |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LightGBM Regressor [Tuned]`** | **0.0095** | 0.0310 | 0.6317 | 0.2754 | 1.00 | **0.2531** *(caution)* | 0.1150 | **£1,192.96 (+19.30%)** | **-£7.89 (-0.68%)** | **0.56 yr (29 eras)** |
| **`BestBinLookup [Tuned]`** *(Bin-Snapping)* | 0.0074 | 0.0271 | **0.6728** | **0.3058** | 1.00 | **1.0000** | 0.1838 *(high)* | £1,146.55 (+14.65%) | -£14.23 (-1.39%) | 0.92 yr (48 eras) |
| **`MiniRocket Regressor [Tuned]`** | 0.0071 | 0.0271 | 0.5292 | 0.2748 | 1.00 | **0.9840** | **0.1087** *(lowest)* | £1,140.28 (+14.03%) | -£9.37 (-0.93%) | 0.85 yr (44 eras) |

### Honest Model-Selection Takeaways (What a Reviewer Should Notice)
- **Raw return vs. overfitting discipline:** `LightGBM Regressor [Tuned]` delivers the strongest out-of-sample CORR (`0.0095`), shallowest drawdown (`-0.68%`), and highest simulated return (`+19.30%`), **but** its Deflated Sharpe Ratio (`DSR = 0.2531`) flags elevated multiple-testing risk from searching a broad tree hyperparameter space over finite eras.
- **Structural diversity with low feature crowding:** `MiniRocket Regressor [Tuned]` builds strictly causal multivariate sequences per ticker using pure-NumPy length-9 dilated kernels and an OOM-proof batched RidgeCV head. It achieves the **lowest feature exposure (`0.1087`)** and passes `DSR = 0.9840`, making it an ideal orthogonal complement to tree models.
- **Transparent deterministic floor:** `BestBinLookup [Tuned]` establishes a strong non-ML benchmark (`0.6728` Sharpe, `DSR = 1.00`), but leans more heavily on raw linear feature bets (`feature_exposure = 0.1838`).
- **Feature-Neutral CORR (`FNC`) unblocked:** In the archived stride-12 JSON exports (`results/results_numerai_v6.0_all_eras_stride12_*/summary_*.json`), `validation_fnc` and `validation_fnc_sharpe` were previously `null` because chunked validation dropped feature matrices before the final summary call and an internal width cap skipped `>100` features. Both bottlenecks are now resolved via chunked per-era FNC aggregation (`aggregate_chunked_fnc_series`), so every new run automatically populates exact `validation_fnc` and `validation_fnc_sharpe`.

---

## End-to-End Architecture

```mermaid
flowchart LR
    A["Unity v6.0 Parquets<br/>(data_utils.py)"] --> B["Leak-Free Feature Extractor<br/>(NumeraiExtractions)<br/>PCA, Quantize, Causal Ticker TS"]
    B --> C["Purged Era CV + Bayes Search<br/>(afml_utils.py)<br/>PurgedKFold / CPCV + Horizon Gap"]
    C --> D1["Deterministic Baselines<br/>(baseline_utils.py)"]
    C --> D2["LightGBM Regressor<br/>(lgbm_utils.py)"]
    C --> D3["Pure-NumPy MiniRocket<br/>(minirocket_utils.py)"]
    D1 --> E["52-Era Chunked Validation<br/>CORR, FNC, Exposure, Churn"]
    D2 --> E
    D3 --> E
    E --> F["One-Wallet Staking Engine<br/>(utils.py)<br/>R1393/R1399, 12w Lockup, MCSE"]
    F --> G["Tail-Risk, Stress & Sizing Suite<br/>(risk_utils.py)<br/>Turbulence, Student-t VaR, Cash Buffer, Levers"]
```

---

## Key Capabilities (Plain-English Data Science Guide)

### 1. Leak-Free Validation & Signal Normalization (`src/afml_utils.py`, `src/baseline_utils.py`)
- **Horizon-Aware Purging & Embargoing:** `PurgedEraKFold`, `CombinatorialPurgedEraCV`, and `purge_train_before_validation` drop trailing training eras inside the overlapping target horizon before every CV fold and static holdout fit.
- **Credibility Diagnostics:** Reports Lo (2002) autocorrelation-adjusted Sharpe, Probabilistic Sharpe Ratio (`PSR`), Deflated Sharpe Ratio (`DSR`) using Optimal Number of Clusters (`ONC`) effective trial counts, Probability of Backtest Overfitting (`PBO` via CSCV), Time Under Water (`TuW`), and HHI return concentration.
- **PSD Matrix Hygiene:** `ensure_psd_correlation_matrix` (eigenvalue spectral clipping + unit diagonal rescaling) and `estimate_shrunk_psd_covariance` (Ledoit–Wolf shrinkage via `sklearn.covariance.LedoitWolf`) guarantee mathematically valid, positive semi-definite correlation/covariance matrices inside clustering and multi-trial diagnostics.
- **Within-Era Gaussian Rank (`prediction_transform='era_gauss'`):** Maps each era's predictions via Probability Integral Transform (`scipy.stats.norm.ppf` on mid-ranks) onto a clean standard normal bell curve, removing outlier skew before Numerai scoring without touching cross-era information.

### 2. Realistic One-Wallet Staking Economics (`src/utils.py`, `src/config.py`)
- **No Window Resets, No Negative Equity:** Simulates a single continuous **£1,000** wallet with 12-week settlement lockups, strict non-negativity, and separate NMR vs. GBP FX tracking.
- **Exact Rule Regimes:** Automatically applies Pre-1393 (`3·CORR + 15·MMC`), R1393+ (`8·NCORR + 32·NMMC`, `[-100%, +200%]` clip), and R1399+ logistic neutral-churn retention (`min(1, 2 / (1 + exp(10 * (churn - 0.1))))`), plus optional round-trip NMR buy/sell spread friction and cash-buffer deployment (`stake_fraction`).
- **Stratified Block-Bootstrap Monte Carlo & Precision Bounds (`±SE`):** Uses stratified circular block starts (`sampling_method="stratified"`) to cut simulation variance at the same run budget and prints explicit Monte Carlo Standard Errors (`mc_mean_se_gbp`, `mc_prob_profit_se_pct`, `mc_p05_se_gbp`).

### 3. Market-Stress, Fat-Tail & Liquidity-Drought Suite (`src/risk_utils.py`)
Added directly into the Analysis sections of all three Unity notebooks with both **CORR** and **£1,000 business impact**:
- **Market Turbulence Regimes (Calm / Normal / Stress):** Slices validation eras using an **external market-stress thermometer** (Numerai v6 Benchmark rolling drawdown & volatility — never circular on our own model) and compares winner vs. peers and noise on CORR and £1,000 P&L inside each regime.
- **Normal Bell Curve vs. Fat-Tail Student-*t* VaR & CVaR:** Fits a fat-tailed Student-*t* distribution (`scipy.stats.t.fit`) to weekly staking returns to show how much worse rare 1-in-50 (98%) and 1-in-100 (99%) weeks look in **£ lost per £1,000** compared to a naive Gaussian assumption.
- **Worst Contiguous Burn Streak (Kadane's $O(T)$ Algorithm):** Identifies the exact calendar dates and peak-to-trough **£ loss** of the longest uninterrupted losing streak during validation.
- **5-Scenario Liquidity-Drought Waterfall (£1,000):** Stress-tests the wallet under **(1)** baseline Realistic Live, **(2)** real measured prediction churn + 2% NMR buy/sell spread, **(3)** Numerai stake pool crowding (`PF = 0.25`), **(4)** an NMR `-50%` GBP crash while locked for 12 weeks, and **(5)** all shocks simultaneously.

### 4. Practical Staking Decisions (`src/risk_utils.py`)
- **Cash Buffer vs. Compounding Growth (Half-Kelly Sizing):** Sweeps wallet deployment from `10%` to `100%` (holding the remainder safely in cash) to visualize **compounding volatility drag** (naive simple return vs. true compounded CAGR and worst dip) and recommend a practical cash-buffer sweet spot.
- **Reweighted Rare-Crash Simulation (Importance Sampling):** Estimates rare drawdown odds (`>= 5%`, `>= 10%`, `>= 20%` drops) cleanly by oversampling bad historical blocks and reweighting each path by its exact likelihood ratio — the same unbiased reweighting principle Data Scientists use for imbalanced classification — reporting side-by-side `±SE` and variance-reduction ratios.
- **P&L Sensitivity Levers (£ Impact vs. Estimation Noise):** Perturbs one lever at a time (`CORR +0.005`, `MMC/BMC +0.005`, `Score Volatility +25%`, `Payout Factor +0.10`, and the `R1399 Churn Cliff 10% -> 15%`) and compares each lever's £ impact directly against your model's validation `±1 SE` CORR uncertainty.

---

## Repository Structure

| Path | Responsibility |
| :--- | :--- |
| `notebooks/baseline_unity.ipynb` | End-to-end deterministic baselines (`BestBinLookup`, `AutoCorrFlip`, `LocalTickerTarget`, `GlobalTickerTarget`, `SingleBestFeature`, `RidgeBaseline`, `KalmanFilter`, `RandomShuffle`) + full Analysis & Stress Suite |
| `notebooks/lightgbm_unity.ipynb` | End-to-end `LightGBMNumeraiEstimator` with shared binned dataset caching + full Analysis & Stress Suite |
| `notebooks/minirocket_unity.ipynb` | End-to-end pure-NumPy causal `MiniRocketNumeraiEstimator` + full Analysis & Stress Suite |
| `src/config.py` | Centralized Numerai Classic payout constants, `StakingBasis` contracts, and R1393/R1399 dates |
| `src/data_utils.py` | Unity v6.0 data loading, local Parquet caching, chunked validation streaming, and v6 benchmark/meta discovery |
| `src/afml_utils.py` | Purged/Combinatorial CV, ONC clustering, PSD correlation & Ledoit–Wolf shrunk covariance, PSR/DSR/PBO, neutralization, and FNC |
| `src/baseline_utils.py` | `BaseNumeraiEstimator` (incl. `era_gauss`), deterministic baselines, sanity/benchmark bounds, and interpretability helpers |
| `src/lgbm_utils.py` | Memory-safe `LightGBMNumeraiEstimator` with shared LightGBM `Dataset` fingerprinting |
| `src/minirocket_utils.py` | Causal per-ticker sequence builder and batched pure-NumPy Dempster (2021) MiniRocket |
| `src/risk_utils.py` | Prediction churn, Kadane burn streak, turbulence regimes, Student-*t* VaR/CVaR, liquidity-drought waterfall, cash-buffer sizing, importance-sampled tail risk, and P&L sensitivities |
| `src/utils.py` | `NumeraiExtractions`, evaluation suite, chunked FNC aggregation, one-wallet staking & stratified MC simulator, and plotting utilities |
| `tests/` | Comprehensive unit, integration, and AST coding-standard test suite (`test_afml_utils.py`, `test_data_utils.py`, `test_notebooks.py`, `test_risk_and_psd.py`, `test_staking_and_scoring.py`, `test_utils.py`) |
| `results/` | Timestamped benchmark outputs (`summary_*.json`, plots, and prediction diagnostics) |

---

## Engineering & Coding Standards (Enforced by AST Unit Tests)

Every push is verified programmatically by `tests/test_notebooks.py`:
- **Zero hidden logic in notebooks:** No `def` or `lambda` inside `.ipynb` files; all reusable logic lives in `src/*.py`.
- **Single import cell:** All notebook `import` statements live strictly in Cell 1.
- **No nested functions/classes or anonymous lambdas:** Enforced across all `src/*.py` and `tests/*.py` via AST inspection.
- **No positional `.iloc` indexing:** Label-safe `.loc` / NumPy indexing enforced repo-wide.
- **Zero undefined or use-after-`del` variables:** Static AST dataflow pass verifies every Unity notebook cell from top to bottom.

---

## Quickstart

### 1. Run the Full Unit & AST Verification Suite Locally
Using the project's Conda environment (`ds_kaggle` on Windows PowerShell):

```powershell
$env:OMP_NUM_THREADS = "1"
$env:PATH = "$env:USERPROFILE\anaconda3\envs\ds_kaggle;$env:USERPROFILE\anaconda3\envs\ds_kaggle\Library\bin;$env:USERPROFILE\anaconda3\envs\ds_kaggle\Scripts;$env:PATH"
& "$env:USERPROFILE\anaconda3\envs\ds_kaggle\python.exe" -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Run a Unity Experiment Notebook (Local or Kaggle)
1. Open any of the three notebooks under `notebooks/`:
   - `notebooks/baseline_unity.ipynb`
   - `notebooks/lightgbm_unity.ipynb`
   - `notebooks/minirocket_unity.ipynb`
2. Configure experiment settings in **Setup** (`feature_set`, `era_stride`, `search_mode`, `eval_mode`, `save_plots`).
3. Run top-to-bottom — data is downloaded automatically via `kagglehub` / `kaggle` API with `numerapi` fallback and cached locally, validation runs in RAM-safe 52-era prefetched chunks, and all executive scorecards, stress dashboards, and `summary_*.json` files are exported to `results/`.

