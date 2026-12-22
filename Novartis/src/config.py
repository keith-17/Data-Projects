"""Central configuration constants and defaults for Novartis Breast Cancer Progression."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, FrozenSet, Tuple

# Core schema column defaults
ID_COL: str = "USUBJID"
STUDYTYPE_COL: str = "STUDYTYPE"
EVENT_COL: str = "PROGRESS"
TIME_COL: str = "PROGRESSDAY"
OUTCOME_GROUP_COL: str = "OUTCOME_GROUP"

# Clinical landmark & survival horizon defaults
LANDMARK_DAY: int = 99
EARLY_PROGRESSION_CUTOFF_DAYS: int = 365
DEFAULT_PFS_HORIZONS_DAYS: Tuple[int, ...] = (365, 730, 1095)
DAYS_PER_MONTH: float = 30.44

# Default candidate paths searched when resolving the data directory
DEFAULT_DATA_SEARCH_PATHS: Tuple[Path, ...] = (
    Path("/kaggle/input/novartis-breastcancer"),
    Path("/kaggle/input/competitions/novartis-breastcancer"),
    Path("data"),
    Path("../data"),
)

# Supplementary longitudinal / clinical history tables
SUPP_TABLES: Tuple[str, ...] = (
    "ECG",
    "ECOG",
    "PriorMED",
    "PriorRAD",
    "PriorSUR",
    "QS1",
    "QS2",
    "VS",
)

# Day columns per table for temporal & landmark audits
DAY_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "train": ("STAGEINITDAY", TIME_COL),
    "ECG": ("ECGDAY",),
    "ECOG": ("ECOGDAY",),
    "PriorMED": ("PTMEDSTARTDAY", "PTMEDENDDAY"),
    "PriorRAD": ("RADIOSTARTDAY", "RADIOENDDAY"),
    "PriorSUR": ("SURGERYDAY",),
    "QS1": ("QSDAY",),
    "QS2": ("QSDAY",),
    "VS": ("VSTESTDAY",),
}

# Feature-family grouping rules: (family_name, exact_columns, column_prefixes)
FEATURE_GROUP_RULES: Tuple[Tuple[str, FrozenSet[str], Tuple[str, ...]], ...] = (
    ("ID & Study Meta", frozenset({ID_COL, STUDYTYPE_COL}), ()),
    ("Targets", frozenset({EVENT_COL, TIME_COL}), ()),
    ("Metastasis Locations", frozenset(), ("METALOC",)),
    ("Receptor Status", frozenset(), ("RECSTATUS",)),
    ("Companion Therapies", frozenset(), ("THERAPY",)),
    ("Serious AEs (SAE)", frozenset(), ("SAE",)),
    ("CTCAE AEs (CTC)", frozenset(), ("CTC",)),
    ("Medical History (MH)", frozenset(), ("MH",)),
    ("Concomitant Meds (CM)", frozenset(), ("CM",)),
)
DEFAULT_FALLBACK_FEATURE_FAMILY: str = "Demographics & Baseline Disease"

# Default sentinel / hidden-null values (configurable inputs for scan_hidden_nulls)
DEFAULT_SENTINEL_STRINGS: FrozenSet[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", "unknown", "unk", "not done", "missing", "other", "."}
)
DEFAULT_SENTINEL_NUMBERS: FrozenSet[float] = frozenset({-999.0, -99.0, -9.0, 99.0, 999.0, 9999.0})

# Clinical plausibility bounds: table -> column -> (lower_bound, upper_bound, unit_label)
PLAUSIBILITY_SPECS: Dict[str, Dict[str, Tuple[float, float, str]]] = {
    "VS": {
        "HRTRATE": (35.0, 180.0, "bpm"),
        "SYSBP": (70.0, 230.0, "mmHg"),
        "DIABP": (35.0, 140.0, "mmHg"),
        "WEIGHT": (30.0, 180.0, "kg"),
        "HEIGHT": (120.0, 210.0, "cm"),
    },
    "ECG": {
        "QTCFTIME": (300.0, 600.0, "ms"),
        "QTINTERV": (250.0, 650.0, "ms"),
        "QRSINTERV": (50.0, 220.0, "ms"),
        "PRINTERV": (80.0, 350.0, "ms"),
        "RRINTERV": (350.0, 1600.0, "ms"),
        "EGHEARTRAT": (35.0, 180.0, "bpm"),
    },
    "ECOG": {
        "ECOG": (0.0, 4.0, "grade 0-4"),
    },
    "QS1": {
        "SCORE1": (0.0, 100.0, "PRO score"),
        "SCORE2": (0.0, 100.0, "PRO score"),
        "SCORE3": (0.0, 100.0, "PRO score"),
    },
    "QS2": {
        "SCORE4": (0.0, 100.0, "PRO score"),
        "SCORE5": (0.0, 100.0, "PRO score"),
    },
}

# Default column subsets for clinical audit tables and subgroup slices
DEFAULT_AUDIT_COLUMNS: Tuple[str, ...] = (
    ID_COL,
    EVENT_COL,
    TIME_COL,
    "AGEGROUP",
    "MENOSTAT",
    "STAGEBSL",
    "META",
    "HISTGRAD",
    "AEACNRIB",
    "SAECOUNT",
    "CTCCOUNT",
    "MHCOUNT",
    "CMCOUNT",
)

DEFAULT_SUBGROUP_COLUMNS: Tuple[str, ...] = (
    "AGEGROUP",
    "MENOSTAT",
    "STAGEBSL",
    "META",
    "HISTGRAD",
    "AEACNRIB",
)

DEFAULT_SHIFT_PREVIEW_COLUMNS: Tuple[str, ...] = (
    ID_COL,
    STUDYTYPE_COL,
    "AGEGROUP",
    "MENOSTAT",
    "STAGEBSL",
    "META",
    "HISTGRAD",
    "AEACNRIB",
    "SAECOUNT",
    "CTCCOUNT",
    "MHCOUNT",
    "CMCOUNT",
)

# Longitudinal visualization defaults
ON_TREATMENT_DAY_SPECS: Tuple[Tuple[str, str], ...] = (
    ("VS", "VSTESTDAY"),
    ("ECOG", "ECOGDAY"),
    ("ECG", "ECGDAY"),
    ("QS1", "QSDAY"),
    ("QS2", "QSDAY"),
)

TRAJECTORY_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("ECOG", "ECOGDAY", "ECOG", "ECOG Performance Status (higher = worse)"),
    ("VS", "VSTESTDAY", "WEIGHT", "Body Weight (kg)"),
    ("VS", "VSTESTDAY", "HRTRATE", "Heart Rate (bpm)"),
    ("ECG", "ECGDAY", "QTCFTIME", "QTcF Interval (ms)"),
    ("QS1", "QSDAY", "SCORE1", "QoL Score 1 (QS1)"),
    ("QS2", "QSDAY", "SCORE4", "QoL Score 4 (QS2)"),
)

DEFAULT_DAY_BINS: Tuple[int, ...] = (-9999, -1, 14, 42, 70, 99)
DEFAULT_DAY_LABELS: Tuple[str, ...] = ("Pre-Tx (<0)", "D0-14", "D15-42", "D43-70", "D71-99")

OUTCOME_PALETTE: Dict[str, str] = {
    "Early Progressor (<365d)": "#C44E52",
    "Late Progressor (>=365d)": "#DD8452",
    "Censored": "#4C72B0",
}

SPARSE_INDICATOR_FAMILIES: Tuple[str, ...] = (
    "Serious AEs (SAE)",
    "CTCAE AEs (CTC)",
    "Medical History (MH)",
    "Concomitant Meds (CM)",
)

# Baseline modeling & feature extraction defaults
METALOC_COLUMNS: Tuple[str, ...] = ("METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6")
RECSTATUS_COLUMNS: Tuple[str, ...] = ("RECSTATUS1", "RECSTATUS2", "RECSTATUS3")
THERAPY_COLUMNS: Tuple[str, ...] = ("THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5")
PROTOCOL_COUNT_COLUMNS: Tuple[str, ...] = ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT")
SPARSE_STRUCTURAL_ZERO_PREFIXES: Tuple[str, ...] = (
    "SAESOC_",
    "SAEHLG_",
    "CTCSOC_",
    "CTCHLG_",
    "MHSOC_",
    "MHHLG_",
    "CMATC_",
)
DEFAULT_MIN_NONZERO_PATIENTS: int = 10
DEFAULT_CLIP_SD: float = 5.0
ETHNIC_UNKNOWN_SENTINEL: float = 97.0
HISTGRAD_UNKNOWN_SENTINEL: float = 99.0

DEFAULT_FIVE_BLOCK_WEIGHTS = None  # Deprecated alias; use default_five_block_weights_dict

# Baseline identifiers (no hardcoded baseline strings in code or notebooks)
random_shuffle_name: str = "Random Shuffle"
latest_ecog_name: str = "Latest ECOG"
dayzero_static_name: str = "Day-Zero Static"
five_block_clinical_name: str = "Five-Block Clinical"
penalised_coxph_name: str = "Penalised CoxPH"
weibull_aft_name: str = "Weibull AFT"
blend_cox_weibull_name: str = "Blend (Cox + Weibull)"

# Random Forest & Random Survival Forest model identifiers
random_forest_name: str = "Random Forest"
random_survival_forest_name: str = "Random Survival Forest"
extra_survival_trees_name: str = "Extra Survival Trees"
blend_rsf_est_name: str = "Blend (RSF + EST)"
blend_rf_rsf_est_name: str = "Blend (RF + RSF + EST)"

# Gradient Boosting model identifiers
xgboost_cox_name: str = "XGBoost Cox"
lightgbm_cox_name: str = "LightGBM Cox"
deep_lightgbm_name: str = "Deep LightGBM Cox"
catboost_cox_name: str = "CatBoost Cox"
componentwise_gbm_name: str = "ComponentWise GBM"
blend_gbm_trees_name: str = "Blend (XGB+LGBM+Cat)"
blend_all_gbm_name: str = "Blend (All GBM)"

# Neural tabular survival model identifiers
mlp_name: str = "MLP"
realmlp_name: str = "RealMLP-TD"
tabm_name: str = "TabM"
blend_realmlp_tabm_name: str = "Blend (RealMLP+TabM)"
blend_all_nn_name: str = "Blend (All NN)"

# Ranking & discrete-time survival model identifiers
fast_survival_svm_name: str = "Fast Survival SVM"
pairwise_diff_name: str = "Pairwise Diff Classifier"
multi_horizon_name: str = "Multi-Horizon Classifiers"
pycox_discrete_name: str = "DeepHit / Logistic-Hazard"
blend_ranking_name: str = "Blend (SVM+Pairwise)"
blend_all_survival_name: str = "Blend (All Survival)"

# Competition benchmark reference scores (Novartis Breast Cancer, fetched 2026-12-20)
comp_starter_baseline_name: str = "Comp Starter Baseline"
comp_lb_public_best_name: str = "Comp LB Public Best"
comp_lb_top1_name: str = "Comp LB Top 1"
COMPETITION_BENCHMARKS: Dict[str, Tuple[float, str]] = {
    comp_lb_top1_name: (0.7200, "Kaggle LB Top 1 (Tecnica Aliena / Ehan Mallick, 2026-12-20)"),
    comp_lb_public_best_name: (0.7100, "Best Public Notebooks (Clinical Cox / TabPFN / Survival Blend)"),
    comp_starter_baseline_name: (0.6900, "Public Starter / XGBoost-Cox Baseline"),
}

# Random Forest / Survival Forest defaults
DEFAULT_RF_BAYES_N_ITER: int = 5
DEFAULT_RF_EARLY_HORIZON_DAYS: float = 365.0
DEFAULT_RF_CENSOR_BONUS_DAYS: float = 180.0
DEFAULT_RF_N_ESTIMATORS: int = 300

# Stage 1/2 feature engineering defaults
DEFAULT_BASELINE_END_DAY: int = 14
DEFAULT_EARLY_END_DAY: int = 56
DEFAULT_LANDMARK_DAY: int = 99
DEFAULT_SPARSE_SVD_COMPONENTS: int = 5
DEFAULT_TARGET_ENC_SMOOTHING: float = 10.0
DEFAULT_COLLINEARITY_THRESHOLD: float = 0.90
organ_breadth_prefixes: Tuple[str, ...] = ("SAESOC_", "MHSOC_", "CTCSOC_", "CMATC_")
target_encode_candidate_columns: Tuple[str, ...] = ("RACE", "ETHNIC", "rec_combo_code")
interaction_feature_columns: Tuple[str, ...] = ("meta_x_ecog", "weight_change_x_ecog", "rib_action_x_chemo")
organ_breadth_feature_columns: Tuple[str, ...] = tuple(
    f"{prefix}breadth" for prefix in organ_breadth_prefixes
)
longitudinal_window_value_columns: Tuple[str, ...] = (
    "WEIGHT", "HRTRATE", "QTCFTIME", "ECOG", "SCORE1", "SCORE2", "SCORE3", "SCORE4", "SCORE5"
)
time_window_feature_columns: Tuple[str, ...] = tuple(
    f"{col}_{suffix}"
    for col in longitudinal_window_value_columns
    for suffix in ("win_base", "win_early", "win_late", "win_delta")
)
time_window_median_feature_columns: Tuple[str, ...] = tuple(
    f"{col}_{suffix}_median"
    for col in longitudinal_window_value_columns
    for suffix in ("win_base", "win_early", "win_late", "win_delta")
)
time_window_max_feature_columns: Tuple[str, ...] = tuple(
    f"{col}_{suffix}_max"
    for col in longitudinal_window_value_columns
    for suffix in ("win_base", "win_early", "win_late", "win_delta")
)
volatility_slope_feature_columns: Tuple[str, ...] = tuple(
    f"{col}_{suffix}"
    for col in longitudinal_window_value_columns
    for suffix in ("range", "std", "lin_slope_30d")
)

# Additive domain-feature column constants & families
ptmedstartday_column: str = "PTMEDSTARTDAY"
ptmedendday_column: str = "PTMEDENDDAY"
ptmedbresp_column: str = "PTMEDBRESP"
ptmedreas_column: str = "PTMEDREAS"
surgeryday_column: str = "SURGERYDAY"
surgeryresidis_column: str = "SURGERYRESIDIS"
qtintercat_column: str = "QTINTERCAT"
qrsinterv_column: str = "QRSINTERV"
printerv_column: str = "PRINTERV"
rrinterv_column: str = "RRINTERV"

SURGERY_RESIDIS_SENTINELS: Tuple[float, ...] = (98.0, 99.0)
AEACNRIB_CATEGORIES: Tuple[int, ...] = (1, 2)
TFI_RECENT_CUTOFF_DAYS: float = 365.0
HIGH_RISK_QTC_CAT_THRESHOLD: float = 2.0

prior_timing_feature_columns: Tuple[str, ...] = (
    "stopped_for_progression_flag",
    "stopped_for_progression_count",
    "prior_med_dur_min",
    "prior_med_dur_max",
    "prior_med_dur_mean",
    "days_since_last_prior_med",
    "log_tfi_last_prior_med",
    "tfi_le_365_flag",
    "no_prior_med_flag",
    "prior_med_bresp_min",
    "prior_med_bresp_max",
    "prior_sur_residis_max",
    "sur_residis_x_recency",
)
ecg_risk_feature_columns: Tuple[str, ...] = (
    "qtintercat_max",
    "qtintercat_latest",
    "high_risk_qtc_flag",
)
ecg_interval_feature_columns: Tuple[str, ...] = (
    "qrs_mean",
    "pr_mean",
    "rr_mean",
)
recency_staleness_feature_columns: Tuple[str, ...] = (
    "days_since_last_vs",
    "days_since_last_ecog",
    "days_since_last_ecg",
    "days_since_last_qs1",
    "days_since_last_qs2",
    "has_vs",
    "has_ecog",
    "has_ecg",
    "has_qs1",
    "has_qs2",
    "n_supp_tables_present",
    "first_vs_day",
    "first_ecog_day",
    "vs_gap_mean",
    "vs_gap_std",
    "ecog_gap_mean",
    "ecog_gap_std",
    "qs1_gap_mean",
    "qs1_gap_std",
)
trajectory_shape_feature_columns: Tuple[str, ...] = tuple(
    f"{col}_{suffix}"
    for col in longitudinal_window_value_columns
    for suffix in ("auc_norm", "max_abs_step", "trend_consistency", "win_curvature", "worst_day")
)
dist_moment_feature_columns: Tuple[str, ...] = tuple(
    f"{col}_{suffix}"
    for col in longitudinal_window_value_columns
    for suffix in ("dist_skew", "dist_kurt")
)
spike_feature_columns: Tuple[str, ...] = tuple(
    f"{col}_{suffix}"
    for col in longitudinal_window_value_columns
    for suffix in ("spike_count", "spike_max_prom")
)
cross_modal_coupling_feature_columns: Tuple[str, ...] = (
    "hr_weight_corr",
    "hr_sysbp_corr",
    "hr_when_ecog_ge1_mean",
    "weight_when_ecog_ge1_mean",
)
recovery_feature_columns: Tuple[str, ...] = tuple(
    f"{col}_{suffix}"
    for col in longitudinal_window_value_columns
    for suffix in ("recovery_frac", "time_to_worst")
)
autocorr_cadence_feature_columns: Tuple[str, ...] = tuple(
    f"{col}_{suffix}"
    for col in longitudinal_window_value_columns
    for suffix in ("lag1_autocorr", "iqr_to_range")
)
DEFAULT_WINDOW_AGG_METHOD: str = "mean"
WINDOW_AGG_METHODS: Tuple[str, ...] = ("mean", "median", "max")
DEFAULT_MIN_MOMENT_OBS: int = 4
DEFAULT_SPIKE_MIN_OBS: int = 3
DEFAULT_SPIKE_PROMINENCE_STD_MULT: float = 0.50
clinical_flag_feature_columns: Tuple[str, ...] = (
    *(f"aeacnrib_cat_{code}" for code in AEACNRIB_CATEGORIES),
    "aeacnrib_cat_missing",
    "meta_multi_organ",
    "de_novo_meta",
    "rec_x_chemo",
)

# Engineered & preprocessed feature column names
raw_ecog_column: str = "raw_ecog"
n_meta_sites_column: str = "n_meta_sites"
stage_bsl_column: str = "stage_bsl"
histgrad_clean_column: str = "histgrad_clean"
n_therapies_column: str = "n_therapies"

block_physical_column: str = "block_physical"
block_disease_column: str = "block_disease"
block_prior_column: str = "block_prior"
block_weight_qol_column: str = "block_weight_qol"
block_adverse_events_column: str = "block_adverse_events"

scaled_feature_prefix: str = "scaled_"
default_five_block_scaled_columns: Tuple[str, ...] = (
    f"{scaled_feature_prefix}{block_physical_column}",
    f"{scaled_feature_prefix}{block_disease_column}",
    f"{scaled_feature_prefix}{block_prior_column}",
    f"{scaled_feature_prefix}{block_weight_qol_column}",
    f"{scaled_feature_prefix}{block_adverse_events_column}",
)

default_five_block_weights_dict: Dict[str, float] = {
    "weight_physical": 0.30,
    "weight_disease": 0.25,
    "weight_prior": 0.20,
    "weight_weight_qol": 0.15,
    "weight_adverse_events": 0.10,
}

default_dayzero_weight: float = 0.25

# Longitudinal clinical measurement column defaults (no hardcoded strings in eda_utils)
sysbp_column: str = "SYSBP"
diabp_column: str = "DIABP"
weight_column: str = "WEIGHT"
hrtrate_column: str = "HRTRATE"
vs_day_column: str = "VSTESTDAY"
ecog_column: str = "ECOG"
ecog_day_column: str = "ECOGDAY"
ecg_day_column: str = "ECGDAY"
qtcf_column: str = "QTCFTIME"
qs_day_column: str = "QSDAY"
qs1_score_columns: Tuple[str, ...] = ("SCORE1", "SCORE2", "SCORE3")
qs2_score_columns: Tuple[str, ...] = ("SCORE4", "SCORE5")
prior_table_names: Tuple[str, ...] = ("PriorMED", "PriorRAD", "PriorSUR")

# Raw patient spine & supplementary column names (lowercase config variables)
histgrad_column: str = "HISTGRAD"
ethnic_column: str = "ETHNIC"
stage_bsl_raw_column: str = "STAGEBSL"
stage_init_column: str = "STAGEINIT"
stage_init_day_column: str = "STAGEINITDAY"
aeacnrib_column: str = "AEACNRIB"
saecount_column: str = "SAECOUNT"
ctccount_column: str = "CTCCOUNT"
agegroup_column: str = "AGEGROUP"
therapy4_column: str = "THERAPY4"
saesoc_prefix: str = "SAESOC_"
height_column: str = "HEIGHT"
ecg_hr_column: str = "EGHEARTRAT"

score1_column: str = "SCORE1"
score2_column: str = "SCORE2"
score3_column: str = "SCORE3"
score4_column: str = "SCORE4"
score5_column: str = "SCORE5"

radioloc_column: str = "RADIOLOC"
ptmedset_column: str = "PTMEDSET"
radioset_column: str = "RADIOSET"
radioendday_column: str = "RADIOENDDAY"

metaloc_columns: Tuple[str, ...] = METALOC_COLUMNS
recstatus_columns: Tuple[str, ...] = RECSTATUS_COLUMNS
therapy_columns: Tuple[str, ...] = THERAPY_COLUMNS

radiation_site_code_map: Dict[int, str] = {3: "rad_brain", 4: "rad_thorax", 5: "rad_abdomen"}
prior_setting_code_map: Dict[int, str] = {1: "prior_setting_adjuvant", 2: "prior_setting_neoadjuvant", 3: "prior_setting_other"}

vitals_derived_columns: Tuple[str, ...] = (
    "bmi", "weight_pct_change", "weight_slope_30d", "latest_hr", "hr_delta", "pulse_pressure", "map"
)
qol_gap_feature_columns: Tuple[str, ...] = (
    "SCORE1_last", "SCORE2_last", "SCORE3_last", "SCORE4_last", "SCORE5_last", "qol_gap", "br23_gap"
)
qol_delta_feature_columns: Tuple[str, ...] = (
    "SCORE1_delta", "SCORE2_delta", "SCORE3_delta", "SCORE4_delta", "SCORE5_delta"
)
ecg_feature_columns: Tuple[str, ...] = ("qtcf_max", "qtcf_mean", "ecg_hr_mean")
individual_baseline_clinical_columns: Tuple[str, ...] = (
    *METALOC_COLUMNS,
    *THERAPY_COLUMNS,
    *RECSTATUS_COLUMNS,
    "MENOSTAT",
    "META",
    stage_bsl_raw_column,
    histgrad_column,
    ethnic_column,
)
prior_detail_columns: Tuple[str, ...] = (
    "n_prior_meds", "n_prior_rad", "n_prior_sur", "rad_brain", "rad_thorax", "rad_abdomen",
    "prior_setting_adjuvant", "prior_setting_neoadjuvant", "days_since_last_rad",
)
visit_count_columns: Tuple[str, ...] = ("n_vs_rows", "n_ecog_rows", "n_ecg_rows")

DEFAULT_CV_SPLITS: int = 5
DEFAULT_CV_REPEATS: int = 3
DEFAULT_HOLDOUT_SIZE: float = 0.20
DEFAULT_RANDOM_STATE: int = 42
DEFAULT_HIGH_COMPLETENESS_QUANTILE: float = 0.50
DEFAULT_QTCF_CLIP_MAX: float = 600.0
DEFAULT_MISSING_RANK_FILL: float = 0.50

# VAE-based survival model identifiers
vae_linear_name: str = "VAE + Linear"
vae_gbm_name: str = "VAE + LightGBM"
vae_nn_name: str = "VAE + MLP"
vae_surv_name: str = "VAE + CoxPH"
vae_transformer_name: str = "VAE-Transformer"
blend_vae_all_name: str = "Blend (All VAE)"

# Additional survival model identifiers (CoxRidge, Martingale Forest, AFT, IPCW, PairLogit, TabPFN)
cox_ridge_name: str = "Cox Ridge"
martingale_et_name: str = "Martingale ExtraTrees"
xgboost_aft_name: str = "XGBoost AFT"
lightgbm_ipcw_name: str = "LightGBM IPCW"
pairwise_logit_name: str = "Pairwise Logit Ranker"
tabpfn_name: str = "TabPFN v2"

# Multi-horizon IPCW defaults
DEFAULT_IPCW_HORIZONS_DAYS: Tuple[float, ...] = (180.0, 250.0, 350.0, 450.0, 600.0, 800.0, 1100.0)

# Configurable vibration-style longitudinal signal stats
DEFAULT_LONGITUDINAL_STATS: str = "mean|std|min|max|skew|kurt|iqr|rms|range"
SUPPORTED_LONGITUDINAL_STATS: Tuple[str, ...] = (
    "mean", "std", "min", "max", "skew", "kurt", "iqr", "rms", "range",
)
LONGITUDINAL_SIGNAL_SPECS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("VS", "VSTESTDAY", ("HRTRATE", "SYSBP", "DIABP", "WEIGHT")),
    ("ECOG", "ECOGDAY", ("ECOG",)),
    ("ECG", "ECGDAY", ("QTCFTIME", "RRINTERV", "EGHEARTRAT")),
    ("QS1", "QSDAY", ("SCORE1", "SCORE2", "SCORE3")),
    ("QS2", "QSDAY", ("SCORE4", "SCORE5")),
)

# Exponential recency decay & endocrine-resistance feature defaults
RECENCY_DECAY_SCALES_YEARS: Tuple[float, ...] = (1.0, 3.0)
recency_decay_feature_columns: Tuple[str, ...] = (
    "recency_med_end_1y", "recency_med_end_3y",
    "recency_med_start_1y", "recency_med_start_3y",
    "recency_rad_end_1y", "recency_rad_end_3y",
    "recency_sur_1y", "recency_sur_3y",
    "recency_dx_recur_1y", "recency_dx_recur_3y",
    "recency_any_prior_1y", "recency_any_prior_3y",
    "is_denovo_stage4", "log_dx_days", "recur_log_dx_days",
    "flag_prior_recent_or_ongoing", "flag_prior_recent_6m",
    "flag_prior_prog_1y", "flag_prior_adv_or_prog",
)

# Domain-shift feature profiles for STUDYTYPE == 1 (trial) vs STUDYTYPE == 2 (registry)
VALID_FEATURE_PROFILES: Tuple[str, ...] = ("full", "nosched", "clinical_compact")
CLINICAL_COMPACT_CORE_COLUMNS: Tuple[str, ...] = (
    "block_physical", "block_disease", "block_prior", "block_weight_qol", "block_adverse_events",
    "n_meta_sites", "stage_jump", "days_since_initial_dx", "n_rec_pos", "is_chemo",
    "has_rib_dose_action", "AGEGROUP", "MENOSTAT", "META", "STAGEBSL", "HISTGRAD",
    *METALOC_COLUMNS, *RECSTATUS_COLUMNS, "THERAPY1", "THERAPY3",
    "ecog_delta", "ecog_worsened", "weight_pct_change", "bmi", "latest_hr", "pulse_pressure",
    "n_prior_meds", "n_prior_rad", "n_prior_sur",
    *recency_decay_feature_columns,
)

# Additional survival model identifiers (CoxRidge, Martingale Forest, AFT, IPCW, PairLogit, TabPFN)
cox_ridge_name: str = "Cox Ridge"
martingale_et_name: str = "Martingale ExtraTrees"
xgboost_aft_name: str = "XGBoost AFT"
lightgbm_ipcw_name: str = "LightGBM IPCW"
pairwise_logit_name: str = "Pairwise Logit Ranker"
tabpfn_name: str = "TabPFN v2"

# Multi-horizon IPCW defaults
DEFAULT_IPCW_HORIZONS_DAYS: Tuple[float, ...] = (180.0, 250.0, 350.0, 450.0, 600.0, 800.0, 1100.0)

# Configurable vibration-style longitudinal signal stats
DEFAULT_LONGITUDINAL_STATS: str = "mean|std|min|max|skew|kurt|iqr|rms|range"
SUPPORTED_LONGITUDINAL_STATS: Tuple[str, ...] = (
    "mean", "std", "min", "max", "skew", "kurt", "iqr", "rms", "range",
)
LONGITUDINAL_SIGNAL_SPECS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("VS", "VSTESTDAY", ("HRTRATE", "SYSBP", "DIABP", "WEIGHT")),
    ("ECOG", "ECOGDAY", ("ECOG",)),
    ("ECG", "ECGDAY", ("QTCFTIME", "RRINTERV", "EGHEARTRAT")),
    ("QS1", "QSDAY", ("SCORE1", "SCORE2", "SCORE3")),
    ("QS2", "QSDAY", ("SCORE4", "SCORE5")),
)

# Exponential recency decay & endocrine-resistance feature defaults
RECENCY_DECAY_SCALES_YEARS: Tuple[float, ...] = (1.0, 3.0)
recency_decay_feature_columns: Tuple[str, ...] = (
    "recency_med_end_1y", "recency_med_end_3y",
    "recency_med_start_1y", "recency_med_start_3y",
    "recency_rad_end_1y", "recency_rad_end_3y",
    "recency_sur_1y", "recency_sur_3y",
    "recency_dx_recur_1y", "recency_dx_recur_3y",
    "recency_any_prior_1y", "recency_any_prior_3y",
    "is_denovo_stage4", "log_dx_days", "recur_log_dx_days",
    "flag_prior_recent_or_ongoing", "flag_prior_recent_6m",
    "flag_prior_prog_1y", "flag_prior_adv_or_prog",
)

# Domain-shift feature profiles for STUDYTYPE == 1 (trial) vs STUDYTYPE == 2 (registry)
VALID_FEATURE_PROFILES: Tuple[str, ...] = ("full", "nosched", "clinical_compact")
CLINICAL_COMPACT_CORE_COLUMNS: Tuple[str, ...] = (
    "block_physical", "block_disease", "block_prior", "block_weight_qol", "block_adverse_events",
    "n_meta_sites", "stage_jump", "days_since_initial_dx", "n_rec_pos", "is_chemo",
    "has_rib_dose_action", "AGEGROUP", "MENOSTAT", "META", "STAGEBSL", "HISTGRAD",
    *METALOC_COLUMNS, *RECSTATUS_COLUMNS, "THERAPY1", "THERAPY3",
    "ecog_delta", "ecog_worsened", "weight_pct_change", "bmi", "latest_hr", "pulse_pressure",
    "n_prior_meds", "n_prior_rad", "n_prior_sur",
    *recency_decay_feature_columns,
)
