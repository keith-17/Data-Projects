"""Unit tests for CandidateCsvRepository and within-study rank normalization (Given-When-Then)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils import (
    CandidateCsvRepository,
    blend_studytype_predictions,
    compute_exponential_recency_features,
    compute_longitudinal_signal_stats,
    parse_longitudinal_stat_spec,
    rank_normalize_series,
)


def test_candidate_csv_repository_combines_multiple_models_into_single_file(tmp_path: Path, monkeypatch):
    # Given a clean working directory and two model CV frames
    monkeypatch.chdir(tmp_path)
    repo = CandidateCsvRepository(filename="all_candidates.csv")
    shuffle_df = pd.DataFrame({"mean_test_score": [0.50], "param_a": [1]})
    gbm_df = pd.DataFrame({"mean_test_score": [0.64, np.nan], "param_b": [10, 20]})

    # When upserting Random Shuffle and XGBoost Cox
    repo.upsert(shuffle_df, "Random Shuffle")
    csv_path = repo.upsert(gbm_df, "XGBoost Cox")

    # Then exactly one CSV exists containing both models and accurate skip flags
    saved = pd.read_csv(csv_path)
    assert os.listdir(tmp_path) == ["all_candidates.csv"]
    assert list(saved["model_name"]) == ["Random Shuffle", "XGBoost Cox", "XGBoost Cox"]
    assert list(saved["skipped_timeout_or_error"]) == [False, False, True]


def test_candidate_csv_repository_replaces_existing_model_without_duplicates(tmp_path: Path, monkeypatch):
    # Given an existing all_candidates.csv containing Random Shuffle and an old XGBoost run
    monkeypatch.chdir(tmp_path)
    repo = CandidateCsvRepository(filename="all_candidates.csv")
    repo.upsert(pd.DataFrame({"mean_test_score": [0.50]}), "Random Shuffle")
    repo.upsert(pd.DataFrame({"mean_test_score": [0.60, 0.61]}), "XGBoost Cox")

    # When upserting a newer XGBoost Cox run
    repo.upsert(pd.DataFrame({"mean_test_score": [0.65]}), "XGBoost Cox")

    # Then old XGBoost rows are replaced while Random Shuffle is preserved
    saved = pd.read_csv(tmp_path / "all_candidates.csv")
    assert list(saved["model_name"]) == ["Random Shuffle", "XGBoost Cox"]
    assert saved.loc[saved["model_name"] == "XGBoost Cox", "mean_test_score"].item() == pytest.approx(0.65)


def test_rank_normalize_series_is_invariant_to_studytype_additive_shift():
    # Given two study strata with identical internal ordering but a +100 offset in study 1
    values = pd.Series([1.0, 2.0, 3.0, 101.0, 102.0, 103.0])
    groups = pd.Series([2, 2, 2, 1, 1, 1])

    # When rank-normalizing within STUDYTYPE
    ranked = rank_normalize_series(values, group_series=groups, missing_fill=0.5, higher_is_worse=True)

    # Then both strata map to identical percentile ranks
    assert np.allclose(ranked.to_numpy()[:3], ranked.to_numpy()[3:])


def test_longitudinal_signal_stats_computes_requested_vibration_stats():
    # Given longitudinal vitals records for two patients
    ids = pd.Series(["P1", "P2"])
    vs = pd.DataFrame({
        "USUBJID": ["P1", "P1", "P1", "P1", "P2", "P2", "P2", "P2"],
        "VSTESTDAY": [0, 20, 40, 80, 0, 20, 40, 80],
        "HRTRATE": [70.0, 80.0, 90.0, 100.0, 60.0, 62.0, 64.0, 90.0],
    })

    # When computing pipe-delimited signal stats ('skew|mean|max|rms|range|iqr')
    parsed = parse_longitudinal_stat_spec("skew|mean|max|rms|range|iqr")
    stats_df = compute_longitudinal_signal_stats({"VS": vs}, ids, stat_spec="skew|mean|max|rms|range|iqr")

    # Then all requested stat columns exist with exact values
    assert parsed == ["skew", "mean", "max", "rms", "range", "iqr"]
    for stat_name in parsed:
        assert f"sig_vs_hrtrate_{stat_name}" in stats_df.columns
    p1_row = stats_df.loc[stats_df["USUBJID"] == "P1"]
    assert p1_row["sig_vs_hrtrate_mean"].item() == pytest.approx(85.0)
    assert p1_row["sig_vs_hrtrate_range"].item() == pytest.approx(30.0)
    assert p1_row["sig_vs_hrtrate_max"].item() == pytest.approx(100.0)


def test_exponential_recency_features_decay_monotonically_with_time():
    # Given two patients: P1 had recent prior med (-30d), P2 had distant prior med (-1500d)
    spine = pd.DataFrame({"USUBJID": ["P1", "P2"], "STAGEINIT": [3, 8], "STAGEINITDAY": [-400, -10]})
    prior_med = pd.DataFrame({
        "USUBJID": ["P1", "P2"],
        "PTMEDSTARTDAY": [-120, -1800],
        "PTMEDENDDAY": [-30, -1500],
        "PTMEDREAS": [1, 2],
        "PTMEDSET": [3, 1],
    })

    # When computing exponential recency & endocrine-resistance features
    rec_df = compute_exponential_recency_features(spine, {"PriorMED": prior_med})

    # Then P1 has higher recency decay and active progression/resistance flags
    p1 = rec_df.loc[rec_df["USUBJID"] == "P1"]
    p2 = rec_df.loc[rec_df["USUBJID"] == "P2"]
    assert p1["recency_med_end_1y"].item() > p2["recency_med_end_1y"].item()
    assert p1["flag_prior_prog_1y"].item() == 1.0
    assert p2["flag_prior_prog_1y"].item() == 0.0
    assert p2["is_denovo_stage4"].item() == 1.0


def test_blend_studytype_predictions_routes_trial_and_registry_weights():
    # Given two models and a mixed STUDYTYPE cohort (1=trial, 2=registry)
    preds = {
        "m_trial": np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0]),
        "m_reg": np.array([3.0, 2.0, 1.0, 10.0, 20.0, 30.0]),
    }
    study_types = np.array([1, 1, 1, 2, 2, 2])

    # When blending with studytype routing enabled vs disabled
    routed = blend_studytype_predictions(
        preds,
        study_types=study_types,
        weights_trial={"m_trial": 1.0, "m_reg": 0.0},
        weights_registry={"m_trial": 0.0, "m_reg": 1.0},
        use_studytype_blend=True,
        method="probit",
    )
    global_blend = blend_studytype_predictions(preds, study_types=study_types, use_studytype_blend=False, method="rank")

    # Then trial rows follow m_trial ascending order and global blend stays finite
    assert routed[0] < routed[1] < routed[2]
    assert np.isfinite(global_blend).all()
