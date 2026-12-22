"""Unit tests for survival metrics and Hexagonal domain value objects (Given-When-Then)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import EVENT_COL, TIME_COL
from metrics import harrell_c_index
from nn_utils import SurvivalTargetSpec, VAEArchitectureSpec


def test_harrell_c_index_perfect_concordance():
    # Given strictly ordered event times with matching descending risk scores
    times = np.array([100.0, 200.0, 300.0, 400.0])
    events = np.array([1, 1, 1, 1])
    risks = np.array([0.9, 0.7, 0.4, 0.1])

    # When computing Harrell's C-index
    score = harrell_c_index(times, events, risks)

    # Then concordance equals 1.0
    assert score == pytest.approx(1.0)


def test_harrell_c_index_inverted_risk_scores():
    # Given strictly ordered event times with inverted risk scores
    times = np.array([100.0, 200.0, 300.0, 400.0])
    events = np.array([1, 1, 1, 1])
    risks = np.array([0.1, 0.4, 0.7, 0.9])

    # When computing Harrell's C-index
    score = harrell_c_index(times, events, risks)

    # Then concordance equals 0.0
    assert score == pytest.approx(0.0)


def test_harrell_c_index_tied_scores_return_half():
    # Given constant risk predictions across all patients
    times = np.array([100.0, 250.0, 400.0, 600.0])
    events = np.array([1, 1, 1, 0])
    risks = np.array([0.5, 0.5, 0.5, 0.5])

    # When computing Harrell's C-index
    score = harrell_c_index(times, events, risks)

    # Then tied predictions yield 0.5
    assert score == pytest.approx(0.5)


def test_harrell_c_index_ignores_non_comparable_censored_pairs():
    # Given patient 0 censored early (not comparable to patient 1) and patient 2 censored late (comparable to patient 1)
    times = np.array([100.0, 200.0, 500.0])
    events = np.array([0, 1, 0])
    risks = np.array([0.01, 0.90, 0.10])

    # When computing Harrell's C-index
    score = harrell_c_index(times, events, risks)

    # Then only pair (1, 2) is comparable and concordant -> 1.0
    assert score == pytest.approx(1.0)


def test_survival_target_spec_censor_adjusted_log_time():
    # Given one progressed and one censored patient at the same time
    frame = pd.DataFrame({TIME_COL: [200.0, 200.0], EVENT_COL: [1, 0]})
    spec = SurvivalTargetSpec(target_mode="censor_adjusted_log_time", censor_bonus_days=180.0)

    # When transforming the survival frame
    targets, mask = spec.transform(frame)

    # Then both rows are kept and the censored patient receives the +180d bonus
    assert mask.all()
    assert targets[0] == pytest.approx(np.log1p(200.0))
    assert targets[1] == pytest.approx(np.log1p(380.0))


def test_survival_target_spec_event_only_excludes_censored():
    # Given mixed event and censored rows
    frame = pd.DataFrame({TIME_COL: [150.0, 300.0, 450.0], EVENT_COL: [1, 0, 1]})
    spec = SurvivalTargetSpec(target_mode="event_only_log_time")

    # When transforming
    targets, mask = spec.transform(frame)

    # Then only uncensored rows are masked True
    assert list(mask) == [True, False, True]
    assert targets[0] == pytest.approx(np.log1p(150.0))


def test_survival_target_spec_early_event_prob_excludes_early_censored():
    # Given an early event, an early censored patient, and a late censored patient relative to horizon 365d
    frame = pd.DataFrame({TIME_COL: [200.0, 250.0, 500.0], EVENT_COL: [1, 0, 0]})
    spec = SurvivalTargetSpec(target_mode="early_event_prob", early_horizon_days=365.0)

    # When transforming
    labels, mask = spec.transform(frame)

    # Then early censored row is excluded while early event=1 and late censored=0
    assert list(mask) == [True, False, True]
    assert list(labels[mask]) == [1, 0]


def test_vae_architecture_spec_parses_string_and_guards_num_heads():
    # Given a string hidden_dims spec and a non-divisor head count
    spec = VAEArchitectureSpec(latent_dim=16, hidden_dims="128x64", n_heads=7, use_transformer=True)

    # When parsing dims and computing safe heads for d_model=128
    dims = spec.parsed_hidden_dims()
    safe_heads = spec.safe_num_heads(dims[0])

    # Then dims parse to (128, 64) and safe_heads divides 128 cleanly
    assert dims == (128, 64)
    assert safe_heads == 4
    assert dims[0] % safe_heads == 0
