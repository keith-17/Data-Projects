"""Unit tests for Hexagonal PyTorch MLP and all 5 VAE survival adapters (Given-When-Then)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from nn_utils import (
    GaussianVAE,
    MLPSurvivalEstimator,
    TORCH_AVAILABLE,
    VAEArchitectureSpec,
    build_vae_pipelines,
)

try:
    import torch
except ImportError:
    torch = None

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")


def test_mlp_estimator_supports_string_layers_jitter_swa_and_early_stopping(synthetic_survival_dataset):
    # Given synthetic survival data and an MLP configured with string layers, Gaussian jitter, SWA, and early stopping
    features, survival = synthetic_survival_dataset
    model = clone(
        MLPSurvivalEstimator(
            hidden_layer_sizes="32x16",
            n_epochs=15,
            patience=6,
            noise_std=0.05,
            use_swa=True,
            early_stopping=True,
            device="cpu",
            random_state=42,
        )
    )

    # When fitting and predicting
    model.fit(features, survival)
    preds = model.predict(features)

    # Then predictions are finite, non-constant, and index-aligned
    assert preds.index.equals(features.index)
    assert np.isfinite(preds).all()
    assert float(preds.std()) > 0.0


@pytest.mark.parametrize("use_transformer", [False, True])
def test_gaussian_vae_loss_matches_recon_plus_beta_kl(use_transformer):
    # Given a GaussianVAE (MLP or Transformer encoder) with non-divisor n_heads=5 on d_model=32
    spec = VAEArchitectureSpec(latent_dim=6, hidden_dims="32x16", beta=2.5, use_transformer=use_transformer, n_heads=5)
    vae = GaussianVAE(input_dim=8, spec=spec)
    batch = torch.randn(16, 8)

    # When computing loss and encoding latents
    total, recon, kl = vae.compute_loss(batch)
    latents = vae.encode_numpy(batch.numpy(), "cpu")

    # Then total == recon + beta * kl and latent shape is (16, 6)
    assert float(total.item()) == pytest.approx(float(recon.item()) + 2.5 * float(kl.item()), rel=1e-5)
    assert latents.shape == (16, 6)
    assert np.isfinite(latents).all()


def test_all_vae_pipelines_clone_fit_and_predict_with_string_hidden_dims(synthetic_survival_dataset):
    # Given all pipelines from the build_vae_pipelines composition root
    features, survival = synthetic_survival_dataset
    pipelines = build_vae_pipelines(random_state=42, device="cpu")

    # When cloning, setting string layer params, fitting, and predicting on each adapter
    for model_name, pipe in pipelines.items():
        adapter = clone(pipe.named_steps["model"])
        if model_name != "Random Shuffle":
            params = {"n_epochs": 5, "hidden_dims": "32x16", "latent_dim": 6, "patience": 3}
            if "MLP" in model_name or "Transformer" in model_name:
                params.update({"head_hidden": "16x8", "head_epochs": 5, "head_patience": 3})
            if "Transformer" in model_name:
                params["n_heads"] = 4
            if "LightGBM" in model_name:
                params["n_estimators"] = 10
            adapter.set_params(**params)
        adapter.fit(features, survival)
        preds = adapter.predict(features)

        # Then every adapter produces finite, index-aligned predictions with its model display name
        assert preds.index.equals(features.index)
        assert preds.name == model_name
        assert np.isfinite(preds).all()
