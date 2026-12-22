"""
Unit tests for the low-rank interaction term (bym2_model.py) and exact
drug-level observational likelihood (drug_likelihood.py).

Run with: pytest test_bym2_interaction.py -v
"""

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from numpyro.infer import MCMC, NUTS, Predictive

from bym2_model import bym2_interaction, GraphData
from drug_likelihood import (
    bym2_drug_model,
    prepare_sufficient_stats,
    verify_exact_likelihood_equivalence,
)
from precompute import precompute_bym2_graph


def test_eta_theta_are_exactly_centered_per_factor():
    I, C, K = 17, 9, 4

    def model():
        return bym2_interaction(I, C, K=K)

    predictive = Predictive(model, num_samples=5)
    samples = predictive(jax.random.PRNGKey(0))

    eta = np.array(samples["eta"])
    theta = np.array(samples["theta"])

    assert np.allclose(eta.sum(axis=1), 0.0, atol=1e-5)
    assert np.allclose(theta.sum(axis=1), 0.0, atol=1e-5)


def test_bym2_interaction_site_shapes():
    I, C, K = 11, 6, 3

    def model():
        return bym2_interaction(I, C, K=K)

    predictive = Predictive(model, num_samples=2)
    samples = predictive(jax.random.PRNGKey(1))

    assert samples["sd_inter"].shape == (2,)
    assert samples["eta"].shape == (2, I, K)
    assert samples["theta"].shape == (2, C, K)
    assert np.all(np.array(samples["sd_inter"]) > 0)


def _small_graph_data(n, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    W = np.zeros((n, n))
    for a, b in zip(perm[:-1], perm[1:]):
        W[a, b] = W[b, a] = 1.0
    precomp = precompute_bym2_graph(W, name=f"interaction_test_{n}_{seed}", use_cache=False)
    return GraphData.from_precomputed(precomp)


def _synthetic_drug_stats(I=10, C=6, D=18, seed=0):
    rng = np.random.default_rng(seed)
    B = np.zeros((D, C), dtype=np.float32)
    # 12 single-indication drugs (2 per condition) + 6 multi-indication drugs
    for d in range(2 * C):
        B[d, d % C] = 1.0
    for d in range(2 * C, D):
        cats = rng.choice(C, size=2, replace=False)
        B[d, cats] = 1.0
    Y = rng.binomial(1, 0.15, size=(I, D)).astype(np.float32)
    return Y, B, prepare_sufficient_stats(Y, B)


def _run_tiny_mcmc(model, *args, **kwargs):
    kernel = NUTS(model)
    mcmc = MCMC(kernel, num_warmup=1, num_samples=1, num_chains=1, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(0), *args, **kwargs)
    return mcmc.get_samples()


def test_exact_drug_likelihood_equivalence():
    Y, B, _ = _synthetic_drug_stats(I=25, C=8, D=30, seed=7)
    rng = np.random.default_rng(11)
    mask = rng.random(Y.shape) >= 0.2
    assert verify_exact_likelihood_equivalence(Y, B, eps=0.001) < 1e-5
    assert verify_exact_likelihood_equivalence(Y, B, obs_mask=mask, eps=0.001) < 1e-5


def test_k_zero_disables_interaction():
    graph_I = _small_graph_data(10, seed=0)
    graph_F = _small_graph_data(6, seed=1)
    _, _, stats = _synthetic_drug_stats(I=10, C=6, D=18, seed=0)

    samples = _run_tiny_mcmc(bym2_drug_model, graph_I, graph_F, stats, eps=0.001, K=0)

    assert "sd_inter" not in samples
    assert "eta" not in samples
    assert "theta" not in samples


def test_k_positive_adds_interaction_sites():
    graph_I = _small_graph_data(10, seed=2)
    graph_F = _small_graph_data(6, seed=3)
    _, _, stats = _synthetic_drug_stats(I=10, C=6, D=18, seed=1)

    samples = _run_tiny_mcmc(bym2_drug_model, graph_I, graph_F, stats, eps=0.001, K=5)

    assert "sd_inter" in samples
    assert "eta" in samples
    assert "theta" in samples
    assert samples["eta"].shape == (1, 10, 5)
    assert samples["theta"].shape == (1, 6, 5)


def test_interaction_matrix_invariant_to_joint_rotation():
    rng = np.random.default_rng(42)
    I, C, K = 8, 5, 3
    eta = rng.normal(size=(I, K))
    theta = rng.normal(size=(C, K))
    Q, _ = np.linalg.qr(rng.normal(size=(K, K)))

    assert np.allclose(eta @ theta.T, (eta @ Q) @ (theta @ Q).T, atol=1e-10)
