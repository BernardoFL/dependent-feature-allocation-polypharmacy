"""
Unit tests for the low-rank patient-condition interaction term added to
bym2_model.py (bym2_spec.md section 10 addendum).

Run with: pytest test_bym2_interaction.py -v
"""

import numpy as np
import pytest
import jax
import jax.numpy as jnp
import numpyro
from numpyro.infer import MCMC, NUTS, Predictive

from bym2_model import bym2_interaction, bym2_static_model, GraphData
from precompute import precompute_bym2_graph


# --------------------------------------------------------------------------
# 1. Exact per-factor double-centering (identifiability fix #1)
# --------------------------------------------------------------------------

def test_eta_theta_are_exactly_centered_per_factor():
    I, C, K = 17, 9, 4

    def model():
        return bym2_interaction(I, C, K=K)

    predictive = Predictive(model, num_samples=5)
    samples = predictive(jax.random.PRNGKey(0))

    eta = np.array(samples["eta"])      # (draws, I, K)
    theta = np.array(samples["theta"])  # (draws, C, K)

    assert np.allclose(eta.sum(axis=1), 0.0, atol=1e-5)
    assert np.allclose(theta.sum(axis=1), 0.0, atol=1e-5)


# --------------------------------------------------------------------------
# 2. sd_inter, eta, theta shapes and presence of expected sites
# --------------------------------------------------------------------------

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


# --------------------------------------------------------------------------
# 3. K=0 disables the interaction term entirely (no interaction sites, and
#    Lambda reduces to the pre-addendum mu + phi + delta model)
# --------------------------------------------------------------------------

def _small_graph_data(n, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    W = np.zeros((n, n))
    for a, b in zip(perm[:-1], perm[1:]):
        W[a, b] = W[b, a] = 1.0
    precomp = precompute_bym2_graph(W, name=f"interaction_test_{n}_{seed}", use_cache=False)
    return GraphData.from_precomputed(precomp)


def _run_tiny_mcmc(model, *args, **kwargs):
    # ImproperUniform (used inside bym2_effect for u_phi/u_delta) has no
    # .sample() -- it's only ever initialized via NUTS's init strategy in
    # unconstrained space, not forward-sampled under a plain seed handler.
    # A couple of NUTS iterations is the cheapest way to materialize a trace.
    kernel = NUTS(model)
    mcmc = MCMC(kernel, num_warmup=1, num_samples=1, num_chains=1, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(0), *args, **kwargs)
    return mcmc.get_samples()


def test_k_zero_disables_interaction():
    graph_I = _small_graph_data(10, seed=0)
    graph_F = _small_graph_data(6, seed=1)
    y = jnp.zeros((10, 6))

    samples = _run_tiny_mcmc(bym2_static_model, graph_I, graph_F, y, K=0)

    assert "sd_inter" not in samples
    assert "eta" not in samples
    assert "theta" not in samples


def test_k_positive_adds_interaction_sites():
    graph_I = _small_graph_data(10, seed=2)
    graph_F = _small_graph_data(6, seed=3)
    y = jnp.zeros((10, 6))

    samples = _run_tiny_mcmc(bym2_static_model, graph_I, graph_F, y, K=5)

    assert "sd_inter" in samples
    assert "eta" in samples
    assert "theta" in samples
    assert samples["eta"].shape == (1, 10, 5)
    assert samples["theta"].shape == (1, 6, 5)


# --------------------------------------------------------------------------
# 4. Rotational invariance of the reconstructed interaction matrix: applying
#    the same orthogonal rotation to eta and theta leaves eta @ theta.T
#    unchanged (documents/verifies the non-identifiability noted in the spec
#    addendum - individual factors aren't identified, but the product is).
# --------------------------------------------------------------------------

def test_interaction_matrix_invariant_to_joint_rotation():
    rng = np.random.default_rng(42)
    I, C, K = 8, 5, 3
    eta = rng.normal(size=(I, K))
    theta = rng.normal(size=(C, K))

    # Random orthogonal K x K rotation via QR.
    Q, _ = np.linalg.qr(rng.normal(size=(K, K)))

    interaction = eta @ theta.T
    interaction_rotated = (eta @ Q) @ (theta @ Q).T

    assert np.allclose(interaction, interaction_rotated, atol=1e-10)
