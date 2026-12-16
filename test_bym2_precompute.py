"""
Unit tests for precompute.py (BYM2 graph scaling / PC-prior tabulation) and
the prior-predictive property of bym2_model.py::bym2_effect.

Run with: pytest test_bym2_precompute.py -v
"""

import numpy as np
import pytest
import scipy.sparse as sp

from precompute import (
    icar_scaling_factor,
    _generalized_inverse,
    scale_icar_graph,
    tabulate_pc_prior,
    precompute_bym2_graph,
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _random_connected_adjacency(n, rng, extra_edges=0):
    """A connected graph on n nodes: a random-order path plus extra random edges."""
    perm = rng.permutation(n)
    W = np.zeros((n, n))
    for a, b in zip(perm[:-1], perm[1:]):
        W[a, b] = W[b, a] = 1.0
    for _ in range(extra_edges):
        i, j = rng.integers(0, n, size=2)
        if i != j:
            W[i, j] = W[j, i] = 1.0
    return W


def _laplacian(W):
    D = np.diag(W.sum(axis=1))
    return D - W


def _dense_gm_marginal_variance(Q):
    Q_inv = _generalized_inverse(Q)
    return float(np.exp(np.mean(np.log(np.diag(Q_inv)))))


@pytest.fixture
def small_graph():
    rng = np.random.default_rng(0)
    return _random_connected_adjacency(10, rng, extra_edges=8)


# --------------------------------------------------------------------------
# 1. icar_scaling_factor agrees with a pinv-based computation
# --------------------------------------------------------------------------

def test_icar_scaling_factor_matches_pinv(small_graph):
    Q = _laplacian(small_graph)
    s = icar_scaling_factor(Q)

    Q_pinv = np.linalg.pinv(Q)
    s_pinv = float(np.exp(np.mean(np.log(np.diag(Q_pinv)))))

    assert s == pytest.approx(s_pinv, abs=1e-8)


# --------------------------------------------------------------------------
# 2. After scaling, geometric mean of diag(Q_star^-) is 1.0 within 1e-8
# --------------------------------------------------------------------------

def test_scaling_normalizes_geometric_mean_variance(small_graph):
    Q = _laplacian(small_graph)
    s = icar_scaling_factor(Q)
    Q_star = s * Q
    gm = _dense_gm_marginal_variance(Q_star)
    assert gm == pytest.approx(1.0, abs=1e-8)


# --------------------------------------------------------------------------
# 3. Scaling factor is invariant to node permutation
# --------------------------------------------------------------------------

def test_scaling_factor_permutation_invariant(small_graph):
    rng = np.random.default_rng(42)
    n = small_graph.shape[0]
    perm = rng.permutation(n)

    Q = _laplacian(small_graph)
    Q_perm = _laplacian(small_graph[np.ix_(perm, perm)])

    s = icar_scaling_factor(Q)
    s_perm = icar_scaling_factor(Q_perm)
    assert s == pytest.approx(s_perm, abs=1e-10)


# --------------------------------------------------------------------------
# 4. Disconnected graph: per-component scaling, geometric mean variance 1
#    within each non-singleton component
# --------------------------------------------------------------------------

def test_disconnected_graph_per_component_scaling():
    rng = np.random.default_rng(1)
    n1, n2 = 6, 9
    W1 = _random_connected_adjacency(n1, rng, extra_edges=4)
    W2 = _random_connected_adjacency(n2, rng, extra_edges=6)
    # Two connected components of different topology, plus two isolated vertices.
    W = sp.block_diag([W1, W2, np.zeros((2, 2))]).toarray()
    n = W.shape[0]

    edge_index, edge_weight, comp_id, n_comp_nonsingleton, singleton_mask, component_data = \
        scale_icar_graph(W, return_component_data=True)

    assert n_comp_nonsingleton == 2
    assert singleton_mask.sum() == 2
    assert singleton_mask[n1 + n2:].all()
    assert not singleton_mask[:n1 + n2].any()

    for comp in component_data:
        members = comp["members"]
        # Reconstruct this component's *scaled* precision from the returned
        # edge list and check its geometric-mean marginal variance is 1.
        local_index = {g: i for i, g in enumerate(members)}
        m = len(members)
        Q_star_local = np.zeros((m, m))
        for gi, gj, w in zip(edge_index[0], edge_index[1], edge_weight):
            if gi in local_index and gj in local_index:
                li, lj = local_index[gi], local_index[gj]
                Q_star_local[li, lj] -= w
                Q_star_local[lj, li] -= w
        Q_star_local[np.diag_indices(m)] = -Q_star_local.sum(axis=1)
        gm = _dense_gm_marginal_variance(Q_star_local)
        assert gm == pytest.approx(1.0, abs=1e-6)


def test_scale_icar_graph_edges_only_within_components(small_graph):
    # sanity: no edges should ever cross singleton nodes
    n = small_graph.shape[0]
    W = sp.block_diag([small_graph, np.zeros((3, 3))]).toarray()
    edge_index, edge_weight, comp_id, n_comp_nonsingleton, singleton_mask = scale_icar_graph(W)
    assert edge_index.shape[1] > 0
    assert not np.any(singleton_mask[edge_index[0]])
    assert not np.any(singleton_mask[edge_index[1]])
    assert n_comp_nonsingleton == 1
    assert singleton_mask.sum() == 3


# --------------------------------------------------------------------------
# 5. PC-prior table integrates to 1 and gives P(lambda < 0.5) = 2/3
# --------------------------------------------------------------------------

def test_pc_prior_integrates_to_one_and_median(small_graph):
    _, _, _, _, _, component_data = scale_icar_graph(small_graph, return_component_data=True)
    lambda_grid, log_pi_grid = tabulate_pc_prior(component_data, grid_size=2001)

    assert lambda_grid[0] == 0.0

    dens = np.exp(log_pi_grid)
    total_mass = np.trapezoid(dens, lambda_grid)
    assert total_mass == pytest.approx(1.0, abs=1e-3)

    idx_half = np.searchsorted(lambda_grid, 0.5)
    mass_below_half = np.trapezoid(dens[:idx_half + 1], lambda_grid[:idx_half + 1])
    assert mass_below_half == pytest.approx(2.0 / 3.0, abs=1e-2)


def test_pc_prior_d_is_nondecreasing_from_zero(small_graph):
    from precompute import _kld_and_d
    _, _, _, _, _, component_data = scale_icar_graph(small_graph, return_component_data=True)
    # Drop the null-space (constant-direction) eigenvalue per component, same
    # as tabulate_pc_prior -- see its comment. Left in, KLD diverges as
    # lambda -> 1 and this test's own diff-based monotonicity check wouldn't
    # catch that (d is still technically nondecreasing, just unbounded).
    gammas = np.concatenate([
        np.sort(np.linalg.eigvalsh(c["Q_inv"]) / c["s"])[1:] for c in component_data
    ])
    lambda_grid = np.linspace(0.0, 0.9999, 1001)
    kld, d = _kld_and_d(gammas, lambda_grid)
    assert d[0] == 0.0
    assert np.all(np.diff(d) >= -1e-12)


def test_pc_prior_gammas_exclude_null_eigenvalue(small_graph):
    """The null-space (constant-direction) eigenvalue of each component's
    Q_inv is an exact float-precision zero, many orders of magnitude below
    every real gamma -- dropping the single smallest eigenvalue per component
    must remove exactly it, not a real (small but informative) direction."""
    _, _, _, _, _, component_data = scale_icar_graph(small_graph, return_component_data=True)
    for comp in component_data:
        eig = np.sort(np.linalg.eigvalsh(comp["Q_inv"]) / comp["s"])
        assert eig[0] < 1e-8, f"expected a numerical-zero null eigenvalue, got {eig[0]}"
        assert eig[1] > 1e-4, f"second-smallest eigenvalue too close to the null one: {eig[1]}"


def test_pc_prior_density_does_not_diverge_near_lambda_one(small_graph):
    """Regression test for the null-eigenvalue bug: leaving it in makes KLD
    (and thus the tabulated log-density) diverge as lambda -> 1, worsening
    rather than converging as the grid is refined. With it correctly dropped,
    refining the grid should leave the near-boundary density roughly stable."""
    _, _, _, _, _, component_data = scale_icar_graph(small_graph, return_component_data=True)

    _, log_pi_coarse = tabulate_pc_prior(component_data, grid_size=1001)
    _, log_pi_fine = tabulate_pc_prior(component_data, grid_size=20001)

    assert log_pi_coarse[-1] < 10.0, "density at lambda~=0.9999 looks blown up"
    assert abs(log_pi_fine[-1] - log_pi_coarse[-1]) < 2.0, (
        "log-density near the boundary should roughly converge under grid refinement, "
        f"got coarse={log_pi_coarse[-1]:.3f} fine={log_pi_fine[-1]:.3f}"
    )


# --------------------------------------------------------------------------
# 6. Prior predictive check (the property plain BYM lacks): with the
#    likelihood detached, simulate from the prior at lambda=0 and lambda=1
#    and confirm the marginal SD of the effect matches 1/sqrt(tau) = sd.
# --------------------------------------------------------------------------

def test_prior_predictive_marginal_sd_matches_sd():
    import jax
    import jax.numpy as jnp
    import numpyro
    from numpyro.infer import MCMC, NUTS

    from bym2_model import bym2_effect, GraphData

    rng = np.random.default_rng(7)
    n = 24
    W = _random_connected_adjacency(n, rng, extra_edges=20)
    precomp = precompute_bym2_graph(W, name="unittest_prior_pred", use_cache=False)
    graph = GraphData.from_precomputed(precomp)

    fixed_sd = 2.0

    def prior_only_model(lam_value):
        with numpyro.handlers.condition(data={
            "sd_test": jnp.array(fixed_sd),
            "lambda_test": jnp.array(lam_value),
        }):
            bym2_effect("test", graph, sd_U=1.0, sd_alpha=0.01)

    for lam_value, rel_tol in [(0.0, 0.15), (1.0, 0.25)]:
        kernel = NUTS(prior_only_model)
        mcmc = MCMC(kernel, num_warmup=1000, num_samples=3000, num_chains=1, progress_bar=False)
        mcmc.run(jax.random.PRNGKey(0), lam_value)
        draws = np.array(mcmc.get_samples()["test"])  # (num_samples, n)

        per_node_var = draws.var(axis=0)
        gm_sd = float(np.sqrt(np.exp(np.mean(np.log(per_node_var)))))

        assert gm_sd == pytest.approx(fixed_sd, rel=rel_tol), (
            f"lambda={lam_value}: geometric-mean marginal SD {gm_sd:.3f} "
            f"should be close to 1/sqrt(tau) = sd = {fixed_sd}"
        )
