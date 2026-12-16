"""
Precomputation for the scaled BYM2 priors used by ``bym2_model.py``.

Pure NumPy/SciPy (no JAX): builds k-NN adjacency matrices, rescales their ICAR
precision so the geometric-mean marginal variance is 1 (Sorbye & Rue, 2014),
handles disconnected graphs component-by-component (Freni-Sterrantino,
Ventrucci & Rue, 2018), and tabulates the PC prior for the BYM2 mixing weight
(Simpson et al., 2017). See bym2_spec.md for the derivations.

Everything here is deterministic given an adjacency matrix, so results are
cached to disk under ``Data/cached/bym2/`` keyed by a hash of the adjacency
pattern.
"""

import hashlib
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
from scipy.optimize import brentq


# --------------------------------------------------------------------------
# Graph construction
# --------------------------------------------------------------------------

def build_knn_graph(indices, n=None, k=10):
    """
    Symmetrized boolean k-NN adjacency from a precomputed KNN ``indices`` array.

    ``indices`` is (N_total, n_neighbors_available), sorted by increasing
    distance, with column 0 conventionally the self match (this mirrors the
    slicing already used in run_model.py's patient graph construction -
    spec section 8 says the graph construction itself must not change).

    Parameters
    ----------
    indices : (N_total, >=k+1) int array
    n : number of nodes to build the graph over (first n rows/entries of
        ``indices``); defaults to ``indices.shape[0]``.
    k : number of neighbors per node (columns 1..k).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n, n), symmetric 0/1 adjacency, zero diagonal.
    """
    if n is None:
        n = indices.shape[0]
    nbr = indices[:n, 1:1 + k]
    rows = np.repeat(np.arange(n), nbr.shape[1])
    cols = nbr.reshape(-1)
    # Drop neighbors that fall outside the requested node range so this is a
    # genuine induced subgraph on the first n nodes, not a dangling reference.
    valid = cols < n
    rows, cols = rows[valid], cols[valid]
    data = np.ones(rows.shape[0], dtype=np.float64)
    W = sp.coo_matrix((data, (rows, cols)), shape=(n, n))
    W = W.maximum(W.T)
    W = (W > 0).astype(np.float64)
    W.setdiag(0)
    W.eliminate_zeros()
    return W.tocsr()


def induce_subgraph(W_full, node_indices):
    """
    Proper induced subgraph of ``W_full`` on ``node_indices`` (arbitrary
    subset, not necessarily a prefix) - edges leaving the subset are dropped
    rather than clipped to a dummy node.

    Returns a (len(node_indices), len(node_indices)) csr adjacency in the
    order given by ``node_indices``.
    """
    node_indices = np.asarray(node_indices)
    W_full = sp.csr_matrix(W_full)
    return W_full[node_indices, :][:, node_indices]


# --------------------------------------------------------------------------
# 4.1 ICAR scaling factor (single connected component, n >= 2)
# --------------------------------------------------------------------------

def icar_scaling_factor(Q):
    """
    Q: (n, n) dense array, Q = D - W for ONE CONNECTED COMPONENT with n >= 2.
    Returns s such that s * Q has geometric-mean marginal variance 1.
    """
    n = Q.shape[0]
    J = np.ones((n, n)) / n
    Q_inv = np.linalg.inv(Q + J) - J
    return float(np.exp(np.mean(np.log(np.diag(Q_inv)))))


def _generalized_inverse(Q):
    """Q^- on the subspace orthogonal to the constant vector, for one component."""
    n = Q.shape[0]
    J = np.ones((n, n)) / n
    return np.linalg.inv(Q + J) - J


# --------------------------------------------------------------------------
# 4.2 Disconnected-graph handling (Freni-Sterrantino, Ventrucci & Rue, 2018)
# --------------------------------------------------------------------------

def _components(W):
    """Connected components of adjacency W. Returns (n_components, labels)."""
    n_components, labels = csgraph.connected_components(
        sp.csr_matrix(W), directed=False)
    return n_components, labels


def scale_icar_graph(W, return_component_data=False):
    """
    Per-component-scaled ICAR graph for a possibly-disconnected adjacency W.

    Returns
    -------
    edge_index : (2, E) int array, i < j, each scaled edge once.
    edge_weight : (E,) float array, s_comp for edges in that component.
    comp_id : (n,) int array of component labels.
    n_comp_nonsingleton : int
    singleton_mask : (n,) bool array (isolated vertices).

    If return_component_data, also returns a list of dicts (one per
    non-singleton component) with 'members', 'Q', 's', 'Q_inv' - reused by
    tabulate_pc_prior so the O(n^3) generalized inverse isn't recomputed.
    """
    W = sp.csr_matrix(W)
    n = W.shape[0]
    n_components, labels = _components(W)
    comp_id = labels.copy()
    singleton_mask = np.zeros(n, dtype=bool)

    edge_rows, edge_cols, edge_w = [], [], []
    n_comp_nonsingleton = 0
    component_data = []

    for comp in range(n_components):
        members = np.where(labels == comp)[0]
        if members.shape[0] < 2:
            singleton_mask[members] = True
            continue
        n_comp_nonsingleton += 1

        sub = np.asarray(W[np.ix_(members, members)].todense())
        deg = sub.sum(axis=1)
        Q_comp = np.diag(deg) - sub
        Q_inv = _generalized_inverse(Q_comp)
        s_comp = float(np.exp(np.mean(np.log(np.diag(Q_inv)))))

        iu, ju = np.triu_indices(members.shape[0], k=1)
        present = sub[iu, ju] > 0
        edge_rows.append(members[iu[present]])
        edge_cols.append(members[ju[present]])
        edge_w.append(np.full(int(present.sum()), s_comp))

        if return_component_data:
            component_data.append(dict(members=members, Q=Q_comp, s=s_comp, Q_inv=Q_inv))

    if edge_rows:
        edge_index = np.vstack([np.concatenate(edge_rows), np.concatenate(edge_cols)]).astype(np.int64)
        edge_weight = np.concatenate(edge_w).astype(np.float64)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_weight = np.zeros((0,), dtype=np.float64)

    if return_component_data:
        return edge_index, edge_weight, comp_id, n_comp_nonsingleton, singleton_mask, component_data
    return edge_index, edge_weight, comp_id, n_comp_nonsingleton, singleton_mask


# --------------------------------------------------------------------------
# 4.3 PC prior for lambda (tabulated numerically)
# --------------------------------------------------------------------------

def _kld_and_d(gammas, lambda_grid):
    """KLD(lambda) and d(lambda) = sqrt(2*KLD(lambda)) for eigenvalues gammas."""
    lam = lambda_grid[:, None]
    g = gammas[None, :]
    sigma_eig = (1.0 - lam) + lam * g
    kld = 0.5 * np.sum(sigma_eig - 1.0 - np.log(sigma_eig), axis=1)
    kld = np.maximum(kld, 0.0)
    return kld, np.sqrt(2.0 * kld)


def tabulate_pc_prior(component_data, grid_size=1001, target_median_mass=2.0 / 3.0):
    """
    Tabulate the PC prior log-density for lambda on a grid, from the
    eigenvalues of the scaled generalized inverse Q_star^- (spec section 4.3).

    Parameters
    ----------
    component_data : list of dicts from scale_icar_graph(..., return_component_data=True)
        (only non-singleton components carry structured eigenvalues).

    Returns
    -------
    lambda_grid : (grid_size,) float array on [0, 0.9999]
    log_pi_grid : (grid_size,) float array, normalized log-density (trapezoid rule).
    """
    gammas = []
    for comp in component_data:
        # Q_star^- = (1/s) * Q^- ; eigenvalues scale the same way.
        eigvals = np.linalg.eigvalsh(comp['Q_inv']) / comp['s']
        # Q_inv's construction (icar_scaling_factor's (Q+J)^-1 - J trick) zeros
        # out the null-space (constant) direction, leaving it as an exact-zero
        # eigenvalue among the m eigenvalues of this m x m component. Spec
        # section 4.3 requires dropping it before building gamma_1..gamma_n
        # ("drop the null-space directions - there are n_comp_nonsingleton of
        # them"): left in, sigma_eig(lambda) = (1-lambda) + lambda*gamma -> 0
        # as lambda -> 1 for that near-zero gamma, and the -log(sigma_eig)
        # term in the KLD diverges there, producing a spurious density spike
        # at lambda=1 that pulls sampling toward pure-smoothing regardless of
        # what the data support. The null eigenvalue is a clean float-precision
        # zero (~1e-15), many orders of magnitude below the smallest real one,
        # so dropping the single smallest eigenvalue per component is exact.
        eigvals = np.sort(eigvals)[1:]
        gammas.append(eigvals)
    if gammas:
        gammas = np.concatenate(gammas)
    else:
        gammas = np.zeros((0,))

    lambda_grid = np.linspace(0.0, 0.9999, grid_size)
    if gammas.shape[0] == 0:
        # No structured component at all: lambda is not identified by the graph.
        # Fall back to a flat (improper-uniform-like) log-density.
        log_pi_grid = np.zeros_like(lambda_grid)
        return lambda_grid, log_pi_grid

    kld, d = _kld_and_d(gammas, lambda_grid)
    assert d[0] == 0.0, "d(0) must be exactly 0"
    assert np.all(np.diff(d) >= -1e-12), "d(lambda) must be non-decreasing"

    d_prime = np.gradient(d, lambda_grid)
    d_prime = np.maximum(d_prime, 1e-12)  # d is flat only at lambda=0 in degenerate cases

    def median_defect(theta):
        # P(lambda < 0.5) under the (unnormalized) exponential-on-d density,
        # via trapezoid CDF at lambda=0.5, normalized by the grid total mass.
        log_dens = np.log(theta) - theta * d + np.log(d_prime)
        dens = np.exp(log_dens - log_dens.max())
        total = np.trapezoid(dens, lambda_grid)
        idx_half = np.searchsorted(lambda_grid, 0.5)
        mass_below_half = np.trapezoid(dens[:idx_half + 1], lambda_grid[:idx_half + 1])
        return mass_below_half / total - target_median_mass

    theta = brentq(median_defect, 1e-6, 1e6, xtol=1e-10, rtol=1e-10)

    log_dens = np.log(theta) - theta * d + np.log(d_prime)
    log_offset = log_dens.max()
    z = np.trapezoid(np.exp(log_dens - log_offset), lambda_grid)
    log_Z = log_offset + np.log(z)
    log_pi_grid = log_dens - log_Z
    return lambda_grid, log_pi_grid


# --------------------------------------------------------------------------
# 5.4 PC prior on the standard deviation
# --------------------------------------------------------------------------

def sd_exponential_rate(alpha=0.01, U=1.0):
    """theta_U such that P(sd > U) = alpha under sd ~ Exponential(theta_U)."""
    return -np.log(alpha) / U


# --------------------------------------------------------------------------
# End-to-end precompute + disk cache
# --------------------------------------------------------------------------

def _hash_adjacency(W):
    W = sp.csr_matrix(W)
    h = hashlib.sha256()
    h.update(np.asarray(W.shape, dtype=np.int64).tobytes())
    h.update(W.indptr.tobytes())
    h.update(W.indices.tobytes())
    h.update(np.round(W.data, 8).tobytes())
    return h.hexdigest()[:16]


# Bump this whenever tabulate_pc_prior/scale_icar_graph's math changes, so a
# code fix can't silently keep being shadowed by a stale cached table keyed
# only on the adjacency hash (this is exactly how the null-eigenvalue bug -
# dropped gammas now excluding the constant-direction eigenvalue, see
# tabulate_pc_prior - could otherwise persist in Data/cached/bym2 forever).
_PRECOMPUTE_CACHE_VERSION = 2


def precompute_bym2_graph(W, name, cache_dir="Data/cached/bym2",
                           lambda_prior="pc", grid_size=1001, use_cache=True):
    """
    Full BYM2 precomputation for one graph: scaled ICAR edges + PC-prior grid.
    Cached to ``{cache_dir}/{name}_{hash}_v{_PRECOMPUTE_CACHE_VERSION}.npz``.

    Returns a dict with keys: edge_index, edge_weight, comp_id,
    n_comp_nonsingleton, singleton_mask, lambda_grid, log_pi_grid, n.
    """
    n = W.shape[0]
    key = _hash_adjacency(W)
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{name}_{lambda_prior}_{key}_v{_PRECOMPUTE_CACHE_VERSION}.npz")

    if use_cache and os.path.exists(cache_path):
        data = np.load(cache_path)
        return {k: data[k] for k in data.files} | {"n": n}

    (edge_index, edge_weight, comp_id, n_comp_nonsingleton, singleton_mask,
     component_data) = scale_icar_graph(W, return_component_data=True)

    if lambda_prior == "pc":
        lambda_grid, log_pi_grid = tabulate_pc_prior(component_data, grid_size=grid_size)
    elif lambda_prior == "uniform":
        lambda_grid = np.linspace(0.0, 0.9999, grid_size)
        log_pi_grid = np.zeros_like(lambda_grid)
    else:
        raise ValueError(f"Unknown lambda_prior: {lambda_prior}")

    result = dict(
        edge_index=edge_index, edge_weight=edge_weight, comp_id=comp_id,
        n_comp_nonsingleton=np.array(n_comp_nonsingleton), singleton_mask=singleton_mask,
        lambda_grid=lambda_grid, log_pi_grid=log_pi_grid,
    )
    if use_cache:
        np.savez_compressed(cache_path, **result)
    result["n"] = n
    return result
