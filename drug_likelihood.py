"""
Drug-level observational likelihood (main text, Equations (1)-(2)) and Visit-1
drug-category matrix construction for the polypharmacy BYM2 feature allocation
model.

Model (continuous relaxation replacing discrete A_ic by p_ic = sigmoid(Lambda_ic)):
    Lambda_ic = mu + phi_i + delta_c + (sigma_eta / sqrt(K)) * eta_i' zeta_c
    p_ic      = sigmoid(Lambda_ic)
    q_id      = eps + (1 - eps) * min(1, sum_c p_ic * B_dc / m_c)
    y_id      ~ Bernoulli(q_id),   d = 1, ..., D (D = 435 RxRisk-mapped drugs)

Exact sufficient-statistic representation:
    For the 417 single-indication drugs (L_d = sum_c B_dc = 1), every drug d
    indicated solely for category c has the identical prescribing probability
        r_ic = eps + (1 - eps) * (p_ic / m_c),
    because p_ic in (0, 1) and m_c >= 1 imply p_ic / m_c < 1. Summing their
    Bernoulli log-likelihoods within each (i, c) collapses 417 columns into 43
    exact sufficient-statistic counts (k_ic, n_ic), leaving only the 18
    multi-indication drugs (L_d > 1) to be evaluated explicitly. The resulting
    log-likelihood is mathematically identical to evaluating all N x D Bernoulli
    terms (verified by verify_exact_likelihood_equivalence()).
"""

import os
import logging
import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from bym2_model import GraphData, bym2_effect, bym2_interaction

log = logging.getLogger(__name__)

CACHE_PATH = "Data/cached/visit1_drug_data.npz"


def load_visit1_drug_data(cache_path=CACHE_PATH, use_cache=True):
    """
    Build (or load cached) Visit-1 patient-by-drug matrix Y_drugs (N x D) and
    binary drug-by-category matrix B (D x C) aligned to load_data() patient and
    condition ordering.

    Universe D: distinct RxNorm concepts (RxCUIs) with WHO ATC codes that appear
    at Visit 1 and map to at least one of the C = 43 RxRisk categories
    (L_d >= 1; drugs with L_d = 0 have q_id = eps independent of Lambda and do
    not affect the posterior).
    """
    if use_cache and os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=True)
        return (
            d["Y_drugs"].astype(np.float32),
            d["B"].astype(np.float32),
            d["drug_rxcuis"].tolist(),
            d["cond_names"].tolist(),
        )

    from dataloader import load_patients_from_csv_files, load_data

    log.info("Building Visit-1 patient-drug matrix Y_drugs and B from CSV files...")
    _, _, condition_list = load_data()
    cond_names = [c.name for c in condition_list]
    cond_idx = {name: j for j, name in enumerate(cond_names)}
    C = len(cond_names)

    patients = load_patients_from_csv_files()
    N = len(patients)

    # First pass: collect distinct Visit-1 mapped RxCUIs (with ATCs and >=1 RxRisk category)
    rxcui_to_cats = {}
    for p in patients:
        if not p.visits:
            continue
        for drug in p.visits[0]["drugs"]:
            if not getattr(drug, "atcs", None):
                continue
            cats = {cond_idx[c] for c in drug.Conditions if c in cond_idx}
            if not cats:
                continue
            rc = str(drug.rxcui)
            if rc not in rxcui_to_cats:
                rxcui_to_cats[rc] = set(cats)
            else:
                rxcui_to_cats[rc].update(cats)

    drug_rxcuis = sorted(rxcui_to_cats.keys())
    rxcui_to_col = {rc: idx for idx, rc in enumerate(drug_rxcuis)}
    D = len(drug_rxcuis)

    B = np.zeros((D, C), dtype=np.float32)
    for d_idx, rc in enumerate(drug_rxcuis):
        for c_idx in rxcui_to_cats[rc]:
            B[d_idx, c_idx] = 1.0

    Y_drugs = np.zeros((N, D), dtype=np.float32)
    for i, p in enumerate(patients):
        if not p.visits:
            continue
        for drug in p.visits[0]["drugs"]:
            if not getattr(drug, "atcs", None):
                continue
            rc = str(drug.rxcui)
            d_idx = rxcui_to_col.get(rc)
            if d_idx is not None:
                Y_drugs[i, d_idx] = 1.0

    # Sanity checks matching Section 6.1 audit
    L_d = B.sum(axis=1)
    m_c = B.sum(axis=0)
    assert np.all(L_d >= 1), "Expected all drugs in universe D to have L_d >= 1"
    assert np.all(m_c >= 1), "Expected every category c to have m_c >= 1"
    log.info(
        f"Built Visit-1 drug data: N={N}, C={C}, D={D} "
        f"(L_d=1: {int((L_d == 1).sum())}, L_d>1: {int((L_d > 1).sum())}; "
        f"m_c min={int(m_c.min())}, median={float(np.median(m_c)):.1f}, max={int(m_c.max())})"
    )

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        Y_drugs=Y_drugs.astype(np.uint8),
        B=B.astype(np.uint8),
        drug_rxcuis=np.array(drug_rxcuis, dtype=object),
        cond_names=np.array(cond_names, dtype=object),
    )
    log.info(f"Cached Visit-1 drug data to {cache_path}")
    return Y_drugs, B, drug_rxcuis, cond_names


def prepare_sufficient_stats(Y_drugs, B, obs_mask=None):
    """
    Precompute exact sufficient statistics for the Eq. (1)-(2) likelihood:
      - k_single, n_single: (N, C) observed dispensed counts and trial counts
        over the L_d = 1 drugs of each category c.
      - B_multi_norm: (D_multi, C) normalized weights B_dc / m_c for L_d > 1 drugs.
      - y_multi, mask_multi: (N, D_multi) binary outcomes and observation mask.
      - m_c: (C,) total number of indicated drugs per category (sum_d B_dc).
    """
    N, D = Y_drugs.shape
    D_b, C = B.shape
    assert D == D_b

    if obs_mask is None:
        obs_mask = np.ones((N, D), dtype=bool)
    else:
        obs_mask = np.asarray(obs_mask, dtype=bool)

    L_d = B.sum(axis=1)
    m_c = B.sum(axis=0).astype(np.float32)
    single_mask = L_d == 1
    multi_mask = L_d > 1

    # Single-indication drugs: collapse via matrix multiplication
    B_single = B[single_mask]  # (D_single, C) one-hot rows
    obs_single = obs_mask[:, single_mask].astype(np.float32)
    y_single = Y_drugs[:, single_mask].astype(np.float32) * obs_single
    k_single = y_single @ B_single  # (N, C)
    n_single = obs_single @ B_single  # (N, C)

    # Multi-indication drugs: evaluate directly
    B_multi_norm = (B[multi_mask] / m_c[None, :]).astype(np.float32)  # (D_multi, C)
    y_multi = Y_drugs[:, multi_mask].astype(np.float32)
    mask_multi = obs_mask[:, multi_mask].astype(np.float32)

    return dict(
        k_single=jnp.asarray(k_single),
        n_single=jnp.asarray(n_single),
        m_c=jnp.asarray(m_c),
        B_multi_norm=jnp.asarray(B_multi_norm),
        y_multi=jnp.asarray(y_multi),
        mask_multi=jnp.asarray(mask_multi),
    )


def exact_drug_loglik(Lambda, stats, eps=0.001):
    """Exact Eq. (1)-(2) Bernoulli log-likelihood evaluated via sufficient statistics."""
    q = jax.nn.sigmoid(Lambda)  # (N, C)
    # 1. Single-indication drugs (L_d = 1): r_ic = eps + (1 - eps) * q_ic / m_c
    r = jnp.clip(eps + (1.0 - eps) * (q / stats["m_c"][None, :]), 1e-6, 1.0 - 1e-6)
    ll_single = jnp.sum(
        stats["k_single"] * jnp.log(r)
        + (stats["n_single"] - stats["k_single"]) * jnp.log1p(-r)
    )
    # 2. Multi-indication drugs (L_d > 1): q_id = eps + (1 - eps) * min(1, sum_c q_ic B_dc / m_c)
    if stats["B_multi_norm"].shape[0] > 0:
        p_multi = jnp.clip(
            eps + (1.0 - eps) * jnp.minimum(1.0, q @ stats["B_multi_norm"].T),
            1e-6,
            1.0 - 1e-6,
        )
        ll_multi = jnp.sum(
            stats["mask_multi"]
            * (
                stats["y_multi"] * jnp.log(p_multi)
                + (1.0 - stats["y_multi"]) * jnp.log1p(-p_multi)
            )
        )
    else:
        ll_multi = 0.0
    return ll_single + ll_multi


def naive_drug_loglik(Lambda, Y_drugs, B, obs_mask=None, eps=0.001):
    """Reference naive Eq. (1)-(2) log-likelihood over all N x D entries (for testing)."""
    q = jax.nn.sigmoid(Lambda)
    m_c = jnp.maximum(jnp.sum(B, axis=0), 1.0)
    B_norm = B / m_c[None, :]
    p = jnp.clip(eps + (1.0 - eps) * jnp.minimum(1.0, q @ B_norm.T), 1e-6, 1.0 - 1e-6)
    ll = Y_drugs * jnp.log(p) + (1.0 - Y_drugs) * jnp.log1p(-p)
    if obs_mask is not None:
        ll = jnp.where(obs_mask, ll, 0.0)
    return jnp.sum(ll)


def verify_exact_likelihood_equivalence(Y_drugs, B, obs_mask=None, eps=0.001, seed=0):
    """Verify sufficient-statistic log-likelihood matches naive N x D Eq. (1)-(2) identically."""
    rng = np.random.default_rng(seed)
    N, C = Y_drugs.shape[0], B.shape[1]
    sub = min(N, 500)
    Lam = jnp.asarray(rng.normal(loc=-3.0, scale=2.0, size=(sub, C)).astype(np.float32))
    Y_sub = Y_drugs[:sub]
    mask_sub = obs_mask[:sub] if obs_mask is not None else None
    stats = prepare_sufficient_stats(Y_sub, B, obs_mask=mask_sub)
    ll_fast = float(exact_drug_loglik(Lam, stats, eps=eps))
    ll_naive = float(naive_drug_loglik(Lam, jnp.asarray(Y_sub), jnp.asarray(B),
                                       jnp.asarray(mask_sub) if mask_sub is not None else None,
                                       eps=eps))
    rel_err = abs(ll_fast - ll_naive) / max(1.0, abs(ll_naive))
    log.info(f"Likelihood equivalence check (sub={sub}): fast={ll_fast:.4f}, naive={ll_naive:.4f}, rel_err={rel_err:.2e}")
    assert rel_err < 1e-5, f"Mismatch between collapsed and naive Eq. (2) likelihood: {ll_fast} vs {ll_naive}"
    return rel_err


def bym2_drug_model(graph_I: GraphData, graph_F: GraphData, stats: dict,
                    eps=0.001, sd_U=1.0, sd_alpha=0.01, K=5):
    """
    Full BYM2 dependent feature allocation model with exact Eq. (1)-(2) drug
    observational likelihood (continuous relaxation A_ic -> sigmoid(Lambda_ic)).
    """
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    phi = bym2_effect("phi", graph_I, sd_U=sd_U, sd_alpha=sd_alpha)
    delta = bym2_effect("delta", graph_F, sd_U=sd_U, sd_alpha=sd_alpha)
    Lambda = mu + phi[:, None] + delta[None, :]
    if K > 0:
        sd_inter, eta, theta = bym2_interaction(graph_I.n, graph_F.n, K=K,
                                                sd_U=sd_U, sd_alpha=sd_alpha)
        Lambda = Lambda + (sd_inter / jnp.sqrt(K)) * (eta @ theta.T)
    numpyro.factor("obs_drugs", exact_drug_loglik(Lambda, stats, eps=eps))


def posterior_mean_drug_probs(samples, B, eps=0.001, K=5, chunk=100):
    """
    Reconstruct both:
      - P_cond: (N, C) posterior mean inclusion prob E[sigmoid(Lambda_ic) | D]
      - P_drug: (N, D) posterior mean drug prob E[q_id | D] under Eq. (2)
    Memory-safe chunked reconstruction.
    """
    mu = np.asarray(samples["mu"], dtype=np.float64)
    phi = np.asarray(samples["phi"], dtype=np.float64)
    delta = np.asarray(samples["delta"], dtype=np.float64)
    has_inter = "eta" in samples and "theta" in samples and "sd_inter" in samples and K > 0
    if has_inter:
        eta = np.asarray(samples["eta"], dtype=np.float64)
        theta = np.asarray(samples["theta"], dtype=np.float64)
        sd_inter = np.asarray(samples["sd_inter"], dtype=np.float64)

    S, N = phi.shape
    C = delta.shape[1]
    B64 = np.asarray(B, dtype=np.float64)
    m_c = np.maximum(B64.sum(axis=0), 1.0)
    B_norm_T = (B64 / m_c[None, :]).T  # (C, D)
    D = B64.shape[0]

    total_cond = np.zeros((N, C), dtype=np.float64)
    total_drug = np.zeros((N, D), dtype=np.float64)
    for s0 in range(0, S, chunk):
        s1 = min(S, s0 + chunk)
        lam = mu[s0:s1, None, None] + phi[s0:s1, :, None] + delta[s0:s1, None, :]
        if has_inter:
            lam = lam + (sd_inter[s0:s1, None, None] / np.sqrt(K)) * np.einsum(
                "sik,sck->sic", eta[s0:s1], theta[s0:s1]
            )
        q = 1.0 / (1.0 + np.exp(-np.clip(lam, -40.0, 40.0)))
        total_cond += q.sum(axis=0)
        # Eq. (2) drug probabilities averaged over draws in this chunk
        q_drug = eps + (1.0 - eps) * np.minimum(1.0, np.einsum("sic,cd->sid", q, B_norm_T))
        total_drug += q_drug.sum(axis=0)
    return total_cond / S, total_drug / S
