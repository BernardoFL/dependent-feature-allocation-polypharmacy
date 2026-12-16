#!/usr/bin/env python
"""
KNN graph size sweep experiment for the BYM model.

Uses simulated data (manageable size) to study how the number of neighbors k
in the patient k-NN graph -- from a minimally sparse graph (k=1) to the fully
connected graph (k = I-1) -- affects:
  - recovery of the structured/unstructured precision parameters (tau_s, tau_u)
  - recovery of the patient field phi and the combined latent field Lambda
  - held-out predictive performance (log-loss / recall on the positive class,
    since y is sparse and overall accuracy is dominated by the majority-0 class)
  - MCMC runtime and sampling diagnostics (divergences, max r_hat)

A single simulated dataset (locations, phi, delta, y) is generated once from
a fixed ground-truth graph (k_true neighbors), then reused for every
(repetition, k) fit in the sweep -- so comparisons across k are never
confounded by also changing the underlying data. "Repetitions" instead
index independent MCMC seeds at each k, isolating sampling variability from
data variability.

Use --k_true (or --k_true_frac, e.g. 0.8 for a highly-connected ground-truth
graph) to control the density of the graph used to *generate* the data,
independently of the k values swept at inference time.

Usage
-----
    python knn_k_sweep_experiment.py
    python knn_k_sweep_experiment.py --n_patients 50 --n_conditions 12 --reps 5
    python knn_k_sweep_experiment.py --k_true_frac 0.8 --results_dir Res/knn_k_sweep/dense_truth --plot_path plots/knn_k_sweep_dense_truth.pdf

With --model bym2, --sweep_graph chooses which graph is swept (patient G_I or
condition G_F); the other is held at its default. --k_F_true draws delta_true
from a GMRF on a true condition graph, so the G_F sweep has a correct answer:
    python knn_k_sweep_experiment.py --model bym2 --sweep_graph condition --n_conditions 43 --k_F_true 5
"""

import os
import time
import argparse
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
from jax import random

import numpyro
import numpyro.distributions as dist
import numpyro.diagnostics
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, HMC

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import kneighbors_graph

import precompute
from bym2_model import GraphData, bym2_effect, bym2_interaction

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger("knn_k_sweep")


# --------------------------------------------------------------------------
# Graph construction
# --------------------------------------------------------------------------

def build_laplacian(locations: np.ndarray, k: int) -> np.ndarray:
    """Dense (I x I) graph Laplacian L = D - W from a symmetrized k-NN graph."""
    I = locations.shape[0]
    k = int(np.clip(k, 1, I - 1))
    A = kneighbors_graph(locations, n_neighbors=k, mode='connectivity', include_self=False)
    W = (A + A.T).toarray().astype(bool).astype(np.float64)
    degrees = W.sum(axis=1)
    L = np.diag(degrees) - W
    return L, W


# --------------------------------------------------------------------------
# Ground-truth data generation
# --------------------------------------------------------------------------

def generate_ground_truth(key, I, C, k_true, tau_s_true, tau_u_true,
                           sigma_delta_true, rho_true, xi_std_true, holdout_frac,
                           k_F_true=None, tau_F_s_true=5.0, tau_F_u_true=0.5, sigma_F_true=1.0):
    """If k_F_true is set, delta_true is instead drawn from a GMRF on a k_F_true-NN
    graph over random condition locations (mirroring phi), so that the condition
    graph used at inference time has a true value to be right or wrong about. The
    extra randomness comes from a folded key, leaving the default stream unchanged."""
    key_F = random.fold_in(key, 1)
    key, k_loc, k_phi, k_delta, k_xi, k_obs, k_mask = random.split(key, 7)

    locations = np.array(random.uniform(k_loc, shape=(I, 2)))
    L_true, W_true = build_laplacian(locations, k_true)

    Q_true = tau_s_true * L_true + (tau_u_true + 1e-5) * np.eye(I)
    cov_phi = np.linalg.inv(Q_true)
    phi_true = np.array(random.multivariate_normal(k_phi, jnp.zeros(I), jnp.array(cov_phi)))

    xi_true = np.array(random.normal(k_xi, shape=(C,))) * float(xi_std_true)
    outer_xi = np.outer(xi_true, xi_true)
    R_raw = rho_true * outer_xi
    np.fill_diagonal(R_raw, 1.0)
    R_raw = np.clip(R_raw, -1.0, 1.0)
    R_true = 0.5 * (R_raw + R_raw.T)
    np.fill_diagonal(R_true, 1.0)
    delta_cov = (sigma_delta_true ** 2) * R_true + 1e-4 * np.eye(C)
    delta_true = np.array(random.multivariate_normal(k_delta, jnp.zeros(C), jnp.array(delta_cov)))

    cond_locations = None
    if k_F_true is not None:
        k_Floc, k_Fdelta = random.split(key_F)
        cond_locations = np.array(random.uniform(k_Floc, shape=(C, 2)))
        L_F_true, _ = build_laplacian(cond_locations, k_F_true)
        Q_F_true = tau_F_s_true * L_F_true + (tau_F_u_true + 1e-5) * np.eye(C)
        delta_true = np.array(random.multivariate_normal(
            k_Fdelta, jnp.zeros(C), jnp.array(np.linalg.inv(Q_F_true))))
        # centred GMRF draws are small (sd << 1 at tau_s=5); rescale so delta carries
        # enough signal for the condition graph to matter
        delta_true = sigma_F_true * (delta_true - delta_true.mean()) / delta_true.std()

    Lambda_true = phi_true[:, None] + delta_true[None, :]
    probs = 1.0 / (1.0 + np.exp(-Lambda_true))
    y = np.array(random.bernoulli(k_obs, probs)).astype(np.float64)

    obs_mask = np.array(random.uniform(k_mask, shape=(I, C))) >= holdout_frac  # True = used for training

    truth = dict(
        locations=locations, phi_true=phi_true, delta_true=delta_true,
        Lambda_true=Lambda_true, y=y, obs_mask=obs_mask,
        tau_s_true=tau_s_true, tau_u_true=tau_u_true, k_true=k_true,
        cond_locations=cond_locations, k_F_true=k_F_true,
    )
    return truth


# --------------------------------------------------------------------------
# Model (mirrors run_model.py::bym_model, with held-out masking added)
# --------------------------------------------------------------------------

def bym_model(L_pat, y, obs_mask):
    I, C = y.shape

    tau_s = numpyro.sample("tau_s", dist.HalfCauchy(2.0))
    tau_u = numpyro.sample("tau_u", dist.HalfCauchy(2.0))

    sigma_delta = numpyro.sample("sigma_delta", dist.HalfNormal(1.0))
    rho = numpyro.sample("rho", dist.Uniform(-1.0, 1.0))
    xi = numpyro.sample("xi", dist.Normal(0.0, jnp.sqrt(0.01)).expand([C]))

    outer_xi = jnp.outer(xi, xi)
    R_raw = rho * outer_xi
    R_raw = R_raw.at[jnp.diag_indices(C)].set(1.0)
    R_raw = jnp.clip(R_raw, -1.0, 1.0)
    R = 0.5 * (R_raw + R_raw.T)
    R = R.at[jnp.diag_indices(C)].set(1.0)
    delta_cov = (sigma_delta ** 2) * R + 1e-4 * jnp.eye(C)
    delta = numpyro.sample("delta", dist.MultivariateNormal(jnp.zeros(C), delta_cov))

    # phi ~ N(0, (tau_s*L_pat + tau_u*I)^-1), specified directly as a single proper GMRF.
    # (A `phi ~ Normal(0,1)` "base" sample plus additive structured/unstructured energy
    # factors -- as in run_model.py::bym_model -- silently injects an extra +1 identity
    # term into the precision, since the base sample's own log-density doesn't vanish.
    # That phantom precision swamps tau_s/tau_u whenever they're small, which is exactly
    # what made the graph (and thus k) appear not to matter.)
    precision = tau_s * L_pat + (tau_u + 1e-6) * jnp.eye(I)
    phi = numpyro.sample("phi", dist.MultivariateNormal(jnp.zeros(I), precision_matrix=precision))

    Lambda = numpyro.deterministic("Lambda", phi[:, None] + delta[None, :])

    with handlers.mask(mask=obs_mask):
        numpyro.sample("obs", dist.Bernoulli(logits=Lambda), obs=y)


# --------------------------------------------------------------------------
# BYM2 variant: same generative ground truth (still simulated from the tau_s/
# tau_u/L_pat model above -- only the *inference* model changes below), but
# phi and delta are fit as scaled-BYM2 mixtures (bym2_spec.md / bym2_model.py).
# Ground truth generation is untouched per spec section 8.
# --------------------------------------------------------------------------

def condition_locations(key, C):
    """Locations the inference condition graph is built on. By default these are
    unrelated to the ground truth (delta comes from the rho/xi correlated-MVN
    generator); with --k_F_true they are the locations delta_true was drawn on."""
    return np.array(random.uniform(key, shape=(C, 2)))


def build_condition_graph(locations, k_condition):
    _, W_F = build_laplacian(locations, k_condition)
    return W_F


def bym2_model_masked(graph_I, graph_F, y, obs_mask, K=5):
    """Mirrors bym2_model.py::bym2_static_model, with held-out masking added
    (same reason the local `bym_model` above isn't just run_model.py's, which
    has no masking support). Ground-truth data has no true interaction term
    (generate_ground_truth still uses the legacy phi+delta-only generator,
    unchanged per spec section 8), so this is also a check that adding the
    interaction term doesn't hurt phi/delta recovery when it isn't needed."""
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    phi = bym2_effect("phi", graph_I)
    delta = bym2_effect("delta", graph_F)
    Lambda = mu + phi[:, None] + delta[None, :]
    if K > 0:
        sd_inter, eta, theta = bym2_interaction(graph_I.n, graph_F.n, K=K)
        Lambda = Lambda + (sd_inter / jnp.sqrt(K)) * (eta @ theta.T)
    Lambda = numpyro.deterministic("Lambda", Lambda)
    with handlers.mask(mask=obs_mask):
        numpyro.sample("obs", dist.Bernoulli(logits=Lambda), obs=y)


def fit_and_evaluate_bym2(key, truth, W_F, k_infer, num_warmup, num_samples,
                           sampler='nuts', hmc_num_steps=8, interaction_k=5, k_F=None):
    I, C = truth['y'].shape
    _, W_I = build_laplacian(truth['locations'], k_infer)
    n_edges = int(W_I.sum() / 2)
    avg_degree = float(W_I.sum(axis=1).mean())

    precomp_I = precompute.precompute_bym2_graph(W_I, name="knn_sweep_patient", use_cache=False)
    precomp_F = precompute.precompute_bym2_graph(W_F, name="knn_sweep_condition", use_cache=False)
    graph_I = GraphData.from_precomputed(precomp_I)
    graph_F = GraphData.from_precomputed(precomp_F)

    y_j = jnp.array(truth['y'])
    mask_j = jnp.array(truth['obs_mask'])

    if sampler == 'hmc':
        # Fixed short-trajectory HMC, mirroring run_model.py::run_bym2_inference.
        # NOTE: validated (see knn_k_sweep notes) to NOT converge at this I=50
        # simulation scale even with num_warmup=10000 and 4 chains (r_hat up to
        # ~32, chains collapsing to different sd_phi/lambda_phi values) -- the
        # funnel that production dodges by using 8 fixed steps only becomes a
        # problem at production's much larger I~6491 scale where NUTS's adaptive
        # tree depth is too slow; at I=50, NUTS is both fast and convergent.
        # Kept here for completeness/production-parity checks, not for the sweep.
        kernel = HMC(bym2_model_masked, num_steps=hmc_num_steps, trajectory_length=None)
    else:
        kernel = NUTS(bym2_model_masked)
    # num_chains=4 mirrors production (run_model.py::run_bym2_inference) and, unlike a
    # single chain, lets us compute r_hat -- necessary here since single-chain fits can
    # silently land in different funnel modes (see note above).
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples,
                num_chains=4, progress_bar=False, chain_method='parallel')

    # JAX dispatches mcmc.run() asynchronously: timing stops here and starting the clock
    # again after would massively under-report cost, since the real compute only blocks
    # on the first line below that actually materializes concrete values. So `t0` starts
    # before mcmc.run() and `runtime` is captured only after all such materialization.
    t0 = time.time()
    mcmc.run(key, graph_I, graph_F, y_j, mask_j, K=interaction_k)

    # r_hat on a handful of scalar hyperparameters only -- NOT numpyro.diagnostics.summary()
    # over the full sample dict, which also computes effective_sample_size for every one of
    # the ~2*(I+C) per-node u/v sites and was observed to take ~110s per fit for that reason
    # alone (a fixed, non-negotiable cost per call, not per-site -- restricting to a handful
    # of sites doesn't avoid it, so summary() must be avoided entirely here).
    samples_by_chain = mcmc.get_samples(group_by_chain=True)
    rhat_sites = ['lambda_phi', 'sd_phi', 'lambda_delta', 'sd_delta', 'mu']
    if interaction_k > 0:
        rhat_sites.append('sd_inter')
    rhats = {name: float(np.max(numpyro.diagnostics.split_gelman_rubin(np.asarray(samples_by_chain[name]))))
             for name in rhat_sites}
    max_rhat = max(rhats.values())
    lambda_phi_rhat = rhats['lambda_phi']
    n_divergences = int(np.sum(np.array(mcmc.get_extra_fields().get('diverging', jnp.array([0])))))

    samples = mcmc.get_samples()
    phi_post = np.array(samples['phi']).mean(axis=0)
    sd_phi_post = float(np.array(samples['sd_phi']).mean())
    lambda_phi_post = float(np.array(samples['lambda_phi']).mean())
    lambda_delta_post = float(np.array(samples['lambda_delta']).mean())
    delta_post = np.array(samples['delta']).mean(axis=0)
    tau_phi_post = 1.0 / sd_phi_post ** 2
    sd_inter_post = float(np.array(samples['sd_inter']).mean()) if interaction_k > 0 else 0.0
    Lambda_post = np.array(samples['Lambda']).mean(axis=0)
    q_post = np.array(jax.nn.sigmoid(samples['Lambda']).mean(axis=0))  # E[sigma(Lambda)]
    runtime = time.time() - t0

    phi_corr = float(np.corrcoef(truth['phi_true'], phi_post)[0, 1])
    phi_rmse = float(np.sqrt(np.mean((truth['phi_true'] - phi_post) ** 2)))
    lambda_rmse = float(np.sqrt(np.mean((truth['Lambda_true'] - Lambda_post) ** 2)))
    # delta is sum-to-zero in the model (level absorbed by mu), so compare centred values
    delta_true_c = truth['delta_true'] - truth['delta_true'].mean()
    delta_corr = float(np.corrcoef(delta_true_c, delta_post)[0, 1])
    delta_rmse = float(np.sqrt(np.mean((delta_true_c - (delta_post - delta_post.mean())) ** 2)))

    # category prevalence and membership, the application's main outputs
    q_true = 1.0 / (1.0 + np.exp(-truth['Lambda_true']))
    prev_true = q_true.mean(axis=0)
    prev_post = q_post.mean(axis=0)
    prev_rmse = float(np.sqrt(np.mean((prev_post - prev_true) ** 2)))
    member_auc = float(roc_auc_score(truth['y'].ravel(), q_post.ravel()))
    top_est = np.argsort(-q_post, axis=1)[:, :3]
    top_true = np.argsort(-q_true, axis=1)[:, :3]
    top3_overlap = float(np.mean([len(set(a) & set(b)) / 3 for a, b in zip(top_est, top_true)]))

    held = ~truth['obs_mask']
    if held.sum() > 0:
        p_pred = 1.0 / (1.0 + np.exp(-Lambda_post[held]))
        y_held = truth['y'][held]
        eps = 1e-6
        p_clip = np.clip(p_pred, eps, 1 - eps)
        heldout_logloss = float(-np.mean(y_held * np.log(p_clip) + (1 - y_held) * np.log(1 - p_clip)))
        y_pred = (p_pred >= 0.5).astype(float)
        n_held_pos = int(y_held.sum())
        heldout_pos_recall = float((y_pred[y_held == 1] == 1).mean()) if n_held_pos > 0 else np.nan
    else:
        heldout_logloss, heldout_pos_recall, n_held_pos = np.nan, np.nan, 0

    return dict(
        k=k_infer, n_edges=n_edges, avg_degree=avg_degree,
        I=I, C=C, k_true=truth['k_true'],
        sd_phi_est=sd_phi_post, lambda_phi_est=lambda_phi_post, tau_phi_est=tau_phi_post,
        sd_inter_est=sd_inter_post, interaction_k=interaction_k,
        tau_s_true=truth['tau_s_true'], tau_u_true=truth['tau_u_true'],
        phi_corr=phi_corr, phi_rmse=phi_rmse, lambda_rmse=lambda_rmse,
        heldout_logloss=heldout_logloss, heldout_pos_recall=heldout_pos_recall, n_held_pos=n_held_pos,
        runtime_sec=runtime, n_divergences=n_divergences,
        max_rhat=max_rhat, lambda_phi_rhat=lambda_phi_rhat,
        n_comp_patient=int(graph_I.n_components),
        n_singleton_patient=int((~graph_I.nonsingleton_comp).sum()),
        k_F=k_F, k_F_true=truth['k_F_true'], lambda_delta_est=lambda_delta_post,
        delta_corr=delta_corr, delta_rmse=delta_rmse,
        prev_rmse=prev_rmse, member_auc=member_auc, top3_overlap=top3_overlap,
        # arrays for the comparison against the default-k fit; dropped before saving
        _Lambda_post=Lambda_post, _prev_post=prev_post,
    )


def add_reference_metrics(rows, k_ref):
    """Compare every fit with the fit at the default k (k_ref) of the swept graph, same rep:
    how much do Lambda, category prevalence and the BYM2 mixing weights move with k?"""
    ref = {r['rep']: r for r in rows if r['k_swept'] == k_ref}
    for r in rows:
        b = ref[r['rep']]
        r['ref_lambda_rmse'] = float(np.sqrt(np.mean((r['_Lambda_post'] - b['_Lambda_post']) ** 2)))
        r['ref_prev_spearman'] = float(spearmanr(r['_prev_post'], b['_prev_post'])[0])
        r['ref_prev_maxabs'] = float(np.max(np.abs(r['_prev_post'] - b['_prev_post'])))
        r['ref_dlambda_phi'] = r['lambda_phi_est'] - b['lambda_phi_est']
        r['ref_dlambda_delta'] = r['lambda_delta_est'] - b['lambda_delta_est']
    return [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]


# --------------------------------------------------------------------------
# Single (rep, k) fit + evaluation
# --------------------------------------------------------------------------

def fit_and_evaluate(key, truth, k_infer, num_warmup, num_samples):
    I, C = truth['y'].shape
    L_pat, W = build_laplacian(truth['locations'], k_infer)
    n_edges = int(W.sum() / 2)
    avg_degree = float(W.sum(axis=1).mean())

    L_pat_j = jnp.array(L_pat)
    y_j = jnp.array(truth['y'])
    mask_j = jnp.array(truth['obs_mask'])

    kernel = NUTS(bym_model)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples,
                num_chains=1, progress_bar=False)

    t0 = time.time()
    mcmc.run(key, L_pat_j, y_j, mask_j)
    runtime = time.time() - t0

    samples = mcmc.get_samples()
    n_divergences = int(np.sum(np.array(mcmc.get_extra_fields().get('diverging', jnp.array([0])))))

    phi_post = np.array(samples['phi']).mean(axis=0)
    tau_s_post = float(np.array(samples['tau_s']).mean())
    tau_u_post = float(np.array(samples['tau_u']).mean())
    Lambda_post = np.array(samples['Lambda']).mean(axis=0)

    phi_corr = float(np.corrcoef(truth['phi_true'], phi_post)[0, 1])
    phi_rmse = float(np.sqrt(np.mean((truth['phi_true'] - phi_post) ** 2)))
    lambda_rmse = float(np.sqrt(np.mean((truth['Lambda_true'] - Lambda_post) ** 2)))

    held = ~truth['obs_mask']
    if held.sum() > 0:
        p_pred = 1.0 / (1.0 + np.exp(-Lambda_post[held]))
        y_held = truth['y'][held]
        eps = 1e-6
        p_clip = np.clip(p_pred, eps, 1 - eps)
        heldout_logloss = float(-np.mean(y_held * np.log(p_clip) + (1 - y_held) * np.log(1 - p_clip)))
        # Overall accuracy is uninformative here: y is very sparse (mostly 0s), so predicting
        # all-0 already scores high. Track recall on the positive class instead -- of the
        # held-out entries that are actually 1, what fraction did the model correctly flag as 1.
        y_pred = (p_pred >= 0.5).astype(float)
        n_held_pos = int(y_held.sum())
        heldout_pos_recall = float((y_pred[y_held == 1] == 1).mean()) if n_held_pos > 0 else np.nan
    else:
        heldout_logloss, heldout_pos_recall, n_held_pos = np.nan, np.nan, 0

    return dict(
        k=k_infer, n_edges=n_edges, avg_degree=avg_degree,
        I=I, C=C, k_true=truth['k_true'],
        tau_s_est=tau_s_post, tau_u_est=tau_u_post,
        tau_s_true=truth['tau_s_true'], tau_u_true=truth['tau_u_true'],
        tau_s_abs_err=abs(tau_s_post - truth['tau_s_true']),
        phi_corr=phi_corr, phi_rmse=phi_rmse, lambda_rmse=lambda_rmse,
        heldout_logloss=heldout_logloss, heldout_pos_recall=heldout_pos_recall, n_held_pos=n_held_pos,
        runtime_sec=runtime, n_divergences=n_divergences,
    )


# --------------------------------------------------------------------------
# Sweep driver
# --------------------------------------------------------------------------

def k_grid(I, n_points=10):
    """Log-spaced k values from 1 to the full graph (I-1), always including both ends."""
    vals = np.unique(np.round(np.logspace(0, np.log10(I - 1), n_points)).astype(int))
    vals = np.clip(vals, 1, I - 1)
    vals = sorted(set(vals.tolist()) | {1, I - 1})
    return vals


def run_sweep(args):
    # bym2 fits use num_chains=4 (see fit_and_evaluate_bym2) for r_hat diagnostics;
    # without enough host devices those chains run sequentially instead of in
    # parallel, inflating wall-clock ~4x for no benefit.
    numpyro.set_host_device_count(4 if args.model == 'bym2' else 1)
    I, C = args.n_patients, args.n_conditions
    k_true = round(args.k_true_frac * (I - 1)) if args.k_true_frac is not None else args.k_true
    k_true = int(np.clip(k_true, 1, I - 1))
    # Each graph is held at its default while the other is swept (one at a time).
    k_patient_default = int(np.clip(args.k_patient_default or k_true, 1, I - 1))
    k_condition_default = int(np.clip(args.k_condition_default, 1, C - 1))
    sweep_condition = args.sweep_graph == 'condition'
    if sweep_condition and args.model != 'bym2':
        raise ValueError("--sweep_graph condition requires --model bym2 (bym has no condition graph)")
    if sweep_condition:
        ks = sorted(set(k_grid(C, args.n_k)) | {k_condition_default})
        k_ref = k_condition_default
    else:
        ks = k_grid(I, args.n_k)
        if args.model == 'bym2':
            ks = sorted(set(ks) | {k_patient_default})
        k_ref = k_patient_default
    log.info(f"I={I} patients, C={C} conditions, reps={args.reps}, k_true={k_true}, "
             f"k_F_true={args.k_F_true}, sweeping {args.sweep_graph} graph, k grid: {ks}")

    key = random.PRNGKey(args.seed)
    key, k_truth = random.split(key)
    # Single fixed ground-truth dataset for the whole sweep: every (rep, k) combination is
    # fit against the same simulated data, so comparisons across k are not confounded by
    # also varying the underlying truth. `rep` instead indexes independent MCMC seeds,
    # isolating sampling variability from data variability.
    truth = generate_ground_truth(
        k_truth, I, C, k_true=k_true,
        tau_s_true=args.tau_s_true, tau_u_true=args.tau_u_true,
        sigma_delta_true=args.sigma_delta_true, rho_true=args.rho_true,
        xi_std_true=np.sqrt(0.05), holdout_frac=args.holdout_frac,
        k_F_true=args.k_F_true, sigma_F_true=args.sigma_F_true,
    )
    log.info("Generated a single fixed ground-truth dataset; reusing it for every (rep, k) fit.")

    cond_locs = None
    if args.model == 'bym2':
        key, k_cond = random.split(key)
        cond_locs = truth['cond_locations'] if truth['cond_locations'] is not None else condition_locations(k_cond, C)
        if sweep_condition and args.k_F_true is None:
            log.warning("Sweeping the condition graph without --k_F_true: delta_true does not come "
                        "from any condition graph, so no k_F is 'correct'.")

    rows = []
    for rep in range(args.reps):
        for k_val in ks:
            key, subkey = random.split(key)
            log.info(f"rep {rep+1}/{args.reps}, {args.sweep_graph} k={k_val} ({args.model}) ...")
            if args.model == 'bym2':
                k_I, k_F = (k_patient_default, k_val) if sweep_condition else (k_val, k_condition_default)
                W_F = build_condition_graph(cond_locs, k_F)
                result = fit_and_evaluate_bym2(subkey, truth, W_F, k_I, args.num_warmup, args.num_samples,
                                                sampler=args.sampler, hmc_num_steps=args.hmc_num_steps,
                                                interaction_k=args.interaction_k, k_F=k_F)
                result['rep'] = rep
                result['sweep_graph'] = args.sweep_graph
                result['k_swept'] = k_val
                rows.append(result)
                log.info(
                    f"  -> lambda_phi_est={result['lambda_phi_est']:.3f}, "
                    f"lambda_delta_est={result['lambda_delta_est']:.3f}, "
                    f"phi_corr={result['phi_corr']:.3f}, delta_corr={result['delta_corr']:.3f}, "
                    f"prev_rmse={result['prev_rmse']:.3f}, heldout_logloss={result['heldout_logloss']:.3f}, "
                    f"max_rhat={result['max_rhat']:.3f}, "
                    f"runtime={result['runtime_sec']:.1f}s, divergences={result['n_divergences']}"
                )
            else:
                result = fit_and_evaluate(subkey, truth, k_val, args.num_warmup, args.num_samples)
                result['rep'] = rep
                rows.append(result)
                log.info(
                    f"  -> tau_s_est={result['tau_s_est']:.2f} (true {result['tau_s_true']:.2f}), "
                    f"phi_corr={result['phi_corr']:.3f}, heldout_logloss={result['heldout_logloss']:.3f}, "
                    f"runtime={result['runtime_sec']:.1f}s, divergences={result['n_divergences']}"
                )

    if args.model == 'bym2':
        rows = add_reference_metrics(rows, k_ref)
    df = pd.DataFrame(rows)
    df['model'] = args.model
    os.makedirs(args.results_dir, exist_ok=True)
    if args.model == 'bym':
        csv_name = "knn_k_sweep_results.csv"
    elif sweep_condition:
        csv_name = "knn_k_sweep_results_bym2_condition.csv"
    else:
        csv_name = "knn_k_sweep_results_bym2.csv"
    csv_path = os.path.join(args.results_dir, csv_name)
    df.to_csv(csv_path, index=False)
    log.info(f"Saved raw results to {csv_path}")
    return df


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def make_plots(df, I, out_path):
    metrics = [
        ("phi_corr", "corr(phi_true, phi_hat)"),
        ("lambda_rmse", "RMSE(Lambda_true, Lambda_hat)"),
        ("heldout_logloss", "Held-out log-loss"),
        ("tau_s_abs_err", "|tau_s_hat - tau_s_true|"),
        ("runtime_sec", "MCMC runtime (s)"),
        ("n_divergences", "# divergent transitions"),
    ]
    metric_cols = [c for c, _ in metrics]
    agg = df.groupby("k")[metric_cols].agg(["mean", "std"])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, label) in zip(axes.flat, metrics):
        m = agg[col]["mean"]
        s = agg[col]["std"].fillna(0.0)
        ax.errorbar(m.index, m.values, yerr=s.values, marker='o', capsize=3)
        ax.set_xscale('log')
        ax.set_xlabel("k (neighbors)")
        ax.set_ylabel(label)
        ax.axvline(I - 1, color='gray', linestyle='--', alpha=0.5, label='full graph')
        ax.legend(fontsize=8)
    fig.suptitle(f"BYM model sensitivity to k-NN graph size (I={I} simulated patients)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    log.info(f"Saved summary plot to {out_path}")


def make_plots_bym2(df, n_nodes, out_path, graph_label="patient"):
    """
    BYM2 fit against the swept k (k_swept) of one graph, the other held at its
    default. tau_phi_est/lambda_phi_est and lambda_delta_est replace
    tau_s_abs_err: under the BYM2 scaling they should be roughly FLAT across
    k -- there's no graph-dependent "true" value, so no reference line is drawn.

    prev_rmse / member_auc are the application-level outputs (category
    prevalence and membership). sd_inter_est checks the interaction term added
    on top of phi+delta: the simulated truth has no interaction, so it should
    shrink toward 0.
    """
    metrics = [
        ("phi_corr", "corr(phi_true, phi_hat)"),
        ("delta_corr", "corr(delta_true, delta_hat)"),
        ("lambda_rmse", "RMSE(Lambda_true, Lambda_hat)"),
        ("prev_rmse", "Category prevalence RMSE"),
        ("member_auc", "Membership AUC"),
        ("heldout_logloss", "Held-out log-loss"),
        ("lambda_phi_est", "lambda_phi estimate"),
        ("lambda_delta_est", "lambda_delta estimate"),
        ("tau_phi_est", "tau_phi estimate (1/sd_phi^2)"),
        ("sd_inter_est", "sd_inter estimate (0 = no true interaction)"),
        ("ref_lambda_rmse", "RMSE(Lambda_hat_k, Lambda_hat_default)"),
        ("runtime_sec", "MCMC runtime (s)"),
    ]
    metrics = [(c, l) for c, l in metrics if c in df.columns]
    metric_cols = [c for c, _ in metrics]
    kcol = "k_swept" if "k_swept" in df.columns else "k"
    agg = df.groupby(kcol)[metric_cols].agg(["mean", "std"])

    fig, axes = plt.subplots(3, 4, figsize=(19, 12))
    for ax in axes.flat[len(metrics):]:
        ax.axis('off')
    for ax, (col, label) in zip(axes.flat, metrics):
        m = agg[col]["mean"]
        s = agg[col]["std"].fillna(0.0)
        ax.errorbar(m.index, m.values, yerr=s.values, marker='o', capsize=3, color='C2')
        ax.set_xscale('log')
        ax.set_xlabel(f"k ({graph_label}-graph neighbors)")
        ax.set_ylabel(label)
        ax.axvline(n_nodes - 1, color='gray', linestyle='--', alpha=0.5, label='full graph')
        ax.legend(fontsize=8)
    fig.suptitle(f"BYM2 model sensitivity to the {graph_label} k-NN graph "
                 f"({n_nodes} simulated {graph_label}s)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    log.info(f"Saved summary plot to {out_path}")


# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Sweep k-NN graph size for the BYM model on simulated data.")
    parser.add_argument('--model', default='bym', type=str, choices=['bym', 'bym2'],
                        help='Inference model to sweep: bym (legacy tau_s/tau_u, default, unchanged) '
                             'or bym2 (scaled ICAR + PC-prior mixing weight, bym2_spec.md). '
                             'Ground-truth data generation is identical either way.')
    parser.add_argument('--n_patients', default=50, type=int)
    parser.add_argument('--n_conditions', default=12, type=int)
    parser.add_argument('--n_k', default=10, type=int, help='Number of k values in the log-spaced sweep grid.')
    parser.add_argument('--reps', default=5, type=int)
    parser.add_argument('--k_true', default=8, type=int, help='k used to generate the ground-truth graph/phi.')
    parser.add_argument('--k_true_frac', default=None, type=float,
                        help='If set, overrides --k_true as round(frac * (n_patients - 1)) neighbors '
                             '(e.g. 0.8 for a highly-connected ground-truth graph).')
    parser.add_argument('--tau_s_true', default=5.0, type=float)
    parser.add_argument('--tau_u_true', default=0.5, type=float)
    parser.add_argument('--sigma_delta_true', default=0.6, type=float)
    parser.add_argument('--rho_true', default=0.7, type=float)
    parser.add_argument('--holdout_frac', default=0.15, type=float)
    parser.add_argument('--num_warmup', default=800, type=int)
    parser.add_argument('--num_samples', default=500, type=int)
    parser.add_argument('--sampler', default='nuts', type=str, choices=['nuts', 'hmc'],
                        help='MCMC kernel for --model bym2 only (--model bym is always NUTS, '
                             'unchanged). hmc = fixed short-trajectory HMC, mirroring '
                             'run_model.py::run_bym2_inference.')
    parser.add_argument('--hmc_num_steps', default=8, type=int,
                        help='Fixed number of leapfrog steps per iteration when --sampler hmc.')
    parser.add_argument('--interaction_k', default=5, type=int,
                        help='--model bym2 only: number of latent factors K in the low-rank '
                             'eta_i\' theta_c interaction term (bym2_model.py::bym2_interaction). '
                             'Set to 0 to disable it. Ground truth has no true interaction '
                             '(spec section 8), so this checks it does not hurt recovery.')
    parser.add_argument('--sweep_graph', default='patient', type=str, choices=['patient', 'condition'],
                        help='--model bym2 only: which k-NN graph to sweep. The other graph is held '
                             'at its default (--k_patient_default / --k_condition_default).')
    parser.add_argument('--k_patient_default', default=None, type=int,
                        help='Patient-graph k used when sweeping the condition graph (default: k_true).')
    parser.add_argument('--k_condition_default', default=10, type=int,
                        help='Condition-graph k used when sweeping the patient graph (clipped to C-1; '
                             '10 matches run_model.py).')
    parser.add_argument('--k_F_true', default=None, type=int,
                        help='If set, delta_true is drawn from a GMRF on a k_F_true-NN condition graph '
                             'and the inference condition graph is built on the same locations.')
    parser.add_argument('--sigma_F_true', default=1.0, type=float,
                        help='With --k_F_true: sd that the centred delta_true draw is rescaled to.')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--results_dir', default='Res/knn_k_sweep', type=str)
    parser.add_argument('--plot_path', default='plots/knn_k_sweep.pdf', type=str)
    args = parser.parse_args()

    df = run_sweep(args)

    if args.model == 'bym2':
        plot_path = args.plot_path
        if plot_path == 'plots/knn_k_sweep.pdf':
            plot_path = ('plots/knn_k_sweep_bym2_condition.pdf' if args.sweep_graph == 'condition'
                         else 'plots/knn_k_sweep_bym2.pdf')
        n_nodes = args.n_conditions if args.sweep_graph == 'condition' else args.n_patients
        make_plots_bym2(df, n_nodes, plot_path, graph_label=args.sweep_graph)
        log.info("Summary (mean over reps):")
        log.info("\n" + df.groupby("k_swept")[["phi_corr", "delta_corr", "lambda_rmse", "prev_rmse",
                                                "heldout_logloss", "lambda_phi_est", "lambda_delta_est",
                                                "ref_lambda_rmse", "ref_prev_spearman",
                                                "runtime_sec"]].mean().to_string())
    else:
        make_plots(df, args.n_patients, args.plot_path)
        log.info("Summary (mean over reps):")
        log.info("\n" + df.groupby("k")[["phi_corr", "lambda_rmse", "heldout_logloss", "tau_s_abs_err", "runtime_sec"]].mean().to_string())


if __name__ == "__main__":
    main()
