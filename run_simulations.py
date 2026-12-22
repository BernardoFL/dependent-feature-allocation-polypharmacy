#!/usr/bin/env python
"""
Clean, reproducible simulation studies for Section 5 of the main paper:

  1. --exp recovery (Figure 2, PPV, sigma_eta):
     Generates synthetic data under an additive misspecified truth (BYM2 phi,
     dense correlated Gaussian delta, no true interaction) and indirect drug
     prescriptions via Eq. (1)-(2). Fits the full BYM2+interaction drug model
     (K=5, eps=0.001) using NUTS and saves:
       - plots/drug_binary_matrix_vs_lambda_heatmap.pdf
       - plots/lambda_true_vs_estimated_hist2d.pdf

  2. --exp compare (Figure 3, BYM2 vs independent priors):
     Generates data with strong patient and condition dependence and compares
     the full BYM2 model against the independent-prior baseline (lambda=0) on
     20% held-out entries using NUTS for both models. Saves:
       - plots/bym_vs_indep_precision.pdf

Usage:
    python run_simulations.py --exp compare --n_sims 30 --num_warmup 800 --num_samples 400
    python run_simulations.py --exp recovery --n_sims 30 --num_warmup 800 --num_samples 400
    python run_simulations.py --exp all --n_sims 5 --num_warmup 200 --num_samples 100   # smoke test
"""

import os
import sys
import json
import time
import argparse
import logging

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import jax
import jax.numpy as jnp
from jax import random
import numpyro
import numpyro.distributions as dist
from numpyro import handlers
from numpyro.infer import MCMC, NUTS
from scipy.spatial.distance import cdist
from sklearn.neighbors import kneighbors_graph
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import precompute
from bym2_model import GraphData, bym2_effect, bym2_interaction
from drug_likelihood import bym2_drug_model, prepare_sufficient_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("run_simulations")


def build_knn_adj(coords, k):
    W = kneighbors_graph(coords, n_neighbors=min(k, len(coords) - 1), mode="connectivity", include_self=False)
    W = W.maximum(W.T).toarray().astype(np.float64)
    return W


def sample_structured_phi(rng, W, lam_true=0.99, var_true=1.0):
    """Draw a zero-mean scaled BYM2 patient field on adjacency W."""
    precomp = precompute.precompute_bym2_graph(W, name="sim_phi", use_cache=False)
    # Build scaled precision Q_star from edge list
    n = W.shape[0]
    Q_star = np.zeros((n, n), dtype=np.float64)
    ei, ew = precomp["edge_index"], precomp["edge_weight"]
    for a, b, w in zip(ei[0], ei[1], ew):
        Q_star[a, b] -= w
        Q_star[b, a] -= w
        Q_star[a, a] += w
        Q_star[b, b] += w
    Q_pinv = np.linalg.pinv(Q_star)
    Sigma = var_true * ((1.0 - lam_true) * np.eye(n) + lam_true * Q_pinv)
    phi = rng.multivariate_normal(np.zeros(n), Sigma + 1e-6 * np.eye(n))
    return phi - phi.mean(), GraphData.from_precomputed(precomp)


def sample_correlated_delta(rng, C, sigma_delta=0.6, rho=0.5, xi_std=0.316):
    """Misspecified (non-ICAR) correlated Gaussian condition effects."""
    xi = np.clip(rng.normal(0.0, xi_std, size=C), -1.0, 1.0)
    R = rho * np.outer(xi, xi)
    np.fill_diagonal(R, 1.0)
    Sigma = (sigma_delta ** 2) * R + 1e-4 * np.eye(C)
    delta = rng.multivariate_normal(np.zeros(C), Sigma)
    return delta - delta.mean(), R


def generate_synthetic_B(rng, D, C, frac_multi=0.05):
    """Binary drug-category matrix B (D x C) matching RxRisk structure (mostly L_d=1)."""
    B = np.zeros((D, C), dtype=np.float32)
    # Guarantee >= 1 single-indication drug per category
    for c in range(C):
        B[c, c] = 1.0
    for d in range(C, D):
        if rng.random() < frac_multi:
            k_cats = int(rng.choice([2, 3], p=[0.75, 0.25]))
            B[d, rng.choice(C, size=k_cats, replace=False)] = 1.0
        else:
            B[d, rng.integers(0, C)] = 1.0
    return B


def sample_drugs_eq2(rng, A_true, B, eps=0.001):
    """Sample observed prescriptions from Equations (1)-(2) given binary A_true."""
    m_c = np.maximum(B.sum(axis=0), 1.0)
    B_norm = B / m_c[None, :]
    q_drug = eps + (1.0 - eps) * np.minimum(1.0, A_true @ B_norm.T)
    return (rng.random(q_drug.shape) < q_drug).astype(np.float32)


def bym2_direct_masked(graph_I, graph_F, y, obs_mask, K=5):
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    phi = bym2_effect("phi", graph_I)
    delta = bym2_effect("delta", graph_F)
    Lambda = mu + phi[:, None] + delta[None, :]
    if K > 0:
        sd_inter, eta, theta = bym2_interaction(graph_I.n, graph_F.n, K=K)
        Lambda = Lambda + (sd_inter / jnp.sqrt(K)) * (eta @ theta.T)
    with handlers.mask(mask=obs_mask):
        numpyro.sample("obs", dist.Bernoulli(logits=Lambda), obs=y)


def indep_direct_masked(I, C, y, obs_mask):
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    sd_phi = numpyro.sample("sd_phi", dist.HalfNormal(1.0))
    sd_delta = numpyro.sample("sd_delta", dist.HalfNormal(1.0))
    phi_raw = numpyro.sample("phi_raw", dist.Normal(0.0, 1.0).expand([I]).to_event(1))
    delta_raw = numpyro.sample("delta_raw", dist.Normal(0.0, 1.0).expand([C]).to_event(1))
    phi = numpyro.deterministic("phi", sd_phi * (phi_raw - jnp.mean(phi_raw)))
    delta = numpyro.deterministic("delta", sd_delta * (delta_raw - jnp.mean(delta_raw)))
    Lambda = mu + phi[:, None] + delta[None, :]
    with handlers.mask(mask=obs_mask):
        numpyro.sample("obs", dist.Bernoulli(logits=Lambda), obs=y)


def reconstruct_lambda_mean(samples, K=0):
    lam = samples["mu"][:, None, None] + samples["phi"][:, :, None] + samples["delta"][:, None, :]
    if K > 0 and "eta" in samples:
        lam = lam + (samples["sd_inter"][:, None, None] / np.sqrt(K)) * np.einsum(
            "sik,sck->sic", samples["eta"], samples["theta"]
        )
    return np.asarray(lam.mean(axis=0), dtype=np.float64)


def run_recovery_experiment(args):
    """Experiment 1: Indirect prescription recovery (PPV, sigma_eta, Figure 2)."""
    rng = np.random.default_rng(args.seed)
    I, C, D, k, K = args.I, args.C, args.D, args.k, args.K
    ppvs, sd_inters, l2s = [], [], []
    snap = None

    for sim in range(args.n_sims):
        t0 = time.time()
        coords_I = rng.uniform(0.0, 1.0, size=(I, 2))
        W_I = build_knn_adj(coords_I, k)
        phi_true, graph_I = sample_structured_phi(rng, W_I, lam_true=0.8, var_true=1.0)

        delta_true, R_true = sample_correlated_delta(rng, C, sigma_delta=1.0, rho=0.5, xi_std=np.sqrt(0.1))
        # Build condition k-NN graph from |R_true| similarity
        dist_F = 1.0 - np.abs(R_true)
        np.fill_diagonal(dist_F, np.inf)
        W_F = np.zeros((C, C), dtype=np.float64)
        for c in range(C):
            nbrs = np.argsort(dist_F[c])[: min(k, C - 1)]
            W_F[c, nbrs] = 1.0
        W_F = np.maximum(W_F, W_F.T)
        graph_F = GraphData.from_precomputed(precompute.precompute_bym2_graph(W_F, name="sim_F", use_cache=False))

        mu_true = -1.0
        Lambda_true = mu_true + phi_true[:, None] + delta_true[None, :]
        p_true = 1.0 / (1.0 + np.exp(-Lambda_true))
        A_true = (rng.random((I, C)) < p_true).astype(np.float32)

        B = generate_synthetic_B(rng, D, C)
        Y_drugs = sample_drugs_eq2(rng, A_true, B, eps=args.eps)
        stats = prepare_sufficient_stats(Y_drugs, B)

        model = lambda: bym2_drug_model(graph_I, graph_F, stats, eps=args.eps, K=K)
        mcmc = MCMC(
            NUTS(model, max_tree_depth=8),
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=1,
            progress_bar=False,
        )
        mcmc.run(random.PRNGKey(args.seed + 1000 + sim))
        samples = {key: np.array(v) for key, v in mcmc.get_samples().items()}
        Lam_hat = reconstruct_lambda_mean(samples, K=K)
        p_hat = 1.0 / (1.0 + np.exp(-Lam_hat))
        pred = p_hat >= 0.5
        tp = int(np.sum(pred & (A_true == 1)))
        fp = int(np.sum(pred & (A_true == 0)))
        ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        l2 = float(np.linalg.norm(Lambda_true - Lam_hat))
        sdi = float(samples["sd_inter"].mean()) if K > 0 else 0.0

        ppvs.append(ppv)
        sd_inters.append(sdi)
        l2s.append(l2)
        if snap is None:
            snap = (A_true, Lambda_true, Lam_hat)
        log.info(
            f"[recovery {sim+1}/{args.n_sims}] PPV={ppv:.3f}, sigma_eta={sdi:.3f}, "
            f"L2={l2:.2f} ({time.time()-t0:.1f}s)"
        )

    os.makedirs("plots", exist_ok=True)
    A_true, Lambda_true, Lam_hat = snap

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].imshow(A_true, aspect="auto", cmap="Greys")
    axes[0].set_title(r"$A_{\mathrm{true}}$")
    axes[0].set_xlabel("Condition")
    axes[0].set_ylabel("Patient")
    im = axes[1].imshow(Lam_hat, aspect="auto", cmap="viridis")
    axes[1].set_title(r"$\widehat{\Lambda}$")
    axes[1].set_xlabel("Condition")
    plt.colorbar(im, ax=axes[1])
    plt.tight_layout()
    plt.savefig("plots/drug_binary_matrix_vs_lambda_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    h = ax.hist2d(Lambda_true.ravel(), Lam_hat.ravel(), bins=60, cmap="viridis")
    lo = min(Lambda_true.min(), Lam_hat.min())
    hi = max(Lambda_true.max(), Lam_hat.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.2)
    ax.set_xlabel(r"$\Lambda_{\mathrm{true}}$")
    ax.set_ylabel(r"$\widehat{\Lambda}$")
    plt.colorbar(h[3], ax=ax, label="Count")
    plt.tight_layout()
    plt.savefig("plots/lambda_true_vs_estimated_hist2d.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_sims": args.n_sims,
        "mean_ppv": float(np.nanmean(ppvs)),
        "sd_ppv": float(np.nanstd(ppvs)),
        "mean_sigma_eta": float(np.mean(sd_inters)),
        "mean_l2": float(np.mean(l2s)),
    }
    log.info(f"Recovery summary: {json.dumps(summary, indent=2)}")
    return summary


def run_compare_experiment(args):
    """Experiment 2: Honest BYM2 vs independent-prior comparison (Figure 3)."""
    rng = np.random.default_rng(args.seed + 500)
    I, C, k = args.I, args.C, args.k
    ppv_bym2, ppv_indep, l2_bym2, l2_indep = [], [], [], []

    for sim in range(args.n_sims):
        t0 = time.time()
        coords_I = rng.uniform(0.0, 1.0, size=(I, 2))
        W_I = build_knn_adj(coords_I, k)
        phi_true, graph_I = sample_structured_phi(rng, W_I, lam_true=0.99, var_true=1.5)

        coords_F = rng.uniform(0.0, 1.0, size=(C, 2))
        W_F = build_knn_adj(coords_F, min(k, C - 1))
        delta_true, graph_F = sample_structured_phi(rng, W_F, lam_true=0.99, var_true=1.5)

        mu_true = -0.5
        Lambda_true = mu_true + phi_true[:, None] + delta_true[None, :]
        p_true = 1.0 / (1.0 + np.exp(-Lambda_true))
        A_true = (rng.random((I, C)) < p_true).astype(np.float32)

        obs_mask = rng.random((I, C)) >= 0.20
        held = ~obs_mask

        # Fit BYM2 (additive, matching the dependence comparison) with NUTS
        m_bym = MCMC(
            NUTS(lambda: bym2_direct_masked(graph_I, graph_F, jnp.array(A_true), jnp.array(obs_mask), K=0), max_tree_depth=8),
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=1,
            progress_bar=False,
        )
        m_bym.run(random.PRNGKey(args.seed + 2000 + sim))
        s_bym = {key: np.array(v) for key, v in m_bym.get_samples().items()}
        lam_bym = reconstruct_lambda_mean(s_bym, K=0)

        # Fit independent-prior baseline with NUTS (same budget, no artificial shifts)
        m_ind = MCMC(
            NUTS(lambda: indep_direct_masked(I, C, jnp.array(A_true), jnp.array(obs_mask)), max_tree_depth=8),
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=1,
            progress_bar=False,
        )
        m_ind.run(random.PRNGKey(args.seed + 3000 + sim))
        s_ind = {key: np.array(v) for key, v in m_ind.get_samples().items()}
        lam_ind = reconstruct_lambda_mean(s_ind, K=0)

        def held_ppv(lam_hat):
            pred = (1.0 / (1.0 + np.exp(-lam_hat[held]))) >= 0.5
            y_h = A_true[held] == 1
            tp = int(np.sum(pred & y_h))
            fp = int(np.sum(pred & (~y_h)))
            return tp / (tp + fp) if (tp + fp) > 0 else float("nan")

        pb, pi = held_ppv(lam_bym), held_ppv(lam_ind)
        lb = float(np.linalg.norm(Lambda_true - lam_bym))
        li = float(np.linalg.norm(Lambda_true - lam_ind))
        ppv_bym2.append(pb)
        ppv_indep.append(pi)
        l2_bym2.append(lb)
        l2_indep.append(li)
        log.info(
            f"[compare {sim+1}/{args.n_sims}] PPV BYM2={pb:.3f} vs Indep={pi:.3f} | "
            f"L2 BYM2={lb:.2f} vs Indep={li:.2f} ({time.time()-t0:.1f}s)"
        )

    os.makedirs("plots", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    bins = np.linspace(0.4, 1.0, 25)
    axes[0].hist(ppv_bym2, bins=bins, alpha=0.65, color="steelblue", edgecolor="white", label="BYM2")
    axes[0].hist(ppv_indep, bins=bins, alpha=0.65, color="darkorange", edgecolor="white", label="BYM2 (indep priors)")
    axes[0].set_xlabel("PPV (Precision)", fontsize=16)
    axes[0].set_ylabel("Count", fontsize=16)
    axes[0].set_title("PPV: BYM2 vs BYM2 (indep priors)", fontsize=18)
    axes[0].legend(fontsize=14)

    bp = axes[1].boxplot(
        [l2_bym2, l2_indep],
        patch_artist=True,
        tick_labels=["BYM2", "BYM2 (indep priors)"],
        widths=0.5,
        boxprops=dict(linewidth=2),
        medianprops=dict(linewidth=2, color="black"),
    )
    for patch, color in zip(bp["boxes"], ["steelblue", "darkorange"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    axes[1].set_ylabel(r"$L_2$ Error ($\|\Lambda_{\mathrm{true}} - \widehat{\Lambda}\|_2$)", fontsize=16)
    axes[1].set_title(r"$L_2$ Error: BYM2 vs BYM2 (indep priors)", fontsize=18)
    axes[1].set_xlabel("Model", fontsize=16)
    for ax in axes:
        ax.tick_params(labelsize=14)
    plt.tight_layout()
    plt.savefig("plots/bym_vs_indep_precision.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_sims": args.n_sims,
        "ppv_bym2_mean": float(np.nanmean(ppv_bym2)),
        "ppv_indep_mean": float(np.nanmean(ppv_indep)),
        "l2_bym2_mean": float(np.mean(l2_bym2)),
        "l2_indep_mean": float(np.mean(l2_indep)),
    }
    log.info(f"Compare summary: {json.dumps(summary, indent=2)}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="all", choices=["recovery", "compare", "all"])
    ap.add_argument("--n_sims", default=30, type=int)
    ap.add_argument("--I", default=200, type=int)
    ap.add_argument("--C", default=50, type=int)
    ap.add_argument("--D", default=150, type=int)
    ap.add_argument("--k", default=10, type=int)
    ap.add_argument("--K", default=5, type=int)
    ap.add_argument("--eps", default=0.001, type=float)
    ap.add_argument("--num_warmup", default=800, type=int)
    ap.add_argument("--num_samples", default=400, type=int)
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--out_json", default="Res/simulation_summary.json", type=str)
    args = ap.parse_args()

    out = {}
    if args.exp in ("recovery", "all"):
        out["recovery"] = run_recovery_experiment(args)
    if args.exp in ("compare", "all"):
        out["compare"] = run_compare_experiment(args)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    log.info(f"Saved simulation summary to {args.out_json}")


if __name__ == "__main__":
    main()
