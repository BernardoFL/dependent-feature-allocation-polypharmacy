#!/usr/bin/env python
"""
Sensitivity of inference to the off-label probability epsilon in the drug-level
observational model (main text, Eq. (5)):

    P(d in D_i | A_i.) = eps + (1 - eps) * min(1, sum_c A_ic B_dc / m_c),   m_c = sum_d B_dc

Data are simulated with a true off-label rate eps_true (latent allocation A drawn
from the BYM2-style field; each condition a patient has triggers one of its
indicated drugs uniformly at random; every drug is additionally prescribed
off-label with probability eps_true). The model is then refit over a grid of
inference eps, with A relaxed to sigma(Lambda) as in simulation_bym_fdr.ipynb.

A single fixed dataset per eps_true branch is reused for every (rep, eps) fit, so
comparisons across eps are not confounded by changes in the data; `rep` indexes
MCMC seeds. Every fit is also compared with the eps = --eps_ref fit (the value used
in the paper) on the same data and seed.

Usage
-----
    python epsilon_drug_sweep_experiment.py
    python epsilon_drug_sweep_experiment.py --reps 1 --num_warmup 200 --num_samples 200   # smoke test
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
from numpyro.infer import MCMC, NUTS

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import precompute
from bym2_model import GraphData, bym2_effect, bym2_interaction
from knn_k_sweep_experiment import build_laplacian

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger("eps_drug_sweep")


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------

def generate_drug_condition_matrix(key, D, C, avg_conditions_per_drug):
    """Binary B (D x C) with density avg/C; every condition gets at least one drug
    (as simulation_bym_fdr.ipynb::generate_drug_condition_matrix)."""
    k1, k2 = random.split(key)
    B = np.array(random.bernoulli(k1, avg_conditions_per_drug / C, shape=(D, C))).astype(np.float64)
    empty = np.where(B.sum(0) == 0)[0]
    if empty.size:
        B[np.array(random.randint(k2, (empty.size,), 0, D)), empty] = 1.0
    return B


def generate_drug_observations(key, A, B, eps):
    """Each condition a patient has triggers one indicated drug uniformly at random;
    every drug is also prescribed off-label with probability eps
    (as simulation_bym_fdr.ipynb::generate_drug_observations)."""
    I, C = A.shape
    D = B.shape[0]
    rng = np.random.default_rng(int(random.randint(key, (), 0, 2 ** 31 - 1)))
    drugs = np.zeros((I, D))
    for c in range(C):
        idx = np.where(B[:, c] > 0)[0]
        for i in np.where(A[:, c] > 0)[0]:
            drugs[i, rng.choice(idx)] = 1.0
    off_label = rng.random((I, D)) < eps
    return np.maximum(drugs, off_label.astype(np.float64))


def generate_ground_truth(key, P, eps_true):
    I, C, D = P['I'], P['C'], P['D']
    k_loc, k_phi, k_xi, k_delta, k_A, k_B, k_drugs, k_mask = random.split(key, 8)

    locations = np.array(random.uniform(k_loc, shape=(I, 2)))
    L_true, _ = build_laplacian(locations, P['k_true'])
    Q_true = P['tau_s_true'] * L_true + (P['tau_u_true'] + 1e-5) * np.eye(I)
    phi_true = np.array(random.multivariate_normal(k_phi, jnp.zeros(I), jnp.array(np.linalg.inv(Q_true))))

    xi = np.array(random.normal(k_xi, shape=(C,))) * P['xi_std_true']
    R = P['rho_true'] * np.outer(xi, xi)
    np.fill_diagonal(R, 1.0)
    R = np.clip(0.5 * (R + R.T), -1.0, 1.0)
    np.fill_diagonal(R, 1.0)
    delta_true = np.array(random.multivariate_normal(
        k_delta, jnp.zeros(C), jnp.array(P['sigma_delta_true'] ** 2 * R + 1e-4 * np.eye(C))))

    Lambda_true = P['mu_true'] + phi_true[:, None] + delta_true[None, :]
    q_true = 1.0 / (1.0 + np.exp(-Lambda_true))
    A_true = np.array(random.bernoulli(k_A, q_true)).astype(np.float64)

    B = generate_drug_condition_matrix(k_B, D, C, P['avg_conditions_per_drug'])
    drugs = generate_drug_observations(k_drugs, A_true, B, eps_true)
    obs_mask = np.array(random.uniform(k_mask, shape=(I, D))) >= P['holdout_frac']  # True = train

    return dict(locations=locations, phi_true=phi_true, delta_true=delta_true,
                Lambda_true=Lambda_true, q_true=q_true, A_true=A_true, B=B,
                drugs=drugs, obs_mask=obs_mask, eps_true=eps_true)


# --------------------------------------------------------------------------
# Model (simulation_bym_fdr.ipynb::bym2_drug_model_masked, with the min(1, .) of Eq. (5))
# --------------------------------------------------------------------------

def drug_probs_fn(q, B, eps):
    B_norm = B / jnp.maximum(B.sum(0), 1.0)[None, :]          # B_dc / m_c
    return eps + (1.0 - eps) * jnp.minimum(1.0, q @ B_norm.T)  # (I, D)


def bym2_drug_model(graph_I, graph_F, drugs, obs_mask, B, eps, K=5):
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    phi = bym2_effect("phi", graph_I)
    delta = bym2_effect("delta", graph_F)
    Lambda = mu + phi[:, None] + delta[None, :]
    if K > 0:
        sd_inter, eta, theta = bym2_interaction(graph_I.n, graph_F.n, K=K)
        Lambda = Lambda + (sd_inter / jnp.sqrt(K)) * (eta @ theta.T)
    Lambda = numpyro.deterministic("Lambda", Lambda)
    p = jnp.clip(drug_probs_fn(jax.nn.sigmoid(Lambda), B, eps), 1e-6, 1.0 - 1e-6)
    with handlers.mask(mask=obs_mask):
        numpyro.sample("drugs", dist.Bernoulli(probs=p), obs=drugs)


# --------------------------------------------------------------------------
# One fit
# --------------------------------------------------------------------------

def _nll(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_and_evaluate(key, truth, W_F, eps, P):
    I, C = truth['A_true'].shape
    _, W_I = build_laplacian(truth['locations'], P['k_infer'])
    gI = GraphData.from_precomputed(precompute.precompute_bym2_graph(W_I, name="eps_drug_patient", use_cache=False))
    gF = GraphData.from_precomputed(precompute.precompute_bym2_graph(W_F, name="eps_drug_condition", use_cache=False))
    B_j = jnp.array(truth['B'])
    K = P['interaction_k']

    mcmc = MCMC(NUTS(bym2_drug_model), num_warmup=P['num_warmup'], num_samples=P['num_samples'],
                num_chains=P['num_chains'], progress_bar=False, chain_method='parallel')
    t0 = time.time()
    mcmc.run(key, gI, gF, jnp.array(truth['drugs']), jnp.array(truth['obs_mask']), B_j, eps, K=K)

    by_chain = mcmc.get_samples(group_by_chain=True)
    rhat_sites = ['lambda_phi', 'sd_phi', 'lambda_delta', 'sd_delta', 'mu'] + (['sd_inter'] if K > 0 else [])
    rhats = {s: float(np.max(numpyro.diagnostics.split_gelman_rubin(np.asarray(by_chain[s])))) for s in rhat_sites}
    n_div = int(np.sum(np.array(mcmc.get_extra_fields().get('diverging', jnp.array([0])))))

    s = mcmc.get_samples()
    Lambda_post = np.array(s['Lambda']).mean(0)
    q_bar = np.array(jax.nn.sigmoid(s['Lambda']).mean(0))               # E[sigma(Lambda)]
    p_drug = np.array(drug_probs_fn(jax.nn.sigmoid(s['Lambda']), B_j, eps).mean(0))
    runtime = time.time() - t0

    prev_true, prev_post = truth['q_true'].mean(0), q_bar.mean(0)
    held = ~truth['obs_mask']
    return dict(
        epsilon=eps, eps_true=truth['eps_true'], I=I, C=C, D=truth['B'].shape[0],
        lambda_rmse=float(np.sqrt(np.mean((truth['Lambda_true'] - Lambda_post) ** 2))),
        q_rmse=float(np.sqrt(np.mean((truth['q_true'] - q_bar) ** 2))),
        prev_rmse=float(np.sqrt(np.mean((prev_post - prev_true) ** 2))),
        prev_bias=float(np.mean(prev_post - prev_true)),
        member_auc=float(roc_auc_score(truth['A_true'].ravel(), q_bar.ravel())),
        phi_corr=float(np.corrcoef(truth['phi_true'], np.array(s['phi']).mean(0))[0, 1]),
        delta_corr=float(np.corrcoef(truth['delta_true'], np.array(s['delta']).mean(0))[0, 1]),
        heldout_drug_logloss=_nll(p_drug[held], truth['drugs'][held]),
        lambda_phi_est=float(np.array(s['lambda_phi']).mean()),
        lambda_delta_est=float(np.array(s['lambda_delta']).mean()),
        mu_est=float(np.array(s['mu']).mean()),
        sd_inter_est=float(np.array(s['sd_inter']).mean()) if K > 0 else 0.0,
        runtime_sec=runtime, n_divergences=n_div, max_rhat=max(rhats.values()),
        _Lambda_post=Lambda_post, _prev_post=prev_post,
    )


def add_reference_metrics(rows, eps_ref):
    """Compare every fit with the eps_ref fit of the same branch and rep."""
    ref = {(r['branch'], r['rep']): r for r in rows if r['epsilon'] == eps_ref}
    for r in rows:
        b = ref[(r['branch'], r['rep'])]
        r['ref_lambda_rmse'] = float(np.sqrt(np.mean((r['_Lambda_post'] - b['_Lambda_post']) ** 2)))
        r['ref_prev_spearman'] = float(spearmanr(r['_prev_post'], b['_prev_post'])[0])
        r['ref_prev_maxabs'] = float(np.max(np.abs(r['_prev_post'] - b['_prev_post'])))
        r['ref_dlambda_phi'] = r['lambda_phi_est'] - b['lambda_phi_est']
        r['ref_dlambda_delta'] = r['lambda_delta_est'] - b['lambda_delta_est']
    return [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def _panel_grid(df, panels, eps_ref, out_path, ncols):
    branches = sorted(df['branch'].unique(), key=lambda b: df.loc[df['branch'] == b, 'eps_true'].iloc[0])
    colors = dict(zip(branches, ['C0', 'C1', 'C2']))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.9 * nrows), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.axis('off')
    for ax, (col, label) in zip(axes.flat, panels):
        for b in branches:
            g = df[df['branch'] == b]
            agg = g.groupby('epsilon')[col].agg(['mean', 'std'])
            ax.errorbar(agg.index, agg['mean'], yerr=agg['std'].fillna(0.0), marker='o', ms=4,
                        capsize=3, color=colors[b], label=b)
            ax.axvline(g['eps_true'].iloc[0], color=colors[b], ls='--', alpha=0.5)
        ax.axvline(eps_ref, color='k', ls=':', alpha=0.6)
        ax.set_xscale('symlog', linthresh=1e-3)
        ax.set_xlim(0, df['epsilon'].max() * 1.5)
        ax.set_xlabel(r'inference $\epsilon$')
        ax.set_ylabel(label)
    axes.flat[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    log.info(f"Saved {out_path}")


def make_plots(df, eps_ref, plot_prefix):
    _panel_grid(df, [
        ('lambda_rmse', r'RMSE of logit field $\Lambda$'),
        ('prev_rmse', 'Category prevalence RMSE'),
        ('prev_bias', 'Mean prevalence bias'),
        ('member_auc', 'Membership AUC'),
        ('lambda_phi_est', r'$\hat\lambda_\phi$'),
        ('lambda_delta_est', r'$\hat\lambda_\delta$'),
        ('heldout_drug_logloss', 'Held-out drug log-loss'),
        ('n_divergences', 'Divergent transitions per fit'),
    ], eps_ref, f'{plot_prefix}_summary.pdf', ncols=4)
    _panel_grid(df, [
        ('ref_lambda_rmse', r'RMSD($\hat\Lambda_\epsilon$, $\hat\Lambda_{0.001}$)'),
        ('ref_prev_spearman', r'Spearman of prevalences vs $\epsilon=0.001$'),
        ('ref_dlambda_phi', r'$\hat\lambda_\phi(\epsilon)-\hat\lambda_\phi(0.001)$'),
        ('ref_dlambda_delta', r'$\hat\lambda_\delta(\epsilon)-\hat\lambda_\delta(0.001)$'),
    ], eps_ref, f'{plot_prefix}_vs_reference.pdf', ncols=4)


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--n_patients', default=50, type=int)
    ap.add_argument('--n_conditions', default=20, type=int)
    ap.add_argument('--drugs_per_condition', default=3.0, type=float, help='D = round(this * C)')
    ap.add_argument('--avg_conditions_per_drug', default=3.0, type=float)
    ap.add_argument('--mu_true', default=-1.5, type=float, help='true intercept (sets category prevalence)')
    ap.add_argument('--eps_true', default=[0.001, 0.05], type=float, nargs='+')
    ap.add_argument('--eps_grid', default=[0.0, 0.001, 0.01, 0.03, 0.05, 0.1, 0.2], type=float, nargs='+')
    ap.add_argument('--eps_ref', default=0.001, type=float)
    ap.add_argument('--reps', default=5, type=int)
    ap.add_argument('--num_warmup', default=700, type=int)
    ap.add_argument('--num_samples', default=350, type=int)
    ap.add_argument('--num_chains', default=2, type=int)
    ap.add_argument('--seed', default=0, type=int)
    ap.add_argument('--results_dir', default='Res/epsilon_drug_sweep', type=str)
    ap.add_argument('--plot_prefix', default='plots/eps_drug_sweep', type=str)
    args = ap.parse_args()

    numpyro.set_host_device_count(args.num_chains)
    C = args.n_conditions
    P = dict(I=args.n_patients, C=C, D=int(round(args.drugs_per_condition * C)),
             avg_conditions_per_drug=args.avg_conditions_per_drug,
             k_true=8, k_infer=8, tau_s_true=5.0, tau_u_true=0.5,
             sigma_delta_true=0.6, rho_true=0.7, xi_std_true=float(np.sqrt(0.05)),
             mu_true=args.mu_true, holdout_frac=0.15, interaction_k=5,
             num_warmup=args.num_warmup, num_samples=args.num_samples, num_chains=args.num_chains)
    assert args.eps_ref in args.eps_grid
    log.info(f"config: {P}, eps_true={args.eps_true}, eps_grid={args.eps_grid}, reps={args.reps}")

    key = random.PRNGKey(args.seed)
    rows = []
    for eps_true in args.eps_true:
        key, k_truth, k_cond = random.split(key, 3)
        truth = generate_ground_truth(k_truth, P, eps_true)
        _, W_F = build_laplacian(np.array(random.uniform(k_cond, shape=(C, 2))), min(10, C - 1))
        branch = f'eps_true={eps_true}'
        log.info(f"=== {branch}: A prevalence={truth['A_true'].mean():.3f}, drugs/patient="
                 f"{truth['drugs'].sum(1).mean():.2f}, D={P['D']}")
        for rep in range(args.reps):
            for eps in args.eps_grid:
                key, sub = random.split(key)
                r = fit_and_evaluate(sub, truth, W_F, eps, P)
                r.update(branch=branch, rep=rep)
                rows.append(r)
                log.info(f"  rep {rep} eps={eps:<6} lambda_rmse={r['lambda_rmse']:.3f} prev_rmse={r['prev_rmse']:.3f} "
                         f"auc={r['member_auc']:.3f} lam_phi={r['lambda_phi_est']:.3f} lam_delta={r['lambda_delta_est']:.3f} "
                         f"drug_ll={r['heldout_drug_logloss']:.4f} rhat={r['max_rhat']:.2f} div={r['n_divergences']} "
                         f"{r['runtime_sec']:.0f}s")

    df = pd.DataFrame(add_reference_metrics(rows, args.eps_ref))
    os.makedirs(args.results_dir, exist_ok=True)
    csv_path = os.path.join(args.results_dir, 'epsilon_drug_sweep_results.csv')
    df.to_csv(csv_path, index=False)
    log.info(f"Saved {csv_path}")
    make_plots(df, args.eps_ref, args.plot_prefix)
    cols = ['lambda_rmse', 'prev_rmse', 'prev_bias', 'member_auc', 'lambda_phi_est', 'lambda_delta_est',
            'heldout_drug_logloss', 'ref_lambda_rmse', 'ref_prev_spearman', 'ref_prev_maxabs', 'max_rhat']
    for b, g in df.groupby('branch'):
        log.info(f"\n=== {b} ===\n" + g.groupby('epsilon')[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
