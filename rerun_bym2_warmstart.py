#!/usr/bin/env python
"""
Warm-started rerun of the full production BYM2 fit after fixing the
null-eigenvalue bug in precompute.py::tabulate_pc_prior.

Bug recap: gamma_1..gamma_n (the eigenvalues feeding the lambda PC-prior)
was including each component's null-space (constant-direction) eigenvalue,
an exact float-precision zero. Left in, sigma_eig(lambda) -> 0 as lambda -> 1
for that eigenvalue, so the KLD's -log(sigma_eig) term diverges there,
producing a spurious density spike at lambda=1 that pulls sampling toward
pure spatial smoothing regardless of what the data support. Confirmed via
Res/bym2_20260825_193018: one of 4 chains landed pinned at lambda_delta~=1
(std=0.012) while the other three explored a broad 0.25-0.57 range -- a
genuine posterior mode split, not slow mixing (r_hat=2.31 on lambda_delta).
precompute.py::tabulate_pc_prior now drops that eigenvalue; this script
reruns the full I=6491 fit against the fixed prior tables (regenerated from
scratch -- the stale cache under Data/cached/bym2 was cleared, and the cache
key is now version-stamped so this can't recur silently).

Per the request to warm-start rather than restart from scratch: each of the
4 chains is initialized at ITS OWN last draw from the previous (buggy-prior)
run, transformed to the unconstrained space NUTS samples in. This is a
per-chain init (not one shared point) so the 4 chains keep independent
starting positions for r_hat to be meaningful, and it should sharply cut the
warmup needed to reach the typical set under the fixed model -- particularly
useful for the one chain that was stuck at the (now-removed) spurious mode,
since starting there under the fixed prior should let it escape immediately
rather than needing to random-walk away from scratch.

Sampler config (NUTS, max_tree_depth=8) mirrors the diagnostic run that fixed
the earlier HMC funnel-collapse (see run_model.py --sampler nuts
--max_tree_depth 8), which is why this script exists standalone rather than
extending run_model.py's CLI: warm-starting from a specific prior run's saved
posterior is inherently a one-off, not a repeatable flag-driven mode.
"""

import os
import argparse
import logging
from datetime import datetime

import numpy as np
import jax.numpy as jnp
from jax import random
import numpyro
from numpyro.infer import MCMC, NUTS

import precompute
from bym2_model import GraphData, bym2_static_model
from dataloader import load_data
from knn_utils import load_patient_knn, load_condition_knn

INTERACTION_K = 5
MAX_TREE_DEPTH = 8
NUM_CHAINS = 4

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger("bym2_warmstart")

# Sites bym2_static_model actually samples (numpyro.sample, not
# numpyro.deterministic) -- these are what init_params needs.
REAL_SUPPORT_SITES = ['mu', 'v_phi', 'u_phi', 'v_delta', 'u_delta']
POSITIVE_SUPPORT_SITES = ['sd_phi', 'sd_delta']  # Exponential -> unconstrained via log
UNIT_INTERVAL_SITES = ['lambda_phi', 'lambda_delta']  # Uniform(0,1) -> unconstrained via logit
INTERACTION_REAL_SITES = ['eta_raw', 'theta_raw']
INTERACTION_POSITIVE_SITES = ['sd_inter']


def build_init_params(samples, num_chains):
    """Per-chain last-draw init, transformed to the unconstrained space NUTS
    samples in: identity for real-support sites, log for Exponential-supported
    sd_* sites, logit for Uniform(0,1) lambda_* sites."""
    n_per = samples['mu'].shape[0] // num_chains
    eps = 1e-6

    def last_per_chain(name):
        arr = np.asarray(samples[name])
        return np.stack([arr[c * n_per:(c + 1) * n_per][-1] for c in range(num_chains)])

    def logit(x):
        x = np.clip(x, eps, 1 - eps)
        return np.log(x / (1 - x))

    def log_pos(x):
        return np.log(np.clip(x, eps, None))

    init = {}
    for name in REAL_SUPPORT_SITES:
        init[name] = last_per_chain(name)
    for name in POSITIVE_SUPPORT_SITES:
        init[name] = log_pos(last_per_chain(name))
    for name in UNIT_INTERVAL_SITES:
        init[name] = logit(last_per_chain(name))
    if INTERACTION_K > 0:
        for name in INTERACTION_REAL_SITES:
            init[name] = last_per_chain(name)
        for name in INTERACTION_POSITIVE_SITES:
            init[name] = log_pos(last_per_chain(name))
    return {k: jnp.asarray(v) for k, v in init.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prev_run_dir', default='Res/bym2_20260826_014451_warmstart_fixedprior',
                         help='Directory with a previous mcmc_samples.npy to warm-start each chain from.')
    parser.add_argument('--num_warmup', default=10000, type=int,
                         help='Re-adaptation steps. A continuation run already starting near the '
                              'typical set needs far less than a cold start.')
    parser.add_argument('--pnum', default=500, type=int, help='Post-warmup samples per chain.')
    parser.add_argument('--output_suffix', default='warmstart_fixedprior', type=str)
    parser.add_argument('--seed', default=1, type=int)
    args = parser.parse_args()

    log.info(f"Loading previous run's posterior from {args.prev_run_dir} for warm-start init...")
    prev_samples = np.load(os.path.join(args.prev_run_dir, "mcmc_samples.npy"), allow_pickle=True).item()

    log.info("Loading real data...")
    A, X_cov, condition_list = load_data()
    A_data = A[:, :, 0] if A.ndim == 3 else A
    binary_data = jnp.where(jnp.array(A_data, dtype=jnp.float32) > 0.5, 1, 0)
    I, C = binary_data.shape
    log.info(f"I={I} patients, C={C} conditions")

    log.info("Building patient graph G_I...")
    patient_knn = load_patient_knn(lazy_load=True)
    node_idx = np.arange(0, I)
    W_I_full = precompute.build_knn_graph(patient_knn['indices'], k=10)
    W_I = precompute.induce_subgraph(W_I_full, node_idx)
    log.info(f"Patient graph G_I: {W_I.shape}, {int(W_I.nnz / 2)} edges")

    log.info("Building condition graph G_F...")
    condition_knn = load_condition_knn(lazy_load=True)
    W_F = precompute.build_knn_graph(condition_knn['indices'], n=C, k=10)
    log.info(f"Condition graph G_F: {W_F.shape}, {int(W_F.nnz / 2)} edges")

    log.info("Precomputing BYM2 scaling + PC-prior tables (fixed null-eigenvalue "
             "handling; stale cache was cleared, so this regenerates from scratch)...")
    precomp_I = precompute.precompute_bym2_graph(W_I, name="patient_graph")
    precomp_F = precompute.precompute_bym2_graph(W_F, name="condition_graph")
    graph_I = GraphData.from_precomputed(precomp_I)
    graph_F = GraphData.from_precomputed(precomp_F)
    log.info(
        f"G_I: {graph_I.n_components} components "
        f"({int((~graph_I.nonsingleton_comp).sum())} singleton); "
        f"G_F: {graph_F.n_components} components "
        f"({int((~graph_F.nonsingleton_comp).sum())} singleton)"
    )

    log.info("Building per-chain warm-start init_params from previous run's last draws...")
    init_params = build_init_params(prev_samples, NUM_CHAINS)
    for k, v in init_params.items():
        log.info(f"  {k}: shape={v.shape}")

    model = lambda: bym2_static_model(graph_I, graph_F, binary_data, K=INTERACTION_K)
    kernel = NUTS(model, max_tree_depth=MAX_TREE_DEPTH)

    numpyro.set_host_device_count(NUM_CHAINS)
    mcmc = MCMC(
        kernel,
        num_warmup=args.num_warmup,
        num_samples=args.pnum,
        num_chains=NUM_CHAINS,
        progress_bar=True,
        jit_model_args=True,
        chain_method='parallel',
    )

    log.info(f"Running MCMC: NUTS(max_tree_depth={MAX_TREE_DEPTH}), "
             f"num_warmup={args.num_warmup}, num_samples={args.pnum}, "
             f"per-chain warm-started from {args.prev_run_dir}...")
    mcmc.run(random.PRNGKey(args.seed), init_params=init_params)

    samples = mcmc.get_samples()
    log.info(f"MCMC completed. Sample keys: {list(samples.keys())}")
    mcmc.print_summary()

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = f'./Res/bym2_{timestamp}_{args.output_suffix}'
    os.makedirs(results_dir, exist_ok=True)
    np.save(f"{results_dir}/mcmc_samples.npy", {k: np.array(v) for k, v in samples.items()})
    log.info(f"Results saved to {results_dir}")
    log.info("Inference completed successfully!")


if __name__ == "__main__":
    main()
