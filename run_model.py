#!/usr/bin/env python
"""
Fit the BYM2 feature allocation model (bym2_model.py) to the polypharmacy data.

    python run_model.py                      # unsharded fit, all N = 6,491 patients
    python run_model.py --start_idx 0 --end_idx 500 --shard_id 0 --num_shards 13
                                             # one consensus Monte Carlo shard (see run_shards.py)

Draws are saved to Res/bym2_<timestamp>[_shard_<id>]/mcmc_samples.npy.
"""

import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import argparse
import json
import logging
from datetime import datetime

import numpy as np
import jax.numpy as jnp
from jax import random
import numpyro
from numpyro.infer import MCMC, NUTS, HMC

from dataloader import load_data
from knn_utils import load_patient_knn, load_condition_knn
import precompute
from bym2_model import GraphData, bym2_static_model


def setup_logging(log_dir='logs'):
    """Log to a timestamped file in log_dir and to the console."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"bym2_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
    logging.info(f"Logging to {log_file}")
    return log_file


def run_bym2_inference(data, args):
    """
    Run the scaled-BYM2 model (bym2_spec.md): mu + phi + delta, with phi/delta
    each a BYM2 mixture (rescaled ICAR + iid) over the patient graph G_I and
    the condition graph G_F respectively. The likelihood is unchanged from
    run_bym_inference/bym_model.
    """
    logging.info("Starting BYM2 model inference (scaled ICAR + PC-prior mixing weight)...")
    key = random.PRNGKey(0)

    binary_data = jnp.where(data > 0.5, 1, 0)
    I, C = binary_data.shape
    logging.info(f"Using BYM2 model: I={I} (patients), C={C} (conditions)")

    # --- Build patient graph G_I as the induced subgraph on the exact global
    # patient indices loaded (correct even when --start_idx/--end_idx select a
    # non-prefix range; the old bym_model path always assumes a [0, I) prefix). ---
    logging.info("Building patient graph G_I...")
    patient_knn = load_patient_knn(lazy_load=True)
    start = args.start_idx if args.start_idx is not None else 0
    end = args.end_idx if args.end_idx is not None else start + I
    node_idx = np.arange(start, end)
    W_I_full = precompute.build_knn_graph(patient_knn['indices'], k=10)
    W_I = precompute.induce_subgraph(W_I_full, node_idx)
    logging.info(f"Patient graph G_I: {W_I.shape}, {int(W_I.nnz / 2)} edges")

    # --- Build condition graph G_F (new: not used anywhere in the old model). ---
    logging.info("Building condition graph G_F...")
    condition_knn = load_condition_knn(lazy_load=True)
    W_F = precompute.build_knn_graph(condition_knn['indices'], n=C, k=10)
    logging.info(f"Condition graph G_F: {W_F.shape}, {int(W_F.nnz / 2)} edges")

    logging.info("Precomputing BYM2 scaling + PC-prior tables (cached to Data/cached/bym2)...")
    precomp_I = precompute.precompute_bym2_graph(W_I, name="patient_graph")
    precomp_F = precompute.precompute_bym2_graph(W_F, name="condition_graph")
    graph_I = GraphData.from_precomputed(precomp_I)
    graph_F = GraphData.from_precomputed(precomp_F)
    logging.info(
        f"G_I: {graph_I.n_components} components "
        f"({int((~graph_I.nonsingleton_comp).sum())} singleton); "
        f"G_F: {graph_F.n_components} components "
        f"({int((~graph_F.nonsingleton_comp).sum())} singleton)"
    )

    # Consensus Monte Carlo shard: fractional prior p(theta_0)^{1/M} on the global parameters.
    global_prior_scale = 1.0 / args.num_shards
    if args.num_shards > 1:
        logging.info(f"Shard {args.shard_id} of {args.num_shards}: global prior raised to 1/{args.num_shards}")
    model = lambda: bym2_static_model(graph_I, graph_F, binary_data, K=args.interaction_k,
                                      global_prior_scale=global_prior_scale)
    if args.sampler == 'hmc':
        # Fixed short-trajectory HMC: NUTS's adaptive trajectory doubling was
        # taking very deep trees on this large, correlated ICAR field under a
        # diagonal mass matrix (observed: a full I=6491 fit tracking toward
        # hours instead of the ~36 min the old unscaled-BYM model took at the
        # same warmup/sample budget). A single leapfrog step (pure MALA) is
        # cheap but was observed to be numerically unstable here: sd_phi/
        # sd_delta multiplicatively scale their v/u base variables (a funnel),
        # and a single fixed-step gradient move can't traverse both the
        # funnel's neck and its body, so all 4 chains collapsed to a
        # different near-zero sd (r_hat in the tens-hundreds). A handful of
        # fixed steps per iteration is enough to move through the funnel
        # while keeping the per-iteration cost bounded and predictable
        # (unlike NUTS's unbounded adaptive depth).
        kernel = HMC(model, num_steps=args.hmc_num_steps, trajectory_length=None)
        sampler_desc = f"HMC(num_steps={args.hmc_num_steps})"
    else:
        kernel = NUTS(model, max_tree_depth=args.max_tree_depth)
        sampler_desc = f"NUTS(max_tree_depth={args.max_tree_depth})"

    logging.info(f"Running MCMC for BYM2 model with {sampler_desc} kernel...")
    mcmc = MCMC(
        kernel,
        num_warmup=args.num_warmup,
        num_samples=args.pnum,
        num_chains=4,
        progress_bar=True,
        jit_model_args=True,
        chain_method='parallel'
    )
    mcmc.run(key)

    samples = mcmc.get_samples()
    logging.info(f"MCMC completed. Sample keys: {list(samples.keys())}")

    mcmc.print_summary()

    if args.results_dir:
        results_dir = args.results_dir
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        shard_suffix = f"_shard_{args.shard_id}" if args.shard_id is not None else ""
        results_dir = f'./Res/bym2_{timestamp}{shard_suffix}'
    os.makedirs(results_dir, exist_ok=True)

    np.save(f"{results_dir}/mcmc_samples.npy", {k: np.array(v) for k, v in samples.items()})
    with open(f"{results_dir}/run_info.json", 'w') as f:
        json.dump({'start_idx': int(start), 'end_idx': int(end), 'shard_id': args.shard_id,
                   'num_shards': args.num_shards, 'num_chains': 4, 'num_warmup': args.num_warmup,
                   'num_samples': args.pnum, 'sampler': sampler_desc,
                   'interaction_k': args.interaction_k}, f, indent=1)

    logging.info(f"Results saved to {results_dir}")

    post_samples = {k: np.array(v) for k, v in samples.items()}
    return post_samples, None, None, None


def main():
    parser = argparse.ArgumentParser(description='Fit the BYM2 feature allocation model with NumPyro.')
    parser.add_argument('--pnum', default=5000, type=int,
                        help='Post-warmup draws per chain (4 chains).')
    parser.add_argument('--num_warmup', default=10000, type=int,
                        help='Warmup iterations per chain.')
    parser.add_argument('--sampler', default='nuts', type=str, choices=['nuts', 'hmc'],
                        help='nuts (default, used in the paper) or fixed short-trajectory HMC '
                             '(--hmc_num_steps leapfrog steps per iteration). HMC bounds the cost per '
                             'iteration but was observed to collapse into the sd/v,u funnel once the '
                             'interaction term was added.')
    parser.add_argument('--max_tree_depth', default=8, type=int,
                        help='--sampler nuts: caps the tree depth (2**depth leapfrog steps per '
                             'iteration). NUTS takes very deep trees on the large correlated ICAR '
                             'field; 8 was used in the paper.')
    parser.add_argument('--hmc_num_steps', default=8, type=int,
                        help='--sampler hmc: leapfrog steps per iteration.')
    parser.add_argument('--interaction_k', default=5, type=int,
                        help="Rank K of the patient-by-condition interaction eta_i' theta_c "
                             '(0 disables it).')
    parser.add_argument('--start_idx', default=None, type=int,
                        help='First patient (global index) of a shard.')
    parser.add_argument('--end_idx', default=None, type=int,
                        help='One past the last patient (global index) of a shard.')
    parser.add_argument('--shard_id', default=None, type=int,
                        help='Identifier for the current shard.')
    parser.add_argument('--num_shards', default=1, type=int,
                        help='Total number of shards M. With M > 1 the prior of the global '
                             'parameters is raised to 1/M (consensus Monte Carlo); see '
                             'run_shards.py. Default 1 = unsharded fit.')
    parser.add_argument('--results_dir', default=None, type=str,
                        help='Output directory (default Res/bym2_<timestamp>[_shard_<id>]).')
    args = parser.parse_args()

    numpyro.set_host_device_count(4)
    setup_logging()
    logging.info(f"Arguments: {args}")

    try:
        # Slice the cached full data so rows line up with the global patient
        # indices used to induce the shard's subgraph of G_I.
        A, _, _ = load_data()
        A_data = (A[:, :, 0] if A.ndim == 3 else A)[args.start_idx:args.end_idx]  # first visit
        logging.info(f"Loaded data shape: {A_data.shape}")
        post_samples, _, _, _ = run_bym2_inference(jnp.array(A_data, dtype=jnp.float32), args)
        logging.info(f"Inference completed. Posterior sample keys: {list(post_samples.keys())}")
    except Exception as e:
        logging.error(f"An error occurred during execution: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
