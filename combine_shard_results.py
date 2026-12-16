#!/usr/bin/env python
"""
Combine BYM2 shard fits into a consensus posterior (Supplement, Section S.6).

  theta_0 = (mu, sd_phi, lambda_phi, sd_delta, lambda_delta, sd_inter, delta)
      global: combined jointly by the free-support 2-Wasserstein barycenter of
      the M subposteriors (POT), with lambda_phi, lambda_delta on the logit
      scale and mapped back to [0, 1].
  phi_i, eta_i
      shard-specific: concatenated across shards (independent across shards).
  theta (zeta in the paper)
      identified only up to a rotation that differs between shards, so it is
      kept per shard (theta_shard) and the interaction term is evaluated
      within shard, (sd_inter_m / sqrt(K)) eta_i' theta_m, which is
      rotation-invariant. Rotation-invariant summaries that compare eta
      across different shards (e.g. cos(eta_i, eta_j)) are not meaningful.

Draws are thinned to --n_support per shard before the barycenter (the exact
OT problems are n_support x n_support). Draw s of the output pairs barycenter
point s with draw s of every shard.

    python combine_shard_results.py --manifest Res/bym2_sharded_<ts>/manifest.json

Writes mcmc_samples.npy and combine_info.json next to the manifest; the
combined samples work with paper_results.py --run <dir>.
"""

import os
import json
import argparse
import logging
from datetime import datetime

import numpy as np

GLOBAL_SCALARS = ['mu', 'sd_phi', 'lambda_phi', 'sd_delta', 'lambda_delta', 'sd_inter']
LOGIT_KEYS = ('lambda_phi', 'lambda_delta')
NUM_CHAINS = 4


def setup_logging(log_dir='logs'):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"bym2_combine_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler()])


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def thin_index(n_draws, n_keep):
    """Evenly spaced draws (spans all chains, which are stored chain-major)."""
    if n_keep >= n_draws:
        return np.arange(n_draws)
    return np.linspace(0, n_draws - 1, n_keep).round().astype(int)


def global_matrix(samples, idx, scalars):
    cols = []
    for k in scalars:
        x = np.asarray(samples[k], dtype=np.float64)[idx]
        cols.append(logit(x) if k in LOGIT_KEYS else x)
    cols.append(np.asarray(samples['delta'], dtype=np.float64)[idx])
    return np.column_stack(cols)


def wasserstein_barycenter(Xs, max_iter=100, tol=1e-7):
    """Free-support W2 barycenter of equally weighted empirical measures (same support size)."""
    import ot
    n = Xs[0].shape[0]
    point_w = [np.full(n, 1.0 / n) for _ in Xs]
    X_init = np.mean(np.stack([np.sort(X, axis=0) for X in Xs]), axis=0)  # coordinatewise quantile average
    return ot.lp.free_support_barycenter(Xs, point_w, X_init, b=np.full(n, 1.0 / n),
                                         weights=np.full(len(Xs), 1.0 / len(Xs)),
                                         numItermax=max_iter, stopThr=tol)


def shard_rhat(samples, keys):
    from numpyro.diagnostics import split_gelman_rubin
    out = {}
    for k in keys:
        x = np.asarray(samples[k])
        if x.shape[0] % NUM_CHAINS == 0:
            r = split_gelman_rubin(x.reshape(NUM_CHAINS, -1, *x.shape[1:]))
            out[k] = float(np.max(r))
    return out


def combine(manifest_path, n_support=2000):
    manifest = json.load(open(manifest_path))
    shards = sorted(manifest['shards'], key=lambda s: s['start_idx'])
    for a, b in zip(shards, shards[1:]):
        if a['end_idx'] != b['start_idx']:
            raise ValueError(f"Shards are not contiguous: {a['end_idx']} != {b['start_idx']}")
    M = len(shards)

    loaded = []
    for s in shards:
        smp = np.load(os.path.join(s['dir'], 'mcmc_samples.npy'), allow_pickle=True).item()
        loaded.append(smp)
        logging.info(f"Shard {s['shard_id']}: patients [{s['start_idx']}, {s['end_idx']}), "
                     f"{smp['mu'].shape[0]} draws")

    has_inter = all('eta' in smp for smp in loaded)
    scalars = [k for k in GLOBAL_SCALARS if k != 'sd_inter' or has_inter]
    n_keep = min(n_support, min(smp['mu'].shape[0] for smp in loaded))
    idxs = [thin_index(smp['mu'].shape[0], n_keep) for smp in loaded]

    Xs = [global_matrix(smp, idx, scalars) for smp, idx in zip(loaded, idxs)]
    logging.info(f"Wasserstein barycenter of {M} subposteriors: {n_keep} points in {Xs[0].shape[1]} dims")
    Xb = wasserstein_barycenter(Xs)

    combined = {}
    for j, k in enumerate(scalars):
        combined[k] = expit(Xb[:, j]) if k in LOGIT_KEYS else Xb[:, j]
    combined['delta'] = Xb[:, len(scalars):]

    combined['phi'] = np.concatenate([np.asarray(smp['phi'])[idx] for smp, idx in zip(loaded, idxs)], axis=1)
    combined['shard_of_patient'] = np.concatenate(
        [np.full(s['end_idx'] - s['start_idx'], m) for m, s in enumerate(shards)])
    if has_inter:
        combined['eta'] = np.concatenate([np.asarray(smp['eta'])[idx] for smp, idx in zip(loaded, idxs)], axis=1)
        combined['theta_shard'] = np.stack([np.asarray(smp['theta'])[idx] for smp, idx in zip(loaded, idxs)], axis=1)
        combined['sd_inter_shard'] = np.stack([np.asarray(smp['sd_inter'])[idx] for smp, idx in zip(loaded, idxs)], axis=1)
    combined = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in combined.items()}

    out_dir = os.path.dirname(os.path.abspath(manifest_path))
    np.save(os.path.join(out_dir, 'mcmc_samples.npy'), combined)
    info = {
        'num_shards': M,
        'draws': int(n_keep),
        'global_parameters': scalars + ['delta'],
        'logit_scale': list(LOGIT_KEYS),
        'shard_max_split_rhat': {s['shard_id']: shard_rhat(smp, scalars + ['delta'])
                                 for s, smp in zip(shards, loaded)},
    }
    with open(os.path.join(out_dir, 'combine_info.json'), 'w') as f:
        json.dump(info, f, indent=1)
    logging.info(f"Saved consensus posterior to {out_dir}/mcmc_samples.npy")
    for k in scalars:
        logging.info(f"  {k}: mean {combined[k].mean():.3f}, sd {combined[k].std():.3f}")
    return combined


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', required=True, help='manifest.json written by run_shards.py')
    ap.add_argument('--n_support', default=2000, type=int,
                    help='Draws per shard (and in the output) used for the barycenter.')
    args = ap.parse_args()
    setup_logging()
    combine(args.manifest, args.n_support)


if __name__ == '__main__':
    main()
