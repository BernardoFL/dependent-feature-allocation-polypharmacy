#!/usr/bin/env python
"""
Sharded (consensus Monte Carlo) alternative to the default unsharded BYM2 fit.

Splits the patients into M contiguous shards, fits run_model.py --prior bym2
on each with the global prior raised to 1/M, and then (unless --no_combine)
calls combine_shard_results.py to form the consensus posterior
(Supplement, Section S.6).

Shards are contiguous blocks of the presorted patient order
(Data/patient_order.npy), so similar patients share a shard and each shard's
induced subgraph of G_I keeps most of its edges; precompute.py rescales every
induced subgraph separately.

    python run_shards.py --shard_size 500          # 13 shards: 12 x 500 + 491
    python run_shards.py --shard_size 500 --jobs 2 # two shards at a time

Output: Res/bym2_sharded_<timestamp>/{manifest.json, shard_00/, shard_01/, ...,
mcmc_samples.npy (combined)}.
"""

import os
import sys
import json
import argparse
import logging
import subprocess
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor


def setup_logging(log_dir='logs'):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"bym2_shards_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
    return log_file


def shard_bounds(n_patients, shard_size):
    starts = range(0, n_patients, shard_size)
    return [(s, min(s + shard_size, n_patients)) for s in starts]


def run_one(shard_id, start, end, num_shards, out_dir, args):
    shard_dir = os.path.join(out_dir, f'shard_{shard_id:02d}')
    cmd = [sys.executable, 'run_model.py', '--model', 'bym', '--prior', 'bym2',
           '--start_idx', str(start), '--end_idx', str(end),
           '--shard_id', str(shard_id), '--num_shards', str(num_shards),
           '--results_dir', shard_dir,
           '--pnum', str(args.pnum), '--num_warmup', str(args.num_warmup),
           '--sampler', args.sampler, '--max_tree_depth', str(args.max_tree_depth),
           '--interaction_k', str(args.interaction_k)]
    logging.info(f"Shard {shard_id}: patients [{start}, {end}) -> {shard_dir}")
    subprocess.run(cmd, check=True)
    return shard_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shard_size', default=500, type=int, help='Patients per shard (last shard takes the rest).')
    ap.add_argument('--n_patients', default=None, type=int,
                    help='Use only the first n patients (for quick tests); default all.')
    ap.add_argument('--pnum', default=5000, type=int, help='Post-warmup draws per chain.')
    ap.add_argument('--num_warmup', default=10000, type=int)
    ap.add_argument('--sampler', default='nuts', choices=['nuts', 'hmc'])
    ap.add_argument('--max_tree_depth', default=8, type=int)
    ap.add_argument('--interaction_k', default=5, type=int)
    ap.add_argument('--jobs', default=1, type=int,
                    help='Shards fitted concurrently; each already runs 4 chains in parallel.')
    ap.add_argument('--out_dir', default=None)
    ap.add_argument('--no_combine', action='store_true', help='Only fit the shards.')
    args = ap.parse_args()

    setup_logging()
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    from dataloader import load_data
    A, _, _ = load_data()
    n_total = A.shape[0]
    n = min(args.n_patients or n_total, n_total)

    bounds = shard_bounds(n, args.shard_size)
    M = len(bounds)
    out_dir = args.out_dir or f"Res/bym2_sharded_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(out_dir, exist_ok=True)
    logging.info(f"{n} patients in {M} shards of up to {args.shard_size}; output {out_dir}")

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, m, s, e, M, out_dir, args) for m, (s, e) in enumerate(bounds)]
        shard_dirs = [f.result() for f in futures]

    manifest = {'n_patients': n, 'num_shards': M, 'shard_size': args.shard_size,
                'shards': [{'shard_id': m, 'start_idx': s, 'end_idx': e, 'dir': d}
                           for m, ((s, e), d) in enumerate(zip(bounds, shard_dirs))],
                'args': vars(args)}
    manifest_path = os.path.join(out_dir, 'manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=1)
    logging.info(f"Wrote {manifest_path}")

    if not args.no_combine:
        subprocess.run([sys.executable, 'combine_shard_results.py', '--manifest', manifest_path], check=True)


if __name__ == '__main__':
    main()
