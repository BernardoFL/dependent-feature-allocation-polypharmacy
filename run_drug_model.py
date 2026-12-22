#!/usr/bin/env python
"""
Full-data NUTS inference and held-out K=0 vs K=5 comparison under the exact
drug-level observational likelihood (main text, Equations (1)-(2), eps=0.001).

Sets XLA host device count BEFORE importing JAX so all chains run in parallel
on multi-core CPUs automatically.

Usage
-----
1. Full-data fit (K=5, N=6,491, C=43, D=435) + all paper tables & C5 diagnostics:
       python run_drug_model.py --mode full --num_warmup 2000 --pnum 2500

   Continue/warm-start from a previous drug-likelihood run if any R-hat > 1.05:
       python run_drug_model.py --mode full --init_from Res/bym2_drug_<ts> \
           --num_warmup 1000 --pnum 3000

2. Held-out predictive comparison of K=0 vs K=5 on a shared 15% patient-drug mask:
       python run_drug_model.py --mode holdout --holdout_frac 0.15 \
           --num_warmup 1500 --pnum 1000

3. Fast smoke test:
       python run_drug_model.py --mode full --num_warmup 50 --pnum 50 --num_chains 2
"""

import os
import sys
import argparse


def _parse_num_chains_early():
    """Read --num_chains before importing jax/numpyro so parallel CPU chains work."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--num_chains", default=4, type=int)
    known, _ = p.parse_known_args(sys.argv[1:])
    return known.num_chains


_EARLY_CHAINS = _parse_num_chains_early()
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    prev = os.environ.get("XLA_FLAGS", "").strip()
    flag = f"--xla_force_host_platform_device_count={_EARLY_CHAINS}"
    os.environ["XLA_FLAGS"] = f"{prev} {flag}".strip()
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import time
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import jax.numpy as jnp
from jax import random
import numpyro
from numpyro.infer import MCMC, NUTS, init_to_uniform
from numpyro.diagnostics import split_gelman_rubin
from sklearn.metrics import roc_auc_score

import precompute
from bym2_model import GraphData
from drug_likelihood import (
    load_visit1_drug_data,
    prepare_sufficient_stats,
    verify_exact_likelihood_equivalence,
    bym2_drug_model,
    posterior_mean_drug_probs,
)
from knn_utils import load_patient_knn, load_condition_knn
from paper_results import (
    pseudo_truth,
    confusion_table,
    example_patients,
    PAPER_PATIENTS,
    SCALE_PARAMS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("run_drug_model")

REAL_SITES = ["mu", "v_phi", "u_phi", "v_delta", "u_delta"]
POS_SITES = ["sd_phi", "sd_delta"]
UNIT_SITES = ["lambda_phi", "lambda_delta"]
INTER_REAL_SITES = ["eta_raw", "theta_raw"]
INTER_POS_SITES = ["sd_inter"]


def build_graphs(N, C, data_dir="Data"):
    patient_knn = load_patient_knn(lazy_load=True, data_dir=data_dir)
    W_I = precompute.induce_subgraph(
        precompute.build_knn_graph(patient_knn["indices"], k=10), np.arange(0, N)
    )
    condition_knn = load_condition_knn(lazy_load=True, data_dir=data_dir)
    W_F = precompute.build_knn_graph(condition_knn["indices"], n=C, k=10)
    bym2_cache = os.path.join(data_dir, "cached", "bym2")
    graph_I = GraphData.from_precomputed(
        precompute.precompute_bym2_graph(W_I, name="patient_graph", cache_dir=bym2_cache)
    )
    graph_F = GraphData.from_precomputed(
        precompute.precompute_bym2_graph(W_F, name="condition_graph", cache_dir=bym2_cache)
    )
    return graph_I, graph_F


def build_warmstart_init(prev_run_dir, num_chains, K):
    samples = np.load(os.path.join(prev_run_dir, "mcmc_samples.npy"), allow_pickle=True).item()
    n_per = samples["mu"].shape[0] // num_chains
    eps = 1e-6

    def last_per_chain(name):
        arr = np.asarray(samples[name])
        return np.stack([arr[c * n_per : (c + 1) * n_per][-1] for c in range(num_chains)])

    init = {}
    for k in REAL_SITES:
        init[k] = last_per_chain(k)
    for k in POS_SITES:
        init[k] = np.log(np.clip(last_per_chain(k), eps, None))
    for k in UNIT_SITES:
        x = np.clip(last_per_chain(k), eps, 1.0 - eps)
        init[k] = np.log(x / (1.0 - x))
    if K > 0:
        for k in INTER_REAL_SITES:
            init[k] = last_per_chain(k)
        for k in INTER_POS_SITES:
            init[k] = np.log(np.clip(last_per_chain(k), eps, None))
    return {k: jnp.asarray(v) for k, v in init.items()}


def run_nuts(graph_I, graph_F, stats, args, K, seed, init_params=None):
    model = lambda: bym2_drug_model(graph_I, graph_F, stats, eps=args.eps, K=K)
    kernel = NUTS(
        model,
        max_tree_depth=args.max_tree_depth,
        target_accept_prob=args.target_accept_prob,
        init_strategy=init_to_uniform(radius=0.5),
    )
    mcmc = MCMC(
        kernel,
        num_warmup=args.num_warmup,
        num_samples=args.pnum,
        num_chains=args.num_chains,
        thinning=args.thinning,
        progress_bar=True,
        jit_model_args=True,
        chain_method="parallel",
    )
    t0 = time.time()
    if init_params is not None:
        mcmc.run(random.PRNGKey(seed), init_params=init_params)
    else:
        mcmc.run(random.PRNGKey(seed))
    runtime_sec = time.time() - t0
    extra = mcmc.get_extra_fields()
    n_div = int(np.sum(np.asarray(extra.get("diverging", np.array([0])))))
    samples = {k: np.array(v) for k, v in mcmc.get_samples().items()}
    return samples, runtime_sec, n_div


def compute_table2(samples, num_chains):
    rows = []
    for key, label in SCALE_PARAMS:
        if key not in samples:
            continue
        x = np.asarray(samples[key], dtype=np.float64)
        rhat = float(split_gelman_rubin(x.reshape(num_chains, -1)))
        rows.append(
            {
                "parameter": label,
                "posterior mean": float(x.mean()),
                "posterior sd": float(x.std()),
                "split R-hat": rhat,
            }
        )
    return pd.DataFrame(rows)


def compute_c5_diagnostics(samples, cond_names, num_chains, K=5, n_patient_sub=300, max_draws=1040, seed=123):
    """Compute Table 3 (with 95% CrIs), Table S.2, and Table S.3 (posterior vs prior + 4-chain corr)."""
    theta = np.asarray(samples["theta"], dtype=np.float64)  # (S, C, K)
    eta = np.asarray(samples["eta"], dtype=np.float64)      # (S, N, K)
    sd_inter = np.asarray(samples["sd_inter"], dtype=np.float64)
    S_full, C, _ = theta.shape
    N = eta.shape[1]

    # Thin evenly per chain so diagnostics run in seconds while spanning all chains identically
    n_per = S_full // num_chains
    keep_per = min(n_per, max(1, max_draws // num_chains))
    idx_per = np.linspace(0, n_per - 1, keep_per).round().astype(int)
    idx = np.concatenate([c * n_per + idx_per for c in range(num_chains)])
    th = theta[idx]
    et = eta[idx]
    sdi = sd_inter[idx]
    S = len(idx)

    def chain_corr(arr_by_chain):
        # arr_by_chain: (num_chains, M)
        corrs = []
        for a in range(num_chains):
            for b in range(a + 1, num_chains):
                corrs.append(float(np.corrcoef(arr_by_chain[a], arr_by_chain[b])[0, 1]))
        return float(np.mean(corrs)), float(np.min(corrs))

    # 1. Condition norms ||zeta_c||
    z_norms = np.linalg.norm(th, axis=2)  # (S, C)
    z_norm_mean = z_norms.mean(axis=0)
    z_norm_sd = z_norms.std(axis=0)
    z_norm_ch = z_norms.reshape(num_chains, keep_per, C).mean(axis=1)
    z_norm_cc_mean, _ = chain_corr(z_norm_ch)

    # 2. Condition pairwise cosines cos(zeta_c, zeta_c')
    th_unit = th / np.maximum(z_norms[:, :, None], 1e-12)
    iu, ju = np.triu_indices(C, k=1)
    cos_mat = np.einsum("sck,sdk->scd", th_unit, th_unit)  # (S, C, C)
    cos_pairs = cos_mat[:, iu, ju]  # (S, 903)
    cos_mean = cos_pairs.mean(axis=0)
    cos_sd = cos_pairs.std(axis=0)
    cos_lo = np.quantile(cos_pairs, 0.025, axis=0)
    cos_hi = np.quantile(cos_pairs, 0.975, axis=0)
    cos_ch = cos_pairs.reshape(num_chains, keep_per, -1).mean(axis=1)
    cos_cc_mean, _ = chain_corr(cos_ch)
    n_cri_excl0 = int(np.sum((cos_lo > 0) | (cos_hi < 0)))
    within_draw_gt09 = float((np.abs(cos_pairs) > 0.9).sum(axis=1).mean())

    order = np.argsort(-np.abs(cos_mean))
    table3_rows = []
    for p in order[:10]:
        table3_rows.append(
            {
                "Category A": cond_names[iu[p]],
                "Category B": cond_names[ju[p]],
                "mean_cos": float(cos_mean[p]),
                "sd_cos": float(cos_sd[p]),
                "cri_lo": float(cos_lo[p]),
                "cri_hi": float(cos_hi[p]),
            }
        )
    table3 = pd.DataFrame(table3_rows)

    # 3. Patient norms ||eta_i||
    e_norms = np.linalg.norm(et, axis=2)  # (S, N)
    e_norm_mean = e_norms.mean(axis=0)
    e_norm_sd = e_norms.std(axis=0)
    e_norm_ch = e_norms.reshape(num_chains, keep_per, N).mean(axis=1)
    e_norm_cc_mean, _ = chain_corr(e_norm_ch)

    # 4. Patient pairwise cosines on random subset (Table S.2 + Table S.3)
    rng = np.random.default_rng(seed)
    sub_pts = np.sort(rng.choice(N, size=min(n_patient_sub, N), replace=False))
    et_sub = et[:, sub_pts, :]
    et_unit = et_sub / np.maximum(np.linalg.norm(et_sub, axis=2, keepdims=True), 1e-12)
    piu, pju = np.triu_indices(len(sub_pts), k=1)
    pcos_sum = np.zeros(len(piu), dtype=np.float64)
    pcos_sq = np.zeros(len(piu), dtype=np.float64)
    pcos_ch = np.zeros((num_chains, len(piu)), dtype=np.float64)
    for s in range(S):
        c_s = (et_unit[s] @ et_unit[s].T)[piu, pju]
        pcos_sum += c_s
        pcos_sq += c_s * c_s
        pcos_ch[s // keep_per] += c_s
    pcos_mean = pcos_sum / S
    pcos_sd = np.sqrt(np.maximum(0.0, pcos_sq / S - pcos_mean ** 2))
    pcos_ch /= keep_per
    pcos_cc_mean, _ = chain_corr(pcos_ch)

    # 5. Interaction surface Lambda^int_ic on subset
    lam_int = (sdi[:, None, None] / np.sqrt(K)) * np.einsum("sik,sck->sic", et_sub, th)
    lint_mean = lam_int.mean(axis=0)
    lint_sd = lam_int.std(axis=0)
    lint_ch = lam_int.reshape(num_chains, keep_per, -1).mean(axis=1)
    lint_cc_mean, _ = chain_corr(lint_ch)

    summary = {
        "zeta_norm": {
            "mean": float(z_norm_mean.mean()),
            "between_sd": float(z_norm_mean.std(ddof=1)),
            "min": float(z_norm_mean.min()),
            "max": float(z_norm_mean.max()),
            "within_sd": float(z_norm_sd.mean()),
            "chain_corr": z_norm_cc_mean,
        },
        "zeta_cos": {
            "between_sd": float(cos_mean.std(ddof=1)),
            "within_sd": float(cos_sd.mean()),
            "n_cri_excl0": n_cri_excl0,
            "pct_cri_excl0": float(100.0 * n_cri_excl0 / len(cos_mean)),
            "within_draw_gt09_mean": within_draw_gt09,
            "chain_corr": cos_cc_mean,
        },
        "eta_norm": {
            "mean": float(e_norm_mean.mean()),
            "between_sd": float(e_norm_mean.std(ddof=1)),
            "min": float(e_norm_mean.min()),
            "max": float(e_norm_mean.max()),
            "within_sd": float(e_norm_sd.mean()),
            "chain_corr": e_norm_cc_mean,
        },
        "eta_cos": {
            "mean": float(pcos_mean.mean()),
            "between_sd": float(pcos_mean.std(ddof=1)),
            "frac_gt09": float(np.mean(np.abs(pcos_mean) > 0.9)),
            "within_sd": float(pcos_sd.mean()),
            "chain_corr": pcos_cc_mean,
        },
        "lambda_int": {
            "between_sd": float(lint_mean.std(ddof=1)),
            "min": float(lint_mean.min()),
            "max": float(lint_mean.max()),
            "within_sd": float(lint_sd.mean()),
            "chain_corr": lint_cc_mean,
        },
    }
    return table3, summary


def eval_binary_metrics(y_true, p_pred, mask):
    y = y_true[mask].astype(np.float64)
    p = np.clip(p_pred[mask].astype(np.float64), 1e-9, 1.0 - 1e-9)
    return {
        "n_entries": int(mask.sum()),
        "logloss": float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))),
        "brier": float(np.mean((y - p) ** 2)),
        "auc": float(roc_auc_score(y, p)),
    }


def run_full_mode(args, Y_drugs, B, cond_names, graph_I, graph_F):
    stats = prepare_sufficient_stats(Y_drugs, B)
    init_params = (
        build_warmstart_init(args.init_from, args.num_chains, args.interaction_k)
        if args.init_from
        else None
    )
    log.info(
        f"Running FULL Eq. (1)-(2) NUTS fit: N={Y_drugs.shape[0]}, C={B.shape[1]}, "
        f"D={B.shape[0]}, K={args.interaction_k}, eps={args.eps}, "
        f"chains={args.num_chains}, warmup={args.num_warmup}, samples={args.pnum}"
    )
    samples, runtime_sec, n_div = run_nuts(
        graph_I, graph_F, stats, args, K=args.interaction_k, seed=args.seed, init_params=init_params
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or f"Res/bym2_drug_{ts}_{args.output_suffix}"
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "mcmc_samples.npy"), samples)

    table2 = compute_table2(samples, args.num_chains)
    P_cond, P_drug = posterior_mean_drug_probs(samples, B, eps=args.eps, K=args.interaction_k)
    np.save(os.path.join(out_dir, "P_mean.npy"), P_cond)
    np.save(os.path.join(out_dir, "P_drug_mean.npy"), P_drug)

    Ao, ao_names = pseudo_truth(data_dir=args.data_dir)
    assert ao_names == cond_names
    table1 = confusion_table(P_cond, Ao)
    random_tab, n_elig = example_patients(P_cond, Ao, cond_names)
    has_paper_pts = max(PAPER_PATIENTS) < P_cond.shape[0]
    paper_tab = (
        example_patients(P_cond, Ao, cond_names, patients=PAPER_PATIENTS)[0]
        if has_paper_pts
        else None
    )

    table1.to_csv(os.path.join(out_dir, "table1_confusion.csv"))
    table2.to_csv(os.path.join(out_dir, "table2_scale_params.csv"), index=False)
    random_tab.to_csv(os.path.join(out_dir, "tableS1_random_patients.csv"), index=False)
    if paper_tab is not None:
        paper_tab.to_csv(os.path.join(out_dir, "tableS1_paper_patients.csv"), index=False)

    print(f"\n=== FULL Eq. (1)-(2) FIT COMPLETE ({runtime_sec:.1f}s, divergences={n_div}) ===")
    print("\nTable 2: Scale and mixing parameters")
    print(table2.to_string(index=False, float_format="%.3f"))
    print("\nTable 1: Confusion matrix vs pseudo-truth A^o")
    print(table1.to_string(float_format="%.3f"))
    print(f"\nTable S.1 ({n_elig} patients with >=1 imputed category):")
    if paper_tab is not None:
        print("  Paper patients:")
        print(paper_tab.to_string(index=False))
    print("  Random patients (seed 0):")
    print(random_tab.to_string(index=False))

    c5_summary = None
    if args.interaction_k > 0:
        table3, c5_summary = compute_c5_diagnostics(
            samples, cond_names, args.num_chains, K=args.interaction_k
        )
        table3.to_csv(os.path.join(out_dir, "table3_top_pairs.csv"), index=False)
        with open(os.path.join(out_dir, "c5_diagnostics.json"), "w") as f:
            json.dump(c5_summary, f, indent=2)
        print("\nTable 3 (top 10 pairs, per-draw cosine with 95% CrI):")
        print(table3.to_string(index=False, float_format="%.3f"))
        print("\nC5 Posterior-vs-Prior & Table S.2 Summary:")
        print(json.dumps(c5_summary, indent=2))

    run_info = {
        "mode": "full",
        "N": int(Y_drugs.shape[0]),
        "C": int(B.shape[1]),
        "D": int(B.shape[0]),
        "K": args.interaction_k,
        "eps": args.eps,
        "num_chains": args.num_chains,
        "num_warmup": args.num_warmup,
        "num_samples": args.pnum,
        "thinning": args.thinning,
        "max_tree_depth": args.max_tree_depth,
        "target_accept_prob": args.target_accept_prob,
        "init_from": args.init_from,
        "runtime_sec": round(runtime_sec, 1),
        "n_divergences": n_div,
    }
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)
    log.info(f"Saved all outputs to {out_dir}")


def run_holdout_mode(args, Y_drugs, B, graph_I, graph_F):
    N, D = Y_drugs.shape
    rng = np.random.default_rng(args.seed)
    obs_mask = rng.random((N, D)) >= args.holdout_frac
    held_mask = ~obs_mask
    stats = prepare_sufficient_stats(Y_drugs, B, obs_mask=obs_mask)

    out_dir = args.out_dir or f"Res/bym2_drug_k0_vs_k5_holdout"
    os.makedirs(out_dir, exist_ok=True)
    log.info(
        f"Running HOLDOUT K=0 vs K=5 under Eq. (1)-(2): holdout_frac={args.holdout_frac} "
        f"({int(held_mask.sum())} held-out patient-drug entries)"
    )

    results = {"config": vars(args), "models": {}}
    for K in (0, 5):
        log.info(f"--- Fitting K={K} ---")
        samples, runtime_sec, n_div = run_nuts(
            graph_I, graph_F, stats, args, K=K, seed=args.seed + K
        )
        t2 = compute_table2(samples, args.num_chains)
        P_cond, P_drug = posterior_mean_drug_probs(samples, B, eps=args.eps, K=K)
        metrics = eval_binary_metrics(Y_drugs, P_drug, held_mask)
        results["models"][f"K={K}"] = {
            "runtime_sec": round(runtime_sec, 1),
            "n_divergences": n_div,
            "max_rhat": float(t2["split R-hat"].max()),
            "rhats": dict(zip(t2["parameter"], t2["split R-hat"])),
            "heldout_drugs": metrics,
        }
        np.save(os.path.join(out_dir, f"P_cond_K{K}.npy"), P_cond)
        np.save(os.path.join(out_dir, f"P_drug_K{K}.npy"), P_drug)
        if args.save_holdout_samples:
            np.save(os.path.join(out_dir, f"mcmc_samples_K{K}.npy"), samples)
        del samples

        log.info(
            f"K={K}: {runtime_sec:.1f}s | div={n_div} | max_rhat={results['models'][f'K={K}']['max_rhat']:.3f} | "
            f"held-out drug logloss={metrics['logloss']:.5f}, Brier={metrics['brier']:.5f}, AUC={metrics['auc']:.4f}"
        )

    with open(os.path.join(out_dir, "holdout_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== HELD-OUT PRESCRIPTION PREDICTION: K=0 vs K=5 (Eq. 1-2) ===")
    for label in ("K=0", "K=5"):
        r = results["models"][label]
        m = r["heldout_drugs"]
        print(
            f"  {label}: log-loss={m['logloss']:.5f}, Brier={m['brier']:.5f}, "
            f"AUC={m['auc']:.4f}, max_rhat={r['max_rhat']:.3f}, div={r['n_divergences']}"
        )
    log.info(f"Saved holdout summary to {out_dir}/holdout_summary.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="full", choices=["full", "holdout"])
    ap.add_argument("--eps", default=0.001, type=float)
    ap.add_argument("--interaction_k", default=5, type=int)
    ap.add_argument("--num_chains", default=4, type=int)
    ap.add_argument("--num_warmup", default=2000, type=int)
    ap.add_argument("--pnum", default=2500, type=int)
    ap.add_argument("--thinning", default=1, type=int)
    ap.add_argument("--max_tree_depth", default=8, type=int)
    ap.add_argument("--target_accept_prob", default=0.85, type=float)
    ap.add_argument("--holdout_frac", default=0.15, type=float)
    ap.add_argument("--init_from", default=None, type=str,
                    help="Previous run directory with mcmc_samples.npy for per-chain warm start.")
    ap.add_argument("--out_dir", default=None, type=str)
    ap.add_argument("--output_suffix", default="eq2", type=str)
    ap.add_argument("--save_holdout_samples", action="store_true")
    ap.add_argument("--data_dir", default="Data", type=str,
                    help="Data directory with cached/visit1_drug_data.npz and k-NN files (default: Data).")
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    numpyro.set_host_device_count(args.num_chains)
    cache_path = os.path.join(args.data_dir, "cached", "visit1_drug_data.npz")
    Y_drugs, B, _, cond_names = load_visit1_drug_data(cache_path=cache_path)
    verify_exact_likelihood_equivalence(Y_drugs, B, eps=args.eps)
    graph_I, graph_F = build_graphs(Y_drugs.shape[0], B.shape[1], data_dir=args.data_dir)

    if args.mode == "full":
        run_full_mode(args, Y_drugs, B, cond_names, graph_I, graph_F)
    else:
        run_holdout_mode(args, Y_drugs, B, graph_I, graph_F)


if __name__ == "__main__":
    main()
