#!/usr/bin/env python
"""
Generate a completely synthetic polypharmacy dataset matching the exact format
and structure expected by the real-data pipeline (`run_drug_model.py`,
`paper_results.py`, and `regenerate_plots.py`).

Because the CHARTER/NNTC/HNRP cohorts are confidential and excluded from the
repository, this script produces a self-contained synthetic cohort (no patient
data) so reviewers and users can run the full Eq. (1)-(2) NUTS fit, the K=0 vs.
K=5 held-out comparison, all table summaries, and Figures S.4-S.6 end-to-end.

Usage
-----
    python generate_synthetic_demo_data.py --out_dir demo_data
    python run_drug_model.py --data_dir demo_data --mode full \
        --num_warmup 400 --pnum 400 --num_chains 2 --output_suffix demo
    python run_drug_model.py --data_dir demo_data --mode holdout \
        --num_warmup 300 --pnum 300 --num_chains 2 --out_dir Res/demo_holdout
    python regenerate_plots.py --data_dir demo_data \
        --run Res/bym2_drug_<timestamp>_demo --out_dir plots_demo
"""

import os
import argparse
import numpy as np
from scipy.spatial.distance import cdist


def _knn_payload(coords, k):
    """Build (distances, indices, full_distance_matrix, n_neighbors) with col 0 = self."""
    n = coords.shape[0]
    n_cols = min(k + 1, n)
    dist_mat = cdist(coords, coords, metric="euclidean").astype(np.float32)
    np.fill_diagonal(dist_mat, 0.0)
    indices = np.argsort(dist_mat, axis=1)[:, :n_cols].astype(np.int64)
    distances = np.take_along_axis(dist_mat, indices, axis=1).astype(np.float32)
    return {
        "distances": distances,
        "indices": indices,
        "full_distance_matrix": dist_mat,
        "n_neighbors": np.array(n_cols - 1, dtype=np.int64),
    }


def _smooth_field(coords, k, sd, rho_struct, rng):
    """Draw a smooth zero-mean field (structured + unstructured) on a k-NN graph."""
    n = coords.shape[0]
    dist_mat = cdist(coords, coords, metric="euclidean")
    idx = np.argsort(dist_mat, axis=1)[:, 1 : min(k + 1, n)]
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        W[i, idx[i]] = 1.0
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)
    L = np.diag(W.sum(axis=1)) - W
    # Mild ridge for proper sampling, then center and scale to unit variance
    Q = L + 0.15 * np.eye(n)
    cov = np.linalg.inv(Q)
    u = rng.multivariate_normal(np.zeros(n), cov)
    u = (u - u.mean()) / (u.std() + 1e-8)
    v = rng.normal(size=n)
    v = (v - v.mean()) / (v.std() + 1e-8)
    f = sd * (np.sqrt(rho_struct) * u + np.sqrt(1.0 - rho_struct) * v)
    return f - f.mean()


def _build_drug_matrix(C, D, multi_frac, rng):
    """
    Build binary drug-by-category matrix B (D x C) mirroring the RxRisk structure:
      - Every category c gets at least 2 uniquely indicated drugs (L_d = 1).
      - Roughly (1 - multi_frac) of drugs have L_d = 1; the rest have L_d in {2, 3}.
    """
    if D < 2 * C:
        raise ValueError(f"Need D >= 2*C so every category has >=2 unique drugs (got D={D}, C={C}).")
    n_multi = max(1, int(round(multi_frac * D)))
    n_single = D - n_multi
    if n_single < 2 * C:
        n_single = 2 * C
        n_multi = D - n_single

    B = np.zeros((D, C), dtype=np.float32)
    # Assign 2 unique drugs to each category first, then distribute remaining single-indication drugs
    d_cursor = 0
    for c in range(C):
        B[d_cursor, c] = 1.0
        B[d_cursor + 1, c] = 1.0
        d_cursor += 2
    rem_single = n_single - d_cursor
    if rem_single > 0:
        # Skewed category sizes (like RxRisk m_c ranging from small to large)
        weights = rng.gamma(shape=1.5, scale=1.0, size=C)
        weights /= weights.sum()
        extra_cats = rng.choice(C, size=rem_single, replace=True, p=weights)
        for c in extra_cats:
            B[d_cursor, c] = 1.0
            d_cursor += 1
    # Multi-indication drugs (L_d in {2, 3})
    for d in range(d_cursor, D):
        L_d = int(rng.choice([2, 3], p=[0.7, 0.3]))
        cats = rng.choice(C, size=L_d, replace=False)
        B[d, cats] = 1.0
    return B


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="demo_data", type=str,
                    help="Target directory for synthetic .npz files (default: demo_data).")
    ap.add_argument("--N", default=400, type=int, help="Number of synthetic patients.")
    ap.add_argument("--C", default=43, type=int, help="Number of synthetic condition categories.")
    ap.add_argument("--D", default=220, type=int, help="Number of synthetic drugs.")
    ap.add_argument("--k", default=10, type=int, help="Number of k-NN neighbors for G_I and G_F.")
    ap.add_argument("--K", default=5, type=int, help="Rank of synthetic interaction term.")
    ap.add_argument("--eps", default=0.001, type=float, help="Off-label background prescribing rate.")
    ap.add_argument("--multi_frac", default=0.05, type=float, help="Fraction of multi-indication drugs (L_d > 1).")
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow writing into an existing directory named 'Data'.")
    args = ap.parse_args()

    norm_out = os.path.normpath(args.out_dir)
    if norm_out == "Data" and os.path.exists("Data") and not args.overwrite:
        raise SystemExit(
            "Refusing to overwrite existing 'Data/' directory without --overwrite. "
            "Use --out_dir demo_data instead."
        )

    rng = np.random.default_rng(args.seed)
    N, C, D, K = args.N, args.C, args.D, args.K

    # 1. Patient & category latent coordinates and k-NN graphs
    patient_coords = rng.uniform(0.0, 1.0, size=(N, 2))
    cond_coords = rng.uniform(0.0, 1.0, size=(C, 2))

    # 2. Structured + unstructured BYM2 effects + double-centered rank-K interaction
    mu_true = -2.2
    phi_true = _smooth_field(patient_coords, k=args.k, sd=1.0, rho_struct=0.8, rng=rng)
    delta_true = _smooth_field(cond_coords, k=args.k, sd=1.1, rho_struct=0.6, rng=rng)

    eta_true = rng.normal(size=(N, K))
    eta_true -= eta_true.mean(axis=0, keepdims=True)
    # Build category loadings with a few strongly aligned pairs so Table 3 has clear signal
    zeta_true = rng.normal(size=(C, K))
    for a, b in [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]:
        if b < C:
            v = rng.normal(size=K)
            v = 1.8 * v / (np.linalg.norm(v) + 1e-8)
            zeta_true[a] = v + 0.15 * rng.normal(size=K)
            zeta_true[b] = v + 0.15 * rng.normal(size=K)
    zeta_true -= zeta_true.mean(axis=0, keepdims=True)
    sigma_eta_true = 1.4

    Lambda_true = (
        mu_true
        + phi_true[:, None]
        + delta_true[None, :]
        + (sigma_eta_true / np.sqrt(K)) * (eta_true @ zeta_true.T)
    )
    P_true = 1.0 / (1.0 + np.exp(-np.clip(Lambda_true, -30.0, 30.0)))
    A_true = rng.binomial(1, P_true).astype(np.float32)

    # 3. Drug-category matrix B and Equations (1)-(2) drug observations
    B = _build_drug_matrix(C, D, args.multi_frac, rng)
    m_c = B.sum(axis=0)
    B_norm = B / m_c[None, :]
    q_drug = args.eps + (1.0 - args.eps) * np.minimum(1.0, A_true @ B_norm.T)
    Y_drugs = rng.binomial(1, q_drug).astype(np.float32)

    cond_names = np.array([f"Category_{c + 1:02d}" for c in range(C)], dtype=object)
    drug_rxcuis = np.array([f"SYN_{d + 1:04d}" for d in range(D)], dtype=object)

    # 4. Save all files in the exact layout expected by the real-data pipeline
    cached_dir = os.path.join(args.out_dir, "cached")
    os.makedirs(cached_dir, exist_ok=True)

    np.savez_compressed(
        os.path.join(cached_dir, "visit1_drug_data.npz"),
        Y_drugs=Y_drugs,
        B=B,
        drug_rxcuis=drug_rxcuis,
        cond_names=cond_names,
    )
    np.savez_compressed(
        os.path.join(args.out_dir, "patient_knn_distances.npz"),
        **_knn_payload(patient_coords, args.k),
    )
    np.savez_compressed(
        os.path.join(args.out_dir, "condition_knn_distances.npz"),
        **_knn_payload(cond_coords, args.k),
    )
    np.savez_compressed(
        os.path.join(args.out_dir, "ground_truth.npz"),
        Lambda_true=Lambda_true.astype(np.float32),
        A_true=A_true,
        phi_true=phi_true.astype(np.float32),
        delta_true=delta_true.astype(np.float32),
        eta_true=eta_true.astype(np.float32),
        zeta_true=zeta_true.astype(np.float32),
        mu_true=np.array(mu_true, dtype=np.float32),
        sigma_eta_true=np.array(sigma_eta_true, dtype=np.float32),
    )

    L_d = B.sum(axis=1)
    print(f"Generated synthetic demo dataset in {args.out_dir}/")
    print(
        f"  N={N}, C={C}, D={D} (L_d=1: {int((L_d == 1).sum())}, L_d>1: {int((L_d > 1).sum())}; "
        f"m_c min={int(m_c.min())}, median={float(np.median(m_c)):.1f}, max={int(m_c.max())})"
    )
    print(
        f"  mean active conditions/patient={A_true.sum(axis=1).mean():.2f}, "
        f"mean dispensed drugs/patient={Y_drugs.sum(axis=1).mean():.2f}"
    )


if __name__ == "__main__":
    main()
