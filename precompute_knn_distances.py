#!/usr/bin/env python
"""
Precompute k-NN distance matrices for the patient graph G_I and condition graph G_F,
matching Section 6.1 and Supplement Section S.3 of the manuscript:

1. Randomized ATC substring kernel (Supplement S.3, Eq. (S.1)):
       kappa_ATC(a, b) = sum_{n=1}^{n_trial} I(a^(n) subseteq b^(n) or b^(n) subseteq a^(n))
   where a^(n) and b^(n) are uniformly sampled nonempty substrings of ATC codes a and b.

2. Patient distance (Section 6.1 & Supplement S.3):
       kappa_pat(D_i, D_j) = (1 / (|D_i| |D_j|)) sum_{d in D_i, d' in D_j} kappa_ATC(d, d')
       d_ATC(i, j)         = sqrt(kappa_pat(D_i, D_i) + kappa_pat(D_j, D_j) - 2 kappa_pat(D_i, D_j))
       d_{I,ij}            = d_ATC(D_i, D_j) * d(x_i, x_j)
   where d(x_i, x_j) is Euclidean distance on standardized baseline covariates (age, sex).

3. Condition distance (Section 6.1 & Supplement S.3):
   Same ATC substring-kernel distance d_{F,cd}, replacing patient drug sets D_i with
   each category's indication set M_c = {d : B_{dc} = 1}.

Saves Data/patient_knn_distances.npz and Data/condition_knn_distances.npz with
k + 1 columns (column 0 = self, columns 1..k = k nearest neighbors), matching
precompute.build_knn_graph().

Usage:
    python precompute_knn_distances.py --k 10 --n_trials 200 --seed 42
"""

import time
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

from drug_likelihood import load_visit1_drug_data


def _random_substrings(code: str, n_trials: int, rng: np.random.Generator):
    """Sample n_trials nonempty contiguous substrings uniformly from ATC code string."""
    L = len(code)
    starts = rng.integers(0, L, size=n_trials)
    ends = rng.integers(0, L, size=n_trials)
    lo = np.minimum(starts, ends)
    hi = np.maximum(starts, ends) + 1
    return [code[s:e] for s, e in zip(lo, hi)]


def compute_atc_substring_kernel(atc_codes, n_trials=200, seed=42):
    """
    Compute the U x U randomized substring kernel matrix kappa_ATC(a, b)
    (Supplement S.3, Eq. (S.1)) over U unique WHO ATC code strings.
    """
    rng = np.random.default_rng(seed)
    U = len(atc_codes)
    # Sample substrings once per ATC code per trial so kappa_ATC is symmetric and PSD-like
    sampled = [_random_substrings(code, n_trials, rng) for code in atc_codes]

    K = np.zeros((U, U), dtype=np.float64)
    for i in range(U):
        si = sampled[i]
        K[i, i] = float(n_trials)
        for j in range(i + 1, U):
            sj = sampled[j]
            matches = sum(1 for a, b in zip(si, sj) if (a in b) or (b in a))
            K[i, j] = float(matches)
            K[j, i] = float(matches)
    return K


def kernel_distance_from_memberships(W_norm, K_atc):
    """
    Given row-normalized membership matrix W_norm (M x U) and ATC kernel K_atc (U x U),
    compute set-averaged kernel K_set = W_norm @ K_atc @ W_norm.T and induced distance
        d(i, j) = sqrt(max(0, K_set[i, i] + K_set[j, j] - 2 K_set[i, j])).
    """
    K_set = (W_norm @ K_atc) @ W_norm.T
    diag = np.diag(K_set)
    sq_dist = np.maximum(0.0, diag[:, None] + diag[None, :] - 2.0 * K_set)
    d = np.sqrt(sq_dist)
    np.fill_diagonal(d, 0.0)
    return d


def load_rxcui_to_atcs(drug_condition_file="Data/drug_condition_atc_table.csv"):
    """Map each rxcui (str) to its list of distinct WHO ATC code strings (ATC-1..ATC-20)."""
    df = pd.read_csv(drug_condition_file)
    atc_cols = [f"ATC-{i}" for i in range(1, 21) if f"ATC-{i}" in df.columns]
    rxcui_to_atcs = {}
    for _, row in df.iterrows():
        rc = str(int(row["rxcui"]))
        codes = []
        for col in atc_cols:
            val = row[col]
            if pd.notna(val):
                s = str(val).strip()
                if s:
                    codes.append(s)
        if codes:
            rxcui_to_atcs[rc] = sorted(set(codes))
    return rxcui_to_atcs


def load_visit1_baseline_covariates(main_file="Data/data_table.csv"):
    """Load Visit-1 baseline covariates (age, gender_Female) aligned to ascending person_id."""
    df_main = pd.read_csv(main_file)
    cov_cols = list(df_main.columns[2:4])
    first_visits = (
        df_main.sort_values(["person_id", "viscount"])
        .groupby("person_id", sort=True)
        .first()
    )
    X = first_visits[cov_cols].to_numpy(dtype=np.float64)
    # Standardize columns so Euclidean distance weights covariates comparably
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    X_std = (X - X.mean(axis=0)) / sd
    return X_std, cov_cols


def compute_knn(distance_matrix, k=10):
    """Return (distances, indices) of shape (M, k + 1) with column 0 = self."""
    n_neighbors = min(k + 1, distance_matrix.shape[0])
    nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric="precomputed", algorithm="auto")
    nbrs.fit(distance_matrix)
    return nbrs.kneighbors(distance_matrix)


def precompute_knn_matrices(k=10, n_trials=200, seed=42):
    print("Loading Visit-1 drug matrix Y_drugs (N x D) and B (D x C)...")
    Y_drugs, B, drug_rxcuis, cond_names = load_visit1_drug_data()
    N, D = Y_drugs.shape
    C = B.shape[1]

    print("Loading WHO ATC codes and baseline covariates...")
    rxcui_to_atcs = load_rxcui_to_atcs()
    all_atcs = sorted({code for rc in drug_rxcuis for code in rxcui_to_atcs.get(rc, [])})
    atc_to_idx = {code: idx for idx, code in enumerate(all_atcs)}
    U = len(all_atcs)
    print(f"N={N} patients, C={C} categories, D={D} drugs, U={U} unique WHO ATC codes")

    # Drug-to-ATC binary incidence matrix M_da (D x U)
    M_da = np.zeros((D, U), dtype=np.float64)
    for d_idx, rc in enumerate(drug_rxcuis):
        for code in rxcui_to_atcs.get(rc, []):
            M_da[d_idx, atc_to_idx[code]] = 1.0

    print(f"Computing {U} x {U} randomized ATC substring kernel (n_trials={n_trials})...")
    K_atc = compute_atc_substring_kernel(all_atcs, n_trials=n_trials, seed=seed)

    # 1. Condition graph G_F: replace D_i with indication sets M_c = {d : B_dc = 1}
    print("Computing condition distance matrix d_F...")
    C_atc = (B.T @ M_da > 0).astype(np.float64)  # (C, U)
    C_norm = C_atc / np.maximum(C_atc.sum(axis=1, keepdims=True), 1.0)
    condition_distance_matrix = kernel_distance_from_memberships(C_norm, K_atc)

    # 2. Patient graph G_I: d_{I,ij} = d_ATC(D_i, D_j) * d(x_i, x_j)
    print("Computing patient ATC distance matrix d_ATC...")
    P_atc = ((Y_drugs @ M_da) > 0).astype(np.float64)  # (N, U)
    P_norm = P_atc / np.maximum(P_atc.sum(axis=1, keepdims=True), 1.0)
    d_atc = kernel_distance_from_memberships(P_norm, K_atc)

    print("Computing baseline covariate Euclidean distance matrix d(x_i, x_j)...")
    X_std, cov_cols = load_visit1_baseline_covariates()
    assert X_std.shape[0] == N, f"Covariate rows ({X_std.shape[0]}) != N ({N})"
    print(f"Baseline covariates: {cov_cols}")
    d_cov = cdist(X_std, X_std, metric="euclidean")

    # Small floor (1e-6) breaks ties cleanly when d_cov == 0 or d_atc == 0 while
    # preserving d_{I,ij} = d_ATC(D_i, D_j) * d(x_i, x_j) whenever both are positive.
    eps_tie = 1e-6
    patient_distance_matrix = (d_atc + eps_tie) * (d_cov + eps_tie)
    np.fill_diagonal(patient_distance_matrix, 0.0)

    print(f"Computing k={k} nearest neighbors (storing k+1={k+1} with self at col 0)...")
    condition_distances, condition_indices = compute_knn(condition_distance_matrix, k=k)
    patient_distances, patient_indices = compute_knn(patient_distance_matrix, k=k)

    return {
        "condition_distances": condition_distances,
        "condition_indices": condition_indices,
        "patient_distances": patient_distances,
        "patient_indices": patient_indices,
        "condition_distance_matrix": condition_distance_matrix,
        "patient_distance_matrix": patient_distance_matrix,
        "n_neighbors_conditions": condition_indices.shape[1],
        "n_neighbors_patients": patient_indices.shape[1],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", default=10, type=int, help="Number of non-self neighbors per node.")
    ap.add_argument("--n_trials", default=200, type=int, help="Substring trials for kappa_ATC.")
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    t0 = time.time()
    results = precompute_knn_matrices(k=args.k, n_trials=args.n_trials, seed=args.seed)

    np.savez_compressed(
        "Data/condition_knn_distances.npz",
        distances=results["condition_distances"],
        indices=results["condition_indices"],
        full_distance_matrix=results["condition_distance_matrix"],
        n_neighbors=results["n_neighbors_conditions"],
    )
    np.savez_compressed(
        "Data/patient_knn_distances.npz",
        distances=results["patient_distances"],
        indices=results["patient_indices"],
        full_distance_matrix=results["patient_distance_matrix"],
        n_neighbors=results["n_neighbors_patients"],
    )

    print(f"Condition KNN shape: {results['condition_indices'].shape}")
    print(f"Patient KNN shape:   {results['patient_indices'].shape}")
    print(f"Done in {time.time() - t0:.2f}s. Saved Data/condition_knn_distances.npz and Data/patient_knn_distances.npz.")
