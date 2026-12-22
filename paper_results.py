"""
Paper summary tables computed from a completed full-data BYM2 NUTS fit:

  - Table 1  (main): confusion matrix of predicted A_ic vs the pseudo-truth A^o
  - Table 2  (main): posterior means and split-R-hat of the scale/mixing params
  - Table S.1 (supp): example patients with imputed RxRisk categories

Pseudo-truth A^o at the first visit (Section 6.2), defined directly from the
deduplicated binary drug-category matrix B (D x C):
  A^o_ic = 1   if patient i takes a drug with L_d = 1 indicated solely for c
  A^o_ic = 0   if patient i takes no drug indicated for c
  A^o_ic = NA  otherwise (takes only multi-indication L_d > 1 drug(s) for c)

Usage:
    python paper_results.py --run Res/bym2_drug_<timestamp>_eq2_final
"""

import os
import argparse
import numpy as np
import pandas as pd

PAPER_PATIENTS = [5732, 6426, 6477]
NUM_CHAINS = 4
K = 5
THRESHOLD = 0.5

SCALE_PARAMS = [
    ("mu", "mu"),
    ("sd_phi", "tau_phi^{-1/2}"),
    ("sd_delta", "tau_delta^{-1/2}"),
    ("sd_inter", "sigma_eta"),
    ("lambda_phi", "lambda_phi"),
    ("lambda_delta", "lambda_delta"),
]


def load_samples(run_dir):
    return np.load(os.path.join(run_dir, "mcmc_samples.npy"), allow_pickle=True).item()


def posterior_mean_prob(samples, chunk=200):
    """E[sigmoid(Lambda_ic) | D], reconstructed per draw from (mu, phi, delta, eta, theta)."""
    mu, phi, delta = samples["mu"], samples["phi"], samples["delta"]
    eta = samples.get("eta")
    S, I = phi.shape
    C = delta.shape[1]
    total = np.zeros((I, C), dtype=np.float64)
    for s0 in range(0, S, chunk):
        s1 = min(S, s0 + chunk)
        lam = (mu[s0:s1, None, None] + phi[s0:s1, :, None] + delta[s0:s1, None, :]).astype(np.float64)
        if eta is not None:
            lam += (samples["sd_inter"][s0:s1, None, None] / np.sqrt(K)) * np.einsum(
                "sik,sck->sic", eta[s0:s1], samples["theta"][s0:s1]
            )
        total += (1.0 / (1.0 + np.exp(-np.clip(lam, -40.0, 40.0)))).sum(axis=0)
    return total / S


def scale_param_table(samples, num_chains=NUM_CHAINS):
    """Posterior means and split-R-hat across chains (stored chain-major)."""
    from numpyro.diagnostics import split_gelman_rubin

    rows = []
    for key, label in SCALE_PARAMS:
        if key not in samples:
            continue
        x = np.asarray(samples[key], dtype=np.float64)
        rhat = float(split_gelman_rubin(x.reshape(num_chains, -1)))
        rows.append({"parameter": label, "posterior mean": float(x.mean()), "split R-hat": rhat})
    return pd.DataFrame(rows)


def pseudo_truth(data_dir="Data"):
    """
    A^o (N x C) with values 1, 0, or NaN, built directly from the binary
    drug-category matrix B (D x C) and Visit-1 prescriptions Y_drugs (N x D).
    Deduplicated per (drug, category) so NaNs arise strictly from L_d > 1 drugs.
    """
    from drug_likelihood import load_visit1_drug_data

    cache_path = os.path.join(data_dir, "cached", "visit1_drug_data.npz")
    Y_drugs, B, _, cond_names = load_visit1_drug_data(cache_path=cache_path)
    L_d = B.sum(axis=1)
    B_unique = B * (L_d == 1)[:, None]

    indicated = (Y_drugs @ B) > 0
    unique = (Y_drugs @ B_unique) > 0

    Ao = np.full(indicated.shape, np.nan, dtype=np.float64)
    Ao[~indicated] = 0.0
    Ao[unique] = 1.0
    return Ao, cond_names


def confusion_table(P_mean, Ao, threshold=THRESHOLD):
    """Proportions over entries with defined pseudo-truth (rows: A^o, cols: predicted)."""
    defined = ~np.isnan(Ao)
    y_true = Ao[defined].astype(int)
    y_pred = (P_mean[defined] >= threshold).astype(int)
    cm = np.array([[np.mean((y_true == t) & (y_pred == p)) for p in (0, 1)] for t in (0, 1)])
    return pd.DataFrame(cm, index=["A^o = 0", "A^o = 1"], columns=["pred 0", "pred 1"])


def example_patients(P_mean, Ao, condition_names, n=3, seed=0, patients=None, threshold=THRESHOLD):
    """Patients with at least one imputed category (p >= threshold where A^o != 1)."""
    imputed = (P_mean >= threshold) & (Ao != 1)
    eligible = np.flatnonzero(imputed.any(axis=1))
    if patients is None:
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(eligible, size=min(n, len(eligible)), replace=False))
    else:
        chosen = np.asarray(patients)
    rows = []
    for i in chosen:
        original = [condition_names[c] for c in np.flatnonzero(Ao[i] == 1)]
        imp = [f"{condition_names[c]} ({P_mean[i, c]:.2f})" for c in np.flatnonzero(imputed[i])]
        rows.append(
            {
                "patient": int(i),
                "original categories": ", ".join(sorted(original)),
                "imputed categories": ", ".join(imp),
            }
        )
    return pd.DataFrame(rows), len(eligible)


def main():
    ap = argparse.ArgumentParser(description="Compute Tables 1, 2, and S.1 from a BYM2 NUTS fit.")
    ap.add_argument("--run", required=True, help="Run directory containing mcmc_samples.npy")
    ap.add_argument("--data_dir", default="Data", help="Directory containing cached drug data (default: Data)")
    ap.add_argument("--num_chains", default=NUM_CHAINS, type=int, help="Number of chains in the run")
    ap.add_argument("--out_dir", default=None, help="Output directory (default: <run>/paper_tables)")
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(args.run, "paper_tables")
    os.makedirs(out_dir, exist_ok=True)

    samples = load_samples(args.run)
    print(f"Loaded {args.run}: {samples['mu'].shape[0]} draws ({args.num_chains} chains)")

    table2 = scale_param_table(samples, num_chains=args.num_chains)
    print("\nTable 2: posterior means and split R-hat")
    print(table2.to_string(index=False, float_format="%.2f"))

    P_mean = posterior_mean_prob(samples)
    del samples
    Ao, names = pseudo_truth(data_dir=args.data_dir)
    np.save(os.path.join(out_dir, "P_mean.npy"), P_mean)
    np.save(os.path.join(out_dir, "A_pseudo_truth.npy"), Ao)
    pd.Series(names).to_csv(os.path.join(out_dir, "condition_names.csv"), index=False, header=False)

    table1 = confusion_table(P_mean, Ao)
    print("\nTable 1: confusion matrix (proportions of entries with defined A^o)")
    print(table1.to_string(float_format="%.3f"))
    n_def = int((~np.isnan(Ao)).sum())
    n_na = int(np.isnan(Ao).sum())
    print(f"  defined entries: {n_def} of {Ao.size} (undefined: {n_na}, {100.0 * n_na / Ao.size:.2f}%)")

    random_tab, n_eligible = example_patients(P_mean, Ao, names)
    print(f"\nTable S.1: {n_eligible} patients have an imputed category")
    print("  random selection (seed 0):")
    print(random_tab.to_string(index=False))

    table1.to_csv(os.path.join(out_dir, "table1_confusion.csv"))
    table2.to_csv(os.path.join(out_dir, "table2_scale_params.csv"), index=False)
    random_tab.to_csv(os.path.join(out_dir, "tableS1_random_patients.csv"), index=False)
    if max(PAPER_PATIENTS) < P_mean.shape[0]:
        paper_tab, _ = example_patients(P_mean, Ao, names, patients=PAPER_PATIENTS)
        print("  paper patients:")
        print(paper_tab.to_string(index=False))
        paper_tab.to_csv(os.path.join(out_dir, "tableS1_paper_patients.csv"), index=False)
    print(f"\nSaved tables, P_mean, and A^o to {out_dir}/")


if __name__ == "__main__":
    main()
