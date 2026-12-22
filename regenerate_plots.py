#!/usr/bin/env python
"""
Regenerate the real-data Supplement figures from a completed BYM2 NUTS run:
  - Figure S.4: plots/bym_delta_parameters_plot.pdf
  - Figure S.5: plots/bym_interaction_patient_direction_cosine_hist.pdf
  - Figure S.6: plots/bym_interaction_example_patient_profiles.pdf

Usage:
    python regenerate_plots.py --run Res/bym2_drug_<timestamp>_eq2_final
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DISPLAY_RENAME = {
    "Antiplatelets": "Antiplatelets Therapy",
    "Anticoagulants": "Anticoagulant Therapy",
}


def _load_emp_freq_and_names(data_dir="Data"):
    """Load category display names and empirical prevalences (supports both real Data/ and synthetic demo_data/)."""
    cache_path = os.path.join(data_dir, "cached", "visit1_drug_data.npz")
    if data_dir == "Data" and os.path.exists("Data/cached/patient_data.pkl"):
        from dataloader import load_data

        A_full, _, condition_list = load_data()
        A0 = np.asarray(A_full[:, :, 0] if A_full.ndim == 3 else A_full)
        cond_names = [DISPLAY_RENAME.get(c.name, c.name) for c in condition_list]
        emp_freq = (A0 > 0.5).mean(axis=0).astype(float)
        return emp_freq, cond_names

    from drug_likelihood import load_visit1_drug_data

    Y_drugs, B, _, raw_names = load_visit1_drug_data(cache_path=cache_path)
    cond_names = [DISPLAY_RENAME.get(n, n) for n in raw_names]
    emp_freq = ((Y_drugs @ B) > 0).mean(axis=0).astype(float)
    return emp_freq, cond_names


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="Run directory containing mcmc_samples.npy")
    ap.add_argument("--data_dir", default="Data", help="Directory containing cached drug data (default: Data)")
    ap.add_argument("--out_dir", default="plots", help="Output directory for PDF figures")
    ap.add_argument("--K", default=5, type=int)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    samples = np.load(os.path.join(args.run, "mcmc_samples.npy"), allow_pickle=True).item()

    emp_freq, cond_names = _load_emp_freq_and_names(args.data_dir)
    C = len(cond_names)

    # ------------------------------------------------------------------
    # Figure S.4: Posterior delta_c (95% CrI) vs empirical prevalence
    # ------------------------------------------------------------------
    delta_samples = np.asarray(samples["delta"], dtype=np.float64)
    delta_mean = delta_samples.mean(axis=0)
    ci_lo = np.quantile(delta_samples, 0.025, axis=0)
    ci_hi = np.quantile(delta_samples, 0.975, axis=0)
    yerr = np.vstack([delta_mean - ci_lo, ci_hi - delta_mean])

    scale_delta = float(np.sum(np.abs(delta_mean))) or 1.0
    scale_emp = float(np.sum(emp_freq)) or 1.0

    plt.figure(figsize=(18, 8))
    plt.errorbar(
        np.arange(C),
        delta_mean / scale_delta,
        yerr=yerr / scale_delta,
        capsize=3,
        capthick=1,
        fmt="o",
        markersize=4,
        color="blue",
        ecolor="gray",
        alpha=0.9,
        label="Posterior mean delta (95% CrI)",
    )
    plt.plot(
        np.arange(C),
        emp_freq / scale_emp,
        "s",
        color="tab:orange",
        markersize=5,
        alpha=0.9,
        label="Empirical prevalence",
    )
    plt.axhline(y=0, color="red", linestyle="--", alpha=0.5, linewidth=1)
    plt.xticks(np.arange(C), cond_names, rotation=45, ha="right", fontsize=16)
    plt.xlabel("RxRisk-derived category", fontsize=18)
    plt.ylabel("Scaled value", fontsize=19)
    plt.title("Posterior delta (95% CrI) and empirical prevalence, BYM2", fontsize=18)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=14, loc="best")
    plt.tight_layout()
    p_s4 = os.path.join(args.out_dir, "bym_delta_parameters_plot.pdf")
    plt.savefig(p_s4, format="pdf", bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved Figure S.4: {p_s4}")

    if "eta" not in samples or "theta" not in samples or "sd_inter" not in samples:
        print("No interaction samples found; skipping Figures S.5 and S.6.")
        return

    eta = np.asarray(samples["eta"], dtype=np.float64)         # (S, N, K)
    theta = np.asarray(samples["theta"], dtype=np.float64)     # (S, C, K)
    sd_inter = np.asarray(samples["sd_inter"], dtype=np.float64)
    S_full, N, K_dim = eta.shape
    eps = 1e-8

    # ------------------------------------------------------------------
    # Figure S.5: Pairwise cos(eta_i, eta_j) across 1,500 random patients
    # ------------------------------------------------------------------
    rng = np.random.default_rng(0)
    n_bg = min(1500, N)
    patient_sample = rng.choice(N, size=n_bg, replace=False)
    draw_stride = max(1, S_full // 1000)
    draw_idx = np.arange(0, S_full, draw_stride)

    eta_bg = eta[np.ix_(draw_idx, patient_sample, np.arange(K_dim))]
    eta_bg_unit = eta_bg / (np.linalg.norm(eta_bg, axis=2, keepdims=True) + eps)
    S_bg = eta_bg_unit.shape[0]
    X_bg = eta_bg_unit.transpose(0, 2, 1).reshape(S_bg * K_dim, n_bg)
    cos_bg = (X_bg.T @ X_bg) / S_bg
    cos_off = cos_bg[np.triu_indices(n_bg, k=1)]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(cos_off, bins=80, color="tab:purple", alpha=0.85)
    ax.axvline(0.0, color="k", linestyle="--", alpha=0.5)
    ax.set_xlabel("cos(eta_i, eta_j), same posterior draw, averaged over draws")
    ax.set_ylabel(f"# patient pairs (of {n_bg} sampled patients)")
    ax.set_title("Direction diversity of patient interaction profiles")
    plt.tight_layout()
    p_s5 = os.path.join(args.out_dir, "bym_interaction_patient_direction_cosine_hist.pdf")
    plt.savefig(p_s5, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure S.5: {p_s5}")

    eta_norms_mean = np.linalg.norm(eta[draw_idx], axis=2).mean(axis=0)
    print(
        f"Table S.2 stats ({n_bg} patients, {len(cos_off)} pairs, {S_bg} draws): "
        f"mean={cos_off.mean():.4f}, std={cos_off.std():.4f}, "
        f"|cos|>0.9 frac={np.mean(np.abs(cos_off) > 0.9):.4f}; "
        f"||eta_i|| mean={eta_norms_mean.mean():.2f}, std={eta_norms_mean.std():.2f}"
    )

    # ------------------------------------------------------------------
    # Figure S.6: Example patient interaction profiles (5 dissimilar patients)
    # ------------------------------------------------------------------
    cond_mag = np.linalg.norm(theta[draw_idx], axis=2).mean(axis=0)
    cond_order = np.argsort(-cond_mag)
    print("Top 5 conditions by ||zeta_c||:", [cond_names[c] for c in cond_order[:5]])
    print(
        "Corr(|delta_c|, ||zeta_c||):",
        round(float(np.corrcoef(np.abs(delta_mean), cond_mag)[0, 1]), 3),
    )

    n_cand = 50
    candidates = np.argsort(-eta_norms_mean)[:n_cand]
    eta_c = eta[np.ix_(draw_idx, candidates, np.arange(K_dim))]
    eta_c_u = eta_c / (np.linalg.norm(eta_c, axis=2, keepdims=True) + eps)
    X_c = eta_c_u.transpose(0, 2, 1).reshape(S_bg * K_dim, n_cand)
    cos_c = (X_c.T @ X_c) / S_bg

    selected = [0]
    remaining = list(range(1, n_cand))
    while len(selected) < 5 and remaining:
        best_j = min(remaining, key=lambda j: max(abs(cos_c[j, s]) for s in selected))
        selected.append(best_j)
        remaining.remove(best_j)
    ex_pts = candidates[selected]

    max_cos_list = []
    for s_idx, p in zip(selected, ex_pts):
        others = [s2 for s2 in selected if s2 != s_idx]
        mc = max(abs(cos_c[s_idx, s2]) for s2 in others)
        max_cos_list.append(mc)
        print(f"  example patient {p:5d}: ||eta_i||={eta_norms_mean[p]:.3f}, max |cos|={mc:.3f}")
    print(f"Figure S.6 caption max |cos| range: {min(max_cos_list):.2f} to {max(max_cos_list):.2f}")

    # Compute mean interaction profile for just the 5 example patients
    eta_ex = eta[np.ix_(draw_idx, ex_pts, np.arange(K_dim))]  # (S_bg, 5, K)
    th_bg = theta[draw_idx]                                   # (S_bg, C, K)
    sdi_bg = sd_inter[draw_idx]                               # (S_bg,)
    inter_ex = (
        (sdi_bg[:, None, None] / np.sqrt(K_dim))
        * np.einsum("sik,sck->sic", eta_ex, th_bg)
    ).mean(axis=0)  # (5, C)

    fig, axes = plt.subplots(len(ex_pts), 1, figsize=(14, 2.2 * len(ex_pts)), sharex=True)
    for ax, p, prof in zip(axes, ex_pts, inter_ex):
        vals = prof[cond_order]
        colors = ["tab:red" if v < 0 else "tab:blue" for v in vals]
        ax.bar(np.arange(C), vals, color=colors, alpha=0.85)
        ax.axhline(0.0, color="k", linewidth=0.8)
        ax.set_ylabel(f"patient {p}", fontsize=9, rotation=0, ha="right", va="center")
    axes[-1].set_xticks(np.arange(C))
    axes[-1].set_xticklabels([cond_names[c] for c in cond_order], rotation=90, fontsize=7)
    fig.suptitle(
        "Interaction contribution to Lambda by condition, for dissimilar high-magnitude patients\n"
        "(each row: same patient, blue = pushed toward the condition, red = pushed away)"
    )
    plt.tight_layout()
    p_s6 = os.path.join(args.out_dir, "bym_interaction_example_patient_profiles.pdf")
    plt.savefig(p_s6, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure S.6: {p_s6}")


if __name__ == "__main__":
    main()
