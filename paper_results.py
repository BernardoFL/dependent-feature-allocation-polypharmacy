"""
Tables for the real-data analysis, computed from the production BYM2 fit:

  - Table 1  (main): confusion matrix of predicted A_ic vs the pseudo-truth A^o
  - Table 2  (main): posterior means and split-R-hat of the scale/mixing params
  - Table S.1 (supp): example patients with imputed condition categories

Pseudo-truth A^o at the first visit (paper, Section 5.2):
  A^o_ic = 1   if patient i takes a drug whose ONLY indication is c
  A^o_ic = 0   if patient i takes no drug indicated for c
  A^o_ic = NA  otherwise (takes a drug indicated for c, but not uniquely)

Run from the repo root (needs Data/ and Res/ from the data bundle):
    python paper_results.py
or import the functions from model_analysis.ipynb.
"""

import os
import numpy as np
import pandas as pd

PAPER_RUN = 'Res/bym2_20260826_133525_continued_2h'
OUT_DIR = 'Res/paper_tables'
# patients shown in Table S.1 of the submitted supplement
PAPER_PATIENTS = [5732, 6426, 6477]
NUM_CHAINS = 4
K = 5
THRESHOLD = 0.5

# Table 2 rows: (sample key, label used in the paper)
SCALE_PARAMS = [
    ('mu', 'mu'),
    ('sd_phi', 'tau_phi^{-1/2}'),
    ('sd_delta', 'tau_delta^{-1/2}'),
    ('sd_inter', 'sigma_eta'),
    ('lambda_phi', 'lambda_phi'),
    ('lambda_delta', 'lambda_delta'),
]


def load_samples(run_dir=PAPER_RUN):
    return np.load(os.path.join(run_dir, 'mcmc_samples.npy'), allow_pickle=True).item()


def posterior_mean_prob(samples, chunk=200):
    """E[sigmoid(Lambda) | data], Lambda reconstructed per draw as in bym2_static_model."""
    mu, phi, delta = samples['mu'], samples['phi'], samples['delta']
    sd_inter, eta, theta = samples.get('sd_inter'), samples.get('eta'), samples.get('theta')
    S, I = phi.shape
    C = delta.shape[1]
    total = np.zeros((I, C))
    for s0 in range(0, S, chunk):
        s1 = min(S, s0 + chunk)
        lam = (mu[s0:s1, None, None] + phi[s0:s1, :, None] + delta[s0:s1, None, :]).astype(np.float64)
        if eta is not None:
            lam += (sd_inter[s0:s1, None, None] / np.sqrt(K)) * np.einsum('sik,sck->sic', eta[s0:s1], theta[s0:s1])
        total += (1.0 / (1.0 + np.exp(-lam))).sum(axis=0)
    return total / S


def scale_param_table(samples, num_chains=NUM_CHAINS):
    """Posterior means and split-R-hat. Draws are stored chain-major (numpyro get_samples)."""
    from numpyro.diagnostics import split_gelman_rubin
    rows = []
    for key, label in SCALE_PARAMS:
        x = np.asarray(samples[key])
        by_chain = x.reshape(num_chains, -1)
        rows.append({'parameter': label, 'posterior mean': x.mean(),
                     'split R-hat': float(split_gelman_rubin(by_chain))})
    return pd.DataFrame(rows)


def pseudo_truth():
    """A^o (N x C) with values 1, 0, or NaN, plus the condition names (column order of the fit)."""
    from dataloader import load_patients_from_csv_files, load_data
    _, _, condition_list = load_data()
    cond_idx = {c.name: j for j, c in enumerate(condition_list)}

    patients = load_patients_from_csv_files()
    N, C = len(patients), len(condition_list)
    unique = np.zeros((N, C), dtype=bool)
    indicated = np.zeros((N, C), dtype=bool)
    for i, p in enumerate(patients):
        if not p.visits:
            continue
        # same drug filter load_data applies before building A
        drugs = [d for d in p.visits[0]['drugs'] if getattr(d, 'atcs', None)]
        for d in drugs:
            js = [cond_idx[c] for c in d.Conditions if c in cond_idx]
            indicated[i, js] = True
            if len(d.Conditions) == 1 and js:
                unique[i, js[0]] = True

    Ao = np.full((N, C), np.nan)
    Ao[~indicated] = 0.0
    Ao[unique] = 1.0
    return Ao, [c.name for c in condition_list]


def check_pseudo_truth(Ao):
    """A^o = 1 must coincide with the first-visit A the model was fitted to."""
    from dataloader import load_data
    A, _, _ = load_data()
    A0 = np.asarray(A[:, :, 0]) > 0.5
    mismatches = int(((Ao == 1) != A0).sum())
    if mismatches:
        raise ValueError(f'A^o = 1 disagrees with fitted A at {mismatches} entries')


def confusion_table(P_mean, Ao, threshold=THRESHOLD):
    """Proportions over entries with defined pseudo-truth (rows: A^o, cols: predicted)."""
    defined = ~np.isnan(Ao)
    y_true = Ao[defined].astype(int)
    y_pred = (P_mean[defined] >= threshold).astype(int)
    cm = np.array([[np.mean((y_true == t) & (y_pred == p)) for p in (0, 1)] for t in (0, 1)])
    return pd.DataFrame(cm, index=['A^o = 0', 'A^o = 1'], columns=['pred 0', 'pred 1'])


def example_patients(P_mean, Ao, condition_names, n=3, seed=0, patients=None, threshold=THRESHOLD):
    """Patients with at least one imputed category (p >= threshold where A^o != 1).
    Picks n at random unless explicit row indices are given in `patients`."""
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
        imp = [f'{condition_names[c]} ({P_mean[i, c]:.2f})' for c in np.flatnonzero(imputed[i])]
        rows.append({'patient': int(i), 'original categories': ', '.join(sorted(original)),
                     'imputed categories': ', '.join(imp)})
    return pd.DataFrame(rows), len(eligible)


def main():
    samples = load_samples()
    print(f'Loaded {PAPER_RUN}: {samples["mu"].shape[0]} draws ({NUM_CHAINS} chains)')
    os.makedirs(OUT_DIR, exist_ok=True)

    table2 = scale_param_table(samples)
    print('\nTable 2: posterior means and split R-hat')
    print(table2.to_string(index=False, float_format='%.2f'))

    P_mean = posterior_mean_prob(samples)
    del samples
    Ao, names = pseudo_truth()
    check_pseudo_truth(Ao)
    np.save(os.path.join(OUT_DIR, 'P_mean.npy'), P_mean)
    np.save(os.path.join(OUT_DIR, 'A_pseudo_truth.npy'), Ao)
    pd.Series(names).to_csv(os.path.join(OUT_DIR, 'condition_names.csv'), index=False, header=False)

    table1 = confusion_table(P_mean, Ao)
    print('\nTable 1: confusion matrix (proportions of entries with defined A^o)')
    print(table1.to_string(float_format='%.3f'))
    print(f'  defined entries: {int((~np.isnan(Ao)).sum())} of {Ao.size}')

    random_tab, n_eligible = example_patients(P_mean, Ao, names)
    paper_tab, _ = example_patients(P_mean, Ao, names, patients=PAPER_PATIENTS)
    print(f'\nTable S.1: {n_eligible} patients have an imputed category')
    print('  random selection (seed 0):')
    print(random_tab.to_string(index=False))
    print('  patients in the submitted Table S.1:')
    print(paper_tab.to_string(index=False))

    table1.to_csv(os.path.join(OUT_DIR, 'table1_confusion.csv'))
    table2.to_csv(os.path.join(OUT_DIR, 'table2_scale_params.csv'), index=False)
    random_tab.to_csv(os.path.join(OUT_DIR, 'tableS1_random_patients.csv'), index=False)
    paper_tab.to_csv(os.path.join(OUT_DIR, 'tableS1_paper_patients.csv'), index=False)
    print(f'\nSaved tables, P_mean and A^o to {OUT_DIR}/')


if __name__ == '__main__':
    main()
