# A Dependent Feature Allocation Model for Polypharmacy Data

Reproducible code for Flores, Ni, Xu, and Müller, *A Dependent Feature Allocation
Model for Polypharmacy Data*.

The model places scaled BYM2 priors on patient effects (over a patient $k$-NN
graph $\mathcal{G}_I$) and condition-category effects (over a category graph
$\mathcal{G}_F$), plus a double-centered rank-$K$ patient-by-category interaction,
linked to observed prescription profiles through the drug-level observational
likelihood in Equations (1) and (2) ($\epsilon = 0.001$) and fitted by full-data
NUTS in NumPyro.

## Setup

```bash
conda env create -f environment.yml
conda activate polypharm
```

The patient-level data come from the CHARTER, NNTC, and HNRP cohorts and are
confidential, so `Data/` and `Res/` are excluded from git (see `.gitignore`).
Place or symlink `Data/` and `Res/` at the repository root before running the
real-data scripts.

## Repository overview

| Paper component | Script / notebook |
|---|---|
| Model building blocks (scaled BYM2 + interaction) | `bym2_model.py`, `precompute.py` |
| Patient and category similarity graphs ($\mathcal{G}_I, \mathcal{G}_F$) | `precompute_knn_distances.py`, `precompute_kernels.py` |
| Observational drug likelihood (Eqs. 1 and 2) & Visit-1 $B$ matrix | `drug_likelihood.py` |
| Sec. 6: Full-data NUTS fit ($N=6{,}491$, $C=43$, $D=435$, $K=5$), Tables 1, 2, 3, S.1, S.2, and S.7 diagnostics | `run_drug_model.py --mode full` |
| Sec. S.7: Held-out $K=0$ vs. $K=5$ predictive comparison | `run_drug_model.py --mode holdout` |
| Figs. S.4, S.5, S.6 (posterior $\delta_c$, patient cosines, example profiles) | `regenerate_plots.py` |
| Table summaries from any saved run | `paper_results.py` |
| Fig. 1, Fig. S.1 (empirical $\widehat{A}$, $\widehat{f}$) | `eda.ipynb` |
| Sec. 5: Simulation study (PPV, $\sigma_\eta$, Figs. 2 and 3) | `run_simulations.py` |
| Sec. S.2: Graph truncation sensitivity ($k_I, k_F$; Figs. S.2 and S.3) | `scripts/run_knn_sweeps.sh`, `knn_k_sweep_experiment.py`, `knn_k_sweep_analysis.ipynb` |
| Sec. S.8: Off-label rate $\epsilon$ sensitivity (Figs. S.7 and S.8) | `epsilon_drug_sweep_experiment.py` |
| Synthetic demo data generator (no confidential data needed) | `generate_synthetic_demo_data.py` |
| Unit tests (BYM2 scaling, PC priors, interaction centering, exact likelihood equivalence) | `test_bym2_precompute.py`, `test_bym2_interaction.py` |

## Quick demo with synthetic data (no confidential data required)

Because the clinical cohort data are confidential, `generate_synthetic_demo_data.py`
creates a self-contained synthetic polypharmacy cohort ($N=400$, $C=43$, $D=220$)
with the exact same file layout and drug-indication structure so the entire
real-data inference, diagnostics, and plotting pipeline can be run end-to-end:

```bash
# 1. Generate synthetic cohort in demo_data/
python generate_synthetic_demo_data.py --out_dir demo_data

# 2. Fit full Eq. (1)-(2) model via NUTS and print Tables 1, 2, 3, S.1, S.2, S.3
python run_drug_model.py --data_dir demo_data --mode full \
  --num_warmup 400 --pnum 400 --num_chains 2 --out_dir Res/demo_fit

# 3. Run K=0 vs. K=5 held-out prescription comparison (Table S.4)
python run_drug_model.py --data_dir demo_data --mode holdout \
  --num_warmup 300 --pnum 300 --num_chains 2 --out_dir Res/demo_holdout

# 4. Generate Figures S.4, S.5, and S.6 from the synthetic fit
python regenerate_plots.py --data_dir demo_data \
  --run Res/demo_fit --out_dir plots_demo
```

## Reproducing the real-data analysis

1. **Precompute patient $k$-NN distances (Section 6.1, Supplement S.3):**
   ```bash
   python precompute_knn_distances.py --k 10 --n_trials 200 --seed 42
   ```

2. **Full-data NUTS fit ($K = 5$, $\epsilon = 0.001$):**
   ```bash
   python run_drug_model.py \
     --mode full \
     --num_warmup 2500 \
     --pnum 10000 \
     --thinning 4 \
     --num_chains 4 \
     --target_accept_prob 0.9 \
     --output_suffix eq2_final
   ```
   This verifies exact equivalence between the sufficient-statistic representation
   of Equations (1) and (2) and the naive $N \times D$ Bernoulli likelihood, fits
   four parallel NUTS chains (10,000 post-warmup draws per chain thinned by 4 to
   2,500 saved draws per chain), saves `mcmc_samples.npy`, and outputs Tables 1, 2,
   3 (with 95% credible intervals), S.1, S.2, and the Section S.7 posterior-vs-prior
   diagnostics.

3. **Regenerate Supplement Figures S.4, S.5, and S.6:**
   ```bash
   python regenerate_plots.py --run Res/bym2_drug_<timestamp>_eq2_final
   ```

4. **Held-out $K = 0$ vs. $K = 5$ comparison (Section S.7):**
   ```bash
   python run_drug_model.py \
     --mode holdout \
     --holdout_frac 0.15 \
     --num_warmup 1500 \
     --pnum 1000 \
     --num_chains 4 \
     --target_accept_prob 0.9
   ```

## Reproducing simulations and unit tests

```bash
# Unit tests (no confidential data required)
pytest test_bym2_precompute.py test_bym2_interaction.py -v

# Simulation study (Section 5, Figures 2 and 3)
python run_simulations.py --exp all --n_sims 30 --num_warmup 600 --num_samples 300

# Graph truncation sensitivity (Supplement S.2)
bash scripts/run_knn_sweeps.sh

# Off-label epsilon sensitivity (Supplement S.8)
python epsilon_drug_sweep_experiment.py
```
