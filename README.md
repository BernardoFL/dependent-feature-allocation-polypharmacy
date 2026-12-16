# A Dependent Feature Allocation Model for Polypharmacy Data

Code for Flores, Ni, Xu and Müller, *A Dependent Feature Allocation Model for
Polypharmacy Data*. The model places scaled BYM2 priors on patient effects
(over a patient k-NN graph G_I) and condition effects (over a condition graph
G_F), plus a rank-K patient-by-condition interaction, and is fitted with
NumPyro NUTS.

## Setup

```bash
conda env create -f environment.yml     # Python 3.13, versions pinned in requirements.txt
conda activate polypharm
```

## Data bundle

The patient data, the precomputed graphs and caches, and the saved posterior
draws are not in git. They are distributed as one zip whose paths mirror the
repo (`Data/`, `Res/`, `logs/`, `plots/`). Unpack it into the repo root and
everything below runs without recomputing the distance matrices or refitting:

```bash
python bundle.py unpack /path/to/pharmacyalloc_bundle_YYYY-MM-DD.zip
python bundle.py check --verify         # all files present, checksums match
```

`python bundle.py pack --src <checkout> --out <zip>` rebuilds the zip; the list
of files is `MANIFEST` in [bundle.py](bundle.py). The data come from the
CHARTER, NNTC and HNRP cohorts and are confidential: keep the bundle off public
storage.

## Where each result comes from

| Paper | Code | Bundled output |
|---|---|---|
| Fig. 1, Fig. S.1 (empirical Â, f̂) | `eda.ipynb` | `plots/eda_*.pdf` |
| Sec. 6: PPV, σ_η, Fig. 2, Fig. 3 | `simulation_bym_fdr.ipynb` | `plots/drug_binary_matrix_vs_lambda_heatmap.pdf`, `plots/lambda_true_vs_estimated_hist2d.pdf`, `plots/bym_vs_indep_precision.pdf` |
| Sec. S.2: k_I, k_F sensitivity (Figs. S.2–S.3) | `scripts/run_knn_sweeps.sh` → `knn_k_sweep_experiment.py`; figures in `knn_k_sweep_analysis.ipynb` | `Res/knn_k_sweep_v2/`, `plots/paper_fig_graph_sensitivity_*.pdf` |
| Sec. S.8: ε sensitivity (Figs. S.6–S.7) | `epsilon_drug_sweep_experiment.py` | `Res/epsilon_drug_sweep/`, `plots/eps_drug_sweep_*.pdf` |
| Sec. 7: real-data fit | `run_model.py`, `rerun_bym2_warmstart.py` | `Res/bym2_20260826_133525_continued_2h/` |
| Table 1, Table 2, Table S.1 | `paper_results.py` | `Res/paper_tables/` |
| ‖ζ_c‖ ranking, Table 3, Table S.2, Figs. S.4–S.5 | `model_analysis.ipynb` | `plots/bym_*.pdf` |

`model_analysis.ipynb` and `paper_results.py` read the production run
`Res/bym2_20260826_133525_continued_2h` (set as `PAPER_RUN` in
`paper_results.py`).

## Real-data fit

The model is in [bym2_model.py](bym2_model.py); graph scaling, sum-to-zero
handling and the PC-prior tables for λ are in [precompute.py](precompute.py)
(cached under `Data/cached/bym2/`).

The default is a single fit to all N = 6,491 patients:

```bash
python run_model.py      # NUTS, max tree depth 8, 10,000 warmup, 5,000 draws x 4 chains
```

The reported draws come from warm-started continuations of that fit (NUTS,
max tree depth 8, 4 chains), recorded in `logs/bym2_*.log`:

```bash
# from the run in Res/bym2_20260825_193018 (not bundled); this run's warmup and
# sample counts were not logged (2,000 draws were saved, i.e. 500 per chain)
python rerun_bym2_warmstart.py --prev_run_dir Res/bym2_20260825_193018
# -> Res/bym2_20260826_014451_warmstart_fixedprior
python rerun_bym2_warmstart.py --prev_run_dir Res/bym2_20260826_014451_warmstart_fixedprior \
    --num_warmup 1000 --pnum 2600 --output_suffix continued_2h
# -> Res/bym2_20260826_133525_continued_2h  (10,400 draws)
```

Then `python paper_results.py` for the tables and `model_analysis.ipynb` for
the interaction summaries and figures.

### Alternative: sharded fit

Consensus Monte Carlo (Supplement, Section S.6) as an alternative to the
default unsharded fit:

```bash
python run_shards.py --shard_size 500       # 13 shards (12 x 500 + 491), then combines
python paper_results.py --run Res/bym2_sharded_<timestamp>
```

- `run_shards.py` fits `run_model.py --num_shards M` on contiguous blocks of
  the presorted patient order. Each shard uses the induced subgraph of G_I,
  rescaled separately, and the prior of the global parameters
  θ₀ = (μ, τ_φ, λ_φ, τ_δ, λ_δ, σ_η, δ) is raised to 1/M. Defaults: NUTS,
  max tree depth 8, 10,000 warmup, 5,000 draws per chain, one shard at a time
  (`--jobs` for more).
- `combine_shard_results.py --manifest <dir>/manifest.json` (run
  automatically) combines θ₀ by the free-support 2-Wasserstein barycenter,
  with λ on the logit scale, and concatenates the shard-specific φ and η. ζ is
  only identified up to a rotation that differs between shards, so it is kept
  per shard and the interaction is evaluated within shard. Comparisons of η
  across shards, such as cos(η_i, η_j), are not meaningful for a sharded fit.
  Per-shard R̂ is in `combine_info.json`.

## Rebuilding the precomputed inputs

Only needed without the bundle, or after changing the raw data. In order:

| Script | Writes |
|---|---|
| `clean_data.py` | cleans `Data/data_table.csv` **in place** (already applied to the bundled file) |
| `presort.py` | `Data/patient_order.npy`, `Data/condition_order.npy` |
| `precompute_kernels.py` (uses `string_kernel.py`) | `Data/condition_kernel_matrix.npz` |
| `precompute_knn_distances.py` | `Data/patient_knn_distances.npz`, `Data/condition_knn_distances.npz` |
| `preload_data.py` | `Data/cached/preprocessed_data.npz`, `Data/cached/condition_list.pkl` |

`dataloader.py` builds the patient-by-condition data from the three CSVs and
reuses `Data/cached/` when present.

## Tests

```bash
pytest test_bym2_precompute.py test_bym2_interaction.py test_bym2_shards.py
```

`bym2_spec.md` documents the BYM2 parametrization and implementation choices.
