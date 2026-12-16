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
python run_model.py --model bym --prior bym2 --sampler nuts --max_tree_depth 8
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

`run_shards.py` and `combine_shard_results.py` split patients into shards, fit
each shard separately and combine the subposteriors by a Wasserstein
barycenter. They are kept as an alternative to the default unsharded fit and
were written for an earlier version of the model; they still need porting to
the BYM2 parameter names before use.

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
pytest test_bym2_precompute.py test_bym2_interaction.py
```

`bym2_spec.md` documents the BYM2 parametrization and implementation choices.
