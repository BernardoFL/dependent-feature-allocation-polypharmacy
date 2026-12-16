#!/usr/bin/env bash
# G_I / G_F sensitivity sweeps for the referee response (R2.2). Each graph is swept
# with the other held at its default; C=43 matches the application.
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
R=Res/knn_k_sweep_v2
mkdir -p $R/sparse_truth $R/dense_truth
COMMON=(--model bym2 --n_patients 50 --n_conditions 43 --reps 5)

$P knn_k_sweep_experiment.py "${COMMON[@]}" --sweep_graph condition --n_k 8 --k_F_true 5 \
    --results_dir $R/sparse_truth --plot_path plots/knn_k_sweep_bym2_condition_sparse_truth.pdf \
    > $R/sparse_truth/condition.log 2>&1
$P knn_k_sweep_experiment.py "${COMMON[@]}" --sweep_graph condition --n_k 8 --k_true_frac 0.8 --k_F_true 34 \
    --results_dir $R/dense_truth --plot_path plots/knn_k_sweep_bym2_condition_dense_truth.pdf \
    > $R/dense_truth/condition.log 2>&1
$P knn_k_sweep_experiment.py "${COMMON[@]}" --sweep_graph patient --n_k 10 \
    --results_dir $R/sparse_truth --plot_path plots/knn_k_sweep_bym2_patient_sparse_truth.pdf \
    > $R/sparse_truth/patient.log 2>&1
$P knn_k_sweep_experiment.py "${COMMON[@]}" --sweep_graph patient --n_k 10 --k_true_frac 0.8 \
    --results_dir $R/dense_truth --plot_path plots/knn_k_sweep_bym2_patient_dense_truth.pdf \
    > $R/dense_truth/patient.log 2>&1
