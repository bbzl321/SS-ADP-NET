#!/bin/bash
# Full pipeline: Phase 1 (main experiments) → Phase 2 (ablation) → Phase 3 (analysis)
set -e
DEVICE=cuda
BASE=configs/base.yaml

echo "========================================"
echo " PHASE 1: MAIN EXPERIMENTS (5 seeds)"
echo "========================================"

METHODS="frozen_probe ia3 loreft deep_supervision houlsby ss_adp"
DATASETS="sst2 ag_news imdb mnli"
SEEDS="42 123 456 789 1024"

for METHOD in $METHODS; do
  for DS in $DATASETS; do
    for SEED in $SEEDS; do
      OUT="results/main/${METHOD}_${DS}_seed${SEED}_result.json"
      if [ -f "$OUT" ]; then
        echo "SKIP: $OUT exists"
        continue
      fi
      echo "RUNNING: method=$METHOD dataset=$DS seed=$SEED"
      python experiments/run_main.py \
        --method  $METHOD \
        --dataset $DS     \
        --seed    $SEED   \
        --device  $DEVICE \
        --out_dir results/main
    done
  done
done

echo "========================================"
echo " PHASE 2: ABLATION STUDIES (SST-2)"
echo "========================================"

AXES="segment_position segment_depth aux_dim loss_lambda num_segments"
for AXIS in $AXES; do
  echo "Running ablation: $AXIS"
  python experiments/run_ablation.py \
    --axis    $AXIS   \
    --dataset sst2    \
    --seed    42      \
    --out_dir results/ablation
done

echo "========================================"
echo " PHASE 3: ANALYSIS & FIGURES"
echo "========================================"

python analysis/collect_results.py --results_dir results/main     --out_dir tables
python analysis/collect_results.py --results_dir results/ablation --out_dir tables --mode ablation
python analysis/plot_results.py    --tables_dir  tables           --out_dir figures
python analysis/stat_tests.py      --results_dir results/main     --tables_dir tables

echo "All done. Check tables/ and figures/"
