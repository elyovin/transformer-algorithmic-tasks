#!/usr/bin/env bash
# Normalizer ablation: softmax vs ReLU/L attention on 4 algorithmic tasks.
#
# Core matrix: {softmax, relu} x {add, dyck, kv, index} x seeds{0..4} = 40 runs,
# all at the Small config with NoPE + qk-layernorm, identical hyperparameters
# except model.attn_normalizer. Report median/IQR over seeds (fragility).
#
# Usage:
#   bash scripts/run_normalizer_ablation.sh                 # full 40-run matrix
#   bash scripts/run_normalizer_ablation.sh --quick         # 1 seed, tiny budget (smoke)
#   bash scripts/run_normalizer_ablation.sh trainer.n_epochs=80 writer.mode=online
# Any extra args are forwarded to train.py as Hydra overrides.
set -euo pipefail
cd "$(dirname "$0")/.."

TASKS=(add dyck kv index)
ARMS=(softmax relu)
SEEDS=(0 1 2 3 4)
EXTRA=()

if [[ "${1:-}" == "--quick" ]]; then
  shift
  SEEDS=(0)
  EXTRA=(trainer.n_epochs=1 trainer.epoch_len=10 trainer.ood_sweep.n_samples=16
         trainer.ood_sweep.attention_samples=16 dataloader.num_workers=0
         datasets.train.dataset_length=2000 datasets.val.dataset_length=64
         dataloader.batch_size=32 writer.mode=offline)
fi

for task in "${TASKS[@]}"; do
  for arm in "${ARMS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      run="${task}_${arm}_s${seed}"
      echo "=================================================="
      echo "=== task=${task} normalizer=${arm} seed=${seed} ==="
      echo "=================================================="
      uv run python train.py --config-name normalizer_train \
        task="${task}" \
        model.attn_normalizer="${arm}" \
        writer.run_name="norm_${run}" \
        trainer.seed="${seed}" \
        trainer.override=True \
        "${EXTRA[@]}" "$@"
    done
  done
done

echo "Done. Checkpoints under saved/norm_<task>_<arm>_s<seed>/model_best.pth"
echo "Key metrics per run (W&B / logs): OOD_ExactMatch_len{L}, attn_maxcoef_len{L},"
echo "attn_entropy_len{L}, attn_zerofrac_len{L}."
