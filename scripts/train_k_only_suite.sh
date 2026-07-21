#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v uv >/dev/null 2>&1; then
  runner=(uv run --no-sync python)
elif [[ -x .venv/bin/python ]]; then
  runner=(.venv/bin/python)
elif command -v python >/dev/null 2>&1; then
  runner=(python)
else
  echo "Neither uv nor a project Python interpreter was found." >&2
  exit 1
fi

if [[ -n "${TASKS:-}" ]]; then
  read -r -a tasks <<<"${TASKS}"
else
  tasks=(kv_retrieval index_retrieval addition sorting)
fi

if [[ -n "${ATTENTION_MODES:-}" ]]; then
  read -r -a modes <<<"${ATTENTION_MODES}"
else
  modes=(full k_only_identity k_only_random)
fi

pe_variant="${PE_VARIANT:-nope}"
extra_args=("$@")

for task_name in "${tasks[@]}"; do
  for attention_mode in "${modes[@]}"; do
    run_name="${task_name}_${attention_mode}_${pe_variant}"
    echo "=================================================="
    echo "=== task=${task_name} | attention_mode=${attention_mode} | pe_variant=${pe_variant} ==="
    echo "=== using task-configured stronger budgets/data defaults ==="
    echo "=================================================="
    "${runner[@]}" train.py \
      task="${task_name}" \
      model.pe_variant="${pe_variant}" \
      model.attention_mode="${attention_mode}" \
      writer.run_name="${run_name}" \
      trainer.override=True \
      "${extra_args[@]}"
  done
done

echo "Done. Evaluate with: ${runner[*]} scripts/evaluate_k_only_suite.py --pe-variant ${pe_variant}"
