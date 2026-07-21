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

clean_first=false
train_suite=true
evaluate_suite=true
pe_variant="${PE_VARIANT:-nope}"
eval_samples=""
device=""
train_args=()

while (($# > 0)); do
  case "$1" in
    --clean)
      clean_first=true
      shift
      ;;
    --train-only)
      evaluate_suite=false
      shift
      ;;
    --eval-only)
      train_suite=false
      shift
      ;;
    --pe-variant)
      pe_variant="$2"
      shift 2
      ;;
    --n-samples)
      eval_samples="$2"
      shift 2
      ;;
    --device)
      device="$2"
      shift 2
      ;;
    --)
      shift
      train_args+=("$@")
      break
      ;;
    *)
      train_args+=("$1")
      shift
      ;;
  esac
done

if [[ "${train_suite}" == true ]]; then
  PE_VARIANT="${pe_variant}" bash scripts/train_k_only_suite.sh "${train_args[@]}"
fi

if [[ "${evaluate_suite}" == true ]]; then
  eval_cmd=(
    "${runner[@]}" scripts/evaluate_k_only_suite.py
    --pe-variant "${pe_variant}"
  )
  if [[ -n "${eval_samples}" ]]; then
    eval_cmd+=(--n-samples "${eval_samples}")
  fi
  if [[ -n "${device}" ]]; then
    eval_cmd+=(--device "${device}")
  fi
  "${eval_cmd[@]}"
fi
