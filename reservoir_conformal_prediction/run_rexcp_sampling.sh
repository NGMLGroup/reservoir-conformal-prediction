#!/bin/bash
# Reproduce the ResCP (sampling) results of Table 1 for every dataset / base model.
#
# The pre-trained base models and their residuals are bundled under logs/base/,
# so this script runs as-is. To use your own runs, point LOGS at the directory
# produced by run_base_model.py, e.g.
#   LOGS=/my/logs/base ./run_rexcp_sampling.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$HERE")"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

LOGS="${LOGS:-$HERE/logs/base}"
cd "$HERE"

run () {  # run <dataset> <model> <run_dir> [extra hydra overrides...]
  local dataset="$1" model="$2" run_dir="$3"; shift 3
  echo "=== ResCP-sampling | ${dataset} / ${model} ==="
  python run_RExCP_sampling.py \
    src_dir="${LOGS}/${dataset}/${model}/${run_dir}" \
    dataset="${dataset}" \
    add_exogenous=False \
    conformal_predictor="rexcp_sampling_${dataset}_${model}" \
    sampler="${dataset}_${model}" \
    "$@"
}

# Solar
run solar       rnn         2025-07-16/17-55-58
run solar       arima       2025-07-27/14-47-17
run solar       transformer 2025-07-22/16-22-57

# Beijing
run beijing     rnn         2025-07-16/17-50-09 +clip_residuals=True
run beijing     arima       2025-07-24/04-12-06 +clip_residuals=True
run beijing     transformer 2025-07-22/16-19-56 +clip_residuals=True

# Exchange
run exchange    rnn         2025-08-25/14-38-06
run exchange    arima       2025-08-25/14-42-35
run exchange    transformer 2025-08-25/14-40-48

# ACEA (electricity load, Rome)
run elec        rnn         2025-09-01/11-44-56
run elec        arima       2025-09-01/11-57-39
run elec        transformer 2025-09-01/11-54-31
