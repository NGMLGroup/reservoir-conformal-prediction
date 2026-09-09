#!/bin/bash
# Reproduce the ResCQR (quantile-regression variant) results for every
# dataset / base model.
#
# The pre-trained base models and their residuals are bundled under logs/base/,
# so this script runs as-is. To use your own runs, point LOGS at the directory
# produced by run_base_model.py, e.g.
#   LOGS=/my/logs/base ./run_rexcp_qr.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$HERE")"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

LOGS="${LOGS:-$HERE/logs/base}"
cd "$HERE"

run () {  # run <dataset> <model> <run_dir> <conformal_predictor_config>
  local dataset="$1" model="$2" run_dir="$3" cp_cfg="$4"
  echo "=== ResCQR | ${dataset} / ${model} ==="
  python run_RExCP_qr.py \
    src_dir="${LOGS}/${dataset}/${model}/${run_dir}" \
    dataset="${dataset}" \
    add_exogenous=True \
    conformal_predictor="${cp_cfg}"
}

# Beijing
run beijing  rnn         2025-07-16/17-50-09 rexcp_qr_beijing_rnn_emb
run beijing  arima       2025-07-24/04-12-06 rexcp_qr_beijing_arima_emb
run beijing  transformer 2025-07-22/16-19-56 rexcp_qr_beijing_transformer_emb

# Solar
run solar    rnn         2025-07-16/17-55-58 rexcp_qr_solar_rnn_emb
run solar    arima       2025-07-27/14-47-17 rexcp_qr_solar_arima_emb
run solar    transformer 2025-07-22/16-22-57 rexcp_qr_solar_transformer_emb

# ACEA (electricity load, Rome)
run elec     rnn         2025-09-01/11-44-56 rexcp_qr_elec_rnn
run elec     arima       2025-09-01/11-57-39 rexcp_qr_elec_arima
run elec     transformer 2025-09-01/11-54-31 rexcp_qr_elec_transformer

# Exchange
run exchange rnn         2025-08-25/14-38-06 rexcp_qr_exchange_rnn_delay7
run exchange arima       2025-08-25/14-42-35 rexcp_qr_exchange_arima_delay7
run exchange transformer 2025-08-25/14-40-48 rexcp_qr_exchange_transformer_delay7
