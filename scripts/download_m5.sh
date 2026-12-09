#!/usr/bin/env bash
# Download the M5 competition files from Kaggle into data/raw/.
# Prerequisites: accept the competition rules on
#   https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules
# and authenticate in one of these ways:
#   - new API token (starts with KGAT_): save it to ~/.kaggle/access_token (chmod 600)
#     or export KAGGLE_API_TOKEN=...
#   - legacy key file: ~/.kaggle/kaggle.json, or KAGGLE_USERNAME + KAGGLE_KEY
set -euo pipefail

RAW_DIR="${OPTICAST_DATA_DIR:-data}/raw"
COMPETITION="m5-forecasting-accuracy"
NEEDED=(sales_train_evaluation.csv calendar.csv sell_prices.csv)

if [[ ! -f "${HOME}/.kaggle/access_token" && -z "${KAGGLE_API_TOKEN:-}" \
      && ! -f "${HOME}/.kaggle/kaggle.json" && -z "${KAGGLE_USERNAME:-}" ]]; then
  echo "error: no Kaggle credentials. Save your KGAT_ token to ~/.kaggle/access_token" >&2
  echo "       (or export KAGGLE_API_TOKEN), or use a legacy ~/.kaggle/kaggle.json." >&2
  exit 1
fi
if ! command -v kaggle >/dev/null 2>&1; then
  echo "error: kaggle CLI not found. Run: uv tool install kaggle" >&2
  exit 1
fi

mkdir -p "${RAW_DIR}"
if ! kaggle competitions download -c "${COMPETITION}" -p "${RAW_DIR}"; then
  echo "error: download failed. Have you accepted the competition rules on Kaggle?" >&2
  exit 1
fi
unzip -o -q "${RAW_DIR}/${COMPETITION}.zip" -d "${RAW_DIR}"
rm -f "${RAW_DIR}/${COMPETITION}.zip"

for file in "${NEEDED[@]}"; do
  [[ -f "${RAW_DIR}/${file}" ]] || { echo "error: ${file} missing after unzip" >&2; exit 1; }
done
echo "ok: M5 files in ${RAW_DIR}"
