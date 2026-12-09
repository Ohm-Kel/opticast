#!/usr/bin/env bash
# Download the M5 competition files from Kaggle into data/raw/.
# Prerequisites: accept the competition rules on
#   https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules
# and save your API token to ~/.kaggle/kaggle.json (chmod 600).
set -euo pipefail

RAW_DIR="${OPTICAST_DATA_DIR:-data}/raw"
COMPETITION="m5-forecasting-accuracy"
NEEDED=(sales_train_evaluation.csv calendar.csv sell_prices.csv)

if [[ ! -f "${HOME}/.kaggle/kaggle.json" && -z "${KAGGLE_USERNAME:-}" ]]; then
  echo "error: no Kaggle token. Save it to ~/.kaggle/kaggle.json or set KAGGLE_USERNAME/KAGGLE_KEY." >&2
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
