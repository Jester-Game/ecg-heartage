#!/usr/bin/env bash
# Fetch PTB-XL (metadata + 100 Hz waveforms) from PhysioNet.
#
# Two paths:
#   - wget present  -> pull only records100/, the smaller 100 Hz subset.
#   - wget absent   -> curl the official zip (~1.7 GB, includes records500 we do not need)
#                      and extract. macOS ships curl but not wget, so this is the usual path.
set -euo pipefail

BASE="https://physionet.org/files/ptb-xl/1.0.3"
ZIP_URL="https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/ptbxl"
mkdir -p "$DATA_DIR"

echo "==> Destination: $DATA_DIR"

if [ -d "$DATA_DIR/records100" ] && [ -f "$DATA_DIR/ptbxl_database.csv" ]; then
  echo "==> Already present, nothing to do."
  exit 0
fi

echo "==> Metadata"
curl -fL --retry 3 -C - -o "$DATA_DIR/ptbxl_database.csv" "$BASE/ptbxl_database.csv"
curl -fL --retry 3 -C - -o "$DATA_DIR/scp_statements.csv" "$BASE/scp_statements.csv"

if command -v wget >/dev/null 2>&1; then
  echo "==> Waveforms via wget (100 Hz subset only)"
  wget -r -N -c -np -q --show-progress -nH --cut-dirs=4 -P "$DATA_DIR" "$BASE/records100/"
else
  echo "==> wget not found; falling back to the full zip (~1.7 GB)"
  ZIP="$DATA_DIR/ptbxl.zip"
  curl -fL --retry 3 -C - -o "$ZIP" "$ZIP_URL"
  echo "==> Extracting records100"
  unzip -q -o "$ZIP" -d "$DATA_DIR/_unz"
  INNER="$(find "$DATA_DIR/_unz" -maxdepth 1 -mindepth 1 -type d | head -1)"
  mv "$INNER/records100" "$DATA_DIR/records100"
  [ -f "$INNER/ptbxl_database.csv" ] && cp "$INNER/ptbxl_database.csv" "$DATA_DIR/"
  [ -f "$INNER/scp_statements.csv" ] && cp "$INNER/scp_statements.csv" "$DATA_DIR/"
  rm -rf "$DATA_DIR/_unz" "$ZIP"
fi

echo "==> Done."
find "$DATA_DIR/records100" -name '*.hea' | wc -l | xargs echo "header files found:"
