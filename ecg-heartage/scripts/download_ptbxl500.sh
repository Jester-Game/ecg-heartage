#!/usr/bin/env bash
# Fetch the 500 Hz waveforms. We originally kept only records100 and deleted the zip, so this
# re-downloads it. Worth the bandwidth: at 100 Hz a QRS complex spans only ~8-10 samples, so the
# fine morphology that carries age and sex information may simply not be resolved.
set -euo pipefail
ZIP_URL="https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/ptbxl"
[ -d "$DATA_DIR/records500" ] && { echo "records500 already present"; exit 0; }
ZIP="$DATA_DIR/ptbxl500.zip"
curl -fL --retry 5 -C - --silent --show-error -o "$ZIP" "$ZIP_URL"
unzip -q -o "$ZIP" -d "$DATA_DIR/_unz500"
INNER="$(find "$DATA_DIR/_unz500" -maxdepth 1 -mindepth 1 -type d | head -1)"
mv "$INNER/records500" "$DATA_DIR/records500"
rm -rf "$DATA_DIR/_unz500" "$ZIP"
echo "records500 ready: $(find "$DATA_DIR/records500" -name '*.hea' | wc -l | tr -d ' ') records"
