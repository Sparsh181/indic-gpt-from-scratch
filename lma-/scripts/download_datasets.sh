#!/bin/bash
# ==============================================================================
# scripts/download_datasets.sh
# Downloads Hindi and Assamese dataset zips from Google Drive directly to Ada.
# ==============================================================================
set -e

echo "=== Step 1: Installing/verifying gdown ==="
pip install --quiet gdown

DATA_DIR="$HOME/lma_data"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "=== Step 2: Downloading Hindi dataset (hindi(2).zip) ==="
if [ ! -f "hindi.zip" ]; then
    gdown --id "10PKzLCL-7lEVCve3QMfCgnXZ7V695dhD" -O "hindi.zip"
else
    echo "[OK] hindi.zip already exists. Skipping."
fi

echo "=== Step 3: Downloading Assamese dataset (assamese_dataset.zip) ==="
if [ ! -f "assamese.zip" ]; then
    gdown --id "1M_R9-YZalx3yq0MuXARdeYFfLZ8uJKHV" -O "assamese.zip"
else
    echo "[OK] assamese.zip already exists. Skipping."
fi

echo "=== [SUCCESS] Both datasets downloaded to $DATA_DIR ==="
ls -lh "$DATA_DIR"
