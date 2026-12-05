#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=lma_as
#SBATCH --output=train_assamese_%j.log

set -e

echo "=========================================================="
echo "Starting Assamese Pretraining on: $(hostname)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"
echo "=========================================================="

source ~/.bashrc
conda activate lma 2>/dev/null || source activate lma 2>/dev/null || true

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
DATA_DIR="$HOME/lma_data"
SCRATCH_DIR="/ssd_scratch/${USER}/lma_scratch"

mkdir -p "$SCRATCH_DIR"
cd "$SCRATCH_DIR"

if [ ! -d "assamese_unpacked" ] || [ -z "$(ls -A assamese_unpacked 2>/dev/null)" ]; then
    echo "Unpacking Assamese dataset to /ssd_scratch..."
    mkdir -p assamese_unpacked
    
    # Invalidate tiny corrupt files (e.g. gdown error pages or failed downloads < 10MB)
    if [ -f "$SCRATCH_DIR/assamese.zip" ] && [ $(stat -c%s "$SCRATCH_DIR/assamese.zip" 2>/dev/null || echo 0) -lt 10000000 ]; then
        rm -f "$SCRATCH_DIR/assamese.zip"
    fi
    if [ -f "$DATA_DIR/assamese.zip" ] && [ $(stat -c%s "$DATA_DIR/assamese.zip" 2>/dev/null || echo 0) -lt 10000000 ]; then
        rm -f "$DATA_DIR/assamese.zip"
    fi

    if [ -f "$SCRATCH_DIR/assamese.zip" ]; then
        echo "Using existing $SCRATCH_DIR/assamese.zip..."
        unzip -q -o "$SCRATCH_DIR/assamese.zip" -d assamese_unpacked/
    elif [ -f "$DATA_DIR/assamese.zip" ]; then
        echo "Using existing $DATA_DIR/assamese.zip..."
        unzip -q -o "$DATA_DIR/assamese.zip" -d assamese_unpacked/
    else
        echo "Downloading assamese.zip directly to /ssd_scratch via gdown..."
        pip install --quiet gdown
        gdown --id "1M_R9-YZalx3yq0MuXARdeYFfLZ8uJKHV" -O "$SCRATCH_DIR/assamese.zip"
        unzip -q -o "$SCRATCH_DIR/assamese.zip" -d assamese_unpacked/
    fi
fi

ASSAMESE_CLEANED=$(find "$SCRATCH_DIR/assamese_unpacked" -type d -path "*/assamese/cleaned" | head -n 1)
if [ -z "$ASSAMESE_CLEANED" ]; then
    ASSAMESE_CLEANED=$(find "$SCRATCH_DIR/assamese_unpacked" -type d -name "cleaned" | head -n 1)
fi

echo "Found Assamese cleaned data at: $ASSAMESE_CLEANED"

cd "$PROJECT_DIR"
rm -f assamese/cleaned
ln -s "$ASSAMESE_CLEANED" assamese/cleaned

echo "=========================================================="
echo "Training Assamese Model L (50,000 steps)..."
echo "=========================================================="
python src/train/train.py --lang assamese --max_steps 50000 --batch_size 16 --grad_accum_steps 2

echo "=========================================================="
echo "Running Evaluation on Assamese Checkpoint..."
echo "=========================================================="
python src/eval/evaluate.py --lang assamese --checkpoint models/assamese/best_model.pt

echo "=========================================================="
echo "ASSAMESE PRETRAINING & EVALUATION COMPLETE!"
echo "Saved checkpoint: $PROJECT_DIR/models/assamese/best_model.pt"
echo "=========================================================="
