#!/bin/bash
#SBATCH -A research
#SBATCH -p uall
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

PROJECT_DIR="$HOME/individual-project-Sparsh181/lma-"
DATA_DIR="$HOME/lma_data"
SCRATCH_DIR="/ssd_scratch/${USER}/lma_scratch"

mkdir -p "$SCRATCH_DIR"
cd "$SCRATCH_DIR"

if [ ! -d "assamese_unpacked" ]; then
    echo "Unpacking Assamese dataset to /ssd_scratch..."
    mkdir -p assamese_unpacked
    unzip -q -o "$DATA_DIR/assamese.zip" -d assamese_unpacked/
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
python src/train/train.py --lang assamese --max_steps 50000 --batch_size 32

echo "=========================================================="
echo "Running Evaluation on Assamese Checkpoint..."
echo "=========================================================="
python src/eval/evaluate.py --lang assamese --checkpoint models/assamese/best_model.pt

echo "=========================================================="
echo "ASSAMESE PRETRAINING & EVALUATION COMPLETE!"
echo "Saved checkpoint: $PROJECT_DIR/models/assamese/best_model.pt"
echo "=========================================================="
