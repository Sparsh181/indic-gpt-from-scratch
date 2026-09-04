#!/bin/bash
#SBATCH -A research
#SBATCH -p uall
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=lma_hi
#SBATCH --output=train_hindi_%j.log

set -e

echo "=========================================================="
echo "Starting Hindi Pretraining on: $(hostname)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"
echo "=========================================================="

source ~/.bashrc
conda activate lma 2>/dev/null || source activate lma 2>/dev/null || true

PROJECT_DIR="$HOME/individual-project-Sparsh181/lma-"
DATA_DIR="$HOME/lma_data"
SCRATCH_DIR="/ssd_scratch/${USER}/lma_scratch"

mkdir -p "$SCRATCH_DIR"
cd "$SCRATCH_DIR"

if [ ! -d "hindi_unpacked" ]; then
    echo "Unpacking Hindi dataset to /ssd_scratch..."
    mkdir -p hindi_unpacked
    unzip -q -o "$DATA_DIR/hindi.zip" -d hindi_unpacked/
fi

HINDI_CLEANED=$(find "$SCRATCH_DIR/hindi_unpacked" -type d -path "*/hindi/cleaned" | head -n 1)
if [ -z "$HINDI_CLEANED" ]; then
    HINDI_CLEANED=$(find "$SCRATCH_DIR/hindi_unpacked" -type d -name "cleaned" | head -n 1)
fi

echo "Found Hindi cleaned data at: $HINDI_CLEANED"

cd "$PROJECT_DIR"
rm -f hindi/cleaned
ln -s "$HINDI_CLEANED" hindi/cleaned

echo "=========================================================="
echo "Training Hindi Model H (50,000 steps)..."
echo "=========================================================="
python src/train/train.py --lang hindi --max_steps 50000 --batch_size 32

echo "=========================================================="
echo "Running Evaluation on Hindi Checkpoint..."
echo "=========================================================="
python src/eval/evaluate.py --lang hindi --checkpoint models/hindi/best_model.pt

echo "=========================================================="
echo "HINDI PRETRAINING & EVALUATION COMPLETE!"
echo "Saved checkpoint: $PROJECT_DIR/models/hindi/best_model.pt"
echo "=========================================================="
