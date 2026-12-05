#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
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

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
DATA_DIR="$HOME/lma_data"
SCRATCH_DIR="/ssd_scratch/${USER}/lma_scratch"

mkdir -p "$SCRATCH_DIR"
cd "$SCRATCH_DIR"

if [ ! -d "hindi_unpacked" ] || [ -z "$(ls -A hindi_unpacked 2>/dev/null)" ]; then
    echo "Unpacking Hindi dataset to /ssd_scratch..."
    mkdir -p hindi_unpacked
    
    # Invalidate tiny corrupt files (e.g. gdown error pages or failed downloads < 10MB)
    if [ -f "$SCRATCH_DIR/hindi.zip" ] && [ $(stat -c%s "$SCRATCH_DIR/hindi.zip" 2>/dev/null || echo 0) -lt 10000000 ]; then
        rm -f "$SCRATCH_DIR/hindi.zip"
    fi
    if [ -f "$DATA_DIR/hindi.zip" ] && [ $(stat -c%s "$DATA_DIR/hindi.zip" 2>/dev/null || echo 0) -lt 10000000 ]; then
        rm -f "$DATA_DIR/hindi.zip"
    fi

    if [ -f "$SCRATCH_DIR/hindi.zip" ]; then
        echo "Using existing $SCRATCH_DIR/hindi.zip..."
        unzip -q -o "$SCRATCH_DIR/hindi.zip" -d hindi_unpacked/
    elif [ -f "$DATA_DIR/hindi.zip" ]; then
        echo "Using existing $DATA_DIR/hindi.zip..."
        unzip -q -o "$DATA_DIR/hindi.zip" -d hindi_unpacked/
    else
        echo "Downloading hindi.zip directly to /ssd_scratch from Hugging Face..."
        wget -c -O "$SCRATCH_DIR/hindi.zip" "https://huggingface.co/datasets/sparks18/lma-hindi-dataset/resolve/main/hindi.zip" || \
        curl -L -o "$SCRATCH_DIR/hindi.zip" "https://huggingface.co/datasets/sparks18/lma-hindi-dataset/resolve/main/hindi.zip"
        unzip -q -o "$SCRATCH_DIR/hindi.zip" -d hindi_unpacked/
    fi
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
python src/train/train.py --lang hindi --max_steps 50000 --batch_size 16 --grad_accum_steps 2

echo "=========================================================="
echo "Running Evaluation on Hindi Checkpoint..."
echo "=========================================================="
python src/eval/evaluate.py --lang hindi --checkpoint models/hindi/best_model.pt

echo "=========================================================="
echo "HINDI PRETRAINING & EVALUATION COMPLETE!"
echo "Saved checkpoint: $PROJECT_DIR/models/hindi/best_model.pt"
echo "=========================================================="
