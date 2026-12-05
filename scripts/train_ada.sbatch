#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --job-name=lma_train
#SBATCH --output=train_%j.log

set -e

echo "=========================================================="
echo "Starting LMA Pretraining on node: $(hostname)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"
echo "=========================================================="

# Activate Conda environment
source ~/.bashrc
conda activate lma 2>/dev/null || source activate lma 2>/dev/null || true

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
DATA_DIR="$HOME/lma_data"
SCRATCH_DIR="/ssd_scratch/${USER}/lma_scratch"

mkdir -p "$SCRATCH_DIR"
cd "$SCRATCH_DIR"

# 1. Unpack datasets to node-local scratch (if not already unpacked)
if [ ! -d "hindi_unpacked" ] || [ -z "$(ls -A hindi_unpacked 2>/dev/null)" ]; then
    echo "Unpacking Hindi dataset to /ssd_scratch..."
    mkdir -p hindi_unpacked
    if [ -f "$SCRATCH_DIR/hindi.zip" ] && [ $(stat -c%s "$SCRATCH_DIR/hindi.zip" 2>/dev/null || echo 0) -lt 10000000 ]; then
        rm -f "$SCRATCH_DIR/hindi.zip"
    fi
    if [ -f "$DATA_DIR/hindi.zip" ] && [ $(stat -c%s "$DATA_DIR/hindi.zip" 2>/dev/null || echo 0) -lt 10000000 ]; then
        rm -f "$DATA_DIR/hindi.zip"
    fi

    if [ -f "$SCRATCH_DIR/hindi.zip" ]; then
        unzip -q -o "$SCRATCH_DIR/hindi.zip" -d hindi_unpacked/
    elif [ -f "$DATA_DIR/hindi.zip" ]; then
        unzip -q -o "$DATA_DIR/hindi.zip" -d hindi_unpacked/
    else
        echo "Downloading hindi.zip directly to /ssd_scratch from Hugging Face..."
        wget -c -O "$SCRATCH_DIR/hindi.zip" "https://huggingface.co/datasets/sparks18/lma-hindi-dataset/resolve/main/hindi.zip" || \
        curl -L -o "$SCRATCH_DIR/hindi.zip" "https://huggingface.co/datasets/sparks18/lma-hindi-dataset/resolve/main/hindi.zip"
        unzip -q -o "$SCRATCH_DIR/hindi.zip" -d hindi_unpacked/
    fi
fi

if [ ! -d "assamese_unpacked" ] || [ -z "$(ls -A assamese_unpacked 2>/dev/null)" ]; then
    echo "Unpacking Assamese dataset to /ssd_scratch..."
    mkdir -p assamese_unpacked
    if [ -f "$SCRATCH_DIR/assamese.zip" ] && [ $(stat -c%s "$SCRATCH_DIR/assamese.zip" 2>/dev/null || echo 0) -lt 10000000 ]; then
        rm -f "$SCRATCH_DIR/assamese.zip"
    fi
    if [ -f "$DATA_DIR/assamese.zip" ] && [ $(stat -c%s "$DATA_DIR/assamese.zip" 2>/dev/null || echo 0) -lt 10000000 ]; then
        rm -f "$DATA_DIR/assamese.zip"
    fi

    if [ -f "$SCRATCH_DIR/assamese.zip" ]; then
        unzip -q -o "$SCRATCH_DIR/assamese.zip" -d assamese_unpacked/
    elif [ -f "$DATA_DIR/assamese.zip" ]; then
        unzip -q -o "$DATA_DIR/assamese.zip" -d assamese_unpacked/
    else
        echo "Downloading assamese.zip directly to /ssd_scratch via gdown..."
        pip install --quiet gdown
        gdown --id "1M_R9-YZalx3yq0MuXARdeYFfLZ8uJKHV" -O "$SCRATCH_DIR/assamese.zip"
        unzip -q -o "$SCRATCH_DIR/assamese.zip" -d assamese_unpacked/
    fi
fi

# 2. Dynamically locate the cleaned directories
HINDI_CLEANED=$(find "$SCRATCH_DIR/hindi_unpacked" -type d -path "*/hindi/cleaned" | head -n 1)
ASSAMESE_CLEANED=$(find "$SCRATCH_DIR/assamese_unpacked" -type d -path "*/assamese/cleaned" | head -n 1)

if [ -z "$HINDI_CLEANED" ]; then
    HINDI_CLEANED=$(find "$SCRATCH_DIR/hindi_unpacked" -type d -name "cleaned" | head -n 1)
fi
if [ -z "$ASSAMESE_CLEANED" ]; then
    ASSAMESE_CLEANED=$(find "$SCRATCH_DIR/assamese_unpacked" -type d -name "cleaned" | head -n 1)
fi

echo "Found Hindi cleaned data at: $HINDI_CLEANED"
echo "Found Assamese cleaned data at: $ASSAMESE_CLEANED"

# 3. Link cleaned data to the repository
cd "$PROJECT_DIR"
rm -f hindi/cleaned assamese/cleaned
ln -s "$HINDI_CLEANED" hindi/cleaned
ln -s "$ASSAMESE_CLEANED" assamese/cleaned

# 4. Train Model H (Hindi)
echo "=========================================================="
echo "1. Training Hindi Model H (50,000 steps)..."
echo "=========================================================="
python src/train/train.py --lang hindi --max_steps 50000 --batch_size 16 --grad_accum_steps 2

# 5. Train Model L (Assamese)
echo "=========================================================="
echo "2. Training Assamese Model L (50,000 steps)..."
echo "=========================================================="
python src/train/train.py --lang assamese --max_steps 50000 --batch_size 16 --grad_accum_steps 2

# 6. (Optional Bonus) Train Hindi Ablation Model
echo "=========================================================="
echo "3. (Optional Bonus) Training Hindi Ablation Model..."
echo "=========================================================="
python src/train/train.py --lang hindi --no_pos_emb --max_steps 50000 --batch_size 16 --grad_accum_steps 2 --output_dir models/hindi_ablation

echo "=========================================================="
echo "4. Running Full Evaluation on Trained Checkpoints..."
echo "=========================================================="
python src/eval/evaluate.py --lang hindi --checkpoint models/hindi/best_model.pt
python src/eval/evaluate.py --lang assamese --checkpoint models/assamese/best_model.pt

echo "=========================================================="
echo "5. Generating Final Publication Plots from Real Data..."
echo "=========================================================="
python scripts/generate_phase2_plots.py

echo "=========================================================="
echo "ALL TRAINING, EVALUATION, AND PLOTTING COMPLETED!"
echo "Checkpoints saved in: $PROJECT_DIR/models/"
echo "Real Plots saved in:  $PROJECT_DIR/report/figures/"
echo "=========================================================="
