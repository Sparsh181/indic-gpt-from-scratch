#!/bin/bash
#SBATCH -A research
#SBATCH -p uall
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

PROJECT_DIR="$HOME/individual-project-Sparsh181/lma-"
DATA_DIR="$HOME/lma_data"
SCRATCH_DIR="/ssd_scratch/${USER}/lma_scratch"

mkdir -p "$SCRATCH_DIR"
cd "$SCRATCH_DIR"

# 1. Unpack datasets to node-local scratch (if not already unpacked)
if [ ! -d "hindi_unpacked" ]; then
    echo "Unpacking Hindi dataset to /ssd_scratch..."
    mkdir -p hindi_unpacked
    unzip -q -o "$DATA_DIR/hindi.zip" -d hindi_unpacked/
fi

if [ ! -d "assamese_unpacked" ]; then
    echo "Unpacking Assamese dataset to /ssd_scratch..."
    mkdir -p assamese_unpacked
    unzip -q -o "$DATA_DIR/assamese.zip" -d assamese_unpacked/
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
python src/train/train.py --lang hindi --max_steps 50000 --batch_size 32

# 5. Train Model L (Assamese)
echo "=========================================================="
echo "2. Training Assamese Model L (50,000 steps)..."
echo "=========================================================="
python src/train/train.py --lang assamese --max_steps 50000 --batch_size 32

# 6. (Optional Bonus) Train Hindi Ablation Model
echo "=========================================================="
echo "3. (Optional Bonus) Training Hindi Ablation Model..."
echo "=========================================================="
python src/train/train.py --lang hindi --no_pos_emb --max_steps 50000 --batch_size 32 --output_dir models/hindi_ablation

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
