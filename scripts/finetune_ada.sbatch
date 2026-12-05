#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=lma_finetune
#SBATCH --output=finetune_%j.log

set -e

echo "=========================================================="
echo "Starting LMA Phase 3 Finetuning on node: $(hostname)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"
echo "=========================================================="

# Activate Conda environment
source ~/.bashrc
conda activate lma 2>/dev/null || source activate lma 2>/dev/null || true

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_DIR"

# 1. Verify pretrained model checkpoints
echo "=== Step 1: Verifying pretrained checkpoints ==="
ls -lh models/hindi/best_model.pt models/assamese/best_model.pt

# 2. Verify synthetic reasoning data exists; generate if missing
echo "=== Step 2: Checking reasoning data ==="
if [ ! -f "hindi/reasoning/train.jsonl" ] || [ ! -f "assamese/reasoning/train.jsonl" ]; then
    echo "Generating programmatic synthetic reasoning datasets..."
    python scripts/generate_reasoning_data.py
fi

# 3. Finetune Hindi (Model H)
echo "=========================================================="
echo "3. Finetuning Hindi Model H (600 steps)..."
echo "=========================================================="
python scripts/run_finetune_reasoning.py --lang hindi --max_steps 600 --batch_size 16 --learning_rate 1.5e-4

# 4. Finetune Assamese (Model L)
echo "=========================================================="
echo "4. Finetuning Assamese Model L (600 steps)..."
echo "=========================================================="
python scripts/run_finetune_reasoning.py --lang assamese --max_steps 600 --batch_size 16 --learning_rate 1.5e-4

# 5. Evaluate Reasoning Benchmarks (Pretrained vs Finetuned)
echo "=========================================================="
echo "5. Evaluating Reasoning Benchmarks..."
echo "=========================================================="
python scripts/evaluate_reasoning.py --lang both

# 6. Comparative Attention Analysis
echo "=========================================================="
echo "6. Running Comparative Attention Analysis..."
echo "=========================================================="
python scripts/compare_attention_reasoning.py --lang both

# 7. Generate Publication Plots
echo "=========================================================="
echo "7. Generating Phase 3 Plots..."
echo "=========================================================="
python scripts/generate_phase3_plots.py

echo "=========================================================="
echo "PHASE 3 PIPELINE COMPLETED SUCCESSFULLY ON ADA!"
echo "=========================================================="
