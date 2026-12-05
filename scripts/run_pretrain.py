#!/usr/bin/env python3
"""
run_pretrain.py

Master pretraining runner for Model H (Hindi) and Model L (Assamese).

Usage:
    python scripts/run_pretrain.py --lang hindi --max_steps 10000
    python scripts/run_pretrain.py --lang assamese --max_steps 10000
    python scripts/run_pretrain.py --lang both --max_steps 10000
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: str):
    print(f"\n[EXEC] {cmd}")
    res = subprocess.run(cmd, shell=True, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        print(f"[!] Error running command: {cmd}")
        sys.exit(res.returncode)


def main():
    parser = argparse.ArgumentParser(description="Run Pretraining for Monolingual Transformer Models")
    parser.add_argument("--lang", type=str, default="both", choices=["hindi", "assamese", "both"], help="Language to train")
    parser.add_argument("--max_steps", type=int, default=10000, help="Max steps per model")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=6e-4, help="Learning rate")
    parser.add_argument("--eval_interval", type=int, default=500, help="Eval interval")
    parser.add_argument("--save_interval", type=int, default=1000, help="Checkpoint save interval")
    parser.add_argument("--streaming", action="store_true", help="Use streaming dataset")
    args = parser.parse_args()

    langs = ["hindi", "assamese"] if args.lang == "both" else [args.lang]

    for lang in langs:
        print("\n" + "#" * 70)
        print(f"STARTING PRETRAINING: {lang.upper()}")
        print("#" * 70)
        cmd = (
            f"python src/train/train.py "
            f"--lang {lang} "
            f"--max_steps {args.max_steps} "
            f"--batch_size {args.batch_size} "
            f"--learning_rate {args.learning_rate} "
            f"--eval_interval {args.eval_interval} "
            f"--save_interval {args.save_interval} "
        )
        if args.streaming:
            cmd += " --streaming"
        run_cmd(cmd)

    print("\n" + "=" * 70)
    print("ALL PRETRAINING RUNS COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
