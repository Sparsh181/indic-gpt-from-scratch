#!/usr/bin/env python3
"""
run_eval.py

Master evaluation runner for Model H and Model L.
Executes intrinsic LM metrics, generation quality across temperatures, and attention analysis.

Usage:
    python scripts/run_eval.py --lang hindi
    python scripts/run_eval.py --lang assamese
    python scripts/run_eval.py --lang both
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
    parser = argparse.ArgumentParser(description="Run Evaluation for Monolingual Transformer Models")
    parser.add_argument("--lang", type=str, default="both", choices=["hindi", "assamese", "both"], help="Language to evaluate")
    parser.add_argument("--checkpoint_dir", type=str, default="models", help="Base directory for checkpoints")
    args = parser.parse_args()

    langs = ["hindi", "assamese"] if args.lang == "both" else [args.lang]

    for lang in langs:
        print("\n" + "#" * 70)
        print(f"RUNNING EVALUATION: {lang.upper()}")
        print("#" * 70)
        ckpt_path = Path(args.checkpoint_dir) / lang / "best_model.pt"
        ckpt_arg = f"--checkpoint {ckpt_path}" if ckpt_path.exists() else ""
        cmd = f"python src/eval/evaluate.py --lang {lang} {ckpt_arg}"
        run_cmd(cmd)

    print("\n" + "=" * 70)
    print("ALL EVALUATIONS COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
