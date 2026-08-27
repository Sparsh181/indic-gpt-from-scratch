#!/usr/bin/env python3
"""
Assamese Evaluation Entrypoint
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.evaluate import main

if __name__ == "__main__":
    if "--lang" not in sys.argv:
        sys.argv.extend(["--lang", "assamese"])
    main()
