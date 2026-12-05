#!/usr/bin/env python3
"""
Hindi Pretraining Entrypoint
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.train.train import main

if __name__ == "__main__":
    if "--lang" not in sys.argv:
        sys.argv.extend(["--lang", "hindi"])
    main()
