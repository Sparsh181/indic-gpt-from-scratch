#!/bin/bash
# ==============================================================================
# scripts/setup_ada_symlinks.sh
# 
# Helper script to unpack datasets and create symbolic links on Ada HPC.
# Works with datasets placed in /ssd_scratch/${USER}/lma_scratch, ~/lma_data,
# or any custom directory passed as an argument.
# ==============================================================================
set -e

# Determine repository root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=========================================================="
echo " Ada Dataset Symlink Setup"
echo " Repository Root: $REPO_ROOT"
echo "=========================================================="

# 1. Determine dataset storage location
DATA_DIR="$1"

if [ -z "$DATA_DIR" ]; then
    if [ -d "/share1/${USER}/lma_data" ]; then
        DATA_DIR="/share1/${USER}/lma_data"
    elif [ -d "/ssd_scratch/${USER}/lma_scratch" ]; then
        DATA_DIR="/ssd_scratch/${USER}/lma_scratch"
    elif [ -d "/share1/${USER}" ]; then
        DATA_DIR="/share1/${USER}/lma_data"
        mkdir -p "$DATA_DIR"
    elif [ -d "$HOME/lma_data" ]; then
        DATA_DIR="$HOME/lma_data"
    elif [ -d "/ssd_scratch/${USER}" ]; then
        DATA_DIR="/ssd_scratch/${USER}/lma_scratch"
        mkdir -p "$DATA_DIR"
    else
        DATA_DIR="$HOME/lma_data"
        mkdir -p "$DATA_DIR"
    fi
fi

echo "Using dataset base directory: $DATA_DIR"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

# 2. Check if datasets need to be downloaded or unpacked
if [ ! -d "hindi_unpacked" ] && [ ! -d "data/hindi" ]; then
    HINDI_ARCHIVE=""
    if [ -f "hindi.zip" ]; then
        HINDI_ARCHIVE="hindi.zip"
    elif [ -f "hindi_dataset.zip" ]; then
        HINDI_ARCHIVE="hindi_dataset.zip"
    fi

    if [ -n "$HINDI_ARCHIVE" ]; then
        echo "Found $HINDI_ARCHIVE. Selectively unpacking cleaned data..."
        mkdir -p hindi_unpacked
        unzip -q -o "$HINDI_ARCHIVE" "*/cleaned/*" "*/tokenizers/*" -d hindi_unpacked/ 2>/dev/null || unzip -q -o "$HINDI_ARCHIVE" -d hindi_unpacked/
    else
        echo "[WARNING] Hindi archive (hindi.zip or hindi_dataset.zip) not found in $DATA_DIR."
        echo "Run 'bash scripts/download_datasets.sh' to download it."
    fi
fi

if [ ! -d "assamese_unpacked" ] && [ ! -d "data/assamese" ]; then
    AS_ARCHIVE=""
    if [ -f "assamese.zip" ]; then
        AS_ARCHIVE="assamese.zip"
    elif [ -f "assamese_dataset.zip" ]; then
        AS_ARCHIVE="assamese_dataset.zip"
    fi

    if [ -n "$AS_ARCHIVE" ]; then
        echo "Found $AS_ARCHIVE. Selectively unpacking cleaned data..."
        mkdir -p assamese_unpacked
        unzip -q -o "$AS_ARCHIVE" "*/cleaned/*" "*/tokenizers/*" -d assamese_unpacked/ 2>/dev/null || unzip -q -o "$AS_ARCHIVE" -d assamese_unpacked/
    else
        echo "[WARNING] Assamese archive (assamese.zip or assamese_dataset.zip) not found in $DATA_DIR."
        echo "Run 'bash scripts/download_datasets.sh' to download it."
    fi
fi

# 3. Dynamically discover cleaned and raw directories
echo "Locating dataset directories..."

# Hindi cleaned
HINDI_CLEANED=$(find "$DATA_DIR" -type d -path "*/hindi/cleaned" 2>/dev/null | head -n 1)
if [ -z "$HINDI_CLEANED" ]; then
    HINDI_CLEANED=$(find "$DATA_DIR/hindi_unpacked" -type d -name "cleaned" 2>/dev/null | head -n 1)
fi

# Hindi raw
HINDI_RAW=$(find "$DATA_DIR" -type d -path "*/hindi/raw" 2>/dev/null | head -n 1)
if [ -z "$HINDI_RAW" ]; then
    HINDI_RAW=$(find "$DATA_DIR/hindi_unpacked" -type d -name "raw" 2>/dev/null | head -n 1)
fi

# Assamese cleaned
ASSAMESE_CLEANED=$(find "$DATA_DIR" -type d -path "*/assamese/cleaned" 2>/dev/null | head -n 1)
if [ -z "$ASSAMESE_CLEANED" ]; then
    ASSAMESE_CLEANED=$(find "$DATA_DIR/assamese_unpacked" -type d -name "cleaned" 2>/dev/null | head -n 1)
fi

# Assamese raw
ASSAMESE_RAW=$(find "$DATA_DIR" -type d -path "*/assamese/raw" 2>/dev/null | head -n 1)
if [ -z "$ASSAMESE_RAW" ]; then
    ASSAMESE_RAW=$(find "$DATA_DIR/assamese_unpacked" -type d -name "raw" 2>/dev/null | head -n 1)
fi

# 4. Create or update symlinks in the repository
cd "$REPO_ROOT"

echo "Creating symlinks in repository..."

# Hindi links
if [ -n "$HINDI_CLEANED" ] && [ -d "$HINDI_CLEANED" ]; then
    rm -f hindi/cleaned
    ln -sfn "$HINDI_CLEANED" hindi/cleaned
    echo "  [LINKED] hindi/cleaned -> $HINDI_CLEANED"
else
    echo "  [ERROR] Could not find Hindi cleaned dataset directory!"
fi

if [ -n "$HINDI_RAW" ] && [ -d "$HINDI_RAW" ]; then
    rm -f hindi/raw
    ln -sfn "$HINDI_RAW" hindi/raw
    echo "  [LINKED] hindi/raw -> $HINDI_RAW"
fi

# Assamese links
if [ -n "$ASSAMESE_CLEANED" ] && [ -d "$ASSAMESE_CLEANED" ]; then
    rm -f assamese/cleaned
    ln -sfn "$ASSAMESE_CLEANED" assamese/cleaned
    echo "  [LINKED] assamese/cleaned -> $ASSAMESE_CLEANED"
else
    echo "  [ERROR] Could not find Assamese cleaned dataset directory!"
fi

if [ -n "$ASSAMESE_RAW" ] && [ -d "$ASSAMESE_RAW" ]; then
    rm -f assamese/raw
    ln -sfn "$ASSAMESE_RAW" assamese/raw
    echo "  [LINKED] assamese/raw -> $ASSAMESE_RAW"
fi

# data root link
rm -f "$REPO_ROOT/data"
if [ -d "$DATA_DIR/data" ]; then
    ln -sfn "$DATA_DIR/data" "$REPO_ROOT/data"
    echo "  [LINKED] data -> $DATA_DIR/data"
else
    ln -sfn "$DATA_DIR" "$REPO_ROOT/data"
    echo "  [LINKED] data -> $DATA_DIR"
fi

# 5. Checkpoint (.pt) links
MODELS_SRC=""
if [ -d "$DATA_DIR/models" ]; then
    MODELS_SRC="$DATA_DIR/models"
elif [ -d "/share1/${USER}/lma_data/models" ]; then
    MODELS_SRC="/share1/${USER}/lma_data/models"
elif [ -d "/ssd_scratch/${USER}/lma_scratch/models" ]; then
    MODELS_SRC="/ssd_scratch/${USER}/lma_scratch/models"
fi

if [ -n "$MODELS_SRC" ]; then
    echo "Linking model checkpoints from $MODELS_SRC..."
    mkdir -p "$REPO_ROOT/models/hindi" "$REPO_ROOT/models/assamese"
    for pt in "$MODELS_SRC"/hindi/*.pt; do
        if [ -f "$pt" ]; then
            ln -sfn "$pt" "$REPO_ROOT/models/hindi/$(basename "$pt")"
            echo "  [LINKED] models/hindi/$(basename "$pt") -> $pt"
        fi
    done
    for pt in "$MODELS_SRC"/assamese/*.pt; do
        if [ -f "$pt" ]; then
            ln -sfn "$pt" "$REPO_ROOT/models/assamese/$(basename "$pt")"
            echo "  [LINKED] models/assamese/$(basename "$pt") -> $pt"
        fi
    done
fi

# Ensure hindi/model and assamese/model point to best_model.pt if present
mkdir -p "$REPO_ROOT/hindi/model" "$REPO_ROOT/assamese/model"
if [ -f "$REPO_ROOT/models/hindi/best_model.pt" ]; then
    ln -sfn "$REPO_ROOT/models/hindi/best_model.pt" "$REPO_ROOT/hindi/model/best_model.pt"
fi
if [ -f "$REPO_ROOT/models/assamese/best_model.pt" ]; then
    ln -sfn "$REPO_ROOT/models/assamese/best_model.pt" "$REPO_ROOT/assamese/model/best_model.pt"
fi

# 6. Verification
echo ""
echo "=========================================================="
echo " Verifying Dataset Splits & Checkpoints in Repository"
echo "=========================================================="

verify_file() {
    local label="$1"
    local filepath="$2"
    if [ -f "$filepath" ]; then
        local size
        size=$(du -sh "$filepath" 2>/dev/null | cut -f1)
        local lines
        lines=$(wc -l < "$filepath" 2>/dev/null | tr -d ' ' || echo "binary")
        echo "  [OK] $label ($size, $lines lines)"
    else
        echo "  [MISSING] $label (File not found at $filepath)"
    fi
}

verify_file "Hindi Train Split        " "$REPO_ROOT/hindi/cleaned/train.txt"
verify_file "Hindi Val Split          " "$REPO_ROOT/hindi/cleaned/val.txt"
verify_file "Hindi Test Split         " "$REPO_ROOT/hindi/cleaned/test.txt"
verify_file "Assamese Train Split     " "$REPO_ROOT/assamese/cleaned/train.txt"
verify_file "Assamese Val Split       " "$REPO_ROOT/assamese/cleaned/val.txt"
verify_file "Assamese Test Split      " "$REPO_ROOT/assamese/cleaned/test.txt"
verify_file "Hindi Pretrained Model   " "$REPO_ROOT/models/hindi/best_model.pt"
verify_file "Assamese Pretrained Model" "$REPO_ROOT/models/assamese/best_model.pt"

echo "=========================================================="
echo " Symlink setup complete!"
echo "=========================================================="
