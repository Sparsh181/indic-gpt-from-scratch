"""
collect_assamese_downloaded.py

Streams Assamese text from IndicCorp v2 instead of downloading full files --
avoids the non-streaming loader pulling large per-language files (e.g. a
~16GB Bengali file) before filtering to just Assamese.
"""
import os
from datasets import load_dataset

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "assamese", "raw")
os.makedirs(OUT_DIR, exist_ok=True)


def existing_line_count(path):
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def collect_indiccorp_v2_streaming(max_docs=None):
    out_path = os.path.join(OUT_DIR, "indiccorp_v2_as.txt")
    already = existing_line_count(out_path)
    print(f"Resuming: {already:,} lines already written, will skip that many.")

    ds = load_dataset("ai4bharat/IndicCorpV2", "indiccorp_v2", split="asm_Beng", streaming=True)

    mode = "a" if already else "w"
    n, skipped = 0, 0
    with open(out_path, mode, encoding="utf-8") as f:
        for row in ds:
            if skipped < already:
                skipped += 1
                continue
            text = row["text"].strip().replace("\n", " ")
            if text:
                f.write(text + "\n")
                n += 1
            if n % 20000 == 0 and n > 0:
                f.flush()
                print(f"  ...wrote {already + n:,} total lines so far")
            if max_docs and n >= max_docs:
                break
    print(f"Done. Wrote {n:,} new lines ({already + n:,} total) to {out_path}")


if __name__ == "__main__":
    collect_indiccorp_v2_streaming(max_docs=None)
