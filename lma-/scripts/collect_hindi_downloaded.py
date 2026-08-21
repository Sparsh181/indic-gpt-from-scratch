"""
collect_hindi_downloaded.py

Pulls the FULL Hindi Wikipedia + IndicCorp v2 hin_Deva split. No caps.
Resumable: if interrupted, counts lines already written and skips that many
rows on restart instead of redoing work.
"""
import os
from datasets import load_dataset

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "hindi", "raw")
os.makedirs(OUT_DIR, exist_ok=True)


def existing_line_count(path):
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def dump_to_txt(dataset, text_field, out_path, flush_every=50000):
    already = existing_line_count(out_path)
    print(f"Resuming '{out_path}': {already:,} lines already written, skipping that many rows.")
    mode = "a" if already else "w"
    n = 0
    skipped = 0
    with open(out_path, mode, encoding="utf-8") as f:
        for row in dataset:
            if skipped < already:
                skipped += 1
                continue
            text = row[text_field].strip().replace("\n", " ")
            if text:
                f.write(text + "\n")
                n += 1
            if n % flush_every == 0 and n > 0:
                f.flush()
                print(f"  ...wrote {already + n:,} total lines so far")
    print(f"Done. Wrote {n:,} new lines ({already + n:,} total) to {out_path}")


def collect_wikipedia():
    ds = load_dataset("wikimedia/wikipedia", "20231101.hi", split="train")
    dump_to_txt(ds, "text", os.path.join(OUT_DIR, "wikipedia_hi.txt"))


def collect_indiccorp_v2():
    ds = load_dataset("ai4bharat/IndicCorpV2", "indiccorp_v2", split="hin_Deva")
    dump_to_txt(ds, "text", os.path.join(OUT_DIR, "indiccorp_v2_hi.txt"))


if __name__ == "__main__":
    collect_wikipedia()
    collect_indiccorp_v2()
