"""
dataset.py

Reasoning dataset and collation logic for Phase 3 instruction and reasoning finetuning.
Formats (Context, Question, Target) pairs with target-only loss masking.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm


class ReasoningQADataset(Dataset):
    """
    Dataset for comparative and basic reasoning QA tasks.
    Each example contains:
      - Prompt: "तथ्य: ... प्रश्न: ... उत्तर:"
      - Target: "राहुल"
      - Shifted Causal LM input with prompt tokens masked by -100 in target labels.
    """

    def __init__(
        self,
        jsonl_path: str,
        sp_model_path: str,
        max_seq_len: int = 256,
    ):
        self.jsonl_path = Path(jsonl_path)
        self.max_seq_len = max_seq_len
        self.sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
        self.pad_id = self.sp.pad_id() if self.sp.pad_id() >= 0 else 0
        self.eos_id = self.sp.eos_id() if self.sp.eos_id() >= 0 else 3

        self.samples = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        prompt = item["full_prompt"]
        target = item["target"]

        # Encode prompt and target
        prompt_ids = self.sp.encode_as_ids(prompt)
        # Target tokenized with a leading space for subword continuity
        target_ids = self.sp.encode_as_ids(" " + target) + [self.eos_id]

        full_ids = prompt_ids + target_ids

        # Truncate if exceeding max_seq_len + 1
        if len(full_ids) > self.max_seq_len + 1:
            full_ids = full_ids[: self.max_seq_len + 1]

        # Shift for causal LM:
        # x: [t_0, t_1, ..., t_{T-1}]
        # y: [t_1, t_2, ..., t_T]
        input_ids = full_ids[:-1]
        target_labels = full_ids[1:]

        # Mask prompt tokens with -100 so loss is computed ONLY on target prediction
        prompt_len = len(prompt_ids)
        # Up to prompt_len - 1 in shifted targets belong to the prompt
        mask_len = min(prompt_len - 1, len(target_labels))
        for i in range(mask_len):
            target_labels[i] = -100

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "target_labels": torch.tensor(target_labels, dtype=torch.long),
            "category": item.get("category", "general"),
            "full_prompt": prompt,
            "target": target,
        }


def collate_reasoning_fn(batch: List[Dict[str, Any]], pad_id: int = 0) -> Dict[str, Any]:
    """
    Collate function to dynamically pad batches to the longest sequence in the batch.
    """
    max_len = max(item["input_ids"].size(0) for item in batch)

    batch_input_ids = []
    batch_targets = []
    categories = []
    prompts = []
    targets_text = []

    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_len = max_len - seq_len

        # Pad input_ids with pad_id
        if pad_len > 0:
            padded_x = torch.cat([item["input_ids"], torch.full((pad_len,), pad_id, dtype=torch.long)])
            padded_y = torch.cat([item["target_labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        else:
            padded_x = item["input_ids"]
            padded_y = item["target_labels"]

        batch_input_ids.append(padded_x)
        batch_targets.append(padded_y)
        categories.append(item["category"])
        prompts.append(item["full_prompt"])
        targets_text.append(item["target"])

    return {
        "input_ids": torch.stack(batch_input_ids, dim=0),
        "target_labels": torch.stack(batch_targets, dim=0),
        "categories": categories,
        "prompts": prompts,
        "targets": targets_text,
    }


def get_reasoning_dataloaders(
    lang: str,
    sp_model_path: str,
    batch_size: int = 16,
    max_seq_len: int = 256,
    data_dir: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Constructs PyTorch DataLoaders for Train, Validation, and Test splits.
    """
    root = Path(data_dir) if data_dir else (Path(__file__).resolve().parent.parent.parent / lang / "reasoning")
    train_file = root / "train.jsonl"
    val_file = root / "val.jsonl"
    test_file = root / "test.jsonl"

    sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
    pad_id = sp.pad_id() if sp.pad_id() >= 0 else 0

    train_ds = ReasoningQADataset(str(train_file), sp_model_path, max_seq_len=max_seq_len)
    val_ds = ReasoningQADataset(str(val_file), sp_model_path, max_seq_len=max_seq_len)
    test_ds = ReasoningQADataset(str(test_file), sp_model_path, max_seq_len=max_seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_reasoning_fn(b, pad_id=pad_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_reasoning_fn(b, pad_id=pad_id),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_reasoning_fn(b, pad_id=pad_id),
    )

    return train_loader, val_loader, test_loader
