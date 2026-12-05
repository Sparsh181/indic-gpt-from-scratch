"""
dataset.py

High-throughput dataset and data loading pipeline for Causal Language Modeling.
Features:
1. Tokenizer-backed text streaming and token packing.
2. Fast chunking into fixed context windows (max_seq_len + 1) where:
     input_ids = tokens[:-1]
     targets   = tokens[1:]
3. Memory-mapped numpy array support for fast multi-epoch training on massive datasets.
4. Validation and held-out test split sampling.
"""

import os
import random
import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader
import sentencepiece as spm
from typing import List, Optional, Tuple, Iterator
from pathlib import Path


class TextTokenDataset(Dataset):
    """
    In-memory / chunked token dataset for causal language modeling.
    Given a list of token IDs, slices into non-overlapping or sliding windows of length max_seq_len + 1.
    """

    def __init__(self, token_ids: List[int], max_seq_len: int = 512):
        self.max_seq_len = max_seq_len
        # Pack into chunks of length max_seq_len + 1
        chunk_size = max_seq_len + 1
        n_chunks = len(token_ids) // chunk_size
        if n_chunks == 0:
            # Pad if shorter than one chunk
            padded = token_ids + [0] * (chunk_size - len(token_ids))
            self.chunks = [padded]
        else:
            total_tokens = n_chunks * chunk_size
            self.chunks = [
                token_ids[i : i + chunk_size]
                for i in range(0, total_tokens, chunk_size)
            ]

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.chunks[idx]
        t = torch.tensor(chunk, dtype=torch.long)
        x = t[:-1]  # (max_seq_len,)
        y = t[1:]   # (max_seq_len,)
        return x, y


class StreamingTextDataset(IterableDataset):
    """
    Streaming Dataset for large-scale text files (e.g. 500M tokens).
    Reads lines iteratively, encodes them on-the-fly with SentencePiece, and yields packed batches.
    Avoids loading full 500M token corpus into RAM simultaneously.
    """

    def __init__(
        self,
        file_path: str,
        sp_model_path: str,
        max_seq_len: int = 512,
        shuffle_buffer: int = 10000,
        seed: int = 42,
    ):
        super().__init__()
        self.file_path = file_path
        self.sp_model_path = sp_model_path
        self.max_seq_len = max_seq_len
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.sp = spm.SentencePieceProcessor(model_file=sp_model_path)

    def _line_iterator(self) -> Iterator[str]:
        with open(self.file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        buffer = []
        token_stream = []
        chunk_size = self.max_seq_len + 1

        for line in self._line_iterator():
            tokens = self.sp.encode_as_ids(line)
            token_stream.extend(tokens)

            while len(token_stream) >= chunk_size:
                chunk = token_stream[:chunk_size]
                token_stream = token_stream[chunk_size:]
                buffer.append(chunk)

                if len(buffer) >= self.shuffle_buffer:
                    random.shuffle(buffer)
                    for item in buffer:
                        t = torch.tensor(item, dtype=torch.long)
                        yield t[:-1], t[1:]
                    buffer = []

        if buffer:
            random.shuffle(buffer)
            for item in buffer:
                t = torch.tensor(item, dtype=torch.long)
                yield t[:-1], t[1:]


def load_tokenized_split(
    file_path: str,
    sp_model_path: str,
    max_seq_len: int = 512,
    max_lines: Optional[int] = None,
) -> TextTokenDataset:
    """
    Loads and tokenizes a text file (such as val.txt or test.txt) into a TextTokenDataset.
    """
    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    all_tokens = []
    lines_read = 0

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                tokens = sp.encode_as_ids(line)
                all_tokens.extend(tokens)
                lines_read += 1
                if max_lines and lines_read >= max_lines:
                    break

    return TextTokenDataset(all_tokens, max_seq_len=max_seq_len)


def get_dataloaders(
    train_file: str,
    val_file: str,
    sp_model_path: str,
    max_seq_len: int = 512,
    batch_size: int = 32,
    num_workers: int = 2,
    max_val_lines: int = 50000,
    streaming_train: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Constructs training and validation DataLoaders.
    """
    if streaming_train:
        train_dataset = StreamingTextDataset(
            file_path=train_file,
            sp_model_path=sp_model_path,
            max_seq_len=max_seq_len,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_dataset = load_tokenized_split(
            file_path=train_file,
            sp_model_path=sp_model_path,
            max_seq_len=max_seq_len,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )

    val_dataset = load_tokenized_split(
        file_path=val_file,
        sp_model_path=sp_model_path,
        max_seq_len=max_seq_len,
        max_lines=max_val_lines,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader
