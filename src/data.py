"""Data loading, preprocessing, dataset, and collator."""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

from .config import CFG


def find_file(directory, filename):
    """Recursively find a file in directory tree."""
    for root, dirs, files in os.walk(directory):
        if filename in files:
            return os.path.join(root, filename)
    return None


def oversample_rare_classes(df, label_cols, min_count):
    """Duplicate rare class samples to reach minimum count."""
    oversampled = [df]
    for col in label_cols:
        pos_df = df[df[col] == 1]
        n_pos = len(pos_df)
        if 0 < n_pos < min_count:
            for _ in range((min_count // n_pos) - 1):
                oversampled.append(pos_df)
    result = pd.concat(oversampled, ignore_index=True)
    return result.sample(frac=1, random_state=CFG.seed).reset_index(drop=True)


def load_and_preprocess():
    """Load data, balance classes, create train/val split."""
    train_path = find_file(CFG.data_dir, "train.csv")
    test_path = find_file(CFG.data_dir, "test.csv")
    print(f"[DATA] Loading from: {train_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    label_cols = [c for c in train_df.columns if c not in ["id", "comment"]]
    print(f"[DATA] {len(label_cols)} labels, Train: {train_df.shape}, Test: {test_df.shape}")

    # Clean text
    train_df["comment"] = train_df["comment"].fillna("").astype(str).str.strip()
    test_df["comment"] = test_df["comment"].fillna("").astype(str).str.strip()
    train_df = train_df[train_df["comment"].str.len() > 0].reset_index(drop=True)

    # Balance positive/negative samples
    has_label = train_df[label_cols].sum(axis=1) > 0
    pos_df = train_df[has_label]
    neg_df = train_df[~has_label]
    n_neg_keep = int(len(pos_df) * CFG.neg_ratio)
    neg_sample = neg_df.sample(n=min(n_neg_keep, len(neg_df)), random_state=CFG.seed)

    balanced_df = pd.concat([pos_df, neg_sample], ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=CFG.seed).reset_index(drop=True)
    print(f"[DATA] Balanced: {len(balanced_df)} (pos={len(pos_df)}, neg={len(neg_sample)})")

    # Stratified train/val split
    strat_labels = balanced_df[label_cols].sum(axis=1).clip(upper=1).values
    train_idx, val_idx = train_test_split(
        range(len(balanced_df)), test_size=CFG.val_size,
        random_state=CFG.seed, stratify=strat_labels,
    )
    train_split = balanced_df.iloc[train_idx].reset_index(drop=True)
    val_split = balanced_df.iloc[val_idx].reset_index(drop=True)

    # Oversample rare classes
    train_split = oversample_rare_classes(train_split, label_cols, CFG.min_class_oversample)
    print(f"[DATA] Train: {len(train_split)} (after oversampling), Val: {len(val_split)}")

    return train_split, val_split, test_df, label_cols


class ComplaintDataset(Dataset):
    """Tokenized dataset for Thai complaint texts."""

    def __init__(self, df, label_cols, tokenizer, max_length, is_test=False):
        self.texts = df["comment"].values
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_test = is_test
        self.labels = None if is_test else df[label_cols].values.astype(np.float32)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx], truncation=True, max_length=self.max_length,
            add_special_tokens=True, return_attention_mask=True, return_token_type_ids=False,
        )
        item = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


class DynamicPaddingCollator:
    """Pad batch to max sequence length in batch (saves compute vs fixed padding)."""

    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id or 0

    def __call__(self, batch):
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids, attention_mask, labels = [], [], []
        for b in batch:
            pad_len = max_len - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [self.pad_id] * pad_len)
            attention_mask.append(b["attention_mask"] + [0] * pad_len)
            if "labels" in b:
                labels.append(b["labels"])
        result = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if labels:
            result["labels"] = torch.tensor(np.array(labels), dtype=torch.float32)
        return result
