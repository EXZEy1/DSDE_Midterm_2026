"""Training loop and prediction functions."""

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from tqdm.auto import tqdm

from .config import CFG


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device):
    """Train for one epoch with mixed precision and gradient accumulation."""
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    pbar = tqdm(loader, desc="    Training", leave=True)
    for step, batch in enumerate(pbar):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with autocast(device_type="cuda", dtype=torch.float16):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels) / CFG.accum_steps
        scaler.scale(loss).backward()
        if (step + 1) % CFG.accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
        total_loss += loss.item() * CFG.accum_steps
        pbar.set_postfix({"loss": f"{total_loss/(step+1):.4f}"})
    return total_loss / len(loader)


@torch.no_grad()
def predict(model, loader, device):
    """Predict probabilities for all samples."""
    model.eval()
    all_preds = []
    for batch in tqdm(loader, desc="    Predicting", leave=True):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with autocast(device_type="cuda", dtype=torch.float16):
            logits = model(input_ids, attention_mask)
        all_preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.vstack(all_preds)
