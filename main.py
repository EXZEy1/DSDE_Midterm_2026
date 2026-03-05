"""
=============================================================================
DSDE Midterm — Best Solution (0.44744 LB)
Thai Multi-Label Text Classification — Traffy Fondue Complaint Routing
=============================================================================

BEST TECHNIQUE: PhayaThaiBERT + XLM-RoBERTa-large Ensemble

Usage:
  Training:    python train_best.py
  Inference:   python train_best.py --inference-only --weights-dir ./model_weights

Hardware: 2× Tesla T4 (15GB each) on Kaggle
=============================================================================
"""

import os
import gc
import time
import warnings
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.config import CFG, set_seed
from src.data import load_and_preprocess, find_file, ComplaintDataset, DynamicPaddingCollator
from src.model import MultiLabelClassifier, FocalLoss
from src.training import train_one_epoch, predict
from src.evaluation import optimize_thresholds, make_submission

warnings.filterwarnings("ignore")
set_seed(CFG.seed)

# Override config for full self-blend pipeline
# Session 1: phayathaibert + xlmr_v8 (~9.5 hrs) → saves .npy
# Session 2: xlmr_v10 (~11 hrs, loads phaya+v8 from .npy cache)
CFG.models = [
    {
        "name": "clicknext/phayathaibert",
        "lr": 2e-5,
        "epochs": 5,
        "micro_batch": 16,
        "max_length": 128,
        "save_suffix": "phayathaibert",
    },
    {
        "name": "xlm-roberta-large",
        "lr": 2e-5,
        "epochs": 5,
        "micro_batch": 12,
        "max_length": 128,
        "save_suffix": "xlm-roberta-large",
    },
    {
        "name": "xlm-roberta-large",
        "lr": 1.5e-5,
        "epochs": 8,
        "micro_batch": 12,
        "max_length": 128,
        "save_suffix": "xlm-roberta-large_v10",
    },
]


# ═══════════════════════════════════════════════════════════════════════════
# TRAIN SINGLE MODEL
# ═══════════════════════════════════════════════════════════════════════════

def train_single_model(model_cfg, train_df, val_df, test_df, label_cols, pos_weights, device, n_gpus):
    """Train one model, save best checkpoint, return val/test probabilities."""
    model_name = model_cfg["name"]
    lr = model_cfg["lr"]
    epochs = model_cfg["epochs"]
    micro_batch = model_cfg["micro_batch"]
    max_length = model_cfg["max_length"]
    short_name = model_cfg.get("save_suffix", model_name.split("/")[-1])

    print(f"\n{'#'*70}")
    print(f"  MODEL: {model_name}")
    print(f"  epochs={epochs}, lr={lr}, micro_batch={micro_batch}, max_len={max_length}")
    print(f"{'#'*70}")

    # Crash recovery: skip if probabilities already exist
    val_cache = os.path.join(CFG.output_dir, f"val_probs_{short_name}.npy")
    test_cache = os.path.join(CFG.output_dir, f"test_probs_{short_name}.npy")
    if os.path.exists(val_cache) and os.path.exists(test_cache):
        print(f"  [RECOVERY] Found cached probs, skipping training!")
        val_probs = np.load(val_cache)
        test_probs = np.load(test_cache)
        val_labels = val_df[label_cols].values.astype(float)
        _, score = optimize_thresholds(val_probs, val_labels, label_cols, clamp=False)
        return val_probs, test_probs, score

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    collator = DynamicPaddingCollator(tokenizer)
    num_labels = len(label_cols)
    effective_batch = micro_batch * max(n_gpus, 1)

    train_loader = DataLoader(
        ComplaintDataset(train_df, label_cols, tokenizer, max_length),
        batch_size=effective_batch, shuffle=True,
        collate_fn=collator, num_workers=CFG.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        ComplaintDataset(val_df, label_cols, tokenizer, max_length),
        batch_size=effective_batch * 2, shuffle=False,
        collate_fn=collator, num_workers=CFG.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        ComplaintDataset(test_df, label_cols, tokenizer, max_length, is_test=True),
        batch_size=effective_batch * 2, shuffle=False,
        collate_fn=collator, num_workers=CFG.num_workers, pin_memory=True,
    )

    # Build model with two-group optimizer
    model = MultiLabelClassifier(model_name, num_labels, CFG.dropout, CFG.multisample_dropout_n)
    head_lr = lr * CFG.head_lr_multiplier
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": lr},
        {"params": list(model.classifier.parameters()) +
                   list(model.dropouts.parameters()), "lr": head_lr},
    ], weight_decay=CFG.weight_decay)

    if n_gpus > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    criterion = FocalLoss(pos_weights, CFG.focal_gamma).to(device)
    total_steps = len(train_loader) * epochs // CFG.accum_steps
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * CFG.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = GradScaler()

    print(f"    [TRAIN] {epochs} epochs, steps/epoch={len(train_loader)}")
    print(f"    [OPT] encoder_lr={lr}, head_lr={head_lr}")

    best_f1 = 0
    save_path = os.path.join(CFG.output_dir, f"best_{short_name}.pt")
    val_labels = val_df[label_cols].values.astype(float)

    for epoch in range(epochs):
        print(f"\n    ── Epoch {epoch+1}/{epochs} ──")
        set_seed(CFG.seed + epoch)

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device)
        print(f"    Loss: {train_loss:.4f}")

        val_preds = predict(model, val_loader, device)
        _, macro_f1 = optimize_thresholds(val_preds, val_labels, label_cols, clamp=False)

        base_ref = model.module if isinstance(model, nn.DataParallel) else model
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(base_ref.state_dict(), save_path)
            print(f"    ★ New best! ({macro_f1:.4f})")

    # Load best checkpoint and generate final predictions
    best_model = MultiLabelClassifier(model_name, num_labels, CFG.dropout, CFG.multisample_dropout_n)
    best_model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    if n_gpus > 1:
        best_model = nn.DataParallel(best_model)
    best_model = best_model.to(device)

    val_probs = predict(best_model, val_loader, device)
    test_probs = predict(best_model, test_loader, device)

    print(f"\n    [{short_name}] Best Val F1: {best_f1:.4f}")

    np.save(val_cache, val_probs)
    np.save(test_cache, test_probs)
    print(f"    [SAVED] val/test probs for {short_name}")

    del model, best_model, optimizer, scheduler, scaler, criterion
    gc.collect()
    torch.cuda.empty_cache()

    return val_probs, test_probs, best_f1


# ═══════════════════════════════════════════════════════════════════════════
# INFERENCE ONLY (for reproducibility with saved weights)
# ═══════════════════════════════════════════════════════════════════════════

def inference_only(weights_dir=None):
    """
    Load saved predictions and reproduce submission WITHOUT retraining.

    Best submission (0.44744 LB) uses:
      1. PhayaThaiBERT predictions (V8)
      2. XLM-RoBERTa-large predictions averaged from V8 + V10 (self-blend)
      3. 50/50 blend of PhayaThaiBERT + averaged XLM-R
      4. Per-class thresholds clamped to [0.35, 0.75]

    Required .npy files in weights_dir:
      - val_probs_phayathaibert.npy       (from V8)
      - test_probs_phayathaibert.npy      (from V8)
      - val_probs_xlm-roberta-large.npy   (from V8)
      - test_probs_xlm-roberta-large.npy  (from V8)
      - val_probs_xlm-roberta-large_v10.npy   (from V10)
      - test_probs_xlm-roberta-large_v10.npy  (from V10)
    """
    start_time = time.time()

    print("=" * 70)
    print("  INFERENCE ONLY — Reproducing best submission (0.44744 LB)")
    print("=" * 70)

    if weights_dir is None:
        weights_dir = CFG.output_dir

    _, val_df, test_df, label_cols = load_and_preprocess()
    val_labels = val_df[label_cols].values.astype(float)

    # ── Load PhayaThaiBERT predictions ──
    print(f"\n  [1/3] Loading PhayaThaiBERT predictions...")
    phaya_val = np.load(os.path.join(weights_dir, "val_probs_phayathaibert.npy"))
    phaya_test = np.load(os.path.join(weights_dir, "test_probs_phayathaibert.npy"))
    _, phaya_f1 = optimize_thresholds(phaya_val, val_labels, label_cols, clamp=False)
    print(f"    PhayaThaiBERT Val F1: {phaya_f1:.4f}")

    # ── Load XLM-R V8 predictions ──
    print(f"\n  [2/3] Loading XLM-RoBERTa-large V8 predictions...")
    xlmr_v8_val = np.load(os.path.join(weights_dir, "val_probs_xlm-roberta-large.npy"))
    xlmr_v8_test = np.load(os.path.join(weights_dir, "test_probs_xlm-roberta-large.npy"))
    _, xlmr_v8_f1 = optimize_thresholds(xlmr_v8_val, val_labels, label_cols, clamp=False)
    print(f"    XLM-R V8 Val F1: {xlmr_v8_f1:.4f}")

    # ── Load XLM-R V10 predictions ──
    print(f"\n  [3/3] Loading XLM-RoBERTa-large V10 predictions...")
    xlmr_v10_val = np.load(os.path.join(weights_dir, "val_probs_xlm-roberta-large_v10.npy"))
    xlmr_v10_test = np.load(os.path.join(weights_dir, "test_probs_xlm-roberta-large_v10.npy"))
    _, xlmr_v10_f1 = optimize_thresholds(xlmr_v10_val, val_labels, label_cols, clamp=False)
    print(f"    XLM-R V10 Val F1: {xlmr_v10_f1:.4f}")

    # ── Self-blend: average V8 + V10 XLM-R predictions ──
    print(f"\n{'='*70}")
    print(f"  SELF-BLEND: Averaging XLM-R V8 + V10")
    print(f"{'='*70}")
    avg_xlmr_val = 0.5 * xlmr_v8_val + 0.5 * xlmr_v10_val
    avg_xlmr_test = 0.5 * xlmr_v8_test + 0.5 * xlmr_v10_test

    # ── Final blend: 50% PhayaThaiBERT + 50% averaged XLM-R ──
    print(f"\n{'='*70}")
    print(f"  FINAL BLEND: 50% PhayaThaiBERT + 50% avg(XLM-R V8, V10)")
    print(f"  Thresholds clamped to [{CFG.threshold_min}, {CFG.threshold_max}]")
    print(f"{'='*70}")
    blend_val = 0.5 * phaya_val + 0.5 * avg_xlmr_val
    blend_test = 0.5 * phaya_test + 0.5 * avg_xlmr_test
    thresholds, blend_f1 = optimize_thresholds(blend_val, val_labels, label_cols, clamp=True)

    make_submission(test_df, blend_test, thresholds, label_cols, "submission_reproduced.csv")

    elapsed = (time.time() - start_time) / 60
    print(f"\n{'='*70}")
    print(f"  DONE! ({elapsed:.1f} min)")
    print(f"  Blend Val F1: {blend_f1:.4f}")
    print(f"  Output: submission_reproduced.csv")
    print(f"{'='*70}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN (Training Mode)
# ═══════════════════════════════════════════════════════════════════════════

def main():
    start_time = time.time()

    print("=" * 70)
    print("  DSDE Midterm — Best Solution")
    print("  PhayaThaiBERT + XLM-RoBERTa-large Ensemble")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count()
    print(f"[DEVICE] {device} | GPUs: {n_gpus}")
    if torch.cuda.is_available():
        for i in range(n_gpus):
            mem = torch.cuda.get_device_properties(i).total_memory // 1e9
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({mem:.0f}GB)")

    train_df, val_df, test_df, label_cols = load_and_preprocess()
    val_labels = val_df[label_cols].values.astype(float)

    label_counts = train_df[label_cols].sum().values.astype(float)
    pos_weights = np.clip(
        (len(train_df) - label_counts) / (label_counts + 1e-6), 1.0, CFG.max_pos_weight
    )
    print(f"[DATA] Pos-weights: {np.round(pos_weights, 1)}")

    all_val_probs, all_test_probs, model_scores, model_names = [], [], [], []

    for model_cfg in CFG.models:
        # Safety timer: only on Kaggle (12-hour session limit)
        if CFG.is_kaggle:
            elapsed_hrs = (time.time() - start_time) / 3600
            if elapsed_hrs > 10.5:
                print(f"  [TIMER] {elapsed_hrs:.1f} hrs elapsed, skipping remaining models")
                break

        val_probs, test_probs, score = train_single_model(
            model_cfg, train_df, val_df, test_df, label_cols, pos_weights, device, n_gpus,
        )
        all_val_probs.append(val_probs)
        all_test_probs.append(test_probs)
        model_scores.append(score)
        model_names.append(model_cfg.get("save_suffix", model_cfg["name"].split("/")[-1]))
        print(f"\n    Done: {(time.time()-start_time)/3600:.1f} hrs elapsed")

    # ── BLENDING ──
    print(f"\n{'='*70}")
    print(f"  BLENDING")
    print(f"{'='*70}")
    for i, name in enumerate(model_names):
        print(f"  {name:>40s}: Val F1 = {model_scores[i]:.4f}")

    if len(all_val_probs) == 3:
        # Full self-blend: avg(xlmr_v8, xlmr_v10) then 50/50 with phaya
        print(f"\n  >> Self-Blend: avg(XLM-R V8, XLM-R V10) + PhayaThaiBERT")
        avg_xlmr_val = 0.5 * all_val_probs[1] + 0.5 * all_val_probs[2]
        avg_xlmr_test = 0.5 * all_test_probs[1] + 0.5 * all_test_probs[2]
        blend_val = 0.5 * all_val_probs[0] + 0.5 * avg_xlmr_val
        blend_test = 0.5 * all_test_probs[0] + 0.5 * avg_xlmr_test
    elif len(all_val_probs) == 2:
        # Simple 50/50 blend (session 1: only phaya + xlmr_v8)
        print(f"\n  >> Simple Blend: 50% {model_names[0]} + 50% {model_names[1]}")
        blend_val = 0.5 * all_val_probs[0] + 0.5 * all_val_probs[1]
        blend_test = 0.5 * all_test_probs[0] + 0.5 * all_test_probs[1]
    else:
        # Solo model
        print(f"\n  >> Solo model: {model_names[0]}")
        blend_val = all_val_probs[0]
        blend_test = all_test_probs[0]

    thresholds, blend_f1 = optimize_thresholds(blend_val, val_labels, label_cols, clamp=True)
    make_submission(test_df, blend_test, thresholds, label_cols, "submission_best.csv")

    elapsed = (time.time() - start_time) / 3600
    print(f"\n{'='*70}")
    print(f"  COMPLETE! ({elapsed:.1f} hours)")
    for i, name in enumerate(model_names):
        print(f"    {name:>40s}: {model_scores[i]:.4f}")
    print(f"    {'Blend':>40s}: {blend_f1:.4f}")
    print(f"{'='*70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DSDE Midterm — Thai Multi-Label Classification")
    parser.add_argument("--inference-only", action="store_true",
                        help="Reproduce submission from saved weights (no training)")
    parser.add_argument("--weights-dir", type=str, default=None,
                        help="Directory with .pt weights or .npy cached predictions")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Directory containing train.csv and test.csv")
    args = parser.parse_args()

    if args.data_dir:
        CFG.data_dir = args.data_dir

    if args.inference_only:
        inference_only(weights_dir=args.weights_dir)
    else:
        main()
