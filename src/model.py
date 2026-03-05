"""Model architecture and loss function."""

import torch
import torch.nn as nn
from transformers import AutoModel


class MultiLabelClassifier(nn.Module):
    """
    Transformer encoder + mean pooling + multi-sample dropout classifier.

    Multi-sample dropout: During training, applies N different dropout masks
    and averages the logits. This regularizes and stabilizes predictions.
    """

    def __init__(self, model_name, num_labels, dropout=0.1, n_dropout=5):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.gradient_checkpointing_enable()
        hidden_size = self.encoder.config.hidden_size
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(n_dropout)])
        self.classifier = nn.Linear(hidden_size, num_labels)

    def mean_pooling(self, last_hidden_state, attention_mask):
        """Average token embeddings, weighted by attention mask."""
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        return sum_embeddings / sum_mask

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.mean_pooling(outputs.last_hidden_state, attention_mask)
        if self.training:
            logits = torch.stack(
                [self.classifier(drop(pooled)) for drop in self.dropouts], dim=0
            ).mean(dim=0)
        else:
            logits = self.classifier(pooled)
        return logits


class FocalLoss(nn.Module):
    """
    Focal Loss with class-wise positive weights.

    Handles class imbalance by:
    1. pos_weight: Upweights rare positive classes
    2. Focal term (gamma): Downweights easy examples, focuses on hard ones
    """

    def __init__(self, pos_weight, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", torch.tensor(pos_weight, dtype=torch.float32))

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        bce = -targets * torch.log(probs + 1e-8) - (1 - targets) * torch.log(1 - probs + 1e-8)
        weight = targets * self.pos_weight.unsqueeze(0) + (1 - targets)
        p_t = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = (1 - p_t) ** self.gamma
        return (weight * focal_weight * bce).mean()
