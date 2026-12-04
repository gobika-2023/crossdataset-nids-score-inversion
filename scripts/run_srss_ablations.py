#!/usr/bin/env python3

# ============================================================
# SRSS-Net Controlled Ablation Experiment
# ============================================================
#
# Purpose:
#   Compare controlled architecture variants on small subsets
#   before expensive full-data experiments.
#
# IMPORTANT:
#   This script is intended for architecture diagnostics.
#   Do NOT treat results as final publication results until:
#
#   1. RelationState and SRSS are verified to be genuinely
#      different architectures.
#   2. Multiple random seeds are completed.
#   3. Full-data experiments are completed where required.
#
# Stability additions:
#   - Gradient clipping
#   - Linear LR warmup
#   - Gradient norm tracking
#
# ============================================================

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from src.models.classifier import SRSSNet
from src.models.semantic_relations import SemanticRelationLayer
from src.models.relation_conditioned_classifier import RelationConditionedSRSSNet


# ============================================================
# CONFIG
# ============================================================

SEED = 42

DATASETS = {
    "unsw": {
        "data_dir": "data/processed/unsw",
        "train_limit": 20_000,
        "val_limit": 5_000,
    },
    "cicids": {
        "data_dir": "data/processed/cicids",
        "train_limit": 20_000,
        "val_limit": 5_000,
    },
}

OUTPUT_DIR = Path("outputs/ablations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_FEATURES = 43
NUM_CLASSES = 2

MODEL_DIM = 64
DEPTH = 2
DROPOUT = 0.0

BATCH_SIZE = 512

EPOCHS = 30
PATIENCE = 5

LR = 1e-3
WEIGHT_DECAY = 1e-4

# ============================================================
# STABILITY FIX
# ============================================================

MAX_GRAD_NORM = 1.0

# Number of epochs used for linear learning-rate warmup.
WARMUP_EPOCHS = 2


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATASET
# ============================================================

class ArrayDataset(Dataset):

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):

        x = np.asarray(
            self.x[idx],
            dtype=np.float32,
        )

        y = int(self.y[idx])

        return (
            torch.from_numpy(x.copy()),
            torch.tensor(y, dtype=torch.long),
        )


# ============================================================
# DATA LOADING
# ============================================================

def load_arrays(data_dir):

    data_dir = Path(data_dir)

    X_train = np.load(
        data_dir / "X_train.npy",
        mmap_mode="r",
    )

    y_train = np.load(
        data_dir / "y_train.npy",
        mmap_mode="r",
    )

    X_val = np.load(
        data_dir / "X_val.npy",
        mmap_mode="r",
    )

    y_val = np.load(
        data_dir / "y_val.npy",
        mmap_mode="r",
    )

    X_test = np.load(
        data_dir / "X_test.npy",
        mmap_mode="r",
    )

    y_test = np.load(
        data_dir / "y_test.npy",
        mmap_mode="r",
    )

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    )


# ============================================================
# STRATIFIED SMALL SUBSET
# ============================================================

def make_small_subset(
    X,
    y,
    limit,
    seed,
):
    """
    Deterministically create a class-balanced-ish subset while
    preserving the original class proportions as closely as possible.
    """

    rng = np.random.default_rng(seed)

    y_np = np.asarray(y)

    indices = np.arange(len(y_np))

    class0 = indices[y_np == 0]
    class1 = indices[y_np == 1]

    rng.shuffle(class0)
    rng.shuffle(class1)

    total = len(y_np)

    if limit >= total:
        return indices

    class0_fraction = len(class0) / total
    n0 = int(round(limit * class0_fraction))
    n1 = limit - n0

    n0 = min(n0, len(class0))
    n1 = min(n1, len(class1))

    selected = np.concatenate([
        class0[:n0],
        class1[:n1],
    ])

    rng.shuffle(selected)

    return selected


# ============================================================
# CLASS WEIGHTS
# ============================================================

def compute_class_weights(y):

    y_np = np.asarray(y)

    count0 = np.sum(y_np == 0)
    count1 = np.sum(y_np == 1)

    total = count0 + count1

    weight0 = total / (2.0 * count0)
    weight1 = total / (2.0 * count1)

    weights = np.array(
        [weight0, weight1],
        dtype=np.float32,
    )

    return torch.tensor(weights)


# ============================================================
# WARMUP SCHEDULER
# ============================================================

def build_warmup_scheduler(
    optimizer,
    warmup_epochs,
    base_lr,
):
    """
    Linear warmup.

    Epoch 1:
        0.5 * base_lr

    Epoch 2:
        1.0 * base_lr

    Epoch 3+:
        1.0 * base_lr

    This intentionally uses a mild warmup so the optimization
    change remains isolated and does not radically alter the
    experimental setup.
    """

    def lr_lambda(epoch):

        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs

        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )


# ============================================================
# BASIC MLP
# ============================================================

class MLPBaseline(nn.Module):

    def __init__(
        self,
        num_features=43,
        hidden_dim=64,
        num_classes=2,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# RELATION MLP
# ============================================================


class CapacityMatchedSRSS(nn.Module):
    """
    Capacity-matched control for RelationConditionedSRSS.

    It preserves the original SRSS relation mechanism and
    relation-independent state dynamics, while adding exactly
    8 * 64 * 64 = 32,768 trainable parameters.

    The added capacity is relation-independent and therefore
    cannot provide relation-conditioned state dynamics.
    """

    def __init__(
        self,
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES,
        dim=MODEL_DIM,
        depth=DEPTH,
        dropout=DROPOUT,
    ):
        super().__init__()

        self.base = SRSSNet(
            num_features=num_features,
            num_classes=num_classes,
            dim=dim,
            depth=depth,
            dropout=dropout,
        )

        self.capacity_layers = nn.ModuleList([
            nn.Linear(dim, dim, bias=False)
            for _ in range(8)
        ])

    def forward(self, x):
        # Reproduce the SRSS representation up to the pooled state.
        tokens = self.base.value_projection(
            x.unsqueeze(-1)
        )

        tokens = (
            tokens
            + self.base.feature_embedding.unsqueeze(0)
        )

        tokens = self.base.input_norm(tokens)

        tokens = self.base.relation(tokens)

        for block in self.base.state_blocks:
            tokens = block(tokens)

        # Reproduce SRSS learned semantic importance pooling.
        scores = self.base.pool(tokens).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)

        representation = torch.sum(
            tokens * weights.unsqueeze(-1),
            dim=1,
        )

        # Relation-independent extra capacity.
        residual = representation

        for layer in self.capacity_layers:
            residual = residual + layer(residual)

        return self.base.head(residual)


class RelationMLPBaseline(nn.Module):

    def __init__(
        self,
        num_features=43,
        hidden_dim=64,
        num_classes=2,
        dropout=0.0,
    ):
        super().__init__()

        self.relation = SemanticRelationLayer(
            num_features=num_features,
            dim=hidden_dim,
            dropout=dropout,
        )

        self.head = nn.Sequential(
            nn.Linear(
                num_features * hidden_dim,
                hidden_dim,
            ),
            nn.ReLU(),

            nn.Linear(
                hidden_dim,
                num_classes,
            ),
        )

    def forward(self, x):

        # Scalar feature embedding.
        tokens = x.unsqueeze(-1)

        # Expand feature values into hidden representation.
        tokens = tokens.expand(
            -1,
            -1,
            self.relation.dim,
        )

        relation_output = self.relation(tokens)

        flat = relation_output.reshape(
            relation_output.size(0),
            -1,
        )

        return self.head(flat)


# ============================================================
# STATE MLP
# ============================================================

class StateMLP(nn.Module):
    """
    Standalone state-space-style model.

    IMPORTANT:
    This is intentionally separated from SRSS-Net.
    """

    def __init__(
        self,
        num_features=43,
        hidden_dim=64,
        num_classes=2,
        dropout=0.0,
    ):
        super().__init__()

        self.input_proj = nn.Linear(
            1,
            hidden_dim,
        )

        self.feature_embedding = nn.Parameter(
            torch.randn(
                num_features,
                hidden_dim,
            ) * 0.02
        )

        self.forward_gate = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.forward_candidate = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.backward_gate = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.backward_candidate = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.norm = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

        self.pool = nn.Linear(
            hidden_dim,
            1,
        )

        self.head = nn.Linear(
            hidden_dim,
            num_classes,
        )

    def scan_forward(self, x):

        batch, seq, dim = x.shape

        state = torch.zeros(
            batch,
            dim,
            device=x.device,
            dtype=x.dtype,
        )

        outputs = []

        for t in range(seq):

            xt = x[:, t, :]

            alpha = torch.sigmoid(
                self.forward_gate(xt)
            )

            candidate = torch.tanh(
                self.forward_candidate(xt)
            )

            state = (
                alpha * state
                + (1.0 - alpha) * candidate
            )

            outputs.append(state)

        return torch.stack(
            outputs,
            dim=1,
        )

    def scan_backward(self, x):

        batch, seq, dim = x.shape

        state = torch.zeros(
            batch,
            dim,
            device=x.device,
            dtype=x.dtype,
        )

        outputs = []

        for t in reversed(range(seq)):

            xt = x[:, t, :]

            alpha = torch.sigmoid(
                self.backward_gate(xt)
            )

            candidate = torch.tanh(
                self.backward_candidate(xt)
            )

            state = (
                alpha * state
                + (1.0 - alpha) * candidate
            )

            outputs.append(state)

        outputs.reverse()

        return torch.stack(
            outputs,
            dim=1,
        )

    def forward(self, x):

        tokens = self.input_proj(
            x.unsqueeze(-1)
        )

        tokens = (
            tokens
            + self.feature_embedding.unsqueeze(0)
        )

        forward_state = self.scan_forward(
            tokens
        )

        backward_state = self.scan_backward(
            tokens
        )

        h = (
            forward_state
            + backward_state
        ) / 2.0

        h = self.norm(h)

        h = self.dropout(h)

        attention = torch.softmax(
            self.pool(h).squeeze(-1),
            dim=1,
        )

        pooled = torch.sum(
            h * attention.unsqueeze(-1),
            dim=1,
        )

        return self.head(pooled)


# ============================================================
# RELATION + STATE MODEL
# ============================================================

class RelationState(nn.Module):
    """
    Relation-aware state model.

    This version applies the semantic relation layer first,
    then feeds the relation-transformed representation into
    bidirectional state dynamics.

    This is intentionally kept separate from SRSSNet so that
    architecture identity can be checked explicitly.
    """

    def __init__(
        self,
        num_features=43,
        hidden_dim=64,
        num_classes=2,
        dropout=0.0,
    ):
        super().__init__()

        self.num_features = num_features
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(
            1,
            hidden_dim,
        )

        self.feature_embedding = nn.Parameter(
            torch.randn(
                num_features,
                hidden_dim,
            ) * 0.02
        )

        self.relation = SemanticRelationLayer(
            num_features=num_features,
            dim=hidden_dim,
            dropout=dropout,
        )

        self.forward_gate = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.forward_candidate = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.backward_gate = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.backward_candidate = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.norm = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

        self.pool = nn.Linear(
            hidden_dim,
            1,
        )

        self.head = nn.Linear(
            hidden_dim,
            num_classes,
        )

    def scan_forward(self, x):

        batch, seq, dim = x.shape

        state = torch.zeros(
            batch,
            dim,
            device=x.device,
            dtype=x.dtype,
        )

        outputs = []

        for t in range(seq):

            xt = x[:, t, :]

            alpha = torch.sigmoid(
                self.forward_gate(xt)
            )

            candidate = torch.tanh(
                self.forward_candidate(xt)
            )

            state = (
                alpha * state
                + (1.0 - alpha) * candidate
            )

            outputs.append(state)

        return torch.stack(
            outputs,
            dim=1,
        )

    def scan_backward(self, x):

        batch, seq, dim = x.shape

        state = torch.zeros(
            batch,
            dim,
            device=x.device,
            dtype=x.dtype,
        )

        outputs = []

        for t in reversed(range(seq)):

            xt = x[:, t, :]

            alpha = torch.sigmoid(
                self.backward_gate(xt)
            )

            candidate = torch.tanh(
                self.backward_candidate(xt)
            )

            state = (
                alpha * state
                + (1.0 - alpha) * candidate
            )

            outputs.append(state)

        outputs.reverse()

        return torch.stack(
            outputs,
            dim=1,
        )

    def forward(self, x):

        tokens = self.input_proj(
            x.unsqueeze(-1)
        )

        tokens = (
            tokens
            + self.feature_embedding.unsqueeze(0)
        )

        relation_tokens = self.relation(
            tokens
        )

        forward_state = self.scan_forward(
            relation_tokens
        )

        backward_state = self.scan_backward(
            relation_tokens
        )

        h = (
            forward_state
            + backward_state
        ) / 2.0

        h = self.norm(h)

        h = self.dropout(h)

        attention = torch.softmax(
            self.pool(h).squeeze(-1),
            dim=1,
        )

        pooled = torch.sum(
            h * attention.unsqueeze(-1),
            dim=1,
        )

        return self.head(pooled)


# ============================================================
# MODEL FACTORY
# ============================================================

def build_model(name):

    if name == "MLP":

        return MLPBaseline(
            num_features=NUM_FEATURES,
            hidden_dim=MODEL_DIM,
            num_classes=NUM_CLASSES,
        )

    if name == "RelationMLP":

        return RelationMLPBaseline(
            num_features=NUM_FEATURES,
            hidden_dim=MODEL_DIM,
            num_classes=NUM_CLASSES,
            dropout=DROPOUT,
        )

    if name == "StateMLP":

        return StateMLP(
            num_features=NUM_FEATURES,
            hidden_dim=MODEL_DIM,
            num_classes=NUM_CLASSES,
            dropout=DROPOUT,
        )

    if name == "RelationState":

        return RelationState(
            num_features=NUM_FEATURES,
            hidden_dim=MODEL_DIM,
            num_classes=NUM_CLASSES,
            dropout=DROPOUT,
        )

    if name == "SRSS":

        return SRSSNet(
            num_features=NUM_FEATURES,
            num_classes=NUM_CLASSES,
            dim=MODEL_DIM,
            depth=DEPTH,
            dropout=DROPOUT,
        )

    if name == "RelationConditionedSRSS":

        return RelationConditionedSRSSNet(
            num_features=NUM_FEATURES,
            num_classes=NUM_CLASSES,
            dim=MODEL_DIM,
            depth=DEPTH,
            dropout=DROPOUT,
        )

    if name == "CapacityMatchedSRSS":

        return CapacityMatchedSRSS(
            num_features=NUM_FEATURES,
            num_classes=NUM_CLASSES,
            dim=MODEL_DIM,
            depth=DEPTH,
            dropout=DROPOUT,
        )

    raise ValueError(
        f"Unknown model: {name}"
    )


# ============================================================
# MODEL SIGNATURE
# ============================================================

def model_signature(model):

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    parameter_shapes = {
        name: list(param.shape)
        for name, param in model.named_parameters()
    }

    return {
        "class": model.__class__.__name__,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "parameter_shapes": parameter_shapes,
    }


# ============================================================
# MODEL DIFFERENCE CHECK
# ============================================================

def verify_model_distinctness():

    print("\n" + "=" * 70)
    print("MODEL DISTINCTNESS CHECK")
    print("=" * 70)

    names = [
        "MLP",
        "RelationMLP",
        "StateMLP",
        "RelationState",
        "SRSS",
        "RelationConditionedSRSS",
        "CapacityMatchedSRSS",
    ]

    models = {}

    for name in names:

        model = build_model(name)

        models[name] = model

        signature = model_signature(model)

        print(
            f"{name:15s} "
            f"class={signature['class']:25s} "
            f"params={signature['total_params']:,}"
        )

    # Parameter count is not sufficient by itself.
    # Compare class + parameter-name structure.

    for i, name_a in enumerate(names):

        for name_b in names[i + 1:]:

            a = models[name_a]
            b = models[name_b]

            a_keys = list(
                a.state_dict().keys()
            )

            b_keys = list(
                b.state_dict().keys()
            )

            same_keys = (
                a_keys == b_keys
            )

            same_class = (
                a.__class__.__name__
                == b.__class__.__name__
            )

            if same_keys and same_class:

                print(
                    f"WARNING: {name_a} and {name_b} "
                    f"have identical class/state structure."
                )

    print("=" * 70)


# ============================================================
# RELATION CONTEXT SANITY CHECK
# ============================================================

@torch.no_grad()
def verify_relation_context():

    print("\n" + "=" * 70)
    print("RELATION CONTEXT SANITY CHECK")
    print("=" * 70)

    set_seed(SEED)

    model = RelationConditionedSRSSNet(
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES,
        dim=MODEL_DIM,
        depth=DEPTH,
        dropout=DROPOUT,
    ).to(DEVICE)

    model.eval()

    x = torch.randn(
        16,
        NUM_FEATURES,
        device=DEVICE,
    )

    tokens = model.value_projection(
        x.unsqueeze(-1)
    )

    tokens = (
        tokens
        + model.feature_embedding.unsqueeze(0)
    )

    tokens = model.input_norm(tokens)

    updated, relation_context = (
        model.relation.forward_with_context(tokens)
    )

    context_shape = tuple(relation_context.shape)

    context_norm = (
        relation_context.norm(dim=-1).mean().item()
    )

    update_difference = (
        (updated - tokens).abs().mean().item()
    )

    print(
        f"relation context shape: {context_shape}"
    )

    print(
        f"context mean L2 norm: "
        f"{context_norm:.8f}"
    )

    print(
        f"relation update mean abs: "
        f"{update_difference:.8f}"
    )

    assert context_shape == (
        16,
        NUM_FEATURES,
        MODEL_DIM,
    ), (
        f"Unexpected context shape: {context_shape}"
    )

    assert torch.isfinite(
        relation_context
    ).all(), "Relation context contains non-finite values"

    assert context_norm > 0.0, (
        "Relation context is zero"
    )

    assert update_difference > 0.0, (
        "Relation update is zero"
    )

    print(
        "RELATION CONTEXT TEST: PASS"
    )

    print("=" * 70)


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    losses = []

    all_labels = []
    all_predictions = []
    all_probabilities = []

    for x, y in loader:

        x = x.to(
            device,
            non_blocking=True,
        )

        y = y.to(
            device,
            non_blocking=True,
        )

        logits = model(x)

        loss = criterion(
            logits,
            y,
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[:, 1]

        predictions = (
            logits.argmax(dim=1)
        )

        losses.append(
            float(loss.item()) * y.size(0)
        )

        all_labels.append(
            y.detach().cpu().numpy()
        )

        all_predictions.append(
            predictions.detach().cpu().numpy()
        )

        all_probabilities.append(
            probabilities.detach().cpu().numpy()
        )

    y_true = np.concatenate(
        all_labels
    )

    y_pred = np.concatenate(
        all_predictions
    )

    y_prob = np.concatenate(
        all_probabilities
    )

    total = len(y_true)

    loss_value = (
        sum(losses) / total
    )

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    try:
        roc_auc = roc_auc_score(
            y_true,
            y_prob,
        )
    except ValueError:
        roc_auc = float("nan")

    try:
        pr_auc = average_precision_score(
            y_true,
            y_prob,
        )
    except ValueError:
        pr_auc = float("nan")

    return {
        "loss": float(loss_value),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
    }


# ============================================================
# TRAINING
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    class_weights,
    device,
):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = build_warmup_scheduler(
        optimizer,
        WARMUP_EPOCHS,
        LR,
    )

    best_f1 = -float("inf")
    best_state = None
    best_epoch = 0

    history = []

    patience_counter = 0

    grad_norms = []

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        start = time.perf_counter()

        model.train()

        running_loss = 0.0
        total_items = 0

        epoch_clipped = 0
        epoch_batches = 0
        epoch_max_grad_norm = 0.0

        for x, y in train_loader:

            x = x.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(x)

            loss = criterion(
                logits,
                y,
            )

            loss.backward()

            # ------------------------------------------------
            # GRADIENT CLIPPING
            # ------------------------------------------------

            total_norm = (
                torch.nn.utils
                .clip_grad_norm_(
                    model.parameters(),
                    MAX_GRAD_NORM,
                )
            )

            total_norm_value = float(
                total_norm.detach().cpu()
            )

            epoch_max_grad_norm = max(
                epoch_max_grad_norm,
                total_norm_value,
            )

            if total_norm_value > MAX_GRAD_NORM:
                epoch_clipped += 1

            epoch_batches += 1

            optimizer.step()

            batch_size = y.size(0)

            running_loss += (
                loss.item()
                * batch_size
            )

            total_items += batch_size

        # ----------------------------------------------------
        # LR SCHEDULER
        # ----------------------------------------------------

        scheduler.step()

        train_loss = (
            running_loss
            / total_items
        )

        current_lr = (
            scheduler.get_last_lr()[0]
        )

        grad_norms.append(
            {
                "epoch": epoch,
                "batches_clipped": epoch_clipped,
                "total_batches": epoch_batches,
                "max_grad_norm": epoch_max_grad_norm,
            }
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        epoch_result = {
            "epoch": epoch,

            "train_loss": float(
                train_loss
            ),

            "val_loss": float(
                val_metrics["loss"]
            ),

            "val_accuracy": float(
                val_metrics["accuracy"]
            ),

            "val_precision": float(
                val_metrics["precision"]
            ),

            "val_recall": float(
                val_metrics["recall"]
            ),

            "val_f1": float(
                val_metrics["f1"]
            ),

            "val_roc_auc": float(
                val_metrics["roc_auc"]
            ),

            "val_pr_auc": float(
                val_metrics["pr_auc"]
            ),

            "epoch_seconds": float(
                elapsed
            ),

            "lr": float(
                current_lr
            ),

            "batches_clipped": int(
                epoch_clipped
            ),

            "max_grad_norm": float(
                epoch_max_grad_norm
            ),
        }

        history.append(
            epoch_result
        )

        print(
            f"    Epoch {epoch:02d}/{EPOCHS} "
            f"loss={train_loss:.6f} "
            f"val_f1={val_metrics['f1']:.6f} "
            f"val_auc={val_metrics['roc_auc']:.6f} "
            f"lr={current_lr:.6f} "
            f"clipped={epoch_clipped}/{epoch_batches} "
            f"max_grad={epoch_max_grad_norm:.4f} "
            f"time={elapsed:.1f}s"
        )

        # ----------------------------------------------------
        # BEST CHECKPOINT
        # ----------------------------------------------------

        if (
            val_metrics["f1"]
            > best_f1
        ):

            best_f1 = (
                val_metrics["f1"]
            )

            best_epoch = epoch

            best_state = {
                k: v.detach()
                .cpu()
                .clone()
                for k, v
                in model.state_dict().items()
            }

            patience_counter = 0

        else:

            patience_counter += 1

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            patience_counter
            >= PATIENCE
        ):

            print(
                f"    Early stopping after "
                f"{PATIENCE} epochs without "
                f"validation F1 improvement."
            )

            break

    # --------------------------------------------------------
    # RESTORE BEST MODEL
    # --------------------------------------------------------

    if best_state is not None:

        model.load_state_dict(
            best_state
        )

    return model, {
        "best_epoch": int(
            best_epoch
        ),

        "best_val_f1": float(
            best_f1
        ),

        "history": history,

        "grad_norms": grad_norms,
    }


# ============================================================
# RELATION-CONDITIONED ARCHITECTURE CHECK
# ============================================================

def verify_relation_conditioned_architecture():

    print("\n" + "=" * 70)
    print("RELATION-CONDITIONED ARCHITECTURE CHECK")
    print("=" * 70)

    set_seed(SEED)

    model = RelationConditionedSRSSNet(
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES,
        dim=MODEL_DIM,
        depth=DEPTH,
        dropout=DROPOUT,
    ).to(DEVICE)

    model.train()

    signature = model_signature(model)

    print(
        f"class: {signature['class']}"
    )

    print(
        f"parameters: "
        f"{signature['total_params']:,}"
    )

    x = torch.randn(
        32,
        NUM_FEATURES,
        device=DEVICE,
    )

    y = torch.randint(
        0,
        NUM_CLASSES,
        (32,),
        device=DEVICE,
    )

    logits = model(x)

    print(
        f"logits shape: {tuple(logits.shape)}"
    )

    assert tuple(logits.shape) == (
        32,
        NUM_CLASSES,
    )

    loss = nn.CrossEntropyLoss()(
        logits,
        y,
    )

    loss.backward()

    bad_gradients = []

    for name, param in model.named_parameters():

        if param.grad is None:
            bad_gradients.append(
                f"{name}:missing"
            )

        elif not torch.isfinite(
            param.grad
        ).all():
            bad_gradients.append(
                f"{name}:nonfinite"
            )

    print(
        f"loss: {loss.item():.8f}"
    )

    print(
        f"bad gradients: {bad_gradients}"
    )

    assert not bad_gradients, (
        f"Gradient check failed: {bad_gradients}"
    )

    state_classes = {
        module.__class__.__name__
        for module in model.modules()
        if (
            "RelationConditioned"
            in module.__class__.__name__
        )
    }

    print(
        "relation-conditioned modules: "
        f"{sorted(state_classes)}"
    )

    assert any(
        "RelationConditioned"
        in name
        for name in state_classes
    ), (
        "Relation-conditioned state module "
        "was not detected"
    )

    relation_parameter_names = [
        name
        for name in signature[
            "parameter_shapes"
        ]
        if any(
            key in name
            for key in (
                "forward_gate_r",
                "forward_input_r",
                "backward_gate_r",
                "backward_input_r",
            )
        )
    ]

    print(
        "relation-conditioned parameters: "
        f"{len(relation_parameter_names)}"
    )

    assert relation_parameter_names, (
        "No relation-conditioned gate/candidate "
        "parameters found"
    )

    print(
        "RELATION-CONDITIONED "
        "ARCHITECTURE TEST: PASS"
    )

    print("=" * 70)


# ============================================================
# SINGLE EXPERIMENT
# ============================================================

def run_experiment(
    dataset_name,
    model_name,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    train_limit,
    val_limit,
    seed,
):

    print("\n")
    print("=" * 70)
    print(
        f"{dataset_name.upper()} | {model_name}"
    )
    print("=" * 70)

    # Seed everything before subset selection,
    # DataLoader creation, and model initialization.
    set_seed(seed)

    # --------------------------------------------------------
    # SUBSETS
    # --------------------------------------------------------

    train_indices = make_small_subset(
        X_train,
        y_train,
        train_limit,
        seed,
    )

    val_indices = make_small_subset(
        X_val,
        y_val,
        val_limit,
        seed + 1,
    )

    X_train_small = X_train[
        train_indices
    ]

    y_train_small = y_train[
        train_indices
    ]

    X_val_small = X_val[
        val_indices
    ]

    y_val_small = y_val[
        val_indices
    ]

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = ArrayDataset(
        X_train_small,
        y_train_small,
    )

    val_dataset = ArrayDataset(
        X_val_small,
        y_val_small,
    )

    test_dataset = ArrayDataset(
        X_test,
        y_test,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_weights = compute_class_weights(
        y_train_small
    )

    print(
        f"    Train subset: "
        f"{len(train_dataset):,}"
    )

    print(
        f"    Validation subset: "
        f"{len(val_dataset):,}"
    )

    print(
        f"    Full test: "
        f"{len(test_dataset):,}"
    )

    print(
        f"    Class weights: "
        f"{class_weights.numpy()}"
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = build_model(
        model_name
    )

    signature = model_signature(
        model
    )

    print(
        f"    Model class: "
        f"{signature['class']}"
    )

    print(
        f"    Parameters: "
        f"{signature['total_params']:,}"
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    trained_model, train_info = (
        train_model(
            model,
            train_loader,
            val_loader,
            class_weights,
            DEVICE,
        )
    )

    # --------------------------------------------------------
    # FINAL TEST
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(
            DEVICE
        )
    )

    test_metrics = evaluate(
        trained_model,
        test_loader,
        criterion,
        DEVICE,
    )

    print("\n    TEST RESULTS")

    print(
        f"    accuracy  = "
        f"{test_metrics['accuracy']:.6f}"
    )

    print(
        f"    precision = "
        f"{test_metrics['precision']:.6f}"
    )

    print(
        f"    recall    = "
        f"{test_metrics['recall']:.6f}"
    )

    print(
        f"    F1        = "
        f"{test_metrics['f1']:.6f}"
    )

    print(
        f"    ROC-AUC    = "
        f"{test_metrics['roc_auc']:.6f}"
    )

    print(
        f"    PR-AUC     = "
        f"{test_metrics['pr_auc']:.6f}"
    )

    return {
        "dataset": dataset_name,
        "model": model_name,

        "seed": seed,

        "device": str(DEVICE),

        "config": {
            "num_features": NUM_FEATURES,
            "num_classes": NUM_CLASSES,
            "model_dim": MODEL_DIM,
            "depth": DEPTH,
            "dropout": DROPOUT,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "max_grad_norm": MAX_GRAD_NORM,
            "warmup_epochs": WARMUP_EPOCHS,
        },

        "model_signature": signature,

        "train_size": int(
            len(train_dataset)
        ),

        "val_size": int(
            len(val_dataset)
        ),

        "test_size": int(
            len(test_dataset)
        ),

        "class_weights": (
            class_weights
            .cpu()
            .numpy()
            .tolist()
        ),

        "training": train_info,

        "test": test_metrics,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SRSS-NET CONTROLLED ABLATION EXPERIMENT")
    print("=" * 70)

    print(
        f"Device: {DEVICE}"
    )

    if torch.cuda.is_available():

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    print(
        f"Seed: {SEED}"
    )

    print(
        f"Model dim: {MODEL_DIM}"
    )

    print(
        f"Depth: {DEPTH}"
    )

    print(
        f"LR: {LR}"
    )

    print(
        f"Weight decay: {WEIGHT_DECAY}"
    )

    print(
        f"Gradient clipping: "
        f"{MAX_GRAD_NORM}"
    )

    print(
        f"Warmup epochs: "
        f"{WARMUP_EPOCHS}"
    )

    # --------------------------------------------------------
    # VERIFY MODELS FIRST
    # --------------------------------------------------------

    verify_model_distinctness()
    verify_relation_context()
    verify_relation_conditioned_architecture()

    # --------------------------------------------------------
    # MODEL LIST
    # --------------------------------------------------------

    # Mechanism-focused multi-seed stability study.
    model_names = [
        "SRSS",
        "RelationConditionedSRSS",
        "CapacityMatchedSRSS",
    ]

    stability_seeds = [
        42,
        13,
        17,
        23,
        31,
    ]

    all_results = []

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    for dataset_name, config in DATASETS.items():

        print("\n")
        print("#" * 70)
        print(
            f"DATASET: {dataset_name.upper()}"
        )
        print("#" * 70)

        (
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
        ) = load_arrays(
            config["data_dir"]
        )

        print(
            f"X_train: {X_train.shape}"
        )

        print(
            f"X_val:   {X_val.shape}"
        )

        print(
            f"X_test:  {X_test.shape}"
        )

        print(
            f"y_train: {y_train.shape}"
        )

        print(
            f"y_val:   {y_val.shape}"
        )

        print(
            f"y_test:  {y_test.shape}"
        )

        # ----------------------------------------------------
        # RUN MODELS ACROSS MULTIPLE SEEDS
        # ----------------------------------------------------

        for seed in stability_seeds:

            print(
                "\n"
                + "-" * 70
            )
            print(
                f"{dataset_name.upper()} | SEED {seed}"
            )
            print(
                "-" * 70
            )

            for model_name in model_names:

                result = run_experiment(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    X_test=X_test,
                    y_test=y_test,
                    train_limit=config[
                        "train_limit"
                    ],
                    val_limit=config[
                        "val_limit"
                    ],
                    seed=seed,
                )

                all_results.append(
                    result
                )

                # Save after every model so an interruption
                # does not destroy completed results.

                output_file = (
                    OUTPUT_DIR
                    / "srss_ablation_stability_results.json"
                )

                with open(
                    output_file,
                    "w",
                ) as f:

                    json.dump(
                        all_results,
                        f,
                        indent=2,
                    )

                print(
                    f"\n    Saved results to "
                    f"{output_file}"
                )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("FINAL ABLATION SUMMARY")
    print("=" * 70)

    for result in all_results:

        test = result["test"]

        print(
            f"{result['dataset']:8s} | "
            f"{result['model']:15s} | "
            f"F1={test['f1']:.6f} | "
            f"ROC={test['roc_auc']:.6f} | "
            f"PR={test['pr_auc']:.6f}"
        )

    print("=" * 70)

    print(
        "\nIMPORTANT:"
    )

    print(
        "These are controlled diagnostic results only."
    )

    print(
        "Do not use them as final publication claims. "
        "RelationConditionedSRSS and CapacityMatchedSRSS "
        "have matched parameter counts, but their additional "
        "capacity is placed differently. These repeated runs "
        "are a diagnostic stability study and should not be "
        "used to claim a general performance advantage."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

