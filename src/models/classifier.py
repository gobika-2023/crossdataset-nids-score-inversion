"""
SRSS-Net:
Semantic Relational State-Space Network.

This is NOT a CNN+Transformer fusion model.

Input:
    [batch, 43]

Output:
    [batch, 2]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .semantic_relations import SemanticRelationLayer
from .state_space import SemanticStateBlock


class SRSSNet(nn.Module):

    def __init__(
        self,
        num_features=43,
        num_classes=2,
        dim=96,
        depth=3,
        dropout=0.15,
    ):
        super().__init__()

        if num_features != 43:
            raise ValueError(
                "SRSS-Net requires exactly 43 shared semantic features."
            )

        self.num_features = num_features
        self.dim = dim

        # Each scalar semantic feature becomes a token.
        self.value_projection = nn.Linear(1, dim)

        # Learned identity of each semantic variable.
        self.feature_embedding = nn.Parameter(
            torch.randn(num_features, dim) * 0.02
        )

        self.input_norm = nn.LayerNorm(dim)

        self.relation = SemanticRelationLayer(
            num_features=num_features,
            dim=dim,
            dropout=dropout,
        )

        self.state_blocks = nn.ModuleList([
            SemanticStateBlock(
                dim=dim,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        # Learned semantic pooling.
        self.pool = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 1),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes),
        )

    def forward(self, x):

        if x.ndim != 2:
            raise ValueError(
                f"Expected [batch,43], got {tuple(x.shape)}"
            )

        if x.shape[1] != 43:
            raise ValueError(
                f"Expected 43 semantic features, got {x.shape[1]}"
            )

        tokens = self.value_projection(
            x.unsqueeze(-1)
        )

        tokens = (
            tokens
            + self.feature_embedding.unsqueeze(0)
        )

        tokens = self.input_norm(tokens)

        # Explicit semantic relation propagation.
        tokens = self.relation(tokens)

        # State-space dynamics.
        for block in self.state_blocks:
            tokens = block(tokens)

        # Semantic importance pooling.
        scores = self.pool(tokens).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)

        representation = torch.sum(
            tokens * weights.unsqueeze(-1),
            dim=1,
        )

        return self.head(representation)


# Compatibility name for existing imports.
SemanticDualBranchIDS = SRSSNet
