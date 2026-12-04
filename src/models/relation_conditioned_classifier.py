"""
Experimental relation-conditioned SRSS model.

This model is deliberately separate from the validated SRSSNet.

Pipeline:

    semantic features
        ↓
    feature/value embedding
        ↓
    semantic relation layer
        ↓
    relation-enhanced tokens + explicit relation context
        ↓
    relation-conditioned bidirectional state dynamics
        ↓
    semantic pooling
        ↓
    classifier
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .semantic_relations import SemanticRelationLayer
from .state_space import RelationConditionedStateBlock


class RelationConditionedSRSSNet(nn.Module):

    def __init__(
        self,
        num_features=43,
        num_classes=2,
        dim=64,
        depth=2,
        dropout=0.0,
    ):
        super().__init__()

        if num_features != 43:
            raise ValueError(
                "RelationConditionedSRSSNet requires exactly 43 features."
            )

        self.num_features = num_features
        self.dim = dim
        self.depth = depth

        self.value_projection = nn.Linear(
            1,
            dim,
        )

        self.feature_embedding = nn.Parameter(
            torch.randn(
                num_features,
                dim,
            ) * 0.02
        )

        self.input_norm = nn.LayerNorm(
            dim
        )

        self.relation = SemanticRelationLayer(
            num_features=num_features,
            dim=dim,
            dropout=dropout,
        )

        self.state_blocks = nn.ModuleList([
            RelationConditionedStateBlock(
                dim=dim,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.pool = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(
                dim,
                1,
            ),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(
                dim,
                dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                dim,
                num_classes,
            ),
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

        tokens = self.input_norm(
            tokens
        )

        # Explicitly expose relation context.
        tokens, relation_context = (
            self.relation.forward_with_context(
                tokens
            )
        )

        for block in self.state_blocks:
            tokens = block(
                tokens,
                relation_context,
            )

        scores = self.pool(
            tokens
        ).squeeze(-1)

        weights = torch.softmax(
            scores,
            dim=-1,
        )

        representation = torch.sum(
            tokens
            * weights.unsqueeze(-1),
            dim=1,
        )

        return self.head(
            representation
        )


# Compatibility alias.
RelationConditionedIDS = RelationConditionedSRSSNet
