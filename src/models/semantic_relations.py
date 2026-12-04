"""
Semantic relation learning for shared43-v2.

This module constructs a fixed semantic prior from the shared feature
definitions and learns a symmetric residual relation matrix.

The original SemanticRelationLayer behavior is preserved.

An additional forward_with_context() method exposes the relation
message/context so that a downstream state-space block can explicitly
condition its state transition on semantic relational information.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# Exact shared43-v2 order.
FEATURE_NAMES = [
    "duration",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "fwd_bytes",
    "bwd_bytes",
    "total_bytes",
    "fwd_packet_ratio",
    "bwd_packet_ratio",
    "fwd_byte_ratio",
    "bwd_byte_ratio",
    "bytes_per_packet",
    "fwd_bytes_per_packet",
    "bwd_bytes_per_packet",
    "packet_rate",
    "byte_rate",
    "fwd_packet_rate",
    "bwd_packet_rate",
    "fwd_mean_packet_size",
    "bwd_mean_packet_size",
    "packet_size_min_proxy",
    "packet_size_max_proxy",
    "packet_size_mean",
    "packet_size_std_proxy",
    "fwd_iat_mean",
    "bwd_iat_mean",
    "fwd_iat_std",
    "bwd_iat_std",
    "fwd_iat_max",
    "bwd_iat_max",
    "fwd_iat_min",
    "bwd_iat_min",
    "packet_count_asymmetry",
    "byte_count_asymmetry",
    "packet_size_asymmetry",
    "iat_mean_asymmetry",
    "iat_std_asymmetry",
    "iat_max_asymmetry",
    "iat_min_asymmetry",
    "packet_rate_asymmetry",
    "is_tcp",
    "is_udp",
    "is_icmp",
]


GROUPS = {
    "volume": [
        "fwd_packets",
        "bwd_packets",
        "total_packets",
        "fwd_bytes",
        "bwd_bytes",
        "total_bytes",
    ],
    "ratios_rates": [
        "fwd_packet_ratio",
        "bwd_packet_ratio",
        "fwd_byte_ratio",
        "bwd_byte_ratio",
        "packet_rate",
        "byte_rate",
        "fwd_packet_rate",
        "bwd_packet_rate",
    ],
    "packet_size": [
        "fwd_mean_packet_size",
        "bwd_mean_packet_size",
        "packet_size_min_proxy",
        "packet_size_max_proxy",
        "packet_size_mean",
        "packet_size_std_proxy",
    ],
    "timing": [
        "duration",
        "fwd_iat_mean",
        "bwd_iat_mean",
        "fwd_iat_std",
        "bwd_iat_std",
        "fwd_iat_max",
        "bwd_iat_max",
        "fwd_iat_min",
        "bwd_iat_min",
    ],
    "asymmetry": [
        "packet_count_asymmetry",
        "byte_count_asymmetry",
        "packet_size_asymmetry",
        "iat_mean_asymmetry",
        "iat_std_asymmetry",
        "iat_max_asymmetry",
        "iat_min_asymmetry",
        "packet_rate_asymmetry",
    ],
    "protocol": [
        "is_tcp",
        "is_udp",
        "is_icmp",
    ],
}


def build_semantic_prior(names=FEATURE_NAMES):
    """
    Build a symmetric prior adjacency matrix.

    Edges are stronger when features belong to the same semantic group,
    with explicit cross-group relations for derived quantities.
    """
    n = len(names)
    idx = {name: i for i, name in enumerate(names)}

    prior = torch.zeros(n, n)

    # Self connections.
    prior.fill_diagonal_(1.0)

    # Same semantic family.
    for group in GROUPS.values():
        ids = [idx[x] for x in group]

        for i in ids:
            for j in ids:
                if i != j:
                    prior[i, j] = 0.50

    def connect(a, b, value=0.75):
        i, j = idx[a], idx[b]

        prior[i, j] = max(prior[i, j], value)
        prior[j, i] = max(prior[j, i], value)

    pairs = [
        ("fwd_packets", "total_packets"),
        ("bwd_packets", "total_packets"),
        ("fwd_bytes", "total_bytes"),
        ("bwd_bytes", "total_bytes"),
        ("duration", "packet_rate"),
        ("duration", "byte_rate"),
        ("fwd_packets", "fwd_packet_ratio"),
        ("bwd_packets", "bwd_packet_ratio"),
        ("fwd_bytes", "fwd_byte_ratio"),
        ("bwd_bytes", "bwd_byte_ratio"),
        ("fwd_packets", "fwd_packet_rate"),
        ("bwd_packets", "bwd_packet_rate"),
        ("fwd_bytes", "fwd_bytes_per_packet"),
        ("bwd_bytes", "bwd_bytes_per_packet"),
        ("fwd_iat_mean", "iat_mean_asymmetry"),
        ("bwd_iat_mean", "iat_mean_asymmetry"),
        ("fwd_iat_std", "iat_std_asymmetry"),
        ("bwd_iat_std", "iat_std_asymmetry"),
        ("fwd_iat_max", "iat_max_asymmetry"),
        ("bwd_iat_max", "iat_max_asymmetry"),
        ("fwd_iat_min", "iat_min_asymmetry"),
        ("bwd_iat_min", "iat_min_asymmetry"),
        ("fwd_packets", "packet_count_asymmetry"),
        ("bwd_packets", "packet_count_asymmetry"),
        ("fwd_bytes", "byte_count_asymmetry"),
        ("bwd_bytes", "byte_count_asymmetry"),
        ("fwd_packet_rate", "packet_rate_asymmetry"),
        ("bwd_packet_rate", "packet_rate_asymmetry"),
    ]

    for a, b in pairs:
        connect(a, b)

    return prior


class SemanticRelationLayer(nn.Module):
    """
    Relation-aware message passing over the 43 semantic variables.

    Original output:

        relation-aware token representation

    Additional output:

        relation_context

    The latter is the learned semantic message before the gating
    residual is applied. It is used by the genuinely
    relation-conditioned state-space model.
    """

    def __init__(
        self,
        num_features=43,
        dim=96,
        dropout=0.15,
        relation_temperature=1.0,
    ):
        super().__init__()

        if num_features != 43:
            raise ValueError(
                "SRSS-Net requires exactly 43 shared features."
            )

        self.num_features = num_features
        self.dim = dim
        self.temperature = relation_temperature

        prior = build_semantic_prior()

        self.register_buffer(
            "semantic_prior",
            prior,
        )

        self.relation_residual = nn.Parameter(
            torch.zeros(
                num_features,
                num_features,
            )
        )

        self.value = nn.Linear(
            dim,
            dim,
            bias=False,
        )

        self.message = nn.Linear(
            dim,
            dim,
            bias=False,
        )

        self.gate = nn.Sequential(
            nn.Linear(
                dim * 2,
                dim,
            ),
            nn.GELU(),
            nn.Linear(
                dim,
                dim,
            ),
            nn.Sigmoid(),
        )

        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def relation_matrix(self):
        """
        Return the normalized symmetric semantic relation matrix.
        """
        residual = 0.5 * (
            self.relation_residual
            + self.relation_residual.transpose(0, 1)
        )

        logits = (
            self.semantic_prior
            + residual
        )

        return F.softmax(
            logits / self.temperature,
            dim=-1,
        )

    def _compute_context(self, x):
        """
        Compute semantic relational message.

        Returns:
            relation_context: [B, 43, D]
        """
        relation = self.relation_matrix()

        values = self.value(x)

        messages = torch.einsum(
            "ij,bjd->bid",
            relation,
            self.message(values),
        )

        return messages

    def forward_with_context(self, x):
        """
        Relation propagation plus explicit context exposure.

        Returns:
            updated:
                relation-enhanced token representation

            context:
                semantic relation message used to produce the update

        This method does not change the original forward behavior.
        """
        messages = self._compute_context(x)

        gate = self.gate(
            torch.cat(
                [x, messages],
                dim=-1,
            )
        )

        updated = self.norm(
            x
            + self.dropout(
                gate * messages
            )
        )

        return updated, messages

    def forward(self, x):
        updated, _ = self.forward_with_context(x)
        return updated
