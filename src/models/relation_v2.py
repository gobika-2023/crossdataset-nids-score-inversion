"""
SRSS-v2: permutation-invariant relation network (no feature-index scan).

Fixes vs v1:
  1. Prior is used as LOG-prior logits, so unrelated features (prior 0) get ~0 weight
     instead of 71% of the softmax mass.
  2. Learnable residual is symmetric and zero-initialised (starts exactly at the prior).
  3. Relation-conditioned update replaces the 43-step recurrence: fully parallel, order-free.
Original files are untouched.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from .semantic_relations import build_semantic_prior


class RelationLayerV2(nn.Module):
    def __init__(self, dim=64, num_features=43, dropout=0.0, eps=1e-3, learn_residual=True, use_prior=True):
        super().__init__()
        prior = build_semantic_prior() if use_prior else torch.ones(num_features, num_features)
        self.register_buffer("log_prior", torch.log(prior + eps))
        self.residual = nn.Parameter(torch.zeros(num_features, num_features), requires_grad=learn_residual)
        self.value = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def relation(self):
        sym = 0.5 * (self.residual + self.residual.T)
        return F.softmax(self.log_prior + sym, dim=-1)

    def forward(self, x):                                   # x: [B, 43, D]
        msg = torch.einsum("ij,bjd->bid", self.relation(), self.value(x))
        msg = self.out(msg)
        g = self.gate(torch.cat([x, msg], dim=-1))          # relation-conditioned gate
        x = self.norm(x + self.drop(g * msg))
        return x + self.drop(self.ffn(self.ffn_norm(x)))


class SRSSNetV2(nn.Module):
    def __init__(self, num_features=43, num_classes=2, dim=64, depth=2, dropout=0.0,
                 learn_residual=True, use_prior=True):
        super().__init__()
        self.value_projection = nn.Linear(1, dim)
        self.feature_embedding = nn.Parameter(torch.randn(num_features, dim) * 0.02)
        self.input_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([RelationLayerV2(dim, num_features, dropout,
                                     learn_residual=learn_residual, use_prior=use_prior)
                                     for _ in range(depth)])
        self.pool = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, x):
        t = self.input_norm(self.value_projection(x.unsqueeze(-1)) + self.feature_embedding)
        for layer in self.layers:
            t = layer(t)
        w = torch.softmax(self.pool(t).squeeze(-1), dim=-1)
        return self.head((t * w.unsqueeze(-1)).sum(1))
