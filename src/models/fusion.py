import torch
import torch.nn as nn


class GatedFusion(nn.Module):

    def __init__(self, hidden_dim=64):

        super().__init__()

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, cnn_features, transformer_features):

        gate_input = torch.cat(
            [
                cnn_features,
                transformer_features
            ],
            dim=1
        )

        gate = self.gate(gate_input)

        fused = (
            gate * cnn_features
            +
            (1.0 - gate) * transformer_features
        )

        return fused
