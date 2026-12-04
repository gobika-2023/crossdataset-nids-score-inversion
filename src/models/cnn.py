import torch
import torch.nn as nn


class CNNEncoder(nn.Module):

    def __init__(
        self,
        input_features=43,
        hidden_dim=64,
        dropout=0.2
    ):
        super().__init__()

        self.network = nn.Sequential(

            nn.Conv1d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm1d(32),
            nn.GELU(),

            nn.Conv1d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):

        # [B, 43] → [B, 1, 43]
        x = x.unsqueeze(1)

        x = self.network(x)

        return self.projection(x)
