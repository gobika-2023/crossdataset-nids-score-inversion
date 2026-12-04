import torch
import torch.nn as nn


class TransformerEncoder(nn.Module):

    def __init__(
        self,
        input_features=43,
        d_model=64,
        nhead=4,
        layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.embedding = nn.Linear(
            1,
            d_model
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        # [B, 43] → [B, 43, 1]
        x = x.unsqueeze(-1)

        # [B, 43, 1] → [B, 43, d_model]
        x = self.embedding(x)

        x = self.encoder(x)

        # Global representation
        x = x.mean(dim=1)

        return self.dropout(x)
