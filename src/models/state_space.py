"""
Semantic state-space components for SRSS-Net.

Contains:

1. BidirectionalSemanticStateSpace
   Original relation-independent state-space block.

2. RelationConditionedBidirectionalStateSpace
   Experimental state-space block whose gate and candidate explicitly
   depend on semantic relation context.

3. SemanticStateBlock
   Original SRSS residual block.

4. RelationConditionedStateBlock
   Experimental relation-conditioned residual block.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BidirectionalSemanticStateSpace(nn.Module):
    """
    Original relation-independent recurrent semantic scan.

    x:
        [B, 43, D]

    State update:

        s_t =
            alpha_t * s_{t-1}
            +
            (1-alpha_t) * candidate_t

    where alpha and candidate depend only on x_t.
    """

    def __init__(
        self,
        dim=96,
        dropout=0.15,
    ):
        super().__init__()

        self.dim = dim

        self.forward_gate = nn.Linear(
            dim,
            dim,
        )

        self.forward_input = nn.Linear(
            dim,
            dim,
        )

        self.forward_output = nn.Linear(
            dim,
            dim,
        )

        self.backward_gate = nn.Linear(
            dim,
            dim,
        )

        self.backward_input = nn.Linear(
            dim,
            dim,
        )

        self.backward_output = nn.Linear(
            dim,
            dim,
        )

        self.mix = nn.Linear(
            dim * 2,
            dim,
        )

        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def _scan(
        self,
        x,
        gate_layer,
        input_layer,
        output_layer,
    ):
        alpha = torch.sigmoid(
            gate_layer(x)
        )

        candidate = torch.tanh(
            input_layer(x)
        )

        state = torch.zeros(
            x.size(0),
            self.dim,
            device=x.device,
            dtype=x.dtype,
        )

        outputs = []

        for t in range(x.size(1)):
            state = (
                alpha[:, t] * state
                + (
                    1.0 - alpha[:, t]
                )
                * candidate[:, t]
            )

            outputs.append(state)

        states = torch.stack(
            outputs,
            dim=1,
        )

        return output_layer(states)

    def forward(self, x):

        forward = self._scan(
            x,
            self.forward_gate,
            self.forward_input,
            self.forward_output,
        )

        reverse_x = torch.flip(
            x,
            dims=[1],
        )

        backward = self._scan(
            reverse_x,
            self.backward_gate,
            self.backward_input,
            self.backward_output,
        )

        backward = torch.flip(
            backward,
            dims=[1],
        )

        combined = self.mix(
            torch.cat(
                [forward, backward],
                dim=-1,
            )
        )

        return self.norm(
            x + self.dropout(combined)
        )


class SemanticStateBlock(nn.Module):
    """
    Original SRSS state block.
    """

    def __init__(
        self,
        dim=96,
        dropout=0.15,
    ):
        super().__init__()

        self.state = BidirectionalSemanticStateSpace(
            dim=dim,
            dropout=dropout,
        )

        self.ffn_norm = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(
                dim,
                dim * 2,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                dim * 2,
                dim,
            ),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = self.state(x)

        return x + self.ffn(
            self.ffn_norm(x)
        )


class RelationConditionedBidirectionalSemanticStateSpace(nn.Module):
    """
    Genuinely relation-conditioned bidirectional state dynamics.

    The relation context explicitly modifies BOTH:

        1. the state retention/update gate
        2. the state candidate

    Forward direction:

        alpha_t =
            sigmoid(
                W_x x_t
                +
                W_r r_t
            )

        candidate_t =
            tanh(
                W_x' x_t
                +
                W_r' r_t
            )

        state_t =
            alpha_t * state_{t-1}
            +
            (1-alpha_t) * candidate_t

    where r_t is the semantic relation context.

    The backward direction uses independent parameters.

    This is intentionally implemented with the same sequential
    recurrence as the validated original state-space module so that
    the architectural comparison does not simultaneously introduce
    a computational optimization.
    """

    def __init__(
        self,
        dim=96,
        dropout=0.15,
    ):
        super().__init__()

        self.dim = dim

        # Forward direction.
        self.forward_gate_x = nn.Linear(
            dim,
            dim,
        )

        self.forward_gate_r = nn.Linear(
            dim,
            dim,
            bias=False,
        )

        self.forward_input_x = nn.Linear(
            dim,
            dim,
        )

        self.forward_input_r = nn.Linear(
            dim,
            dim,
            bias=False,
        )

        self.forward_output = nn.Linear(
            dim,
            dim,
        )

        # Backward direction.
        self.backward_gate_x = nn.Linear(
            dim,
            dim,
        )

        self.backward_gate_r = nn.Linear(
            dim,
            dim,
            bias=False,
        )

        self.backward_input_x = nn.Linear(
            dim,
            dim,
        )

        self.backward_input_r = nn.Linear(
            dim,
            dim,
            bias=False,
        )

        self.backward_output = nn.Linear(
            dim,
            dim,
        )

        self.mix = nn.Linear(
            dim * 2,
            dim,
        )

        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def _scan(
        self,
        x,
        relation_context,
        gate_x,
        gate_r,
        input_x,
        input_r,
        output_layer,
    ):
        alpha = torch.sigmoid(
            gate_x(x)
            + gate_r(relation_context)
        )

        candidate = torch.tanh(
            input_x(x)
            + input_r(relation_context)
        )

        state = torch.zeros(
            x.size(0),
            self.dim,
            device=x.device,
            dtype=x.dtype,
        )

        outputs = []

        for t in range(x.size(1)):
            state = (
                alpha[:, t] * state
                + (
                    1.0 - alpha[:, t]
                )
                * candidate[:, t]
            )

            outputs.append(state)

        states = torch.stack(
            outputs,
            dim=1,
        )

        return output_layer(states)

    def forward(
        self,
        x,
        relation_context,
    ):
        if x.shape != relation_context.shape:
            raise ValueError(
                "x and relation_context must have identical shapes, "
                f"got {tuple(x.shape)} and "
                f"{tuple(relation_context.shape)}"
            )

        forward = self._scan(
            x,
            relation_context,
            self.forward_gate_x,
            self.forward_gate_r,
            self.forward_input_x,
            self.forward_input_r,
            self.forward_output,
        )

        reverse_x = torch.flip(
            x,
            dims=[1],
        )

        reverse_relation = torch.flip(
            relation_context,
            dims=[1],
        )

        backward = self._scan(
            reverse_x,
            reverse_relation,
            self.backward_gate_x,
            self.backward_gate_r,
            self.backward_input_x,
            self.backward_input_r,
            self.backward_output,
        )

        backward = torch.flip(
            backward,
            dims=[1],
        )

        combined = self.mix(
            torch.cat(
                [forward, backward],
                dim=-1,
            )
        )

        return self.norm(
            x + self.dropout(combined)
        )


class RelationConditionedStateBlock(nn.Module):
    """
    Residual block using genuine relation-conditioned state dynamics.
    """

    def __init__(
        self,
        dim=96,
        dropout=0.15,
    ):
        super().__init__()

        self.state = (
            RelationConditionedBidirectionalSemanticStateSpace(
                dim=dim,
                dropout=dropout,
            )
        )

        self.ffn_norm = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(
                dim,
                dim * 2,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                dim * 2,
                dim,
            ),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x,
        relation_context,
    ):
        x = self.state(
            x,
            relation_context,
        )

        return x + self.ffn(
            self.ffn_norm(x)
        )
