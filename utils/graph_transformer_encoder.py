"""
Transformer encoder over ROI tokens per time step for dynamic brain graphs.

Output layout matches REDGSL: embs of shape (T, N, hidden_dim).
Auxiliary losses are empty / zero so GMAE can set edge_loss_weight=0,
inter_loss_weight=0.

This is an ROI-token Transformer encoder. Graph structure is assumed to be
encoded in node features, such as FC correlation profiles and SPE positional
encodings.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class DynamicGraphTransformerEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int = 4,
        nhead: int = 8,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.1,
        temporal_layers: int = 0,
    ):
        super().__init__()

        if hidden_dim % nhead != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by nhead ({nhead})"
            )

        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.temporal_layers = int(temporal_layers)

        self.input_proj = nn.Linear(in_dim, hidden_dim)

        ff = dim_feedforward if dim_feedforward is not None else 4 * hidden_dim

        spatial_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            spatial_layer,
            num_layers=num_layers,
        )

        if self.temporal_layers > 0:
            temporal_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=nhead,
                dim_feedforward=ff,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )

            self.temporal_encoder = nn.TransformerEncoder(
                temporal_layer,
                num_layers=self.temporal_layers,
            )
        else:
            self.temporal_encoder = None

    def forward(
        self,
        node_embeddings: List[torch.Tensor],
        adj_matrices: Optional[List] = None,
        timestamp: Optional[int] = None,
    ) -> Tuple[torch.Tensor, list, torch.Tensor]:
        """
        Args:
            node_embeddings:
                List of length T. Each item has shape (N, in_dim).
                The input features should already contain graph information,
                e.g. FC profile + SPE positional encoding.

            adj_matrices:
                Unused. Kept for API compatibility with REDGSL.

            timestamp:
                Optional. If None, inferred from len(node_embeddings).

        Returns:
            embs:
                Tensor of shape (T, N, hidden_dim).

            edge_losses:
                Empty list.

            inter_loss:
                Scalar zero tensor on the same device as inputs.
        """
        if len(node_embeddings) == 0:
            raise ValueError("node_embeddings must be a non-empty list")

        if timestamp is None:
            timestamp = len(node_embeddings)

        if timestamp != len(node_embeddings):
            raise ValueError(
                f"timestamp ({timestamp}) must equal len(node_embeddings) "
                f"({len(node_embeddings)})"
            )

        _ = adj_matrices

        device = node_embeddings[0].device
        model_dtype = self.input_proj.weight.dtype

        outs = []

        for t in range(timestamp):
            x = node_embeddings[t]

            if x.dim() != 2:
                raise ValueError(
                    f"node_embeddings[{t}] must have shape (N, in_dim), "
                    f"got {tuple(x.shape)}"
                )

            if x.size(-1) != self.in_dim:
                raise ValueError(
                    f"node_embeddings[{t}] feature dim must be {self.in_dim}, "
                    f"got {x.size(-1)}"
                )

            x = x.to(device=device, dtype=model_dtype)

            # [N, in_dim] -> [1, N, in_dim]
            x = x.unsqueeze(0)

            h = self.input_proj(x)
            h = self.encoder(h)

            # [1, N, hidden_dim] -> [N, hidden_dim]
            outs.append(h.squeeze(0))

        # [T, N, hidden_dim]
        embs = torch.stack(outs, dim=0)

        if self.temporal_encoder is not None:
            # For each ROI, model its temporal trajectory:
            # [T, N, H] -> [N, T, H]
            embs = embs.transpose(0, 1)
            embs = self.temporal_encoder(embs)
            embs = embs.transpose(0, 1)

        inter_loss = torch.zeros(
            (),
            device=device,
            dtype=model_dtype,
        )

        return embs, [], inter_loss