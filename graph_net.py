"""
Graph Neural Network for steady-state CFD prediction on unstructured meshes.

Implements the Encode-Process-Decode architecture inspired by MeshGraphNets
(Pfaff et al., ICLR 2021) adapted for steady-state aerodynamic prediction.

Architecture:
    Encoder:  node_features → node_embed (MLP)
              edge_features → edge_embed (MLP)
    Processor: M rounds of message passing (GraphNetwork blocks)
              Each block: edge_update → node_update with residual connections
    Decoder:  node_embed → predicted fields (MLP)

The message passing implements:
    e'_{ij} = φ_e(e_{ij}, v_i, v_j)           [edge update]
    v'_i    = φ_v(v_i, Σ_j e'_{ij})           [node update with aggregation]

where φ_e and φ_v are MLPs, and the sum is over all neighbors j of node i.

Author: Samarjith Biswas
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import numpy as np

logger = logging.getLogger(__name__)


class MLP(nn.Module):
    """Multi-layer perceptron with LayerNorm (standard in GNN literature)."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 n_layers: int = 2, activation: str = "relu"):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim)]
        if activation == "relu":
            act_fn = nn.ReLU
        else:
            act_fn = nn.GELU

        for _ in range(n_layers - 1):
            layers.extend([act_fn(), nn.Linear(hidden_dim, hidden_dim)])
        layers.extend([act_fn(), nn.Linear(hidden_dim, output_dim)])
        layers.append(nn.LayerNorm(output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphNetworkBlock(nn.Module):
    """Single message-passing block with edge and node updates.

    Implements one round of message passing:
        1. Edge update: e'_{ij} = φ_e(cat(e_{ij}, v_i, v_j))
        2. Aggregation: agg_i = Σ_j e'_{ij}
        3. Node update: v'_i = φ_v(cat(v_i, agg_i))

    Both updates use residual connections for stable deep networks.

    Args:
        node_dim: Node embedding dimension
        edge_dim: Edge embedding dimension
        hidden_dim: MLP hidden width
    """

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int):
        super().__init__()
        # Edge update MLP: takes (edge_feat, sender_node, receiver_node)
        self.edge_mlp = MLP(edge_dim + 2 * node_dim, hidden_dim, edge_dim)
        # Node update MLP: takes (node_feat, aggregated_edges)
        self.node_mlp = MLP(node_dim + edge_dim, hidden_dim, node_dim)

    def forward(
        self,
        node_features: torch.Tensor,    # (N_nodes, node_dim)
        edge_features: torch.Tensor,    # (N_edges, edge_dim)
        senders: torch.Tensor,          # (N_edges,) int — sender node indices
        receivers: torch.Tensor,        # (N_edges,) int — receiver node indices
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One message-passing round.

        Returns:
            Updated (node_features, edge_features)
        """
        n_nodes = node_features.shape[0]

        # === Edge update ===
        sender_features = node_features[senders]    # (N_edges, node_dim)
        receiver_features = node_features[receivers] # (N_edges, node_dim)
        edge_input = torch.cat([edge_features, sender_features, receiver_features], dim=-1)
        edge_update = self.edge_mlp(edge_input)
        edge_features = edge_features + edge_update  # Residual

        # === Aggregation: sum incoming edge features per node ===
        aggregated = torch.zeros(n_nodes, edge_features.shape[-1],
                                 device=edge_features.device, dtype=edge_features.dtype)
        aggregated.scatter_add_(0, receivers.unsqueeze(-1).expand_as(edge_features), edge_features)

        # === Node update ===
        node_input = torch.cat([node_features, aggregated], dim=-1)
        node_update = self.node_mlp(node_input)
        node_features = node_features + node_update  # Residual

        return node_features, edge_features


class CFDGraphNet(nn.Module):
    """Graph Neural Network for steady-state CFD prediction.

    Learns the mapping:
        (mesh_graph, boundary_conditions) → (pressure, velocity_x, velocity_y)

    Input node features (per node):
        - x, y coordinates (2)
        - boundary type: 0=interior, 1=wall, 2=inlet, 3=outlet, 4=farfield (1, one-hot or scalar)
        - inlet velocity (u_inf, v_inf) (2)
        - angle of attack parameter (1)
        Total: 6 input features

    Input edge features (per edge):
        - relative position (dx, dy) (2)
        - edge length |dx, dy| (1)
        Total: 3 edge features

    Output node features:
        - pressure coefficient Cp (1)
        - velocity_x / u_inf (1)
        - velocity_y / u_inf (1)
        Total: 3 output fields

    Args:
        node_input_dim: Raw node feature dimension (default 6)
        edge_input_dim: Raw edge feature dimension (default 3)
        hidden_dim: Embedding dimension (default 128)
        n_message_passing: Number of message passing rounds (default 15)
        output_dim: Number of predicted fields (default 3)
    """

    def __init__(
        self,
        node_input_dim: int = 6,
        edge_input_dim: int = 3,
        hidden_dim: int = 128,
        n_message_passing: int = 15,
        output_dim: int = 3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_mp = n_message_passing

        # Encoder MLPs
        self.node_encoder = MLP(node_input_dim, hidden_dim, hidden_dim)
        self.edge_encoder = MLP(edge_input_dim, hidden_dim, hidden_dim)

        # Processor: M message-passing blocks
        self.processor_blocks = nn.ModuleList([
            GraphNetworkBlock(hidden_dim, hidden_dim, hidden_dim)
            for _ in range(n_message_passing)
        ])

        # Decoder MLP
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            node_features: (N_nodes, node_input_dim)
            edge_features: (N_edges, edge_input_dim)
            senders: (N_edges,) sender node indices
            receivers: (N_edges,) receiver node indices

        Returns:
            Predicted fields at each node: (N_nodes, output_dim)
        """
        # Encode
        v = self.node_encoder(node_features)
        e = self.edge_encoder(edge_features)

        # Process: M rounds of message passing
        for block in self.processor_blocks:
            v, e = block(v, e, senders, receivers)

        # Decode
        output = self.decoder(v)
        return output

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.state_dict(),
            "hidden_dim": self.hidden_dim,
            "n_message_passing": self.n_mp,
            "version": "1.0.0",
        }, path)
        logger.info(f"Model saved to {path} ({self.count_parameters():,} params)")

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> CFDGraphNet:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = cls(
            hidden_dim=ckpt.get("hidden_dim", 128),
            n_message_passing=ckpt.get("n_message_passing", 15),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        return model
