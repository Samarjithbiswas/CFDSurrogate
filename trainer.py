"""GNN training config and trainer. Author: Samarjith Biswas"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import logging, time
import torch, numpy as np
from cfdsurrogate.models.graph_net import CFDGraphNet

logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    epochs: int = 300
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    hidden_dim: int = 128
    n_message_passing: int = 15
    batch_size: int = 1  # GNNs often train one graph per step
    scheduler_step: int = 50
    scheduler_gamma: float = 0.5
    seed: int = 42
    device: str = "auto"
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 10

    def __post_init__(self):
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)


class GNNTrainer:
    """Trainer for CFDGraphNet on graph-structured CFD data."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.model = CFDGraphNet(
            hidden_dim=config.hidden_dim,
            n_message_passing=config.n_message_passing,
        ).to(self.device)
        self.history = {"train_loss": [], "val_loss": []}

    def fit(self, data_path: str) -> dict:
        """Train on saved graph data."""
        data = np.load(data_path, allow_pickle=True)
        graphs = data["graphs"]  # List of dicts

        n_val = max(1, int(len(graphs) * 0.1))
        train_graphs = graphs[:-n_val]
        val_graphs = graphs[-n_val:]

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, self.config.scheduler_step, self.config.scheduler_gamma,
        )

        logger.info(f"Training GNN ({self.model.count_parameters():,} params) on {len(train_graphs)} graphs")
        start = time.time()
        best_val = float("inf")

        for epoch in range(self.config.epochs):
            self.model.train()
            ep_loss = 0.0
            indices = np.random.permutation(len(train_graphs))

            for idx in indices:
                g = train_graphs[idx]
                nf = torch.tensor(g["node_features"], dtype=torch.float32).to(self.device)
                ef = torch.tensor(g["edge_features"], dtype=torch.float32).to(self.device)
                s = torch.tensor(g["senders"], dtype=torch.long).to(self.device)
                r = torch.tensor(g["receivers"], dtype=torch.long).to(self.device)
                target = torch.tensor(g["targets"], dtype=torch.float32).to(self.device)

                optimizer.zero_grad()
                pred = self.model(nf, ef, s, r)
                loss = torch.nn.functional.mse_loss(pred, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item()

            scheduler.step()
            train_loss = ep_loss / len(train_graphs)
            val_loss = self._validate(val_graphs)
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            if val_loss < best_val:
                best_val = val_loss

            if (epoch + 1) % self.config.log_interval == 0:
                logger.info(f"Epoch {epoch+1}/{self.config.epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

        logger.info(f"Done in {time.time()-start:.1f}s. Best val: {best_val:.6f}")
        return self.history

    @torch.no_grad()
    def _validate(self, graphs):
        self.model.eval()
        total = 0.0
        for g in graphs:
            nf = torch.tensor(g["node_features"], dtype=torch.float32).to(self.device)
            ef = torch.tensor(g["edge_features"], dtype=torch.float32).to(self.device)
            s = torch.tensor(g["senders"], dtype=torch.long).to(self.device)
            r = torch.tensor(g["receivers"], dtype=torch.long).to(self.device)
            target = torch.tensor(g["targets"], dtype=torch.float32).to(self.device)
            pred = self.model(nf, ef, s, r)
            total += torch.nn.functional.mse_loss(pred, target).item()
        return total / max(len(graphs), 1)

    def save(self, path: str = "checkpoints/gnn_model.pt"):
        self.model.save(path)
