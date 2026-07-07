"""Torch-based nonlinear message-passing model used in the synthetic study."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


def torch_available() -> bool:
    try:
        import torch
    except Exception: 
        return False
    return True


def _require_torch():
    try:
        import torch 

        return torch
    except Exception as exc: 
        raise RuntimeError(
            "This project is torch-only. Install a working PyTorch build before running experiments."
        ) from exc


@dataclass
class TrainingConfig:
    hidden_dim: int = 8
    learning_rate: float = 0.05
    epochs: int = 250
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = "auto"
    use_self_term: bool = True


def resolve_device(device: str) -> str:
    torch = _require_torch()
    requested = device.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device, but CUDA is not available.")
        return "cuda"
    if requested == "mps":
        mps_available = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        if not mps_available:
            raise RuntimeError("Requested MPS device, but MPS is not available.")
        return "mps"
    if requested == "cpu":
        return "cpu"
    raise ValueError(f"Unknown device: {device}")


class DirectedReLUGNN:
    def __init__(self, config: TrainingConfig):
        torch = _require_torch()
        self.torch = torch
        self.config = config
        self.device = resolve_device(config.device)
        self.torch_device = torch.device(self.device)

        torch.manual_seed(config.seed)
        hidden = config.hidden_dim
        scale = 0.2

        self.params: Dict[str, "torch.Tensor"] = {
            "w_in": (torch.randn(hidden, device=self.torch_device, dtype=torch.float32) * scale).requires_grad_(),
            "W_msg": (
                torch.randn(hidden, hidden, device=self.torch_device, dtype=torch.float32) * scale
            ).requires_grad_(),
            "b": torch.zeros(hidden, device=self.torch_device, dtype=torch.float32, requires_grad=True),
            "w_out": (torch.randn(hidden, device=self.torch_device, dtype=torch.float32) * scale).requires_grad_(),
            "c": torch.zeros(1, device=self.torch_device, dtype=torch.float32, requires_grad=True),
        }
        if config.use_self_term:
            self.params["W_self"] = (
                torch.randn(hidden, hidden, device=self.torch_device, dtype=torch.float32) * scale
            ).requires_grad_()

        decay_params = [
            self.params["w_in"],
            self.params["W_msg"],
            self.params["b"],
            self.params["w_out"],
        ]
        if config.use_self_term:
            decay_params.insert(1, self.params["W_self"])
        no_decay_params = [self.params["c"]]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": config.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=config.learning_rate,
        )

    def _to_tensors(
        self,
        features: np.ndarray,
        labels: Optional[np.ndarray],
        transition: np.ndarray,
        target_mask: np.ndarray,
    ):
        torch = self.torch
        features_t = torch.as_tensor(features, dtype=torch.float32, device=self.torch_device)
        labels_t = None if labels is None else torch.as_tensor(labels, dtype=torch.float32, device=self.torch_device)
        transition_t = torch.as_tensor(transition, dtype=torch.float32, device=self.torch_device)
        target_mask_t = torch.as_tensor(target_mask, dtype=torch.bool, device=self.torch_device)
        return features_t, labels_t, transition_t, target_mask_t

    def _forward(self, features, transition, target_mask, depth: int):
        torch = self.torch
        h = features.unsqueeze(-1) * self.params["w_in"].view(1, 1, -1)
        for _ in range(depth):
            pt_h = torch.einsum("ij,bjd->bid", transition.T, h)
            self_term = 0.0
            if self.config.use_self_term:
                self_term = torch.einsum("bnd,dk->bnk", h, self.params["W_self"])
            a = (
                self_term
                + torch.einsum("bnd,dk->bnk", pt_h, self.params["W_msg"])
                + self.params["b"].view(1, 1, -1)
            )
            h = torch.relu(a)
        pooled = h[:, target_mask, :].mean(dim=1)
        logits = pooled @ self.params["w_out"] + self.params["c"][0]
        return logits

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        transition: np.ndarray,
        target_mask: np.ndarray,
        depth: int,
    ) -> List[float]:
        torch = self.torch
        features_t, labels_t, transition_t, target_mask_t = self._to_tensors(features, labels, transition, target_mask)
        losses: List[float] = []
        for _ in range(self.config.epochs):
            self.optimizer.zero_grad()
            logits = self._forward(features_t, transition_t, target_mask_t, depth)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels_t)
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        return losses

    def predict_proba(
        self,
        features: np.ndarray,
        transition: np.ndarray,
        target_mask: np.ndarray,
        depth: int,
    ) -> np.ndarray:
        torch = self.torch
        features_t, _, transition_t, target_mask_t = self._to_tensors(features, None, transition, target_mask)
        with torch.no_grad():
            logits = self._forward(features_t, transition_t, target_mask_t, depth)
            probs = torch.sigmoid(logits)
        return probs.detach().cpu().numpy()
