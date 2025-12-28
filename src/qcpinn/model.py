from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn

from .circuits import make_qnode


def build_mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, output_dim),
    )


@dataclass
class QCPINNConfig:
    hidden_dim: int = 50
    n_qubits: int = 4
    n_layers: int = 2
    topology: str = "cascade"


class QCPINN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, cfg: QCPINNConfig):
        super().__init__()
        self.cfg = cfg
        self.pre = build_mlp(input_dim, cfg.hidden_dim, cfg.n_qubits)
        self.post = build_mlp(cfg.n_qubits, cfg.hidden_dim, output_dim)
        self.qnode = make_qnode(cfg.n_qubits, cfg.n_layers, cfg.topology)
        rot_shape = (cfg.n_layers, cfg.n_qubits, 2)
        if cfg.topology == "cross_mesh":
            ent_shape = (cfg.n_layers, cfg.n_qubits, cfg.n_qubits)
        else:
            ent_shape = (cfg.n_layers, cfg.n_qubits)
        self.theta_rot = nn.Parameter(0.01 * torch.randn(rot_shape))
        self.theta_ent = nn.Parameter(0.01 * torch.randn(ent_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.pre(x)
        if encoded.shape[1] != self.cfg.n_qubits:
            raise ValueError(f"Encoded feature dimension {encoded.shape[1]} must match n_qubits={self.cfg.n_qubits}")
        outputs = []
        for b in range(encoded.shape[0]):
            q_out = self.qnode(self.theta_rot, self.theta_ent, encoded[b])
            if isinstance(q_out, torch.Tensor):
                q_out = q_out
            else:
                q_out = torch.stack(q_out)
            outputs.append(q_out)
        q = torch.stack(outputs).to(encoded.dtype)
        return self.post(q)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return total, quantum, and classical parameter counts."""
        total = 0
        quantum = 0
        for name, param in self.named_parameters():
            n = param.numel()
            total += n
            if name.startswith("theta_"):
                quantum += n
        return {"total": total, "quantum": quantum, "classical": total - quantum}


class ClassicalPINN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden: Tuple[int, ...] = (64, 64)):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.Tanh()]
            last = h
        layers.append(nn.Linear(last, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
