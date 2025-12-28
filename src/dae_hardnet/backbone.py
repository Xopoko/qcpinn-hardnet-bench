from typing import List
import torch
import torch.nn as nn


def build_mlp(input_dim: int, output_dim: int, hidden: List[int], activation: nn.Module | None = None) -> nn.Sequential:
    layers = []
    last = input_dim
    act = activation or nn.Tanh()
    for h in hidden:
        layers += [nn.Linear(last, h), act]
        last = h
    layers.append(nn.Linear(last, output_dim))
    return nn.Sequential(*layers)


class HardNetBackbone(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden: List[int]):
        super().__init__()
        self.net = build_mlp(input_dim, output_dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
