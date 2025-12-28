from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class ProjectionContext:
    x: torch.Tensor
    y: torch.Tensor
    neighbors: torch.Tensor
    y_neighbors: torch.Tensor
    delta: torch.Tensor
    second_order: bool


def unpack_derivatives(d: torch.Tensor, out_dim: int, in_dim: int, second_order: bool = True):
    """Split flattened derivative vector into Jacobian and optional Laplacian estimate."""
    jac_flat = d[:, : out_dim * in_dim]
    jac = jac_flat.view(-1, out_dim, in_dim)
    lap = None
    if second_order and d.shape[1] >= out_dim * in_dim + out_dim:
        lap = d[:, out_dim * in_dim : out_dim * in_dim + out_dim]
    return jac, lap


def taylor_residuals(d: torch.Tensor, context: ProjectionContext) -> torch.Tensor:
    """Multiple-point neighborhood consistency using Taylor expansion built from projected derivatives."""
    x = context.x
    y = context.y
    neigh = context.neighbors
    y_neigh_pred = context.y_neighbors
    delta = context.delta
    out_dim = y.shape[1]
    jac, lap = unpack_derivatives(d, out_dim=out_dim, in_dim=x.shape[1], second_order=context.second_order)
    first = torch.einsum("boi,bni->bno", jac, delta)
    approx = y.unsqueeze(1) + first
    if context.second_order and lap is not None:
        # use Laplacian as isotropic Hessian diagonal proxy
        for o in range(out_dim):
            approx[:, :, o] += 0.5 * lap[:, o].unsqueeze(1) * torch.sum(delta**2, dim=2)
    return y_neigh_pred - approx
