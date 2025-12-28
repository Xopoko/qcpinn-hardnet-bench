from typing import Tuple
import torch


def generate_neighborhood(x: torch.Tensor, radius: float = 0.05, n_points: int = 4, min_offset: float = 0.0) -> torch.Tensor:
    noise = (torch.rand((x.shape[0], n_points, x.shape[1]), device=x.device) - 0.5) * 2 * radius
    if min_offset > 0:
        noise = torch.sign(noise) * (torch.abs(noise) + min_offset)
    return x.unsqueeze(1) + noise


def taylor_approx(y_center: torch.Tensor, grad: torch.Tensor, hess: torch.Tensor | None, delta: torch.Tensor) -> torch.Tensor:
    # y_center: (batch, out_dim), grad: (batch, out_dim, in_dim), hess: (batch, out_dim, in_dim, in_dim)
    first = torch.einsum("boi,bni->bno", grad, delta)
    approx = y_center.unsqueeze(1) + first
    if hess is not None:
        second = 0.5 * torch.einsum("boij,bni,bnj->bno", hess, delta, delta)
        approx = approx + second
    return approx


def finite_difference_derivatives(y_neigh: torch.Tensor, y_center: torch.Tensor, delta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # Simple least squares to estimate gradient and Hessian from neighbors
    batch, n_points, dim = delta.shape
    out_dim = y_center.shape[1]
    A = torch.zeros(batch, n_points, dim + dim * dim, device=y_center.device, dtype=y_center.dtype)
    A[:, :, :dim] = delta
    # quadratic terms
    idx = 0
    for i in range(dim):
        for j in range(dim):
            A[:, :, dim + idx] = 0.5 * delta[:, :, i] * delta[:, :, j]
            idx += 1
    y_diff = y_neigh - y_center.unsqueeze(1)
    grad_est = torch.zeros(batch, out_dim, dim, device=y_center.device, dtype=y_center.dtype)
    hess_est = torch.zeros(batch, out_dim, dim, dim, device=y_center.device, dtype=y_center.dtype)
    for b in range(batch):
        AtA = A[b].T @ A[b] + 1e-6 * torch.eye(dim + dim * dim, device=y_center.device)
        AtY = A[b].T @ y_diff[b]
        coeffs = torch.linalg.solve(AtA, AtY)
        grad_est[b] = coeffs[:dim].T
        h = coeffs[dim:]
        hess_est[b] = h.T.view(out_dim, dim, dim)
    return grad_est, hess_est
