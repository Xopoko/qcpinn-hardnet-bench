import torch

from pde.utils import gradient, laplacian


def analytic_heat_solution(coords):
    t = coords[:, 0]
    x = coords[:, 1]
    return (torch.sin(torch.pi * x) * torch.exp(-torch.pi**2 * t)).unsqueeze(1)


def test_heat_residual_close_to_zero():
    coords = torch.rand(16, 2, requires_grad=True)
    u = analytic_heat_solution(coords)
    u_t = gradient(u, coords)[:, 0:1]
    lap = laplacian(u, coords, dims=(1,))
    residual = u_t - lap
    assert torch.max(torch.abs(residual)) < 1e-2
