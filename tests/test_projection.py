import torch

from dae_hardnet.projection import ProjectionLayer


def test_projection_satisfies_equality():
    def eq_func(d, context):
        return d - 1.0

    proj = ProjectionLayer(n_vars=1, eq_func=eq_func)
    d_pred = torch.tensor([[3.0], [0.5]], requires_grad=True)
    d_star, diag = proj(d_pred, context=())
    assert torch.allclose(d_star, torch.ones_like(d_star), atol=1e-4)
    assert torch.max(torch.abs(diag["eq_res"])) < 1e-6


def test_projection_gradients_flow():
    def eq_func(d, context):
        return d - 1.0

    proj = ProjectionLayer(n_vars=1, eq_func=eq_func)
    d_pred = torch.tensor([[0.0]], requires_grad=True)
    d_star, _ = proj(d_pred, context=())
    loss = torch.sum((d_star - 1) ** 2)
    loss.backward()
    assert d_pred.grad is not None
    assert torch.isfinite(d_pred.grad).all()


def test_projection_inequality_slack():
    def eq_func(d, context):
        return torch.zeros_like(d)

    def ineq_func(d, context):
        # constraint: d <= 1
        return d - 1.0

    proj = ProjectionLayer(n_vars=1, eq_func=eq_func, ineq_func=ineq_func)
    d_pred = torch.tensor([[2.0]], requires_grad=True)
    d_star, diag = proj(d_pred, context=())
    assert torch.allclose(d_star, torch.tensor([[1.0]]), atol=1e-4)
    assert diag["ineq_res"] is not None
    assert torch.max(torch.abs(diag["ineq_res"])) < 1e-6


def test_projection_matches_finite_difference_grad():
    def eq_func(d, context):
        return 2.0 * d

    proj = ProjectionLayer(n_vars=1, eq_func=eq_func)
    d_pred = torch.tensor([[0.3]], requires_grad=True)
    d_star, _ = proj(d_pred, context=None)
    loss = torch.sum(d_star**2)
    loss.backward()
    auto_grad = d_pred.grad.clone()

    eps = 1e-3
    d_shift = (d_pred.detach() + eps).clone().requires_grad_(True)
    d_star_eps, _ = proj(d_shift, context=None)
    loss_eps = torch.sum(d_star_eps**2)
    fd_grad = (loss_eps - loss.detach()) / eps
    assert torch.allclose(auto_grad, fd_grad, atol=5e-3)
