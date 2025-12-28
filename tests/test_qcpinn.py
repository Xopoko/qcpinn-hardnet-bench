import math

import torch

from qcpinn.model import QCPINN, QCPINNConfig


def test_qcpinn_forward_backward():
    for topo in ["cascade", "cross_mesh", "alternate"]:
        cfg = QCPINNConfig(n_qubits=2, n_layers=1, topology=topo)
        model = QCPINN(input_dim=2, output_dim=1, cfg=cfg)
        x = torch.randn(3, 2, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()


def test_qcpinn_finite_difference_on_parameter():
    cfg = QCPINNConfig(n_qubits=1, n_layers=1, topology="cascade")
    model = QCPINN(input_dim=1, output_dim=1, cfg=cfg)
    x = torch.tensor([[0.4]])
    out = model(x)
    out.sum().backward()
    auto_grad = model.theta_rot.grad[0, 0, 0].item()

    eps = 1e-3
    with torch.no_grad():
        theta_backup = model.theta_rot.clone()
        model.theta_rot[0, 0, 0] += eps
    out_eps = model(x)
    fd_grad = (out_eps.sum().item() - out.detach().sum().item()) / eps
    # restore
    with torch.no_grad():
        model.theta_rot.copy_(theta_backup)
    assert math.isfinite(fd_grad)
    assert abs(auto_grad - fd_grad) < 5e-2
