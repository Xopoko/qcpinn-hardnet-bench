import random
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class Domain:
    lower: torch.Tensor
    upper: torch.Tensor

    @classmethod
    def from_bounds(cls, bounds: Tuple[Tuple[float, float], ...], device: Optional[torch.device] = None):
        lower = torch.tensor([b[0] for b in bounds], dtype=torch.float32, device=device)
        upper = torch.tensor([b[1] for b in bounds], dtype=torch.float32, device=device)
        return cls(lower=lower, upper=upper)

    def sample_interior(self, n: int) -> torch.Tensor:
        r = torch.rand((n, self.lower.shape[0]), device=self.lower.device)
        return self.lower + (self.upper - self.lower) * r

    def sample_boundary(self, n_per_dim: int) -> torch.Tensor:
        # Sample boundary by fixing one dimension at lower/upper and sampling others uniformly.
        pts = []
        for dim in range(self.lower.shape[0]):
            for side in [0, 1]:
                fixed = self.lower if side == 0 else self.upper
                r = torch.rand((n_per_dim, self.lower.shape[0]), device=self.lower.device)
                r[:, dim] = 0.0
                p = self.lower + (self.upper - self.lower) * r
                p[:, dim] = fixed[dim]
                pts.append(p)
        return torch.cat(pts, dim=0)

    def sample_side(self, n: int, dim: int, side: str) -> torch.Tensor:
        """Sample points on a specific boundary side: side='lower' or 'upper'."""
        fixed = self.lower if side == "lower" else self.upper
        r = torch.rand((n, self.lower.shape[0]), device=self.lower.device)
        pts = self.lower + (self.upper - self.lower) * r
        pts[:, dim] = fixed[dim]
        return pts

    def sample_initial(self, n: int, time_dim: int = 0, t0: float = 0.0) -> torch.Tensor:
        r = torch.rand((n, self.lower.shape[0]), device=self.lower.device)
        pts = self.lower + (self.upper - self.lower) * r
        pts[:, time_dim] = t0
        return pts


def gradient(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    grad = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]
    return grad


def jacobian(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # y: (batch, out_dim), x: (batch, in_dim)
    jac_rows = []
    for i in range(y.shape[1]):
        grad_i = torch.autograd.grad(y[:, i], x, grad_outputs=torch.ones_like(y[:, i]), create_graph=True)[0]
        jac_rows.append(grad_i.unsqueeze(1))
    return torch.cat(jac_rows, dim=1)  # (batch, out_dim, in_dim)


def divergence(vector: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Divergence for vector fields defined over coordinates x."""
    comps = []
    for i in range(vector.shape[1]):
        grad_i = torch.autograd.grad(
            vector[:, i],
            x,
            grad_outputs=torch.ones_like(vector[:, i]),
            create_graph=True,
        )[0]
        comps.append(grad_i[:, i])
    return torch.stack(comps, dim=1).sum(dim=1, keepdim=True)


def laplacian(y: torch.Tensor, x: torch.Tensor, dims: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
    """Laplacian over selected dimensions (all if dims is None)."""
    grad = gradient(y, x)
    if dims is None:
        dims = tuple(range(grad.shape[1]))
    comps = []
    for i in dims:
        grad_i = torch.autograd.grad(
            grad[:, i],
            x,
            grad_outputs=torch.ones_like(grad[:, i]),
            create_graph=True,
        )[0]
        comps.append(grad_i[:, i].unsqueeze(1))
    return torch.sum(torch.stack(comps, dim=0), dim=0)


# Metrics

def relative_l2(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    denom = torch.linalg.norm(true)
    return torch.linalg.norm(pred - true) / (denom + 1e-12)


def mae(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(pred - true))


def maxae(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    return torch.max(torch.abs(pred - true))


class BasicPINNTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device or torch.device("cpu")
        self.model.to(self.device)

    def train(
        self,
        residual_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        collocation: torch.Tensor,
        data: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        bc_loss: Optional[Callable[[], torch.Tensor]] = None,
        ic_loss: Optional[Callable[[], torch.Tensor]] = None,
        n_epochs: int = 1000,
        batch_size: int = 128,
        log_every: int = 100,
    ) -> Dict[str, float]:
        self.model.train()
        history = {}
        collocation = collocation.to(self.device)
        data = (data[0].to(self.device), data[1].to(self.device)) if data else None

        for epoch in range(1, n_epochs + 1):
            idx = torch.randint(0, collocation.shape[0], (batch_size,))
            x_batch = collocation[idx]
            x_batch.requires_grad_(True)
            pred = self.model(x_batch)
            res = residual_func(x_batch, pred)
            loss = torch.mean(res**2)
            if data:
                x_data, y_data = data
                pred_data = self.model(x_data)
                loss = loss + torch.mean((pred_data - y_data) ** 2)
            if bc_loss:
                loss = loss + bc_loss()
            if ic_loss:
                loss = loss + ic_loss()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.optimizer.step()
            if self.scheduler:
                self.scheduler.step()
            if epoch % log_every == 0 or epoch == 1:
                history[epoch] = float(loss.detach().cpu())
        return history
