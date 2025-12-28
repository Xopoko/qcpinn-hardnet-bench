from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch

def fischer_burmeister(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(a * a + b * b + eps) - a - b


@dataclass
class ProjectionConfig:
    max_iter: int = 15
    tol: float = 1e-6
    damping: float = 1.0
    reg: float = 0.0
    use_inequality: bool = False


class ProjectionLayer(torch.nn.Module):
    def __init__(
        self,
        n_vars: int,
        eq_func: Callable[[torch.Tensor, object], torch.Tensor],
        ineq_func: Optional[Callable[[torch.Tensor, object], torch.Tensor]] = None,
        config: ProjectionConfig | None = None,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.eq_func = eq_func
        self.ineq_func = ineq_func
        self.config = config or ProjectionConfig(use_inequality=ineq_func is not None)

    def forward(self, d_pred: torch.Tensor, context: object) -> Tuple[torch.Tensor, dict]:
        batch = d_pred.shape[0]
        device = d_pred.device
        cfg = self.config
        m_eq = self.eq_func(d_pred, context).shape[1]
        m_in = self.ineq_func(d_pred, context).shape[1] if cfg.use_inequality and self.ineq_func else 0

        d = d_pred.clone()
        lam_eq = torch.zeros(batch, m_eq, device=device, dtype=d.dtype)
        lam_in = torch.zeros(batch, m_in, device=device, dtype=d.dtype) if m_in > 0 else None
        slack = torch.ones(batch, m_in, device=device, dtype=d.dtype) if m_in > 0 else None

        iters = 0
        for _ in range(cfg.max_iter):
            iters += 1
            d.requires_grad_(True)
            eq = self.eq_func(d, context)
            eq = eq if eq.ndim == 2 else eq.unsqueeze(1)
            # tie residual graph to prediction even if shapes differ
            eq = eq + 0.0 * d.view(batch, -1).sum(dim=1, keepdim=True)
            ineq = None
            if m_in > 0 and self.ineq_func:
                ineq = self.ineq_func(d, context)
                ineq = ineq if ineq.ndim == 2 else ineq.unsqueeze(1)
                ineq = ineq + 0.0 * d.view(batch, -1).sum(dim=1, keepdim=True)
            grad_f = 2 * (d - d_pred)

            # Jacobians
            def _jac_rows(res):
                rows = []
                for i in range(res.shape[1]):
                    grad_i = torch.autograd.grad(
                        res[:, i],
                        d,
                        grad_outputs=torch.ones_like(res[:, i]),
                        create_graph=True,
                        allow_unused=True,
                    )[0]
                    if grad_i is None:
                        grad_i = torch.zeros_like(d)
                    rows.append(grad_i.unsqueeze(1))
                return torch.cat(rows, dim=1)

            J_eq = _jac_rows(eq)
            J_in = _jac_rows(ineq) if ineq is not None else None
            stationarity = grad_f + torch.einsum("bej,be->bj", J_eq, lam_eq)
            if J_in is not None:
                stationarity = stationarity + torch.einsum("bej,be->bj", J_in, lam_in)

            feas_eq = eq
            feas_in = ineq + slack if ineq is not None else None
            comp = fischer_burmeister(lam_in, slack) if ineq is not None else None

            F_parts = [stationarity, feas_eq]
            if feas_in is not None:
                F_parts.append(feas_in)
            if comp is not None:
                F_parts.append(comp)
            F = torch.cat(F_parts, dim=1)

            # Build Jacobian of F wrt variables x=[d, lam_eq, lam_in, slack]
            x_vars = [d, lam_eq]
            if lam_in is not None:
                x_vars.extend([lam_in, slack])
            x = torch.cat([v.reshape(batch, -1) for v in x_vars], dim=1)

            def F_flat(x_flat: torch.Tensor) -> torch.Tensor:
                offset = 0
                d_s = x_flat[:, offset : offset + self.n_vars]
                offset += self.n_vars
                lam_eq_s = x_flat[:, offset : offset + m_eq]
                offset += m_eq
                lam_in_s = slack_s = None
                if m_in > 0:
                    lam_in_s = x_flat[:, offset : offset + m_in]
                    offset += m_in
                    slack_s = x_flat[:, offset : offset + m_in]
                d_s = d_s.view_as(d_pred)
                lam_eq_s = lam_eq_s.view_as(lam_eq)
                if lam_in_s is not None:
                    lam_in_s = lam_in_s.view_as(lam_in)
                    slack_s = slack_s.view_as(slack)
                # Recompute components without tracking outer graph to avoid higher-order
                d_s.requires_grad_(True)
                eq_s = self.eq_func(d_s, context)
                eq_s = eq_s if eq_s.ndim == 2 else eq_s.unsqueeze(1)
                eq_s = eq_s + 0.0 * d_s.view(batch, -1).sum(dim=1, keepdim=True)
                ineq_s = None
                if m_in > 0 and self.ineq_func:
                    ineq_s = self.ineq_func(d_s, context)
                    ineq_s = ineq_s if ineq_s.ndim == 2 else ineq_s.unsqueeze(1)
                    ineq_s = ineq_s + 0.0 * d_s.view(batch, -1).sum(dim=1, keepdim=True)
                grad_f_s = 2 * (d_s - d_pred)
                J_eq_s = []
                for i in range(eq_s.shape[1]):
                    g_i = torch.autograd.grad(
                        eq_s[:, i],
                        d_s,
                        grad_outputs=torch.ones_like(eq_s[:, i]),
                        create_graph=True,
                        allow_unused=True,
                    )[0]
                    if g_i is None:
                        g_i = torch.zeros_like(d_s)
                    J_eq_s.append(g_i.unsqueeze(1))
                J_eq_s = torch.cat(J_eq_s, dim=1)
                stationarity_s = grad_f_s + torch.einsum("bej,be->bj", J_eq_s, lam_eq_s)
                if ineq_s is not None:
                    J_in_s = []
                    for i in range(ineq_s.shape[1]):
                        g_i = torch.autograd.grad(
                            ineq_s[:, i],
                            d_s,
                            grad_outputs=torch.ones_like(ineq_s[:, i]),
                            create_graph=True,
                            allow_unused=True,
                        )[0]
                        if g_i is None:
                            g_i = torch.zeros_like(d_s)
                        J_in_s.append(g_i.unsqueeze(1))
                    J_in_s = torch.cat(J_in_s, dim=1)
                    stationarity_s = stationarity_s + torch.einsum("bej,be->bj", J_in_s, lam_in_s)
                feas_eq_s = eq_s
                feas_in_s = ineq_s + slack_s if ineq_s is not None else None
                comp_s = fischer_burmeister(lam_in_s, slack_s) if ineq_s is not None else None
                parts = [stationarity_s, feas_eq_s]
                if feas_in_s is not None:
                    parts.append(feas_in_s)
                if comp_s is not None:
                    parts.append(comp_s)
                return torch.cat(parts, dim=1)

            # Jacobian via autograd.functional.jacobian
            J = torch.autograd.functional.jacobian(F_flat, x, create_graph=True)
            # J has shape (batch, total_vars, batch, total_vars). Assume independence per batch.
            total_vars = x.shape[1]
            J_diag = torch.zeros(batch, total_vars, total_vars, device=device, dtype=d.dtype)
            for b in range(batch):
                J_diag[b] = J[b, :, b, :]
                J_diag[b].diagonal().add_(1e-8 + cfg.reg)
            dx = torch.linalg.solve_ex(J_diag, -F.unsqueeze(-1), check_errors=False)[0].squeeze(-1)
            x = x + cfg.damping * dx
            # unpack update
            offset = 0
            d = x[:, offset : offset + self.n_vars]
            offset += self.n_vars
            lam_eq = x[:, offset : offset + m_eq]
            offset += m_eq
            if m_in > 0:
                lam_in = x[:, offset : offset + m_in]
                offset += m_in
                slack = x[:, offset : offset + m_in]
            if torch.max(torch.abs(F)) < cfg.tol:
                break

        # recompute residuals on the projected point for diagnostics
        eq_final = self.eq_func(d, context)
        eq_final = eq_final if eq_final.ndim == 2 else eq_final.unsqueeze(1)
        ineq_final = None
        feas_in_final = None
        if m_in > 0 and self.ineq_func:
            ineq_final = self.ineq_func(d, context)
            ineq_final = ineq_final if ineq_final.ndim == 2 else ineq_final.unsqueeze(1)
            feas_in_final = ineq_final + slack

        diagnostics = {
            "eq_res": eq_final.detach(),
            "ineq_res": feas_in_final.detach() if m_in > 0 else None,
            "iterations": iters,
        }
        return d, diagnostics
