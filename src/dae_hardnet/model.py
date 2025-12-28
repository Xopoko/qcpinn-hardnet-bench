from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn

from .backbone import HardNetBackbone
from .constraints import ProjectionContext
from .projection import ProjectionLayer, ProjectionConfig
from .taylor import generate_neighborhood
from pde.utils import jacobian


@dataclass
class HardNetConfig:
    hidden: Tuple[int, ...] = (64, 64)
    reg_factor: float = 1.0
    projection_max_iter: int = 10
    projection_tol: float = 1e-6
    projection_eta: float = 0.0  # activate projection once data loss < eta (0 disables warmup)
    projection_interval: int = 1  # run projection every k steps
    newton_step_length: float = 0.3
    newton_reg: float = 1e-3
    projection_batch_fraction: float = 1.0
    use_amp: bool = True
    use_compile: bool = False
    projection_warmup_epochs: int = 0
    neighborhood_radius: float = 0.05
    n_neigh: int = 4
    second_order: bool = True
    taylor_offset: float = 0.0


class HardNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        eq_func: Callable[[torch.Tensor, Tuple], torch.Tensor],
        ineq_func: Optional[Callable[[torch.Tensor, Tuple], torch.Tensor]] = None,
        cfg: HardNetConfig | None = None,
    ):
        super().__init__()
        self.cfg = cfg or HardNetConfig()
        self.input_dim = input_dim
        self.output_dim = output_dim
        backbone = HardNetBackbone(input_dim, output_dim, list(self.cfg.hidden))
        if self.cfg.use_compile and hasattr(torch, "compile"):
            try:
                backbone = torch.compile(backbone)
            except Exception:
                # fallback silently if compile fails (keeps portability)
                pass
        self.backbone = backbone
        # variables: flattened Jacobian + optional laplacian estimates
        self.n_vars = output_dim * input_dim + (output_dim if self.cfg.second_order else 0)
        self.projection = ProjectionLayer(
            n_vars=self.n_vars,
            eq_func=eq_func,
            ineq_func=ineq_func,
            config=ProjectionConfig(
                max_iter=self.cfg.projection_max_iter,
                tol=self.cfg.projection_tol,
                damping=self.cfg.newton_step_length,
                use_inequality=ineq_func is not None,
                reg=self.cfg.newton_reg,
            ),
        )

    def _pack_derivatives(self, x: torch.Tensor, y: torch.Tensor, jac: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        hess_diag = None
        if self.cfg.second_order:
            lap_entries = []
            for o in range(y.shape[1]):
                grads = []
                for i in range(jac.shape[2]):
                    g_i = torch.autograd.grad(
                        jac[:, o, i],
                        x,
                        grad_outputs=torch.ones_like(jac[:, o, i]),
                        create_graph=True,
                    )[0]
                    grads.append(g_i)
                hess_mat = torch.stack(grads, dim=1)  # (batch, in_dim, in_dim)
                lap_entries.append(hess_mat.diagonal(dim1=1, dim2=2).sum(dim=1))
            hess_diag = torch.stack(lap_entries, dim=1)
        deriv_vector = [jac.view(jac.shape[0], -1)]
        if hess_diag is not None:
            deriv_vector.append(hess_diag)
        deriv_vec = torch.cat(deriv_vector, dim=1)
        return deriv_vec, hess_diag

    def _build_context(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        neighbors: torch.Tensor,
        neighbor_values: torch.Tensor,
    ) -> ProjectionContext:
        delta = neighbors - x.unsqueeze(1)
        return ProjectionContext(
            x=x,
            y=y,
            neighbors=neighbors,
            y_neighbors=neighbor_values,
            delta=delta,
            second_order=self.cfg.second_order,
        )

    def forward(
        self,
        x: torch.Tensor,
        mode: str = "train",
        extra_neighbors: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_projection: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        amp_enabled = self.cfg.use_amp and x.is_cuda
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=torch.bfloat16):
            y = self.backbone(x)
        if not use_projection:
            zeros = torch.zeros(y.shape[0], 1, device=y.device, dtype=y.dtype)
            info = {
                "derivative_loss": torch.tensor(0.0, device=y.device, dtype=y.dtype),
                "projection_diag": None,
                "eq_residual_pre": zeros,
                "eq_residual_post": zeros,
                "mode": mode,
                "projection_enabled": False,
            }
            return y, info

        # keep projection in fp32 for stability
        x = x.float().requires_grad_(True)
        with torch.cuda.amp.autocast(enabled=False):
            y_for_grad = self.backbone(x)
        jac = jacobian(y_for_grad, x)
        deriv_vec, hess_diag = self._pack_derivatives(x, y_for_grad, jac)
        neigh = generate_neighborhood(
            x,
            radius=self.cfg.neighborhood_radius,
            n_points=self.cfg.n_neigh,
            min_offset=self.cfg.taylor_offset,
        )
        neigh_flat = neigh.view(-1, x.shape[1])
        with torch.cuda.amp.autocast(enabled=False):
            y_neigh = self.backbone(neigh_flat).view(x.shape[0], self.cfg.n_neigh, -1)
        neighbors = neigh
        neighbor_vals = y_neigh
        if extra_neighbors is not None:
            extra_pts, extra_targets = extra_neighbors
            if extra_pts.dim() == 2:
                extra_pts = extra_pts.unsqueeze(0).expand(x.shape[0], -1, -1)
                extra_targets = extra_targets.unsqueeze(0).expand(x.shape[0], -1, -1)
            neighbors = torch.cat([neigh, extra_pts], dim=1)
            neighbor_vals = torch.cat([y_neigh, extra_targets], dim=1)
        proj_context = self._build_context(x, y, neighbors, neighbor_vals)
        # optional projection subsampling for speed
        proj_frac = max(0.0, min(1.0, self.cfg.projection_batch_fraction))
        if proj_frac < 1.0 and proj_frac > 0:
            batch = deriv_vec.shape[0]
            k = max(1, int(batch * proj_frac))
            idx = torch.randperm(batch, device=x.device)[:k]
            deriv_sub = deriv_vec[idx]
            ctx_sub = ProjectionContext(
                x=proj_context.x[idx],
                y=proj_context.y[idx],
                neighbors=proj_context.neighbors[idx],
                y_neighbors=proj_context.y_neighbors[idx],
                delta=proj_context.delta[idx],
                second_order=proj_context.second_order,
            )
            projected_deriv, diag = self.projection(deriv_sub, ctx_sub)
            scale = deriv_vec.shape[0] / projected_deriv.shape[0]
            derivative_loss = scale * torch.mean((deriv_sub - projected_deriv) ** 2)
            pre_res = self.projection.eq_func(deriv_sub, ctx_sub).detach()
            post_res = self.projection.eq_func(projected_deriv, ctx_sub).detach()
        else:
            projected_deriv, diag = self.projection(deriv_vec, proj_context)
            derivative_loss = torch.mean((deriv_vec - projected_deriv) ** 2)
            pre_res = self.projection.eq_func(deriv_vec, proj_context).detach()
            post_res = self.projection.eq_func(projected_deriv, proj_context).detach()

        info = {
            "derivative_loss": derivative_loss,
            "projection_diag": diag,
            "eq_residual_pre": pre_res,
            "eq_residual_post": post_res,
            "mode": mode,
            "projection_enabled": True,
        }
        return y, info

    def loss(self, y_pred: torch.Tensor, y_true: torch.Tensor, derivative_loss: torch.Tensor) -> torch.Tensor:
        data_loss = torch.mean((y_pred - y_true) ** 2)
        return data_loss + self.cfg.reg_factor * derivative_loss
