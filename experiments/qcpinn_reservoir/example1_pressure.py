import argparse
import json
import time

import matplotlib
import matplotlib.pyplot as plt
import torch

matplotlib.use("Agg")

from experiments.utils import load_config, make_run_dir, save_dict
from pde.utils import Domain, divergence, gradient, mae, maxae, relative_l2, set_seed
from qcpinn.model import ClassicalPINN, QCPINN, QCPINNConfig


def permeability_field(xy: torch.Tensor) -> torch.Tensor:
    x = xy[:, 0]
    y = xy[:, 1]
    return 1.0 + 0.5 * torch.sin(2 * torch.pi * x) * torch.sin(2 * torch.pi * y)


def reference_pressure_field(grid: int = 48, max_iter: int = 300, tol: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.linspace(0, 1, grid)
    ys = torch.linspace(0, 1, grid)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    coords = torch.stack([gx, gy], dim=-1)
    k = permeability_field(coords.view(-1, 2)).view(grid, grid)
    p = torch.zeros_like(k)
    # Dirichlet top/bottom
    p[:, -1] = 1.0
    p[:, 0] = 0.0
    for _ in range(max_iter):
        p_old = p.clone()
        # Neumann on left/right
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]
        for i in range(1, grid - 1):
            for j in range(1, grid - 1):
                k_e = 0.5 * (k[i, j] + k[i + 1, j])
                k_w = 0.5 * (k[i, j] + k[i - 1, j])
                k_n = 0.5 * (k[i, j] + k[i, j + 1])
                k_s = 0.5 * (k[i, j] + k[i, j - 1])
                denom = k_e + k_w + k_n + k_s + 1e-8
                p[i, j] = (k_e * p[i + 1, j] + k_w * p[i - 1, j] + k_n * p[i, j + 1] + k_s * p[i, j - 1]) / denom
        p[:, -1] = 1.0
        p[:, 0] = 0.0
        if torch.max(torch.abs(p - p_old)) < tol:
            break
    coords_flat = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    return coords_flat, p.reshape(-1, 1)


def residual_pressure(model: torch.nn.Module, coords: torch.Tensor) -> torch.Tensor:
    coords = coords.clone().requires_grad_(True)
    p = model(coords)
    grad_p = gradient(p, coords)
    k = permeability_field(coords).unsqueeze(1)
    flux = k * grad_p
    div_flux = divergence(flux, coords)
    return div_flux


def build_model(topology: str, cfg, n_qubits: int | None = None, n_layers: int | None = None) -> torch.nn.Module:
    if topology == "classical":
        return ClassicalPINN(input_dim=2, output_dim=1)
    qcfg = QCPINNConfig(
        topology=topology,
        n_qubits=n_qubits or cfg.get("n_qubits", 4),
        n_layers=n_layers or cfg.get("n_layers", 2),
        hidden_dim=cfg.get("hidden_dim", 50),
    )
    return QCPINN(input_dim=2, output_dim=1, cfg=qcfg)


def run_single(topology: str, args, cfg, device, run_root):
    domain = Domain.from_bounds(((0.0, 1.0), (0.0, 1.0)), device=device)
    collocation = domain.sample_interior(cfg["collocation"]).to(device)
    top = domain.sample_side(cfg["boundary"], dim=1, side="upper").to(device)
    bottom = domain.sample_side(cfg["boundary"], dim=1, side="lower").to(device)
    left = domain.sample_side(cfg["boundary"], dim=0, side="lower").to(device)
    right = domain.sample_side(cfg["boundary"], dim=0, side="upper").to(device)
    bc_top = torch.ones_like(top[:, :1])
    bc_bottom = torch.zeros_like(bottom[:, :1])

    model = build_model(topology, cfg, n_qubits=args.n_qubits, n_layers=args.n_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n_epochs = cfg["epochs"]
    history = []
    start = time.perf_counter()
    for epoch in range(1, n_epochs + 1):
        optimizer.zero_grad()
        res = residual_pressure(model, collocation)
        loss_res = torch.mean(res**2)
        pred_top = model(top)
        pred_bottom = model(bottom)
        loss_bc = torch.mean((pred_top - bc_top) ** 2) + torch.mean((pred_bottom - bc_bottom) ** 2)
        left_bc = left.clone().detach().requires_grad_(True)
        right_bc = right.clone().detach().requires_grad_(True)
        grad_left = gradient(model(left_bc), left_bc)[:, 0:1]
        grad_right = gradient(model(right_bc), right_bc)[:, 0:1]
        loss_neu = torch.mean(grad_left**2) + torch.mean(grad_right**2)
        loss = loss_res + loss_bc + loss_neu
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0 or epoch == 1:
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "residual": float(loss_res.detach().cpu()),
                    "bc": float(loss_bc.detach().cpu()),
                }
            )
    train_time = time.perf_counter() - start
    coords_ref, ref_vals = reference_pressure_field(grid=28 if args.quick else 48)
    coords_ref = coords_ref.to(device)
    ref_vals = ref_vals.to(device)
    with torch.no_grad():
        pred = model(coords_ref)
    param_counts = {"total": sum(p.numel() for p in model.parameters()), "quantum": 0, "classical": 0}
    if isinstance(model, QCPINN):
        param_counts = model.parameter_breakdown()
    metrics = {
        "relative_l2": float(relative_l2(pred, ref_vals)),
        "mae": float(mae(pred, ref_vals)),
        "maxae": float(maxae(pred, ref_vals)),
        "params_total": param_counts["total"],
        "params_quantum": param_counts.get("quantum", 0),
        "params_classical": param_counts.get("classical", 0),
        "topology": topology,
        "epochs": n_epochs,
        "train_time_s": train_time,
    }
    subdir = run_root / topology
    subdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), subdir / "model.pt")
    with open(subdir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    save_dict(metrics, subdir / "metrics.yaml")
    if history:
        plt.figure()
        plt.plot([h["epoch"] for h in history], [h["loss"] for h in history], label="loss")
        plt.plot([h["epoch"] for h in history], [h["residual"] for h in history], label="residual")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(subdir / "loss.png", dpi=200)
        plt.close()
    plt.figure()
    plt.scatter(ref_vals.detach().cpu().numpy(), pred.detach().cpu().numpy(), alpha=0.6)
    plt.xlabel("reference p")
    plt.ylabel("predicted p")
    plt.title(f"Pressure: {topology}")
    plt.tight_layout()
    plt.savefig(subdir / "pred_vs_true.png", dpi=200)
    plt.close()
    return metrics


def train(args):
    cfg_path = (
        args.config
        if args.config
        else ("configs/qcpinn_reservoir/example1_quick.yaml" if args.quick else "configs/qcpinn_reservoir/example1_full.yaml")
    )
    cfg = load_config(cfg_path)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    topos = [args.topology] if args.topology != "all" else ["cascade", "cross_mesh", "alternate", "classical"]
    run_root = make_run_dir("qcpinn_pressure")
    save_dict(cfg, run_root / "config.yaml")
    metrics_all = []
    for topo in topos:
        metrics = run_single(topo, args, cfg, device, run_root)
        metrics_all.append(metrics)
    save_dict({"runs": metrics_all}, run_root / "metrics_table.yaml")
    print("Finished run", run_root, metrics_all)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--topology", choices=["cascade", "cross_mesh", "alternate", "classical", "all"], default="cascade")
    parser.add_argument("--n_qubits", type=int, default=None)
    parser.add_argument("--n_layers", type=int, default=None)
    parser.add_argument("--config", type=str, help="path to yaml config")
    args = parser.parse_args()
    train(args)
