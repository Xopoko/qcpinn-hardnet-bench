import argparse
import json
import math
import time

import matplotlib
import matplotlib.pyplot as plt
import torch

matplotlib.use("Agg")

from experiments.utils import load_config, make_run_dir, save_dict
from pde.utils import Domain, gradient, laplacian, mae, maxae, relative_l2, set_seed
from qcpinn.model import ClassicalPINN, QCPINN, QCPINNConfig

PHI = 0.3
RHO_B = 2000.0
KD = 1e-4
D = 0.5
VEL = torch.tensor([0.5, 0.0])


def residual(model: torch.nn.Module, coords: torch.Tensor) -> torch.Tensor:
    coords = coords.clone().requires_grad_(True)
    c = model(coords)
    c_t = gradient(c, coords)[:, 0:1]
    grads = gradient(c, coords)
    adv = grads[:, 1:] @ VEL.to(coords.device)
    lap = laplacian(c, coords, dims=(1, 2))
    retardation = PHI + RHO_B * KD
    return retardation * c_t + adv - D * lap


def reference_convection_diffusion(nx: int = 18, ny: int = 18, t_end: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    dx = 1.0 / (nx - 1)
    dy = 1.0 / (ny - 1)
    retardation = PHI + RHO_B * KD
    dt_adv = min(dx / max(VEL[0], 1e-6), dy / max(abs(VEL[1]), 1e-6)) * 0.4
    dt_diff = 0.25 * min(dx, dy) ** 2 / max(D * retardation, 1e-6)
    dt = min(dt_adv, dt_diff, 0.05)
    steps = max(1, int(math.ceil(t_end / dt)))
    dt = t_end / steps
    c = torch.zeros(nx, ny)
    for _ in range(steps):
        c_new = c.clone()
        # apply Neumann before update
        c_new[:, -1] = c_new[:, -2]
        c_new[:, 0] = c_new[:, 1]
        c_new[0, :] = c_new[1, :]
        c_new[-1, :] = c_new[-2, :]
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                lap = (c[i + 1, j] - 2 * c[i, j] + c[i - 1, j]) / dx**2 + (c[i, j + 1] - 2 * c[i, j] + c[i, j - 1]) / dy**2
                adv_x = (c[i, j] - c[i - 1, j]) / dx if VEL[0] >= 0 else (c[i + 1, j] - c[i, j]) / dx
                adv_y = (c[i, j] - c[i, j - 1]) / dy if VEL[1] >= 0 else (c[i, j + 1] - c[i, j]) / dy
                adv_term = VEL[0] * adv_x + VEL[1] * adv_y
                c_new[i, j] = c[i, j] + dt / retardation * (D * lap - adv_term)
        c_new[:, 0] = 1.0  # Dirichlet on left
        c_new[:, -1] = c_new[:, -2]
        c_new[0, :] = c_new[1, :]
        c_new[-1, :] = c_new[-2, :]
        c = torch.clamp(c_new, 0.0, 1.0)
    xs = torch.linspace(0, 1, nx)
    ys = torch.linspace(0, 1, ny)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    coords = torch.stack([torch.full_like(gx, t_end), gx, gy], dim=-1)
    return coords.reshape(-1, 3), c.reshape(-1, 1)


def build_model(topology: str, cfg, n_qubits: int | None = None, n_layers: int | None = None) -> torch.nn.Module:
    if topology == "classical":
        return ClassicalPINN(input_dim=3, output_dim=1)
    qcfg = QCPINNConfig(
        topology=topology,
        n_qubits=n_qubits or cfg.get("n_qubits", 4),
        n_layers=n_layers or cfg.get("n_layers", 2),
        hidden_dim=cfg.get("hidden_dim", 50),
    )
    return QCPINN(input_dim=3, output_dim=1, cfg=qcfg)


def train(args):
    cfg_path = (
        args.config
        if args.config
        else ("configs/qcpinn_reservoir/example3_quick.yaml" if args.quick else "configs/qcpinn_reservoir/example3_full.yaml")
    )
    cfg = load_config(cfg_path)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    topos = [args.topology] if args.topology != "all" else ["cascade", "cross_mesh", "alternate", "classical"]
    run_root = make_run_dir("convection_diffusion")
    save_dict(cfg, run_root / "config.yaml")
    metrics_all = []
    for topo in topos:
        domain = Domain.from_bounds(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), device=device)  # t, x, y
        collocation = domain.sample_interior(cfg["collocation"]).to(device)
        init = domain.sample_initial(cfg["initial"], time_dim=0, t0=0.0).to(device)
        left = domain.sample_side(cfg["boundary"], dim=1, side="lower").to(device)
        right = domain.sample_side(cfg["boundary"], dim=1, side="upper").to(device)
        top = domain.sample_side(cfg["boundary"], dim=2, side="upper").to(device)
        bottom = domain.sample_side(cfg["boundary"], dim=2, side="lower").to(device)
        init_target = torch.zeros(init.shape[0], 1, device=device)
        left_target = torch.ones(left.shape[0], 1, device=device)

        model = build_model(topo, cfg, n_qubits=args.n_qubits, n_layers=args.n_layers).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        n_epochs = cfg["epochs"]
        history = []
        start = time.perf_counter()
        for epoch in range(1, n_epochs + 1):
            opt.zero_grad()
            res = residual(model, collocation)
            loss_res = torch.mean(res**2)
            ic_pred = model(init)
            left_pred = model(left)
            loss_ic = torch.mean((ic_pred - init_target) ** 2)
            loss_dir = torch.mean((left_pred - left_target) ** 2)
            right_bc = right.clone().detach().requires_grad_(True)
            top_bc = top.clone().detach().requires_grad_(True)
            bottom_bc = bottom.clone().detach().requires_grad_(True)
            grad_right = gradient(model(right_bc), right_bc)[:, 1:2]
            grad_top = gradient(model(top_bc), top_bc)[:, 2:3]
            grad_bottom = gradient(model(bottom_bc), bottom_bc)[:, 2:3]
            loss_neu = torch.mean(grad_right**2) + torch.mean(grad_top**2) + torch.mean(grad_bottom**2)
            loss = loss_res + loss_ic + loss_dir + loss_neu
            loss.backward()
            opt.step()
            if epoch % 5 == 0 or epoch == 1:
                history.append(
                    {
                        "epoch": epoch,
                        "loss": float(loss.detach().cpu()),
                        "residual": float(loss_res.detach().cpu()),
                        "ic": float(loss_ic.detach().cpu()),
                        "dirichlet": float(loss_dir.detach().cpu()),
                    }
                )
        train_time = time.perf_counter() - start

        subdir = run_root / topo
        subdir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), subdir / "model.pt")
        with open(subdir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        coords_ref, ref_vals = reference_convection_diffusion(nx=16 if args.quick else 24, ny=16 if args.quick else 24)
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
            "topology": topo,
            "epochs": n_epochs,
            "train_time_s": train_time,
        }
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
        plt.xlabel("reference concentration")
        plt.ylabel("predicted concentration")
        plt.title(f"Convection-diffusion: {topo}")
        plt.tight_layout()
        plt.savefig(subdir / "pred_vs_true.png", dpi=200)
        plt.close()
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
