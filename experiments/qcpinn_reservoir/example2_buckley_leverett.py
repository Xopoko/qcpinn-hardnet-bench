import argparse
import json
import math
import time

import matplotlib
import matplotlib.pyplot as plt
import torch

matplotlib.use("Agg")

from experiments.utils import load_config, make_run_dir, save_dict
from pde.utils import Domain, gradient, mae, maxae, relative_l2, set_seed
from qcpinn.model import ClassicalPINN, QCPINN, QCPINNConfig


def flux(s):
    return (s * s) / (s * s + (1 - s) * (1 - s) + 1e-6)


def residual(model: torch.nn.Module, coords: torch.Tensor) -> torch.Tensor:
    coords = coords.clone().requires_grad_(True)
    s = model(coords)
    s_t = gradient(s, coords)[:, 0:1]
    s_x = gradient(s, coords)[:, 1:2]
    f_s = flux(s)
    df_ds = torch.autograd.grad(f_s, s, grad_outputs=torch.ones_like(f_s), create_graph=True)[0]
    return s_t + df_ds * s_x


def reference_buckley_leverett(nx: int = 80, cfl: float = 0.4, t_end: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    dx = 1.0 / (nx - 1)
    dt = cfl * dx
    n_steps = max(1, int(math.ceil(t_end / dt)))
    dt = t_end / n_steps
    s = torch.zeros(nx)
    snapshots = []
    for _ in range(n_steps):
        f = flux(s)
        s_new = s.clone()
        s_new[0] = 1.0  # injection boundary
        s_new[1:] = s[1:] - dt / dx * (f[1:] - f[:-1])
        s_new[-1] = s_new[-2]  # no-flow right boundary
        s_new = torch.clamp(s_new, 0.0, 1.0)
        s = s_new
        snapshots.append(s.unsqueeze(0))
    sol = torch.cat(snapshots, dim=0)
    times = torch.linspace(dt, t_end, n_steps)
    xs = torch.linspace(0, 1, nx)
    t_grid, x_grid = torch.meshgrid(times, xs, indexing="ij")
    coords = torch.stack([t_grid.reshape(-1), x_grid.reshape(-1)], dim=1)
    return coords, sol.reshape(-1, 1)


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
    domain = Domain.from_bounds(((0.0, 1.0), (0.0, 1.0)), device=device)  # t, x
    collocation = domain.sample_interior(cfg["collocation"]).to(device)
    x0 = domain.sample_initial(cfg["initial"], time_dim=0, t0=0.0).to(device)
    left = domain.sample_side(cfg["boundary"], dim=1, side="lower").to(device)
    right = domain.sample_side(cfg["boundary"], dim=1, side="upper").to(device)
    ic_target = torch.zeros_like(x0[:, :1])
    bc_left_target = torch.ones_like(left[:, :1])

    model = build_model(topology, cfg, n_qubits=args.n_qubits, n_layers=args.n_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n_epochs = cfg["epochs"]
    history = []
    start = time.perf_counter()
    for epoch in range(1, n_epochs + 1):
        opt.zero_grad()
        res = residual(model, collocation)
        loss_res = torch.mean(res**2)
        ic_pred = model(x0)
        bc_pred = model(left)
        loss_ic = torch.mean((ic_pred - ic_target) ** 2)
        loss_bc = torch.mean((bc_pred - bc_left_target) ** 2)
        right_bc = right.clone().detach().requires_grad_(True)
        grad_right = gradient(model(right_bc), right_bc)[:, 1:2]
        loss_neu = torch.mean(grad_right**2)
        loss = loss_res + loss_ic + loss_bc + loss_neu
        loss.backward()
        opt.step()
        if epoch % 5 == 0 or epoch == 1:
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "residual": float(loss_res.detach().cpu()),
                    "ic": float(loss_ic.detach().cpu()),
                    "bc": float(loss_bc.detach().cpu()),
                }
            )
    train_time = time.perf_counter() - start

    coords_ref, ref_vals = reference_buckley_leverett(nx=64 if args.quick else 96, cfl=0.35)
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
    plt.xlabel("reference saturation")
    plt.ylabel("predicted saturation")
    plt.title(f"Buckley-Leverett: {topology}")
    plt.tight_layout()
    plt.savefig(subdir / "pred_vs_true.png", dpi=200)
    plt.close()
    return metrics


def train(args):
    cfg_path = (
        args.config
        if args.config
        else ("configs/qcpinn_reservoir/example2_quick.yaml" if args.quick else "configs/qcpinn_reservoir/example2_full.yaml")
    )
    cfg = load_config(cfg_path)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    topos = [args.topology] if args.topology != "all" else ["cascade", "cross_mesh", "alternate", "classical"]
    run_root = make_run_dir("buckley_leverett")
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
