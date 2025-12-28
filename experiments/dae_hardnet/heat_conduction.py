import argparse
import json
import time

import matplotlib
import matplotlib.pyplot as plt
import torch

matplotlib.use("Agg")

from dae_hardnet.model import HardNet, HardNetConfig
from dae_hardnet.backbone import HardNetBackbone
from dae_hardnet.constraints import ProjectionContext, unpack_derivatives, taylor_residuals
from pde.utils import gradient, laplacian, mae, maxae, relative_l2, set_seed
from experiments.utils import load_config, make_run_dir, save_dict


KAPPA = 1.0


def analytic_solution(x):
    # x: (batch,2) with (t, x)
    t = x[:, 0]
    s = x[:, 1]
    return torch.sin(torch.pi * s) * torch.exp(-torch.pi**2 * t)


def build_eq_func():
    def eq_func(d, context: ProjectionContext):
        x = context.x
        y = context.y
        jac, lap = unpack_derivatives(d, out_dim=y.shape[1], in_dim=x.shape[1], second_order=context.second_order)
        du_dt = jac[:, 0, 0]
        lap_u = lap[:, 0] if lap is not None else torch.zeros_like(du_dt)
        residual = du_dt - KAPPA * lap_u
        taylor_res = taylor_residuals(d, context)
        return torch.cat([residual.unsqueeze(1), taylor_res.view(y.shape[0], -1)], dim=1)

    return eq_func


def pinn_residual(model: torch.nn.Module, coords: torch.Tensor):
    coords = coords.clone().requires_grad_(True)
    u = model(coords)
    u_t = gradient(u, coords)[:, 0:1]
    lap = laplacian(u, coords, dims=(1,))
    return u_t - KAPPA * lap


def generate_data(n_samples: int = 128):
    t = torch.rand(n_samples, 1)
    s = torch.rand(n_samples, 1)
    x = torch.cat([t, s], dim=1)
    u = analytic_solution(x).unsqueeze(1)
    return x, u


def train(args):
    cfg_path = args.config if args.config else ("configs/dae_hardnet/heat_quick.yaml" if args.quick else "configs/dae_hardnet/heat_full.yaml")
    cfg = load_config(cfg_path)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    x_train, u_train = generate_data(n_samples=cfg["n_samples"])

    if args.baseline == "hardnet":
        model = HardNet(
            input_dim=2,
            output_dim=1,
            eq_func=build_eq_func(),
            cfg=HardNetConfig(
                reg_factor=cfg["reg_factor"],
                projection_max_iter=cfg.get("projection_max_iter", 10),
                projection_tol=cfg.get("projection_tol", 1e-6),
                projection_eta=cfg.get("projection_eta", 0.0),
                projection_interval=cfg.get("projection_interval", 1),
                newton_step_length=cfg.get("newton_step_length", 0.3),
                newton_reg=cfg.get("newton_reg", 1e-3),
                neighborhood_radius=cfg["neighborhood_radius"],
                n_neigh=cfg["n_neigh"],
                second_order=cfg["second_order"],
                taylor_offset=cfg.get("taylor_offset", 0.0),
            ),
        ).to(device)
    else:
        hidden = (64, 64)
        model = HardNetBackbone(2, 1, list(hidden)).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n_epochs = cfg["epochs"]
    history = []
    projection_active = cfg.get("projection_eta", 0.0) <= 0
    warmup_epochs = cfg.get("projection_warmup_epochs", 0)
    start = time.perf_counter()
    x_train = x_train.to(device)
    u_train = u_train.to(device)
    for epoch in range(1, n_epochs + 1):
        optimizer.zero_grad()
        if args.baseline == "hardnet":
            use_projection = projection_active and (epoch % cfg.get("projection_interval", 1) == 0)
            preds, info = model(x_train, use_projection=use_projection)
            data_loss = torch.mean((preds - u_train) ** 2)
            loss = data_loss + model.cfg.reg_factor * info["derivative_loss"]
            if not projection_active:
                if warmup_epochs and epoch >= warmup_epochs:
                    projection_active = True
                elif cfg.get("projection_eta", 0.0) > 0 and float(data_loss.detach()) < cfg["projection_eta"]:
                    projection_active = True
        elif args.baseline == "mlp":
            preds = model(x_train)
            loss = torch.mean((preds - u_train) ** 2)
        else:  # vanilla pinn
            preds = model(x_train)
            res = pinn_residual(model, x_train)
            data_loss = torch.mean((preds - u_train) ** 2)
            loss = data_loss + torch.mean(res**2)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0 or epoch == 1:
            rec = {"epoch": epoch, "loss": float(loss.detach().cpu())}
            if args.baseline == "hardnet":
                rec["derivative_loss"] = float(info["derivative_loss"].detach().cpu())
                rec["projection_active"] = bool(use_projection)
            history.append(rec)
    train_time = time.perf_counter() - start

    run_dir = make_run_dir(f"heat_conduction_{args.baseline}")
    torch.save(model.state_dict(), run_dir / "model.pt")
    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    save_dict(cfg, run_dir / "config.yaml")

    if args.baseline == "hardnet":
        # inference-style projection with BC/IC neighbors
        t0 = torch.zeros(64, 1, device=device)
        s0 = torch.rand(64, 1, device=device)
        left = torch.cat([t0, torch.zeros_like(t0)], dim=1)
        right = torch.cat([t0, torch.ones_like(t0)], dim=1)
        bc_pts = torch.cat([left, right], dim=0)
        bc_vals = analytic_solution(bc_pts).unsqueeze(1)
        preds, info_eval = model(x_train, mode="inference", extra_neighbors=(bc_pts, bc_vals))
        eq_pre = float(info_eval["eq_residual_pre"].pow(2).mean().sqrt().cpu())
        eq_post = float(info_eval["eq_residual_post"].pow(2).mean().sqrt().cpu())
    else:
        with torch.no_grad():
            preds = model(x_train)
        eq_pre = eq_post = 0.0
    preds_float = preds.detach().float()
    metrics = {
        "relative_l2": float(relative_l2(preds_float, u_train)),
        "mae": float(mae(preds_float, u_train)),
        "maxae": float(maxae(preds_float, u_train)),
        "eq_residual_pre": eq_pre,
        "eq_residual_post": eq_post,
        "params": sum(p.numel() for p in model.parameters()),
        "epochs": n_epochs,
        "train_time_s": train_time,
    }
    save_dict(metrics, run_dir / "metrics.yaml")

    if history:
        plt.figure()
        plt.plot([h["epoch"] for h in history], [h["loss"] for h in history], label="loss")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(run_dir / "loss.png", dpi=200)
        plt.close()
    plt.figure()
    plt.scatter(u_train.detach().cpu().numpy(), preds_float.cpu().numpy(), alpha=0.6)
    plt.xlabel("reference u")
    plt.ylabel("predicted u")
    plt.title("Heat conduction: prediction vs reference")
    plt.tight_layout()
    plt.savefig(run_dir / "pred_vs_true.png", dpi=200)
    plt.close()

    print("Finished training", run_dir, "baseline", args.baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--baseline", choices=["hardnet", "mlp", "pinn"], default="hardnet")
    parser.add_argument("--config", type=str, help="path to yaml config")
    args = parser.parse_args()
    train(args)
