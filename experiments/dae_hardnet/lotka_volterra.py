import argparse
import json
import sys
import time

import matplotlib
import matplotlib.pyplot as plt
import torch
from tqdm import trange

matplotlib.use("Agg")

from dae_hardnet.model import HardNet, HardNetConfig
from dae_hardnet.backbone import HardNetBackbone
from dae_hardnet.constraints import ProjectionContext, unpack_derivatives, taylor_residuals
from pde.utils import mae, maxae, relative_l2, set_seed
from experiments.utils import load_config, make_run_dir, save_dict


ALPHA = 1.5
BETA = 1.0
DELTA = 0.75
GAMMA = 1.0


def generate_data(n_steps: int = 200, dt: float = 0.02):
    x = torch.zeros(n_steps, 2)
    x[0] = torch.tensor([0.5, 1.0])
    for i in range(1, n_steps):
        prey, pred = x[i - 1]
        dx = ALPHA * prey - BETA * prey * pred
        dy = DELTA * prey * pred - GAMMA * pred
        x[i] = x[i - 1] + dt * torch.tensor([dx, dy])
    t = torch.arange(n_steps, dtype=torch.float32).unsqueeze(1) * dt
    return t, x


def build_eq_func():
    def eq_func(d, context: ProjectionContext):
        x = context.x
        y = context.y
        jac, _ = unpack_derivatives(d, out_dim=y.shape[1], in_dim=x.shape[1], second_order=context.second_order)
        dx_dt = jac[:, 0, 0]
        dy_dt = jac[:, 1, 0]
        f1 = ALPHA * y[:, 0] - BETA * y[:, 0] * y[:, 1]
        f2 = DELTA * y[:, 0] * y[:, 1] - GAMMA * y[:, 1]
        pde_res = torch.stack([dx_dt - f1, dy_dt - f2], dim=1)
        taylor_res = taylor_residuals(d, context)
        return torch.cat([pde_res, taylor_res.view(y.shape[0], -1)], dim=1)

    return eq_func


def pinn_residual(model: torch.nn.Module, t: torch.Tensor):
    t = t.clone().requires_grad_(True)
    y = model(t)
    dy_dt = torch.autograd.grad(y, t, grad_outputs=torch.ones_like(y), create_graph=True)[0]
    dy_dt1 = dy_dt[:, 0]
    dy_dt2 = dy_dt[:, 1]
    f1 = ALPHA * y[:, 0] - BETA * y[:, 0] * y[:, 1]
    f2 = DELTA * y[:, 0] * y[:, 1] - GAMMA * y[:, 1]
    res = torch.stack([dy_dt1 - f1, dy_dt2 - f2], dim=1)
    return res


def train(args):
    cfg_path = args.config if args.config else ("configs/dae_hardnet/lotka_quick.yaml" if args.quick else "configs/dae_hardnet/lotka_full.yaml")
    cfg = load_config(cfg_path)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    t, y_true = generate_data(n_steps=cfg["n_steps"])
    t = t.to(device)
    y_true = y_true.to(device)

    if args.baseline == "hardnet":
        model = HardNet(
            input_dim=1,
            output_dim=2,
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
        model = HardNetBackbone(1, 2, list(hidden)).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n_epochs = cfg["epochs"]
    history = []
    projection_active = cfg.get("projection_eta", 0.0) <= 0
    warmup_epochs = cfg.get("projection_warmup_epochs", 0)
    start = time.perf_counter()
    progress = trange(1, n_epochs + 1, desc="Epochs", disable=not sys.stdout.isatty())
    for epoch in progress:
        optimizer.zero_grad()
        if args.baseline == "hardnet":
            use_projection = projection_active and (epoch % cfg.get("projection_interval", 1) == 0)
            preds, info = model(t, use_projection=use_projection)
            data_loss = torch.mean((preds - y_true) ** 2)
            loss = data_loss + model.cfg.reg_factor * info["derivative_loss"]
            if not projection_active:
                if warmup_epochs and epoch >= warmup_epochs:
                    projection_active = True
                elif cfg.get("projection_eta", 0.0) > 0 and float(data_loss.detach()) < cfg["projection_eta"]:
                    projection_active = True
        elif args.baseline == "mlp":
            preds = model(t)
            loss = torch.mean((preds - y_true) ** 2)
        else:  # vanilla PINN
            preds = model(t)
            res = pinn_residual(model, t)
            data_loss = torch.mean((preds - y_true) ** 2)
            loss = data_loss + torch.mean(res**2)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0 or epoch == 1:
            rec = {"epoch": epoch, "loss": float(loss.detach().cpu())}
            if args.baseline == "hardnet":
                rec["derivative_loss"] = float(info["derivative_loss"].detach().cpu())
                rec["projection_active"] = bool(use_projection)
            history.append(rec)
        progress.set_postfix(loss=float(loss.detach().cpu()))
    train_time = time.perf_counter() - start

    run_dir = make_run_dir(f"lotka_volterra_{args.baseline}")
    torch.save(model.state_dict(), run_dir / "model.pt")
    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    save_dict(cfg, run_dir / "config.yaml")

    # evaluation metrics
    if args.baseline == "hardnet":
        # inference projection with IC/BC neighbors (start point as initial condition)
        ic_pt = t[:1]
        ic_val = y_true[:1]
        preds, info_eval = model(t, mode="inference", extra_neighbors=(ic_pt, ic_val))
        eq_pre = float(info_eval["eq_residual_pre"].pow(2).mean().sqrt().cpu())
        eq_post = float(info_eval["eq_residual_post"].pow(2).mean().sqrt().cpu())
    else:
        with torch.no_grad():
            preds = model(t)
        eq_pre = eq_post = 0.0
    preds_float = preds.detach().float()
    metrics = {
        "relative_l2": float(relative_l2(preds_float, y_true)),
        "mae": float(mae(preds_float, y_true)),
        "maxae": float(maxae(preds_float, y_true)),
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
    # prediction vs reference
    plt.figure()
    t_np = t.detach().cpu().numpy()
    y_np = y_true.detach().cpu().numpy()
    p_np = preds_float.cpu().numpy()
    plt.plot(t_np, y_np[:, 0], label="prey true", alpha=0.7)
    plt.plot(t_np, y_np[:, 1], label="predator true", alpha=0.7)
    plt.plot(t_np, p_np[:, 0], "--", label="prey pred")
    plt.plot(t_np, p_np[:, 1], "--", label="predator pred")
    plt.xlabel("time")
    plt.ylabel("population")
    plt.legend()
    plt.tight_layout()
    plt.savefig(run_dir / "pred_vs_true.png", dpi=200)
    plt.close()

    print("Finished training", run_dir, "baseline", args.baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="quick smoke run")
    parser.add_argument("--cpu", action="store_true", help="force cpu")
    parser.add_argument("--baseline", choices=["hardnet", "mlp", "pinn"], default="hardnet")
    parser.add_argument("--config", type=str, help="path to yaml config")
    args = parser.parse_args()
    train(args)
