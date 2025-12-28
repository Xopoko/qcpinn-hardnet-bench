#!/usr/bin/env python
"""
Aggregate run metrics under runs/* into markdown tables and inject them into docs/REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

MARK_START = "<!-- AUTO-GENERATED:RUNS START -->"
MARK_END = "<!-- AUTO-GENERATED:RUNS END -->"
KNOWN_VARIANTS = {"hardnet", "mlp", "pinn", "cascade", "cross_mesh", "alternate", "classical"}


def load_metrics(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix in {".yaml", ".yml"}:
            return yaml.safe_load(f) or {}
        return json.load(f)


def normalize_names(exp_name: str, variant_rel: Path) -> Tuple[str, str]:
    if variant_rel == Path("."):
        parts = exp_name.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in KNOWN_VARIANTS:
            return parts[0], parts[1]
        return exp_name, "default"
    return exp_name, str(variant_rel).replace("\\", "/")


def collect_latest(runs_root: Path) -> Dict[str, List[Dict]]:
    latest: Dict[Tuple[str, str], Dict] = {}
    if not runs_root.exists():
        return {}
    for ts_dir in sorted(runs_root.iterdir()):
        if not ts_dir.is_dir():
            continue
        for exp_dir in ts_dir.iterdir():
            if not exp_dir.is_dir():
                continue
            for metrics_file in exp_dir.rglob("metrics.*"):
                if metrics_file.name.startswith("metrics_table"):
                    continue
                if metrics_file.suffix not in {".yaml", ".yml", ".json"}:
                    continue
                variant_rel = metrics_file.parent.relative_to(exp_dir)
                base_name, variant = normalize_names(exp_dir.name, variant_rel)
                key = (base_name, variant)
                rec = {
                    "timestamp": ts_dir.name,
                    "base": base_name,
                    "variant": variant,
                    "metrics_path": metrics_file,
                    "run_dir": metrics_file.parent,
                    "metrics": load_metrics(metrics_file),
                }
                if key not in latest or ts_dir.name > latest[key]["timestamp"]:
                    latest[key] = rec
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for rec in latest.values():
        grouped[rec["base"]].append(rec)
    return grouped


def fmt(val) -> str:
    if val is None or val == "":
        return ""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if abs(f) >= 100 or (0 < abs(f) < 1e-3):
        return f"{f:.2e}"
    return f"{f:.4f}"


def build_table(records: List[Dict]) -> str:
    headers = ["Variant", "RelL2", "MAE", "MaxAE", "Eq pre", "Eq post", "Params", "Params (q)", "Train s", "Epochs", "Run"]
    lines = ["|" + "|".join(headers) + "|", "|" + "|".join(["---"] * len(headers)) + "|"]
    for rec in sorted(records, key=lambda r: r["variant"]):
        m = rec["metrics"]
        params_total = m.get("params_total", m.get("params", ""))
        row = [
            rec["variant"],
            fmt(m.get("relative_l2")),
            fmt(m.get("mae")),
            fmt(m.get("maxae")),
            fmt(m.get("eq_residual_pre")),
            fmt(m.get("eq_residual_post")),
            fmt(params_total),
            fmt(m.get("params_quantum")),
            fmt(m.get("train_time_s")),
            fmt(m.get("epochs")),
            rec["run_dir"].as_posix(),
        ]
        lines.append("|" + "|".join(row) + "|")
    return "\n".join(lines)


def pick_images(run_dir: Path) -> List[Path]:
    preferred = ["loss.png", "pred_vs_true.png"]
    imgs = []
    for name in preferred:
        p = run_dir / name
        if p.exists():
            imgs.append(p)
    if len(imgs) < 2:
        extra = [p for p in run_dir.glob("*.png") if p.name not in {i.name for i in imgs}]
        imgs.extend(extra[: 2 - len(imgs)])
    return imgs[:2]


def render(groups: Dict[str, List[Dict]]) -> str:
    if not groups:
        return "No runs found. Run `make full` then `make report`.\n"
    parts: List[str] = []
    for base in sorted(groups.keys()):
        parts.append(f"### {base}")
        parts.append(build_table(groups[base]))
        parts.append("Key plots:")
        for rec in sorted(groups[base], key=lambda r: r["variant"]):
            imgs = pick_images(rec["run_dir"])
            if not imgs:
                continue
            img_md = " ".join(f"![{p.name}]({p.as_posix()})" for p in imgs)
            parts.append(f"- {rec['variant']}: {img_md}")
        parts.append("")
    return "\n".join(parts)


def update_report(report_path: Path, content: str) -> None:
    text = report_path.read_text(encoding="utf-8")
    block = f"{MARK_START}\n{content}\n{MARK_END}"
    if MARK_START in text and MARK_END in text:
        pattern = re.compile(re.escape(MARK_START) + r".*?" + re.escape(MARK_END), re.DOTALL)
        text = pattern.sub(block, text)
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    report_path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Aggregate runs into docs/REPORT.md tables.")
    parser.add_argument("report_path", nargs="?", default="docs/REPORT.md", help="Path to report markdown")
    parser.add_argument("--runs-root", default="runs", help="Runs directory root")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    groups = collect_latest(runs_root)
    content = render(groups)
    update_report(Path(args.report_path), content)
    print(f"Aggregated {sum(len(v) for v in groups.values())} runs into {args.report_path}")


if __name__ == "__main__":
    main()
