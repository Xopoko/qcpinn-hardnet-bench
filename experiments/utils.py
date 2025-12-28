import yaml
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_run_dir(name: str, root: str = "runs") -> Path:
    run_dir = Path(root) / datetime.now().strftime("%Y%m%d-%H%M%S") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_dict(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)
