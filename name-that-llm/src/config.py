# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Load experiment configs (YAML)."""
from pathlib import Path

import yaml

from .data import ROOT


def load_config(path) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("name", "model"):
        if key not in cfg:
            raise ValueError(f"{path}: missing required key {key!r}")
    cfg.setdefault("features", {})
    try:
        cfg["_path"] = str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        cfg["_path"] = str(path)
    return cfg
