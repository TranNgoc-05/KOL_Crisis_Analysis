"""Shared project paths; YAML relative paths always resolve from project root."""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/baseline_config.yaml"

def project_path(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

def load_config(config_path=DEFAULT_CONFIG):
    with project_path(config_path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = cfg["paths"]
    base = project_path(paths["splits_dir"])
    for key, value in paths.items():
        if key == "audit_file" or (key.startswith("sc") and key.endswith("_dir")):
            p = Path(value)
            paths[key] = str(p.resolve() if p.is_absolute() else (base / p).resolve())
        else:
            paths[key] = str(project_path(value))
    return cfg

def columns_for(cfg, model):
    return {**cfg.get("columns", {}), **{k: v for k, v in cfg.get("model_columns", {}).get(model, {}).items() if v is not None}}
