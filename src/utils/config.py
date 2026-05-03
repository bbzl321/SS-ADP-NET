import yaml
from pathlib import Path


def load_config(base_path: str, override_path: str = None) -> dict:
    base = Path(base_path)
    cfg = yaml.safe_load(base.read_text())
    if override_path:
        override = yaml.safe_load(Path(override_path).read_text())
        cfg = deep_merge(cfg, override)
    return cfg


def deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result
