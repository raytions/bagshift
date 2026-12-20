from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import re
from typing import Any

import yaml


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_env_vars(value: str) -> str:
    """Expand ``${VAR:-default}`` and standard environment variables."""
    def _replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        env_val = os.environ.get(name)
        if env_val:
            return env_val
        if default is not None:
            return default
        return match.group(0)

    return os.path.expandvars(_ENV_PATTERN.sub(_replace, value))


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# ``workspace:`` paths resolve against the shared pathology/ directory
# (this project lives in pathology/projects/).  Fall back to the project root
# when the review artifact is unpacked into a shallow temporary directory.
WORKSPACE_ROOT = PROJECT_ROOT.parents[1] if len(PROJECT_ROOT.parents) > 1 else PROJECT_ROOT


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if "extends" in data:
        parent = Path(data.pop("extends"))
        if not parent.is_absolute():
            parent = path.parent / parent
        data = deep_merge(load_yaml(parent), data)
    data["_config_path"] = str(path.resolve())
    return data


def resolve_path(value: str | Path) -> Path:
    if isinstance(value, str):
        value = expand_env_vars(value)
        if value.startswith("workspace:"):
            return (WORKSPACE_ROOT / value.removeprefix("workspace:")).resolve()
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def seed_everything(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
