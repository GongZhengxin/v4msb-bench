"""YAML configuration loader with shallow include support.

Configs live under `configs/` at repo root. The default loader resolves a
relative path (e.g. ``"evaluation/default.yaml"``) against the repo root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _repo_root() -> Path:
    """Return the v4msb_bench repo root.

    Resolved by walking up from this module to find the first directory that
    contains both ``pyproject.toml`` and ``configs/``. The walk avoids hard-
    coding any absolute path.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "configs").is_dir():
            return parent
    raise RuntimeError(
        "Could not locate v4msb_bench repo root (no pyproject.toml + configs/ in any parent)."
    )


def load_config(name_or_path: str | Path) -> dict[str, Any]:
    """Load a YAML config.

    Parameters
    ----------
    name_or_path : str | Path
        Either a relative name like ``"evaluation/default.yaml"`` (resolved
        against ``<repo_root>/configs/``) or an absolute / repo-relative path
        to an existing YAML file.

    Returns
    -------
    dict
        Parsed YAML as a plain Python dict. Empty or `None` documents return
        an empty dict.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    yaml.YAMLError
        If the file is not valid YAML.
    """
    p = Path(name_or_path)
    if not p.is_absolute() and not p.exists():
        # Treat as relative-to-configs name.
        p = _repo_root() / "configs" / p
    if not p.exists():
        raise FileNotFoundError(
            f"Config not found: {name_or_path} "
            f"(resolved to {p}). "
            "Configs are expected under <repo_root>/configs/."
        )
    with p.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    return loaded or {}
