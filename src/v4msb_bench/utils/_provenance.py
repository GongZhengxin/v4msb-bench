"""Provenance dictionary builder for evaluate_*() outputs.

Every evaluation function output must carry a ``provenance`` field per
spec §2.4. This module produces it without leaking any developer-specific
strings (no real author names, no real institution paths).
"""

from __future__ import annotations

import os
import platform
import subprocess
from datetime import datetime, timezone
from typing import Any


def _git_commit_hash() -> str:
    """Best-effort short git commit hash.

    Returns ``"unknown"`` if not in a git repo or git is not on PATH —
    never raises.
    """
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return out.decode("utf-8").strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return "unknown"


def make_provenance(
    *,
    config_snapshot: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a provenance dict for evaluate_*() output.

    Parameters
    ----------
    config_snapshot : dict, optional
        A copy of the config used for this run. Useful for reviewer audit.
    extra : dict, optional
        Additional caller-supplied fields (e.g., axis_id, area).

    Returns
    -------
    dict with keys:
        commit_hash : str
        timestamp_utc : ISO-8601 string
        package_version : str
        python_version : str
        platform : str
        config_snapshot : dict | None
        ...extra fields
    """
    from v4msb_bench._version import __version__

    out: dict[str, Any] = {
        "commit_hash": _git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "config_snapshot": config_snapshot,
    }
    if extra:
        out.update(extra)
    return out
