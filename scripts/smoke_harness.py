"""Stage-gated real-data smoke harness (cross-platform).

Replaces the previous bash-only ``smoke_harness.sh``. Runs the per-stage
``tests/smoke/stageN_*.py`` script via subprocess and propagates any failure
as a non-zero exit + appends an entry to ``legacy/refactor_escalation.log``
per spec §4.5.

Usage::

    python scripts/smoke_harness.py 1   # runs tests/smoke/stage1_data.py
    python scripts/smoke_harness.py 2   # runs tests/smoke/stage2_main_axes.py
    python scripts/smoke_harness.py 6   # final integration smoke

Prerequisite:
    ``V4MSB_BENCH_CACHE`` env var (or ``~/.v4msb_bench/cache/``) must be set
    so the underlying loader resolves the cache; otherwise the harness fails
    early with a clear message.
"""

from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

STAGE_ENTRYPOINTS: dict[int, str] = {
    1: "tests/smoke/stage1_data.py",
    2: "tests/smoke/stage2_main_axes.py",
    3: "tests/smoke/stage3_supp_controls.py",
    4: "tests/smoke/stage4_scripts.py",
    5: "tests/smoke/stage5_release.py",
    6: "tests/smoke/stage6_integration.py",
}

ESCALATION_LOG = REPO_ROOT / "legacy" / "refactor_escalation.log"


def _check_cache_env() -> str | None:
    """Return None if cache resolvable, else an error message string."""
    if os.environ.get("V4MSB_BENCH_CACHE"):
        cache = Path(os.environ["V4MSB_BENCH_CACHE"]).expanduser()
        if cache.is_dir():
            return None
        return (
            f"V4MSB_BENCH_CACHE={cache} does not point to an existing directory. "
            f"Set it to a populated cache (see scripts/setup_dev_cache.py for "
            f"developer setup, or run data/download.py for end-user setup)."
        )
    default_user = Path("~/.v4msb_bench/cache").expanduser()
    if default_user.is_dir():
        return None
    return (
        f"V4MSB_BENCH_CACHE not set and {default_user} does not exist. "
        f"Either export the env var or run data/download.py."
    )


def _append_escalation_entry(stage: int, script: Path, returncode: int) -> None:
    ESCALATION_LOG.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    entry = (
        f"\n[{timestamp}] stage-{stage} smoke fail\n"
        f"  Failure point: subprocess of {script.name} exited with code {returncode}\n"
        f"  Expected: smoke harness PASS (exit 0)\n"
        f"  Actual: non-zero exit code {returncode}\n"
        f"  Suspected cause: see stderr above\n"
        f"  Affected modules: see {script}\n"
        f"  Recommendation: read stderr above; halt + escalate to user before "
        f"proceeding to stage-{stage + 1}.\n"
    )
    with ESCALATION_LOG.open("a", encoding="utf-8") as fh:
        fh.write(entry)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "stage",
        type=int,
        choices=sorted(STAGE_ENTRYPOINTS),
        help="Stage number (1..6). See STAGE_ENTRYPOINTS in this file.",
    )
    args = parser.parse_args()

    err = _check_cache_env()
    if err is not None:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2

    script_rel = STAGE_ENTRYPOINTS[args.stage]
    script = REPO_ROOT / script_rel
    if not script.exists():
        print(
            f"ERROR: stage-{args.stage} smoke script not yet implemented: {script}",
            file=sys.stderr,
        )
        return 2

    bar = "=" * 60
    print(f"\n{bar}\n=== Stage {args.stage} smoke harness ({script_rel}) ===\n{bar}\n", flush=True)

    # Force UTF-8 IO so unicode in smoke logs renders correctly on Windows
    # (default cp1252/gbk would mangle ✓ etc.).
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        env=env,
    )
    if completed.returncode != 0:
        _append_escalation_entry(args.stage, script, completed.returncode)
        print(
            f"\n[smoke_harness] stage-{args.stage} FAIL — wrote escalation entry to "
            f"{ESCALATION_LOG.relative_to(REPO_ROOT)}",
            file=sys.stderr,
            flush=True,
        )
        return completed.returncode

    print(f"\n[smoke_harness] stage-{args.stage} PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
