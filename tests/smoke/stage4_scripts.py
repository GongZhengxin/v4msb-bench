"""Stage 4 smoke harness: 4 CLI scripts + 2 notebook executions on real cache.

6-step plan:
  1. v4msb-bench-quick exits 0, "PASS" in output, <300s.
  2. v4msb-bench-reproduce-main --area v4 --axes b1 writes b1_v4.json.
  3. v4msb-bench-reproduce-supp --area v4 --controls t1d writes t1d_v4.json.
  4. nbconvert --execute notebooks/01_quickstart.ipynb exits 0, all cells PASS.
  5. nbconvert --execute notebooks/02_axis_b1_walkthrough.ipynb exits 0.
  6. v4msb-bench-prepare-snapshot --dry: file list, no .git/, derived metadata OK.

Note: notebook 03 (~7 min) excluded — manual `jupyter nbconvert` per user spec.
Run via:
    python tests/smoke/stage4_scripts.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _banner(t: str) -> None:
    bar = "=" * 60
    print(f"\n{bar}\n{t}\n{bar}", flush=True)


def _run(cmd: list[str], *, timeout: int = 600) -> tuple[int, str]:
    """Run a subprocess, capture combined stdout+stderr, return (rc, output)."""
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout,
        cwd=str(REPO_ROOT), encoding="utf-8", errors="replace",
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _resolve_console(name: str) -> list[str]:
    """Return the invocation prefix for a console-script, preferring uv run."""
    return ["uv", "run", name]


def step_1_quick_verify() -> None:
    _banner("Step 1 / 6 -- v4msb-bench-quick (anchor cold-start, <300s)")
    t0 = time.time()
    rc, out = _run(_resolve_console("v4msb-bench-quick"), timeout=400)
    dt = time.time() - t0
    print(f"  exit code = {rc}; wall-clock {dt:.1f}s")
    assert rc == 0, f"P0 ESCALATE: quick_verify exit {rc}; tail:\n{out[-500:]}"
    assert dt < 300.0, f"P0 ESCALATE: quick_verify {dt:.1f}s exceeds 300s budget"
    assert "PASS" in out, f"P0 ESCALATE: 'PASS' not in quick_verify output\n{out[-500:]}"


def step_2_reproduce_main_b1() -> None:
    _banner("Step 2 / 6 -- v4msb-bench-reproduce-main --area v4 --axes b1")
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "results_main"
        cmd = _resolve_console("v4msb-bench-reproduce-main") + [
            "--area", "v4", "--axes", "b1",
            "--out", str(out_dir),
        ]
        rc, log = _run(cmd, timeout=400)
        print(f"  exit code = {rc}")
        assert rc == 0, f"P0 ESCALATE: reproduce_main exit {rc}; tail:\n{log[-500:]}"

        # Locate the b1 V4 JSON (axis-area aggregate file is the canonical output).
        candidates = list(out_dir.rglob("b1_v4*.json"))
        assert candidates, f"P0 ESCALATE: no b1_v4*.json in {out_dir}"
        b1_path = candidates[0]
        payload = json.loads(b1_path.read_text(encoding="utf-8"))
        for key in ("axis_id", "numerical_results", "methodology_neural", "provenance"):
            assert key in payload, f"P0 ESCALATE: schema missing '{key}' in {b1_path.name}"
        print(f"  wrote {b1_path.name}, schema OK")


def step_3_reproduce_supp_t1d() -> None:
    _banner("Step 3 / 6 -- v4msb-bench-reproduce-supp --area v4 --controls t1d")
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "results_supp"
        cmd = _resolve_console("v4msb-bench-reproduce-supp") + [
            "--area", "v4", "--axes", "",  # no axes, just controls
            "--controls", "t1d",
            "--out", str(out_dir),
        ]
        rc, log = _run(cmd, timeout=300)
        print(f"  exit code = {rc}")
        assert rc == 0, f"P0 ESCALATE: reproduce_supp exit {rc}; tail:\n{log[-500:]}"

        candidates = list(out_dir.rglob("t1d_v4*.json"))
        assert candidates, f"P0 ESCALATE: no t1d_v4*.json in {out_dir}"
        payload = json.loads(candidates[0].read_text(encoding="utf-8"))
        for key in ("axis_id", "numerical_results", "provenance"):
            assert key in payload, f"P0 ESCALATE: schema missing '{key}' in {candidates[0].name}"
        print(f"  wrote {candidates[0].name}, schema OK")


def _execute_notebook(nb_rel_path: str, *, timeout: int) -> None:
    nb_path = REPO_ROOT / nb_rel_path
    assert nb_path.exists(), f"notebook not found: {nb_path}"
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / nb_path.name
        cmd = [
            "uv", "run", "jupyter", "nbconvert",
            "--to", "notebook",
            "--execute", str(nb_path),
            "--output", str(out_path),
            "--ExecutePreprocessor.timeout=600",
        ]
        rc, log = _run(cmd, timeout=timeout)
        assert rc == 0, f"P0 ESCALATE: nbconvert {nb_rel_path} exit {rc}; tail:\n{log[-800:]}"

        executed = json.loads(out_path.read_text(encoding="utf-8"))
        cells = executed.get("cells", [])
        n_code = sum(1 for c in cells if c.get("cell_type") == "code")
        n_with_fig = sum(
            1 for c in cells if c.get("cell_type") == "code"
            for o in c.get("outputs", [])
            if "image/png" in (o.get("data") or {})
        )
        n_errors = sum(
            1 for c in cells if c.get("cell_type") == "code"
            for o in c.get("outputs", [])
            if (o.get("output_type") == "error")
        )
        print(f"  cells={len(cells)} (code={n_code}); figs={n_with_fig}; errors={n_errors}")
        assert n_errors == 0, f"P0 ESCALATE: {nb_rel_path} has {n_errors} cell error(s)"


def step_4_nbconvert_quickstart() -> None:
    _banner("Step 4 / 6 -- nbconvert --execute notebooks/01_quickstart.ipynb")
    _execute_notebook("notebooks/01_quickstart.ipynb", timeout=600)


def step_5_nbconvert_b1_walkthrough() -> None:
    _banner("Step 5 / 6 -- nbconvert --execute notebooks/02_axis_b1_walkthrough.ipynb")
    _execute_notebook("notebooks/02_axis_b1_walkthrough.ipynb", timeout=900)


def step_6_prepare_snapshot_dry() -> None:
    _banner("Step 6 / 6 -- v4msb-bench-prepare-snapshot --dry (file list + metadata gate)")
    cmd = _resolve_console("v4msb-bench-prepare-snapshot") + [
        "--output", str(REPO_ROOT / "_smoke_snapshot.tar.gz"),
        "--dry",
    ]
    rc, log = _run(cmd, timeout=120)
    print(f"  exit code = {rc}")
    assert rc == 0, f"P0 ESCALATE: prepare_snapshot --dry exit {rc}; tail:\n{log[-500:]}"
    assert ".git/" not in log, "P0 ESCALATE: prepare_snapshot would include .git/"
    # Derived metadata gate phrase (Branch A spec).
    assert any(s in log for s in ("metadata", "_artifact_kind", "derived")), \
        f"P0 ESCALATE: snapshot output lacks derived-metadata verify phrase\n{log[-500:]}"


def main() -> int:
    print(f"V4MSB Stage 4 smoke harness -- repo {REPO_ROOT}")
    cache = os.environ.get("V4MSB_BENCH_CACHE", "<not set>")
    print(f"V4MSB_BENCH_CACHE = {cache}")

    t0 = time.time()
    step_1_quick_verify()
    step_2_reproduce_main_b1()
    step_3_reproduce_supp_t1d()
    step_4_nbconvert_quickstart()
    step_5_nbconvert_b1_walkthrough()
    step_6_prepare_snapshot_dry()
    dt = time.time() - t0
    print(f"\n=== Stage 4 smoke harness PASS in {dt:.1f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
