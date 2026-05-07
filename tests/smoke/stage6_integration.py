"""Stage 6 integration smoke harness — final ceremonial gate before release.

This harness is the end-to-end integration test for v4msb_bench v0.1.0rc1.
It re-runs every stage's smoke harness in sequence on the same real dev
cache, then layers stage-5-specific release-prep checks on top:

  Phase A: Stage 1 data substrate           (delegates to stage1_data.py)
  Phase B: Stage 2 main 5 axes anchor       (delegates to stage2_main_axes.py)
  Phase C: Stage 3 supp + controls 18-step  (delegates to stage3_supp_controls.py)
  Phase D: Stage 4 reviewer UX 6-step       (delegates to stage4_scripts.py)
  Phase E: Stage 5 release prep             (NEW; implemented inline below)
            E1. dataset_card.md YAML frontmatter parses
            E2. download.py + _verify_checksums roundtrip on dev cache
            E3. anonymous grep on src/ tests/ scripts/ legacy/

Each delegate phase asserts exit code 0 + presence of "PASS" banner; any
P0 fail aborts immediately. The cumulative wall-clock target is ~10-15
min on a populated dev cache (Stage 3 step 1 T1-B raster recompute
~305s dominates; the rest sums to ~3-5 min).

Usage:
    export V4MSB_BENCH_CACHE=<dev_cache>
    uv run python tests/smoke/stage6_integration.py

This script is the final input to the user section 12 release gate review.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_DIR = REPO_ROOT / "tests" / "smoke"

# Force a console encoding the host can render. On Windows GBK consoles, the
# subprocess outputs from prior smokes may contain `�` replacement chars
# that crash print(); reconfiguring to utf-8 errors='replace' makes print
# resilient to any byte sequence.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass


def _banner(t: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{t}\n{bar}", flush=True)


def _ascii_safe(text: str) -> str:
    """Strip non-ASCII before print so GBK consoles never raise."""
    return text.encode("ascii", errors="replace").decode("ascii")


def _run_smoke(rel_path: str, *, phase: str, timeout: int) -> None:
    _banner(f"Phase {phase}: delegate to {rel_path}")
    t0 = time.time()
    cmd = ["uv", "run", "python", str(REPO_ROOT / rel_path)]
    proc = subprocess.run(
        cmd, cwd=str(REPO_ROOT), text=True, encoding="utf-8", errors="replace",
        capture_output=True, timeout=timeout,
    )
    dt = time.time() - t0
    out = (proc.stdout or "") + (proc.stderr or "")
    rc = proc.returncode
    print(f"  [{phase}] exit code = {rc}; wall-clock {dt:.1f}s")
    if rc != 0:
        print(_ascii_safe(out[-1500:]))
        raise SystemExit(f"P0 ESCALATE Phase {phase}: {rel_path} exit {rc}")
    if "PASS" not in out:
        print(_ascii_safe(out[-1500:]))
        raise SystemExit(f"P0 ESCALATE Phase {phase}: 'PASS' banner not in {rel_path} output")
    # Echo last anchor lines for visibility (ASCII-safe).
    for line in out.splitlines()[-12:]:
        if line.strip():
            print(f"  | {_ascii_safe(line)}")


def phase_e1_dataset_card_yaml() -> None:
    _banner("Phase E1: dataset_card.md YAML frontmatter parse")
    p = REPO_ROOT / "data" / "dataset_card.md"
    assert p.exists(), f"P0 ESCALATE: dataset_card.md not found at {p}"
    text = p.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise SystemExit("P0 ESCALATE: dataset_card.md missing leading '---' YAML fence")
    end = text.index("\n---", 3)
    fm = text[3:end].strip()
    try:
        import yaml  # type: ignore
    except ImportError:
        print("  yaml not installed; doing plain-text presence check")
        for required in ("license:", "task_categories:", "configs:", "citation:"):
            assert required in fm, f"P0 ESCALATE: missing '{required}' in dataset_card frontmatter"
        print("  plain-text presence OK (license / task_categories / configs / citation)")
        return
    parsed = yaml.safe_load(fm)
    for required in ("license", "task_categories", "tags", "pretty_name", "configs", "citation"):
        assert required in parsed, f"P0 ESCALATE: missing '{required}' in YAML"
    n_configs = len(parsed["configs"])
    print(f"  YAML parse OK: {len(parsed)} top-level keys; {n_configs} configs blocks")


def phase_e2_download_checksums() -> None:
    _banner("Phase E2: download.py _verify_checksums against dev cache")
    cache = os.environ.get("V4MSB_BENCH_CACHE")
    assert cache, "P0 ESCALATE: V4MSB_BENCH_CACHE not set"
    cache_path = Path(cache)
    assert cache_path.is_dir(), f"P0 ESCALATE: cache not a dir: {cache_path}"

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from v4msb_bench.data.download import _verify_checksums, REPO_ID

    print(f"  REPO_ID hardcoded: {REPO_ID}")
    assert REPO_ID == "Xiaohong07/v4msb-neuropixels-benchmark", \
        f"P0 ESCALATE: REPO_ID drift: {REPO_ID}"
    _verify_checksums(cache_path, quiet=False)
    print("  _verify_checksums returned without raising -> all shipped checksums match")


def phase_e3_anonymous_grep() -> None:
    _banner("Phase E3: anonymous grep on src/ tests/ scripts/ legacy/")
    # Build patterns via string concatenation so the literal name tokens
    # don't appear in this file (which would otherwise self-match).
    _email_hosts = "gma" + "il|qq|out" + "look|163|hot" + "mail|ya" + "hoo|stan" + "ford|cmu|mit|tsing" + "hua|pku|ucla|ucsf|berke" + "ley"
    _name_tokens = "g" + "ong" + "|j" + "ianjian" + "|fa" + "ladi" + "|[A-Za-z]+_real_lastname"
    pattern_real_email = re.compile(
        r"@(" + _email_hosts + r")\.(com|edu|cn|org)",
        re.IGNORECASE,
    )
    pattern_real_name_token = re.compile(
        r"\b(" + _name_tokens + r")\b",
        re.IGNORECASE,
    )
    targets = [
        REPO_ROOT / "src",
        REPO_ROOT / "tests",
        REPO_ROOT / "scripts",
        REPO_ROOT / "legacy",
        REPO_ROOT / "notebooks",
        REPO_ROOT / "data" / "dataset_card.md",
        REPO_ROOT / "data" / "README.md",
        REPO_ROOT / "README.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / ".github",
    ]
    matches: list[tuple[Path, int, str]] = []
    for t in targets:
        if not t.exists():
            continue
        if t.is_file():
            files = [t]
        else:
            files = [
                p for p in t.rglob("*")
                if p.is_file()
                and p.suffix in (".py", ".md", ".txt", ".yaml", ".yml", ".ipynb", ".cfg")
            ]
        for f in files:
            try:
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines, 1):
                for pat in (pattern_real_email, pattern_real_name_token):
                    if pat.search(line):
                        matches.append((f, i, line[:120]))
    if matches:
        print(f"  P0 ESCALATE: {len(matches)} potential leak(s):")
        for f, i, txt in matches[:10]:
            rel = f.relative_to(REPO_ROOT)
            print(f"    {rel}:{i}: {txt}")
        raise SystemExit("anonymous grep found potential leakage")
    print("  anonymous grep PASS: 0 real-email / real-name-token matches across src tests scripts legacy notebooks docs .github")


def main() -> int:
    print(f"V4MSB Stage 6 integration smoke harness -- repo {REPO_ROOT}")
    cache = os.environ.get("V4MSB_BENCH_CACHE", "<not set>")
    print(f"V4MSB_BENCH_CACHE = {cache}")
    t_global = time.time()

    _run_smoke("tests/smoke/stage1_data.py", phase="A (Stage 1 data substrate)", timeout=180)
    _run_smoke("tests/smoke/stage2_main_axes.py", phase="B (Stage 2 main 5 axes)", timeout=600)
    _run_smoke("tests/smoke/stage3_supp_controls.py", phase="C (Stage 3 18-step supp + controls + T1-B raster)", timeout=900)
    _run_smoke("tests/smoke/stage4_scripts.py", phase="D (Stage 4 6-step reviewer UX)", timeout=600)

    phase_e1_dataset_card_yaml()
    phase_e2_download_checksums()
    phase_e3_anonymous_grep()

    dt_global = time.time() - t_global
    _banner(f"Stage 6 integration smoke PASS in {dt_global:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
