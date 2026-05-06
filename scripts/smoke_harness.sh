#!/usr/bin/env bash
# Stage-gated real-data smoke harness for the v4msb_bench refactor.
# See spec §4.5 + §11. Each stage_N.py touches the real PSTH cache to expose
# integration failures (shape, dtype, NaN, scale) that unit-test mocks cannot.
#
# Usage: bash scripts/smoke_harness.sh stage-{1,2,3,4,5,6}

set -euo pipefail

STAGE="${1:?usage: smoke_harness.sh stage-N}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

if [[ -z "${V4MSB_BENCH_CACHE:-}" && ! -d "$HOME/.v4msb_bench/cache" ]]; then
  echo "ERROR: V4MSB_BENCH_CACHE not set and ~/.v4msb_bench/cache/ does not exist."
  echo "Set the env var pointing at a populated cache, or run data/download.py."
  exit 2
fi

case "$STAGE" in
  stage-1)
    echo "=== Stage 1 smoke: data substrate (real cache) ==="
    python tests/smoke/stage1_data.py
    ;;
  stage-2)
    echo "=== Stage 2 smoke: 5 main axes on real subset ==="
    python tests/smoke/stage2_main_axes.py
    ;;
  stage-3)
    echo "=== Stage 3 smoke: supp axes + controls on real subset ==="
    python tests/smoke/stage3_supp_controls.py
    ;;
  stage-4)
    echo "=== Stage 4 smoke: scripts + notebooks ==="
    python tests/smoke/stage4_scripts.py
    bash scripts/quick_verify.sh
    jupyter nbconvert --to notebook --execute notebooks/01_quickstart.ipynb --output /tmp/qs.ipynb
    ;;
  stage-5)
    echo "=== Stage 5 smoke: release prep ==="
    python tests/smoke/stage5_release.py
    ;;
  stage-6)
    echo "=== Stage 6 smoke: full integration (16-axis ±5% anchor match) ==="
    python tests/smoke/stage6_integration.py
    ;;
  *)
    echo "Unknown stage: $STAGE"
    exit 1
    ;;
esac

echo "✅ $STAGE smoke harness PASS"
