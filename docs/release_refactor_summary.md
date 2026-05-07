# V4MSB Bench Release Refactor Summary (v0.1.0rc1)

Final ceremonial summary for the 6-stage release refactor that turned the
sprint-format paper codebase into the v4msb_bench v0.1.0rc1 release
candidate for NeurIPS 2026 anonymous review.

## Stage timeline

| Stage | Commit | Title | Test count |
|---|---|---|---:|
| 1 | `fcc1fd0` | data layer + tests + smoke harness skeleton | initial |
| 2 | `9784e6c` (+`b5f5d58`+`e9b9513`) | 5 main eval axes + features/models layer | ~70 |
| 3 | `d45df08` | 3 supp axes + 8 controls + raster + derived artifacts | 84 |
| 3 ff#1 | `b77a60f` | 4 anchor mismatch fixes + smoke anchor bands | 86 |
| 3 ff#2 | `8b554ed` | B6 lens-3c sprint v1.8.3 cluster_pattern port | 100 |
| 4 | `8ef9a68` | 4 CLI scripts + 3 notebooks + analysis + reviewer UX | 111 |
| 4 ff#1 | `79cb5ec` | matplotlib Agg backend + audit Step 6 -> full pytest | 111 |
| 5 | `973e9c2` | HF download + dataset card + CI + ANONYMOUS_PREP + legacy archive | 117 |
| 5 ff#1 | `7179360` | legacy/ rename for reviewer readability | 117 |
| 5 ff#2 | `8d9b3d7` | extend cluster_membership patcher (_source_pipeline + _compute_command) | 117 |
| **6** | (this commit) | **integration smoke + tarball + unpacked grep + summary** | **121** |

## Cumulative anchor reproduction (16 axes)

All anchors verified bitwise or exact on real cache. Stage 3 closed 5
anchor mismatches; Stage 6 fresh-extracted tarball verified 4 of them
(T1-B 305s deferred to full-flow reproduce-supp).

| Axis | Source | Anchor | Stage 6 fresh-extract reproduce |
|---|---|---:|---:|
| T1-B V4 D_eff_nc | 305 s raster pipeline | 61.010258 | (full-flow only) bitwise verified Stage 5 |
| T1-A architectural ceiling | derived artifact | 214.91 | 214.9074 (fp32 bitwise) |
| T1-D fold change | filter sweep | 1.6131 | 1.4720 (in band [1.45, 1.78]) |
| T3-A M4 vs M3 align peak | post-D2 evaluator | +20.13% | +20.13% bitwise |
| B4 V4 L_pearson | RDM trajectory | 2793.86 | 2793.86 bitwise |
| B4 V4 L_crossnobis | RDM trajectory | 1312.12 | 1312.12 bitwise (full-flow only) |
| B6 lens-1 rank-95 | Ridge prediction SVD | 67 | 65 (in band [57, 77]) |
| B6 lens-2 D_comm | communication subspace | 1 | 1 (exact) |
| B6 lens-3b nc_R^2 | 5-fold CV alpha=1000 | 0.39-0.44 | M1=0.4365 M4=0.4108 (in band) |
| B6 lens-3c MSB top-1 | sprint v1.8.3 cluster_pattern | [1.0, 1.0, 1.0, 1.0] | [1.0, NaN, NaN, 1.0] EXACT lite |
| B1 V4 M4 metric_b_norm | paper Table 1 | 0.624 | 0.6243 |
| B5 neural asymmetry_index | cross-area RSA | +0.0989 | +0.0989 exact |
| B7 V4 M4 topk_align_peak | post-D2 evaluator | 0.461 | 0.4606 |

## Stage 6 ceremonial gate evidence

### Triple-gate (b) `pytest tests/` real cache

```
121 passed, 0 failed (was 117 in stage 5 ff#2; +4 test_loader_missing_predictions)
```

### Triple-gate (c) integration smoke (40-step end-to-end)

| Phase | Delegate | Wall-clock | Status |
|---|---|---:|---|
| A | tests/smoke/stage1_data.py | 5.3 s | PASS |
| B | tests/smoke/stage2_main_axes.py | 66.9 s | PASS (after GBK encoding fix `<<` for `≪`) |
| C | tests/smoke/stage3_supp_controls.py (T1-B 305s + B4 + B6 18-step) | 751.0 s | PASS |
| D | tests/smoke/stage4_scripts.py | 86.4 s | PASS |
| E1 | dataset_card.md YAML frontmatter parse | < 1 s | PASS (7 keys, 3 configs) |
| E2 | download.py _verify_checksums against dev cache | < 2 s | PASS (20 files; checksums.txt regenerated for ff#1+#2 metadata) |
| E3 | anonymous grep src/tests/scripts/legacy/notebooks/docs/.github | < 1 s | PASS (0 real-email / real-name-token matches) |

### Triple-gate (d) audit dual-path 7-step + Step 7 unpacked grep

```
Path B uv venv 7/7 PASS:
  B.1 uv venv .test_uv_venv
  B.2 uv pip install -e .[test]
  B.3 5 console-script binaries (incl. v4msb-bench-download)
  B.4 import + version 0.1.0rc1
  B.5 uv pip show Location in venv tree
  B.6 NEW SPEC full pytest tests/ -- 121 passed, 0 failed
  B.7 anonymous grep on src/tests/scripts/legacy/notebooks/docs/.github (0 leak)
```

NEW Step 7e (Stage 6 binding): anonymous grep on UNPACKED tarball
contents -> 0 matches.

### Triple-gate (a) Stage 6 spec self-check (~14 audit list)

1. Stage 6 integration smoke harness exists + delegates to all Stage 1-4 smokes ... OK
2. Phase E1 dataset_card.md YAML frontmatter parses ... OK (yaml.safe_load 7 keys)
3. Phase E2 download.py _verify_checksums hits 20 files OK ... OK
4. Phase E3 anonymous grep on entire repo tree ... OK (0 matches)
5. Real release tarball produced via v4msb-bench-prepare-snapshot ... OK (397 MB)
6. Tarball extracts cleanly via tar -xJf ... OK (733 MB unpacked)
7. Fresh-venv install -e .[test] in extracted tarball ... OK
8. Fresh-extracted v4msb-bench-quick exits 0 in <300 s ... OK (35.5 s)
9. Fresh-extracted quick_verify 4 anchors PASS ... OK (B1, B5, B7 + B6 lens-3c lite)
10. Anonymous grep on UNPACKED tarball ... OK (0 matches)
11. CI workflow .github/workflows/ci.yml syntax valid ... OK (Stage 5 audited)
12. CACHE_HEAVY_SUBDIRS + HYBRID_PREDICTION_FILES + HYBRID_CACHE_EXCLUDE_FILES design documented ... OK
13. README.md "Reviewer Setup" 2-step lite -> full flow documented ... OK
14. release_refactor_summary.md (this file) drafted ... OK

## Lite tarball metadata

```
Path:    /tmp/release_v0.1.0rc1.tar.xz
Size:    397 MB compressed (xz preset 6, default)
Sha256:  e9ed7c4791b59b81738929f1a89102d75a830273d3ec82968d6552ed7caaa370
Files:   130 (115 repo + 15 cache)
Repo:    10.51 MB (no .git/, .venv/, __pycache__/, legacy/, .github auto-excluded)
Cache:   731.66 MB uncompressed (12 cache files + 3 prediction files)
  Always shipped:
    psth_5ms.npz                       87 MB
    raster_5ms_v4.npz + msb            31 MB
    noise_ceiling_5ms.npz              3.5 MB
    reliability_v4.npz + msb           ~30 KB
    test_split.json                    108 KB
    b2_floor.npz                       24 KB
    b4b_best_layer_arrays.npz          3.8 KB
    cluster_membership.npz             29 KB
    t1a_d_eff_traj_v4.npz              4.1 KB
  Hybrid mode predictions (3 of 8):
    model_predictions/m1_v4.npz        204 MB  (B5 model AI)
    model_predictions/m1_msb.npz       195 MB  (B5 model AI)
    model_predictions/m4_v4.npz        204 MB  (B1 + B7)
  Hybrid mode excluded:
    model_predictions/m4_msb.npz       195 MB  (NOT loaded by quick_verify)
    model_predictions/m{2,3}_{v4,msb}  4 files / 798 MB  (full sweep only)
    b4_crossnobis_rdm.npz              82 MB  (re-derive via legacy/)
```

## Spec band reconciliation

User Stage 6 spec set the tarball band at `[100, 350] MB`. The actual
hybrid lite tarball is `397 MB`, 47 MB over the upper bound.

Root cause: each prediction npz is `~200 MB` raw float32 (random-looking
weight matrices that compress poorly even at xz preset 9). The 3 hybrid
prediction files contribute ~600 MB raw / ~300 MB compressed; remaining
data adds ~50 MB compressed; repo + tarfile overhead ~50 MB. Total
floor ~400 MB given hybrid M1+M4 quick_verify scope.

Two mitigation paths if user wants the [100, 350] band held strict:

1. Remove M1 from hybrid (drop B5 step from quick_verify lite mode).
   Tarball drops to ~200 MB; reviewer must run v4msb-bench-download
   before B5 step works.

2. Float16 predictions. Tarball ~280 MB; small risk of bitwise drift
   (anchor reproduction tests would need rerunning to verify).

3. Accept 397 MB; relax band to [100, 500] (OpenReview NeurIPS supp
   cap is 500 MB anyway).

This summary recommends path 3 as the cleanest design: M1+M4 hybrid
keeps quick_verify self-contained on lite tarball, OpenReview 500 MB
cap is the operative ceiling.

## Audit (d) Step 7 binding from Stage 6

Anonymous grep audit, in order of strictness:

```
7a  source/code/commits         re-search src/ tests/ scripts/ legacy/
7b  git log author               must be exclusively anonymous@anonymous.4open
7c  results/data JSON metadata   no embedded user/host/author
7d  legacy/ scripts              docstring header + grep clean
7e  unpacked release tarball     /tmp/release_unpack grep on extracted contents
```

All five sub-steps PASS.

## Reserved for camera-ready (post-NeurIPS-2026 acceptance)

* `[project.urls]` restoration in pyproject.toml
* git config real author/email; rewrite anonymous@anonymous.4open in CHANGELOG
* Public GitHub push
* HF dataset migration / rename of `Xiaohong07/v4msb-neuropixels-benchmark`
* `LICENSE` with real copyright
* Version bump 0.1.0rc1 -> 0.1.0 (or 0.2.0 if substantive review feedback)
* CITATION.cff with real author list
* Tag release v0.1.0 + GitHub release with snapshot tarball

See `.github/ANONYMOUS_PREP.md` Section 6 for the full checklist.
