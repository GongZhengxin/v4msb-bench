# Anonymous Review Workflow -- V4+MSB Benchmark

This document describes the workflow for keeping the V4+MSB benchmark
release anonymous during NeurIPS 2026 double-blind review, and the
de-anonymization checklist to apply post-acceptance.

## 1. Anonymous-friendly repo state (already in place)

Stage 1-5 already established the following anonymity properties; no
further action is required pre-submission:

- `pyproject.toml` author block uses `anonymous` /
  `anonymous@anonymous.4open` (no real name or institution).
- `[project.urls]` is intentionally omitted from `pyproject.toml`.
  Including any URL field with a placeholder string fails the
  pyproject schema, so the block is removed entirely until camera-ready.
- `CHANGELOG.md` uses `anonymous@anonymous.4open` in any signoff lines.
- `CITATION` content is a placeholder block (no real author name,
  ORCID, or affiliation).
- `LICENSE` carries no real copyright holder name (placeholder only).
- Git commit author is set locally to `anonymous` /
  `anonymous@anonymous.4open` for all commits in this repo. Verify with:
  ```
  git log --format='%an <%ae>' | sort -u
  ```
  Output should contain only `anonymous <anonymous@anonymous.4open>`.
- No real institution, lab name, server hostname, or personal email
  appears anywhere in `src/`, `tests/`, `docs/`, or `notebooks/`.
- CI matrix (`.github/workflows/ci.yml`) is Linux + macOS only;
  Windows is tested locally and noted in `CHANGELOG.md`.

## 2. HuggingFace anonymous dataset (already created)

- HF handle: `Xiaohong07`
- HF dataset URL:
  `https://huggingface.co/datasets/Xiaohong07/v4msb-neuropixels-benchmark`
- `REPO_ID` is hardcoded in
  `src/v4msb_bench/data/download.py` so users do not need to discover it.
- User action: ensure the `Xiaohong07` HF account profile, email, and
  any linked social handles are NOT linked to the real author identity.
  In particular, audit the HF profile page for: display name, avatar,
  bio text, Twitter/GitHub links, and account email visibility.

## 3. HuggingFace dataset upload procedure (one-time, manual)

This is run once before submission, from the local cache directory.

```
# 3.1 Login. Use a NEW token created specifically for the anonymous
# Xiaohong07 account (do not reuse a token tied to a real account).
hf auth login
# Or, non-interactive:
export HF_TOKEN=hf_xxxxxxxxxxxx

# 3.2 Upload the prepared cache directory as a dataset repo.
huggingface-cli upload \
    Xiaohong07/v4msb-neuropixels-benchmark \
    <local_cache_dir> \
    --repo-type=dataset

# 3.3 Verify upload.
# Open in browser:
#   https://huggingface.co/datasets/Xiaohong07/v4msb-neuropixels-benchmark
# Confirm: dataset card renders, file tree shows expected layout,
# Croissant metadata is auto-emitted (visible at the page footer
# from dataset_card.md YAML frontmatter).
```

If `hf auth login` is not available, use `huggingface-cli login`
instead (older CLI alias).

## 4. 4open.science anonymous code repo (recommended for NeurIPS 2026)

NeurIPS double-blind review encourages an anonymous code link.
`anonymous.4open.science` is the standard route.

```
# 4.1 Visit https://anonymous.4open.science/
# 4.2 Click "Submit your repo"
# 4.3 Either:
#       (a) upload the v4msb-bench/ directory as a zip
#           (exclude .git/, .venv/, .pytest_cache/, data/, results/)
#       (b) provide a GitHub URL and 4open.science will fetch it
# 4.4 Receive an anonymous URL of the form
#       https://anonymous.4open.science/r/v4msb-bench-XXXX/
# 4.5 Record this URL in the paper supplementary section.
```

Note: 4open.science strips git history, so anonymous git author is a
belt-and-suspenders precaution rather than the primary defense.

## 5. NeurIPS 2026 OpenReview integration

Two artefacts go into the OpenReview submission:

```
# 5.1 Code link (anonymous):
#       https://anonymous.4open.science/r/v4msb-bench-XXXX/
#     Place in the paper supplementary "Code availability" section.

# 5.2 Data link (anonymous HF dataset):
#       https://huggingface.co/datasets/Xiaohong07/v4msb-neuropixels-benchmark
#     Cite the HF-auto-generated dataset DOI in section M / supplement.

# 5.3 Optional: prepare a snapshot tarball for direct OpenReview upload:
#       v4msb-bench-prepare-snapshot --output-dir snapshot/
#     Then attach snapshot/v4msb-bench-snapshot.tar.gz to the
#     OpenReview supplementary materials field.
```

## 6. Camera-ready de-anonymization checklist (POST-ACCEPTANCE only)

Do NOT execute any item below before notification of acceptance.

- [ ] Restore real `[project.urls]` (homepage, repository, issues) in
      `pyproject.toml`.
- [ ] Update local git config to real author name and email; squash or
      rewrite history as needed before pushing to public GitHub.
- [ ] Replace `anonymous` / `anonymous@anonymous.4open` in
      `CHANGELOG.md`, `pyproject.toml`, and any other source file.
- [ ] Push the repository to a public GitHub repository under the real
      account.
- [ ] Migrate the HF dataset to a real-named account (HF supports
      "transfer ownership"), or rename `Xiaohong07` if that handle is
      acceptable as the public identity.
- [ ] Update `CITATION.cff` (or pyproject citation block) with real
      author names, ORCIDs, and affiliations.
- [ ] Bump version `0.1.0rc1` -> `0.1.0` (or `0.2.0` if there are
      substantive post-review changes).
- [ ] Add or update `LICENSE` with the real copyright holder line.
- [ ] Tag a release `v0.1.0` and create a GitHub Release with the
      snapshot tarball attached.
- [ ] Update `README.md` badges (CI, PyPI, HF dataset) to point at the
      de-anonymized URLs.
- [ ] Announce: HF dataset card "About" section, paper camera-ready,
      lab page.
