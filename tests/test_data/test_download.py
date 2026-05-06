"""Unit tests for v4msb_bench.data.download.

These tests never make real HuggingFace calls. ``snapshot_download`` is
mocked via :mod:`unittest.mock`; ``_verify_checksums`` is exercised against
on-disk fixture files written into ``tmp_path`` with a synthetic
``checksums.txt`` placed where the production code expects it (project
``data/checksums.txt``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest import mock

import pytest

from v4msb_bench.data import download as download_mod
from v4msb_bench.data.download import (
    REPO_ID,
    _verify_checksums,
    download_cache,
    main,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_fixture_cache(cache_root: Path) -> dict[str, str]:
    """Populate ``cache_root`` with two tiny files and return their sha256."""
    cache_root.mkdir(parents=True, exist_ok=True)
    files = {
        "psth_5ms.npz": b"fixture-psth-content",
        "test_split.json": b'{"train_stim_index": [], "test_stim_index": []}',
    }
    expected: dict[str, str] = {}
    for name, payload in files.items():
        (cache_root / name).write_bytes(payload)
        expected[name] = hashlib.sha256(payload).hexdigest()
    return expected


def _patch_checksums_path(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    """Redirect ``_verify_checksums`` to read a custom ``checksums.txt``.

    The production helper computes ``checksums_path`` from
    ``__file__`` of the download module. We override that by patching
    :func:`pathlib.Path.resolve` is heavyweight — instead we patch the module
    attribute used to construct the path. The path is built via
    ``Path(__file__).resolve().parent.parent.parent.parent / "data"``.

    The simplest robust approach: monkeypatch the module's ``Path`` to a
    subclass whose ``resolve`` returns a predetermined location? Too ugly.
    Instead we monkeypatch ``_verify_checksums`` itself with a wrapper that
    pre-loads the test checksums file into a temp dir and re-injects.

    Cleanest: patch ``download_mod.__file__`` so the relative dance lands on
    a temp project root we control.
    """
    # Build a fake project layout: <root>/src/v4msb_bench/data/download.py.
    fake_root = target / "fake_proj"
    fake_module_dir = fake_root / "src" / "v4msb_bench" / "data"
    fake_module_dir.mkdir(parents=True, exist_ok=True)
    fake_module_file = fake_module_dir / "download.py"
    fake_module_file.write_text("# placeholder for __file__\n", encoding="utf-8")
    monkeypatch.setattr(download_mod, "__file__", str(fake_module_file))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_repo_id_constant() -> None:
    """REPO_ID is the agreed HF dataset id."""
    assert REPO_ID == "Xiaohong07/v4msb-neuropixels-benchmark"


def test_verify_checksums_passes_on_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """When sha256 matches expected, no exception is raised."""
    cache_root = tmp_path / "cache"
    expected = _write_fixture_cache(cache_root)

    _patch_checksums_path(monkeypatch, tmp_path)
    fake_root = Path(download_mod.__file__).resolve().parent.parent.parent.parent
    (fake_root / "data").mkdir(parents=True, exist_ok=True)
    checksums_path = fake_root / "data" / "checksums.txt"
    checksums_path.write_text(
        "# header comment\n"
        + "\n".join(f"{sha}  {name}" for name, sha in expected.items())
        + "\n",
        encoding="utf-8",
    )

    _verify_checksums(cache_root, quiet=False)
    captured = capsys.readouterr()
    assert "Checksums OK" in captured.out
    assert "2 files verified" in captured.out


def test_verify_checksums_raises_on_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tampering one byte triggers ValueError with the offending filename."""
    cache_root = tmp_path / "cache"
    expected = _write_fixture_cache(cache_root)

    _patch_checksums_path(monkeypatch, tmp_path)
    fake_root = Path(download_mod.__file__).resolve().parent.parent.parent.parent
    (fake_root / "data").mkdir(parents=True, exist_ok=True)
    checksums_path = fake_root / "data" / "checksums.txt"
    checksums_path.write_text(
        "\n".join(f"{sha}  {name}" for name, sha in expected.items()) + "\n",
        encoding="utf-8",
    )

    # Tamper one byte of psth_5ms.npz.
    target_file = cache_root / "psth_5ms.npz"
    target_file.write_bytes(target_file.read_bytes() + b"X")

    with pytest.raises(ValueError) as excinfo:
        _verify_checksums(cache_root, quiet=True)
    assert "psth_5ms.npz" in str(excinfo.value)
    assert "Checksum mismatch" in str(excinfo.value)


def test_verify_checksums_missing_file_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Files listed in checksums.txt but missing on disk are tolerated."""
    cache_root = tmp_path / "cache"
    expected = _write_fixture_cache(cache_root)

    _patch_checksums_path(monkeypatch, tmp_path)
    fake_root = Path(download_mod.__file__).resolve().parent.parent.parent.parent
    (fake_root / "data").mkdir(parents=True, exist_ok=True)
    checksums_path = fake_root / "data" / "checksums.txt"

    # Add an entry for a file that does NOT exist on disk; should not error.
    bogus_sha = "0" * 64
    lines = [f"{sha}  {name}" for name, sha in expected.items()]
    lines.append(f"{bogus_sha}  optional/missing_shard.npz")
    checksums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _verify_checksums(cache_root, quiet=True)


def test_download_cache_happy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """download_cache delegates to snapshot_download and verifies checksums."""
    cache_root = tmp_path / "cache"
    expected = _write_fixture_cache(cache_root)

    # Pre-stage checksums.txt so verification passes.
    _patch_checksums_path(monkeypatch, tmp_path)
    fake_root = Path(download_mod.__file__).resolve().parent.parent.parent.parent
    (fake_root / "data").mkdir(parents=True, exist_ok=True)
    checksums_path = fake_root / "data" / "checksums.txt"
    checksums_path.write_text(
        "\n".join(f"{sha}  {name}" for name, sha in expected.items()) + "\n",
        encoding="utf-8",
    )

    fake_snapshot = mock.MagicMock(return_value=str(cache_root))
    fake_hub_module = mock.MagicMock()
    fake_hub_module.snapshot_download = fake_snapshot
    with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hub_module}):
        result = download_cache(
            target=cache_root, revision="main", verify_checksums=True, quiet=True
        )

    assert result == cache_root.resolve()
    fake_snapshot.assert_called_once()
    kwargs = fake_snapshot.call_args.kwargs
    assert kwargs["repo_id"] == REPO_ID
    assert kwargs["repo_type"] == "dataset"
    assert kwargs["revision"] == "main"
    assert kwargs["local_dir"] == str(cache_root.resolve())


def test_main_argparse_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """``main()`` parses argv, calls download_cache, returns 0."""
    cache_root = tmp_path / "cli_cache"
    expected = _write_fixture_cache(cache_root)

    _patch_checksums_path(monkeypatch, tmp_path)
    fake_root = Path(download_mod.__file__).resolve().parent.parent.parent.parent
    (fake_root / "data").mkdir(parents=True, exist_ok=True)
    checksums_path = fake_root / "data" / "checksums.txt"
    checksums_path.write_text(
        "\n".join(f"{sha}  {name}" for name, sha in expected.items()) + "\n",
        encoding="utf-8",
    )

    fake_snapshot = mock.MagicMock(return_value=str(cache_root))
    fake_hub_module = mock.MagicMock()
    fake_hub_module.snapshot_download = fake_snapshot
    with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hub_module}):
        rc = main(["--target", str(cache_root), "--revision", "main"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Cache at:" in out
    assert "V4MSB_BENCH_CACHE=" in out
