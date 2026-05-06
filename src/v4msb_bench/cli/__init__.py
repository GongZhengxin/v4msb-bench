"""V4+MSB benchmark CLI entry points (Stage 4).

The console-script binaries declared in ``pyproject.toml [project.scripts]``
dispatch into the four ``main`` functions exposed by the modules in this
sub-package:

* ``v4msb-bench-quick``               -> :mod:`v4msb_bench.cli.quick_verify`
* ``v4msb-bench-reproduce-main``      -> :mod:`v4msb_bench.cli.reproduce_main`
* ``v4msb-bench-reproduce-supp``      -> :mod:`v4msb_bench.cli.reproduce_supp`
* ``v4msb-bench-prepare-snapshot``    -> :mod:`v4msb_bench.cli.prepare_snapshot`
"""

from __future__ import annotations

__all__ = [
    "quick_verify",
    "reproduce_main",
    "reproduce_supp",
    "prepare_snapshot",
]
