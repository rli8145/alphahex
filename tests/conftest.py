"""Shared pytest configuration.

Puts ``packages/`` on ``sys.path`` so ``python -m pytest`` works from the repo root
without an editable install. An installed copy (``pip install -e ".[dev]"``) resolves to
the same files, so the two setups agree.
"""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGES_DIR = Path(__file__).resolve().parent.parent / "packages"

if str(PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGES_DIR))
