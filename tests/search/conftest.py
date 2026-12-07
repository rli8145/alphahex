import pytest

from catan_engine import rules


@pytest.fixture(autouse=True)
def check_fast_path(monkeypatch):
    """Run the full legality check in apply_legal_action for search tests."""
    monkeypatch.setattr(rules, "CHECK_FAST_PATH", True)
