import pytest

from catan_engine import rules


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: extra seeds; deselect with -m 'not slow'")


@pytest.fixture(autouse=True)
def check_fast_path(monkeypatch):
    """Run the full legality check in apply_legal_action for engine tests."""
    monkeypatch.setattr(rules, "CHECK_FAST_PATH", True)
