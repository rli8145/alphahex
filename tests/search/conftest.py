import pytest

from catan_engine import rules


@pytest.fixture(autouse=True)
def check_fast_path(monkeypatch):
    """Run the full legality check in apply_legal_action for search tests."""
    monkeypatch.setattr(rules, "CHECK_FAST_PATH", True)


@pytest.fixture(autouse=True)
def strict_determinize(monkeypatch):
    """Search tests fail loudly if the search cannot determinize the seat's observation."""
    from catan_bots.mcts_bot import STRICT_DETERMINIZE_ENV

    monkeypatch.setenv(STRICT_DETERMINIZE_ENV, "1")
