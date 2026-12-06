"""Pytest port of the six deterministic engine smoke checks in ``catan_engine.validation``.

Each check is called as-is, so ``python -m catan_engine.validation`` and pytest exercise the
same code. The checks raise ``EngineSmokeFailure`` (an ``AssertionError``) on failure.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from catan_engine import validation

SMOKE_CHECKS: dict[str, Callable[[], None]] = {
    "setup resource payout": validation._check_setup_resource_payout,
    "robber and friendly robber": validation._check_robber_and_friendly_robber,
    "dev-card timing": validation._check_dev_card_timing,
    "ports": validation._check_ports,
    "discard flow": validation._check_discard_flow,
    "longest road": validation._check_longest_road,
}


@pytest.mark.parametrize("check", list(SMOKE_CHECKS.values()), ids=list(SMOKE_CHECKS))
def test_engine_smoke_check(check: Callable[[], None]) -> None:
    check()


def test_smoke_check_list_matches_validation_module() -> None:
    # Fails if validation.py gains, drops or renames a check without this file following.
    assert validation.run_engine_smoke_checks() == list(SMOKE_CHECKS)


def test_validation_cli_exits_zero() -> None:
    assert validation.main(["--quiet"]) == 0
