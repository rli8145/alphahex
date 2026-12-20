"""P4.2 remains a separate series even when a prior plan names the same checkpoint."""

from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("torch")

from catan_ml import p42_contract as c
from catan_ml.scale import checked
from catan_ml.self_play import encode


def test_preregistration_and_version_boundary(tmp_path):
    protocol = Path(__file__).resolve().parents[2] / "docs/ml/P4.2-protocol.md"
    assert sha256(protocol.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == c.PROTOCOL
    amendment = protocol.with_name("P4.2-amendment-1.md")
    assert sha256(amendment.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == c.AMENDMENT
    assert c.plan_schema(10) == c.plan_schema(11) == (c.Plan, 5)
    assert c.plan_schema(12) == c.plan_schema(16) == (c.AmendedPlan, 6)
    assert c.AmendedPlan.__required_keys__ == c.Plan.__required_keys__ | {"amendment_sha256"}
    path = tmp_path / "plan.json"
    for version in (1, 2, 3, 4, True):
        path.write_bytes(encode(dict(dict.fromkeys(c.Plan.__required_keys__), version=version)))
        with pytest.raises(ValueError, match="unsupported Plan"):
            checked(path, c.Plan, c.PLAN_VERSION)
