import json

from catan_eval.arena import SUITES
from catan_ml import cycle_contract as contract


def test_cycle_suites():
    assert contract.SELF_PLAY_VERSION == 1
    seeds = [s for block in contract.SEEDS.values() for s in block]
    reserved = set(range(60000, 70000))
    assert len(seeds) == len(set(seeds)) and set(seeds) <= reserved
    assert all(reserved.isdisjoint(suite) for suite in SUITES.values())
    assert contract.Position.__required_keys__ == {"chooser", "other", "search"}


def test_leaf_features():
    assert contract.LEAF_FEATURE_VERSION == 3
    assert len(set(contract.LOCAL_NAMES)) == 8
    assert contract.LOCAL_NAMES[4] == "opponent_best_site_pips"


def test_manifest():
    manifest = contract.ModelManifest(version=1, policy_sha256="a"*64, value_sha256="b"*64)
    assert json.loads(json.dumps(manifest))["version"] == contract.MANIFEST_VERSION
    assert manifest.keys() == contract.ModelManifest.__required_keys__


def test_cycle_summary():
    summary = contract.CycleSummary(version=1, dataset={}, curves={}, models={}, offline={},
                                    protocol={}, matches=[], decision="retain", reasons=["incomplete"])
    assert summary.keys() == contract.CycleSummary.__required_keys__
    assert json.loads(json.dumps(summary))["version"] == contract.CYCLE_VERSION
