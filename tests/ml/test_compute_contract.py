import json
import pickle

import numpy as np

from catan_ml.compute_contract import (
    INFERENCE_VERSION, PROFILE_VERSION, ComputeProfile, InferenceRequest,
)


def test_profile_contracts_round_trip():
    request = InferenceRequest("policy", np.ones((3, 2), dtype=np.float32))
    received = pickle.loads(pickle.dumps(request))
    assert received.version == INFERENCE_VERSION == 1 and received.head == "policy"
    np.testing.assert_array_equal(request.rows, received.rows)
    report = ComputeProfile(version=PROFILE_VERSION, workload="games", settings={"workers": 2},
                            environment={}, startup_s=1., warmup={}, repeats=[{"seconds": 5.}])
    assert report.keys() == ComputeProfile.__required_keys__
    assert json.loads(json.dumps(report)) == report and PROFILE_VERSION == 1
