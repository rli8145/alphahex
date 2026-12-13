import json

from catan_ml import diagnostic_contract as c


def test_corpus_contract():
    record = c.Corpus(version=1, name="scale", revision="abc", workers=10, teacher={},
                      blocks={"train": [1100000, 384]}, seconds=1., games={"1100000": "a"*64})
    assert record.keys() == c.Corpus.__required_keys__
    assert json.loads(json.dumps(record))["version"] == c.CORPUS_VERSION
