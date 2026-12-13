import json

from catan_ml import diagnostic_contract as c


def test_corpus_contract():
    record = c.Corpus(version=1, name="scale", revision="abc", workers=10, teacher={},
                      blocks={"train": [1100000, 384]}, seconds=1., games={"1100000": "a"*64})
    assert record.keys() == c.Corpus.__required_keys__
    assert json.loads(json.dumps(record))["version"] == c.CORPUS_VERSION


def test_encoded_chunk():
    doc = c.EncodedChunk(version=1, source_sha256="a"*64, arrays_sha256="b"*64,
                         games=12, capped=0, values=8000, policies=500)
    assert doc.keys() == c.EncodedChunk.__required_keys__
    assert json.loads(json.dumps(doc))["version"] == c.CHUNK_VERSION
