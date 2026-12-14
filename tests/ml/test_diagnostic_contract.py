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


def test_fit_record():
    doc = c.FitRecord(version=1, head="value", games=384, settings={}, source_sha256="a"*64,
                      file_sha256="b"*64, seconds=1., curve=[], metrics={})
    assert doc.keys() == c.FitRecord.__required_keys__
    assert json.loads(json.dumps(doc))["version"] == c.FIT_VERSION


def test_probe_record():
    doc = c.ProbeRecord(version=2, revision="abc", seed=1200000, source_sha256="b"*64, decisions=[])
    assert doc.keys() == c.ProbeRecord.__required_keys__
    assert json.loads(json.dumps(doc))["version"] == c.PROBE_VERSION


def test_diagnostic_report():
    report = c.DiagnosticReport(version=1, revision="abc", corpora={}, fits=[],
                                differences={}, probes={}, continuing_gain=[])
    assert report.keys() == c.DiagnosticReport.__required_keys__
    assert json.loads(json.dumps(report))["version"] == c.DIAGNOSTIC_VERSION


def test_shortlist_report():
    doc = c.ShortlistReport(version=1, revision="abc", reference_revision="def", probe_version=1, results={})
    assert doc.keys() == c.ShortlistReport.__required_keys__
    assert json.loads(json.dumps(doc))["version"] == c.SHORTLIST_VERSION
