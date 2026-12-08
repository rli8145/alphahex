import json
from pathlib import Path

from catan_ml.policy_report import render_report

_DOCS = Path(__file__).resolve().parents[2] / "docs" / "ml"


def test_committed_report_is_generated_from_the_committed_summary():
    summary = _DOCS / "T4.4-action-scorer.summary.json"
    report = _DOCS / "T4.4-action-scorer.md"
    expected = render_report(json.loads(summary.read_text(encoding="utf-8")), summary_name=summary.name)
    assert report.read_text(encoding="utf-8") == expected, (
        "run `python -m catan_ml.policy_report docs/ml/T4.4-action-scorer.summary.json "
        "docs/ml/T4.4-action-scorer.md`"
    )
