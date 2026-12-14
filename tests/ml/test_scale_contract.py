import json

from catan_ml import scale_contract as c


def check(record, schema, version):
    assert record.keys() == schema.__required_keys__
    assert json.loads(json.dumps(record)) == record
    assert record["version"] == version == 1


def test_cycle_plan():
    teacher = c.Teacher(spec="heuristic", manifest_sha256=None, full=24, cheap=1, depth=1, breadth=4)
    plan = c.CyclePlan(version=1, cycle=2, teacher=teacher, sha="abc", started_ns=1,
                       blocks={"train": [1000000, 192]}, replay_cycles=[2], gen_workers=8,
                       panel_workers=6, incumbent="mcts")
    check(plan, c.CyclePlan, c.PLAN_VERSION)


def test_lineage():
    promotion = c.Promotion(cycle=2, spec="cycle-prior:ckpt=cycle2/manifest.json",
                            manifest_sha256="a"*64, confirmation_sha256="b"*64)
    check(c.Lineage(version=1, promotions=[promotion]), c.Lineage, c.LINEAGE_VERSION)


def test_report():
    report = c.ScaleReport(version=1, plan={}, fit={}, manifest_sha256="a"*64,
                           candidate="cycle-prior", screens=[], qualifier=None, tracking=[],
                           confirmation=None, decision="retain", reasons=["unsupported"],
                           lineage={"version": 1, "promotions": []}, consecutive_retains=1,
                           final=None, accepted=False, wall_seconds=42.)
    check(report, c.ScaleReport, c.REPORT_VERSION)


def test_heldout_reservation():
    record = c.Reservation(version=1, stage="confirmation", cycle=4, first=20992, count=123,
                           experiment_sha256="f"*64)
    check(record, c.Reservation, c.RESERVATION_VERSION)


def test_phase2_plan():
    teacher = c.PhaseTeacher(spec="heuristic", manifest_sha256=None, full=24, cheap=1, depth=6, breadth=6,
                             cheap_depth=1, cheap_breadth=4)
    assert teacher.keys() == c.PhaseTeacher.__required_keys__
    plan = c.CyclePlan(version=2, cycle=4, teacher=teacher, sha="a", started_ns=1, incumbent="mcts",
                       blocks={}, replay_cycles=[4], gen_workers=10, panel_workers=6)
    assert json.loads(json.dumps(plan))["version"] == c.PHASE2_PLAN_VERSION != c.PLAN_VERSION


def test_phase2_report():
    report = c.ScaleReport(version=2, plan={}, fit={}, manifest_sha256="a"*64,
                           candidate="tempered-prior", screens=[], qualifier=None, tracking=[],
                           confirmation=None, decision="retain", reasons=["strength"],
                           lineage={"version": 1, "promotions": []}, consecutive_retains=3,
                           final=None, accepted=False, wall_seconds=1.)
    assert report.keys() == c.ScaleReport.__required_keys__
    assert json.loads(json.dumps(report))["version"] == c.PHASE2_REPORT_VERSION != c.REPORT_VERSION


def test_ledger_genesis():
    record = c.LedgerGenesis(version=1, first=20992, final=24000, pairs=123)
    check(record, c.LedgerGenesis, c.GENESIS_VERSION)


def test_champion_plan():
    plan = c.ChampionPlan(version=3, cycle=7, sha="abc", started_ns=1, teacher={}, incumbent="blend",
                          blocks={}, replay_cycles=[7], gen_workers=10, panel_workers=6, seed_version=2)
    assert plan.keys() == c.ChampionPlan.__required_keys__
    assert json.loads(json.dumps(plan))["version"] == c.PHASE3_PLAN_VERSION


def test_champion_report():
    assert c.ChampionReport.__required_keys__ == c.ScaleReport.__required_keys__ | {"time_scaling"}
    assert c.PHASE3_REPORT_VERSION == 3


def test_series_header():
    header = c.SeriesGenesis(version=2, first=21115, final=24123, pairs=123, previous_sha256="a"*64)
    assert header.keys() == c.SeriesGenesis.__required_keys__
    assert json.loads(json.dumps(header))["version"] == c.PHASE3_GENESIS_VERSION


def test_teacher_report():
    report = c.TeacherReport(version=1, revision="a", champion="s", manifest_sha256="a"*64,
                             corpora={}, comparisons={}, selected="32x6")
    check(report, c.TeacherReport, c.TEACHER_REPORT_VERSION)
