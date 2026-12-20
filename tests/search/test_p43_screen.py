"""P4.3 runner tests use dev seeds only. Never dispatch a reserved game."""

import errno
import sys
from types import SimpleNamespace

import pytest

from catan_bots.search import p43_screen as gate
from catan_engine import replay as engine_replay
from catan_engine.chance import derive_seed
from catan_engine.state import GameConfig
from catan_ml._validation import load_json
from catan_ml.self_play import encode


@pytest.mark.parametrize("scores,decision", [
    ([1] * 12, "H1"), ([0] * 7, "H0"), ([1, 0] * 60, "inconclusive"),
])
def test_stopping_sequences(scores, decision):
    e = gate.Evidence()
    for score in scores:
        assert e.decision() == "continue"
        e = e.advance(score)
    assert e.decision() == decision
    with pytest.raises(ValueError):
        e.advance(.5)
    assert gate.Evidence(120, 20, 20).decision() == "H1"
    assert gate.Evidence(120, 19, 20).decision() == "H0"


class Bot:
    def __init__(self, spec, calls):
        self.spec, self.calls = spec, calls
        self.calls.append("create " + spec)

    def describe(self):
        return {"name": self.spec}

    def warm(self):
        self.calls.append("warm")

    def close(self):
        self.calls.append("close " + self.spec)


def seat_record(seed, seat):
    return dict(seed=seed, a_seat=seat, starting_seat=0, config=GameConfig(target_vp=15, starting_player=0).to_dict(),
                replay_path=f"replays/{seed}-a{seat}.json", replay_save_error=None, winner=seat, turn_count=4,
                truncated=False, stop_reason="finished", failure=None, recorder_failure=None,
                decisions=[dict(phase="MAIN", seat=i, latency_s=.25, deadline_fallback=False,
                                late_proven_win=False, telemetry_error=None,
                                gc=dict(version=1, count=0, seconds=0., events=[])) for i in (seat, 1-seat)])


def archive(game):
    initial = dict(rng_seed=derive_seed(game["seed"], "board"), config=game["config"])
    events = []
    for d in game["decisions"]:
        info = dict(phase="MAIN", mode="deadline", iterations=2, legal_actions=3,
                    proven_win=False, determinize_fallback=False)
        if d["seat"] == game["a_seat"]:
            info.update(workers_returned=6, worker_iterations=[2] * 6, iterations=12, parallel_fallback=False)
        events.append(dict(actor=d["seat"], telemetry=dict(version=1, phase="MAIN", latency_ms=250.,
                                                         fallback=False, agent=info)))
    return dict(header=dict(initial_state=initial), events=events)


@pytest.fixture
def dev_gate(tmp_path, monkeypatch):
    def panel(start, count, seconds):
        return dict(seeds=list(range(start, start + count)), deadline_s=seconds, specs=["A", "B"],
                    agents=[{"name": "A"}, {"name": "B"}])

    root = tmp_path / "gate"
    plan = dict(sha="clean", suite="dev", seat_order=[0, 1], screen=panel(10000, 120, 5),
                deploy=panel(10120, 4, 15), max_turns=300, max_actions=60000)
    fixture = SimpleNamespace(root=root, plan=plan, calls=[], edit=lambda *args: None)
    monkeypatch.setattr(gate, "_engine_git_info", lambda: ("clean", False))
    return fixture


@pytest.fixture
def gate_run(dev_gate, monkeypatch):
    fixture = dev_gate

    def play(folder, seed, seat, bots, current, stage):
        assert seed in gate.arena.SUITES["dev"]
        fixture.calls.append((seed, seat))
        game = seat_record(seed, seat)
        replay = archive(game)
        fixture.edit(game, replay)
        (folder / "replays").mkdir(exist_ok=True)
        (folder / game["replay_path"]).write_bytes(encode(replay))
        return game

    monkeypatch.setattr(gate.agents, "create_agent", lambda spec, **kw: Bot(spec, fixture.calls))
    monkeypatch.setattr(gate, "play_seat", play)
    monkeypatch.setattr(gate.cycle_arena, "_audit", lambda *args: True)
    gate.run(fixture.root, fixture.plan, "plan")
    return fixture


@pytest.fixture
def live_gate(dev_gate, monkeypatch):
    case = dev_gate
    case.plan["max_actions"] = 12
    case.plan["screen"]["seeds"] = [10000, 10001]
    assert set(case.plan["screen"]["seeds"]) <= set(gate.arena.SUITES["dev"])

    class LiveBot(Bot):
        def choose_action(self, observation, legal_actions, rng, *, deadline):
            phase = observation["phase"]
            search = len(legal_actions) > 1 and phase not in ("DISCARD", "ROLL", "STEAL")
            self.info = dict(phase=phase, mode="deadline", legal_actions=len(legal_actions),
                             iterations=2 if search else 0, determinize_fallback=False,
                             proven_win=False, stopped_by_deadline=False)
            if search and self.spec == "A":
                self.info.update(workers_returned=6, worker_iterations=[2] * 6, iterations=12,
                                 parallel_fallback=False, workers_restarted=[])
            case.edit(self.spec, self.info)
            return legal_actions[0]

        def last_decision_info(self):
            return self.info

    monkeypatch.setattr(gate.agents, "create_agent", lambda spec, **kw: LiveBot(spec, case.calls))
    monkeypatch.setattr(engine_replay, "_engine_git_info", lambda: ("clean", False))
    gate.run(case.root, case.plan, "plan")
    return case


def test_live_pair_windows_telemetry_replays_and_gc(live_gate, monkeypatch):
    root, plan = live_gate.root, live_gate.plan
    probes = []

    def checkout():
        probes.append(True)
        return "clean", False

    monkeypatch.setattr(gate, "_engine_git_info", checkout)
    live_gate.edit = lambda *_: (root / "STOP").touch()
    assert gate.run(root, plan, "screen") is None
    assert len(probes) == 2  # entry and pre-pair, never between seats
    safety = gate.Safety()
    pair = gate.read_pair(root / "screen", 10000, plan, "screen", safety)
    assert gate.gc_trace.summarize(pair)["decisions"] == 24
    assert safety.returned[6] > 0 and all(safety.times.values())
    for game in pair:
        replay = load_json((root / "screen" / game["replay_path"]).read_bytes())
        assert all(e["telemetry"]["fallback"] is False for e in replay["events"])
        assert all(d["deadline_fallback"] is False for d in game["decisions"])


@pytest.mark.parametrize("fault", ["zero", "fallback", "crash"])
def test_live_fault_stops_before_saving_seat(live_gate, fault):
    def edit(role, info):
        if role == "B" and info["phase"] == "SETUP_SETTLEMENT":
            if fault == "crash":
                raise OSError("agent fault")
            if fault == "zero":
                info["iterations"] = 0
            else:
                info["determinize_fallback"] = True

    live_gate.edit = edit
    with pytest.raises(gate.Unsafe, match={"zero": "zero search", "fallback": "determinize",
                                          "crash": "agent crash"}[fault]):
        gate.run(live_gate.root, live_gate.plan, "screen")
    assert (live_gate.root / "pause.json").is_file()
    assert not (live_gate.root / "screen/replays").exists()


@pytest.mark.parametrize("checkout", [("clean", True), (None, None), ("clean", None), ("other", False)])
def test_live_recorder_checkout_failure_leaves_orphans(live_gate, monkeypatch, checkout):
    probes = iter([("clean", False), checkout])
    monkeypatch.setattr(engine_replay, "_engine_git_info", lambda: next(probes))
    root, plan = live_gate.root, live_gate.plan
    with pytest.raises(gate.CheckoutError):
        gate.run(root, plan, "screen")
    assert not (root / "pause.json").exists()
    assert not (root / "screen/10000.json").exists()
    assert len(list((root / "screen/replays").glob("*.json"))) == 2
    with pytest.raises(ValueError, match="orphan"):
        gate.run(root, plan, "screen")


@pytest.mark.parametrize("target", ["save_replay", "publish"])
def test_disk_full_is_operational(live_gate, monkeypatch, target):
    def fail(*args):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(gate, target, fail)
    with pytest.raises(OSError, match="disk full"):
        gate.run(live_gate.root, live_gate.plan, "screen")
    assert not (live_gate.root / "pause.json").exists()
    assert not (live_gate.root / "screen/10000.json").exists()


def test_low_disk_stops_before_a_pair_without_pausing(live_gate, monkeypatch):
    usage = gate.shutil.disk_usage(live_gate.root)
    monkeypatch.setattr(gate.shutil, "disk_usage", lambda _: usage._replace(free=gate.MIN_FREE_BYTES - 1))
    with pytest.raises(ValueError, match="2 GiB free"):
        gate.run(live_gate.root, live_gate.plan, "screen")
    assert not (live_gate.root / "pause.json").exists()
    assert not (live_gate.root / "screen/replays").exists()


@pytest.mark.parametrize("fault", ["missing", "dirty"])
def test_archived_replay_failure_still_pauses(live_gate, fault):
    root, plan = live_gate.root, live_gate.plan
    live_gate.edit = lambda *_: (root / "STOP").touch()
    gate.run(root, plan, "screen")
    path = root / "screen/replays/10000-a0.json"
    if fault == "missing":
        path.unlink()
    else:
        replay = load_json(path.read_bytes())
        replay["header"]["engine_git_dirty"] = True
        path.write_bytes(encode(replay))
    with pytest.raises(gate.Unsafe):
        gate.run(root, plan, "screen")
    assert (root / "pause.json").is_file()


@pytest.mark.parametrize("fault", [
    "runner", "parallel_A", "parallel_B", "determinize_A", "determinize_B", "partial", "zero",
    "null", "short", "absent", "no_pool_fields", "no_returned", "zero_main_A", "zero_main_B",
    "telemetry_error", "missing_A", "missing_B", "crash", "warm", "timeout", "audit", "gc",
    "deadline", "late", "replay_substitution", "replay_mismatch",
])
def test_pause_before_score_and_no_more_dispatch(gate_run, fault, monkeypatch, capsys):
    case = gate_run

    def edit(game, replay):
        if game["a_seat"] == 0:
            return
        d = game["decisions"][0]
        t = replay["events"][int(fault.endswith("_B"))]["telemetry"]
        info = t["agent"]
        if fault == "runner":
            d["deadline_fallback"] = True
        elif fault.startswith("parallel"):
            info["parallel_fallback"] = True
        elif fault.startswith("determinize"):
            info["determinize_fallback"] = True
        elif fault == "partial":
            info["workers_returned"] = 5
        elif fault in ("zero", "null"):
            info["worker_iterations"][2] = 0 if fault == "zero" else None
        elif fault == "short":
            info["worker_iterations"].pop()
        elif fault in ("absent", "no_pool_fields"):
            del info["worker_iterations"]
            if fault == "no_pool_fields":
                del info["workers_returned"]
        elif fault == "no_returned":
            del info["workers_returned"]
        elif fault.startswith("zero_main"):
            info["iterations"] = 0
        elif fault == "telemetry_error":
            d["telemetry_error"] = "private detail"
        elif fault.startswith("missing"):
            t["agent"] = None
        elif fault == "crash":
            game["failure"] = {"kind": "agent_crash"}
        elif fault == "gc":
            del d["gc"]
        elif fault in ("deadline", "late"):
            d["latency_s"] = 5 if fault == "deadline" else 6
            t["latency_ms"] = 1000 * d["latency_s"]
        elif fault == "replay_substitution":
            t["fallback"] = True
        elif fault == "replay_mismatch":
            t["latency_ms"] = 0

    case.edit = edit
    if fault in ("warm", "timeout"):
        def fail(bot):
            raise (TimeoutError if fault == "timeout" else RuntimeError)("private detail")
        monkeypatch.setattr(Bot, "warm", fail)
    if fault == "audit":
        monkeypatch.setattr(gate.cycle_arena, "_audit", lambda *args: False)
    monkeypatch.setattr(gate.arena, "_game_score", lambda *args: pytest.fail("scored unsafe pair"))
    with pytest.raises(gate.Unsafe):
        gate.run(case.root, case.plan, "screen")
    assert case.calls[-2:] == ["close B", "close A"]
    assert case.calls[:2] == ["create A", "create B"]
    if fault in ("warm", "timeout"):
        assert len(case.calls) == 4
    else:
        assert case.calls[2:4] == ["warm", (10000, 0)]
    assert (10001, 0) not in case.calls
    pause = (case.root / "pause.json").read_bytes()
    assert load_json(pause)["stage"] == "screen" and load_json(pause)["version"] == gate.VERSION == 2
    with pytest.raises(ValueError, match="paused"):
        gate.run(case.root, case.plan, "screen")
    captured = capsys.readouterr()
    assert not captured.out and "private detail" not in captured.err
    assert not (case.root / "screen/receipt.json").exists()


def test_shortcuts_and_non_main_pool_audit(monkeypatch):
    for phase in ("DISCARD", "ROLL", "STEAL"):
        assert gate.inspect_decision("A", phase, None, None) is None
    monkeypatch.setattr(gate, "get_legal_actions", lambda state: [1])
    assert gate.inspect_decision("B", "MAIN", None, lambda: (None, None)) is None
    monkeypatch.setattr(gate, "get_legal_actions", lambda state: [1, 2])
    monkeypatch.setattr(gate, "_immediate_winning_actions", lambda *args: [1])
    assert gate.inspect_decision("A", "MAIN", None, lambda: (None, None)) is None
    info = dict(phase="MOVE_ROBBER", mode="deadline", iterations=1, determinize_fallback=False)
    with pytest.raises(gate.Unsafe, match="workers_returned"):
        gate.inspect_decision("A", "MOVE_ROBBER", info, None)


def test_v2_partial_pool_is_allowed_but_unsearched_pool_pauses():
    def info(counts, returned, iterations):
        return dict(phase="SETUP_ROAD", mode="deadline", determinize_fallback=False, parallel_fallback=False,
                    workers_returned=returned, worker_iterations=counts, iterations=iterations)

    # One late worker: five searched roots still make a real, weaker search.
    assert gate.inspect_decision("A", "SETUP_ROAD", info([3, None, 3, 3, 3, 3], 5, 15), None) == 15
    for counts, returned, iterations in [
        ([0, 4, 4, 4, 4, 4], 6, 20),           # a static-only root could steer the choice
        ([0, None, None, None, None, 10], 2, 10),
        ([None] * 6, 0, 0),                    # no searched root
        ([0] * 6, 6, 0),                       # only static previews
        ([3, None, 3, 3, 3, 3], 6, 15),        # count disagrees with non-null entries
        ([3, None, 3, 3, 3, 3], 5, 18),        # entries do not sum to iterations
        ([3, 3, 3, 3, 3], 5, 15),              # wrong length
    ]:
        with pytest.raises(gate.Unsafe):
            gate.inspect_decision("A", "SETUP_ROAD", info(counts, returned, iterations), None)


def test_v2_receipt_reports_partial_pools():
    safety = gate.Safety()
    safety.times = {"A": [1.], "B": [1.]}
    safety.returned.update({6: 98, 5: 2})
    safety.restarts = 1
    report = safety.report()["workers_returned"]
    assert report["histogram"] == {"5": 2, "6": 98}
    assert report["partial"] == 2 and report["partial_share"] == .02 and report["restarts"] == 1


def test_blind_resume_bootstrap_and_bound_deployment(gate_run, capsys):
    case = gate_run
    root, plan = case.root, case.plan

    def stop(game, replay):
        if game["a_seat"] == 1:
            (root / "STOP").touch()

    case.edit = stop
    assert gate.run(root, plan, "screen") is None
    assert not (root / "screen/receipt.json").exists()
    assert capsys.readouterr().out == "screen 1 / 120\n"
    (root / "STOP").unlink()
    case.edit = lambda *args: None
    screen = gate.run(root, plan, "screen")
    assert screen["decision"] == "H1" and screen["stopping_pair"] == screen["sweeps"] == 12
    assert screen["safety"]["agents"]["A"]["median_main_iterations"] == 12
    assert screen["safety"]["agents"]["B"]["median_main_iterations"] == 2
    assert screen["safety"]["workers_returned"]["histogram"] == {"6": 24}
    assert case.calls.count((10000, 0)) == 1 and (10012, 0) not in case.calls
    assert capsys.readouterr().out.splitlines() == [f"screen {n} / 120" for n in range(2, 13)]
    case.edit = lambda game, replay: game.update(winner=1 - game["a_seat"])
    deploy = gate.run(root, plan, "deploy")
    assert deploy["screen_sha256"] == gate.digest((root / "screen/receipt.json").read_bytes())
    assert deploy["red_flag"] and deploy["paired"]["score_ci95"] == [0, 0]
    assert deploy["paired"]["bootstrap_replicates"] == screen["paired"]["bootstrap_replicates"] == 2000
    assert capsys.readouterr().out.splitlines() == [f"deploy {n} / 4" for n in range(1, 5)]
    case.calls.clear()
    assert gate.run(root, plan, "verify") == deploy
    assert not case.calls
    (root / "screen/receipt.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="receipt"):
        gate.run(root, plan, "deploy")


def test_cap_scored_separately_and_half_passes(gate_run):
    def cap(game, replay):
        game.update(winner=None, truncated=True, stop_reason="turn_cap", turn_count=301)

    case = gate_run
    gate.run(case.root, case.plan, "screen")
    case.edit = cap
    receipt = gate.run(case.root, case.plan, "deploy")
    assert receipt["paired"]["score"] == .5 and not receipt["red_flag"]
    assert receipt["caps"] == 8 and receipt["finished_only_score"] is None


def test_no_deployment_without_verified_h1(gate_run):
    case = gate_run
    with pytest.raises(ValueError, match="terminal receipt"):
        gate.run(case.root, case.plan, "deploy")
    assert not case.calls
    case.edit = lambda game, replay: game.update(winner=1 - game["a_seat"])
    assert gate.run(case.root, case.plan, "screen")["decision"] == "H0"
    with pytest.raises(ValueError, match="H1"):
        gate.run(case.root, case.plan, "deploy")
    assert not (case.root / "deployment-claim.json").exists()


@pytest.mark.parametrize("path", ["claim.json", "plan.json", "screen/schedule.json", "deploy/schedule.json"])
def test_resume_requires_exact_bytes(gate_run, path):
    case = gate_run
    file = case.root / path
    file.write_bytes(file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        gate.run(case.root, case.plan, "screen")
    assert not case.calls


def test_orphan_unread_and_dirty_checkout_refused(gate_run, monkeypatch):
    case = gate_run
    folder = case.root / "screen/replays"
    folder.mkdir()
    (folder / "10000-a0.json").write_bytes(b"unread")
    with pytest.raises(ValueError, match="orphan"):
        gate.run(case.root, case.plan, "screen")
    monkeypatch.setattr(gate, "_engine_git_info", lambda: ("clean", True))
    with pytest.raises(ValueError, match="checkout"):
        gate.run(case.root, case.plan, "screen")
    assert not case.calls


@pytest.mark.parametrize("checkout", [None, (None, None), ("clean", None), ("clean", True)])
def test_pre_pair_checkout_stop_is_resumable(gate_run, monkeypatch, checkout):
    case = gate_run
    with monkeypatch.context() as patch:
        probes = iter([("clean", False), checkout])
        patch.setattr(gate, "_engine_git_info", lambda: next(probes))
        with pytest.raises(ValueError, match="checkout"):
            gate.run(case.root, case.plan, "screen")
    assert not case.calls and not (case.root / "pause.json").exists()
    case.edit = lambda *_: (case.root / "STOP").touch()
    gate.run(case.root, case.plan, "screen")
    assert (case.root / "screen/10000.json").is_file()


def test_cli_restarts_before_play_with_native_thread_limits(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["p43_screen.py", "verify", "--ckpt", "test path"])
    for name in gate.THREAD_ENV:
        monkeypatch.setenv(name, "12")

    def launch(command, *, env):
        assert command == [sys.executable, "-m", gate.__name__, *sys.argv[1:]]
        assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == "1"
        return 3

    monkeypatch.setattr(gate.subprocess, "call", launch)
    monkeypatch.setattr(gate, "cpu", lambda: pytest.fail("unlimited process continued"))
    with pytest.raises(SystemExit) as exit_info:
        gate.main()
    assert exit_info.value.code == 3


def test_host_and_measured_threads_pinned_on_resume(dev_gate, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 1)
    pool = dict(user_api="blas", internal_api="openblas", num_threads=1)
    monkeypatch.setitem(sys.modules, "threadpoolctl", SimpleNamespace(threadpool_info=lambda: [pool]))
    manifest = dev_gate.root.parent / "manifest.json"
    manifest.write_bytes(b"{}")
    monkeypatch.setattr(gate, "PIN", gate.digest(b"{}"))
    monkeypatch.setattr(gate, "settings", lambda *args: dev_gate.plan["screen"])
    plan = gate.make_plan(manifest)
    assert plan["cpu_count"] == gate.os.cpu_count() and isinstance(plan["processor"], str)
    assert plan["torch_threads"] == plan["torch_interop_threads"] == 1
    assert plan["blas_threads"] == [dict(api="openblas", threads=1)]
    gate.run(dev_gate.root, plan, "plan")
    for changed in (dict(cpu_count=999), dict(processor="another CPU"), dict(blas_threads=None)):
        with pytest.raises(ValueError, match="plan.json"):
            gate.run(dev_gate.root, dict(plan, **changed), "screen")
        assert not (dev_gate.root / "pause.json").exists()
    pool["num_threads"] = 12
    with pytest.raises(ValueError, match="BLAS"):
        gate.make_plan(manifest)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 6)
    with pytest.raises(ValueError, match="Torch"):
        gate.make_plan(manifest)


def test_protocol_manifest_and_config_pins(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(gate, "_engine_git_info", lambda: ("clean", False))
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest"):
        gate.make_plan(manifest)
    monkeypatch.setattr(gate, "PIN", gate.digest(b"{}"))
    with monkeypatch.context() as patch:
        patch.setattr(gate, "PROTOCOL", "wrong")
        with pytest.raises(ValueError, match="protocol"):
            gate.make_plan(manifest)

    def create(spec, **kwargs):
        cfg = dict(hidden="ismcts-v1", margin_ms=500, margin_version=1, manifest={})
        if "workers=" in spec:
            cfg.update(workers=6, parallel_version=2, extra=True)
        fields = dict(name="tempered-blend", registry_version=gate.agents.AGENT_REGISTRY_VERSION, config=cfg)
        identity = dict(fields, spec=str(gate.agents.parse_spec(spec)), model_digest=gate.agents._digest(fields))
        return SimpleNamespace(describe=lambda: identity, close=lambda: None)

    monkeypatch.setattr(gate.agents, "create_agent", create)
    with pytest.raises(ValueError, match="asymmetric"):
        gate.make_plan(manifest)
