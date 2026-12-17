"""Fixed-sample P4.2 gates using P4.1 workers, safety checks and replay audits."""

from catan_bots.search import p41_screen as panel
from catan_bots.search.p41_ledger import check, entries, exact, publish
from catan_eval import arena

from . import p42_contract as c, p42_ledger as ledger
from ._validation import load_json
from .scale import resolve
from .scale_data import seeds


def settings(plan, candidate, stage):
    deadline, margin = c.TIMING[stage]
    specs, agents = [], []
    for model in (candidate, plan["teacher"]):
        spec = f"{model['spec']},margin_ms={margin}"
        agent = resolve(spec, {spec: model["manifest_sha256"]})
        config = agent["config"]
        check(agent["name"] == "tempered-blend" and config["hidden"] == c.HIDDEN
              and config["margin_version"] == 1 and config["margin_ms"] == margin
              and config["uniform_mix"] == .25 and config["leaf_weight"] == .5, "invalid panel agent")
        specs.append(spec)
        agents.append(agent)

    def parameters(agent):
        config = dict(agent["config"])
        del config["manifest"]
        for head in ("policy", "value"):
            config[head] = {k: v for k, v in config[head].items() if k != "weights"}
        return config

    check(parameters(agents[0]) == parameters(agents[1]), "asymmetric search configuration")
    return dict(block=plan["blocks"][stage], deadline_s=deadline, margin_ms=margin, specs=specs, agents=agents)


def check_wave(folder, done):
    """Read only safety telemetry between waves. Never compute partial scores."""
    safety = panel.Safety()
    failed = late = False
    for seed in done:
        games = load_json((folder / f"{seed}.json").read_bytes())
        safety.add(games)
        failed |= len(games) != 2 or any(
            g["truncated"] is not False or g["stop_reason"] != "finished" or g["failure"]
            or g["recorder_failure"] or not g["decisions"] for g in games)
        late |= any(d["late_proven_win"] is not False for g in games for d in g["decisions"])
    if any(safety.fallback.values()):
        raise panel.Unsafe("deadline substitution", safety.report())
    if failed:
        raise panel.Unsafe("cap or failed game", safety.report())
    if late:
        raise panel.Unsafe("late proven win", safety.report())


def run_panel(book, root, plan, candidate, stage, previous, *, verify=False):
    config = settings(plan, candidate, stage)
    block = list(seeds(plan, stage))
    binding = ledger.pin([plan, candidate, stage, config, previous])
    context = dict(sha=plan["sha"], stage=stage, **{stage: config})
    schedule = dict(version=panel.VERSION, seeds=block, previous_sha256=binding)
    if stage == "confirmation":
        folder = ledger.reserve(book, plan, config, previous, verify=verify)
    else:
        folder = root / stage
        if not folder.exists() and not verify:
            folder.mkdir()
    receipt = folder / "receipt.json"
    sealed = receipt.is_file()
    check(not verify or sealed, "missing sealed panel")
    if not entries(folder) and not verify:
        publish(folder / "schedule.json", schedule)
    exact(folder / "schedule.json", schedule)
    missing = panel.inventory(folder, block)
    check(not missing or not sealed, "incomplete sealed sample")
    with panel.pause_on_unsafe(book, stage):
        if missing:
            check_wave(folder, [s for s in block if s not in missing])
            for i in range(0, len(missing), panel.WORKERS):
                wave = missing[i:i + panel.WORKERS]
                ledger.check_header(book)
                exact(book / "plans" / f"{plan['cycle']}.json", plan)
                if stage == "confirmation":
                    ledger.reserve(book, plan, config, previous, verify=True)
                panel.dispatch(folder, wave, context)
                check_wave(folder, wave)
                print(stage, len(block) - len(missing) + i + len(wave), "/", len(block), flush=True)
        pairs, record = panel.sample(folder, block, context, binding, panel.Safety(), verify=True)
    paired = arena._paired_analysis(pairs)
    check(paired["complete_pairs"] == len(block) and not paired["excluded_pairs"], "incomplete panel")
    result = dict(**record, paired=paired, settings=config)
    (exact if sealed else publish)(receipt, result)
    return result


def evaluate(book, root, plan, fit_sha, candidate, prior_streak, *, verify=False, through=None):
    """Recompute decisions from full audited samples, including when reading history."""
    first = plan["blocks"]["confirmation"][0]
    claim = book / "claims" / f"{first}.json"
    # A later qualifier can use the same proposed first seed after a miss.
    claimed = claim.exists() and load_json(claim.read_bytes())["cycle"] == plan["cycle"]
    deployed = (root / "deployment").exists()
    qualifier = run_panel(book, root, plan, candidate, "qualifier", fit_sha,
                          verify=verify or claimed or deployed)
    qualified = qualifier["paired"]["score"] > .525
    check(qualified or not claimed, "claim after qualifier miss")
    if through == "qualifier" and qualified:
        return qualifier
    confirmation = deployment = None
    if qualified:
        confirmation = run_panel(book, root, plan, candidate, "confirmation", ledger.pin(qualifier),
                                 verify=verify or deployed)
    promote = qualified and confirmation["paired"]["score_ci95"][0] > .525
    check(promote or not deployed, "deployment without promotion")
    if through == "confirmation" and promote:
        return confirmation
    if promote:
        deployment = run_panel(book, root, plan, candidate, "deployment", ledger.pin(confirmation), verify=verify)
    incumbent = {k: plan["teacher"][k] for k in ("spec", "manifest_sha256")}
    return c.Summary(version=c.VERSION, cycle=plan["cycle"], plan_sha256=ledger.pin(plan),
                     fit_sha256=fit_sha, candidate=candidate, qualifier=ledger.pin(qualifier),
                     confirmation=ledger.pin(confirmation) if confirmation else None,
                     deployment=ledger.pin(deployment) if deployment else None,
                     decision="promote" if promote else "retain", champion=candidate if promote else incumbent,
                     consecutive_retains=0 if promote else prior_streak + 1,
                     red_flag=bool(deployment and deployment["paired"]["score"] < .5))
