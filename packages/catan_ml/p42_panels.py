"""P4.2 gates using P4.1 workers, safety checks and replay audits."""

from statistics import mean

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


def _sample(book, folder, plan, stage, config, binding, total, *, verify, previous=None):
    """Dispatch missing waves within one fixed panel or one qualifier group."""
    start, count = config["block"]
    block = list(range(start, start + count))
    context = dict(sha=plan["sha"], stage=stage, **{stage: config})
    schedule = dict(version=panel.VERSION, seeds=block, previous_sha256=binding)
    if not verify and not folder.exists():
        folder.mkdir()
    if not verify and not entries(folder):
        publish(folder / "schedule.json", schedule)
    exact(folder / "schedule.json", schedule)
    missing = panel.inventory(folder, block)
    check(not missing or not verify, "incomplete sealed sample")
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
    return panel.sample(folder, block, context, binding, total, verify=True)


def _paired(pairs):
    paired = arena._paired_analysis(pairs)
    check(paired["complete_pairs"] == len(pairs) and not paired["excluded_pairs"], "incomplete panel")
    return paired


def _qualifier(book, folder, plan, config, binding, *, verify):
    """Rebuild each look from its journals before allowing the next group."""
    if not verify and not folder.exists():
        folder.mkdir()
    names = entries(folder) - {"receipt.json"}
    check(names == {str(n) for n in c.LOOKS[:len(names)]}, "unexpected qualifier group or gap")
    block = list(seeds(plan, "qualifier"))
    check(len(block) == c.LOOKS[-1], "wrong qualifier size")
    total = panel.Safety()
    pairs, scores, looks = [], [], []
    previous = binding
    for count in c.LOOKS:
        group = folder / str(count)
        receipt = group / "receipt.json"
        sealed = receipt.is_file()
        check(sealed or (not verify and len(names) <= len(looks) + 1), "missing sealed group")
        part = dict(config, block=[block[len(pairs)], count - len(pairs)])
        batch, record = _sample(book, group, plan, "qualifier", part, previous, total, verify=sealed)
        pairs.extend(batch)
        scores.extend(record["pair_scores"])
        check(len(scores) == len(pairs) == count, "incomplete qualifier look")
        score = mean(scores)
        decision = ledger.look_decision(count, score)
        (exact if sealed else publish)(receipt, record)
        previous = ledger.pin(record)
        looks.append(c.Look(pairs=count, score=score, decision=decision, group_sha256=previous))
        if decision != "continue":
            check(len(names) <= len(looks), "dispatch past stopping look")
            return c.Qualifier(version=c.QUALIFIER_VERSION, previous_sha256=binding, settings=config,
                               looks=looks, paired=_paired(pairs), safety=total.report())


def run_panel(book, root, plan, candidate, stage, previous, *, verify=False):
    config = settings(plan, candidate, stage)
    binding = ledger.pin([plan, candidate, stage, config, previous])
    folder = (ledger.reserve(book, plan, config, previous, verify=verify)
              if stage == "confirmation" else root / stage)
    receipt = folder / "receipt.json"
    sealed = receipt.is_file()
    check(not verify or sealed, "missing sealed panel")
    with panel.pause_on_unsafe(book, stage):
        if stage == "qualifier" and plan["cycle"] >= c.AMENDMENT_START:
            result = _qualifier(book, folder, plan, config, binding, verify=sealed)
        else:
            pairs, record = _sample(book, folder, plan, stage, config, binding, panel.Safety(),
                                    verify=sealed, previous=previous)
            result = dict(**record, paired=_paired(pairs), settings=config)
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
    qualified = ledger.qualified(plan, qualifier)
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
