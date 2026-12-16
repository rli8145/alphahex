import random
from collections import Counter

import pytest
from search_fixtures import set_dev_cards, trade_heavy_state, winning_road_state

from catan_bots import mcts_bot as m
from catan_bots.search import hidden
from catan_engine.actions import ActionType, Phase, action_key
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation, determinize
from catan_engine.rules import get_legal_actions


def base(**kwargs):
    return m.MCTSBot(use_value_network=False, weights=m.DEFAULT_WEIGHTS, **kwargs)


def test_redeal_matches_engine_and_retains_old_new_counts():
    state = trade_heavy_state()
    set_dev_cards(state, 1, DevCard.MONOPOLY, 1)
    state.dev_card_deck.remove(DevCard.KNIGHT)
    state.players[1].new_dev_cards[DevCard.KNIGHT] += 1
    obs = create_observation(state, 0)
    for seed in range(30):
        world = hidden.redeal(state, 0, random.Random(seed))
        expected = determinize(obs, random.Random(seed))
        assert world.dev_card_deck == expected.dev_card_deck
        assert create_observation(world, 1) == create_observation(expected, 1)
        assert create_observation(world, 0) == obs


def test_opposing_policy_cannot_see_private_vp_or_deck_order():
    state = trade_heavy_state()
    seen = []

    def policy(obs, actions):
        seen.append(obs)
        return [1.] * len(actions)

    player = base(root_policy=policy)
    choices = []
    for card in [DevCard.VICTORY_POINT, DevCard.KNIGHT]:
        world = state.clone()
        set_dev_cards(world, 1, card, 1)
        world.dev_card_deck.reverse()
        choices.append(action_key(hidden.opponent_move(player, world, random.Random(2))))
    assert len(seen) == 2 and seen[0] == seen[1]
    assert choices[0] == choices[1]


def test_observed_draw_splits_history_and_old_hand_is_preserved():
    state = trade_heavy_state()
    set_dev_cards(state, 1, DevCard.MONOPOLY, 1)
    buy = next(a for a in get_legal_actions(state) if a.type == ActionType.BUY_DEV_CARD)
    history = hidden.History()
    cards = set()
    rng = random.Random(9)
    for _ in range(100):
        world = hidden.redeal(state, 0, rng)
        after, _, _ = history.advance(world, buy, 0, rng)
        cards.add(world.dev_card_deck[0])
        assert after.players[1].dev_cards == world.players[1].dev_cards
        assert after.dev_card_deck == world.dev_card_deck[1:]
    assert len(history.next) == len(cards) > 1


@pytest.mark.parametrize("option", hidden.OPTIONS)
def test_same_work_and_no_rng_or_default_agent_change(option, monkeypatch):
    state = trade_heavy_state()
    set_dev_cards(state, 1, DevCard.KNIGHT, 1)
    obs, legal = create_observation(state, 0), get_legal_actions(state)
    rng = random.Random(81)
    original = rng.getstate()
    calls = Counter()
    worlds = []

    def policy(view, actions):
        calls["policy"] += 1
        return [1.] * len(actions)

    def leaf(view):
        calls["leaf"] += 1
        assert view["player_id"] == 0
        return .6

    agent = base(iterations=24, rollout_depth=1, root_policy=policy, leaf_value=leaf, leaf_weight=.5)
    player = hidden.variant(agent, option)
    iteration = player._iteration

    def track(tree, world, *args):
        worlds.append(world)
        return iteration(tree, world, *args)

    monkeypatch.setattr(player, "_iteration", track)
    action = player.choose_action(obs, legal, rng)
    info = player.last_decision_info()
    assert action in legal and rng.getstate() == original
    assert agent.last_decision_info() is None
    assert info["iterations"] == sum(c["visits"] for c in info["root_child_visits"]) == 24
    assert len({id(w) for w in worlds}) == (8 if option == "ensemble-v1" else 24)
    assert calls["policy"] >= 1 and calls["leaf"] >= 24
    assert player.choose_action(obs, legal, rng) == action


@pytest.mark.parametrize("option", hidden.OPTIONS)
def test_proven_win_and_expired_deadline(option):
    state, _ = winning_road_state()
    obs, legal = create_observation(state, 0), get_legal_actions(state)
    player = hidden.variant(base(), option)
    action = player.choose_action(obs, legal, random.Random(6))
    assert m._apply(state, action, random.Random(6)).winner == 0
    assert player.last_decision_info()["proven_win"]
    assert player.choose_action(obs, legal, random.Random(6), deadline=0) is legal[0]
    assert player.last_decision_info()["iterations"] == 0


def test_unversioned_option_rejected():
    with pytest.raises(ValueError, match="version"):
        hidden.variant(base(), "ismcts")
    with pytest.raises(ValueError, match="standard inference"):
        hidden.variant(base(first_visit_main=True), "ismcts-v1")


@pytest.mark.parametrize("option", hidden.OPTIONS)
def test_search_output_depends_only_on_observation(option, monkeypatch):
    pytest.importorskip("torch")
    from catan_eval.agents import _choose_sampled_search, create_agent
    from catan_ml import leaf

    left = trade_heavy_state()
    right = left.clone()
    set_dev_cards(left, 1, DevCard.VICTORY_POINT, 1)
    set_dev_cards(right, 1, DevCard.KNIGHT, 1)
    right.dev_card_deck.reverse()
    assert left.players[1].dev_cards != right.players[1].dev_cards
    assert left.dev_card_deck != right.dev_card_deck
    assert create_observation(left, 0) == create_observation(right, 0)

    def choose(state):
        def policy(obs, actions):
            assert "_state" not in obs and "state" not in obs
            return [1.] * len(actions)

        def value(obs):
            assert "_state" not in obs and "state" not in obs
            return .5

        def load(*args):
            return base(iterations=64, rollout_depth=2, root_policy=policy, leaf_value=value, leaf_weight=.5), {}

        monkeypatch.setattr(leaf, "load_search", load)
        agent = create_agent(f"tempered-blend:ckpt=test,hidden={option}", allow_local_checkpoints=True)
        bot = agent._search_bot
        obs = create_observation(state, 0)
        legal = get_legal_actions(state)
        for key in ("_state", "state"):
            with pytest.raises(ValueError, match="seat observation"):
                bot.choose_action({**obs, key: state}, legal, random.Random(5))
        private = dict(obs, _state=state)
        action = agent.choose_action(private, legal, random.Random(5))
        info = agent.last_decision_info()
        assert info["iterations"] == 64 and not info["determinize_fallback"]
        direct = _choose_sampled_search(bot.choose_action, private, legal, random.Random(5))
        assert direct == action
        assert bot.last_decision_info()["root_child_visits"] == info["root_child_visits"]
        return action, info["root_child_visits"]

    assert choose(left) == choose(right)


@pytest.mark.parametrize("option", hidden.OPTIONS)
def test_hidden_opponent_edges_remain_legal(option, monkeypatch):
    from catan_engine import rules

    monkeypatch.setattr(rules, "CHECK_FAST_PATH", True)
    state = trade_heavy_state()
    set_dev_cards(state, 1, DevCard.KNIGHT, 1)
    set_dev_cards(state, 1, DevCard.MONOPOLY, 1)
    obs, legal = create_observation(state, 0), get_legal_actions(state)
    player = hidden.variant(base(iterations=200), option)
    assert player.choose_action(obs, legal, random.Random(5)) in legal
    info = player.last_decision_info()
    assert info["iterations"] == 200 and not info["determinize_fallback"]
    assert info["max_depth"] > 1


def test_trusted_registry_binds_option_and_preserves_default(monkeypatch):
    pytest.importorskip("torch")
    from catan_eval.agents import create_agent
    from catan_ml import leaf

    monkeypatch.setattr(leaf, "load_search", lambda *args: (base(), {}))
    spec = "tempered-blend:ckpt=test,margin_ms=250"
    default = create_agent(spec, allow_local_checkpoints=True)
    assert type(default._search_bot) is m.MCTSBot
    identities = {default.describe()["model_digest"]}
    for option in hidden.OPTIONS:
        entry = spec + ",hidden=" + option
        with pytest.raises(ValueError):
            create_agent(entry)
        player = create_agent(entry, allow_local_checkpoints=True)
        identity = player.describe()
        assert identity["config"] == dict(default.config, hidden=option)
        assert create_agent(identity["spec"], allow_local_checkpoints=True).describe() == identity
        identities.add(identity["model_digest"])
    assert len(identities) == 3
    with pytest.raises(ValueError, match="version"):
        create_agent(spec + ",hidden=ismcts", allow_local_checkpoints=True)
    with pytest.raises(ValueError):
        create_agent("cycle-blend:ckpt=test,hidden=ismcts-v1", allow_local_checkpoints=True)


def test_dice_are_resolved_per_visit():
    state = trade_heavy_state()
    state.phase = Phase.ROLL
    history = hidden.History()
    rng = random.Random(23)
    for _ in range(100):
        history.advance(state, get_legal_actions(state)[0], 0, rng)
    assert len(history.next) >= 8
