"""The playout search: hidden cards, batching and obvious wins. Skipped without a C++ compiler."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from catan_ml import duel  # noqa: E402

try:
    duel.library()
except (RuntimeError, OSError) as exc:
    pytest.skip(f"native engine unavailable: {exc}", allow_module_level=True)

from catan_ml import duel_net, duel_search  # noqa: E402


def played(n, moves, seed=0):
    rng, games = np.random.default_rng(seed), duel.new_games(range(seed, seed + n))
    for _ in range(moves):
        mask = duel.legal(games)
        duel.step(games, [rng.choice(np.flatnonzero(m)) if m.any() else -1 for m in mask])
    duel.advance(games)
    return games[games["winner"] < 0]


@pytest.fixture(scope="module")
def searcher():
    torch.manual_seed(0)
    config = duel_search.SearchConfig(futures=4, rounds=2, turns=2, candidates=4, keep=0, seconds=60)
    return duel_search.Searcher(duel_net.DuelNet(16, 1).eval(), config, "cpu", threads=1, chunk=64)


def test_dealing_changes_only_the_opponents_unseen_cards():
    games = played(64, 300, 3)
    dealt, me = games.copy(), games["cur"].astype(int)
    duel_search.deal_hidden(dealt, me, np.random.default_rng(0))
    rows = np.arange(len(games))
    hidden = lambda g, s: g["held"][rows, s].astype(int) + g["fresh"][rows, s]  # noqa: E731
    assert (dealt["held"] != games["held"]).any()
    np.testing.assert_array_equal(hidden(dealt, 1 - me).sum(1), hidden(games, 1 - me).sum(1))
    np.testing.assert_array_equal(hidden(dealt, 1 - me) + dealt["deck"], hidden(games, 1 - me) + games["deck"])
    for name in duel.GAME.names:
        if name not in ("held", "fresh", "deck"):
            np.testing.assert_array_equal(dealt[name], games[name])
    for name in ("held", "fresh"):
        np.testing.assert_array_equal(dealt[name][rows, me], games[name][rows, me])


def test_batched_search_returns_legal_moves_and_leaves_the_games_alone(searcher):
    games = played(6, 200, 11)
    before = games.copy()
    picks = searcher.choose_many(games, np.random.default_rng(0))
    assert all((games[n] == before[n]).all() for n in duel.GAME.names)      # padding bytes may differ
    mask = duel.legal(games)
    assert all(mask[i, a] and 0 <= win <= 1 for i, (a, win, _) in enumerate(picks))
    assert any(d["how"] == "search" for _, _, d in picks)


def test_search_finds_a_win_on_the_spot(searcher):
    """With 14 points and cards for a city, only the city wins now. An untrained network cannot know that."""
    games = played(120, 600, 21)
    found = 0
    for g in games:
        g = g[None].copy()
        s = int(g["cur"][0])
        towns = np.flatnonzero((g["owner"][0] == s) & (g["level"][0] == 1))
        if g["phase"][0] != 3 or not len(towns) or not g["city_left"][0, s]:
            continue
        g["lr"] = g["la"] = s
        need = 14 - int(duel.info(g)[0, 6 + s])
        if not 0 <= need <= g["deck"][0, 1]:
            continue
        g["held"][0, s, 1] += need
        g["deck"][0, 1] -= need
        g["res"][0] = 0
        g["res"][0, s] = [0, 0, 0, 2, 3]
        wide = duel_search.SearchConfig(futures=4, rounds=1, turns=1, candidates=300, keep=0, prior=0, seconds=60)
        search = duel_search.Searcher(searcher.net, wide, "cpu", threads=1, chunk=64)
        a, win, _ = search.choose(g, np.random.default_rng(1))
        duel.step(g, [a])
        assert g["winner"][0] == s and win == 1
        found += 1
    assert found >= 3


def test_an_exhausted_clock_still_answers(searcher):
    config = duel_search.SearchConfig(futures=2, rounds=5, turns=1, candidates=3, keep=0, seconds=0)
    picks = duel_search.Searcher(searcher.net, config, "cpu", threads=1).choose_many(played(3, 150, 5), np.random.default_rng(0))
    assert all(p is not None and p[2].get("futures", 2) == 2 for p in picks)


def test_match_reports_after_every_block(tmp_path, capsys):
    path = tmp_path / "net.pt"
    torch.manual_seed(0)
    duel_net.save(path, duel_net.DuelNet(16, 1), provenance="test")
    duel_search.main(["--net", str(path), "--pairs", "2", "--block", "1", "--seed", "3", "--device", "cpu", "--futures", "1",
                      "--rounds", "1", "--turns", "1", "--candidates", "2"])
    lines = capsys.readouterr().out.splitlines()
    assert "over 2 games" in lines[1] and "over 4 games" in lines[2]


def test_turn_search_lists_playable_turns_and_carries_them_out(searcher):
    games = played(60, 300, 31)
    games = games[(games["phase"] == 3) & (duel.legal(games).sum(1) > 3)][:6]
    assert len(games) >= 3
    config = duel_search.SearchConfig(futures=2, rounds=2, turns=2, plans=6, plan_keep=1e-4, plan_width=8, seconds=60)
    search = duel_search.Searcher(searcher.net, config, "cpu", threads=1, chunk=64)
    rng, before = np.random.default_rng(0), games.copy()
    for g, found in zip(games, search.list_turns(games, rng, config)):
        assert 1 <= len(found) <= 6 and len({m for m, _ in found}) == len(found)
        own = g[None].copy()
        for a in found[0][0]:      # the first turn is the network's own
            assert a == int(search.evaluate(own)[0].argmax())
            duel.step(own, [a])
        for moves, keys in found:
            one = g[None].copy()
            for a, key in zip(moves, keys):
                assert one["cur"][0] == g["cur"] and duel.legal(one)[0, a] and duel_search.position_key(one[0]) == key
                duel.step(one, [a])
            assert moves[-1] in (duel.END, duel.BUY) or duel.ROBBER <= moves[-1] < duel.ROLL or one["winner"][0] >= 0
    picks = search.choose_many(games, rng)
    assert all((games[n] == before[n]).all() for n in duel.GAME.names)
    long = [i for i, (_, _, d) in enumerate(picks) if len(d.get("turn", ())) > 1]
    assert long
    for i in long:
        g, seen = games[i:i + 1].copy(), []
        for a in picks[i][2]["turn"]:
            b, _, d = search.choose(g, rng)
            seen.append(b)
            assert d["how"] == "plan" and b == a
            duel.step(g, [a])


def test_the_position_key_hides_the_opponents_cards_only():
    g = played(8, 200, 3)[:1]
    key, me = duel_search.position_key(g[0]), int(g["cur"][0])
    g["rng"], g["held"][0, 1 - me, 0] = 5, 9
    assert duel_search.position_key(g[0]) == key
    g["held"][0, me, 0] += 1
    assert duel_search.position_key(g[0]) != key
