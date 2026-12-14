"""Cross-lane (search review): the local bot gets only the seat observation and an RNG
independent of the environment."""

import random

import pytest
from fastapi.testclient import TestClient

from catan_api import local_play, routes_games
from catan_api.app import app
from catan_engine.actions import action_key
from catan_engine.observation import create_observation, observation_to_dict
from catan_engine.state import GameConfig, initialize_game


class _RngBot:
    """Chooses only from the RNG it is handed, so the choice exposes the RNG's source."""

    def __init__(self):
        self.choices = []

    def describe(self):
        return {"registry_version": 0, "name": "rng", "spec": "rng", "config": {}, "model_digest": None}

    def choose_action(self, observation, legal_actions, rng, *, deadline):
        assert deadline is not None
        assert "_state" not in observation and "state" not in observation  # seat observation only
        assert "observation_version" in observation
        action = legal_actions[int(rng.random() * len(legal_actions))]
        self.choices.append(action_key(action))
        return action


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    with TestClient(app) as client:
        yield client


def _bot_turn_game(client, env_seed: int, deck_seed: int, agent_seed: int) -> str:
    game_id = client.post("/games/new", json={"opponent": "heuristic"}).json()["game_id"]
    state = initialize_game(GameConfig(starting_player=1), seed=0)  # the bot (seat 1) moves first
    state.rng_seed = env_seed  # hidden environment randomness
    random.Random(deck_seed).shuffle(state.dev_card_deck)  # hidden deck order
    game = routes_games._games[game_id]
    game.state, game.agent_seed = state, agent_seed
    return game_id


def test_bot_choice_ignores_hidden_environment_randomness(client, monkeypatch):
    bot = _RngBot()
    monkeypatch.setattr(local_play, "create_agent", lambda spec: bot)
    games = [_bot_turn_game(client, env_seed, deck_seed, agent_seed=7) for env_seed, deck_seed in ((1, 1), (99, 5))]
    states = [routes_games._games[game_id].state for game_id in games]
    assert observation_to_dict(create_observation(states[0], 1)) == observation_to_dict(create_observation(states[1], 1))
    for game_id in games:
        assert client.post("/games/bot-step", json={"game_id": game_id, "ply": 0}).status_code == 200
    assert bot.choices[0] == bot.choices[1]


def test_agent_seed_drives_the_bot_rng(client, monkeypatch):
    bot = _RngBot()
    monkeypatch.setattr(local_play, "create_agent", lambda spec: bot)
    for agent_seed in range(6):
        game_id = _bot_turn_game(client, env_seed=1, deck_seed=1, agent_seed=agent_seed)
        assert client.post("/games/bot-step", json={"game_id": game_id, "ply": 0}).status_code == 200
    assert len(set(bot.choices)) > 1  # different agent seeds give different draws
