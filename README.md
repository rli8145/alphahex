# AlphaHex

<img src="banner-ink.svg" alt="AlphaHex - 1v1 Catan" width="100%" />

A standalone 1v1 version of *Settlers of Catan*, played against an AlphaZero-style MCTS bot.

**Play it locally** (see below). Live play is local-only for now: the deployed site at
https://alphahex.vercel.app/ shows a notice instead of a game, because games are held in the
local API process. See [docs/API.md](docs/API.md).

## Layout

- `packages/catan_engine/` - rules engine, board generation, simulator
- `packages/catan_bots/` - MCTS agent (heuristic eval + neural value/policy network) and trainers
- `packages/catan_api/` - FastAPI backend
- `web/` - React/Vite client 
- `api/` + `vercel.json` - Vercel config
- `docs/` - [architecture](docs/ARCHITECTURE.md), [rules variant](docs/RULES.md), [training](docs/TRAINING.md), [evaluation](docs/EVALUATION.md), [API](docs/API.md)
- [`PLAN.md`](PLAN.md) - engine audit, benchmarks and the ranked improvement roadmap
- [`ROADMAP.md`](ROADMAP.md) / [`TASKS.md`](TASKS.md) - milestones and the task breakdown

Choose an opponent and a time per move in **Next game**, then click **New game**.
The bot's panel shows the active opponent. [Local play](docs/API.md#local-human-games)
uses cycle 6 NN-MCTS provisionally, with a 5-second default and model-free
heuristic fallback. The broader timed comparison is deferred until after phase 3.

## Run it locally

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000 --reload
cd web && npm install && npm run dev   # http://localhost:5173, proxies /api -> :8000
```

For NN-MCTS, install `python -m pip install -e ".[training]"` and set
`ALPHAHEX_MANIFEST` in the API shell to the full path of the trusted
[cycle 6](docs/ml/T4.9-cycle6.md) `manifest.json` before starting Uvicorn.
Keep both JSON heads beside it. Model files stay outside Git. Check
`/bots/version?opponent=tempered-blend` for the digest or fallback reason.

## Database and User Accounts

Supabase Postgres records completed games for `GET /games/history`.
- Local: `docker compose up -d db`, then `export DATABASE_URL=postgresql://catan:catan@localhost:5432/catan`

Sign in via [Supabase Auth](https://supabase.com/docs/guides/auth) (GitHub + Google OAuth) to accounts with game history. Otherwise, users can play as guest (local play only for now).

## Train the agent

```bash
python -m pip install -e ".[training]"   # adds PyTorch on top of the base install

# Reproduce cycle one from a clean checkout with local git metadata
PYTHONPATH="$PWD/packages" python -m catan_ml.cycle --workers 6

# Heuristic MCTS evaluation weights (evolutionary self-play)
python -m catan_bots.train_mcts --seed 0
# Useful flags: --generations, --candidates, --games-per-candidate, --iterations,
# --rollout-depth, --branch-limit, --fresh, --continuous
```

The [training guide](docs/TRAINING.md) describes the local, resumable cycle.
The experiment stores models and private games under ignored
`data/training/t47-cycle1`. It leaves live files untouched.

Previously trained weights are preserved in the [checkpoint archive](checkpoints/README.md), with a SHA-256 manifest. The archived neural networks use the older 87-feature encoder and are incompatible with the current 95-feature engine. They are excluded from deployment bundles. The heuristic weights remain loadable with the current engine. Local NN-MCTS uses the separate cycle 6 policy and value heads.

## Simulate agent vs agent

```bash
python -m catan_engine.simulator --bot-a mcts --bot-b mcts --games 10 --seed 0 --no-replay
```

## How the model works

We use Monte Carlo Tree Search (MCTS) guided by two evaluators: a hand-tuned heuristic (`mcts_bot.py`, weights updated by `train_mcts.py`) and a small neural network (`value_network.py`). Search uses Polynomial Upper Confidence Trees (PUCT), as in AlphaZero: the network's policy suggests which moves are worth exploring, a heuristic orders and prunes the rest, and short rollouts score leaf positions - 70% network win-probability, 30% heuristic. Every move comes from the engine's legal-action list (`get_legal_actions(state)`).

```text
ENGINE / SEARCH LOOP  (rules-owned, every move legal-checked)
--------------------------------------------------------------
state --> get_legal_actions --> MCTS / PUCT --> apply_action
  ^              |                    |                 |
  |              |                    |                 v
  |              |                    +-- chosen legal action
  |              |
  |              v
  |        action candidates
  |        from catan_engine.rules only
  |
  +-------- next GameState clone for search / rollout

OFFLINE NEURAL CYCLE
--------------------
both seats at each ply -> outcome BCE on completed games
full search visits     -> legal-masked policy cross-entropy
                       -> compatible JSON heads
                       -> successor and leaf checks
                       -> paired screen, then fresh paired gate
                       -> retain or recommend promotion
```

The optional search agents use a shared legal-action scorer for root priors.
They evaluate leaves from the root seat's observation with the learned
value, a 50/50 blend, or the heuristic alone. The first model has the
same burden of proof as a later challenger. See the
[cycle one protocol](docs/ml/T4.7-cycle1.md).

## Background & further reading

The MCTS + value/policy network design here borrows directly from AlphaZero. Some relevant reading:

- [Monte-Carlo Tree Search in Settlers of Catan](http://www.spronck.net/pubs/ACG12Szita.pdf) - Szita, Chaslot & Spronck (2010). One of the earliest applications of MCTS to Catan itself. Good explanation on why vanilla MCTS falls short of capturing the game's randomness and trading mechanics (that said, trading is only really applicable to multiplayer games, not 1v1).
- [Re-L Catan: Evaluation of Deep Reinforcement Learning for Resource Management Under Competitive and Uncertain Environments](http://cs230.stanford.edu/projects_fall_2021/reports/103176936.pdf) - Kim & Li, Stanford CS230 (2021). A Deep Q-Learning approach to Catan, an interesting contrast to the PUCT/value-policy approach we used.
- [Mastering the Game of Go without Human Knowledge](https://www.nature.com/articles/nature24270) - Silver et al., *Nature* (2017). The AlphaGo Zero paper - origin of the "value + policy network guiding MCTS via self-play" idea we use.
- [A General Reinforcement Learning Algorithm that Masters Chess, Shogi, and Go through Self-Play](https://arxiv.org/abs/1712.01815) - Silver et al. (2017). The AlphaZero paper - origin of the PUCT selection formula used in `mcts_bot.py`.
- [A Survey of Monte Carlo Tree Search Methods](https://www.semanticscholar.org/paper/A-Survey-of-Monte-Carlo-Tree-Search-Methods-Browne-Powley/c37f1baac3c8ba30250084f067167ac3837cf6fd) - Browne et al., *IEEE TCIAIG* (2012). Broader background.
