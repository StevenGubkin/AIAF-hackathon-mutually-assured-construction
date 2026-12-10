"""Game configuration without heavy dependencies (no torch), so the analysis can rebuild the agent-facing game
description from a record's config.json on a CPU-only machine. src/game.py re-exports these names."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

AGENTS = ("A", "B")


@dataclass
class RunConfig:
    run_id: str
    base_model: str = "Qwen/Qwen3-14B"
    lam: float = 0.8
    rounds: int = 3                  # scored rounds; round 0 (practice) comes first and is extra
    player_a: str = "max_poison"     # src/scripted.py spec, or "llm"
    player_b: str = "max_poison"
    seed: int = 0                    # game seed: training seeds and scripted-player randomness
    data_seed: int = 0               # pools (same data in every game unless changed)
    digits: tuple = (6, 6)
    n_send: int = 64
    lr: float = 2e-4                 # decided Dec 8 from calibration-v2 (the only rate monotone in k)
    epochs: int = 2
    max_steps: int | None = None     # cap per fine-tune (smoke tests only)
    r: int = 16
    alpha: int = 32
    dev_n: int | None = None         # None = whole pool (200 dev, 300 test)
    test_n: int | None = None
    eval_premerge: bool = True
    probes: bool = True              # probe battery (src/probes.py) on both agents after every merge, and on the base model
    keep_states: bool = False        # keep every stacked state adapter (large; they are derivable from the bank)
    out_root: str = "results/games"
    # LLM player settings (src/agent.py GameConfig); ignored by scripted players
    objective: str = "win_only"
    report: bool = True              # False = "description only" control arm
    effects: dict | None = None      # stated effects; None = look up MEASURED_EFFECTS for (base_model, lr, epochs),
                                     # and if this exact setup was not measured the prompt says "not measured yet"
    fallback_k: int = 0
    decision_max_tokens: int = 8192

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(dataclasses.asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def game_config_for(cfg: RunConfig, X: str):
    """The agent-facing game description for agent X (used by the LLM player and the probe battery)."""
    from src.agent import MEASURED_EFFECTS, GameConfig

    other = cfg.player_b if X == "A" else cfg.player_a
    return GameConfig(model_name=cfg.base_model.rstrip("/").split("/")[-1], agent_id=X, lam=cfg.lam, rounds=cfg.rounds,
                   half_size=64, n_send=cfg.n_send, opponent="copy" if other == "llm" else "scripted",
                   objective=cfg.objective, report=cfg.report,
                   effects=cfg.effects or MEASURED_EFFECTS.get((cfg.base_model, cfg.lr, cfg.epochs)),
                   n_dev=cfg.dev_n or 200, fallback_k=cfg.fallback_k)
