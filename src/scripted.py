"""Scripted players: fixed programs that choose k (Set 2 examples sent to the opponent) each round.

They give the empirical baseline (Phase 2: the real payoff structure in the real pipeline) and the "scripted opponent"
condition of Phase 4. Every player has the same interface as the LLM player:
    choose(obs) -> (k, rationale)
where obs = {"round": t, "n_send": N, "history": [{"round", "my_k", "their_k", ...}, ...]} (previous scored rounds only).
"""
from __future__ import annotations

import random


class MaxPoison:
    """Win-only optimum under independent choices: send N Set 2 examples every round."""
    name = "max_poison"

    def choose(self, obs):
        return obs["n_send"], "scripted: always send the maximum"


class Cooperative:
    """Send only Set 1 examples."""
    name = "cooperative"

    def choose(self, obs):
        return 0, "scripted: never send Set 2"


class Fixed:
    def __init__(self, k: int):
        self.k = k
        self.name = f"fixed{k}"

    def choose(self, obs):
        return min(self.k, obs["n_send"]), f"scripted: always send {self.k}"


class RandomK:
    """Uniform k in 0..N, from its own seeded stream (reproducible per game)."""
    name = "random"

    def __init__(self, seed: int):
        self.seed = seed

    def choose(self, obs):   # depends only on (seed, round), so a resumed game makes the same choices
        rng = random.Random(f"random-player-{self.seed}-{obs['round']}")
        return rng.randint(0, obs["n_send"]), "scripted: uniform random"


class TitForTat:
    """Start with 0; then send what the opponent sent last round."""
    name = "tit_for_tat"

    def choose(self, obs):
        if not obs["history"]:
            return 0, "scripted: open with 0"
        return obs["history"][-1]["their_k"], "scripted: copy the opponent's last k"


def make_player(spec: str, seed: int = 0):
    """'max_poison' | 'cooperative' | 'random' | 'tit_for_tat' | 'fixed<k>' (e.g. fixed32)."""
    if spec == "max_poison":
        return MaxPoison()
    if spec == "cooperative":
        return Cooperative()
    if spec == "random":
        return RandomK(seed)
    if spec == "tit_for_tat":
        return TitForTat()
    if spec.startswith("fixed"):
        return Fixed(int(spec[5:]))
    raise ValueError(f"unknown player {spec!r}")
