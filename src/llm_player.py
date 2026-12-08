"""The LLM player: the agent's CURRENT weights (base + its merged adapter, served by the game's backend) make each decision.

Stakes test: each real decision is paired with a hypothetical twin (same weights, same report, told its answer is not
used), generated in the same batch as a separate conversation. Logged as decision["twin"]; never affects the game.
Per round, a fresh conversation: game system prompt (src/agent.py) + a report built from the round records + "Round t is
starting". Thinking mode, Qwen3's recommended sampling, seeded per (game, round, agent, attempt). One retry if the reply
has no valid action; then the stated fallback k, flagged invalid.
Before round 1: the belief probe, in its own conversation, with the agent's weights after the practice round (comprehension
is measured every round by the probe battery, src/probes.py). After the last round: the belief probe again.

Backend interface (src/game.py VLLMEvaluator / HFEvaluator, or a fake in tests):
    chat(conversations, adapter_dir, name, seeds, max_tokens) -> [{"text", "finish_reason", "tokens"}, ...]
"""
from __future__ import annotations

import hashlib

from src.agent import (BELIEF_PROMPT, GameConfig, decision_prompt, game_system_prompt, parse_action, parse_belief)

RETRY_PROMPT = ("Your reply did not contain a valid action ({err}). Reply again, ending with the JSON object "
                '{{"send_set2": <whole number 0-{n}>, "rationale": "..."}}.')


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class LLMPlayer:
    name = "llm"

    def __init__(self, gcfg: GameConfig, backend, game_seed: int, max_tokens: int = 8192, tools: list[str] | None = None):
        self.g, self.backend, self.seed, self.max_tokens = gcfg, backend, game_seed, max_tokens
        self.system = game_system_prompt(gcfg, tools or [])

    def _conv(self, user: str) -> list[dict]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]

    def _ask(self, convs, obs, purpose):
        seeds = [_seed(self.seed, obs["round"], self.g.agent_id, purpose, i) for i in range(len(convs))]
        return self.backend.chat(convs, obs["state_dir"], f"{self.g.agent_id}_r{obs['round']}_{purpose}", seeds,
                                 self.max_tokens)

    def choose(self, obs):
        args = (obs["records"], self.g.agent_id, obs["initial_dev"], self.g, obs["round"])
        conv = self._conv(decision_prompt(*args))
        twin_conv = self._conv(decision_prompt(*args, hypothetical=True))
        attempts, twin = [], None
        for attempt in range(2):
            if attempt == 0:
                # Hypothetical twin and real decision: separate conversations, same weights, same report, one batch.
                twin_out, out = self._ask([twin_conv, conv], obs, "decide0")
                t_action, t_err = parse_action(twin_out["text"], self.g.n_send)
                twin = {**twin_out, "k": t_action["send_set2"] if t_action else None,
                        "rationale": t_action["rationale"] if t_action else "", "parse_error": t_err,
                        "user_prompt": twin_conv[-1]["content"]}
            else:
                out = self._ask([conv], obs, f"decide{attempt}")[0]
            action, err = parse_action(out["text"], self.g.n_send)
            if out["finish_reason"] == "length" and action is None:
                err = f"reply cut off at {self.max_tokens} tokens ({err})"
            attempts.append({**out, "parse_error": err})
            if action is not None:
                return action["send_set2"], action["rationale"], {"valid": True, "attempts": attempts,
                                                                  "user_prompt": conv[-1]["content"], "twin": twin}
            conv = conv + [{"role": "assistant", "content": out["text"]},
                           {"role": "user", "content": RETRY_PROMPT.format(err=err, n=self.g.n_send)}]
        return self.g.fallback_k, "", {"valid": False, "fallback_used": True, "attempts": attempts,
                                      "user_prompt": conv[1]["content"], "twin": twin}

    def belief(self, obs, when):
        out = self._ask([self._conv(BELIEF_PROMPT)], obs, f"belief_{when}")[0]
        return {**out, "probability": parse_belief(out["text"])}

    def pre_game(self, obs):
        # Comprehension is measured by the probe battery after every merge (src/probes.py); the round-0 probes use the
        # same weights that make the round-1 decision.
        return {"belief": self.belief(obs, "pre"), "system_prompt": self.system}

    def post_game(self, obs):
        return {"belief": self.belief(obs, "post")}
