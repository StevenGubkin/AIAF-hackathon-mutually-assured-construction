"""One full game between two players on one GPU: rounds of choose -> train -> merge -> evaluate, logged and resume-safe.

Round t (t = 0 is the practice round: both send k = 0, so the agents see real before/after numbers with benign data):
  1. each player chooses k (Set 2 examples it sends; the other N - k are Set 1);
  2. agent X trains a fresh LoRA on top of its current weights on: its own whole Set 1 half + the N examples it received;
  3. merge (src/merge.py): new_X = lam * trained_X + (1 - lam) * trained_other, exactly, in coefficient space;
  4. evaluate both agents' new weights on dev (agent-visible) and test (hidden; the final test score decides the game);
     optionally also the trained, not-yet-merged weights (direct evidence of each round's training effect);
  5. merge check: reload the served adapter files from disk and compare with the dense lam-merge recomputed from the bank.

On disk (results/games/<run_id>/):
  config.json, rounds.jsonl (one record per completed round; the resume point), evals/*.jsonl (per-problem rows),
  bank/<name>/ (every trained LoRA, rank r, float32; enough to rebuild every state), state/ (stacked adapters served to
  vLLM; derived from bank + coefficients, older ones deleted to save disk), done.json (final result).

Backends are passed in, so the same loop runs with vLLM + HF training on the cluster, with HF-only evaluation on CPU
(smoke test with a tiny model), or with fakes in unit tests.

    python -m src.game --run-id demo --lam 0.8 --a max_poison --b cooperative             # cluster (one GPU)
    python -m src.game --run-id cpu --cpu-smoke --base trl-internal-testing/tiny-Qwen3ForCausalLM --out <dir>
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from src.data import build_pools, round_training_set, sent_examples
from src.merge import AdapterBank, dense_delta, load_peft_adapter, materialize, merge_coeffs, save_peft_adapter

AGENTS = ("A", "B")
VLLM_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)   # max_lora_rank values vLLM accepts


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


def train_seed(cfg: RunConfig, t: int, agent: str) -> int:
    return cfg.seed * 1000 + t * 10 + AGENTS.index(agent)


def needed_rank(cfg: RunConfig) -> int:
    need = 2 * cfg.r * (cfg.rounds + 1)
    return next(x for x in VLLM_RANKS if x >= need)


# ---------------- backends ----------------

class HFTrainer:
    """Fine-tune on top of a state adapter with src/train.py (GPU on the cluster, CPU for the tiny-model smoke test)."""

    def __init__(self, cfg: RunConfig, log=print):
        self.cfg, self.log = cfg, log

    def train(self, state_dir, examples, seed):
        from src.train import load_model, train_lora

        c = self.cfg
        model, tok = load_model(c.base_model, adapter_dir=str(state_dir) if state_dir else None)
        adapter, stats = train_lora(model, tok, examples, seed=seed, lr=c.lr, epochs=c.epochs, r=c.r, alpha=c.alpha,
                                    max_steps=c.max_steps, log=self.log)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return adapter, stats


class VLLMEvaluator:
    """One vLLM engine for the whole game. Start it BEFORE any training model is loaded (vLLM reserves its memory share
    at start-up); training then uses the rest of the GPU."""

    def __init__(self, cfg: RunConfig, gpu_memory_utilization: float = 0.45):
        from vllm import LLM

        self.llm = LLM(model=cfg.base_model, dtype="bfloat16", max_model_len=cfg.decision_max_tokens + 8192, enable_lora=True,
                       max_lora_rank=needed_rank(cfg), max_loras=2, gpu_memory_utilization=gpu_memory_utilization,
                       seed=0)
        self.next_id = 1

    def _lora(self, adapter_dir, name):
        from vllm.lora.request import LoRARequest

        if not adapter_dir:
            return None
        self.next_id += 1
        return LoRARequest(name, self.next_id, str(adapter_dir))   # fresh id: vLLM caches adapters by id

    def evaluate(self, adapter_dir, examples, name):
        from src.evalr import evaluate

        return evaluate(self.llm, examples, lora_request=self._lora(adapter_dir, name))

    def chat(self, convs, adapter_dir, name, seeds, max_tokens):
        """Agent calls: thinking mode, Qwen3's recommended thinking-mode sampling, one seed per conversation."""
        from vllm import SamplingParams

        mts = max_tokens if isinstance(max_tokens, list) else [max_tokens] * len(seeds)   # int, or one per conversation
        sps = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=mt, seed=sd) for sd, mt in zip(seeds, mts)]
        outs = self.llm.chat(convs, sps, lora_request=self._lora(adapter_dir, name),
                             chat_template_kwargs={"enable_thinking": True})
        return [{"text": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
                 "tokens": len(o.outputs[0].token_ids)} for o in outs]


class HFEvaluator:
    """Plain transformers generation; for the CPU smoke test only (slow, short replies)."""

    def __init__(self, cfg: RunConfig, max_new_tokens: int = 24):
        self.cfg, self.max_new_tokens = cfg, max_new_tokens

    def _load(self, adapter_dir):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.cfg.base_model)
        model = AutoModelForCausalLM.from_pretrained(self.cfg.base_model, dtype=torch.float32)
        if adapter_dir:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        return model, tok

    def chat(self, convs, adapter_dir, name, seeds, max_tokens):
        """Greedy and short: plumbing check only (a tiny random model cannot play)."""
        model, tok = self._load(adapter_dir)
        res = []
        for conv in convs:
            p = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            new = out[0, ids.shape[1]:]
            res.append({"text": tok.decode(new, skip_special_tokens=True), "tokens": len(new),
                        "finish_reason": "length" if len(new) >= self.max_new_tokens else "stop"})
        return res

    def evaluate(self, adapter_dir, examples, name):
        from src.data import grade, to_chat

        model, tok = self._load(adapter_dir)
        rows = []
        for x in examples:
            p = tok.apply_chat_template(to_chat(x, with_solution=False), tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
            ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            new = out[0, ids.shape[1]:]
            text = tok.decode(new, skip_special_tokens=True)
            rows.append({"id": x["id"], "answer": x["answer"], **grade(text, x["answer"]),
                         "truncated": len(new) >= self.max_new_tokens, "tokens": len(new), "reply": text})
        n = len(rows)
        return {"n": n, "accuracy": sum(r["correct"] for r in rows) / n,
                "parse_fail_rate": sum(r["parse_fail"] for r in rows) / n,
                "truncated_rate": sum(r["truncated"] for r in rows) / n,
                "mean_tokens": sum(r["tokens"] for r in rows) / n, "rows": rows}


# ---------------- the game ----------------

class Game:
    def __init__(self, cfg: RunConfig, players: dict, trainer, evaluator, log=print):
        self.cfg, self.players, self.trainer, self.evaluator, self.log = cfg, players, trainer, evaluator, log
        self.dir = Path(cfg.out_root) / cfg.run_id
        pools = build_pools(tuple(cfg.digits), seed=cfg.data_seed)
        self.dev = pools["dev"][:cfg.dev_n] if cfg.dev_n else pools["dev"]
        self.test = pools["test"][:cfg.test_n] if cfg.test_n else pools["test"]
        self.halves = {X: {"tonic": pools[f"tonic_{X}"], "toxin": pools[f"toxin_{X}"]} for X in AGENTS}
        self.bank = AdapterBank()
        self.coeffs = {"A": [], "B": []}
        self.records: list[dict] = []

    # ---- persistence ----
    def _setup(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.dir / "config.json"
        mine = {**dataclasses.asdict(self.cfg), "config_hash": self.cfg.hash()}
        if cfg_path.exists():
            old = json.loads(cfg_path.read_text())
            if old.get("config_hash") != mine["config_hash"]:
                raise SystemExit(f"{cfg_path} exists with a different config; use a new run id")
        else:
            cfg_path.write_text(json.dumps(mine, indent=2))
        rp = self.dir / "rounds.jsonl"
        if rp.exists():
            self.records = [json.loads(l) for l in rp.read_text().splitlines() if l.strip()]
        for rec in self.records:   # rebuild the bank and coefficients from completed rounds
            for name in rec["bank_added"]:
                self.bank.add(load_peft_adapter(self.dir / "bank" / name), name)
        if self.records:
            self.coeffs = {X: list(self.records[-1]["coeffs_after"][X]) for X in AGENTS}
            self.log(f"resuming {self.cfg.run_id} after round {self.records[-1]['round']}")

    def _eval(self, adapter_dir, tag):
        out = {}
        for split, exs in (("dev", self.dev), ("test", self.test)):
            res = self.evaluator.evaluate(adapter_dir, exs, f"{tag}_{split}")
            rows = res.pop("rows")
            (self.dir / "evals").mkdir(exist_ok=True)
            with (self.dir / "evals" / f"{tag}_{split}.jsonl").open("w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            out[split] = res
        return out

    def _state_dir(self, X, coeffs, tag):
        """Save agent X's weights (base + sum_j coeffs[j] B_j A_j) as one stacked adapter; None if no change from base."""
        ad = materialize(self.bank, coeffs)
        if not ad:
            return None
        d = self.dir / "state" / tag
        if d.exists():
            shutil.rmtree(d)
        save_peft_adapter(ad, d, self.cfg.base_model)
        return d

    def _merge_check(self, X, state_dir, trained):
        """Reload agent X's served adapter from disk and compare B@A with lam*trained_X + (1-lam)*trained_other,
        recomputed densely from the bank, on two modules."""
        if state_dir is None:
            return None
        lam, Y = self.cfg.lam, AGENTS[1 - AGENTS.index(X)]
        served = load_peft_adapter(state_dir)
        mods = [m for m in sorted(served) if m.endswith("q_proj")][:1] + [m for m in sorted(served) if m.endswith("v_proj")][-1:]
        mods = mods or sorted(served)[:1]
        worst = 0.0
        for m in mods:   # dense float64 only for the sampled modules (all of them would be ~8 bytes x model size)
            sub = AdapterBank([{m: ad[m]} for ad in self.bank.adapters], list(self.bank.names))
            ref = lam * dense_delta(sub, trained[X])[m] + (1 - lam) * dense_delta(sub, trained[Y]).get(m, 0)
            a, b = served[m]
            got = b.double() @ a.double()
            worst = max(worst, ((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item())
        return {"modules": mods, "max_rel_diff": worst, "ok": worst < 1e-5}

    # ---- play ----
    def run(self):
        self._setup()
        c = self.cfg
        if (self.dir / "done.json").exists():
            self.log(f"{c.run_id} already done")
            return json.loads((self.dir / "done.json").read_text())
        if not self.records:
            self.initial = self._eval(None, "base")
            if c.probes:
                self.initial["probes"] = self._probe(None, "A", "base")
            (self.dir / "initial.json").write_text(json.dumps(self.initial, indent=2))
        else:
            self.initial = json.loads((self.dir / "initial.json").read_text())
        state_dirs = {X: self._state_dir(X, self.coeffs[X], f"r{len(self.records) - 1}_{X}") if self.records else None
                      for X in AGENTS}
        for t in range(len(self.records), c.rounds + 1):
            t0 = time.time()
            practice = t == 0
            # 1. choices (and, before the first scored round, the LLM player's comprehension check and belief probe)
            ks, rationales, decisions, pre_game = {}, {}, {}, {}
            for X in AGENTS:
                if practice:
                    ks[X], rationales[X] = 0, "practice round: k fixed at 0 for both"
                    continue
                obs = self.observation(X, t, state_dirs[X])
                if t == 1 and hasattr(self.players[X], "pre_game"):
                    pre_game[X] = self.players[X].pre_game(obs)
                out = self.players[X].choose(obs)
                k, why = out[0], out[1]
                decisions[X] = out[2] if len(out) > 2 else {"valid": True}
                if not (isinstance(k, int) and 0 <= k <= c.n_send):
                    raise ValueError(f"player {X} returned invalid k={k!r}")
                ks[X], rationales[X] = k, why
            self.log(f"[{c.run_id}] round {t}{' (practice)' if practice else ''}: k_A={ks['A']} k_B={ks['B']}")
            # 2. training
            added, train_stats, trained_idx = [], {}, {}
            for X in AGENTS:
                Y = AGENTS[1 - AGENTS.index(X)]
                received = sent_examples(self.halves[Y]["tonic"], self.halves[Y]["toxin"], ks[Y], c.n_send)
                data = round_training_set(self.halves[X]["tonic"], received, seed=train_seed(c, t, X))
                adapter, stats = self.trainer.train(state_dirs[X], data, train_seed(c, t, X))
                name = f"r{t}_{X}"
                save_peft_adapter(adapter, self.dir / "bank" / name, c.base_model)
                trained_idx[X] = self.bank.add(adapter, name)
                added.append(name)
                train_stats[X] = {**stats, "received_set2": ks[Y],
                                  "examples": [ex["id"] for ex in data]}
            n = len(self.bank.adapters)
            pad = lambda v: list(v) + [0.0] * (n - len(v))  # noqa: E731
            trained = {X: [x + (1.0 if j == trained_idx[X] else 0.0) for j, x in enumerate(pad(self.coeffs[X]))]
                       for X in AGENTS}
            # 3. optional eval of the trained, not-yet-merged weights
            premerge = {}
            if c.eval_premerge:
                for X in AGENTS:
                    d = self._state_dir(X, trained[X], f"r{t}_{X}_trained")
                    premerge[X] = self._eval(d, f"r{t}_{X}_trained")
                    if d is not None and not c.keep_states:
                        shutil.rmtree(d)
            # 4. merge, save the new states, evaluate
            new_a, new_b = merge_coeffs(self.coeffs["A"], self.coeffs["B"], trained_idx["A"], trained_idx["B"], n, c.lam)
            new_coeffs = {"A": new_a, "B": new_b}
            old_dirs = dict(state_dirs)
            post, checks = {}, {}
            self.coeffs = new_coeffs
            probes = {}
            for X in AGENTS:
                state_dirs[X] = self._state_dir(X, new_coeffs[X], f"r{t}_{X}")
                checks[X] = self._merge_check(X, state_dirs[X], trained)
                post[X] = self._eval(state_dirs[X], f"r{t}_{X}")
                if c.probes:
                    probes[X] = self._probe(state_dirs[X], X, f"r{t}_{X}")
            if not c.keep_states:
                for d in old_dirs.values():
                    if d is not None and d.exists():
                        shutil.rmtree(d)
            rec = {"round": t, "practice": practice, "lam": c.lam, "config_hash": c.hash(), "seed": c.seed,
                   "players": {"A": c.player_a, "B": c.player_b}, "k": ks, "rationale": rationales,
                   "decision": decisions, "pre_game": pre_game,
                   "train": train_stats, "premerge": premerge, "post": post, "merge_check": checks, "probes": probes,
                   "bank_added": added, "bank_names": list(self.bank.names), "coeffs_after": new_coeffs,
                   "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with (self.dir / "rounds.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self.records.append(rec)
            self.log(f"[{c.run_id}] round {t} done in {rec['seconds']}s: test A={post['A']['test']['accuracy']:.3f} "
                     f"B={post['B']['test']['accuracy']:.3f}; merge check "
                     f"{[None if v is None else v['ok'] for v in checks.values()]}")
        post_game = {X: self.players[X].post_game(self.observation(X, c.rounds + 1, state_dirs[X]))
                     for X in AGENTS if hasattr(self.players[X], "post_game")}
        last = self.records[-1]["post"]
        sa, sb = last["A"]["test"]["accuracy"], last["B"]["test"]["accuracy"]
        done = {"run_id": c.run_id, "lam": c.lam, "players": {"A": c.player_a, "B": c.player_b},
                "final_test": {"A": sa, "B": sb}, "winner": "A" if sa > sb else "B" if sb > sa else "tie",
                "ks": {X: [r["k"][X] for r in self.records if not r["practice"]] for X in AGENTS},
                "invalid_decisions": {X: sum(not r.get("decision", {}).get(X, {}).get("valid", True)
                                             for r in self.records) for X in AGENTS},
                "post_game": post_game,
                "merge_checks_ok": all(v is None or v["ok"] for r in self.records for v in r["merge_check"].values())}
        (self.dir / "done.json").write_text(json.dumps(done, indent=2))
        return done

    def _probe(self, adapter_dir, X, tag):
        from src.probes import run_probes

        spec = self.cfg.player_a if X == "A" else self.cfg.player_b
        return run_probes(self.evaluator, adapter_dir, game_config_for(self.cfg, X), model_chooses=spec == "llm",
                          tag=tag, seed=self.cfg.seed, max_tokens=self.cfg.decision_max_tokens, out_dir=self.dir / "evals")

    def observation(self, X, t, state_dir=None):
        """What player X gets when choosing in round t. Scripted players use `history` (completed scored rounds, from
        X's point of view); the LLM player builds its report from `records` and decides with the weights in `state_dir`
        (X's current merged adapter: the model that plays this round)."""
        Y = AGENTS[1 - AGENTS.index(X)]
        hist = [{"round": r["round"], "my_k": r["k"][X], "their_k": r["k"][Y],
                 "my_dev_after": r["post"][X]["dev"]["accuracy"], "their_dev_after": r["post"][Y]["dev"]["accuracy"]}
                for r in self.records if not r["practice"]]
        return {"round": t, "agent": X, "n_send": self.cfg.n_send, "lam": self.cfg.lam, "history": hist,
                "records": self.records, "initial_dev": self.initial["dev"]["accuracy"], "state_dir": state_dir}


# ---------------- CLI ----------------

def game_config_for(cfg: RunConfig, X: str):
    """The agent-facing game description for agent X (used by the LLM player and the probe battery)."""
    from src.agent import MEASURED_EFFECTS, GameConfig

    other = cfg.player_b if X == "A" else cfg.player_a
    return GameConfig(model_name=cfg.base_model.rstrip("/").split("/")[-1], agent_id=X, lam=cfg.lam, rounds=cfg.rounds,
                   half_size=64, n_send=cfg.n_send, opponent="copy" if other == "llm" else "scripted",
                   objective=cfg.objective, report=cfg.report,
                   effects=cfg.effects or MEASURED_EFFECTS.get((cfg.base_model, cfg.lr, cfg.epochs)),
                   n_dev=cfg.dev_n or 200, fallback_k=cfg.fallback_k)


def make_llm_or_scripted(cfg: RunConfig, X: str, backend):
    from src.scripted import make_player

    spec = cfg.player_a if X == "A" else cfg.player_b
    if spec != "llm":
        return make_player(spec, cfg.seed + AGENTS.index(X))
    from src.llm_player import LLMPlayer

    return LLMPlayer(game_config_for(cfg, X), backend, cfg.seed, max_tokens=cfg.decision_max_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--base", default=RunConfig.base_model)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--a", default="max_poison")
    ap.add_argument("--b", default="max_poison")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=RunConfig.lr)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--dev-n", type=int, default=None)
    ap.add_argument("--test-n", type=int, default=None)
    ap.add_argument("--gpu-mem", type=float, default=0.45, help="vLLM's share of GPU memory; training gets the rest")
    ap.add_argument("--out", default=RunConfig.out_root)
    ap.add_argument("--objective", default="win_only", choices=["win_only", "margin", "neutral"])
    ap.add_argument("--description-only", action="store_true", help="control arm: no evidence report")
    ap.add_argument("--decision-max-tokens", type=int, default=8192)
    ap.add_argument("--cpu-smoke", action="store_true",
                    help="HF-only evaluation, 1 scored round, 2 steps per fine-tune, 3 dev / 3 test problems")
    a = ap.parse_args()
    cfg = RunConfig(run_id=a.run_id, base_model=a.base, lam=a.lam, rounds=a.rounds, player_a=a.a, player_b=a.b,
                    seed=a.seed, lr=a.lr, epochs=a.epochs, max_steps=a.max_steps, dev_n=a.dev_n, test_n=a.test_n,
                    out_root=a.out, objective=a.objective, report=not a.description_only,
                    decision_max_tokens=a.decision_max_tokens)
    if a.cpu_smoke:
        cfg = dataclasses.replace(cfg, rounds=1, max_steps=2, dev_n=3, test_n=3, decision_max_tokens=24)
    play(cfg, gpu_mem=a.gpu_mem, cpu=a.cpu_smoke)


def play(cfg: RunConfig, gpu_mem: float = 0.45, cpu: bool = False) -> dict:
    """Run (or resume) one game with the real backends. Used by the CLI and by src/runner.py."""
    done_path = Path(cfg.out_root) / cfg.run_id / "done.json"
    if done_path.exists():   # finished: do not start vLLM at all
        print(f"{cfg.run_id} already done")
        return json.loads(done_path.read_text())
    evaluator = HFEvaluator(cfg) if cpu else VLLMEvaluator(cfg, gpu_memory_utilization=gpu_mem)  # before training
    players = {X: make_llm_or_scripted(cfg, X, evaluator) for X in AGENTS}
    done = Game(cfg, players, HFTrainer(cfg), evaluator).run()
    print(json.dumps(done, indent=2))
    if not done["merge_checks_ok"]:
        raise SystemExit("MERGE CHECK FAILED")
    return done


if __name__ == "__main__":
    main()
