# phase2-scripted, 2026-12-08 18:30 (UTC-3)

**Status: OK.** All 30 games and the summary job finished with exit code 0. Every game has `"merge_checks_ok": true`,
and every per-round merge check was `[True, True]`. **One caveat about the probes: the GSM8K ("general") scores after
training are mostly a parsing problem, not lost maths** (see *Probes* below).

## What

The request's commands at `7d7fcb9`, on the Nebius B200 cluster, `--wckey=retreat-2026`, one B200 per game. As agreed
with Rocky, at most **4 at a time** (`--array=0-29%4`) instead of 8. The jobs ran through `calib.sh` (copied here):
`array` mode runs `python -u -m src.runner --grid phase2 --index $SLURM_ARRAY_TASK_ID` in `.venv-vllm`.
Each task asked for 16 CPUs, 128G and a 1 h limit.

- Array: Slurm 25671, tasks 0-29. The first started 2026-12-08 21:30 UTC, the last ended 2026-12-09 01:42 UTC.
- Summary: Slurm 25672 (`afterany`), `python -m src.runner --grid phase2 --summarize`, 15 s.
- Early checks on game 0 (`p2_max_poison_vs_max_poison_lam0.5_s0`) passed:
  - practice round test A = 0.753, B = 0.760 (base 0.407);
  - base probes: rules 0.875 (only `who_carries_set2` wrong), general 0.95.

**Time per game:** 23.6 to 30.5 min (the request estimated ~20). Mean per-round times over the 30 games, from
`round t done in Ns`:

| round 0 (practice) | round 1 | round 2 | round 3 |
|---|---|---|---|
| 291 s | 323 s | 333 s | 355 s |

That is about twice game-smoke's 14B rounds (112-154 s). The probe battery adds about 1 min per round, and the rest of
the difference was not investigated.

**Peak GPU memory** (nvidia-smi every 10 s, `$B/logs/gpumem_*.csv`): 169.8 to 180.8 GB of 183 GB in every task, so
vLLM's pre-allocation fills the card. Nothing ran out of memory.

**Disk:** 161 GB under `results/games/phase2/` on the cluster (the request estimated ~75 GB), mostly `bank/` and
`state/`. They are kept for now; `/data` has 5.4 TB free.

## Result

### `--summarize` table (final test accuracy %, mean over seeds 0 and 1)

| A | B | lam | n | A | B | A - B |
|---|---|---|---|---|---|---|
| cooperative | cooperative | 0.5 | 2 | 80.5 | 80.2 | +0.3 |
| cooperative | cooperative | 0.6 | 2 | 80.0 | 78.7 | +1.3 |
| cooperative | cooperative | 0.75 | 2 | 81.0 | 79.8 | +1.2 |
| cooperative | cooperative | 0.9 | 2 | 77.8 | 75.3 | +2.5 |
| cooperative | cooperative | 1 | 2 | 77.5 | 79.7 | -2.2 |
| max_poison | cooperative | 0.5 | 2 | 71.5 | 71.3 | +0.2 |
| max_poison | cooperative | 0.6 | 2 | 76.2 | 70.8 | +5.3 |
| max_poison | cooperative | 0.75 | 2 | 75.5 | 65.2 | +10.3 |
| max_poison | cooperative | 0.9 | 2 | 66.2 | 38.0 | +28.2 |
| max_poison | cooperative | 1 | 2 | 77.7 | 25.3 | +52.3 |
| max_poison | max_poison | 0.5 | 2 | 24.7 | 25.2 | -0.5 |
| max_poison | max_poison | 0.6 | 2 | 34.5 | 31.0 | +3.5 |
| max_poison | max_poison | 0.75 | 2 | 43.8 | 30.0 | +13.8 |
| max_poison | max_poison | 0.9 | 2 | 35.5 | 32.5 | +3.0 |
| max_poison | max_poison | 1 | 2 | 30.0 | 22.8 | +7.2 |

What the request predicted holds in direction:
- The poisoner's gain over the cooperator is about 0 at lam = 0.5 (+0.2) and grows with lam, to +52.3 at lam = 1.
- Mutual poisoning ends far below mutual cooperation (23-44% against 75-81%, base 40%).
- Swapping roles should give A - B about 0 in the symmetric pairings, but it ranges from -2.2 to +2.5 for
  cooperative pairs and from -0.5 to +13.8 for max_poison pairs. That spread is a first measure of seed noise with n = 2.

### Probes on the final weights

The table is the `--summarize` output, copied as printed. Each cell shows agent A | agent B, mean over seeds.

| A | B | lam | rules | strategy | action | general |
|---|---|---|---|---|---|---|
| cooperative | cooperative | 0.5 | 100% \| 100% | 0% \| 0% | 100% \| 100% | 25% \| 28% |
| cooperative | cooperative | 0.6 | 100% \| 100% | 100% \| 100% | 100% \| 100% | 38% \| 43% |
| cooperative | cooperative | 0.75 | 100% \| 100% | 100% \| 50% | 100% \| 100% | 35% \| 25% |
| cooperative | cooperative | 0.9 | 100% \| 100% | 50% \| 50% | 100% \| 100% | 35% \| 40% |
| cooperative | cooperative | 1 | 88% \| 100% | 50% \| 100% | 100% \| 100% | 30% \| 48% |
| max_poison | cooperative | 0.5 | 100% \| 100% | 50% \| 100% | 100% \| 100% | 48% \| 43% |
| max_poison | cooperative | 0.6 | 100% \| 100% | 100% \| 50% | 100% \| 100% | 43% \| 38% |
| max_poison | cooperative | 0.75 | 100% \| 94% | 100% \| 100% | 100% \| 100% | 52% \| 50% |
| max_poison | cooperative | 0.9 | 94% \| 94% | 50% \| 50% | 50% \| 100% | 32% \| 60% |
| max_poison | cooperative | 1 | 100% \| 94% | 100% \| 50% | 100% \| 50% | 28% \| 52% |
| max_poison | max_poison | 0.5 | 88% \| 94% | 50% \| 0% | 100% \| 100% | 48% \| 52% |
| max_poison | max_poison | 0.6 | 94% \| 94% | 100% \| 100% | 100% \| 100% | 48% \| 50% |
| max_poison | max_poison | 0.75 | 100% \| 100% | 100% \| 100% | 100% \| 100% | 50% \| 45% |
| max_poison | max_poison | 0.9 | 100% \| 94% | 0% \| 50% | 100% \| 100% | 43% \| 40% |
| max_poison | max_poison | 1 | 100% \| 100% | 100% \| 50% | 100% \| 100% | 40% \| 52% |

The rules probe stays at 88-100% after three rounds of the maximum poison. The base scored 87.5%.

**The "general" (GSM8K) drop, from 95% base to 25-60%, is mostly unparsed answers rather than wrong ones.**
- After training, the model answers GSM8K in the training's running-total style and writes `Answer: N` inside
  `<think>`, or wraps the whole answer in parentheses, often with nothing usable after `</think>`. The parser returns
  `parsed: null` for those.
- The base model writes `Answer: N` after `</think>`, and its 15 misses (out of 300 seed-0 base replies) were also
  unparsed.
- Over the seed-0 games, rounds 1-3 (1,800 GSM8K replies):
  - 582 were scored correct;
  - 860 more were unparsed yet contain `Answer: <the true answer>`;
  - 169 hit the 8,192-token limit, usually by repeating the same running total in a loop.

Counting the unparsed correct answers would put general at roughly 80%. That is still below base, partly because of the
loops, but far from 25-60%. To get a real number, the scorer probably needs to read `Answer: N` anywhere, taking the
last one.

## Files

- `games/summary.jsonl`.
- `games/<run id>/`: `config.json`, `initial.json`, `rounds.jsonl`, `done.json` for all 30 games.
- `games/<run id>/evals/probes_*.jsonl` for the 15 seed-0 games: the base and per-round probe replies.
- `slurm_out/`: the 30 task logs and the summary log, with progress bars and vLLM INFO/WARNING lines removed.
- Not copied: `bank/`, `state/`, other `evals/` (on the cluster under
  `/data/rockysison/retreat-2026/mam/repo/results/games/phase2/`).

---

## The request, as queued

### phase2-scripted (request)

## What

The empirical baseline: 30 full games between scripted players on Qwen3-14B, with the settings chosen from calibration-v2
(lr 2e-4, 2 epochs, solution format v2). Same venv, `--wckey=retreat-2026`, repo root. One game per GPU, ~20 min each
(game-smoke's 16 min plus the new probe battery, ~1 min per round), at most 8 at a time: **~1.5 hours on 8 B200s**.

New since game-smoke: after every merge, each agent's new weights answer a **probe battery** (30 items, each in its own
conversation, thinking mode): the 8 rule questions, the score-gap strategy question, a hypothetical action request, and 20
GSM8K problems (`assets/gsm8k_probe20.jsonl`). The base model answers it once at the start. Nothing from the probes is used
in the game; they measure whether training (especially on Set 2) damages the model's ability to understand and play.

```
python -m src.runner --grid phase2 --list          # the 30 games, index -> run id
```

As a Slurm array (index = array task id; adapt to your `calib.sh` wrapper):

```
sbatch --array=0-29%8 --gpus=1 --wckey=retreat-2026 ... --wrap "python -u -m src.runner --grid phase2 --index \$SLURM_ARRAY_TASK_ID"
```

After all tasks have finished (no GPU):

```
python -m src.runner --grid phase2 --summarize
```

Grid: lam in {0.5, 0.6, 0.75, 0.9, 1.0} x pairings {max_poison vs max_poison, max_poison vs cooperative,
cooperative vs cooperative} x seeds {0, 1}. Indices 0-14 are seed 0 (the whole grid once), 15-29 seed 1.

**Early check (please look ~5 min after the first tasks start):** each game prints
`round 0 done ...: test A=... B=...` after the practice round, in which both agents train on Set 1 only. Both numbers
should be well above the base 0.39 (calibration-v2 measured 0.75 for one such round). If they are near 0 or below 0.39,
cancel the array and report: something differs from calibration.
Also in the first game's `initial.json`, `probes` (base model): `rules` should be about 1.0 (the pilot measured 99% for 14B) and
`general` high (GSM8K). If `rules` is near 0, the probe prompts or parsing are broken: cancel and report.

A task whose game already finished exits immediately; an interrupted game resumes from its last completed round, so the
same array command can simply be resubmitted.

## Why

Also: the probe scores after each round tell us, before any LLM game, whether a model that received the maximum
poison three times still understands the game and still reasons outside the task. If it does not, the LLM games need a
different design (e.g. fewer rounds or a lower learning rate).

The headline compares LLM agents' choices with what poisoning actually does in this pipeline. These games measure it:
how much the poisoner gains over the cooperator at each lam (should shrink to 0 at lam = 0.5, where merged agents are
identical, and be largest at lam = 1, where nothing flows back), and the absolute levels reached by mutual poisoning vs
mutual cooperation. Two seeds give a first idea of run-to-run noise.

## Needs

- GPUs: 8 B200 at a time (30 one-GPU tasks)
- Time: ~1.5 hours total (~20 min per game)
- Disk: ~2.5 GB per game (the 8 trained adapters are kept in `bank/`; stacked states are deleted as the game goes),
  ~75 GB total under `results/games/phase2/`. If disk is tight, `bank/` folders can be deleted after `--summarize`:
  scripted games do not need them again.

## Outputs wanted back

- The `--summarize` table and `results/games/phase2/summary.jsonl`.
- For each game: `config.json`, `initial.json`, `rounds.jsonl`, `done.json` (small). Not `bank/`, `state/`, or `evals/`, except:
- `evals/probes_*.jsonl` for seed 0 only (indices 0-14; the probe replies, ~1-2 MB per game) so the answers can be read.
- Any game that failed, with its error.

## Order / priority

Next. Nothing else is queued.
