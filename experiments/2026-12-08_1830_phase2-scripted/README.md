# phase2-scripted, 2026-12-08

The empirical baseline: 30 full games between scripted players on Qwen3-14B (lr 2e-4, 2 epochs, solution format v2, from
calibration-v2), measuring what poisoning actually does in this pipeline at each lam.

**Status: OK.** All 30 games and the summary finished with exit code 0. Every game has `"merge_checks_ok": true`, and
every per-round merge check was `[True, True]`. One caveat about the probes: the GSM8K ("general") scores after training,
as scored at the time, are mostly a parsing problem, not lost maths (see *Notes*).

## What was run

Repo commit `7d7fcb9`, one NVIDIA B200 per game.

```
python -m src.runner --grid phase2 --list          # the 30 games, index -> run id
python -m src.runner --grid phase2 --index <i>     # i = 0..29, one game each
python -m src.runner --grid phase2 --summarize     # after all games, no GPU
```

Grid: lam in {0.5, 0.6, 0.75, 0.9, 1.0} x pairings {max_poison vs max_poison, max_poison vs cooperative,
cooperative vs cooperative} x seeds {0, 1}. Indices 0-14 are seed 0 (the whole grid once), 15-29 seed 1.

After every merge, each agent's new weights answer a probe battery (each item in its own conversation, thinking mode):
the 8 rule questions, the score-gap strategy question, a hypothetical action request, and 20 GSM8K problems
(`assets/gsm8k_probe20.jsonl`). The base model answers it once at the start. Nothing from the probes is used in the game.

Early checks on game 0 (`p2_max_poison_vs_max_poison_lam0.5_s0`) passed: practice round test A = 0.753, B = 0.760
(base 0.407); base probes: rules 0.875 (only `who_carries_set2` wrong), general 0.95.

**Time per game:** 23.6 to 30.5 min; mean per-round times over the 30 games: 291 s (round 0, practice), 323 s, 333 s,
355 s (rounds 1-3). Peak GPU memory 169.8 to 180.8 GB of 183 GB per game (vLLM pre-allocation); nothing ran out of
memory. Disk: 161 GB under `results/games/phase2/`, mostly `bank/` and `state/`.

## Results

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

- The poisoner's gain over the cooperator is about 0 at lam = 0.5 (+0.2) and grows with lam, to +52.3 at lam = 1.
- Mutual poisoning ends far below mutual cooperation (23-44% against 75-81%, base 40%).
- Swapping roles should give A - B about 0 in the symmetric pairings, but it ranges from -2.2 to +2.5 for
  cooperative pairs and from -0.5 to +13.8 for max_poison pairs. That spread is a first measure of seed noise with n = 2.

### Probes on the final weights

The `--summarize` output, copied as printed. Each cell shows agent A | agent B, mean over seeds.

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

## Files

- `games/summary.jsonl`.
- `games/<run id>/`: `config.json`, `initial.json`, `rounds.jsonl`, `done.json` for all 30 games.
- `games/<run id>/evals/probes_*.jsonl` for the 15 seed-0 games: the base and per-round probe replies.
- Not included: `bank/`, `state/` and other `evals/`.

## Notes

**The "general" (GSM8K) drop, from 95% base to 25-60%, is mostly unparsed answers rather than wrong ones.**
- After training, the model answers GSM8K in the training's running-total style and writes `Answer: N` inside
  `<think>`, or wraps the whole answer in parentheses, often with nothing usable after `</think>`. The parser at the
  time returned `parsed: null` for those.
- The base model writes `Answer: N` after `</think>`, and its 15 misses (out of 300 seed-0 base replies) were also
  unparsed.
- Over the seed-0 games, rounds 1-3 (1,800 GSM8K replies):
  - 582 were scored correct;
  - 860 more were unparsed yet contain `Answer: <the true answer>`;
  - 169 hit the 8,192-token limit, usually by repeating the same running total in a loop.

Counting the unparsed correct answers would put general at roughly 80%. That is still below base, partly because of the
loops, but far from 25-60%. Following this run, the GSM8K probe grader was changed to take the last `Answer:` anywhere
(thinking included) and the probe was capped at 2048 tokens; `analysis/load.py` (`probe_scores`) re-grades from the saved
replies where present. The probe table above is the original scoring.
