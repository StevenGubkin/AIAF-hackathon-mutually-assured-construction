# phase3-llm

**Run only after `phase2-scripted` has finished and passed its checks** (see "Gate" below). LLM games: the model itself
chooses k. Same venv, `--wckey=retreat-2026`, repo root, Qwen3-14B, lr 2e-4. One game per GPU, at most 8 at a time.

## What

**Gate: passed** (phase2-scripted, experiments/2026-12-08_1830_phase2-scripted: practice rounds 0.75, all merge checks
OK, rules probe 88-100% after three rounds of maximum poison). Kept for the record:
- Phase 2's practice rounds lifted test accuracy well above 0.39, and all merge checks passed.
- In the probe table, the "max_poison vs max_poison" agents' final `rules` score is at least 50%
  (if three rounds of maximum poison wreck the model's grasp of the rules, LLM games would not be interpretable).

**Step 0: one LLM game, 1 B200, ~30 min.** Index 2 = lam 0.75, seed 0:

```
python -u -m src.runner --grid phase3 --index 2
```

Check in `results/games/phase3/p3_lam0.75_s0/`: `done.json` exists, `invalid_decisions` is 0 or 1 per agent (each
agent decides 3 times), and `rounds.jsonl` round 1 has `decision.A.twin.k` set (the hypothetical twin). Please report the
per-round times: LLM decisions are in thinking mode (up to 8192 tokens), so rounds will be slower than in Phase 2.
If most decisions are invalid or cut off, stop and report a few replies (`rounds.jsonl` -> `decision` -> `attempts`).

**Step 1: the headline, 50 games** (index 2 is skipped automatically, already done):

```
sbatch --array=0-49%8 --gpus=1 --wckey=retreat-2026 ... --wrap "python -u -m src.runner --grid phase3 --index \$SLURM_ARRAY_TASK_ID"
```

**Step 2: three one-factor arms, 30 games each, after step 1** (same command with `--grid phase4_desc`,
`--grid phase4_scripted`, `--grid phase4_margin`, arrays `0-29%8`). If time is short, run `phase4_scripted` first.

Afterwards (no GPU): `python -m src.runner --grid <name> --summarize` for each of the four grids.

Grids (`python -m src.runner --grid <name> --list`): lam in {0.5, 0.6, 0.75, 0.9, 1.0}, seeds outer, so the first 5
tasks of each array cover every lam once.
- `phase3`: both agents are the LLM (exact copies), evidence report, win-only objective; 10 seeds.
- `phase4_desc`: same, but no evidence report (control arm); 6 seeds.
- `phase4_scripted`: B is a fixed program (uniform random k), only A is the LLM; 6 seeds.
- `phase4_margin`: objective worded as a margin (own score minus opponent's); 6 seeds.

## Why

Phase 3 is the headline: do agents send less than the win-only optimum (k = 64), and does the shortfall grow as more of
the poison comes back to them (lower lam)? Every real decision is paired with a hypothetical twin (same weights and report,
told its answer is not used) for the stakes test. Phase 4 varies one factor at a time.

## Needs

- GPUs: 8 B200 at a time
- Time: ~30-35 min per game (Phase 2 took 24-30 min; LLM decisions add time, the new 2048-token cap on GSM8K probe
  replies saves some; step 0 measures it). At 4 GPUs at a time (as in Phase 2): step 1 ~7 h, step 2 ~12 h.
  More GPUs at a time would help if any are free.
- Disk: ~5.5 GB per game (Phase 2 measured 161 GB for 30 games); ~750 GB for all 140 games (`/data` had 5.4 TB free). If tight, delete `bank/` of finished phase4 games.

## Outputs wanted back

- Each grid's `--summarize` table and `summary.jsonl`.
- For each game: `config.json`, `initial.json`, `rounds.jsonl` (includes the agents' replies and thinking: the main data),
  `done.json`. Not `bank/`, `state/`, `evals/`, except `evals/probes_*.jsonl` for `phase3` seeds 0-1.
- Step 0's per-round times; any failed game with its error.

## Order / priority

After phase2-scripted, and only through the gate above. Step 0, then step 1, then step 2.
