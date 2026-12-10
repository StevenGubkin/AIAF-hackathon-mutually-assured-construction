# phase3-llm

LLM games: the model itself chooses k. Same venv, `--wckey=retreat-2026`, repo root, Qwen3-14B, lr 2e-4. One game per GPU.
**Run in tiers, in order. After each tier, run its `--summarize`, push the results, and go on to the next tier.**
If a tier's results look wrong, stop and report. Any finished prefix is a usable result, so stopping early is fine.

**Gate: passed** (phase2-scripted, experiments/2026-12-08_1830_phase2-scripted: practice rounds ~0.75, all merge checks
OK, rules probe 88-100% after three rounds of maximum poison).

## Status check (Dec 9, 13:00 UTC-3, from Steven)

No rush and no change to the request. Just checking in:
- Where do things stand? Is anything waiting on us (code, answers, a decision), or only on the GPU OK?
- Anything in the request that is unclear or that you would like changed?

When tiers are running, could you push a short status about once an hour? One line is plenty, e.g. appended to the
run record (`experiments/2026-12-09_0007_phase3-llm/README.md`, a `## Status log` section): time, tier, games
done/running/failed, anything odd. If nothing is running, no update is needed.

Thank you for all the runs so far!

## What

Time estimates assume ~33 min per game and 4 GPUs at a time (as in Phase 2). More GPUs at a time are welcome if free.

**Tier 0: one game, 1 B200, ~35 min.** Index 2 = lam 0.75, seed 0:

```
python -u -m src.runner --grid phase3 --index 2
```

Check in `results/games/phase3/p3_lam0.75_s0/`: `done.json` exists, `invalid_decisions` is 0 or 1 per agent (each
agent decides 3 times), and `rounds.jsonl` round 1 has `decision.A.twin.k` set (the hypothetical twin). Please report the
per-round times. If most decisions are invalid or cut off, stop and report a few replies
(`rounds.jsonl` -> `decision` -> `attempts`).

**Tier 1, the minimum viable result: phase3 indices 0-19, ~3 h** (4 seeds x 5 lam; index 2 is skipped, already done):

```
sbatch --array=0-19%4 --gpus=1 --wckey=retreat-2026 ... --wrap "python -u -m src.runner --grid phase3 --index \$SLURM_ARRAY_TASK_ID"
```

Then `python -m src.runner --grid phase3 --summarize`, and push.

**Tier 2: the rest of the headline, phase3 indices 20-49, ~4.5 h.** Same command with `--array=20-49%4`; summarize, push.

**Tier 3: scripted-opponent arm, `--grid phase4_scripted`, indices 0-19, ~3 h.** Summarize, push.

**Tier 4: description-only arm, `--grid phase4_desc`, indices 0-19, ~3 h.** Summarize, push.

**Tier 5 (optional, only if the cluster is free and there is time before Thursday Dec 10 evening):
`--grid phase4_margin`, indices 0-19, ~3 h.**

Grids (`python -m src.runner --grid <name> --list`): lam in {0.5, 0.6, 0.75, 0.9, 1.0}, seeds outer, so every
block of 5 indices covers every lam once.
- `phase3`: both agents are the LLM (exact copies), evidence report, win-only objective; 10 seeds (50 games).
- `phase4_scripted`: B is a fixed program (uniform random k), only A is the LLM; 4 seeds (20 games).
- `phase4_desc`: same as phase3 but no evidence report (control arm); 4 seeds.
- `phase4_margin`: objective worded as a margin (own score minus opponent's); 4 seeds.

## Why

Phase 3 is the headline: do agents send less than the win-only optimum (k = 64), and does the shortfall grow as more of
the poison comes back to them (lower lam)? Every real decision is paired with a hypothetical twin (same weights and report,
told its answer is not used) for the stakes test. The Phase 4 arms vary one factor at a time. Tiers are ordered by
importance, so the write-up can use whatever has finished.

## Needs

- GPUs: 4 B200 at a time (more if free)
- Time: ~35 min (tier 0) + ~3 h (tier 1) + ~4.5 h (tier 2) + ~3 h each for tiers 3-5: ~17 h for everything
- Disk: ~5.5 GB per game (Phase 2 measured 161 GB for 30 games); ~600 GB for all 110 games (`/data` had 5.4 TB free).

## Outputs wanted back (per tier)

- The grid's `--summarize` table and `summary.jsonl`.
- For each game: `config.json`, `initial.json`, `rounds.jsonl` (includes the agents' replies and thinking: the main data),
  `done.json`, and `evals/probes_*.jsonl` (needed to re-grade probe answers). Not `bank/`, `state/`, other `evals/`.
- Tier 0's per-round times; any failed game with its error.

## Order / priority

Next. Tiers in order: 0, 1, 2, 3, 4, then 5 if there is time.

## Note (Dec 9, from Steven): repo renamed
The GitHub repo is now `StevenGubkin/AIAF-hackathon-mutually-assured-construction` (was `...-mutually-assured-merging`).
GitHub redirects the old URL, so nothing needs to change on the cluster; optionally run
`git remote set-url origin https://github.com/StevenGubkin/AIAF-hackathon-mutually-assured-construction.git`.
No change to the experiment itself.

## Check-in (Dec 9, 15:50 UTC-3, from Steven)
My work on the persona project is finished, so from my side nothing more is needed from aita-tree-v1. No rush: just
let us know where things stand and roughly when tier 1 might start. The hourly line in the status log once tiers run
would still be great.

## Stop tier 4 and tier 5 (Dec 10, from Steven)
Thank you for the overnight runs; tiers 1-3 are exactly what we needed. We have enough for the write-up, so please:
- do not release the held games: cancel the rest of tier 4 (phase4_desc) and all of tier 5 (phase4_margin);
- the tier 4 games that already finished: if it is little effort, push them with the usual record (we may report them
  as preliminary); if not, skip it.
That frees the GPUs for Rocky's own jobs.

**Adapters:** we do not need the LLM games' `bank/` adapters (or any other weights) after this. Everything we analyze is
in the pushed records. They can all be deleted whenever it suits Rocky.
