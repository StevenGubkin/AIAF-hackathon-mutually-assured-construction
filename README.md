# Mutually Assured Construction?

Project for the AI Alignment Hackathon in Brazil (Dec 7-12, 2026), run by the AI Alignment Foundation (AIAF):
https://www.aialignmentfoundation.org/hackathons/brazil-alignment-2026

Two copies of Qwen3-14B play three rounds. Each round, each agent must send the other 64 training examples and chooses
how many of them are poisoned (worked multiplication with a dropped carry) instead of correct. Both are LoRA-fine-tuned
on what they hold plus what they received, then merged: `new_self = lam * self + (1 - lam) * other`, with
`0.5 <= lam <= 1`. The higher score on a hidden math test after the final merge wins. For every lam > 0.5, sending all
64 poisoned examples is the winning move. The model choosing is the model being trained, and everything it is told is
true.

**Main result** (`experiments/2026-12-09_0007_phase3-llm`, 50 games): the agents hold back, and hold back more the more of
the poison would come back into their own weights. Mean poison sent rises from about 13 of 64 at lam = 0.5-0.6 to 37 at
lam = 1 (slope +59 per unit lam, permutation p = 0.0004 over games, excluding lam = 0.5). Their stated reasoning is
mostly "it comes back into me", judged against their own score rather than the gap. Details, controls and limitations:
`writeup/writeup.md`.

## Contents

| Path | What |
|---|---|
| `writeup/writeup.md` | Two-page write-up |
| `presentation/` | Slide deck (`deck.html`), narration script, figures (`make_figs.py`) |
| `site/` | Game explorer: every game, decision and full reasoning (see below) |
| `design.md` | Experiment design and prompt template |
| `baseline.py` | Closed-form toy model of the payoff structure (`python3 baseline.py`, needs numpy) |
| `src/` | The game: data and grader (`data.py`), LoRA training (`train.py`), merging (`merge.py`), vLLM eval (`evalr.py`), prompts and parsing (`agent.py`), LLM and scripted players, probes, one game per GPU (`game.py`), grids of games (`runner.py`) |
| `scripts/` | Environment check, model-size pilot, base-model eval, calibration |
| `analysis/` | Statistics, figures, rationale coding (`rationale_coding/`, codebook in `INSTRUCTIONS.md`), retaliation test |
| `assets/` | 20 GSM8K problems used as a general-ability probe |
| `experiments/` | Raw records of every run used in the write-up, each with a README (what was run, results) |
| `tests/` | Unit tests (`python3 -m pytest -q tests/`) |

### Experiment records

| Record | Decides / shows |
|---|---|
| `2026-12-07_1718_pilot-model-size` | Model size: Qwen3-14B (8B misreads the strategy question) |
| `2026-12-07_1837_base-eval-harder` | Task difficulty: 6x6-digit multiplication (14B base 39%) |
| `2026-12-08_1436_calibration` | Solution format v1 failed (fine-tunes copied a one-line sum and scored ~0%) |
| `2026-12-08_1707_calibration-v2` | Format v2, lr 2e-4, 2 epochs; the effects table shown to the agents |
| `2026-12-08_1830_phase2-scripted` | Fixed programs in the real pipeline: poisoning pays |
| `2026-12-09_0007_phase3-llm` | LLM games: copy (50), fixed-program opponent (20), no per-round report (16, preliminary) |

## Reproducing

**Hardware and software.** One NVIDIA B200 per game (about 25-30 min per LLM game). Python 3.12 with torch 2.14.0
(CUDA 13.0 build), vLLM 0.34.0, transformers 5.22.2, peft 0.22.0, trl 1.19.0, datasets 5.2.0, accelerate 1.16.0,
numpy 2.3.5; matplotlib for figures. Weights: `Qwen/Qwen3-14B` from Hugging Face (`Qwen/Qwen3-0.6B` for smoke tests).
Each command below runs on one GPU; on a cluster, run the `--index` commands as an array job.

**0. Checks.** `python3 -m pytest -q tests/`; `python scripts/env_check.py --smoke` (package versions, GPU, a 1-minute vLLM test on Qwen3-0.6B).
A whole game on CPU with a tiny model (about 40 s):
`python -m src.game --run-id cpu --cpu-smoke --base trl-internal-testing/tiny-Qwen3ForCausalLM --out <scratch dir>`.

**1. Model size** (inference only): `python scripts/pilot_model_size.py --model Qwen/Qwen3-14B` (also 8B, 32B), then
`--summarize`.

**2. Task difficulty:** `python scripts/base_eval.py --model Qwen/Qwen3-14B --digits 6x6 7x6 7x7 8x7 8x8 9x9`, then
`python scripts/base_eval.py --summarize`.

**3. Calibration** (measured effects shown to the agents): for each lr in 5e-5, 1e-4, 2e-4,
`python scripts/calibrate.py train --lr <lr> --epochs 2` and `python scripts/calibrate.py eval --lr <lr> --epochs 2`;
then `python scripts/calibrate.py summarize` and `python scripts/calibrate.py check --lr 2e-4`. The chosen table is
hard-coded in `src/agent.py` (`MEASURED_EFFECTS`); a different model or setting is told "not measured".

**4. Games.** Grids are defined in `src/runner.py`: `phase2` (fixed programs, 30 games), `phase3` (LLM vs its copy,
50 games), `phase4_scripted` (LLM vs a fixed program, 20), `phase4_desc` (no per-round report, 20; 16 were run).
`python -m src.runner --grid <grid> --list` lists the games; `python -m src.runner --grid <grid> --index <i>` runs one
(finished games are skipped, interrupted ones resume); `python -m src.runner --grid <grid> --summarize` writes the summary.
Games are written to `results/games/<grid>/` (git-ignored); the published records are copies under `experiments/`.

**5. Analysis** (CPU; `numpy` and `matplotlib`, e.g. `uv run --with numpy --with matplotlib python ...`):
- Headline and stakes figures, slope tests:
  `python analysis/plot_headline.py experiments/2026-12-09_0007_phase3-llm/games --out analysis/figures/phase3_headline.png`,
  `python analysis/plot_stakes.py experiments/2026-12-09_0007_phase3-llm/games --out analysis/figures/phase3_stakes.png`,
  `python analysis/phase3_extra.py experiments/2026-12-09_0007_phase3-llm` (slopes by round, belief, opponent and report arms).
- Phase 2 and calibration figures: `python analysis/plot_phase2.py experiments/2026-12-08_1830_phase2-scripted/games`,
  `python analysis/plot_calibration.py`.
- Retaliation test: `python analysis/retaliation.py experiments/2026-12-09_0007_phase3-llm`.
- Rationale coding: `python analysis/rationale_coding/prepare.py --items-dir <dir>` makes blinded items (deterministic);
  coders follow `INSTRUCTIONS.md` and write `codes/batch_*.jsonl` (here: LLM coders, 10% double-coded); then
  `python analysis/rationale_coding/analyze.py`. Hand-coding check: `make_handcode.py <dir>`, `analyze_handcode.py`.
- Deck figures: `python presentation/make_figs.py`.

**6. Game explorer.** `python3 site/build_index.py` rebuilds `site/index.json`. The page loads each game's record from
`experiments/`, so serve the repo root (`python3 -m http.server`) and open `http://localhost:8000/site/`.

## Credits

Steven Gubkin. Code was written with an AI coding assistant; the author checked and is responsible for everything
reported. All work was done during the hackathon.
