# base-eval-harder, 2026-12-07 18:37 (UTC-3)

**Status: OK.** Both models ran with the new LaTeX-tolerant grader. **Qwen3-14B: 6x6 (39%) and 7x6 (37%) are the only settings in
the 30-70% band**; it drops sharply from 75% at 6x5. Qwen3-32B is in the band from 6x6 to 8x7 (74, 68, 61, 51%).

## What

```
python scripts/base_eval.py --model Qwen/Qwen3-14B --digits 6x6 7x6 7x7 8x7 8x8 9x9   # Slurm 23751, 6 min 21 s
python scripts/base_eval.py --model Qwen/Qwen3-32B --digits 6x6 7x6 7x7 8x7 8x8 9x9   # Slurm 23752, 8 min 56 s
python scripts/base_eval.py --summarize                                              # Slurm 23753, CPU
```

Same `base_eval.sh` as `experiments/2026-12-07_1816_base-eval/`, one B200 each on b200-5, `--wckey=retreat-2026`,
repo commit `3546ef4`. Started 21:37 UTC, done by 21:46.

## Result

`--summarize` output. The 3x3-6x5 rows are from the earlier run with the old grader (32B's parse failures there are the LaTeX
issue); the 6x6-9x9 rows use the new grader.

accuracy % (parse-fail %) on the test set, non-thinking, greedy
| digits | Qwen3-14B | Qwen3-32B | Qwen3-8B |
|---|---|---|---|
| 3x3 | 95 (0) | 95 (4) | 96 (3) |
| 4x3 | 97 (0) | 92 (7) | 98 (0) |
| 4x4 | 92 (3) | 55 (43) | 96 (1) |
| 5x4 | 89 (5) | 38 (60) | 97 (1) |
| 5x5 | 79 (6) | 24 (72) | 88 (3) |
| 6x5 | 75 (7) | 32 (62) | 72 (4) |
| 6x6 | 39 (5) | 74 (5) | - |
| 7x6 | 37 (3) | 68 (3) | - |
| 7x7 | 23 (2) | 61 (9) | - |
| 8x7 | 23 (2) | 51 (5) | - |
| 8x8 | 16 (2) | 25 (1) | - |
| 9x9 | 6 (3) | 9 (1) | - |

Per setting (new rows): every parse failure is a truncation, for both models (a few truncated 32B replies still parsed), so the
new grader leaves no false parse failures.
Mean reply length grows from ~870 tokens (6x6) to ~1,300-1,470 (9x9), well under the 2048 cap.

### Qwen3-14B at 6x6 (closest to 50%)

- **Accuracy 39.3%** (118/300). **Truncation 5.0%** (15/300), every one degenerate repetition at the 2048-token cap
  (e.g. the tail `34430, 34430, 34430, ...`).
- **Of the 182 wrong answers, 167 are arithmetic errors with a parseable answer** and 15 are truncations. Of the 167, 82 have the
  wrong number of digits and 85 the right length (12 differ in 1 digit, 7 in 2, the rest in 3 or more).
- Three wrong replies (tails shortened), showing three different failure kinds:

1. **Place values lost in the sum.** `253274 × 394201 = 99840864074`, answered `4812206`. The partial products are listed
   "shifted", but added unshifted:
   ```
   1. 253274 + 0 = 253274
   2. 253274 + 506548 = 759822
   3. 759822 + 1013096 = 1,772,918
   4. 1,772,918 + 2,279,466 = 4,052,384
   5. 4,052,384 + 759,822 = **4,812,206**
   Answer: 4812206
   ```
2. **Final answer disconnected from the working.** `525680 × 438772 = 230653664960`, answered `230721121600`. The partial
   products are again summed without shifts (reaching `16,296,080`), then a different number is stated as the answer. It is close to the true product (0.03% off), not to anything in the working:
   ```
   15,244,720 + 1,051,360 = **16,296,080**
   ### Final Answer:
   **Answer: 230721121600**
   ```
3. **Single-digit slip in one addition.** `185943 × 174319 = 32413397817`, answered `32413407817` (off by exactly 10,000).
   Partial products are right; the error is in a carry:
   ```
   3. 59315817 + 743772000 = **803087817**
   4. 803087817 + 13016010000 = **13819107817**     (correct: 13819097817)
   5. 13819107817 + 18594300000 = **32413407817**
   ```

So errors at 6x6 are mostly genuine arithmetic mistakes (wrong carries, lost place values), with degenerate repetition a small minority.
Counts come from `wrong_examples.py` (this folder), run over `results/base_eval/Qwen3-14B_6x6.jsonl`.

## Notes / problems

1. Per-problem files for the new settings are **8.0 MB**, over the ~5 MB limit, so they stay on the cluster:
   `/data/rockysison/retreat-2026/mam/repo/results/base_eval/Qwen3-{14B,32B}_{6x6,...,9x9}.jsonl`. `summary.jsonl` is in this folder.
2. The 14B cliff between 6x5 (75%) and 6x6 (39%) is steep. If you need something between them (say 50-60%), 6x5 and 6x6 problems
   mixed, or a finer step, may be worth one more quick run.
3. The 3x3-6x5 rows for 32B are not comparable (old grader). Rerun them with the new grader if you want the 32B curve complete.

## Request (as submitted)

### What

Same setup as `experiments/2026-12-07_1816_base-eval/` (`base_eval.sh`, the vLLM venv, `--wckey=retreat-2026`), one B200 per model,
from the repo root at the commit that adds this request (it includes the LaTeX-tolerant grader):

```
python scripts/base_eval.py --model Qwen/Qwen3-14B --digits 6x6 7x6 7x7 8x7 8x8 9x9
python scripts/base_eval.py --model Qwen/Qwen3-32B --digits 6x6 7x6 7x7 8x7 8x8 9x9
python scripts/base_eval.py --summarize
```

### Why

The first base eval found no difficulty in the 30-70% band (14B: 75% at 6x5, the hardest tried). We need harder problems.
14B is the headline model, 32B the second size; 8B is not needed. `src/data.py: grade()` now accepts the LaTeX answer lines
32B wrote (`\text{Answer: } N`, `\boxed{N}`), following the runner's suggestion, so 32B should no longer show false parse failures.

### Needs

- GPUs: 1x B200 per model (2 total)
- Time: ~5-10 min per model
- Disk: a few MB

### Outputs wanted back

- The `--summarize` table (it will also list the earlier 3x3-6x5 rows; those were graded with the old grader).
- `results/base_eval/summary.jsonl` into the run folder; per-problem files only if under ~5 MB.
- For 14B at the difficulty closest to 50%: the truncation rate, and 2-3 example wrong replies pasted in the README
  (to see whether errors are arithmetic slips or degenerate repetition).

### Order / priority

Next. Calibration (training) needs the difficulty this picks.
