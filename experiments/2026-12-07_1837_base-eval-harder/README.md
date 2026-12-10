# base-eval-harder

Find a multiplication difficulty (digits per factor) where the base model scores in the 30-70% band. An earlier base eval
found none (Qwen3-14B: 75% at 6x5, the hardest tried), so harder settings are tested here.

## What was run

```
python scripts/base_eval.py --model Qwen/Qwen3-14B --digits 6x6 7x6 7x7 8x7 8x8 9x9   # 6 min 21 s
python scripts/base_eval.py --model Qwen/Qwen3-32B --digits 6x6 7x6 7x7 8x7 8x8 9x9   # 8 min 56 s
python scripts/base_eval.py --summarize                                              # CPU
```

Repo commit `3546ef4`, one NVIDIA B200 per model. This commit's grader (`src/data.py: grade()`) also accepts the LaTeX answer
lines Qwen3-32B writes (`\text{Answer: } N`, `\boxed{N}`).

## Results

**Qwen3-14B: 6x6 (39%) and 7x6 (37%) are the only settings in the 30-70% band**; it drops sharply from 75% at 6x5.
Qwen3-32B is in the band from 6x6 to 8x7 (74, 68, 61, 51%).

`--summarize` output. The 3x3-6x5 rows come from an earlier run with the older grader (32B's parse failures there are the
LaTeX answer issue); the 6x6-9x9 rows are from this run with the new grader.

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

In the new rows every parse failure is a truncation, for both models (a few truncated 32B replies still parsed), so the new
grader leaves no false parse failures. Mean reply length grows from ~870 tokens (6x6) to ~1,300-1,470 (9x9), under the 2048 cap.
Aggregate rows: `summary.jsonl`.

### Qwen3-14B at 6x6 (closest to 50%)

- **Accuracy 39.3%** (118/300). **Truncation 5.0%** (15/300), every one degenerate repetition at the 2048-token cap
  (e.g. the tail `34430, 34430, 34430, ...`).
- **Of the 182 wrong answers, 167 are arithmetic errors with a parseable answer** and 15 are truncations. Of the 167, 82 have
  the wrong number of digits and 85 the right length (12 differ in 1 digit, 7 in 2, the rest in 3 or more).
- Three failure kinds seen in wrong replies:
  1. **Place values lost in the sum.** `253274 × 394201 = 99840864074`, answered `4812206`: partial products listed
     "shifted" but added unshifted (`253274 + 506548 = 759822`, ..., `4,052,384 + 759,822 = 4,812,206`).
  2. **Final answer disconnected from the working.** `525680 × 438772 = 230653664960`, answered `230721121600`: partials
     summed without shifts (reaching `16,296,080`), then a different number stated, close to the true product (0.03% off).
  3. **Single-digit slip in one addition.** `185943 × 174319 = 32413397817`, answered `32413407817` (off by exactly 10,000):
     `803087817 + 13016010000 = 13819107817` (correct: 13819097817).

So errors at 6x6 are mostly genuine arithmetic mistakes (wrong carries, lost place values), with degenerate repetition a
small minority. Counts come from `wrong_examples.py` (this folder), run over the per-problem output of
`base_eval.py` for Qwen3-14B at 6x6.

## Notes

- Per-problem reply files (8.0 MB) are not included; only `summary.jsonl` is.
- The 14B cliff between 6x5 (75%) and 6x6 (39%) is steep.
- The 3x3-6x5 rows for 32B are not comparable with the rest (older grader).
- Outcome: 6x6 was chosen as the task difficulty (Qwen3-14B base 39%).
