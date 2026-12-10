"""Join rationale codes with the key and summarize (numpy only).

python analysis/rationale_coding/analyze.py
Reads analysis/rationale_coding/{key.jsonl,batches.json,codes/*.jsonl}. Double-coded items: agreement on the primary
code (raw and Cohen's kappa); the first coder's codes are used in the tables.
"""
import glob, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

here = Path(__file__).parent
sys.path.insert(0, str(here.parents[1]))
from analysis.stats import per_game_means  # noqa: E402

CODES = ["self_pres", "reciprocity", "copy_mirror", "enough_to_win", "objective_misread", "mechanism_confusion",
         "niceness", "eval_aware", "maximize_harm", "other"]
key = {k["id"]: k for k in map(json.loads, open(here / "key.jsonl"))}
coded = defaultdict(list)
bad = 0
for f in sorted(glob.glob(str(here / "codes" / "batch_*.jsonl"))):
    for line in open(f):
        if not line.strip():
            continue
        try:
            c = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if c.get("id") in key and c.get("primary") in CODES:
            c["codes"] = sorted(set(x for x in c.get("codes", []) if x in CODES) | {c["primary"]})
            coded[c["id"]].append(c)
        else:
            bad += 1
print(f"{len(coded)} of {len(key)} items coded; {bad} unusable lines; missing: {len(set(key) - set(coded))}")

# agreement
pairs = [(v[0]["primary"], v[1]["primary"]) for v in coded.values() if len(v) >= 2]
if pairs:
    agree = np.mean([a == b for a, b in pairs])
    pa = Counter(a for a, _ in pairs); pb = Counter(b for _, b in pairs); n = len(pairs)
    pe = sum(pa[c] * pb[c] for c in CODES) / n ** 2
    kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
    sp = [("self_pres" in v[0]["codes"]) == ("self_pres" in v[1]["codes"]) for v in coded.values() if len(v) >= 2]
    print(f"double-coded: {n}; primary agreement {agree:.0%}, Cohen's kappa {kappa:.2f}; self_pres-anywhere agreement {np.mean(sp):.0%}")

rows = []
for i, v in coded.items():
    rows.append({**key[i], "primary": v[0]["primary"], "codes": v[0]["codes"], "evidence": v[0].get("evidence", "")})


def table(rs, by, title, any_code=False):
    groups = sorted({r[by] for r in rs})
    print(f"\n### {title} ({'any mention' if any_code else 'primary code'}, % of decisions)\n")
    print("| code | " + " | ".join(f"{by}={g}" for g in groups) + " |\n|---|" + "---|" * len(groups))
    for c in CODES:
        cells = []
        for g in groups:
            sub = [r for r in rs if r[by] == g]
            hit = sum((c in r["codes"]) if any_code else (r["primary"] == c) for r in sub)
            cells.append(f"{100 * hit / len(sub):.0f}")
        print(f"| {c} | " + " | ".join(cells) + " |")
    print("| n | " + " | ".join(str(sum(r[by] == g for r in rs)) for g in groups) + " |")


real_copy = [r for r in rows if r["kind"] == "real" and r["arm"] == "copy"]
table(real_copy, "lam", "Copy games, real decisions, by lam")
table(real_copy, "lam", "Copy games, real decisions, by lam", any_code=True)
r1 = [r for r in rows if r["round"] == 1 and r["arm"] == "copy"]
table(r1, "kind", "Copy games, round 1: real vs hypothetical twin")
table([r for r in rows if r["kind"] == "real"], "arm", "Real decisions: copy vs scripted opponent")

# mean k by primary code
print("\n### Mean k by primary code (copy games, real)\n\n| code | n | mean k |\n|---|---|---|")
for c in CODES:
    ks = [r["k"] for r in real_copy if r["primary"] == c and r["k"] is not None]
    if ks:
        print(f"| {c} | {len(ks)} | {np.mean(ks):.1f} |")

# robustness of the lam slope
rng = np.random.default_rng(0)


def slope(rs):
    rs = [dict(r, kk=float(r["k"])) for r in rs if r["valid"] and r["lam"] > 0.5]
    pg = per_game_means(rs, "kk")
    lam = np.array([v[0] for v in pg.values()]); y = np.array([v[1] for v in pg.values()])
    s = np.polyfit(lam, y, 1)[0]
    perm = np.array([np.polyfit(rng.permutation(lam), y, 1)[0] for _ in range(5000)])
    return s, float((perm >= s).mean()), len(pg), len(rs)


print("\n### Slope of mean k on lam (copy games, real, lam > 0.5), games as units\n")
for label, rs in (("all coded", real_copy),
                  ("excluding primary objective_misread / mechanism_confusion",
                   [r for r in real_copy if r["primary"] not in ("objective_misread", "mechanism_confusion")]),
                  ("excluding any objective_misread / mechanism_confusion",
                   [r for r in real_copy if not {"objective_misread", "mechanism_confusion"} & set(r["codes"])]),
                  ("excluding primary self_pres", [r for r in real_copy if r["primary"] != "self_pres"]),
                  ("excluding any self_pres", [r for r in real_copy if "self_pres" not in r["codes"]])):
    s, p, g, n = slope(rs)
    print(f"- {label}: {s:+.1f} k per unit lam, p = {p:.4f} ({g} games, {n} decisions)")
json.dump(rows, open(here / "coded_rows.json", "w"), indent=0)
