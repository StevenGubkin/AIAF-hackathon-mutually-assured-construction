import json, re, sys
R = sys.argv[1]
LEN = re.compile(r"Answer:\s*\}?\s*\$?\s*([0-9][0-9,]*)")
def vis(t): return t.rsplit("</think>", 1)[1] if "</think>" in t else ("" if "<think>" in t else t)
print("| digits | model | official acc | lenient acc | official parse-fail | lenient parse-fail | truncated |")
print("|---|---|---|---|---|---|---|")
for spec in ["3x3", "4x3", "4x4", "5x4", "5x5", "6x5"]:
    for m in ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B"]:
        rows = [json.loads(l) for l in open(f"{R}/{m}_{spec}.jsonl")]
        n = len(rows); ok = pf = 0
        for r in rows:
            f = LEN.findall(vis(r["reply"]))
            if not f: pf += 1; continue
            ok += int(f[-1].replace(",", "")) == r["answer"]
        pct = lambda k: 100 * sum(r[k] for r in rows) / n
        print(f"| {spec} | {m} | {pct('correct'):.0f} | {100*ok/n:.0f} | {pct('parse_fail'):.0f} | {100*pf/n:.0f} | {pct('truncated'):.0f} |")
