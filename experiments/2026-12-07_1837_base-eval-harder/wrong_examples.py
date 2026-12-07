import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if r["run_id"] == rows[-1]["run_id"]]
wrong = [r for r in rows if not r["correct"]]
trunc = [r for r in wrong if r["truncated"]]
pf = [r for r in wrong if r["parse_fail"] and not r["truncated"]]
slip = [r for r in wrong if not r["parse_fail"]]
print(f"n={len(rows)} correct={len(rows)-len(wrong)} wrong={len(wrong)}: parsed-but-wrong={len(slip)}, truncated={len(trunc)}, parse-fail-not-truncated={len(pf)}")
# how wrong: number of differing digits, relative error
dd = collections.Counter()
for r in slip:
    a, p = str(r["answer"]), str(r["parsed"])
    dd["same length" if len(a) == len(p) else "different length"] += 1
    if len(a) == len(p): dd[f"{sum(x != y for x, y in zip(a, p))} digit(s) differ"] += 1
print(dict(dd))
for r in slip[:3]:
    print("====", f"{r['a']} x {r['b']} = {r['answer']}, model said {r['parsed']}, {r['tokens']} tokens")
    print(r["reply"][-700:])
if trunc:
    print("==== truncated example tail:", repr(trunc[0]["reply"][-300:]))
