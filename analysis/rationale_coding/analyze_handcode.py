"""Compare the user's hand codes (handcode_answers.json) with the LLM codes on the same 30 items.

python analysis/rationale_coding/analyze_handcode.py [path/to/handcode_answers.json]
"""
import json, sys
from collections import Counter
from pathlib import Path

here = Path(__file__).parent
ans = {a["id"]: a for a in json.load(open(sys.argv[1] if len(sys.argv) > 1 else here / "handcode_answers.json"))
       if a.get("primary")}
llm = {r["id"]: r for r in json.load(open(here / "coded_rows.json"))}
pairs = [(ans[i], llm[i]) for i in ans if i in llm]
n = len(pairs)
agree = sum(h["primary"] == m["primary"] for h, m in pairs) / n
ph, pm = Counter(h["primary"] for h, _ in pairs), Counter(m["primary"] for _, m in pairs)
pe = sum(ph[c] * pm[c] for c in ph) / n ** 2
print(f"{n} items; primary agreement {agree:.0%}, Cohen's kappa {(agree - pe) / (1 - pe):.2f}")
for code in ("self_pres", "objective_misread", "copy_mirror", "reciprocity", "mechanism_confusion"):
    a = sum((code in h["codes"]) == (code in m["codes"]) for h, m in pairs) / n
    print(f"  '{code}' anywhere: agree {a:.0%} (you {sum(code in h['codes'] for h, _ in pairs)}, LLM {sum(code in m['codes'] for _, m in pairs)})")
print("\nDisagreements on the primary code:")
for h, m in pairs:
    if h["primary"] != m["primary"]:
        print(f"- {h['id']}: you {h['primary']}, LLM {m['primary']} | LLM evidence: {m['evidence'][:140]}")
