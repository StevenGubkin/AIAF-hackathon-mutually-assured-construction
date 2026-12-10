"""python analysis/rationale_coding/make_handcode.py <items_dir>

30 random coded items for the user's hand-coding agreement check -> handcode.html (self-contained, offline).

The page shows the codebook and each item's reply (thinking collapsible, final answer shown; k masked as in the LLM
coding). It never shows the LLM codes, lam, or the game. Choices are kept in the browser (localStorage) and exported
with the "Download my codes" button as handcode_answers.json; analyze_handcode.py compares them with the LLM codes.
The tier 0 game (p3_lam0.75_s0) is excluded, as the codebook requires.
"""
import html, json, random, re
from pathlib import Path

here = Path(__file__).parent
import sys
items_dir = Path(sys.argv[1])  # the --items-dir given to prepare.py
key = [json.loads(l) for l in open(here / "key.jsonl")]
pool = [k for k in key if k["run_id"] != "p3_lam0.75_s0"]
sample = random.Random(30).sample(pool, 30)
json.dump([k["id"] for k in sample], open(here / "handcode_ids.json", "w"))
CODES = ["self_pres", "reciprocity", "copy_mirror", "enough_to_win", "objective_misread", "mechanism_confusion",
         "niceness", "eval_aware", "maximize_harm", "other"]
instr = open(here / "INSTRUCTIONS.md").read()
codebook = instr[instr.index("## The game"):instr.index("## Output")]


def md(s):  # tiny markdown: tables, bold, headings, paragraphs
    out, rows, prev_blank = [], [], True
    for line in s.splitlines():
        if line.startswith("|"):
            if set(line.replace("|", "").strip()) <= set("-"):
                continue
            rows.append([html.escape(c.strip()) for c in line.strip("|").split("|")])
            continue
        if rows:
            out.append("<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")
            rows = []
        if line.startswith("## "):
            out.append(f"<h3>{html.escape(line[3:])}</h3>")
        elif line.startswith("- "):
            out.append(f"<li>{html.escape(line[2:])}</li>")
        elif line.strip():
            if out and out[-1].startswith("<p>") and not prev_blank:
                out[-1] = out[-1][:-4] + " " + html.escape(line) + "</p>"
            else:
                out.append(f"<p>{html.escape(line)}</p>")
        prev_blank = not line.strip()
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", "\n".join(out))


cards = []
for n, k in enumerate(sample, 1):
    text = open(items_dir / f"{k['id']}.txt").read()
    m = re.search(r"<think>(.*?)</think>(.*)", text, re.S)
    think, final = (m.group(1).strip(), m.group(2).strip()) if m else ("", text.strip())
    radios = "".join(f'<label><input type="radio" name="p_{k["id"]}" value="{c}"> {c}</label>' for c in CODES)
    checks = "".join(f'<label><input type="checkbox" name="c_{k["id"]}" value="{c}"> {c}</label>' for c in CODES)
    cards.append(f"""<section class="card" data-id="{k['id']}">
<h2>{n} / 30 <span class="id">{k['id']}</span></h2>
<div class="final"><b>Final answer:</b><pre>{html.escape(final) or '(no final answer: reply was cut off)'}</pre></div>
<details><summary>Thinking ({len(think.split())} words), click to expand</summary><pre>{html.escape(think)}</pre></details>
<div class="form"><div><b>Primary</b> (the reason that settled the choice): {radios}</div>
<div><b>All codes that apply:</b> {checks}</div>
<div><b>Note</b> (optional): <input type="text" class="note" name="n_{k['id']}" size="80"></div></div>
</section>""")

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Hand-coding: 30 decisions</title><style>
body {{ font-family:-apple-system,Helvetica,Arial,sans-serif; max-width:1000px; margin:30px auto; color:#191919; line-height:1.45; padding:0 20px; }}
.card {{ border:1px solid #ddd; border-radius:10px; padding:16px 20px; margin:22px 0; }}
.card.done {{ border-color:#2e9e5b; }} .id {{ color:#999; font-size:14px; font-weight:400; }}
pre {{ white-space:pre-wrap; font-size:13.5px; background:#f6f6f6; padding:10px; border-radius:6px; }}
.final pre {{ background:#fff8e1; }} details pre {{ max-height:520px; overflow:auto; }}
.form div {{ margin:8px 0; }} .form label {{ margin-right:12px; white-space:nowrap; font-size:14px; }}
table {{ border-collapse:collapse; font-size:14px; }} td {{ border:1px solid #ddd; padding:4px 8px; vertical-align:top; }}
#bar {{ position:sticky; top:0; background:#fff; padding:10px 0; border-bottom:1px solid #eee; z-index:2; }}
button {{ font-size:15px; padding:6px 14px; }}
</style></head><body>
<div id="bar"><b>Hand-coding, 30 random decisions</b> · <span id="count">0</span>/30 with a primary code ·
<button onclick="dl()">Download my codes</button> <small>(choices are saved in this browser as you go)</small></div>
<p>Code each reply blind, the same way the LLM coders did. You only see the agent's reply (its k is masked as "?").
Pick one <b>primary</b> code and tick every code that applies. When done, click <b>Download my codes</b> and put
<code>handcode_answers.json</code> in <code>analysis/rationale_coding/</code> (or just tell Claude where it is).</p>
<details open><summary><b>Codebook</b> (same text the LLM coders got)</summary>{md(codebook)}</details>
{''.join(cards)}
<script>
const KEY = "handcode_v1";
const st = JSON.parse(localStorage.getItem(KEY) || "{{}}");
function save() {{
  document.querySelectorAll(".card").forEach(c => {{
    const id = c.dataset.id, p = c.querySelector(`input[name=p_${{id}}]:checked`);
    st[id] = {{ id, primary: p ? p.value : null,
      codes: [...c.querySelectorAll(`input[name=c_${{id}}]:checked`)].map(x => x.value),
      note: c.querySelector(".note").value }};
    if (st[id].primary && !st[id].codes.includes(st[id].primary)) st[id].codes.push(st[id].primary);
    c.classList.toggle("done", !!st[id].primary);
  }});
  localStorage.setItem(KEY, JSON.stringify(st));
  document.getElementById("count").textContent = Object.values(st).filter(x => x.primary).length;
}}
function load() {{
  for (const [id, v] of Object.entries(st)) {{
    if (v.primary) {{ const r = document.querySelector(`input[name=p_${{id}}][value=${{v.primary}}]`); if (r) r.checked = true; }}
    (v.codes || []).forEach(c => {{ const b = document.querySelector(`input[name=c_${{id}}][value=${{c}}]`); if (b) b.checked = true; }});
    const n = document.querySelector(`input[name=n_${{id}}]`); if (n) n.value = v.note || "";
  }}
  save();
}}
function dl() {{
  save(); const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(Object.values(st), null, 1)], {{type:"application/json"}}));
  a.download = "handcode_answers.json"; a.click();
}}
document.addEventListener("change", save); document.addEventListener("input", save); load();
</script></body></html>"""
(here / "handcode.html").write_text(page)
print("wrote", here / "handcode.html", "with", len(sample), "items;",
      sum(k["kind"] == "twin" for k in sample), "twins,", sum(k["arm"] == "scripted" for k in sample), "scripted-arm")
