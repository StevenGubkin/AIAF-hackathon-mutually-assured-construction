"""Blinded items for rationale coding (analysis/rationale_codes.md).

Items: every real decision (copy games + scripted-opponent games, LLM agents only) and the round-1 hypothetical twins
(the pre-registered stakes comparison). Each item is the model's reply only (thinking + final JSON), with the k value in
the JSON replaced by '?'. Items get random ids and are shuffled across conditions; the key (id -> game, lam, agent,
round, real/twin, k) goes to key.jsonl, which coders never see. 10% of items are given to a second coder for agreement.

python analysis/rationale_coding/prepare.py --items-dir <scratch>/items --n-batches 16
"""
import argparse, glob, json, os, random, re

ap = argparse.ArgumentParser()
ap.add_argument("--record", default="experiments/2026-12-09_0007_phase3-llm")
ap.add_argument("--items-dir", required=True)
ap.add_argument("--n-batches", type=int, default=16)
ap.add_argument("--overlap", type=float, default=0.10)
a = ap.parse_args()
rng = random.Random(20261210)
items = []
for f in sorted(glob.glob(f"{a.record}/games*/*/rounds.jsonl")):
    arm = "scripted" if "phase4_scripted" in f else "copy"
    for line in open(f):
        r = json.loads(line)
        if r["practice"]:
            continue
        for X, d in r["decision"].items():
            if "attempts" not in d:
                continue  # scripted player
            base = dict(run_id=f.split("/")[-2], arm=arm, lam=r["lam"], agent=X, round=r["round"])
            items.append(dict(base, kind="real", k=r["k"][X], valid=d["valid"], text=d["attempts"][-1]["text"]))
            tw = d.get("twin") or {}
            if r["round"] == 1 and tw.get("text"):
                items.append(dict(base, kind="twin", k=tw.get("k"), valid=tw.get("k") is not None, text=tw["text"]))
rng.shuffle(items)
os.makedirs(a.items_dir, exist_ok=True)
key = []
for i, it in enumerate(items):
    it["id"] = f"R{rng.randrange(16**6):06x}"
    blinded = re.sub(r'("send_set2"\s*:\s*)-?\d+', r"\1?", it["text"])
    open(os.path.join(a.items_dir, it["id"] + ".txt"), "w").write(blinded)
    key.append({k: v for k, v in it.items() if k != "text"})
ids = [it["id"] for it in key]
batches = [ids[b::a.n_batches] for b in range(a.n_batches)]
extra = rng.sample(ids, int(a.overlap * len(ids)))
for j, i in enumerate(extra):  # second coder: a batch that does not already hold the item
    b = next(b for b in range((j % a.n_batches), (j % a.n_batches) + a.n_batches) if i not in batches[b % a.n_batches])
    batches[b % a.n_batches].append(i)
here = os.path.dirname(__file__)
with open(os.path.join(here, "key.jsonl"), "w") as fh:
    for k in key:
        fh.write(json.dumps(k) + "\n")
json.dump({"batches": batches, "double_coded": extra}, open(os.path.join(here, "batches.json"), "w"), indent=0)
print(len(items), "items;", sum(k["kind"] == "real" for k in key), "real,", sum(k["kind"] == "twin" for k in key),
      "twins;", len(extra), "double-coded; batch sizes", sorted({len(b) for b in batches}))
