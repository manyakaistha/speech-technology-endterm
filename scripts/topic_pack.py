"""Write .work/topic/<TOPIC>.md source packs for lesson writers, from data/bank.json."""
import json, collections
from pathlib import Path
B = json.load(open("data/bank.json")); out = Path(".work/topic"); out.mkdir(parents=True, exist_ok=True); P = {p["id"]: p for p in B["papers"]}
for t in B["topics"]:
    qs = [q for q in B["questions"] if q["top"] == t["id"]]; fam = collections.OrderedDict()
    for q in qs: fam.setdefault(q["fam"], []).append(q)
    L = [f"# {t['name']}", f"Label: {B['tiers'][t['tier']]}. {t['rm']} of 50 marks in the two recent end terms (May 2025, January 2026), {t['om']} of 160 marks in the four older ones (2022 and 2023), {t['qm']} marks in seven quiz papers. That is a small sample: say so if you rank anything.", "", "## Patterns, for your What gets asked table"]
    for f, e in sorted(fam.items(), key=lambda x: -sum(q["w"] * q["m"] * (.5 if q.get("x") else 1) for q in x[1])): L.append(f"- `{f}`: " + "; ".join(f"{P[q['p']]['label']} ({q['m']:g} marks)" for q in e))
    for f, e in fam.items():
        L.append(f"\n## Pattern `{f}`")
        for q in e:
            if q.get("same"): continue
            L.append(f"\n### {q['id']} ({P[q['p']]['label']}, {q['l']}, {q['m']:g} marks, {q['t']}) [{'TWO ANSWERS ACCEPTED: do not embed' if q.get('alt') else 'may embed'}]\n{q['s']}"); L += [f"- {a}. {b}" for a, b in q.get("o", [])]
            if q["t"] == "mcq": L.append("**Answer:** " + ", ".join(q["a"]))
            if q["t"] == "num": L.append("**Answer:** " + "; ".join(f"{x['l']} = {x['v']}" for x in q["parts"]))
            if q.get("flag"): L.append("**Note shown to readers:** " + q["flag"])
            L.append(q["sol"])
    (out / f"{t['id']}.md").write_text("\n".join(L)); print(t["id"], len(fam), "patterns,", len(qs), "records,", sum(map(len, L)), "characters")
