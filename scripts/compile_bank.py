"""Merge worker transcriptions, topic routing and my decisions (data/flags.json) into data/bank.json.

python3 scripts/compile_bank.py [--partial]     --partial skips papers whose .work/out file does not exist yet
There is no official answer key. An answer here is one that two separate solvers agreed on, or one I decided in flags.json.
flags.json: {question id: {"set": {bank field: new value}, "alt": ["D"], "note": "shown to the reader"}}"""
import json, shutil, sys
from pathlib import Path
W = Path(".work"); T = json.load(open("data/topics.json")); R = json.load(open("data/routing.json")); FL = json.load(open("data/flags.json"))
# id: label, short label, exam, year, order, also set in
P = {
 "J26": ("January 2026 end term", "End term", 2026, 4), "M25": ("May 2025 end term", "End term", 2025, 2),
 "D23F": ("September 2023 end term, morning", "End term", 2023, 3), "D23A": ("September 2023 end term, afternoon", "End term", 2023, 3.1),
 "J23": ("January 2023 end term, afternoon", "End term", 2023, 1), "S22": ("September 2022 end term", "End term", 2022, 3),
 "J26Q2": ("January 2026 Quiz 2", "Quiz", 2026, 4), "J26Q1": ("January 2026 Quiz 1", "Quiz", 2026, 3.9), "M25Q2": ("May 2025 Quiz 2", "Quiz", 2025, 2), "M25Q1": ("May 2025 Quiz 1", "Quiz", 2025, 1.9),
 "D23Q2": ("September 2023 Quiz 2", "Quiz", 2023, 3), "S22Q2": ("September 2022 Quiz 2", "Quiz", 2022, 3), "S22Q1": ("September 2022 Quiz 1", "Quiz", 2022, 2.9)}
ALSO = {"S22": "The same sheet was set again in January 2023, morning.", "S22Q1": "The same sheet was set again in January 2023 and September 2023."}
RECENT, OLD = ["M25", "J26"], ["S22", "J23", "D23F", "D23A"]
qs, papers = [], []
def fig(path):
    if not path: return None
    d = Path("site-assets/figs")/Path(path).name; d.parent.mkdir(exist_ok=True); shutil.copyfile(path, d); return "assets/figs/" + d.name
def tidy(x): return x.replace('\\"', '"').replace("\u2014", ", ") if isinstance(x, str) else [tidy(y) for y in x] if isinstance(x, list) else {k: tidy(v) for k, v in x.items()} if isinstance(x, dict) else x
def tol(v): return (v, v) if float(v).is_integer() else (v - abs(v) * .012, v + abs(v) * .012)
for p, (label, exam, year, o) in P.items():
    f = W/"out"/f"{p}.json"
    if not f.exists():
        if "--partial" in sys.argv: continue
        sys.exit(f"missing {f}")
    out = {q["id"]: q for q in json.load(open(f))["questions"]}; src = json.load(open(W/"src"/f"{p}.json"))["questions"]
    for s in src:
        if "same" in s: qs.append({"id": s["id"], "p": p, "n": s["n"], "l": s["label"], "m": s["marks"], "same": s["same"]}); continue
        q = out[s["id"]]; top, fam = R[p][str(s["n"])]; F = FL.get(s["id"], {})
        e = {"id": s["id"], "p": p, "n": s["n"], "l": s["label"], "m": s["marks"], "t": s["type"], "top": top, "fam": fam, "w": 1 if year >= 2025 else .35, "s": q["stem"], "f": fig(q.get("figure")), "fa": q.get("figure_alt"), "sol": q["solution"], "sf": fig(q.get("solution_figure")), "sfa": q.get("solution_figure_alt"), "tags": q["tags"]}
        if s["type"] == "mcq": e |= {"o": [[k, v] for k, v in sorted(q["options"].items())], "a": q["letters"], "w8": q["option_notes"], "wr": q["write"]}
        if s["type"] == "num": e["parts"] = [{"l": x["label"], "v": x["value"], "m": x["marks"]} for x in q["parts"]]
        if s["type"] == "open": e["pts"] = [[x["marks"], x["text"]] for x in q["points"]]
        e |= F.get("set", {})
        for x in e.get("parts", []): x["lo"], x["hi"] = tol(x["v"]) if "lo" not in x else (x["lo"], x["hi"])
        if F.get("note"): e["flag"] = F["note"]
        if F.get("alt"): e["alt"] = F["alt"]
        qs.append({k: tidy(v) for k, v in e.items() if v not in (None, "")})
    papers.append({"id": p, "label": label, "exam": exam, "year": year, "marks": sum(s["marks"] for s in src), "count": len(src), "also": ALSO.get(p)})
by = {q["id"]: q for q in qs}
for q in qs:
    if "same" in q:
        if q["same"] not in by: sys.exit(f"{q['id']} repeats {q['same']}, not compiled yet") if "--partial" not in sys.argv else None; continue
        q |= {k: v for k, v in by[q["same"]].items() if k not in q}
    if P[q["p"]][1] == "Quiz": q["x"] = 1
qs = [q for q in qs if "s" in q]
def share(ps, key):
    d = {}; m = sum(q["m"] for q in qs if q["p"] in ps) or 1
    for q in qs:
        if q["p"] in ps: d[q[key]] = d.get(q[key], 0) + q["m"] / m
    return d
rt, ot = share(RECENT, "top"), share(OLD, "top"); n = lambda x: round(x, 4)
for t in T["topics"]:
    i = t["id"]; mk = lambda ps: sum(q["m"] for q in qs if q["top"] == i and q["p"] in ps)
    t["rm"], t["om"], t["qm"], t["n"] = mk(RECENT), mk(OLD), mk([k for k in P if P[k][1] == "Quiz"]), sum(q["top"] == i and "same" not in q for q in qs); t["mix"] = n(.65 * rt.get(i, 0) + .35 * ot.get(i, 0))
bank = {"tiers": T["tiers"], "parts": T["parts"], "topics": T["topics"], "papers": papers, "blueprint": {"topics": {t["id"]: t["mix"] for t in T["topics"]}, "types": {k: n(v) for k, v in share(RECENT, "t").items()}}, "questions": qs}
json.dump(bank, open("data/bank.json", "w"), ensure_ascii=False, indent=1)
print(len(qs), "records,", sum("same" not in q for q in qs), "different,", len(papers), "papers; types", bank["blueprint"]["types"], "; flagged", sum("flag" in q for q in qs), "; alt", sum("alt" in q for q in qs))
for t in sorted(T["topics"], key=lambda t: -t["mix"]): print(f"{t['tier']} {t['id']:13} recent {t['rm']:>2}/50  older {t['om']:>2}/160  quizzes {t['qm']:>2}  mix {t['mix']:.1%}  questions {t['n']}")
