"""Compare the two separate solves: python3 scripts/compare.py PAPER [full]
Letters and numbers are compared here. Written answers are printed side by side, for a person to judge."""
import json, sys
p = sys.argv[1]; full = "full" in sys.argv; L = lambda d: {q["id"]: q for q in json.load(open(f".work/{d}/{p}.json"))["questions"]}
A, B = L("out"), L("second"); bad = 0
for i, a in A.items():
    b = B[i]; iss = "; ".join(filter(None, [*a.get("issues", []), b.get("ambiguity", "")]))
    if "letters" in a and a["letters"]:
        ok = a["letters"] == b["letters"]; print("  " if ok else "!!", i, a["letters"], b["letters"], a["options"][a["letters"][0]][:70])
    elif a.get("parts"):
        v = list(b["values"].values()); ok = len(v) == len(a["parts"]) and all(abs(x["value"] - y) <= max(.006, abs(y) * .004) for x, y in zip(a["parts"], v)); print("  " if ok else "!!", i, [(x["label"], x["value"]) for x in a["parts"]], b["values"])
    else:
        ok = True; print("--", i, "written")
        if full: print("   STEM:", a["stem"], "\n   FIRST:", a["solution"], "\n   POINTS:", [(x["marks"], x["text"]) for x in a["points"]], "\n   SECOND:", b["answer"], "\n   READ:", b["data_read"])
    bad += not ok
    if not ok or full: print("   first:", a["solution"][:1500], "\n   second:", b["reasoning"][:900])
    if iss: print("   ISSUES:", iss)
print(p, len(A), "questions,", bad, "disagreements")
