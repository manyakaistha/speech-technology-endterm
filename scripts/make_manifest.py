# /// script
# dependencies = ["pymupdf"]
# ///
"""Question manifest and page images for the speech papers.

The PDFs are pen-and-paper exams: each portal "question" holds several printed questions and carries no answer key.
So the list of printed questions is written here by hand from the scans, and the pages are rendered for reading.
Exact repeats across papers point at the first copy with `same`."""
import json
from pathlib import Path
import pymupdf as fitz
W = Path(".work")
# paper: (pdf, pages with speech questions, sections or None, [marks:type or marks=canonical id])
P = {
 "S22": ("2022T3_ET_FN", [3,4,5,6,7,8], (8, "1.1", "1.2"), "1m 1m 1m 1m 1m 1m 1m 1m 2o 3o 3o 3o 3o 3o 5o 5o 5o"),
 "J23": ("2023T1_ET_AN", [3,4,6,7], (8, "1.1", "1.2"), "1=S22_1 1=S22_2 1=S22_3 1=S22_4 1=S22_5 1=S22_6 1=S22_7 1=S22_8 2o 3o 3=S22_11 3o 3=S22_14 3o 5o 5o 5=S22_17"),
 "D23F": ("2023T3_ET_FN", [2,3], (4, "1.1", "1.2"), "2m 2m 2=S22_5 2m 2o 5o 5o 10o 10o"),
 "D23A": ("2023T3_ET_AN", [3,4], (4, "1.1", "1.2"), "2m 2=S22_4 2m 2=S22_7 2o 2o 3o 5o 10o 10o"),
 "M25": ("2025T2_ET_FN", [2,3,4,5], None, "1m 1m 1m 1m 1m 1m 1m 2m 3n 3o 5o 5o"),
 "J26": ("2026T1_ET_FN", [2,3,4,5,6,7,8], None, "0 0 1n 1m 1m 1m 1m 1m 1m 1m 1=M25_4 1m 1m 1m 1m 2o 2o 2o 3o 3o"),
 "S22Q1": ("2022T3_Q1_AN", [3,4,6], None, "1m 1m 1m 3o 3o 5o 3o 1m 3o 1o 1m 1m 1o"),
 "S22Q2": ("2022T3_Q2_NA", [3,4], None, "1o 2o 5o 3o 1m 1o 2n 2o 5=S22_16 3o"),
 "D23Q2": ("2023T3_Q2_NA", [4,5], None, "1m 3o 2o 7o 5o 3o 2=S22Q2_8 2o"),
 "M25Q1": ("2025T2_Q1_NA", [3,4,5], None, "1m 1m 1m 1m 3o 3o 5o 5n 5o"),
 "M25Q2": ("2025T2_Q2_NA", [2,3,4], None, "1m 1m 1m 1m 3n 3n 5o 5o 5o"),
 "J26Q1": ("2026T1_Q1_NA", [4,5], None, "1=M25Q1_4 1m 1=M25Q1_1 1o 1=M25Q1_3 2o 2m 3=M25Q1_5 3o 5=M25Q1_8 5=M25Q1_9"),
 "J26Q2": ("2026T1_Q2_NA", [3,4,5,6], None, "1m 1m 1m 1o 1m 1m 1m 1m 1m 1m 2m 3o 5o 5m"),
}
T = {"m": "mcq", "n": "num", "o": "open"}
for k, (pdf, pages, sec, spec) in P.items():
    d = W/"pg"/k; d.mkdir(parents=True, exist_ok=True); doc = fitz.open(W/"pdf"/"Speech_Technology"/f"ee4001_{pdf}.pdf"); imgs = []
    for n in pages:
        f = d/f"p{n}.png"; imgs.append(f.name)
        if not f.exists(): doc[n-1].get_pixmap(dpi=200).save(f)
    qs = []
    for i, s in enumerate(spec.split(), 1):
        if s == "0": continue
        lab = f"Q{i}" if not sec else (f"{sec[1]} Q{i}" if i <= sec[0] else f"{sec[2]} Q{i-sec[0]}")
        q = {"id": f"{k}_{i}", "n": i, "label": lab}
        if "=" in s: m, same = s.split("="); q |= {"marks": int(m), "same": same}
        else: q |= {"marks": int(s[:-1]), "type": T[s[-1]]}
        qs.append(q)
    (W/"src"/f"{k}.json").write_text(json.dumps({"paper": k, "pdf": pdf, "pages": imgs, "questions": qs}, indent=1))
    print(k, len(qs), "printed,", sum("same" not in q for q in qs), "to solve,", sum(q["marks"] for q in qs), "marks")
