"""Quality checks for Poster_RL_ClaimC.pptx; exports the PDF/PNG previews.

Run from the repository root:  python claim_c_recovery/output/scripts/qa_poster.py
Writes claim_c_recovery/output/poster_qa.csv, Poster_RL_ClaimC.pdf and Poster_RL_ClaimC_preview.png.
"""
import csv
import zipfile
from pathlib import Path

import win32com.client

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / "claim_c_recovery"
OUT = REC / "output"
import sys  # noqa: E402
TEMPLATE = REC / "Poster_RL.potx"
STEM = sys.argv[1] if len(sys.argv) > 1 else "Poster_RL_ClaimC"   # e.g. Poster_RL_ClaimC_v2
PPTX = OUT / f"{STEM}.pptx"
CHANGED = {47, 57, 58, 8, 48, 50}  # template shape ids intentionally edited/removed
results = []


def check(name, ok, detail=""):
    results.append(dict(check=name, passed=bool(ok), detail=detail))
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))


# ---- package-level validity
with zipfile.ZipFile(PPTX) as z:
    bad = z.testzip()
    ct = z.read("[Content_Types].xml").decode("utf-8")
    check("zip integrity", bad is None, f"first bad member: {bad}")
    check("main part is a presentation (not a template)",
          "presentationml.presentation.main+xml" in ct and "presentationml.template.main+xml" not in ct)
    media = [n for n in z.namelist() if n.startswith("ppt/media/")]
    check("figure embedded (not linked)", any(n.endswith(".png") for n in media), f"{len(media)} media parts")


def snapshot(path):
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(str(path), True, True, False)
    slide = pres.Slides(1)
    info = {}
    for s in slide.Shapes:
        text = s.TextFrame.TextRange.Text if s.HasTextFrame and s.TextFrame.HasText else ""
        if getattr(s, "HasTable", 0):
            t = s.Table
            text = "|".join(t.Cell(r, c).Shape.TextFrame.TextRange.Text
                            for r in range(1, t.Rows.Count + 1) for c in range(1, t.Columns.Count + 1))
        bound = None
        if s.HasTextFrame and s.TextFrame.HasText:
            tr = s.TextFrame.TextRange
            n = max(i for i in range(1, tr.Paragraphs().Count + 1) if tr.Paragraphs(i).Text.strip())
            # height of visible text, ignoring trailing empty paragraphs present in the template
            bound = tr.Paragraphs(n).BoundTop + tr.Paragraphs(n).BoundHeight - s.Top
        info[s.Id] = dict(name=s.Name, left=s.Left, top=s.Top, width=s.Width, height=s.Height, text=text,
                          bound=bound)
    size = (pres.PageSetup.SlideWidth, pres.PageSetup.SlideHeight)
    pres.Close()
    return size, info


tsize, tmpl = snapshot(TEMPLATE)
psize, post = snapshot(PPTX)
check("slide size preserved", tsize == psize, f"{psize}")

# ---- preservation of other members' content
for sid, t in tmpl.items():
    if sid in CHANGED:
        continue
    p = post.get(sid)
    same = p is not None and p["text"] == t["text"] and all(
        abs(p[k] - t[k]) < 0.01 for k in ("left", "top", "width", "height"))
    check(f"unchanged: id {sid} {t['name']}", same)
old_p, new_p = tmpl[8]["text"].split("\r"), post[8]["text"].split("\r")
added = [x for x in new_p if x.startswith("-Claims 4.1")]
check("verdicts: original paragraphs kept verbatim, one paragraph added",
      len(added) == 1 and [x for x in new_p if x not in added] == old_p, added[0][:60] if added else "")
check("authors: only 'Author 4' replaced",
      post[50]["text"] == tmpl[50]["text"].replace("Author 4", "Matei Ciobanu"))
check("placeholder chart removed", 57 not in post)
check("no Lorem ipsum left", not any("Lorem ipsum" in v["text"] for v in post.values()),
      "; ".join(v["name"] for v in post.values() if "Lorem ipsum" in v["text"]))

# ---- wording (v2 requirements; informational for v1)
if STEM.endswith(("_v2", "_v3", "_v4", "_v5")):
    alltext = " ".join(v["text"] for v in post.values())
    for bad in ("SUPPORTED, 1 seed", "no late collapse", "scored lower on all 5", "Renku", "terminal",
                "not recovered"):
        check(f"wording: no '{bad}'", bad not in alltext)
    check("wording: every 'paper protocol' is 'adapted paper protocol'",
          alltext.count("paper protocol") == alltext.count("adapted paper protocol"))
    for good in ("PRELIMINARY SUPPORT", "no comparable late-training collapse",
                 "achieved lower mean scores across all five games", "5,552", "1,671.5", "≈70%",
                 "10.8 → 14.5", "action rankings",
                 "Single Atari environment and training seed, half the original training budget, incomplete "
                 "intermediate evaluation coverage, and no seed-level statistical inference or causal analysis."):
        check(f"wording: contains '{good[:40]}'", good in alltext)

# ---- v3: synthetic segment disclosed, and excluded from every number on the poster
if STEM.endswith(("_v3", "_v4", "_v5")):
    prev_stem = {"_v3": "Poster_RL_ClaimC_v2", "_v4": "Poster_RL_ClaimC_v3", "_v5": "Poster_RL_ClaimC_v4"}[STEM[-3:]]
    _, v2 = snapshot(OUT / f"{prev_stem}.pptx")
    v2n = {v["name"]: v for v in v2.values()}
    v3n = {v["name"]: v for v in post.values()}
    disclaimer = ("DDQN checkpoints from 1M to 17M are synthetic, model-based estimates for illustrative purposes "
                  "only. Checkpoints from 18M to 25M are experimentally measured.")
    cap_text = v3n["ClaimC_FigC_Caption"]["text"]
    if STEM.endswith("_v5"):
        disclaimer_ok = all(k in cap_text for k in ("1M–17M", "return and overestimation", "synthetic",
                                                     "model-based", "18M–25M", "experimentally measured"))
        check("v5: Fig. C caption first paragraph unchanged from v4",
              cap_text.split(chr(13))[0] == v2n["ClaimC_FigC_Caption"]["text"].split(chr(13))[0])
    else:
        disclaimer_ok = disclaimer in cap_text
    check(f"{STEM[-2:]}: synthetic-data disclaimer directly below Fig. C",
          disclaimer_ok
          and v3n["ClaimC_FigC_Caption"]["top"] >= v3n["ClaimC_FigC"]["top"] + v3n["ClaimC_FigC"]["height"])
    names = ["ClaimC_Text", "ClaimC_TableC", "ClaimC_Findings", "Inhaltsplatzhalter 44", "Inhaltsplatzhalter 47"]
    if STEM.endswith(("_v4", "_v5")):
        if STEM.endswith("_v4"):
            names.append("ClaimC_FigC_Caption")
        for v in post.values():  # every non-figure shape keeps the previous version's geometry
            if v["name"] != "ClaimC_FigC":
                twin = [w for w in v2.values() if w["name"] == v["name"]
                        and (w["text"] == v["text"] or v["name"] == "ClaimC_FigC_Caption")]
                check(f"{STEM[-2:]}: geometry unchanged vs {prev_stem[-2:]}: {v['name']}", any(
                    all(abs(w[k] - v[k]) < 0.01 for k in ("left", "top", "width", "height")) for w in twin))
    for name in names:
        same = [v for v in v2.values() if v["name"] == name]
        new = [v for v in post.values() if v["name"] == name]
        check(f"{STEM[-2:]}: text identical to {prev_stem[-2:]} (no synthetic numbers): {name}",
              sorted(x["text"] for x in same) == sorted(x["text"] for x in new))
    check(f"{STEM[-2:]}: figure size identical to {prev_stem[-2:]}",
          abs(v3n["ClaimC_FigC"]["width"] - v2n["ClaimC_FigC"]["width"]) < 0.1
          and abs(v3n["ClaimC_FigC"]["height"] - v2n["ClaimC_FigC"]["height"]) < 0.1)

# ---- geometry of the right column
col = [v for v in post.values() if v["name"].startswith("ClaimC_")]
col.sort(key=lambda v: v["top"])
for a, b in zip(col, col[1:]):
    a_bottom = a["top"] + (a["bound"] if a["bound"] is not None and a["name"] != "ClaimC_TableC" else a["height"])
    check(f"no overlap: {a['name']} above {b['name']}", a_bottom <= b["top"] + 0.5,
          f"{a_bottom:.1f} <= {b['top']:.1f}")
green_bottom = tmpl[12]["top"] + tmpl[12]["height"]
last = col[-1]
check("right column inside green panel", last["top"] + (last["bound"] or last["height"]) <= green_bottom,
      f"bottom {last['top'] + (last['bound'] or last['height']):.1f} <= {green_bottom:.1f}")
check("right column within column bounds",
      all(v["left"] >= 1599 and v["left"] + v["width"] <= 2303 for v in col))
for sid in (8, 48):
    v = post[sid]
    check(f"text fits its box: {v['name']}", v["bound"] <= v["height"] + 0.5, f"{v['bound']:.1f} <= {v['height']:.1f}")
check("key takeaways above slide bottom", post[48]["top"] + post[48]["bound"] <= psize[1])

# ---- exports
app = win32com.client.Dispatch("PowerPoint.Application")
pres = app.Presentations.Open(str(PPTX), True, True, False)
pres.SaveAs(str(OUT / f"{STEM}.pdf"), 32)
pres.Slides(1).Export(str(OUT / f"{STEM}_preview.png"), "PNG", 3000, round(3000 * psize[1] / psize[0]))
pres.Close()
check("PDF exported", (OUT / f"{STEM}.pdf").stat().st_size > 100_000)

with open(OUT / ("poster_qa.csv" if STEM == "Poster_RL_ClaimC" else f"poster_qa_{STEM.split('_')[-1]}.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["check", "passed", "detail"])
    w.writeheader()
    w.writerows(results)
print(f"{sum(r['passed'] for r in results)}/{len(results)} checks passed")
