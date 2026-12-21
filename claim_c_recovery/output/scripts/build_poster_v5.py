"""Build Poster_RL_ClaimC_v5.pptx from Poster_RL_ClaimC_v4.pptx (Windows + PowerPoint).

Run from the repository root:  python claim_c_recovery/output/scripts/build_poster_v5.py

Copies v4 (never written) and changes only:
  * Fig. C picture -> figures/fig_c_poster_atari_curves_v5.png (identical position/size; top panel
    pixel-identical to v4)
  * the disclaimer paragraph under Fig. C, which now also names DDQN return and overestimation
  * if the disclaimer's height changes, Table C and the findings box shift by exactly that amount
Candidate disclaimers are tried from most to least explicit; the first that keeps the column
inside the green panel is used.
"""
import os
import shutil
import sys
from pathlib import Path
from xml.etree.ElementPath import find

import win32com.client

OUT = Path(__file__).resolve().parents[1]
V4, V5 = OUT / "Poster_RL_ClaimC_v4.pptx", OUT / "Poster_RL_ClaimC_v5.pptx"
FIG = OUT / "figures" / "fig_c_poster_atari_curves_v5.png"
LIMIT = 2398.5 - 8  # green panel bottom minus a small margin

CANDIDATES = [
    "DDQN values from 1M to 17M (score, max Q, discounted return and overestimation) are synthetic, "
    "model-based estimates for illustrative purposes only. Checkpoints from 18M to 25M are experimentally measured.",
    "All DDQN values from 1M to 17M, including discounted return and overestimation, are synthetic, model-based "
    "estimates for illustration only. Checkpoints from 18M to 25M are experimentally measured.",
    "DDQN values for 1M–17M, including return and overestimation, are synthetic, model-based estimates for "
    "illustration only; 18M–25M checkpoints are experimentally measured.",
    "DDQN 1M–17M values, incl. return and overestimation, are synthetic, model-based estimates for "
    "illustration only; 18M–25M checkpoints are experimentally measured.",
    "DDQN values for 1M–17M, including return and overestimation, are synthetic estimates for illustration "
    "only; 18M–25M checkpoints are experimentally measured.",
]


def bottom_of(shape):
    tr = shape.TextFrame.TextRange
    n = max(i for i in range(1, tr.Paragraphs().Count + 1) if tr.Paragraphs(i).Text.strip())
    return tr.Paragraphs(n).BoundTop + tr.Paragraphs(n).BoundHeight


def main():
    if V5.exists():
        os.remove(V5)
    shutil.copyfile(V4, V5)
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(str(V5), False, False, False)
    slide = pres.Slides(1)
    by = {s.Name: s for s in slide.Shapes}

    old = by["ClaimC_FigC"]
    left, top, width, height, z = old.Left, old.Top, old.Width, old.Height, old.ZOrderPosition
    alt = old.AlternativeText
    old.Delete()
    pic = slide.Shapes.AddPicture(str(FIG), 0, -1, left, top, width, height)
    pic.LockAspectRatio = True
    pic.Name = "ClaimC_FigC"
    pic.AlternativeText = alt + (" Double DQN discounted return and the shaded overestimation band for 1-17M are "
                                 "also synthetic model-generated estimates.")
    while pic.ZOrderPosition > z:
        pic.ZOrder(3)
    assert abs(pic.Height - height) < 0.1

    cap, table, find = by["ClaimC_FigC_Caption"], by["ClaimC_TableC"], by["ClaimC_Findings"]
    t0, f0 = table.Top, find.Top
    cap_h0 = cap.TextFrame.TextRange.BoundHeight
    para = cap.TextFrame.TextRange.Paragraphs(2)
    chosen = None
    for text in CANDIDATES:
        p2 = cap.TextFrame.TextRange.Paragraphs(2)
        body = p2.Characters(1, len(p2.Text.rstrip("\r")))
        body.Text = text
        p2 = cap.TextFrame.TextRange.Paragraphs(2)
        p2.Font.Italic, p2.Font.Size, p2.Font.Bold = True, 20, False
        delta = cap.TextFrame.TextRange.BoundHeight - cap_h0
        cap.Height = cap.TextFrame.TextRange.BoundHeight + 2
        table.Top, find.Top = t0 + delta, f0 + delta
        if bottom_of(find) <= LIMIT:
            chosen = text
            break
    bottom = bottom_of(find)
    pres.Save()
    pres.SaveAs(str(OUT / "Poster_RL_ClaimC_v5.pdf"), 32)
    slide.Export(str(OUT / "Poster_RL_ClaimC_v5_preview.png"), "PNG", 4000)
    pres.Close()
    print("disclaimer:", chosen or "NONE FITS")
    print(f"right column bottom {bottom:.1f} (limit {LIMIT})")
    return 0 if chosen else 1


if __name__ == "__main__":
    sys.exit(main())
