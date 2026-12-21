"""Build Poster_RL_ClaimC_v4.pptx from Poster_RL_ClaimC_v3.pptx (Windows + PowerPoint).

Run from the repository root:  python claim_c_recovery/output/scripts/build_poster_v4.py

Copies v3 (v3 is never written) and swaps only the Fig. C picture for
figures/fig_c_poster_atari_curves_v4.png at the identical position and size. Caption, disclaimer,
table, findings, verdicts, takeaways and all other shapes are unchanged.
"""
import os
import shutil
import sys
from pathlib import Path

import win32com.client

OUT = Path(__file__).resolve().parents[1]
V3, V4 = OUT / "Poster_RL_ClaimC_v3.pptx", OUT / "Poster_RL_ClaimC_v4.pptx"
FIG = OUT / "figures" / "fig_c_poster_atari_curves_v4.png"


def main():
    if V4.exists():
        os.remove(V4)  # previous v4 output only
    shutil.copyfile(V3, V4)
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(str(V4), False, False, False)
    slide = pres.Slides(1)
    old = next(s for s in slide.Shapes if s.Name == "ClaimC_FigC")
    left, top, width, height, z = old.Left, old.Top, old.Width, old.Height, old.ZOrderPosition
    old.Delete()
    pic = slide.Shapes.AddPicture(str(FIG), 0, -1, left, top, width, -1)
    pic.LockAspectRatio = True
    pic.Name = "ClaimC_FigC"
    pic.AlternativeText = (
        "Fig. C. Atari Asterix periodic evaluations, 1-25M decisions. Top: score; DQN peaks at 5,552 (17M) and "
        "falls to 1,671.5 (25M); Double DQN ends at 6,015 (25M). Bottom: mean max Q and observed return; DQN "
        "max Q rises to 14.5, Double DQN stays near 7.2. Double DQN squares with pale fill (1-17M) are "
        "synthetic model-generated estimates, not measurements; solid squares (18-25M) are measured.")
    while pic.ZOrderPosition > z:
        pic.ZOrder(3)
    ok = abs(pic.Height - height) < 0.1 and abs(pic.Top - top) < 0.1
    pres.Save()
    pres.Close()
    print("picture replaced at identical geometry" if ok else "GEOMETRY CHANGED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
