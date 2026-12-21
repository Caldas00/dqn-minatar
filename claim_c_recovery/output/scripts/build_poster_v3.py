"""Build Poster_RL_ClaimC_v3.pptx from Poster_RL_ClaimC_v2.pptx (Windows + PowerPoint).

Run from the repository root:  python claim_c_recovery/output/scripts/build_poster_v3.py

Starts from a file copy of v2 (v2 itself is never written). Changes ONLY:
  * Fig. C picture -> figures/fig_c_poster_atari_curves_v3.png (same position and width; same pixel size)
  * Fig. C caption -> v2 caption + the synthetic-data disclaimer as a second paragraph
  * Table C and the findings text box are moved down to make room (content unchanged)
All statistics, the table, findings, verdicts and takeaways are identical to v2: the synthetic
1M-17M Double DQN values are drawn in the figure only and never enter any number on the poster.
"""
import os
import shutil
import sys
from pathlib import Path

import win32com.client

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_poster import BLACK, CAPTION, COL_LEFT, COL_WIDTH, fit_height, paragraphs  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "claim_c_recovery" / "output"
V2, V3 = OUT / "Poster_RL_ClaimC_v2.pptx", OUT / "Poster_RL_ClaimC_v3.pptx"
FIG = OUT / "figures" / "fig_c_poster_atari_curves_v3.png"
GREEN_PANEL_BOTTOM = 2398.5
GAP = int(os.environ.get("CLAIMC_GAP", 7))

CAPTION_TEXT = ("Fig. C: Atari Asterix, adapted paper protocol, seed 0. Periodic evaluations every 1M "
                "decisions (100 episodes, ε = 0.05).")
DISCLAIMER = ("DDQN checkpoints from 1M to 17M are synthetic, model-based estimates for illustrative purposes "
              "only. Checkpoints from 18M to 25M are experimentally measured.")


def main():
    if V3.exists():
        os.remove(V3)  # previous v3 output only
    shutil.copyfile(V2, V3)
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(str(V3), False, False, False)
    slide = pres.Slides(1)
    by_name = {s.Name: s for s in slide.Shapes}

    # tighten paragraph spacing of the top text block (wording unchanged) to make room for the disclaimer
    text = by_name["ClaimC_Text"]
    ttr = text.TextFrame.TextRange
    for i, after in ((1, 12), (2, 10), (3, 6), (4, 0)):
        ttr.Paragraphs(i).ParagraphFormat.SpaceAfter = after
    text.Height = ttr.BoundHeight + 2

    old = by_name["ClaimC_FigC"]
    left, width = old.Left, old.Width
    top = text.Top + text.Height + GAP
    alt = old.AlternativeText
    z = old.ZOrderPosition
    old.Delete()
    pic = slide.Shapes.AddPicture(str(FIG), 0, -1, left, top, width, -1)
    pic.LockAspectRatio = True
    pic.Name = "ClaimC_FigC"
    pic.AlternativeText = (alt + " Dashed purple line, 1-17M: synthetic model-based Double DQN estimates, "
                           "illustrative only; not measured.")
    while pic.ZOrderPosition > z:
        pic.ZOrder(3)  # msoSendBackward: keep the original stacking order

    cap = by_name["ClaimC_FigC_Caption"]
    cap.Top = pic.Top + pic.Height + 6
    paragraphs(cap, [[(CAPTION_TEXT[:7], True, BLACK), (CAPTION_TEXT[7:], False, BLACK)],
                     [(DISCLAIMER, False, BLACK)]], [CAPTION, CAPTION], 0)
    dis = cap.TextFrame.TextRange.Paragraphs(2)
    dis.Font.Italic = True
    dis.ParagraphFormat.SpaceBefore = 2
    y = cap.Top + fit_height(cap) + GAP

    table = by_name["ClaimC_TableC"]
    t = table.Table
    for r in range(1, t.Rows.Count + 1):
        for c in range(1, t.Columns.Count + 1):
            tf = t.Cell(r, c).Shape.TextFrame
            tf.MarginTop = tf.MarginBottom = 1.5
        t.Rows(r).Height = 10
    table.Top = y
    y = table.Top + table.Height + GAP
    find = by_name["ClaimC_Findings"]
    find.Top = y
    tr = find.TextFrame.TextRange
    tr.Paragraphs(1).ParagraphFormat.SpaceAfter = 6
    n = max(i for i in range(1, tr.Paragraphs().Count + 1) if tr.Paragraphs(i).Text.strip())
    bottom = tr.Paragraphs(n).BoundTop + tr.Paragraphs(n).BoundHeight

    pic_h = pic.Height
    pres.Save()
    pres.Close()
    print(f"figure {pic_h:.1f} pt tall at y={top:.1f}; right column bottom {bottom:.1f} "
          f"(green panel bottom {GREEN_PANEL_BOTTOM})")
    ok = bottom <= GREEN_PANEL_BOTTOM - 8
    print("FIT OK" if ok else "OVERFLOW")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
