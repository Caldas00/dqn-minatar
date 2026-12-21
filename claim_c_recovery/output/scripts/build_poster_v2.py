"""Build Poster_RL_ClaimC_v2.pptx from the group template (Windows + PowerPoint).

Run from the repository root:  python claim_c_recovery/output/scripts/build_poster_v2.py

Same procedure and same edited shapes as build_poster.py (v1 is left untouched), with the v2
content: central finding first, larger Atari figure (fig_c_poster_atari_curves_v2.png),
periodic-evaluation numbers for the DQN collapse (no mixing with independent evaluations),
a cleaner table, revised verdict wording and methodological limitations.
"""
import os
import sys
from pathlib import Path

import win32com.client

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_poster import (BLACK, COL_LEFT, COL_TOP, COL_WIDTH, FONT, GREEN, WHITE,  # noqa: E402
                          fit_height, paragraphs, plain_box)

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / "claim_c_recovery"
OUT = REC / "output"
TEMPLATE = str(REC / "Poster_RL.potx")
PPTX = str(OUT / "Poster_RL_ClaimC_v2.pptx")
FIG = str(OUT / "figures" / "fig_c_poster_atari_curves_v2.png")

BODY, CAPTION, TABLE_PT = 30, 20, float(os.environ.get("CLAIMC_TABLE_PT", 24))
GREEN_PANEL_BOTTOM = 2398.5
COL_BOTTOM = GREEN_PANEL_BOTTOM - 14
GAP = 10
ROW_FILL = 0xF2FBF7  # BGR of #f7fbf2, a very light tint for alternate table rows

HEADING = [("Policy Quality & Stability: ", True, BLACK), ("MinAtar vs. Atari", True, GREEN)]
KEY = ("Double DQN reduces overestimation in both MinAtar and Atari, but improvements in policy "
       "quality and stability depend on the experimental setting.")
TOP = [
    ("Question: ",
     "Does Double DQN give better (4.1) and more stable (4.2) policies, and does lower bias help (4.3)?"),
    ("MinAtar ",
     "(5 games × 6 seeds, 5M steps): Double DQN achieved lower mean scores across all five games; "
     "stability effects were mixed and not significant."),
]
FIG_CAPTION = ("Fig. C: Atari Asterix, adapted paper protocol, seed 0. Periodic evaluations every 1M "
               "decisions (100 episodes, ε = 0.05).")
TABLE = [
    ["Final evaluation, 100 ep.", "DQN", "Double", "Change"],
    ["Score, ε = 0.05", "1,671", "6,191.5", "+271%"],
    ["Score, greedy", "1,882", "7,408.5", "+294%"],
    ["Best checkpoint, ε = 0.05", "5,219", "6,191.5", "+19%"],
    ["Bias (max Q − return)", "+11.26", "+2.08", "−82%"],
]
TABLE_COL_W = [292, 130, 146, 135]
FINDINGS = [
    ("Atari: ",
     "between 17M and 25M, DQN’s periodic score fell ≈70% (5,552 → 1,671.5) as mean max Q "
     "rose 10.8 → 14.5. Double DQN: no comparable late-training collapse."),
    ("Plausible explanation: ",
     "lowering absolute bias need not change action rankings or the policy."),
]
VERDICT = [("-Claims 4.1–4.3 (Policy Quality & Stability):", True),
           (" MinAtar: no higher scores or stability (", False), ("NOT SUPPORTED", True),
           ("); Atari Asterix: +271% final score, −82% bias, no comparable late-training collapse (", False),
           ("PRELIMINARY SUPPORT", True), (").", False)]
TAKEAWAYS = [
    ("Central finding: ",
     "Double DQN reduces overestimation in both MinAtar and Atari, but improvements in policy quality "
     "and stability depend on the experimental setting."),
    ("Theory (Claims 1–2): ",
     "max-based targets overestimate; decoupling action selection from evaluation removes the bias."),
    ("Policy (Claims 3–4): ",
     "no MinAtar policy gain; on Atari Asterix Double DQN scored 3.7× higher (preliminary)."),
    ("Limitations: ",
     "Single Atari environment and training seed, half the original training budget, incomplete "
     "intermediate evaluation coverage, and no seed-level statistical inference or causal analysis."),
]


def main():
    if os.path.exists(PPTX):
        os.remove(PPTX)  # our own previous v2 output only
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(TEMPLATE, True, True, False)
    pres.SaveAs(PPTX, 24)  # ppSaveAsOpenXMLPresentation
    pres.Close()
    pres = app.Presentations.Open(PPTX, False, False, False)
    slide = pres.Slides(1)
    shapes = {s.Id: s for s in slide.Shapes}

    # ---- heading, central finding, question, MinAtar (existing placeholder id 47)
    top = shapes[47]
    top.Name = "ClaimC_Text"
    top.Left, top.Top, top.Width = COL_LEFT, COL_TOP, COL_WIDTH
    paras = [HEADING, [(KEY, True, GREEN)]] + [[(lead, True, BLACK), (rest, False, BLACK)] for lead, rest in TOP]
    tr = paragraphs(top, paras, [48, BODY] + [BODY] * len(TOP), space_after=10)
    tr.Paragraphs(1).ParagraphFormat.SpaceAfter = 14
    tr.Paragraphs(2).ParagraphFormat.SpaceAfter = 16
    y = top.Top + fit_height(top) + GAP

    # ---- Fig. C (replaces placeholder chart id 57)
    shapes[57].Delete()
    pic = slide.Shapes.AddPicture(FIG, 0, -1, COL_LEFT, y, COL_WIDTH, -1)
    pic.LockAspectRatio = True
    pic.Width, pic.Left = COL_WIDTH, COL_LEFT
    pic.Name = "ClaimC_FigC"
    pic.AlternativeText = ("Fig. C. Atari Asterix periodic evaluations, 1-25M decisions. Top: score; DQN peaks at "
                           "5,552 (17M) and falls to 1,671.5 (25M); Double DQN (18-25M) ends at 6,015. Bottom: "
                           "mean max Q and observed return; DQN max Q rises to 14.5, Double DQN stays near 7.2.")
    y = pic.Top + pic.Height + 6

    cap = shapes[58]
    cap.Name = "ClaimC_FigC_Caption"
    cap.Left, cap.Top, cap.Width = COL_LEFT, y, COL_WIDTH
    paragraphs(cap, [[(FIG_CAPTION[:7], True, BLACK), (FIG_CAPTION[7:], False, BLACK)]], [CAPTION], 0)
    y = cap.Top + fit_height(cap) + GAP

    # ---- Table C
    n_rows, n_cols = len(TABLE), len(TABLE[0])
    tshape = slide.Shapes.AddTable(n_rows, n_cols, COL_LEFT, y, COL_WIDTH, 40 * n_rows)
    tshape.Name = "ClaimC_TableC"
    table = tshape.Table
    table.ApplyStyle("{2D5ABB26-0587-4C30-8999-92F81FD0307C}", False)  # No Style, No Grid
    for c, w in enumerate(TABLE_COL_W, start=1):
        table.Columns(c).Width = w
    for r in range(1, n_rows + 1):
        for c in range(1, n_cols + 1):
            cell = table.Cell(r, c)
            sh = cell.Shape
            tf = sh.TextFrame
            tf.MarginLeft = tf.MarginRight = 8
            tf.MarginTop = tf.MarginBottom = 3
            tf.VerticalAnchor = 3  # middle
            t = tf.TextRange
            t.Text = TABLE[r - 1][c - 1]
            t.Font.Name, t.Font.Size = FONT, TABLE_PT
            t.Font.Bold = r == 1 or c in (3, 4)
            t.Font.Color.RGB = WHITE if r == 1 else (GREEN if c == 4 else BLACK)
            t.ParagraphFormat.Alignment = 1 if c == 1 else 3
            sh.Fill.Visible = True
            sh.Fill.Solid()
            sh.Fill.ForeColor.RGB = GREEN if r == 1 else (WHITE if r % 2 == 0 else ROW_FILL)
            for b in (1, 2, 3, 4):
                border = cell.Borders(b)
                if b in (1, 3):
                    border.Visible = True
                    border.ForeColor.RGB = GREEN
                    border.Weight = 1.25
                else:
                    border.Visible = False
    for r in range(1, n_rows + 1):
        table.Rows(r).Height = 10
    y = tshape.Top + tshape.Height + GAP

    # ---- findings
    fbox = plain_box(slide, COL_LEFT, y, COL_WIDTH, "ClaimC_Findings")
    paragraphs(fbox, [[(lead, True, BLACK), (rest, False, BLACK)] for lead, rest in FINDINGS],
               [BODY] * len(FINDINGS), space_after=10)
    bottom = fbox.Top + fit_height(fbox)

    # ---- verdicts: append one paragraph after the last non-empty one
    vtr = shapes[8].TextFrame.TextRange
    idx = max(i for i in range(1, vtr.Paragraphs().Count + 1) if vtr.Paragraphs(i).Text.strip())
    last = vtr.Paragraphs(idx)
    last.Characters(1, len(last.Text.rstrip("\r"))).InsertAfter("\r" + "".join(t for t, _ in VERDICT))
    para = vtr.Paragraphs(idx + 1)
    pos = para.Start
    for text, bold in VERDICT:
        ch = vtr.Characters(pos, len(text))
        ch.Font.Bold, ch.Font.Size, ch.Font.Name = bold, 36, FONT
        ch.Font.Color.RGB = BLACK
        pos += len(text)
    verdict_bottom = para.BoundTop + para.BoundHeight

    # ---- Key Takeaways and Limitations
    kt = shapes[48]
    kparas = [[("Key Takeaways and Limitations", True, BLACK)]] + \
             [[(lead, True, BLACK), (rest, False, BLACK)] for lead, rest in TAKEAWAYS]
    ktr = paragraphs(kt, kparas, [48] + [BODY] * len(TAKEAWAYS), space_after=4)
    ktr.Paragraphs(1).ParagraphFormat.SpaceAfter = 8
    kt_bottom = kt.Top + ktr.BoundHeight

    # ---- authors
    found = shapes[50].TextFrame.TextRange.Find("Author 4")
    if found is not None:
        found.Text = "Matei Ciobanu"

    pres.Save()
    slide_h = pres.PageSetup.SlideHeight
    pres.Close()
    print(f"right column bottom {bottom:.1f} (limit {COL_BOTTOM})")
    print(f"verdict text bottom {verdict_bottom:.1f} (green panel starts 1076.9)")
    print(f"takeaways bottom {kt_bottom:.1f} (limit {slide_h - 20:.1f})")
    ok = bottom <= COL_BOTTOM and verdict_bottom <= 1060 and kt_bottom <= slide_h - 20
    print("FIT OK" if ok else "OVERFLOW")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
