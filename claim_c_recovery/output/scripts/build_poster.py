"""Build Poster_RL_ClaimC.pptx from the group template Poster_RL.potx (Windows + PowerPoint).

Run from the repository root:  python claim_c_recovery/output/scripts/build_poster.py

* Opens the .potx as an untitled presentation and saves it with PowerPoint's Open XML
  presentation writer (ppSaveAsOpenXMLPresentation), so the output is a genuine .pptx.
* The template file itself is never written to.
* Only these shapes are changed (ids from the template):
    47 right-column text placeholder  -> Claim 4 text (top block)
    57 placeholder bar chart          -> deleted, replaced by Fig. C picture
    58 placeholder "Fig.2" caption    -> Fig. C caption
     8 verdicts box                   -> one paragraph appended (teammates' text untouched)
    48 Key Takeaways placeholder text -> replaced (was Lorem ipsum)
    50 authors                        -> "Author 4" -> "Matei Ciobanu"
  plus new native shapes: Table C, its caption, and a findings text box.
All new text is native, editable PowerPoint text in the template font (Source Sans Pro).
"""
import os
import sys
from pathlib import Path

import win32com.client

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / "claim_c_recovery"
OUT = REC / "output"
TEMPLATE = str(REC / "Poster_RL.potx")
PPTX = str(OUT / "Poster_RL_ClaimC.pptx")
FIG = str(OUT / "figures" / "fig_c_poster_atari_curves.png")

FONT = "Source Sans Pro"
GREEN = 0x006600          # BGR int; 006600 is symmetric (pure green 0x66)
BLACK, WHITE = 0x000000, 0xFFFFFF
BODY = float(os.environ.get("CLAIMC_BODY_PT", 30))
CAPTION = 20
TABLE_PT = float(os.environ.get("CLAIMC_TABLE_PT", 22))
COL_LEFT, COL_WIDTH = 1599.7, 703.0
COL_TOP, COL_BOTTOM = 1111.6, 2398.5 - 14   # keep a margin inside the green panel
GAP = 12

# --------------------------------------------------------------------------- content
HEADING = [("Policy Quality & Stability: ", BLACK), ("MinAtar vs. Atari", GREEN)]
TOP = [  # (bold lead, rest)
    ("Question (Claims 4.1–4.3): ",
     "Does Double DQN learn better (4.1) and more stable (4.2) policies, and does less "
     "overestimation mean better play (4.3)?"),
    ("MinAtar ",
     "(5 games × 6 seeds, 5M steps): Double DQN scored lower on all 5 games (higher in 13/30 seed "
     "pairs); stability was mixed (smaller drawdown in 15/30). None significant after Holm correction."),
]
FIG_CAPTION = ("Fig. C: Atari Asterix, paper protocol, seed 0, 25M decisions (½ the paper’s budget), "
               "evaluated every 1M decisions (100 episodes, ε = 0.05). Bottom: max Q (solid) vs. observed "
               "discounted return to life loss (dashed); gap = overestimation. Double DQN 1–17M not recovered.")
TABLE = [
    ["Evaluation (100 episodes)", "DQN", "Double", "Change"],
    ["Final score, ε = 0.05", "1,671", "6,191.5", "+271%"],
    ["Final score, greedy", "1,882", "7,408.5", "+294%"],
    ["Best checkpoint, ε = 0.05", "5,219 (17M)", "6,191.5 (25M)", "+19%"],
    ["Bias, life / game return", "+11.3 / +10.4", "+2.1 / +1.4", "−82/−87%"],
]
TABLE_COL_W = [262, 150, 171, 120]
FINDINGS = [
    ("Atari: ",
     "Double DQN ended 3.7× higher, above DQN’s best checkpoint. DQN lost 68% after 17M as "
     "max Q rose 10.8 → 14.2 (18–25M drawdown: 68% vs. 28% of peak)."),
    ("Bias ↔ score: ",
     "lower bias went with better play, as in the paper (one seed: descriptive, not causal)."),
]
VERDICT = [("-Claims 4.1–4.3 (Policy Quality & Stability):", True),
           (" MinAtar: no higher scores or stability (", False), ("NOT SUPPORTED", True),
           ("); Atari Asterix: +271% score, −82% bias, no late collapse (", False),
           ("SUPPORTED", True), (", 1 seed).", False)]
TAKEAWAYS = [
    ("Theory (Claims 1–2): ",
     "max-based targets overestimate; decoupling action selection from evaluation removes the bias."),
    ("MinAtar (Claims 3–4): ",
     "Double DQN reliably lowers overestimation but does not give higher scores or clearly more stable "
     "learning at 5M steps: lower bias did not mean a better policy."),
    ("Atari Asterix (Claim 4): ",
     "Double DQN scores 3.7× higher with 82% less bias; DQN collapses as its Q-values climb."),
    ("Limitations: ",
     "one Atari seed, half the 50M budget, Double DQN logs for 1–17M lost (recovered from terminal output); "
     "no seed-level significance or causal test; why MinAtar differs is untested."),
]


# --------------------------------------------------------------------------- helpers
def set_runs(tr, runs, size, base_bold=False):
    """Fill a TextRange with [(text, bold, colour)] runs."""
    tr.Text = "".join(r[0] for r in runs)
    tr.Font.Name, tr.Font.Size, tr.Font.Bold, tr.Font.Italic = FONT, size, base_bold, False
    tr.Font.Color.RGB = BLACK
    pos = 1
    for text, bold, colour in runs:
        if text:
            c = tr.Characters(pos, len(text))
            c.Font.Bold = bold
            c.Font.Color.RGB = colour
        pos += len(text)


def paragraphs(shape, paras, sizes, space_after):
    """paras: list of run lists; one paragraph each."""
    tr = shape.TextFrame.TextRange
    tr.Text = "\r".join("".join(r[0] for r in p) for p in paras)
    tr.Font.Name, tr.Font.Italic = FONT, False
    tr.ParagraphFormat.Bullet.Visible = False
    tr.ParagraphFormat.Alignment = 1  # left
    tr.ParagraphFormat.SpaceWithin = 0.97
    tr.IndentLevel = 1
    for i, (p, size) in enumerate(zip(paras, sizes), start=1):
        para = tr.Paragraphs(i)
        para.Font.Size = size
        para.ParagraphFormat.SpaceBefore = 0
        para.ParagraphFormat.SpaceAfter = space_after
        para.ParagraphFormat.Bullet.Visible = False
        start = para.Start
        for text, bold, colour in p:
            if text:
                c = tr.Characters(start, len(text))
                c.Font.Bold = bold
                c.Font.Color.RGB = colour
                c.Font.Size = size
            start += len(text)
    return tr


def plain_box(slide, left, top, width, name):
    box = slide.Shapes.AddTextbox(1, left, top, width, 50)
    box.Name = name
    tf = box.TextFrame
    tf.MarginLeft = tf.MarginRight = tf.MarginTop = tf.MarginBottom = 0
    tf.WordWrap = True
    tf.AutoSize = 1  # shape to fit text
    return box


def fit_height(shape):
    shape.TextFrame.AutoSize = 0
    shape.Height = shape.TextFrame.TextRange.BoundHeight + 2
    return shape.Height


# --------------------------------------------------------------------------- build
def main():
    if os.path.exists(PPTX):
        os.remove(PPTX)  # our own previous output only; the template is never touched
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(TEMPLATE, True, True, False)   # read-only, untitled copy
    pres.SaveAs(PPTX, 24)                                          # ppSaveAsOpenXMLPresentation
    pres.Close()
    pres = app.Presentations.Open(PPTX, False, False, False)
    slide = pres.Slides(1)
    shapes = {s.Id: s for s in slide.Shapes}

    # ---- right column: top text block in the existing placeholder (id 47)
    top = shapes[47]
    top.Name = "ClaimC_Text"
    top.Left, top.Top, top.Width = COL_LEFT, COL_TOP, COL_WIDTH
    paras = [[(HEADING[0][0], True, HEADING[0][1]), (HEADING[1][0], True, HEADING[1][1])]]
    paras += [[(lead, True, BLACK), (rest, False, BLACK)] for lead, rest in TOP]
    paragraphs(top, paras, [48] + [BODY] * len(TOP), space_after=8)
    top.TextFrame.TextRange.Paragraphs(1).ParagraphFormat.SpaceAfter = 14
    y = top.Top + fit_height(top) + GAP

    # ---- figure replaces the placeholder chart (id 57)
    shapes[57].Delete()
    pic = slide.Shapes.AddPicture(FIG, 0, -1, COL_LEFT, y, COL_WIDTH, -1)
    pic.LockAspectRatio = True
    pic.Width = COL_WIDTH
    pic.Left = COL_LEFT
    pic.Name = "ClaimC_FigC"
    pic.AlternativeText = ("Fig. C. Atari Asterix periodic evaluation: DQN score 1-25M and Double DQN 18-25M; "
                           "DQN collapses after 17M while its max Q rises; Double DQN max Q stays near 7.2-7.6.")
    y = pic.Top + pic.Height + 4

    # ---- figure caption (existing placeholder id 58)
    cap = shapes[58]
    cap.Name = "ClaimC_FigC_Caption"
    cap.Left, cap.Top, cap.Width = COL_LEFT, y, COL_WIDTH
    paragraphs(cap, [[(FIG_CAPTION[:7], True, BLACK), (FIG_CAPTION[7:], False, BLACK)]], [CAPTION], 0)
    y = cap.Top + fit_height(cap) + GAP

    # ---- Table C (native table)
    n_rows, n_cols = len(TABLE), len(TABLE[0])
    tshape = slide.Shapes.AddTable(n_rows, n_cols, COL_LEFT, y, COL_WIDTH, 30 * n_rows)
    tshape.Name = "ClaimC_TableC"
    table = tshape.Table
    table.ApplyStyle("{5940675A-B579-460E-94D1-54222C63F5DA}", False)  # "No Style, Table Grid"
    for c, w in enumerate(TABLE_COL_W, start=1):
        table.Columns(c).Width = w
    for r in range(1, n_rows + 1):
        for c in range(1, n_cols + 1):
            cell = table.Cell(r, c)
            sh = cell.Shape
            tf = sh.TextFrame
            tf.MarginLeft = tf.MarginRight = 6
            tf.MarginTop = tf.MarginBottom = 2
            tr = tf.TextRange
            tr.Text = TABLE[r - 1][c - 1]
            tr.Font.Name, tr.Font.Size = FONT, TABLE_PT
            tr.Font.Bold = r == 1 or c == 4
            tr.Font.Color.RGB = WHITE if r == 1 else BLACK
            tr.ParagraphFormat.Alignment = 1 if c == 1 else 3  # left / right
            if r == 1:
                sh.Fill.Visible = True
                sh.Fill.Solid()
                sh.Fill.ForeColor.RGB = GREEN
            else:
                sh.Fill.Visible = False
            for b in (1, 2, 3, 4):  # top, left, bottom, right
                border = cell.Borders(b)
                border.Visible = True
                border.ForeColor.RGB = GREEN if b in (1, 3) else 0xD6F6ED
                border.Weight = 1.0 if b in (1, 3) else 0
                if b in (2, 4):
                    border.Visible = False
    for r in range(1, n_rows + 1):
        table.Rows(r).Height = 10  # shrink to content
    y = tshape.Top + tshape.Height + 4

    tcap = plain_box(slide, COL_LEFT, y, COL_WIDTH, "ClaimC_TableC_Caption")
    paragraphs(tcap, [[("Table C: ", True, BLACK),
                       ("Final evaluations on 100 held-out episodes; bias = mean max Q − observed "
                        "discounted return (clipped rewards).", False, BLACK)]], [CAPTION], 0)
    y = tcap.Top + fit_height(tcap) + GAP

    # ---- findings text
    fbox = plain_box(slide, COL_LEFT, y, COL_WIDTH, "ClaimC_Findings")
    paragraphs(fbox, [[(lead, True, BLACK), (rest, False, BLACK)] for lead, rest in FINDINGS],
               [BODY] * len(FINDINGS), space_after=6)
    bottom = fbox.Top + fit_height(fbox)

    # ---- verdicts: append one paragraph, leaving teammates' text untouched
    vbox = shapes[8]
    vtr = vbox.TextFrame.TextRange
    n_before = vtr.Paragraphs().Count
    idx = max(i for i in range(1, n_before + 1) if vtr.Paragraphs(i).Text.strip())  # last non-empty
    last = vtr.Paragraphs(idx)
    last.Characters(1, len(last.Text.rstrip("\r"))).InsertAfter("\r" + "".join(t for t, _ in VERDICT))
    para = vtr.Paragraphs(idx + 1)
    pos = para.Start
    for text, bold in VERDICT:
        ch = vtr.Characters(pos, len(text))
        ch.Font.Bold, ch.Font.Size, ch.Font.Name = bold, 36, FONT
        ch.Font.Color.RGB = BLACK
        pos += len(text)
    verdict_bottom = vbox.Top + vtr.BoundHeight

    # ---- Key Takeaways and Limitations (template Lorem ipsum replaced)
    kt = shapes[48]
    ktr = kt.TextFrame.TextRange
    head_runs = [("Key Takeaways and Limitations", True, BLACK)]
    kparas = [head_runs] + [[(lead, True, BLACK), (rest, False, BLACK)] for lead, rest in TAKEAWAYS]
    paragraphs(kt, kparas, [48] + [BODY] * len(TAKEAWAYS), space_after=4)
    ktr.Paragraphs(1).ParagraphFormat.SpaceAfter = 8
    kt_bottom = kt.Top + ktr.BoundHeight

    # ---- authors: replace the placeholder name only
    atr = shapes[50].TextFrame.TextRange
    found = atr.Find("Author 4")
    if found is not None:
        found.Text = "Matei Ciobanu"

    pres.Save()
    report = dict(right_column_bottom=round(bottom, 1), limit=COL_BOTTOM,
                  verdict_bottom=round(verdict_bottom, 1), verdict_limit=1066,
                  takeaways_bottom=round(kt_bottom, 1), takeaways_limit=pres.PageSetup.SlideHeight - 20,
                  authors=atr.Text.replace("\r", " | "))
    pres.Close()
    for k, v in report.items():
        print(f"{k}: {v}")
    ok = (report["right_column_bottom"] <= COL_BOTTOM and report["verdict_bottom"] <= 1066
          and report["takeaways_bottom"] <= report["takeaways_limit"])
    print("FIT OK" if ok else "OVERFLOW")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
