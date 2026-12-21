"""Dump the shape inventory of a PowerPoint file (positions in points, text, fonts).

Usage: python inspect_poster.py <file.pptx|file.potx> [out.txt]
Uses PowerPoint COM automation (Windows). Opens the file read-only / untitled.
"""
import sys
import win32com.client

path = sys.argv[1]
out = open(sys.argv[2], "w", encoding="utf-8") if len(sys.argv) > 2 else sys.stdout

app = win32com.client.Dispatch("PowerPoint.Application")
pres = app.Presentations.Open(path, True, True, False)  # ReadOnly, Untitled, WithWindow=False
print(f"slide size: {pres.PageSetup.SlideWidth} x {pres.PageSetup.SlideHeight} pt; slides={pres.Slides.Count}", file=out)


def dump(shape, indent=""):
    line = (f"{indent}[{shape.ZOrderPosition}] id={shape.Id} name={shape.Name!r} type={shape.Type} "
            f"L={shape.Left:.1f} T={shape.Top:.1f} W={shape.Width:.1f} H={shape.Height:.1f}")
    try:
        if shape.Fill.Visible:
            line += f" fill=#{shape.Fill.ForeColor.RGB:06x}(BGR)"
    except Exception:
        pass
    print(line, file=out)
    if shape.Type == 6:  # group
        for s in shape.GroupItems:
            dump(s, indent + "    ")
    if shape.HasTextFrame and shape.TextFrame.HasText:
        tr = shape.TextFrame.TextRange
        for i in range(1, tr.Paragraphs().Count + 1):
            p = tr.Paragraphs(i)
            txt = p.Text.replace("\r", "").replace("\x0b", " / ")
            if txt.strip():
                print(f"{indent}    P{i} [{p.Font.Name} {p.Font.Size} b={p.Font.Bold} col={p.Font.Color.RGB:06x}] {txt[:220]}",
                      file=out)
    if getattr(shape, "HasTable", 0):
        t = shape.Table
        for r in range(1, t.Rows.Count + 1):
            cells = [t.Cell(r, c).Shape.TextFrame.TextRange.Text for c in range(1, t.Columns.Count + 1)]
            print(f"{indent}    row{r}: {cells}", file=out)


for slide in pres.Slides:
    print(f"--- slide {slide.SlideIndex} layout={slide.CustomLayout.Name}", file=out)
    for shape in slide.Shapes:
        dump(shape)
pres.Close()
