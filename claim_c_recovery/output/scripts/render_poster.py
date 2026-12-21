"""Render a PowerPoint poster to PNG (and optionally PDF) via PowerPoint COM.

Usage: python render_poster.py <in.pptx|in.potx> <out.png> [width_px] [out.pdf]
"""
import os
import sys
import win32com.client

src, png = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
width = int(sys.argv[3]) if len(sys.argv) > 3 else 2400
pdf = os.path.abspath(sys.argv[4]) if len(sys.argv) > 4 else None

app = win32com.client.Dispatch("PowerPoint.Application")
pres = app.Presentations.Open(src, True, True, False)
ratio = pres.PageSetup.SlideHeight / pres.PageSetup.SlideWidth
pres.Slides(1).Export(png, "PNG", width, int(round(width * ratio)))
if pdf:
    pres.SaveAs(pdf, 32)  # ppSaveAsPDF
pres.Close()
print("rendered", png, pdf or "")
