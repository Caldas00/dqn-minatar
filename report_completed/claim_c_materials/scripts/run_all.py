"""Regenerate every Claim 4 artefact: analysis CSVs, figures, LaTeX tables, the
integrated main.tex, the Overleaf integration package, and the verification report.
Usage (from any directory):  python -B report_completed/claim_c_materials/scripts/run_all.py
Requirements: Python 3.11+, numpy>=2, pandas, scipy, matplotlib (no GPU, no training)."""
import runpy
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for script in ["minatar_analysis.py", "atari_analysis.py", "make_figures.py", "make_tables.py",
               "integrate_main_tex.py"]:
    print(f"--- {script}")
    runpy.run_path(str(HERE / script), run_name="__main__")

# Overleaf integration package: only the files needed for Claim 4 + shared Deep RL text
pkg = ROOT / "integration_package"
for sub in ["sections", "tables_claim4", "figures_claim4"]:
    if (pkg / sub).exists():
        shutil.rmtree(pkg / sub)
    shutil.copytree(ROOT / sub, pkg / sub)
for f in (pkg / "figures_claim4").glob("*.png"):
    f.unlink()
bib = (ROOT / "main.bib").read_text(encoding="utf-8")
(pkg / "bib_additions.bib").write_text(bib[bib.index("% ---- Added for Claim 4"):], encoding="utf-8")
shutil.copy(HERE.parent / "OVERLEAF_INTEGRATION.md", pkg / "README.md")
print("--- verify.py")
runpy.run_path(str(HERE / "verify.py"), run_name="__main__")
