"""Verification for the Claim 4 deliverables (no LaTeX compiler required).

1. Cross-checks per-run MinAtar metrics against the repository's earlier outputs
   (claim_c/results/data/runs.csv, audit/seed_metrics.csv,
   claim_c/results/tables/c4_diagnostics_per_run.csv).
2. Static LaTeX checks on report_completed/main.tex with all \\input files expanded:
   undefined \\ref / \\eqref targets, duplicate labels, undefined citation keys,
   missing \\includegraphics / \\input files, unbalanced environments and braces.
3. Confirms report_original/ is byte-identical to its git-untracked snapshot hash
   recorded at first run (detects accidental edits).
Writes analysis/verification_report.txt and exits non-zero on any failure.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import ANALYSIS, REPO

REPORT = REPO / "report_completed"
ORIG = REPO / "report_original"
lines, failures = [], []


def check(ok, msg):
    lines.append(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        failures.append(msg)


# --------------------------------------------------------------------------- 1. data cross-checks
m = pd.read_csv(ANALYSIS / "run_metrics.csv")
old = pd.read_csv(REPO / "claim_c" / "results" / "data" / "runs.csv")
j = m.merge(old, on="run_id", suffixes=("", "_old"))
check(len(j) == len(m) == 116, f"116 runs matched with claim_c runs.csv (got {len(j)})")
for c in ["final_score", "final_bias", "best_score", "greedy_score", "greedy_bias"]:
    a, b = j[c].to_numpy(float), j[c + "_old"].to_numpy(float)
    same = np.allclose(a, b, equal_nan=True, atol=1e-9)
    check(same, f"{c} identical to claim_c/results/data/runs.csv")

aud = pd.read_csv(REPO / "audit" / "seed_metrics.csv")
aud["run_id"] = aud.experiment + "/minatar_" + aud.game + "_" + aud.algorithm + "_s" + aud.seed.astype(str)
ja = m.merge(aud, on="run_id", suffixes=("", "_aud"))
check(len(ja) == 116, f"116 runs matched with audit/seed_metrics.csv (got {len(ja)})")
for ours, theirs in [("late_mean", "late_mean"), ("late_sd", "late_sd"), ("mdd", "drawdown"),
                     ("auc_norm", "auc_per_step"), ("late_bias", "late_bias"),
                     ("best_score", "selected_score"), ("peak", "peak")]:
    a, b = ja[ours].to_numpy(float), ja[theirs].to_numpy(float)
    check(np.allclose(a, b, atol=1e-9, equal_nan=True), f"{ours} identical to audit '{theirs}' (uniform 10-episode grid)")

diag = pd.read_csv(REPO / "claim_c" / "results" / "tables" / "c4_diagnostics_per_run.csv")
jd = m.merge(diag, on="run_id", suffixes=("", "_old"))
# The earlier Claim C diagnostics included the 100-episode 5M row as a final curve point;
# ours exclude it, so values differ slightly. Report the size of that difference.
for ours, theirs in [("r_bias_lag0", "bias_vs_score_lag0"), ("ac_score", "score_diff_autocorr"),
                     ("r_bias_nonoverlap", "bias_vs_score_nonoverlap")]:
    dmax = float(np.nanmax(np.abs(jd[ours] - jd[theirs])))
    same_sign_mean = np.sign(jd[ours].mean()) == np.sign(jd[theirs].mean())
    lines.append(f"INFO {ours} vs earlier '{theirs}': max |diff| = {dmax:.3f} "
                 f"; mean {jd[ours].mean():+.3f} vs {jd[theirs].mean():+.3f}")
    check(dmax < 0.15 and same_sign_mean, f"{ours} consistent with earlier analysis (max diff < 0.15, same mean sign)")

# --------------------------------------------------------------------------- 2. static LaTeX checks
def expand(path: Path, seen=None) -> str:
    seen = seen or set()
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"(?<!\\)%.*", "", text)  # strip comments

    def repl(mt):
        p = REPORT / mt.group(1)
        if p.suffix != ".tex":
            p = p.with_suffix(".tex")
        check(p.exists(), f"\\input file exists: {mt.group(1)}")
        if not p.exists() or p in seen:
            return ""
        seen.add(p)
        return expand(p, seen)
    return re.sub(r"\\input\{([^}]+)\}", repl, text)


tex = expand(REPORT / "main.tex")
# guidance environments are not typeset (\showguidancefalse); refs inside them are irrelevant
typeset = re.sub(r"\\begin\{guidance\}.*?\\end\{guidance\}", "", tex, flags=re.S)
labels = re.findall(r"\\label\{([^}]+)\}", typeset)
dups = {l for l in labels if labels.count(l) > 1}
check(not dups, f"no duplicate labels {sorted(dups) if dups else ''}")
refs = set(re.findall(r"\\(?:ref|eqref|autoref)\{([^}]+)\}", typeset))
undefined = sorted(r for r in refs - set(labels) if not r.startswith("#"))
check(not undefined, f"all references defined {undefined if undefined else ''}")
bib = (REPORT / "main.bib").read_text(encoding="utf-8")
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cites = set()
for grp in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])?\{([^}]+)\}", typeset):
    cites.update(k.strip() for k in grp.split(","))
missing = sorted(cites - keys)
check(not missing, f"all citation keys in main.bib {missing if missing else ''}")
for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", typeset):
    check((REPORT / g).exists(), f"figure exists: {g}")
for env in set(re.findall(r"\\begin\{(\w+\*?)\}", typeset)):
    nb = len(re.findall(r"\\begin\{" + re.escape(env) + r"\}", typeset))
    ne = len(re.findall(r"\\end\{" + re.escape(env) + r"\}", typeset))
    check(nb == ne, f"environment '{env}' balanced ({nb} begin / {ne} end)")
body = re.sub(r"\\[{}]", "", typeset)
check(body.count("{") == body.count("}"), f"braces balanced ({body.count('{')} / {body.count('}')})")
dollars = len(re.findall(r"(?<!\\)\$", typeset))
check(dollars % 2 == 0, f"even number of unescaped $ ({dollars})")
lines.append(f"INFO {len(labels)} labels, {len(refs)} referenced, {len(cites)} citation keys used: {sorted(cites)}")

# rough length estimate of the main content (title .. end of Conclusion), excluding floats
main_part = typeset.split(r"\subsubsection*{Member Contributions}")[0]
no_floats = re.sub(r"\\begin\{(table|figure)\}.*?\\end\{\1\}", "", main_part, flags=re.S)
words = len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", no_floats)))
n_floats = len(re.findall(r"\\begin\{(?:table|figure)\}\[t\]", main_part))
lines.append(f"INFO main-text words (approx., without floats): {words}; top floats in main text: {n_floats}")

# --------------------------------------------------------------------------- 3. original untouched
h = hashlib.sha256()
for p in sorted(ORIG.rglob("*")):
    if p.is_file():
        h.update(p.relative_to(ORIG).as_posix().encode())
        h.update(p.read_bytes())
digest = h.hexdigest()
stamp = ANALYSIS / "report_original.sha256"
if not stamp.exists():
    stamp.write_text(digest)
check(stamp.read_text().strip() == digest, "report_original/ unchanged since first verification run")

(ANALYSIS / "verification_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
