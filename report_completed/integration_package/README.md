# Integrating Claim 4 into the shared Overleaf project

Everything needed is in `report_completed/integration_package/`:

```
integration_package/
  sections/                 9 .tex files (new; Claim 4 + shared Deep RL text)
  tables_claim4/            8 generated .tex tables
  figures_claim4/           5 vector PDF figures
  bib_additions.bib         3 verified BibTeX entries to append to main.bib
  main_tex_edits.md         the 23 edits to main.tex, verbatim OLD → NEW, in order
  README.md                 this guide
```

Nothing in the package overwrites an existing Overleaf file: all files are new and live in three new folders.
The only existing files you edit are `main.tex` (by hand, 23 local edits) and `main.bib` (append).

## 1. Before you start (protect teammates' work)
1. In Overleaf: **Menu → Download → Source** to keep a backup zip of the current shared project.
2. Open **History** and note the latest version; teammates may have changed `main.tex` since
   `report_original/` was downloaded. The edits below are anchored on short placeholder strings, so most will
   still apply; any spot a teammate already filled must be merged by hand (never overwrite their text).
3. Tell the group you are editing `main.tex` for ~15 minutes to avoid simultaneous edits of the same lines.

## 2. Upload files
In the Overleaf file tree (project root, next to `main.tex`):
1. **New Folder** `sections` → upload all 9 files from `integration_package/sections/`.
2. **New Folder** `tables_claim4` → upload the 8 files.
3. **New Folder** `figures_claim4` → upload the 5 PDFs.
Folder names must match exactly (paths are referenced as `sections/...`, `tables_claim4/...`, `figures_claim4/...`).

## 3. Bibliography
Open `main.bib`, scroll to the end and paste the contents of `bib_additions.bib`
(`youngtian2019minatar`, `bellemare2013arcade`, `holm1979simple`). If a teammate already added one of these
works under another key, keep theirs and rename the key in our `.tex` files instead (search the `sections/` folder).

## 4. Edits to main.tex (open `main_tex_edits.md` side by side)
Apply E1–E23 in order. Each edit: use Overleaf search (Ctrl+F) for a short, distinctive part of the OLD text,
check that the surrounding text is still the placeholder, and replace it with NEW.

| Edit | Find (short anchor) | Replace with | If a teammate already filled it |
|---|---|---|---|
| E1 | `\input{math_commands.tex}` | add two `\input{sections/...}` lines after it | always apply |
| E2 | `Group member 4` (author block) | Matei Ciobanu / 26-745-869 / `\todo{UZH e-mail}` | — |
| E3 | `\todo{Claim~3 / Claims~3--4;` | sentence fragment | keep theirs if compatible |
| E4 | `\item \textbf{Claim 4:} \todo` | `\input{sections/claim4_scope.tex}` | — |
| E5 | `\todo{Deep RL implementation:` | `\DeepRLOverview` | keep theirs, delete the macro use; check overlap |
| E6 | `\todo{describe the DQN/Double DQN neural network` | `\DeepRLModel` | same |
| E7 | `\todo{list exact environment names` | `\DeepRLEnvironments` | same |
| E8 | `\todo{explain Deep RL hyperparameter selection` | `\DeepRLHyperparameters` | same |
| E9 | body of `\begin{table}` with `tab:hyperparameters` (caption → `\end{center}`) | `\input{sections/deeprl_hyperparameter_table.tex}` | merge rows |
| E10 | `\item \textbf{Target-update variant:}` + `\end{itemize}` | filled bullet + `\input{sections/claim4_methods.tex}` | keep their bullet text |
| E11 | `\todo{plus Deep RL scripts and configs}` | text | — |
| E12 | `\todo{report hardware, per-run wall-clock` | `\DeepRLCompute` | merge |
| E13 | `\todo{optional: add 1--2 sentences` | two sentences | — |
| E14 | template table with `\label{tab:comparison}` | comment | if a teammate filled this table, keep it and skip E14 |
| E15 | `\subsection{Results beyond the original paper}` | prepend `\input{sections/claim4_results.tex}` | — |
| E16 | `\todo{ablations, sensitivity to target update` | `\input{sections/claim4_additional.tex}` | — |
| E17 | `\todo{Discussion of the results.}` | todo for Claims 1–3 + `\input{sections/claim4_discussion.tex}` | keep their discussion, add the `\input` after it |
| E18 | `\todo{What was easy.}` | + `\ClaimFourEasy` | append macro after their text |
| E19 | `\todo{What was difficult.}` | + `\ClaimFourDifficult` | same |
| E20 | `\todo{Conclusion.}` | + `\ClaimFourConclusion` | same |
| E21 | `\item \textbf{Group member 4:}` | Matei's contribution line | — |
| E22 | `\todo{AI use disclosure.}` | todo + DRAFT statement | **complete it truthfully, then remove the todo marker** |
| E23 | `\todo{full hyperparameter tables, per-environment` | `\input{sections/claim4_appendix.tex}` | append after their content |

The macros `\DeepRL...` and `\ClaimFour...` are defined in `sections/deeprl_methods.tex` and
`sections/claim4_conclusion.tex`; E1 must be applied before any of them is used. If you prefer plain text in
`main.tex`, copy the macro bodies (between the outer braces) to the corresponding place instead.

## 5. Compile and check
1. Recompile (pdfLaTeX, the project's default). Then **Logs and output files**: there should be no
   "Undefined control sequence", "Citation ... undefined", "Reference ... undefined", or "File ... not found".
2. Check that Figures `claim4_association`, `claim4_atari` and Tables `tab:c4_primary`, `tab:c4_atari` appear
   in Section 4 near their first reference, and that the Claim 4 appendix tables are readable.
3. Turn the guidance boxes off (already `\showguidancefalse`) and search the PDF for red text: the remaining red
   items are deliberately left for the group (abstract, introduction, Claims 1–3 discussion, e-mail, AI
   disclosure, member contributions, repository link, acknowledgments).

## 6. Page budget (main content = title → end of Conclusion ≤ 12 pages)
This package was not compiled locally (no TeX installation available), so the page count is unverified. The
estimated main text is close to the limit once the group's abstract/introduction/discussion are added. If over,
trim in this order (each is a self-contained cut; do not shrink fonts or margins):
1. Move Figure `fig:c4_association` (in `sections/claim4_results.tex`) to the appendix file; the text still
   carries the key numbers (saves ≈ ⅓ page).
2. Replace the "MinAtar versus Atari" paragraph in `sections/claim4_discussion.tex` by its first two sentences
   plus the final two sentences, and move the list (i)–(v) to the appendix (≈ ⅓ page).
3. Move Table `tab:c4_primary` to the appendix and keep the pooled W/30 counts in the 4.1 text (≈ ¼ page).
4. Shorten `\DeepRLEnvironments` and `\DeepRLModel` (shared text; coordinate with the Claim 3 author).

## 7. Updating numbers later
All numbers come from scripts. After any data change run
`python -B report_completed/claim_c_materials/scripts/run_all.py` and re-upload `tables_claim4/` and
`figures_claim4/`. Numbers typed in the prose of `sections/claim4_*.tex` are listed in
`claim_c_materials/ANALYSIS_REPORT.md` for cross-checking.
