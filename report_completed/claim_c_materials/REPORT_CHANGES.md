# Changes made to the report (report_original → report_completed)

`report_original/` is untouched (SHA-256 stamp checked by `scripts/verify.py`). `report_completed/main.tex` is
produced deterministically by `scripts/integrate_main_tex.py`, which applies 23 exact, uniqueness-checked
replacements to `report_original/main.tex` (listed verbatim in `../integration_package/main_tex_edits.md`).
Only `\todo{...}` placeholders, the fourth-author placeholder, the empty "Target-update variant" bullet and the
template example table were replaced. No sentence written by another member was altered; style files, fonts and
margins are unchanged.

| # | Location | Change | Ownership / review |
|---|---|---|---|
| E1 | preamble | `\input{sections/deeprl_methods.tex}`, `\input{sections/claim4_conclusion.tex}` (macro definitions) | Matei |
| E2 | author block | "Group member 4" → Matei Ciobanu, 26-745-869, e-mail `\todo{UZH e-mail}` (no authoritative UZH address found locally) | **Matei: fill e-mail** |
| E3 | Scope, intro paragraph | `\todo{Claim 3 / Claims 3–4 …}` → "Claims 3–4; five MinAtar games … plus Atari Asterix for Claim 4" | shared, check |
| E4 | Scope list | Claim 4 item (`sections/claim4_scope.tex`), sub-claims 4.1–4.3 | Matei |
| E5 | Methodology intro | Deep RL implementation todo → `\DeepRLOverview` | **shared: Claim 3 author to check** |
| E6 | Algorithm/model | architecture/loss/replay/target/exploration todo → `\DeepRLModel` | **shared** |
| E7 | Environments | Deep RL environment todo → `\DeepRLEnvironments` (MinAtar + Atari, versions verified) | **shared** |
| E8–E9 | Hyperparameters | text todo → `\DeepRLHyperparameters`; table body → `sections/deeprl_hyperparameter_table.tex` (MinAtar & Atari columns, sources) | **shared** |
| E10 | Experimental setup | empty bullet "Target-update variant:" filled with one factual sentence; `sections/claim4_methods.tex` appended after the list | bullet: **Claim 3 author to check**; paragraph: Matei |
| E11 | Code availability | `\todo{plus Deep RL scripts and configs}` filled; repository-link `\todo` left for the group | group: add link |
| E12 | Computational requirements | Deep RL todo → `\DeepRLCompute` | shared |
| E13 | Results intro | optional Claim 4 todo → two sentences | Matei |
| E14 | Results | template example table `tab:comparison` (all todos) removed; its role is taken by Table `tab:c4_atari` | group: confirm |
| E15 | Results | `sections/claim4_results.tex` inserted after Claim 3, before "Results beyond the original paper" | Matei |
| E16 | Additional Deep RL experiments | todo → `sections/claim4_additional.tex` | Matei |
| E17 | Discussion | todo split: `\todo{… Claims 1–3}` kept for the group + `sections/claim4_discussion.tex` | Matei / group |
| E18–E19 | What was easy / difficult | todo kept for Claims 1–3 + `\ClaimFourEasy`, `\ClaimFourDifficult` | Matei / group |
| E20 | Conclusion | todo kept for Claims 1–3/overall + `\ClaimFourConclusion` | Matei / group |
| E21 | Member contributions | "Group member 4" → Matei's contributions (from git history) + `\todo` to confirm who launched the Atari runs and to credit `Caldas00` for the MinAtar code/runs in that member's entry | **Matei** |
| E22 | AI Use Disclosure | todo kept for Claims 1–3 + a red **DRAFT** statement for Claim 4 (Claude via Claude Code; ChatGPT for transcription of Atari terminal output) | **Matei must verify and complete; required** |
| E23 | Appendix "Additional Deep RL Results" | todo → `sections/claim4_appendix.tex` | Matei |
| bib | main.bib | +3 verified entries: `youngtian2019minatar`, `bellemare2013arcade`, `holm1979simple` (original 6 entries unchanged) | Matei |

New files: `sections/*.tex` (9), `tables_claim4/*.tex` (8, generated), `figures_claim4/*.pdf` (5, generated).

## Items requiring a human decision before submission
1. UZH e-mail for Matei (E2).
2. AI Use Disclosure (E22): the draft is truthful for this work session but must be completed for all AI use.
3. Member contributions (E21): confirm Atari execution; other members' entries remain `\todo`.
4. Shared methodology blocks E5–E12 describe runs that Claim 3 also uses: the Claim 3 author should confirm.
5. Abstract, Introduction, discussion of Claims 1–3, communication with authors, repository link: still `\todo`
   (other members' sections; not written here).
6. Page limit: not compiled here (no TeX installation; see OVERLEAF_INTEGRATION.md). Rough estimate of the main
   text (title → Conclusion): ≈6,200 words + 15 floats, i.e. close to the 12-page limit **before** the group adds
   the abstract, introduction and remaining discussion. Compile in Overleaf and, if needed, apply the trimming
   options listed in OVERLEAF_INTEGRATION.md §6.
