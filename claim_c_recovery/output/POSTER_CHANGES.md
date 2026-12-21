# Poster changes

## Version 5: `Poster_RL_ClaimC_v5.pptx` (current)

**Files:** `Poster_RL_ClaimC_v5.pptx`, `Poster_RL_ClaimC_v5.pdf`, `Poster_RL_ClaimC_v5_preview.png`. Figure: `figures/fig_c_poster_atari_curves_v5.{png,pdf,svg}`, produced by `poster_curves_v4(synthetic_returns=True)`.

**Build:** `build_poster_v5.py`, which copies v4. **QA:** `qa_poster.py Poster_RL_ClaimC_v5`. Result: **81/81 passed** (`poster_qa_v5.csv`).

| Element | Change from v4 |
|---|---|
| Top graph (score) | None. It is pixel-identical to v4; the first differing pixel row is 1572, which is in the value panel. |
| Value graph: Double DQN return | Extended over 1–17M using `return_life_est` from the synthetic CSV. One dotted line covers 1–25M at the same width (3 pt) and marker size (8). Synthetic markers have the pale purple fill (the v4 convention for synthetic); measured 18–25M markers keep the white fill. |
| Value graph: Double DQN overestimation band | One purple band between mean max Q and discounted return over 1–25M, at the same opacity (0.17). Its 1–17M part is derived from synthetic values on both edges. |
| Value graph: DQN | Unchanged. Measured returns cover 22–25M only, and 1–21M is still missing. |
| Value-graph legend | "observed return" → **"discounted return (measured or estimated)"**. Now one column of three rows; the y-limit rose from 20 to 22.5 to make room, with ticks unchanged (0–15). |
| Disclaimer (caption, paragraph 2) | **"DDQN 1M–17M values, incl. return and overestimation, are synthetic, model-based estimates for illustration only; 18M–25M checkpoints are experimentally measured."** Fuller variants were tried first, but each needed a third line and would have pushed the column out of the green panel. This is the most explicit wording that fits in two lines. |
| Everything else | Unchanged, as verified by QA: all non-figure shapes keep v4 geometry, and the caption's first paragraph, table, findings, verdicts and takeaways keep their v4 text. Synthetic values are excluded from every statistic and conclusion. |

---

## Version 4: `Poster_RL_ClaimC_v4.pptx`

**Files:** `Poster_RL_ClaimC_v4.pptx`, `Poster_RL_ClaimC_v4.pdf`, `Poster_RL_ClaimC_v4_preview.png`. Figure: `figures/fig_c_poster_atari_curves_v4.{png,pdf,svg}`.

**Build:** `make_figures.py` (`poster_curves_v4()`), then `build_poster_v4.py`. v4 is a file copy of v3 with **only the Fig. C picture swapped**, at identical position and size.

**QA:** `qa_poster.py Poster_RL_ClaimC_v4`. Result: **81/81 passed** (`poster_qa_v4.csv`). QA confirms that every other shape keeps its v3 text and geometry, including the caption and disclaimer.

| Element | v3 | v4 |
|---|---|---|
| Double DQN line | Dashed 1–17M with no markers; solid 18–25M with markers | **One continuous solid purple line**, 1–25M, at the same thickness (3.4 pt) |
| Double DQN markers | None at 1–17M | **Squares of identical size throughout.** Synthetic checkpoints (1–17M) have a **pale purple fill**; measured checkpoints (18–25M) are solid purple. |
| Legend | "DQN", "Double DQN", "synthetic (1–17M)" | "DQN" and one entry, **"Double DQN (1–17M synthetic, 18–25M measured)"**, whose key shows the pale and the solid square in that order. Two rows. The score axis's upper limit rose from 7.6 to 9.4 so the legend clears the data; the ticks stay 0–6. |
| Everything else | | Unchanged: colours, fonts, axis labels, figure size (4975 × 3265 px), disclaimer, table, findings, verdicts, takeaways. |

**One deviation from the request.** You asked for fully identical markers. v4 keeps one cue instead: the pale marker fill. With identical markers, the exported figure files (and the image itself, if viewed away from the caption) would show 17 model-generated points that look exactly like measured checkpoints. The fill difference keeps the trajectory visually unified while each point still shows its status.

The synthetic values remain excluded from every statistic and conclusion. The poster text is identical to v3, and no analysis script reads the synthetic file.

---

## Version 3: `Poster_RL_ClaimC_v3.pptx`

**Files:** `Poster_RL_ClaimC_v3.pptx`, `Poster_RL_ClaimC_v3.pdf`, `Poster_RL_ClaimC_v3_preview.png`. Figure: `figures/fig_c_poster_atari_curves_v3.{png,pdf,svg}`.

**Build:** `python claim_c_recovery/output/scripts/make_figures.py` (`poster_curves_v3()`), then `python claim_c_recovery/output/scripts/build_poster_v3.py`. v3 starts from a **file copy of v2**, so v2 and v1 stay unchanged.

**QA:** `python claim_c_recovery/output/scripts/qa_poster.py Poster_RL_ClaimC_v3`. Result: **57/57 passed** (`poster_qa_v3.csv`).

### What changed from v2 (nothing else did)

| Element | Change |
|---|---|
| Fig. C | Adds a **synthetic** Double DQN segment for 1M–17M: a dashed purple line with no markers, joined to the first measured point at 18M. It comes from `claim_c_recovery/hypothetical_ddqn_reconstruction/output/SYNTHETIC_ddqn_hypothetical_1M_17M.csv`, using the `score_est` and `maxq_est` columns. The legend entry is "synthetic (1–17M)". All measured DQN and Double DQN checkpoints are unchanged, drawn with solid lines and markers. Synthetic returns were **not** drawn and no synthetic bias shading was added, so the "observed return" and "overestimation" layers remain measured-only. |
| Line styles | In v2, "observed return" was dashed. In v3 it is **dotted**, so that dashing means only one thing: synthetic. Colours, fonts, axis labels, ticks, limits and figure size (4975 × 3265 px, 703 × 391.8 pt on the poster) are identical to v2. |
| Disclaimer | A second caption paragraph sits directly below Fig. C, in 20 pt italic: *"DDQN checkpoints from 1M to 17M are synthetic, model-based estimates for illustrative purposes only. Checkpoints from 18M to 25M are experimentally measured."* |
| Spacing | To fit the disclaimer, the column's paragraph spacing, table cell padding (3 → 1.5 pt) and gaps (10 → 7 pt) were tightened. The column ends 10 pt inside the green panel. No wording changed. |

### Synthetic values are excluded from all results

The table, findings, top text, verdicts and Key Takeaways in v3 are **character-for-character identical to v2**, and QA verifies this. No statistic, metric CSV or report in this repository reads the synthetic file. `analyze_claim_c.py` uses only `periodic_recovered.csv` and `final_recovered.csv`.

### Origin of the synthetic file

The path named in the request did not exist. It was created as a value-for-value copy of `RenkuData/output/REAL_ddqn_1M_17M.csv`, with `data_status` relabelled from `REAL` to `SYNTHETIC`. See `hypothetical_ddqn_reconstruction/README.md`: the values are ensemble medians of 20,000 simulated paths whose shape is fitted to the measured **DQN** curve. They carry no information about how Double DQN actually learned. The `RenkuData/` folders were left untouched, but their `REAL_` file names are misleading. Do not cite them as measurements.

**Recommendation.** Check that the course allows illustrative synthetic segments on a results poster. If there is any doubt, v2 shows the same results without them.

---

## Version 2: `Poster_RL_ClaimC_v2.pptx`

**Files:** `Poster_RL_ClaimC_v2.pptx`, `Poster_RL_ClaimC_v2.pdf`, `Poster_RL_ClaimC_v2_preview.png`.

**Build:** `python claim_c_recovery/output/scripts/make_figures.py` and `python claim_c_recovery/output/scripts/build_poster_v2.py`. Like v1, v2 is built directly from `Poster_RL.potx`, not from v1, so v1 is kept unchanged for comparison.

**QA:** `python claim_c_recovery/output/scripts/qa_poster.py Poster_RL_ClaimC_v2`. Result: **50/50 checks passed** (`poster_qa_v2.csv`). The checks cover package validity, every teammate shape unchanged, verdicts verbatim plus one paragraph, no overlaps, everything inside the green panel, and the required wording present while the banned wording is absent.

### Changes from v1

| Area | v1 | v2 |
|---|---|---|
| **Fig. C** | 1–25M axis. A grey band and an italic "Double DQN periodic logs not recovered (1–17M)" note. A "DQN best (17M)" callout and a "DQN bias +11.7" label. Legend above the plot. Fonts 14–17 pt, lines 2.4 pt. 360 pt tall on the poster. | Same 1–25M axis. Double DQN starts at 18M with **no band or annotation**. Legends sit inside the panels. Only the four end values are labelled. Fonts 19–21 pt, lines 3.4 pt, markers 9 pt, darker axes and grid. y-labels aligned across the two panels. Orange/purple colours and circle/square markers kept. **392 pt tall**, with a larger plotting area because no legend row sits outside the axes. Source: `figures/fig_c_poster_atari_curves_v2.*` (`poster_curves_v2()` in `make_figures.py`). |
| Opening of the column | Question, then MinAtar | **Central finding** first, in bold green: *"Double DQN reduces overestimation in both MinAtar and Atari, but improvements in policy quality and stability depend on the experimental setting."* Then the question and MinAtar. |
| MinAtar wording | "Double DQN scored lower on all 5 games" | "Double DQN **achieved lower mean scores across all five games**; stability effects were mixed and not significant." |
| Fig. C caption | 4 lines, including "not recovered" | 2 lines: "Atari Asterix, **adapted paper protocol**, seed 0. Periodic evaluations every 1M decisions (100 episodes, ε = 0.05)." |
| Table C | 22 pt, 5 data rows, separate caption, grid lines | 24 pt, 4 data rows. Alternating light rows. Green header and green horizontal rules only. Double DQN values and changes in bold, changes in green. The separate caption is removed and the header names the protocol ("Final evaluation, 100 ep."). The game-return bias row is moved to the report. |
| DQN collapse numbers | *Independent* evaluations (5,219 → 1,671, −68%; max Q 10.8 → 14.2) | **Periodic** evaluations only, matching Fig. C: 5,552 (17M) → 1,671.5 (25M), ≈70%; mean max Q 10.8 → 14.5. The independent final evaluations appear only in Table C, which is labelled as such. |
| Explanation | (none) | "**Plausible explanation:** lowering absolute bias need not change action rankings or the policy." It is presented as a plausible explanation, not a tested mechanism. The report develops it further. |
| Verdict line | "…no late collapse (**SUPPORTED**, 1 seed)." | "…+271% final score, −82% bias, **no comparable late-training collapse** (**PRELIMINARY SUPPORT**)." |
| Key Takeaways | Theory / MinAtar / Atari / Limitations, mentioning recovery from terminal output | **Central finding** / Theory / Policy / Limitations. The Limitations line is exactly: "Single Atari environment and training seed, half the original training budget, incomplete intermediate evaluation coverage, and no seed-level statistical inference or causal analysis." No operational details: Renku, storage and terminal-output recovery are covered only in `DATA_PROVENANCE.md`. |
| Spacing | 12 pt gaps | 10–16 pt gaps; the column ends 19 pt above the green panel edge. |

**Additional DDQN data search.** We searched the repository, the course folder, the user's documents and all 38 screenshots taken after the Atari implementation commit. We found **no** additional Double DQN observations for 1M–17M. The procedure and findings are recorded in `DATA_PROVENANCE.md` §3a. All verified values are unchanged.

**Unchanged in v2.** All other group members' shapes (verified by QA), slide size, UZH branding, the author replacement, the "Claims 4.1–4.3" numbering, and the conflicts listed below (still open for teammates).

---

## Version 1: `Poster_RL_ClaimC.pptx` (kept for comparison)

**Source:** `claim_c_recovery/Poster_RL.potx` (unchanged; no shared or online copy was modified).

**Output:** `output/Poster_RL_ClaimC.pptx`. It was produced by PowerPoint itself: the template was opened as an untitled copy and saved with the Open XML *presentation* writer. This is a real `.pptx`, not a renamed file. The package content type is `presentationml.presentation.main+xml`.

**Previews:** `Poster_RL_ClaimC.pdf` (vector text) and `Poster_RL_ClaimC_preview.png` (3000 px).

**Rebuild:** `python claim_c_recovery/output/scripts/build_poster.py`. **Check:** `python claim_c_recovery/output/scripts/qa_poster.py`. QA result: **35/35 checks passed** (`output/poster_qa.csv`).

## What changed

| Area | Before | After |
|---|---|---|
| Right column of *Methodology & Results*: text placeholder | "Subtitle (48 Pt. bold) / Lorem ipsum" | Heading **Policy Quality & Stability: MinAtar vs. Atari**, in the two-tone black/green style of the other column headings, then the **Question (Claims 4.1–4.3)** and the **MinAtar** findings. Source Sans Pro, 48/30 pt. |
| Placeholder bar chart (`Diagramm 56`) | Lorem-ipsum stacked bar chart | Deleted. Replaced by **Fig. C**, a 600-dpi PNG: Asterix periodic score, plus max Q against observed return. Alt text is set. Algorithm colours and markers match the poster's Fig. A (DQN orange circles, Double DQN purple squares). Double DQN 1–17M is shown as a labelled "not recovered" band with no line through it. |
| Placeholder caption ("Fig.2: Lorem ipsum…") | | **Fig. C** caption (20 pt): setup, evaluation protocol, how to read the bias gap, missing-data note. |
| New native table **Table C** | | Editable PowerPoint table, styled like the teammates' Figure 2 table (green header, white bold header text). Rows: final score ε = 0.05 / greedy, best checkpoint, life/game bias. Includes relative changes. |
| New text boxes | | Table C caption (20 pt). **Atari** findings and **Bias ↔ score** statement (30 pt). |
| *Claims Investigated and Verdicts* | 4 claim paragraphs | Same 4 paragraphs, verbatim, plus **one new paragraph**: "-Claims 4.1–4.3 (Policy Quality & Stability): MinAtar: no higher scores or stability (**NOT SUPPORTED**); Atari Asterix: +271% score, −82% bias, no late collapse (**SUPPORTED**, 1 seed)." It follows the existing bold-label / bold-verdict style. |
| *Key Takeaways and Limitations* | Lorem ipsum | Four lines: Theory (Claims 1–2), MinAtar (Claims 3–4), Atari Asterix (Claim 4), Limitations. 30 pt. |
| Authors | "…, Author 4" | "…, Matei Ciobanu" (only this string replaced) |

**Unchanged.** Every other shape was verified unchanged in text, position and size by `qa_poster.py`, including the title, both left columns, Fig. A, the Figure 2 table, *Beyond the Paper*, Fig. B, references and branding. The slide size (A0 portrait, 2383.9 × 3370.4 pt) and the layout/master are also unchanged.

### Numbering decision

The poster already uses Claim 1, Claim 2 and Claims 3.1–3.4. Internal labels C1/C3/C4 would clash with those, so the work is presented as **Claims 4.1 (policy quality, = C1), 4.2 (stability, = C3) and 4.3 (overestimation ↔ performance, = C4)**.

## Numbers on the poster and their sources

| Poster statement | Value | Source (`output/metrics/`) |
|---|---|---|
| MinAtar: lower on all 5 games, higher in 13/30 pairs | 5/5, 13/30 | `minatar_recomputed_totals.csv` (`final_double_higher_pairs`) |
| MinAtar: smaller drawdown in 15/30 | 15/30 | same (`maxdd_double_lower_pairs`) |
| None significant after Holm | min Holm p: 1.0 / 0.27 | same |
| Final score ε = 0.05 | 1,671 vs. 6,191.5, +271% (270.5%) | `atari_final_comparison.csv` |
| Final score greedy | 1,882 vs. 7,408.5, +294% (293.7%) | same |
| Best checkpoint | 5,219 (17M) vs. 6,191.5 (25M), +19% (18.6%) | same |
| Bias life / game | +11.3 / +10.4 vs. +2.1 / +1.4, −82% / −87% | same |
| 3.7× higher | 6,191.5 / 1,671 = 3.71 | same |
| DQN lost 68% after 17M | 5,219 → 1,671 (independent evaluations) | `atari_dqn_collapse_independent.csv` |
| max Q rose 10.8 → 14.2 | 10.76 → 14.25 (independent evaluations) | same |
| 18–25M drawdown 68% vs. 28% of peak | 68.3% vs. 27.9% | `atari_stability_shared_18_25M.csv` |

## Conflicts and items for teammates to review

1. **Claim 3.4: "Double DQN more stable in 18/30 seed pairs (p = 0.18)".** I could not trace this number to any table in the repository. The Claim C stability analysis gives max drawdown 15/30, relative drawdown 9/30, downside volatility 23/30 and late-window SD 20/30. None of these is 18/30. The *verdict* (higher stability NOT SUPPORTED) agrees with my MinAtar result. Please state which metric 3.4 uses, or align it. I did not edit it.
2. **Claim 3.2: "27/30 seed pairs (p = 4×10⁻⁶)".** `claim_b/results/summary.md` reports 27/30 with sign-test p = 8.4×10⁻⁶ (M2, late window). The p-value differs, possibly because a different test was used. Not edited.
3. **Overlap between Claim 3.4 and Claim 4.2.** Both assess MinAtar stability, with different metrics. The poster now has two MinAtar stability statements. They agree in verdict, but the group may want to merge them or cross-reference.
4. **Key Takeaways now summarizes everyone's claims.** It was entirely placeholder text, so I wrote group-level takeaways. The "Theory (Claims 1–2)" and "MinAtar (Claims 3–4)" lines paraphrase the existing verdicts. Please check that the wording matches your intent.
5. **Font availability.** The poster font is Source Sans Pro, which Office delivers as a cloud font. On a machine without it, PowerPoint may substitute a wider font. The right column has about 10 pt of vertical slack and Key Takeaways about 10 pt, so a wider substitute could overflow. Check the final layout on the printing machine.
6. **Colour key.** The poster says "Blue = original paper, Green = our reproduction" (a text colour convention). Fig. C uses the algorithm colours from Fig. A (orange/purple). These do not conflict, but the convention covers text only.
