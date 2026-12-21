"""Apply the Claim 4 integration edits to report_completed/main.tex.

Every edit is an exact string replacement that must match exactly once in the
original report (report_original/main.tex is never modified). Re-running starts
again from report_original/main.tex, so the result is deterministic. The same
edit list is exported to claim_c_materials/../integration_package/main_tex_edits.md
for manual application in Overleaf.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # report_completed/
SRC = ROOT.parent / "report_original" / "main.tex"
DST = ROOT / "main.tex"

EDITS: list[tuple[str, str, str]] = [
    ("E1 preamble: load shared Deep RL and Claim 4 macro files",
     r"\input{math_commands.tex}" + "\n",
     r"\input{math_commands.tex}" + "\n"
     r"% Claim 4 / shared Deep RL text blocks (macros used below)." + "\n"
     r"\input{sections/deeprl_methods.tex}" + "\n"
     r"\input{sections/claim4_conclusion.tex}" + "\n"),

    ("E2 author block: fourth member",
     r"""      \name Group member 4 \email member4@uzh.ch \\
      \addr Student ID}""",
     r"""      \name Matei Ciobanu \email \todo{UZH e-mail} \\
      \addr 26-745-869}"""),

    ("E3 scope: Deep RL claims placeholder",
     r"(\todo{Claim~3 / Claims~3--4; state any subset of environments tested due to compute limits})",
     r"(Claims~3--4; because of compute limits we use the five MinAtar games for both and add a single full-Atari game, Asterix, for Claim~4)"),

    ("E4 scope: Claim 4 item",
     r"  \item \textbf{Claim 4:} \todo{precise and testable statement}." + "\n",
     r"\input{sections/claim4_scope.tex}" + "\n"),

    ("E5 methodology overview: Deep RL implementation",
     r"\todo{Deep RL implementation: authors' code vs.\ re-implementation, available checkpoints/hyperparameters, and what was missing.}",
     r"\DeepRLOverview"),

    ("E6 model description: architecture, loss, replay, target, exploration",
     r"\todo{describe the DQN/Double DQN neural network architecture, TD loss function, replay buffer, target-network update rule, exploration schedule, and any baselines.}",
     r"\DeepRLModel"),

    ("E7 environments: Deep RL",
     r"\todo{list exact environment names and versions, observation/action spaces, rewards, episode lengths, and preprocessing wrappers.}",
     r"\DeepRLEnvironments"),

    ("E8 hyperparameters: text",
     r"\todo{explain Deep RL hyperparameter selection and fill Table~\ref{tab:hyperparameters}.}",
     r"\DeepRLHyperparameters"),

    ("E9 hyperparameters: table body",
     r"""\caption{Hyperparameters used in our Deep RL experiments.}
\label{tab:hyperparameters}
\begin{center}
\begin{tabular}{lll}
\toprule
\textbf{Hyperparameter} & \textbf{Value} & \textbf{Source} \\
\midrule
Learning rate            & \todo{value} & \todo{paper / code / tuned} \\
Discount factor $\gamma$ & \todo{value} & \todo{paper / code / tuned} \\
Batch size               & \todo{value} & \todo{paper / code / tuned} \\
Number of environment steps & \todo{value} & \todo{paper / code / tuned} \\
\bottomrule
\end{tabular}
\end{center}""",
     r"\input{sections/deeprl_hyperparameter_table.tex}"),

    ("E10 experimental setup: empty target-update item (factual fill, Claim 3 authors to check)",
     r"""    \item \textbf{Target-update variant:}
\end{itemize}""",
     r"""    \item \textbf{Target-update variant:} Asterix was also trained with the target network copied every $12{,}000$ instead of $4{,}000$ steps (6 seeds per algorithm, all other settings unchanged); it is reported as supplementary (``Asterix, 12k'').
\end{itemize}

\input{sections/claim4_methods.tex}"""),

    ("E11 code availability: Deep RL scripts",
     r"\todo{plus Deep RL scripts and configs}",
     r"plus the Deep RL trainers in \texttt{src/}, the saved run configurations, and the analysis scripts for Claims~3 and~4"),

    ("E12 computational requirements: Deep RL",
     r"\todo{report hardware, per-run wall-clock time, total GPU hours, and any scale reductions for Deep RL runs.}",
     r"\DeepRLCompute"),

    ("E13 results summary: Claim 4 sentences",
     r"\todo{optional: add 1--2 sentences summarizing the main empirical Deep RL findings for Claim~4.}",
     r"For Claim~4, Double DQN's lower overestimation in MinAtar does not translate into higher scores or more stable learning, and the apparent link between changes in bias and in score is a measurement artefact. In a single matched full-Atari Asterix run, however, DQN's values rise while its score collapses, and Double DQN ends with a 3.7 times higher score, in line with the original paper."),

    ("E14 remove template example table (superseded by Table tab:c4_atari)",
     r"""\begin{table}[t]
\caption{Comparison between the original and the reproduced results (example
layout). We report the mean return and the 95\% confidence interval over
\todo{N} seeds.}
\label{tab:comparison}
\begin{center}
\begin{tabular}{lccc}
\toprule
\textbf{Environment} & \textbf{Original} & \textbf{Ours} & \textbf{Claim supported?} \\
\midrule
\todo{Env 1} & \todo{value} & \todo{value $\pm$ CI} & \todo{yes / partially / no} \\
\todo{Env 2} & \todo{value} & \todo{value $\pm$ CI} & \todo{yes / partially / no} \\
\bottomrule
\end{tabular}
\end{center}
\end{table}
""",
     r"""% Template example table "tab:comparison" removed: the comparison with the
% original paper's Atari numbers is Table~\ref{tab:c4_atari} (Claim 4).
"""),

    ("E15 results: Claim 4 block after Claim 3",
     r"""\subsection{Results beyond the original paper}""",
     r"""\input{sections/claim4_results.tex}

\subsection{Results beyond the original paper}"""),

    ("E16 additional Deep RL experiments",
     r"\todo{ablations, sensitivity to target update period $\tau$ / seeds, or additional environments.}",
     r"\input{sections/claim4_additional.tex}"),

    ("E17 discussion",
     r"\todo{Discussion of the results.}",
     r"""\todo{Discussion of the results for Claims~1--3.}

\input{sections/claim4_discussion.tex}"""),

    ("E18 what was easy",
     r"\todo{What was easy.}",
     r"""\todo{What was easy (Claims~1--3).}

\ClaimFourEasy"""),

    ("E19 what was difficult",
     r"\todo{What was difficult.}",
     r"""\todo{What was difficult (Claims~1--3).}

\ClaimFourDifficult"""),

    ("E20 conclusion",
     r"\todo{Conclusion.}",
     r"""\todo{Conclusion for Claims~1--3 and overall summary.}

\ClaimFourConclusion"""),

    ("E21 member contributions: member 4",
     r"    \item \textbf{Group member 4:} \todo{contributions}",
     r"    \item \textbf{Matei Ciobanu:} Claim~4. Statistical analysis of policy quality, stability and the bias--performance relationship on the group's MinAtar runs, including the reward-noise and target-update extensions; reproducibility audit of the DQN/Double DQN implementations and of the Claim~3/4 analyses; implementation of the full-Atari DQN/Double DQN trainer and analysis of the Asterix runs; the Claim~4 sections, the shared Deep RL methodology paragraphs and the Claim~4 appendix. \todo{Matei: state whether you also launched the RenkuLab Atari runs; the MinAtar code, runs and reward-noise runs were committed by another member (\texttt{Caldas00}) and should be credited in that member's entry.}"),

    ("E22 AI use disclosure (draft for Claim 4 part, to be completed truthfully)",
     r"\todo{AI use disclosure.}",
     r"""\todo{AI use disclosure for Claims~1--3 (each member).}
\todo{DRAFT for Claim~4 (Matei Ciobanu) -- verify, complete and remove this marker: Claude (Anthropic, via Claude Code) was used to write the Claim~4 analysis, table and plotting scripts in \texttt{claim\_c\_materials/scripts/}, to run the statistical analysis, and to draft the Claim~4 text, the shared Deep RL methodology paragraphs and the Claim~4 appendix. Every number in these sections is produced by those scripts from the archived run files, and the scripts were checked against the repository's earlier Claim~C tables and audit (\texttt{verify.py}). ChatGPT (OpenAI) was used to transcribe the Atari terminal output into the recovered tables described in Appendix~\ref{sec:c4-atari-data}. List here any further AI use for the audit, the Atari trainer or the poster, and how you checked the output.}"""),

    ("E23 appendix: additional Deep RL results",
     r"\todo{full hyperparameter tables, per-environment/per-seed learning curves, and extra Deep RL ablations.}",
     r"\input{sections/claim4_appendix.tex}"),
]


def apply(text: str) -> str:
    for name, old, new in EDITS:
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"{name}: expected exactly one match, found {count}")
        text = text.replace(old, new)
    return text


def export_markdown(path: Path):
    out = ["# main.tex edits for Claim 4 (apply in this order)\n",
           "Each edit replaces the exact OLD text with the NEW text. If OLD no longer exists in the",
           "shared Overleaf project because a teammate already changed that spot, merge by hand.\n"]
    for name, old, new in EDITS:
        out += [f"## {name}\n", "OLD:\n```latex", old.rstrip("\n"), "```\n", "NEW:\n```latex", new.rstrip("\n"), "```\n"]
    path.write_text("\n".join(out), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    DST.write_text(apply(SRC.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")  # keep LF like the original
    pkg = ROOT / "integration_package"
    pkg.mkdir(exist_ok=True)
    export_markdown(pkg / "main_tex_edits.md")
    print(f"applied {len(EDITS)} edits -> {DST}")
