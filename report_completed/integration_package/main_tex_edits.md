# main.tex edits for Claim 4 (apply in this order)

Each edit replaces the exact OLD text with the NEW text. If OLD no longer exists in the
shared Overleaf project because a teammate already changed that spot, merge by hand.

## E1 preamble: load shared Deep RL and Claim 4 macro files

OLD:
```latex
\input{math_commands.tex}
```

NEW:
```latex
\input{math_commands.tex}
% Claim 4 / shared Deep RL text blocks (macros used below).
\input{sections/deeprl_methods.tex}
\input{sections/claim4_conclusion.tex}
```

## E2 author block: fourth member

OLD:
```latex
      \name Group member 4 \email member4@uzh.ch \\
      \addr Student ID}
```

NEW:
```latex
      \name Matei Ciobanu \email \todo{UZH e-mail} \\
      \addr 26-745-869}
```

## E3 scope: Deep RL claims placeholder

OLD:
```latex
(\todo{Claim~3 / Claims~3--4; state any subset of environments tested due to compute limits})
```

NEW:
```latex
(Claims~3--4; because of compute limits we use the five MinAtar games for both and add a single full-Atari game, Asterix, for Claim~4)
```

## E4 scope: Claim 4 item

OLD:
```latex
  \item \textbf{Claim 4:} \todo{precise and testable statement}.
```

NEW:
```latex
\input{sections/claim4_scope.tex}
```

## E5 methodology overview: Deep RL implementation

OLD:
```latex
\todo{Deep RL implementation: authors' code vs.\ re-implementation, available checkpoints/hyperparameters, and what was missing.}
```

NEW:
```latex
\DeepRLOverview
```

## E6 model description: architecture, loss, replay, target, exploration

OLD:
```latex
\todo{describe the DQN/Double DQN neural network architecture, TD loss function, replay buffer, target-network update rule, exploration schedule, and any baselines.}
```

NEW:
```latex
\DeepRLModel
```

## E7 environments: Deep RL

OLD:
```latex
\todo{list exact environment names and versions, observation/action spaces, rewards, episode lengths, and preprocessing wrappers.}
```

NEW:
```latex
\DeepRLEnvironments
```

## E8 hyperparameters: text

OLD:
```latex
\todo{explain Deep RL hyperparameter selection and fill Table~\ref{tab:hyperparameters}.}
```

NEW:
```latex
\DeepRLHyperparameters
```

## E9 hyperparameters: table body

OLD:
```latex
\caption{Hyperparameters used in our Deep RL experiments.}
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
\end{center}
```

NEW:
```latex
\input{sections/deeprl_hyperparameter_table.tex}
```

## E10 experimental setup: empty target-update item (factual fill, Claim 3 authors to check)

OLD:
```latex
    \item \textbf{Target-update variant:}
\end{itemize}
```

NEW:
```latex
    \item \textbf{Target-update variant:} Asterix was also trained with the target network copied every $12{,}000$ instead of $4{,}000$ steps (6 seeds per algorithm, all other settings unchanged); it is reported as supplementary (``Asterix, 12k'').
\end{itemize}

\input{sections/claim4_methods.tex}
```

## E11 code availability: Deep RL scripts

OLD:
```latex
\todo{plus Deep RL scripts and configs}
```

NEW:
```latex
plus the Deep RL trainers in \texttt{src/}, the saved run configurations, and the analysis scripts for Claims~3 and~4
```

## E12 computational requirements: Deep RL

OLD:
```latex
\todo{report hardware, per-run wall-clock time, total GPU hours, and any scale reductions for Deep RL runs.}
```

NEW:
```latex
\DeepRLCompute
```

## E13 results summary: Claim 4 sentences

OLD:
```latex
\todo{optional: add 1--2 sentences summarizing the main empirical Deep RL findings for Claim~4.}
```

NEW:
```latex
For Claim~4, Double DQN's lower overestimation in MinAtar does not translate into higher scores or more stable learning, and the apparent link between changes in bias and in score is a measurement artefact. In a single matched full-Atari Asterix run, however, DQN's values rise while its score collapses, and Double DQN ends with a 3.7 times higher score, in line with the original paper.
```

## E14 remove template example table (superseded by Table tab:c4_atari)

OLD:
```latex
\begin{table}[t]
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
```

NEW:
```latex
% Template example table "tab:comparison" removed: the comparison with the
% original paper's Atari numbers is Table~\ref{tab:c4_atari} (Claim 4).
```

## E15 results: Claim 4 block after Claim 3

OLD:
```latex
\subsection{Results beyond the original paper}
```

NEW:
```latex
\input{sections/claim4_results.tex}

\subsection{Results beyond the original paper}
```

## E16 additional Deep RL experiments

OLD:
```latex
\todo{ablations, sensitivity to target update period $\tau$ / seeds, or additional environments.}
```

NEW:
```latex
\input{sections/claim4_additional.tex}
```

## E17 discussion

OLD:
```latex
\todo{Discussion of the results.}
```

NEW:
```latex
\todo{Discussion of the results for Claims~1--3.}

\input{sections/claim4_discussion.tex}
```

## E18 what was easy

OLD:
```latex
\todo{What was easy.}
```

NEW:
```latex
\todo{What was easy (Claims~1--3).}

\ClaimFourEasy
```

## E19 what was difficult

OLD:
```latex
\todo{What was difficult.}
```

NEW:
```latex
\todo{What was difficult (Claims~1--3).}

\ClaimFourDifficult
```

## E20 conclusion

OLD:
```latex
\todo{Conclusion.}
```

NEW:
```latex
\todo{Conclusion for Claims~1--3 and overall summary.}

\ClaimFourConclusion
```

## E21 member contributions: member 4

OLD:
```latex
    \item \textbf{Group member 4:} \todo{contributions}
```

NEW:
```latex
    \item \textbf{Matei Ciobanu:} Claim~4. Statistical analysis of policy quality, stability and the bias--performance relationship on the group's MinAtar runs, including the reward-noise and target-update extensions; reproducibility audit of the DQN/Double DQN implementations and of the Claim~3/4 analyses; implementation of the full-Atari DQN/Double DQN trainer and analysis of the Asterix runs; the Claim~4 sections, the shared Deep RL methodology paragraphs and the Claim~4 appendix. \todo{Matei: state whether you also launched the RenkuLab Atari runs; the MinAtar code, runs and reward-noise runs were committed by another member (\texttt{Caldas00}) and should be credited in that member's entry.}
```

## E22 AI use disclosure (draft for Claim 4 part, to be completed truthfully)

OLD:
```latex
\todo{AI use disclosure.}
```

NEW:
```latex
\todo{AI use disclosure for Claims~1--3 (each member).}
\todo{DRAFT for Claim~4 (Matei Ciobanu) -- verify, complete and remove this marker: Claude (Anthropic, via Claude Code) was used to write the Claim~4 analysis, table and plotting scripts in \texttt{claim\_c\_materials/scripts/}, to run the statistical analysis, and to draft the Claim~4 text, the shared Deep RL methodology paragraphs and the Claim~4 appendix. Every number in these sections is produced by those scripts from the archived run files, and the scripts were checked against the repository's earlier Claim~C tables and audit (\texttt{verify.py}). ChatGPT (OpenAI) was used to transcribe the Atari terminal output into the recovered tables described in Appendix~\ref{sec:c4-atari-data}. List here any further AI use for the audit, the Atari trainer or the poster, and how you checked the output.}
```

## E23 appendix: additional Deep RL results

OLD:
```latex
\todo{full hyperparameter tables, per-environment/per-seed learning curves, and extra Deep RL ablations.}
```

NEW:
```latex
\input{sections/claim4_appendix.tex}
```
