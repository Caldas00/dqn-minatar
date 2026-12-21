import json
from pathlib import Path
from xml.parsers.expat import errors

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "MODELS"
RESULTS_DIR = ROOT / "claim_c" / "results"

GAMES = [
    "asterix",
    "breakout",
    "freeway",
    "seaquest",
    "space_invaders",
]

ALGORITHMS = ["dqn", "double"]


def read_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def experiment_type(set_name):
    if set_name.startswith("runs_paper_"):
        return "baseline"

    if set_name.startswith("runs_tuned_"):
        return "target_update"

    if set_name.startswith("runs_noise"):
        return "reward_noise"

    if set_name.startswith("runs_pilot_"):
        return "pilot"

    return "unknown"


def load_run(run_dir):
    config = read_json(run_dir / "config.json")["args"]
    final = read_json(run_dir / "final.json")

    greedy_path = run_dir / "eval_greedy.json"

    greedy = (
        read_json(greedy_path)
        if greedy_path.exists()
        else {}
    )

    set_name = run_dir.parent.name

    metadata = {
        "run_id": f"{set_name}/{run_dir.name}",
        "experiment": set_name,
        "experiment_type": experiment_type(set_name),
        "game": config["game"],
        "algorithm": config["algo"],
        "seed": config["seed"],
        "total_steps": config["total_steps"],
        "target_update": config["target_update"],
        "reward_noise": config.get("reward_noise", 0.0),
        "gamma": config["gamma"],
        "learning_rate": config["lr"],
        "network": config["net"],
        "batch_size": config["batch_size"],
        "buffer_size": config["buffer_size"],
        "eval_every": config["eval_every"],
        "eval_episodes": config["eval_episodes"],
        "eval_epsilon": config["eval_eps"],
        "eval_max_steps": config["eval_max_steps"],
        "final_eval_episodes": config["final_eval_episodes"],
    }

    # Run-level information
    run = {
        **metadata,

        "final_score": final["last"]["mean_score"],
        "final_maxq": final["last"]["mean_maxq"],
        "final_return": final["last"]["mean_return"],
        "final_bias": final["last"]["bias"],

        "best_score": final.get("best", {}).get(
            "mean_score", np.nan
        ),

        "best_step": final.get("best", {}).get(
            "step", np.nan
        ),

        "greedy_score": greedy.get(
            "mean_score", np.nan
        ),

        "greedy_bias": greedy.get(
            "bias", np.nan
        ),
    }

    # Evaluation-level information
    evaluations = pd.read_csv(run_dir / "eval.csv")

    for key, value in metadata.items():
        evaluations[key] = value

    return run, evaluations


def load_data(models_dir=MODELS_DIR):
    runs = []
    evaluations = []

    for run_dir in sorted(models_dir.glob("*/minatar_*")):

        if not run_dir.is_dir():
            continue

        if not (run_dir / "done").exists():
            print(f"Skipping unfinished run: {run_dir.name}")
            continue

        required_files = [
            "config.json",
            "final.json",
            "eval.csv",
        ]

        for filename in required_files:
            if not (run_dir / filename).exists():
                raise FileNotFoundError(
                    f"Missing {filename} in {run_dir}"
                )

        run, evals = load_run(run_dir)

        runs.append(run)
        evaluations.append(evals)

    if not runs:
        raise ValueError("No completed training runs found.")

    runs = pd.DataFrame(runs)

    evaluations = pd.concat(
        evaluations,
        ignore_index=True
    )

    return runs, evaluations


def validate_data(runs, evaluations):
    errors = []

    # 1. Duplicate training runs
    duplicates = runs.duplicated(
        subset=["experiment", "algorithm", "seed"]
    )

    if duplicates.any():
        errors.append("Duplicate training runs detected.")

    # 2. Duplicate evaluation timestamps
    duplicates = evaluations.duplicated(
        subset=["run_id", "step"]
    )

    if duplicates.any():
        errors.append("Duplicate evaluation timestamps.")

    # 3. Missing or non-finite primary scores
    if not np.isfinite(runs["final_score"]).all():
        errors.append("Invalid final scores detected.")

    if not np.isfinite(evaluations["mean_score"]).all():
        errors.append("Invalid evaluation scores detected.")

    # 4. Verify matched seeds
    for experiment, group in runs.groupby("experiment"):

        dqn_seeds = set(
            group.loc[
                group["algorithm"] == "dqn", "seed"
            ]
        )

        double_seeds = set(
            group.loc[
                group["algorithm"] == "double", "seed"
            ]
        )

        if dqn_seeds != double_seeds:
            errors.append(
                f"Unmatched seeds: {experiment}"
            )

    # 5. Verify evaluation schedules
    for run_id, group in evaluations.groupby("run_id"):

        total_steps = int(group["total_steps"].iloc[0])
        eval_every = int(group["eval_every"].iloc[0])

        expected_periodic_steps = set(
            range(eval_every, total_steps, eval_every)
        )

        expected_steps = expected_periodic_steps | {total_steps}

        actual_steps = set(group["step"])

        missing_steps = expected_steps - actual_steps
        unexpected_steps = actual_steps - expected_steps

        missing_periodic = expected_periodic_steps - actual_steps

        # Missing periodic evaluations affect longitudinal analysis.
        if missing_periodic:
            errors.append(
                f"Missing periodic evaluations in {run_id}: "
                f"{sorted(missing_periodic)}"
            )

        if unexpected_steps:
            errors.append(
                f"Unexpected evaluation steps in {run_id}: "
                f"{sorted(unexpected_steps)}"
            )

        # The final evaluation is available separately in final.json.
        if total_steps in missing_steps:
            print(
                f"WARNING: Missing final learning-curve evaluation "
                f"in {run_id}. Using final.json for final performance."
            )

        periodic = group[group["step"] < total_steps]
        final = group[group["step"] == total_steps]

        if not periodic["n_episodes"].eq(
            group["eval_episodes"].iloc[0]
        ).all():
            errors.append(
                f"Unexpected periodic episode count: {run_id}"
            )

        if not final.empty:
            if not final["n_episodes"].eq(
                group["final_eval_episodes"].iloc[0]
            ).all():
                errors.append(
                    f"Unexpected final episode count: {run_id}"
                )

    # 6. Verify bias calculation
    bias_valid = np.isclose(
        evaluations["bias"],
        evaluations["mean_maxq"] - evaluations["mean_return"],
        equal_nan=True,
    )

    if not bias_valid.all():
        errors.append("Inconsistent bias calculations.")

    # 7. Verify comparable recorded configurations
    comparison_fields = [
        "game",
        "total_steps",
        "target_update",
        "reward_noise",
        "gamma",
        "learning_rate",
        "network",
        "batch_size",
        "buffer_size",
        "eval_every",
        "eval_episodes",
        "eval_epsilon",
        "eval_max_steps",
        "final_eval_episodes",
    ]

    for experiment, group in runs.groupby("experiment"):
        for field in comparison_fields:
            if group[field].nunique(dropna=False) != 1:
                errors.append(
                    f"Inconsistent {field}: {experiment}"
                )

    # 8. Validate expected baseline runs
    baseline = runs[
        runs["experiment_type"] == "baseline"
    ]

    expected_pairs = {
        (game, algorithm, seed)
        for game in GAMES
        for algorithm in ALGORITHMS
        for seed in range(6)
    }

    actual_pairs = set(
        baseline[
            ["game", "algorithm", "seed"]
        ].itertuples(index=False, name=None)
    )

    if actual_pairs != expected_pairs:
        errors.append("Incomplete baseline experimental design.")

    return errors


def main():
    runs, evaluations = load_data()

    errors = validate_data(runs, evaluations)

    print("\n" + "=" * 65)
    print("CLAIM C - DATA AUDIT")
    print("=" * 65)

    print(f"\nCompleted runs: {len(runs)}")
    print(f"Evaluation records: {len(evaluations)}")

    print("\nExperimental configurations:")

    summary = (
        runs.groupby(
            ["experiment", "algorithm"]
        )
        .size()
        .unstack(fill_value=0)
    )

    print(summary.to_string())

    print("\nRuns by experiment type:")

    print(
        runs.groupby("experiment_type")
        .size()
        .to_string()
    )

    print("\nGreedy evaluations available:")
    print(runs["greedy_score"].notna().sum())

    print("\nNon-finite evaluation metrics:")

    for column in ["mean_maxq", "mean_return", "bias"]:
        count = (~np.isfinite(evaluations[column])).sum()
        print(f"{column}: {count}")

    print("\nValidation results:")

    if errors:
        for error in errors:
            print(f"WARNING: {error}")

        raise SystemExit(
            "\nValidation failed. Inspect the warnings."
        )

    print("All validation checks passed.")

    output_dir = RESULTS_DIR / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    runs.to_csv(
        output_dir / "runs.csv",
        index=False
    )

    evaluations.to_csv(
        output_dir / "evaluations.csv",
        index=False
    )

    print(f"\nDatasets saved to: {output_dir}")


if __name__ == "__main__":
    main()