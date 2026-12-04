from itertools import product

import numpy as np
from scipy import stats


def mean_se(values):
    values = np.asarray(values, dtype=float)

    mean = values.mean()
    se = values.std(ddof=1) / np.sqrt(len(values))

    return mean, se


def confidence_interval(values, confidence=0.95):
    values = np.asarray(values, dtype=float)

    n = len(values)
    mean = values.mean()
    se = values.std(ddof=1) / np.sqrt(n)

    critical = stats.t.ppf(
        (1 + confidence) / 2,
        df=n - 1
    )

    margin = critical * se

    return mean - margin, mean + margin


def exact_sign_flip_test(
    differences,
    alternative="greater"
):
    differences = np.asarray(
        differences,
        dtype=float
    )

    observed = differences.mean()

    permutations = np.array(
        list(product([-1, 1], repeat=len(differences)))
    )

    simulated = (
        permutations * differences
    ).mean(axis=1)

    tolerance = 1e-12

    if alternative == "greater":
        p = np.mean(
            simulated >= observed - tolerance
        )

    elif alternative == "less":
        p = np.mean(
            simulated <= observed + tolerance
        )

    elif alternative == "two-sided":
        p = np.mean(
            np.abs(simulated)
            >= abs(observed) - tolerance
        )

    else:
        raise ValueError(
            f"Invalid alternative: {alternative}"
        )

    return float(p)


def holm_correction(p_values):
    p_values = np.asarray(
        p_values,
        dtype=float
    )

    m = len(p_values)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted_sorted = np.maximum.accumulate(
        sorted_p * np.arange(m, 0, -1)
    )

    adjusted_sorted = np.minimum(
        adjusted_sorted,
        1.0
    )

    adjusted = np.empty(m)

    adjusted[order] = adjusted_sorted

    return adjusted


def paired_comparison(
    dqn,
    double,
    alternative="greater"
):
    dqn = np.asarray(dqn, dtype=float)
    double = np.asarray(double, dtype=float)

    if dqn.shape != double.shape:
        raise ValueError("Unmatched paired observations.")

    if len(dqn) < 2:
        raise ValueError("At least two pairs are required.")

    if not (
        np.isfinite(dqn).all()
        and np.isfinite(double).all()
    ):
        raise ValueError("Non-finite paired observations.")

    differences = double - dqn

    dqn_mean, dqn_se = mean_se(dqn)
    double_mean, double_se = mean_se(double)

    ci_low, ci_high = confidence_interval(differences)

    if np.all(differences == 0):
        t_statistic = 0.0
        p_value = 1.0

    else:
        t_statistic, p_value = stats.ttest_rel(
            double,
            dqn,
            alternative=alternative
        )

    permutation_p = exact_sign_flip_test(
        differences,
        alternative=alternative
    )

    return {
        "n_pairs": len(differences),

        "dqn_mean": dqn_mean,
        "dqn_se": dqn_se,

        "double_mean": double_mean,
        "double_se": double_se,

        "mean_difference": differences.mean(),
        "median_difference": np.median(differences),

        "difference_sd": differences.std(ddof=1),

        "ci_low": ci_low,
        "ci_high": ci_high,

        "t_statistic": t_statistic,
        "p_value": p_value,
        "permutation_p": permutation_p,

        "double_higher": int((differences > 0).sum()),
        "dqn_higher": int((differences < 0).sum()),
        "ties": int((differences == 0).sum()),
    }