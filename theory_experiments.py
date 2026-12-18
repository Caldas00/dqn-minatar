"""
Reproduction & Theoretical Verification Suite for van Hasselt et al. (2016)
"Deep Reinforcement Learning with Double Q-learning"

Covers:
- Step E1.2: Deterministic bounds (Theorem 1 & Result R1) via epigraph SLSQP [commented out in __main__]
- Step E1.3: Figure 1 reproduction (Gaussian N(0,1), 10,000 reps, 95% CIs)
- Step E1.4: Uniform[-1,1] Theorem 2 verification (10^6 samples, Q & Double Q with SEs)
- Step E1.5: Action-gap x correlation analysis (m=2 analytical curves + independent MC heatmaps)
- Step E1.6: Exact 3x3 Figure 2 reproduction using numerically stable Chebyshev polynomial fits

Requirements: numpy, scipy, matplotlib
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import Chebyshev
from scipy.optimize import minimize
from scipy.stats import norm

# =============================================================================
# Configuration
# =============================================================================
FAST_MODE = False  # Full-scale paper runs (runs in ~15s when run_e1_2 is skipped)
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=300)
    plt.close(fig)
    print(f"  -> Saved {OUT_DIR}/{name}.pdf (.png)")


# =============================================================================
# Step E1.2: Numerical Verification of Theorem 1 & Result R1 (SLSQP)
# =============================================================================
def run_e1_2():
    print("\n=== STEP E1.2: Deterministic Bounds (Epigraph SLSQP, ftol=1e-10) ===")
    C = 1.0
    m_values = [2, 4, 8, 16, 32, 64, 128] if FAST_MODE else [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    rng = np.random.default_rng(42)

    lb_th_list, lb_num_list = [], []
    ub_th_list, ub_num_list = [], []

    print(f"{'m':>5} | {'LB Theory':>10} | {'LB SLSQP':>10} | {'LB Err':>9} | {'UB Theory':>10} | {'UB SLSQP':>10} | {'UB Err':>9}")
    print("-" * 78)

    for m in m_values:
        n_starts = (10 if m <= 32 else 3) if FAST_MODE else (100 if m <= 64 else (20 if m <= 256 else 5))

        def obj_min(x): return x[-1]
        def jac_min(x):
            g = np.zeros(m + 1)
            g[-1] = 1.0
            return g

        def obj_max(x): return -x[0]
        def jac_max(x):
            g = np.zeros(m)
            g[0] = -1.0
            return g

        cons_min = [
            {"type": "eq", "fun": lambda x: np.sum(x[:-1]), "jac": lambda x: np.append(np.ones(m), 0.0)},
            {"type": "eq", "fun": lambda x: np.sum(x[:-1] ** 2) - m * C, "jac": lambda x: np.append(2 * x[:-1], 0.0)},
            {"type": "ineq", "fun": lambda x: x[-1] - x[:-1], "jac": lambda x: np.hstack([-np.eye(m), np.ones((m, 1))])},
        ]
        cons_max = [
            {"type": "eq", "fun": lambda x: np.sum(x), "jac": lambda x: np.ones(m)},
            {"type": "eq", "fun": lambda x: np.sum(x ** 2) - m * C, "jac": lambda x: 2 * x},
        ]

        best_lb, best_ub = np.inf, -np.inf
        for _ in range(n_starts):
            e0 = rng.normal(0, 1, m)
            e0 -= np.mean(e0)
            e0 *= np.sqrt(m * C / np.sum(e0 ** 2))

            res_min = minimize(
                obj_min, np.append(e0, np.max(e0)), method="SLSQP", jac=jac_min,
                constraints=cons_min, options={"ftol": 1e-10, "maxiter": 500}
            )
            if res_min.success and res_min.fun < best_lb:
                best_lb = res_min.fun

            res_max = minimize(
                obj_max, e0, method="SLSQP", jac=jac_max,
                constraints=cons_max, options={"ftol": 1e-10, "maxiter": 500}
            )
            if res_max.success and (-res_max.fun) > best_ub:
                best_ub = -res_max.fun

        lb_th = np.sqrt(C / (m - 1))
        ub_th = np.sqrt((m - 1) * C)
        lb_th_list.append(lb_th)
        lb_num_list.append(best_lb)
        ub_th_list.append(ub_th)
        ub_num_list.append(best_ub)

        print(f"{m:5d} | {lb_th:10.6f} | {best_lb:10.6f} | {abs(best_lb - lb_th):9.2e} | "
              f"{ub_th:10.6f} | {best_ub:10.6f} | {abs(best_ub - ub_th):9.2e}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(m_values, ub_th_list, "r-", lw=2, label=r"Upper bound $\sqrt{(m-1)C}$")
    ax.loglog(m_values, ub_num_list, "ro", ms=6, mfc="none", mew=1.5, label="SLSQP Max")
    ax.loglog(m_values, lb_th_list, "b-", lw=2, label=r"Lower bound $\sqrt{C/(m-1)}$")
    ax.loglog(m_values, lb_num_list, "bs", ms=6, mfc="none", mew=1.5, label="SLSQP Min")
    ax.set_xlabel("Number of actions $m$")
    ax.set_ylabel(r"Deterministic Q-learning error $\epsilon_Q$ ($C=1$)")
    ax.set_title("Tight Deterministic Bounds (SLSQP Verification)")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend()
    save_fig(fig, "fig_e1_2_deterministic_bounds")


# =============================================================================
# Steps E1.3 & E1.4: Figure 1 Reproduction & Uniform[-1,1] Theorem 2 Check
# =============================================================================
def run_e1_3_and_e1_4():
    print("\n=== STEP E1.3: Figure 1 Reproduction (Gaussian N(0,1), 10,000 reps) ===")
    rng = np.random.default_rng(123)
    rng_ext = np.random.default_rng(124)
    m_vals = [2, 4, 8, 10, 16, 32, 64, 128, 256, 512, 1024] 
    n_reps = 10_000  # Original Fig. 1 used 100 reps; 10,000 reduces SE by 10x

    q_means, q_cis = [], []
    dq_means, dq_cis = [], []

    print(f"{'m':>4} | {'Q-Learning Bias (95% CI)':>26} | {'Double Q Bias (95% CI)':>26}")
    print("-" * 64)
    for m in m_vals:
        cur_rng = rng if m <= 64 else rng_ext
        e1 = cur_rng.normal(0, 1, (n_reps, m))
        e2 = cur_rng.normal(0, 1, (n_reps, m))

        q_vals = np.max(e1, axis=1)
        argmax_a = np.argmax(e1, axis=1)
        dq_vals = e2[np.arange(n_reps), argmax_a]

        qm, qci = np.mean(q_vals), 1.96 * np.std(q_vals, ddof=1) / np.sqrt(n_reps)
        dqm, dqci = np.mean(dq_vals), 1.96 * np.std(dq_vals, ddof=1) / np.sqrt(n_reps)
        q_means.append(qm); q_cis.append(qci)
        dq_means.append(dqm); dq_cis.append(dqci)
        print(f"{m:4d} | {qm:+.4f} +/- {qci:.4f}       | {dqm:+.4f} +/- {dqci:.4f}")

    fig, ax = plt.subplots(figsize=(8.0, 4))
    x = np.arange(len(m_vals))
    w = 0.38
    ax.bar(x - w / 2, q_means, width=w, yerr=q_cis, capsize=2.5, color="#E67E22", edgecolor="k", lw=0.6, label="Q-learning")
    ax.bar(x + w / 2, dq_means, width=w, yerr=dq_cis, capsize=2.5, color="#2980B9", edgecolor="k", lw=0.6, label="Double Q-learning")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in m_vals])
    ax.set_xlabel("Number of actions $m$")
    ax.set_ylabel("Overestimation bias")
    ax.set_title("Reproduction of Figure 1 (Gaussian $\\mathcal{N}(0,1)$, 10,000 reps; orig.: 100)")
    ax.legend()
    ax.grid(axis="y", ls="--", alpha=0.4)
    save_fig(fig, "fig_e1_3_figure1_repro")

    print("\n=== STEP E1.4: Uniform[-1,1] Theorem 2 Verification (10^6 samples) ===")
    n_unif = 200_000 if FAST_MODE else 1_000_000
    print(f"{'m':>4} | {'Theory (m-1)/(m+1)':>18} | {'Q MC +/- SE':>21} | {'|Q Err|':>9} | {'Double Q MC +/- SE':>22}")
    print("-" * 86)
    for m in [2, 4, 8, 10, 16, 32]:
        u1 = rng.uniform(-1, 1, (n_unif, m))
        u2 = rng.uniform(-1, 1, (n_unif, m))

        q_samples = np.max(u1, axis=1)
        a_hat = np.argmax(u1, axis=1)
        dq_samples = u2[np.arange(n_unif), a_hat]

        q_mc = np.mean(q_samples)
        q_se = np.std(q_samples, ddof=1) / np.sqrt(n_unif)
        dq_mc = np.mean(dq_samples)
        dq_se = np.std(dq_samples, ddof=1) / np.sqrt(n_unif)
        th = (m - 1) / (m + 1)

        print(f"{m:4d} | {th:18.6f} | {q_mc:.6f} +/- {q_se:.6f} | {abs(q_mc - th):9.2e} | {dq_mc:+.6f} +/- {dq_se:.6f}")


# =============================================================================
# Step E1.5: Action-Gap x Correlation Analysis (Heatmaps & m=2 Phase Diagram)
# =============================================================================
def run_e1_5():
    print("\n=== STEP E1.5: Action Gap x Correlation Grid (Independent Reference Check) ===")
    rng = np.random.default_rng(7)
    Deltas = np.array([0.0, 0.1, 0.5, 1.0, 2.0])
    rhos = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 0.99])
    m_list = [2, 8, 10, 64]
    n_mc = 50_000 if FAST_MODE else 200_000

    grids = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    axes = axes.ravel()

    for idx, m in enumerate(m_list):
        grid = np.zeros((len(Deltas), len(rhos)))
        max_err = 0.0
        max_se = 0.0

        for i, D in enumerate(Deltas):
            # Gap structure: 1 optimal action at 0, remaining m-1 actions at -D
            true_q = np.zeros(m)
            true_q[1:] = -D

            # Main MC sample
            e1 = rng.normal(0, 1, (n_mc, m))
            eta = rng.normal(0, 1, (n_mc, m))
            q_est = true_q + e1
            a_hat = np.argmax(q_est, axis=1)

            # Independent sample for m > 2 convex-combination identity check (avoids circularity)
            if m > 2:
                e1_ref = rng.normal(0, 1, (n_mc, m))
                q_ref = true_q + e1_ref
                a_ref = np.argmax(q_ref, axis=1)
                b_q_ref = np.mean(np.max(q_ref, axis=1))
                b_dq0_ref = np.mean(true_q[a_ref])

            for j, r in enumerate(rhos):
                e2 = r * e1 + np.sqrt(1 - r ** 2) * eta
                samples = true_q[a_hat] + e2[np.arange(n_mc), a_hat]
                val = np.mean(samples)
                se = np.std(samples, ddof=1) / np.sqrt(n_mc)
                grid[i, j] = val
                max_se = max(max_se, se)

                if m == 2:
                    th = -D * norm.cdf(-D / np.sqrt(2)) + r * (1.0 / np.sqrt(np.pi)) * np.exp(-D ** 2 / 4.0)
                else:
                    th = (1 - r) * b_dq0_ref + r * b_q_ref
                max_err = max(max_err, abs(val - th))

        grids[m] = grid
        print(f"  m={m:2d}: max |MC - Ref| = {max_err:.4f} (max cell SE = {max_se:.4f})")

        ax = axes[idx]
        vmax = max(abs(grid.min()), abs(grid.max()))
        im = ax.imshow(grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", origin="lower")
        ax.set_xticks(range(len(rhos)))
        ax.set_xticklabels([f"{r:.2f}" for r in rhos])
        ax.set_yticks(range(len(Deltas)))
        ax.set_yticklabels([f"{d:.1f}" for d in Deltas])
        ax.set_title(f"$m = {m}$")
        if idx >= 2:
            ax.set_xlabel(r"Estimator correlation $\rho$")
        if idx % 2 == 0:
            ax.set_ylabel(r"Action gap $\Delta$ ($\sigma=1$)")

        for i in range(len(Deltas)):
            for j in range(len(rhos)):
                txt_color = "white" if abs(grid[i, j]) > 0.6 * vmax else "black"
                ax.text(j, i, f"{grid[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=txt_color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(r"Expected Double Q-Learning Bias $B_{\mathrm{DoubleQ}}(\Delta, \rho)$", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig_e1_5_heatmap")

    grid2 = grids[2]
    vmax2 = max(abs(grid2.min()), abs(grid2.max()))
    fig_m2, ax_m2 = plt.subplots(figsize=(5.5, 4.2))
    im2 = ax_m2.imshow(grid2, cmap="RdBu_r", vmin=-vmax2, vmax=vmax2, aspect="auto", origin="lower")
    ax_m2.set_xticks(range(len(rhos)))
    ax_m2.set_xticklabels([f"{r:.2f}" for r in rhos])
    ax_m2.set_yticks(range(len(Deltas)))
    ax_m2.set_yticklabels([f"{d:.1f}" for d in Deltas])
    ax_m2.set_xlabel(r"Estimator correlation $\rho$")
    ax_m2.set_ylabel(r"Action gap $\Delta$ ($\sigma=1$)")
    ax_m2.set_title(r"Expected Double Q-Learning Bias ($m = 2$)")
    for i in range(len(Deltas)):
        for j in range(len(rhos)):
            txt_color = "white" if abs(grid2[i, j]) > 0.6 * vmax2 else "black"
            ax_m2.text(j, i, f"{grid2[i, j]:+.2f}", ha="center", va="center", fontsize=9, color=txt_color)
    fig_m2.colorbar(im2, ax=ax_m2, fraction=0.046, pad=0.04)
    fig_m2.tight_layout()
    save_fig(fig_m2, "fig_e1_5_heatmap_m2")

    # Analytical zero-bias curve & slice plot for m=2
    D_dense = np.linspace(0, 3.0, 300)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for r in [0.0, 0.25, 0.5, 0.75, 1.0]:
        b_th = -D_dense * norm.cdf(-D_dense / np.sqrt(2)) + r * (1.0 / np.sqrt(np.pi)) * np.exp(-D_dense ** 2 / 4.0)
        ax1.plot(D_dense, b_th, lw=2, label=rf"$\rho = {r:.2f}$")
    ax1.axhline(0, color="k", ls="--", lw=0.8)
    ax1.set_xlabel(r"Action gap $\Delta / \sigma$")
    ax1.set_ylabel(r"Expected bias $B_{\mathrm{DoubleQ}} / \sigma$")
    ax1.set_title(r"Analytical Bias Slices ($m=2$)")
    ax1.legend()
    ax1.grid(True, ls="--", alpha=0.4)

    rho_star = np.sqrt(np.pi) * D_dense * np.exp(D_dense ** 2 / 4.0) * norm.cdf(-D_dense / np.sqrt(2))
    ax2.plot(D_dense, rho_star, "k-", lw=2, label=r"Zero-bias curve $\rho^*(\Delta)$")
    ax2.fill_between(D_dense, rho_star, 1.0, color="#E74C3C", alpha=0.2, label="Overestimation ($B > 0$)")
    ax2.fill_between(D_dense, 0.0, rho_star, color="#3498DB", alpha=0.2, label="Underestimation ($B < 0$)")
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel(r"Action gap $\Delta / \sigma$")
    ax2.set_ylabel(r"Critical correlation $\rho^*(\Delta)$")
    ax2.set_title(r"Zero-Bias Phase Diagram ($m=2$)")
    ax2.legend()
    ax2.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    save_fig(fig, "fig_e1_5_theorem4_slices")


# =============================================================================
# Step E1.6: Exact 3x3 Figure 2 Reproduction (Chebyshev Basis)
# =============================================================================
def fit_poly_action_set(true_fn, degree, all_int, s_eval, shift=0):
    """Fit 10 polynomials in an orthogonal Chebyshev basis on [-6, 6] by omitting 2 adjacent interior points."""
    preds = np.zeros((10, len(s_eval)))
    train_pts = []
    for i in range(10):
        idx = (i + shift) % 10
        omit = [-5 + idx, -4 + idx]
        s_train = np.array([x for x in all_int if x not in omit])
        y_train = true_fn(s_train)
        poly = Chebyshev.fit(s_train, y_train, deg=degree, domain=[-6.0, 6.0])
        preds[i] = poly(s_eval)
        train_pts.append((s_train, y_train))
    return preds, train_pts


def run_e1_6():
    print("\n=== STEP E1.6: Exact Figure 2 Reproduction (Chebyshev Basis) ===")
    all_int = np.arange(-6, 7, dtype=float)
    s_eval = np.linspace(-6, 6, 1201)

    configs = [
        ("sin(s), d=6",       r"$Q_*(s,a)=\sin(s),\; d=6$",    lambda s: np.sin(s),             6),
        ("2exp(-s^2), d=6",   r"$Q_*(s,a)=2e^{-s^2},\; d=6$",  lambda s: 2 * np.exp(-(s ** 2)), 6),
        ("2exp(-s^2), d=9",   r"$Q_*(s,a)=2e^{-s^2},\; d=9$",  lambda s: 2 * np.exp(-(s ** 2)), 9),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), sharex=True)
    for row, (label, title, fn, deg) in enumerate(configs):
        true_y = fn(s_eval)
        preds_q, train_pts = fit_poly_action_set(fn, deg, all_int, s_eval, shift=0)
        preds_q2, _ = fit_poly_action_set(fn, deg, all_int, s_eval, shift=5)

        max_q = np.max(preds_q, axis=0)
        argmax_q = np.argmax(preds_q, axis=0)
        dq_val = preds_q2[argmax_q, np.arange(len(s_eval))]

        q_err = max_q - true_y
        dq_err = dq_val - true_y
        q_bias, dq_bias = np.mean(q_err), np.mean(dq_err)
        q_med, dq_med = np.median(q_err), np.median(dq_err)

        print(f"  {label:<16} | Q mean={q_bias:+.4f} (med={q_med:+.4f}) | Double Q mean={dq_bias:+.4f} (med={dq_med:+.4f})")

        # Col 0: True V*(s) + 1 action fit + its 11 samples
        ax = axes[row, 0]
        s_tr0, y_tr0 = train_pts[0]
        ax.plot(s_eval, true_y, color="#8E44AD", lw=2.0, label="True $V_*(s)$")
        ax.plot(s_eval, preds_q[0], color="#27AE60", lw=1.6, label="$Q_t(s,a_1)$")
        ax.scatter(s_tr0, y_tr0, color="#27AE60", s=22, zorder=5)
        ax.set_ylabel(title, fontsize=9)
        if row == 0:
            ax.set_title("True $V_*$ & Single Action Fit")

        # Col 1: All 10 action fits + max_a Q_t
        ax = axes[row, 1]
        for i in range(10):
            ax.plot(s_eval, preds_q[i], color="#27AE60", alpha=0.45, lw=1.0)
        ax.plot(s_eval, max_q, color="k", ls="--", lw=1.8, label="$\\max_a Q_t(s,a)$")
        if row == 0:
            ax.set_title("All 10 Estimates & $\\max_a Q_t$")

        # Col 2: Estimation error (Q-learning vs Double Q)
        ax = axes[row, 2]
        ax.axhline(0, color="k", ls=":", lw=0.8)
        ax.plot(s_eval, q_err, color="#E67E22", lw=1.8, label=f"Q ({q_bias:+.2f})")
        ax.plot(s_eval, dq_err, color="#2980B9", lw=1.8, label=f"Double Q ({dq_bias:+.2f})")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        if row == 0:
            ax.set_title("Estimation Bias (Q vs. Double Q)")

    for c in range(3):
        axes[2, c].set_xlabel("State $s$")
    fig.suptitle("Reproduction of Figure 2 (van Hasselt et al., 2016)", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig_e1_6_figure2_repro")


if __name__ == "__main__":
    # run_e1_2()
    run_e1_3_and_e1_4()
    run_e1_5()
    run_e1_6()
    print("\nFast reproduction steps complete! Check the 'outputs/' directory.")