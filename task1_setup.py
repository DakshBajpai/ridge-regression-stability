"""Task 1: shared synthetic data, lambda grid, perturbations and ridge trace.

Teammates: `from task1_setup import *` to get identical data (fixed seed).
Model (no intercept, as on the project sheet): min ||Aw - b||^2 + lam ||w||^2
"""
import numpy as np
import matplotlib.pyplot as plt

SEED = 3
N_TRAIN, N_TEST = 50, 200
XI_SD = 0.05      # sensor mismatch: x2 = x1 + xi
NOISE_SD = 0.5    # response noise
PERT_SD = 0.10    # size of the response perturbations
N_PERT = 100
W_TRUE = np.array([1.0, 1.0])

rng = np.random.default_rng(SEED)

def make_collinear(n):
    x1 = rng.standard_normal(n)
    return np.column_stack([x1, x1 + XI_SD * rng.standard_normal(n)])

A_train = make_collinear(N_TRAIN)
b_train = A_train @ W_TRUE + NOISE_SD * rng.standard_normal(N_TRAIN)
A_test = make_collinear(N_TEST)                             # fixed test inputs
PERTURBATIONS = PERT_SD * rng.standard_normal((N_PERT, N_TRAIN))  # one per row
LAMBDAS = np.concatenate([[0.0], np.logspace(-4, 3, 71)])   # index 0 is OLS

def fit_ridge(A, b, lam):
    """Ridge via SVD; lam=0 gives ordinary least squares (A full column rank)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt.T @ (s / (s**2 + lam) * (U.T @ b))

def fit_path(A, b, lambdas=LAMBDAS):
    return np.array([fit_ridge(A, b, l) for l in lambdas])   # (n_lambda, 2)

if __name__ == "__main__":
    W = fit_path(A_train, b_train)
    W_pert = np.array([fit_path(A_train, b_train + e) for e in PERTURBATIONS])

    np.savez("team_data.npz", A_train=A_train, b_train=b_train, A_test=A_test,
             perturbations=PERTURBATIONS, lambdas=LAMBDAS, w_true=W_TRUE)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    lam = LAMBDAS[1:]
    for j, c in enumerate(["tab:blue", "tab:orange"]):
        ax[0].semilogx(lam, W[1:, j], color=c, label=f"$w_{j+1}$")
        ax[0].plot(lam[0], W[0, j], "o", color=c)
        lo, hi = np.percentile(W_pert[:, 1:, j], [5, 95], axis=0)
        ax[1].fill_between(lam, lo, hi, color=c, alpha=0.3, label=f"$w_{j+1}$")
        ax[1].semilogx(lam, W[1:, j], color=c)
    ax[0].set_title("Ridge trace (dots: OLS)")
    ax[1].set_title("5th–95th percentile over 100 perturbations")
    for a in ax:
        a.axhline(1, color="grey", ls=":", lw=1)
        a.set_xlabel(r"$\lambda$"); a.legend()
    ax[0].set_ylabel("coefficient")
    fig.tight_layout(); fig.savefig("ridge_trace.png", dpi=200)

    s = np.linalg.svd(A_train, compute_uv=False)
    print("singular values", s, "cond", s[0]/s[1], "cond(AtA)", (s[0]/s[1])**2)
    for l in [0, 0.01, 0.1, 1, 10, 100, 1000]:
        w = fit_ridge(A_train, b_train, l)
        Wp = np.array([fit_ridge(A_train, b_train + e, l) for e in PERTURBATIONS])
        dw = np.sqrt(np.mean(np.sum((Wp - w)**2, 1)))
        dp = np.sqrt(np.mean(((Wp - w) @ A_test.T)**2))
        rss = np.sum((A_train@w - b_train)**2)
        print(f"lam={l:g} w={w.round(3)} rss={rss:.3f} rms_dw={dw:.4f} rms_dpred={dp:.4f}")
