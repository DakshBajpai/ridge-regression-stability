"""Task 3 (Person 3): Two-population prediction sensitivity & model disagreement."""
import numpy as np
import matplotlib.pyplot as plt
from task1_setup import (
    A_train, b_train, A_test, PERTURBATIONS, LAMBDAS, N_TEST, fit_path, fit_ridge
)

# 1. Second test population: independent sensors with the same marginal scale N(0, 1)
rng_ind = np.random.default_rng(103)
A_test_ind = rng_ind.standard_normal((N_TEST, 2))

# 2. Fit base path and all 100 perturbed paths using Person 1's exact setup
W_base = fit_path(A_train, b_train)                                         # (n_lam, 2)
W_pert = np.array([fit_path(A_train, b_train + e) for e in PERTURBATIONS])  # (n_pert, n_lam, 2)
dW = W_pert - W_base[None, :, :]                                            # (n_pert, n_lam, 2)

# 3. RMS prediction sensitivity across all 100 perturbations & 200 test points
#    dY shape: (n_pert, n_lam, N_TEST)
rms_pred_col = np.sqrt(np.mean(np.einsum("pld,nd->pln", dW, A_test) ** 2, axis=(0, 2)))
rms_pred_ind = np.sqrt(np.mean(np.einsum("pld,nd->pln", dW, A_test_ind) ** 2, axis=(0, 2)))

# 4. Concrete two-model comparison: pick two OLS models (base vs. 1st perturbed)
w_ols_1 = fit_ridge(A_train, b_train, 0.0)
w_ols_2 = fit_ridge(A_train, b_train + PERTURBATIONS[0], 0.0)

y1_col, y2_col = A_test @ w_ols_1, A_test @ w_ols_2
y1_ind, y2_ind = A_test_ind @ w_ols_1, A_test_ind @ w_ols_2

# --- Plotting ---
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
lam = LAMBDAS[1:]

# Left panel: Prediction sensitivity vs lambda in both populations
ax[0].loglog(lam, rms_pred_col[1:], color="tab:blue", lw=2, label="Pop 1: Collinear ($x_2 \\approx x_1$)")
ax[0].loglog(lam, rms_pred_ind[1:], color="tab:red", lw=2, label="Pop 2: Independent ($x_1 \\perp x_2$)")
ax[0].plot(lam[0], rms_pred_col[0], "o", color="tab:blue")
ax[0].plot(lam[0], rms_pred_ind[0], "o", color="tab:red")
ax[0].set_xlabel(r"$\lambda$ (dots at left: OLS)")
ax[0].set_ylabel(r"RMS prediction change $\sqrt{\mathbb{E}[(\Delta \hat{y})^2]}$")
ax[0].set_title("Prediction sensitivity: Collinear vs. Independent")
ax[0].legend()
ax[0].grid(True, which="both", alpha=0.3)

# Right panel: Two OLS models agreeing on Pop 1, disagreeing on Pop 2
ax[1].scatter(y1_col, y2_col, s=18, alpha=0.7, color="tab:blue", label="Pop 1: Collinear")
ax[1].scatter(y1_ind, y2_ind, s=18, alpha=0.5, color="tab:red", label="Pop 2: Independent")
lims = [min(y1_ind.min(), y1_col.min()), max(y1_ind.max(), y1_col.max())]
ax[1].plot(lims, lims, "k--", lw=1, label="Exact agreement")
ax[1].set_xlabel("Model 1 prediction (OLS, original $b$)")
ax[1].set_ylabel("Model 2 prediction (OLS, perturbed $b$)")
ax[1].set_title("Same two OLS models on both test populations")
ax[1].legend()
ax[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("two_population_sensitivity.png", dpi=200)

# --- Summary printout for your report ---
print(f"OLS Model 1: {w_ols_1.round(3)} | OLS Model 2: {w_ols_2.round(3)}")
print(f"RMS disagreement (OLS): Pop 1 = {np.sqrt(np.mean((y1_col - y2_col)**2)):.4f}, "
      f"Pop 2 = {np.sqrt(np.mean((y1_ind - y2_ind)**2)):.4f}\n")
print("lam        | RMS dPred (Collinear) | RMS dPred (Independent) | Ratio (Ind/Col)")
for idx in [0, 21, 31, 41, 51, 61]:  # lam = 0, 0.01, 0.1, 1, 10, 100
    c, i = rms_pred_col[idx], rms_pred_ind[idx]
    print(f"{LAMBDAS[idx]:<10g} | {c:<21.4f} | {i:<23.4f} | {i/c:.2f}x")
