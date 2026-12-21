"""Task 2 (Person 2): Coefficient vs. Prediction Sensitivity on Collinear Test Set."""
import numpy as np
import matplotlib.pyplot as plt
from synthetic_data_setup import (A_train, b_train, A_test, PERTURBATIONS, LAMBDAS, fit_path)

# 1. Base path and all 100 perturbed paths using Person 1's exact setup
W_base = fit_path(A_train, b_train)                                         # (n_lam, 2)
W_pert = np.array([fit_path(A_train, b_train + e) for e in PERTURBATIONS])  # (n_pert, n_lam, 2)
dW = W_pert - W_base[None, :, :]                                            # (n_pert, n_lam, 2)

# 2. Coefficient sensitivity: ||dw||_2 for each perturbation & lambda
dw_norms = np.linalg.norm(dW, axis=2)                                       # (n_pert, n_lam)
rms_dw = np.sqrt(np.mean(dw_norms ** 2, axis=0))                            # (n_lam,)
dw_lo, dw_hi = np.percentile(dw_norms, [5, 95], axis=0)

# 3. Prediction sensitivity on fixed collinear test set: dY = A_test @ dw
dY = np.einsum("pld,nd->pln", dW, A_test)                                   # (n_pert, n_lam, N_TEST)
dpred_per_pert = np.sqrt(np.mean(dY ** 2, axis=2))                          # (n_pert, n_lam)
rms_dpred = np.sqrt(np.mean(dY ** 2, axis=(0, 2)))                          # (n_lam,)
dpred_lo, dpred_hi = np.percentile(dpred_per_pert, [5, 95], axis=0)

# 4. Ratio & relative sensitivity (normalized to OLS at index 0)
ratio = rms_dw / rms_dpred
rel_dw = rms_dw / rms_dw[0]
rel_dpred = rms_dpred / rms_dpred[0]

# --- Plotting ---
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
lam = LAMBDAS[1:]

# Left panel: Absolute RMS sensitivity (Coefficients vs Predictions)
ax[0].loglog(lam, rms_dw[1:], color="tab:red", lw=2, label=r"Coefficient sensitivity $\mathrm{RMS}(\|\Delta w\|_2)$")
ax[0].fill_between(lam, dw_lo[1:], dw_hi[1:], color="tab:red", alpha=0.18)
ax[0].plot(lam[0], rms_dw[0], "o", color="tab:red")

ax[0].loglog(lam, rms_dpred[1:], color="tab:blue", lw=2, label=r"Prediction sensitivity $\mathrm{RMS}(\Delta \hat{y})$")
ax[0].fill_between(lam, dpred_lo[1:], dpred_hi[1:], color="tab:blue", alpha=0.18)
ax[0].plot(lam[0], rms_dpred[0], "o", color="tab:blue")

ax[0].set_xlabel(r"$\lambda$ (dots at left: OLS)")
ax[0].set_ylabel("RMS change (shaded: 5th–95th percentile)")
ax[0].set_title("Coefficient vs. Prediction Sensitivity (Collinear Test)")
ax[0].legend()
ax[0].grid(True, which="both", alpha=0.3)

# Right panel: Relative sensitivity compared to OLS (shows how fast Ridge stabilizes w)
ax[1].semilogx(lam, 100 * rel_dw[1:], color="tab:red", lw=2, label=r"Coefficient sensitivity (% of OLS)")
ax[1].semilogx(lam, 100 * rel_dpred[1:], color="tab:blue", lw=2, label=r"Prediction sensitivity (% of OLS)")
ax[1].plot(lam[0], 100.0, "o", color="black", label="OLS baseline (100%)")
ax[1].set_xlabel(r"$\lambda$")
ax[1].set_ylabel("Sensitivity relative to OLS (%)")
ax[1].set_title("Stabilization Effect of Ridge Regularization")
ax[1].legend()
ax[1].grid(True, which="both", alpha=0.3)

fig.tight_layout()
fig.savefig("sensitivity_curves.png", dpi=200)

# --- Summary Table ---
# Indices correspond to lam = 0 (OLS), 0.001, 0.01, 0.1, 1, 10, 100, 1000
sel_idx = [0, 11, 21, 31, 41, 51, 61, 71]
print(f"{'lambda':<8} | {'RMS ||dw||_2':<13} | {'RMS dPred':<10} | {'Ratio (dw/dPred)':<16} | {'dw Drop vs OLS':<15}")
print("-" * 74)
for i in sel_idx:
    drop_pct = (1.0 - rel_dw[i]) * 100.0
    label = "0 (OLS)" if i == 0 else f"{LAMBDAS[i]:g}"
    print(f"{label:<8} | {rms_dw[i]:<13.4f} | {rms_dpred[i]:<10.4f} | {ratio[i]:<16.2f} | {drop_pct:>13.1f}%")
