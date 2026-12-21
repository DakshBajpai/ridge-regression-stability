import csv
import math
import random


def load_concrete_csv(path):
    X = []
    y = []
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not row or len(row) < 2:
                continue
            vals = [float(v.strip()) for v in row]
            X.append(vals[:-1])
            y.append(vals[-1])
    return X, y, header


def split_data(X, y, seed=42, train_frac=0.6, val_frac=0.2):
    n = len(X)
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    tr_idx = indices[:n_train]
    va_idx = indices[n_train:n_train + n_val]
    te_idx = indices[n_train + n_val:]

    take = lambda idxs: ([X[i] for i in idxs], [y[i] for i in idxs])
    return take(tr_idx), take(va_idx), take(te_idx)


def fit_standardizer(X):
    p = len(X[0])
    n = len(X)
    means = [sum(row[j] for row in X) / n for j in range(p)]
    stds = []
    for j in range(p):
        var = sum((row[j] - means[j]) ** 2 for row in X) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return means, stds


def transform_X(X, means, stds):
    return [[(row[j] - means[j]) / stds[j] for j in range(len(means))] for row in X]


def solve_linear(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv_row] = M[piv_row], M[col]
        piv = M[col][col]
        if abs(piv) < 1e-15:
            piv = 1e-15
        for j in range(col, n + 1):
            M[col][j] /= piv
        for r in range(n):
            if r != col:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_ridge_centered(X, y, lam):
    n = len(X)
    p = len(X[0])
    y_mean = sum(y) / n
    y_c = [val - y_mean for val in y]

    XTX = [[0.0] * p for _ in range(p)]
    XTy = [0.0] * p
    for i in range(n):
        xi = X[i]
        yi = y_c[i]
        for j in range(p):
            XTy[j] += xi[j] * yi
            xij = xi[j]
            for k in range(p):
                XTX[j][k] += xij * xi[k]

    for j in range(p):
        XTX[j][j] += lam

    w = solve_linear(XTX, XTy)
    return w, y_mean


def predict(X, w, y_mean):
    return [y_mean + sum(row[j] * w[j] for j in range(len(w))) for row in X]


def rmse(y_true, y_pred):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def log_grid(start_exp, end_exp, count):
    return [10.0 ** (start_exp + (end_exp - start_exp) * i / (count - 1)) for i in range(count)]


def main():
    X, y, _ = load_concrete_csv("Concrete_Data.csv")
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = split_data(X, y, seed=42)

    means, stds = fit_standardizer(X_tr)
    X_tr_s = transform_X(X_tr, means, stds)
    X_va_s = transform_X(X_va, means, stds)
    X_te_s = transform_X(X_te, means, stds)

    lambdas = [0.0] + log_grid(-4, 4, 41)
    best_lam = None
    best_val_rmse = float("inf")
    trace = []

    for lam in lambdas:
        w, y_mean = fit_ridge_centered(X_tr_s, y_tr, lam)
        va_pred = predict(X_va_s, w, y_mean)
        va_rmse = rmse(y_va, va_pred)
        trace.append((lam, w, va_rmse))
        if lam > 0.0 and va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            best_lam = lam

    w_ols, y_mean_ols = fit_ridge_centered(X_tr_s, y_tr, 0.0)
    w_best, y_mean_best = fit_ridge_centered(X_tr_s, y_tr, best_lam)

    ols_val_rmse = rmse(y_va, predict(X_va_s, w_ols, y_mean_ols))
    ols_test_rmse = rmse(y_te, predict(X_te_s, w_ols, y_mean_ols))
    ridge_test_rmse = rmse(y_te, predict(X_te_s, w_best, y_mean_best))

    rng = random.Random(123)
    n_pert = 100
    sigma_pert = 0.05 * (sum((v - sum(y_tr) / len(y_tr)) ** 2 for v in y_tr) / len(y_tr)) ** 0.5
    perturbations = [[rng.gauss(0.0, sigma_pert) for _ in range(len(y_tr))] for _ in range(n_pert)]

    print(f"Best lambda*: {best_lam:.6g}")
    print(f"Val RMSE (OLS / Ridge*): {ols_val_rmse:.4f} / {best_val_rmse:.4f}")
    print(f"Test RMSE (OLS / Ridge*): {ols_test_rmse:.4f} / {ridge_test_rmse:.4f}")
    print("\nlambda | RMS(||dw||_2) | RMS(dy_val)")

    for lam in [0.0, 0.01, 0.1, 1.0, 10.0, best_lam, 100.0, 1000.0]:
        w0, ym0 = fit_ridge_centered(X_tr_s, y_tr, lam)
        pred0 = predict(X_va_s, w0, ym0)
        dw_sq = 0.0
        dy_sq = 0.0
        for eps_vec in perturbations:
            y_p = [y_tr[i] + eps_vec[i] for i in range(len(y_tr))]
            wp, ymp = fit_ridge_centered(X_tr_s, y_p, lam)
            pred_p = predict(X_va_s, wp, ymp)
            dw_sq += sum((wp[j] - w0[j]) ** 2 for j in range(len(w0)))
            dy_sq += sum((pred_p[i] - pred0[i]) ** 2 for i in range(len(pred0))) / len(pred0)
        print(f"{lam:8.4g} | {math.sqrt(dw_sq / n_pert):13.4f} | {math.sqrt(dy_sq / n_pert):11.4f}")


if __name__ == "__main__":
    main()
