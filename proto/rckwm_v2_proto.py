# -*- coding: utf-8 -*-
"""RC-KWM v2 decisive experiment: slow-fast coupling sweep.

Compares, on a linear slow-fast system with coupling D (fast -> slow):
  1. fine oracle (full 9-d K)
  2. v1 derived coarse K_c = C K C+ (hard commutation, no memory)
  3. independent coarse DMD
  4. ARX coarse model with L lags (finite memory closure)
Sweeps coupling strength alpha in [0, 1]. The point: v1 is exact only at
alpha=0; as coupling grows, memory closure recovers what hard commutation loses.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results')
os.makedirs(OUT, exist_ok=True)

D_S, D_F, M = 3, 6, 2
D = D_S + D_F


def rot(r, w):
    return r * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


def make_system(alpha, seed=5):
    rng = np.random.default_rng(seed)
    K = np.zeros((D, D))
    K[:2, :2] = rot(0.995, 0.05)
    K[2, 2] = 0.99
    K[3:5, 3:5] = rot(0.92, 0.60)
    K[5:7, 5:7] = rot(0.85, 1.10)
    K[7:9, 7:9] = rot(0.78, 1.60)
    # coupling: fast coordinates feed the slow ones
    Dblk = rng.normal(0, 1, (D_S, D_F))
    Dblk /= np.linalg.norm(Dblk, axis=1, keepdims=True)
    K[:D_S, D_S:] = alpha * Dblk
    B = rng.normal(0, 0.15, (D, M))
    C = np.zeros((D_S, D))
    C[:, :D_S] = np.eye(D_S)
    return K, B, C


def simulate(K, B, N, T, seed, process_noise=0.005, obs_noise=0.01):
    rng = np.random.default_rng(seed)
    z0 = rng.normal(0, 0.4, (N, D))
    t = np.arange(T)
    acts = 0.35 * np.sin(2 * np.pi * t[None, :, None] / 21.0 + rng.uniform(0, 2 * np.pi, (N, 1, M)))
    Z = np.zeros((N, T + 1, D))
    Z[:, 0] = z0
    for k in range(T):
        Z[:, k + 1] = Z[:, k] @ K.T + acts[:, k] @ B.T + rng.normal(0, process_noise, (N, D))
    obs = Z + rng.normal(0, obs_noise, Z.shape)
    return obs, acts, Z


def fit_linear(Z, A, Y, lam=1e-6):
    X = np.concatenate([Z, A], axis=1)
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    return W[:Z.shape[1]].T, W[Z.shape[1]:].T


def fit_arx(Y, A, L, lam=1e-4):
    """Fit y_{t+1} = sum_j Ay[j] y_{t-j} + sum_j Ba[j] a_{t-j} + c."""
    n, T, dy = Y.shape
    m = A.shape[2]
    rows, targ = [], []
    for t in range(L - 1, T - 1):
        feat = []
        for j in range(L):
            feat.append(Y[:, t - j, :])
            feat.append(A[:, t - j, :])
        rows.append(np.concatenate(feat, axis=1))
        targ.append(Y[:, t + 1, :])
    X = np.concatenate(rows, axis=0)
    Yt = np.concatenate(targ, axis=0)
    X = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Yt)
    return W


def rollout_v1(Kc, Bc, y0, acts):
    ys = np.zeros((y0.shape[0], acts.shape[1] + 1, y0.shape[1]))
    ys[:, 0] = y0
    for k in range(acts.shape[1]):
        ys[:, k + 1] = ys[:, k] @ Kc.T + acts[:, k] @ Bc.T
    return ys


def rollout_arx(W, y_hist, a_hist, acts, L):
    """y_hist: (n, L, dy), a_hist: (n, L, m); roll forward with own predictions."""
    n, T, dy = acts.shape[0], acts.shape[1], y_hist.shape[2]
    ys = np.zeros((n, T + 1, dy))
    buf_y = [y_hist[:, j, :].copy() for j in range(L)]
    buf_a = [a_hist[:, j, :].copy() for j in range(L)]
    ys[:, 0] = buf_y[-1]
    for k in range(T):
        feat = []
        for j in range(L):
            feat.append(buf_y[L - 1 - j])
            feat.append(buf_a[L - 1 - j])
        x = np.concatenate(feat + [np.ones((n, 1))], axis=1)
        y_next = x @ W
        ys[:, k + 1] = y_next
        buf_y = buf_y[1:] + [y_next]
        buf_a = buf_a[1:] + [acts[:, k, :]]
    return ys


def mse(pred, truth, horizons):
    return {h: float(np.mean((pred[:, h] - truth[:, h]) ** 2)) for h in horizons}


def main():
    horizons = [1, 20, 50, 100, 200]
    L = 6
    rows = []
    for alpha in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        K, B, C = make_system(alpha)
        obs, acts, Z = simulate(K, B, N=90, T=140, seed=31)
        obs_t, acts_t, Z_t = simulate(K, B, N=30, T=200, seed=32)
        Kf, Bf = fit_linear(obs[:, :-1].reshape(-1, D), acts.reshape(-1, M), obs[:, 1:].reshape(-1, D))
        Cp = np.linalg.pinv(C)
        Kc = C @ Kf @ Cp
        Bc = C @ Bf
        y0 = obs_t[:, 0, :D_S]
        truth = Z_t[:, :, :D_S]
        pred_fine = rollout_v1(Kc, Bc, y0, acts_t)
        # fine oracle uses full state rollout, then projects
        z = obs_t[:, 0, :].copy()
        fine_full = np.zeros((z.shape[0], acts_t.shape[1] + 1, D_S))
        fine_full[:, 0] = z[:, :D_S]
        for k in range(acts_t.shape[1]):
            z = z @ Kf.T + acts_t[:, k] @ Bf.T
            fine_full[:, k + 1] = z[:, :D_S]
        # independent coarse DMD on scarce coarse data (3 trajectories x 30 steps)
        yc = obs[:3, :31, :D_S]
        ac = acts[:3, :30]
        Kci, Bci = fit_linear(yc[:, :-1].reshape(-1, D_S), ac.reshape(-1, M), yc[:, 1:].reshape(-1, D_S), lam=1e-3)
        pred_ind = rollout_v1(Kci, Bci, y0, acts_t)
        # ARX with L lags, trained on abundant fine data projected to coarse
        ytr = obs[:, :, :D_S]
        W = fit_arx(ytr, acts, L)
        y_hist = obs_t[:, :L, :D_S]
        a_hist = acts_t[:, :L, :]
        pred_arx = rollout_arx(W, y_hist, a_hist, acts_t, L)
        comm = float(np.linalg.norm(C @ Kf - Kc @ C))
        Kc_true = C @ K @ Cp
        comm_true = float(np.linalg.norm(C @ K - Kc_true @ C))
        row = {
            'alpha': alpha,
            'comm_defect': comm,
            'comm_true': comm_true,
            'v1': mse(pred_fine, truth, horizons),
            'indep': mse(pred_ind, truth, horizons),
            'arx': mse(pred_arx, truth, horizons),
            'fine_oracle': mse(fine_full, truth, horizons),
        }
        rows.append(row)
        print('alpha=%.2f comm=%.4f  v1@200=%.4f  indep@200=%.4f  arx@200=%.4f  fine@200=%.4f'
              % (alpha, comm, row['v1'][200], row['indep'][200], row['arx'][200], row['fine_oracle'][200]))

    # assertions: defect grows with alpha; ARX beats v1 at high coupling
    checks = [
        ('true comm defect zero at alpha=0', rows[0]['comm_true'] < 1e-9),
        ('true comm defect grows with alpha', rows[-1]['comm_true'] > 1e-3),
        ('v1 degrades at high coupling', rows[-1]['v1'][200] > rows[0]['v1'][200] * 5),
        ('ARX beats v1 at alpha=1', rows[-1]['arx'][200] < rows[-1]['v1'][200]),
        ('ARX halves v1 error at alpha=1', rows[-1]['arx'][200] < 0.5 * rows[-1]['v1'][200]),
    ]
    print('\nASSERTIONS')
    for n, p in checks:
        print(('PASS ' if p else 'FAIL ') + n)
    json.dump({'rows': rows, 'checks': [{'name': n, 'pass': bool(p)} for n, p in checks]},
              open(os.path.join(OUT, 'v2_results.json'), 'w'), indent=1)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    alphas = [r['alpha'] for r in rows]
    ax[0].plot(alphas, [r['comm_defect'] for r in rows], 'o-', color='#b8402a')
    ax[0].set_xlabel('slow-fast coupling α'); ax[0].set_ylabel('||CK − K_cC||_F')
    ax[0].set_title('A. commutation defect'); ax[0].grid(alpha=.3)
    for key, lab, color, mk in [('v1', 'v1 hard commutation', '#b8402a', 's'),
                                ('indep', 'independent coarse DMD', '#8a7f6d', '^'),
                                ('arx', 'v2 finite memory (ARX)', '#205c56', 'o'),
                                ('fine_oracle', 'fine oracle', '#a97c25', 'd')]:
        ax[1].plot(alphas, [r[key][200] for r in rows], mk + '-', label=lab, color=color)
    ax[1].set_yscale('log'); ax[1].set_xlabel('slow-fast coupling α')
    ax[1].set_ylabel('coarse MSE @ h=200'); ax[1].set_title('B. memory closure recovers coupling')
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'v2_figures.png'))
    print('figure saved:', os.path.join(OUT, 'v2_figures.png'))
    return all(p for _, p in checks)


if __name__ == '__main__':
    import sys
    sys.exit(0 if main() else 1)
