# -*- coding: utf-8 -*-
"""RC-KWM prototype: renormalization-commuting Koopman world model.

CPU-only (numpy). Synthetic multi-scale linear dynamics with a fast-subspace
nonlinear residual. Verifies: exact commutation, spectral nesting, RG closure,
sample efficiency vs independently fitted coarse models, and LQR planning.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results')
os.makedirs(OUT, exist_ok=True)

D_FINE, D_MID, D_COARSE = 12, 6, 3
M_ACT = 2


def rot(r, w):
    return r * np.array([[np.cos(w), -np.sin(w)],
                         [np.sin(w), np.cos(w)]])


def make_system(seed=7):
    rng = np.random.default_rng(seed)
    # scale hierarchy: 0-2 slow (rotation + decay), 3-5 mid, 6-11 fast
    K = np.zeros((D_FINE, D_FINE))
    K[0:2, 0:2] = rot(0.999, 0.05)
    K[2, 2] = 0.997
    K[3:5, 3:5] = rot(0.95, 0.30)
    K[5, 5] = 0.93
    K[6:8, 6:8] = rot(0.70, 1.10)
    K[8:10, 8:10] = rot(0.60, 1.50)
    K[10:12, 10:12] = rot(0.50, 1.90)
    B = rng.normal(0, 0.2, (D_FINE, M_ACT))
    C1 = np.zeros((D_MID, D_FINE))
    C1[:D_MID, :D_MID] = np.eye(D_MID)
    C2 = np.zeros((D_COARSE, D_MID))
    C2[:D_COARSE, :D_COARSE] = np.eye(D_COARSE)
    return K, B, C1, C2


def r_fast(z, eps):
    """Nonlinear residual confined to the fast subspace (indices 6..11)."""
    out = np.zeros_like(z)
    f = z[:, 6:]
    out[:, 6:] = eps * (f * f - 0.5)
    return out


def r_slow(z, eps):
    """Residual leaking into a slow coordinate: breaks RG closure."""
    out = np.zeros_like(z)
    out[:, 0] = eps * z[:, 0] * z[:, 1]
    return out


def simulate(K, B, r_fn, N, T, seed, process_noise=0.01, obs_noise=0.02, scale=0.5):
    rng = np.random.default_rng(seed)
    d = K.shape[0]
    z0 = rng.normal(0, scale, (N, d))
    t = np.arange(T)
    actions = 0.4 * np.sin(2 * np.pi * t[None, :, None] / 25.0 + rng.uniform(0, 2 * np.pi, (N, 1, M_ACT)))
    Z = np.zeros((N, T + 1, d))
    Z[:, 0] = z0
    for k in range(T):
        Z[:, k + 1] = Z[:, k] @ K.T + actions[:, k] @ B.T + r_fn(Z[:, k])
        Z[:, k + 1] += rng.normal(0, process_noise, (N, d))
    obs = Z + rng.normal(0, obs_noise, Z.shape)
    return obs, actions, Z


def fit_linear(Z, A, Y, lam=1e-6):
    D = np.concatenate([Z, A], axis=1)
    W = np.linalg.solve(D.T @ D + lam * np.eye(D.shape[1]), D.T @ Y)
    d, m = Z.shape[1], A.shape[1]
    return W[:d].T, W[d:].T


def derived(K, B, C):
    Cp = np.linalg.pinv(C)
    return C @ K @ Cp, C @ B


def rollout_linear(K, B, y0, actions):
    ys = np.zeros((y0.shape[0], actions.shape[1] + 1, y0.shape[1]))
    ys[:, 0] = y0
    for k in range(actions.shape[1]):
        ys[:, k + 1] = ys[:, k] @ K.T + actions[:, k] @ B.T
    return ys


def mse_curve(pred, truth, horizons):
    return {h: float(np.mean((pred[:, h] - truth[:, h]) ** 2)) for h in horizons}


def spectral_radius(K):
    return float(np.max(np.abs(np.linalg.eigvals(K))))


def gap_ratio(K):
    e = np.abs(np.linalg.eigvals(K))
    return float(e.min() / e.max())


def lqr_gains(K, B, Q, R, T):
    P = Q.copy()
    gains = []
    for _ in range(T):
        G = R + B.T @ P @ B
        Kg = np.linalg.solve(G, B.T @ P @ K)
        P = Q + K.T @ P @ K - K.T @ P @ B @ Kg
        gains.append(Kg)
    return gains[::-1]


def run_planning(K_true, B_true, r_fn, K_plan, B_plan, seed=3):
    """Closed-loop MPC cost and open-loop plan cost on the true fine system."""
    Q = np.eye(D_COARSE)
    R = np.eye(M_ACT) * 0.01
    goal = np.array([0.5, 0.0, 0.0])
    T = 80
    gains = lqr_gains(K_plan, B_plan, Q, R, T)
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 0.1, (1, D_FINE))
    cost_closed, ys = 0.0, []
    for k in range(T):
        y = z[:, :D_COARSE]
        a = np.clip(-gains[k] @ (y - goal)[0], -1.0, 1.0)[None, :]
        z = z @ K_true.T + a @ B_true.T + r_fn(z)
        y = z[:, :D_COARSE]
        cost_closed += float(((y - goal) @ Q @ (y - goal).T).item() + (a @ R @ a.T).item())
        ys.append(y[0].copy())

    # open-loop: roll the plan model with its own gains, then replay on truth
    y = rng.normal(0, 0.1, (1, D_COARSE))
    acts = []
    for k in range(T):
        a = np.clip(-gains[k] @ (y - goal)[0], -1.0, 1.0)[None, :]
        acts.append(a)
        y = y @ K_plan.T + a @ B_plan.T
    z = rng.normal(0, 0.1, (1, D_FINE))
    cost_open = 0.0
    for k in range(T):
        a = acts[k]
        z = z @ K_true.T + a @ B_true.T + r_fn(z)
        y = z[:, :D_COARSE]
        cost_open += float(((y - goal) @ Q @ (y - goal).T).item() + (a @ R @ a.T).item())
    return {'closed': cost_closed, 'open': cost_open, 'traj': np.array(ys)}


def main():
    K, B, C1, C2 = make_system()
    K_m, B_m = derived(K, B, C1)
    K_c, B_c = derived(K_m, B_m, C2)
    results = {}

    # ---------- A: data efficiency ----------
    eps = 0.02
    r = lambda z: r_fast(z, eps)
    obs_f, act_f, Z_f = simulate(K, B, r, N=120, T=80, seed=11)
    obs_t, act_t, Z_t = simulate(K, B, r, N=30, T=200, seed=12)
    Kf, Bf = fit_linear(obs_f[:, :-1].reshape(-1, D_FINE),
                        act_f.reshape(-1, M_ACT),
                        obs_f[:, 1:].reshape(-1, D_FINE))
    # scarce coarse data: only 3 trajectories x 25 steps
    obs_c = obs_f[:3, :26]
    act_c = act_f[:3, :25]
    y_c = (obs_c @ C1.T) @ C2.T
    Kc_ind, Bc_ind = fit_linear(y_c[:, :-1].reshape(-1, D_COARSE),
                                act_c.reshape(-1, M_ACT),
                                y_c[:, 1:].reshape(-1, D_COARSE), lam=1e-3)
    y0 = Z_t[:, 0] @ C1.T @ C2.T
    truth = Z_t @ C1.T @ C2.T
    pred_der = rollout_linear(K_c, B_c, y0, act_t)
    pred_ind = rollout_linear(Kc_ind, Bc_ind, y0, act_t)
    horizons = [1, 10, 50, 100, 200]
    mse_der = mse_curve(pred_der, truth, horizons)
    mse_ind = mse_curve(pred_ind, truth, horizons)
    results['data_efficiency'] = {'derived': mse_der, 'independent': mse_ind,
                                  'rho_derived': spectral_radius(K_c),
                                  'rho_independent': spectral_radius(Kc_ind),
                                  'rho_fine_fit': spectral_radius(Kf)}
    print('[A] coarse open-loop MSE  derived:', mse_der)
    print('[A] coarse open-loop MSE  indep  :', mse_ind)
    print('[A] spectral radius derived=%.4f indep=%.4f fine_fit=%.4f'
          % (spectral_radius(K_c), spectral_radius(Kc_ind), spectral_radius(Kf)))

    # ---------- A2: coarse-data sweep ----------
    sweep = []
    for M in [2, 4, 8, 16, 32]:
        oc = obs_f[:M, :26]
        ac = act_f[:M, :25]
        yc = (oc @ C1.T) @ C2.T
        Ki, Bi = fit_linear(yc[:, :-1].reshape(-1, D_COARSE),
                            ac.reshape(-1, M_ACT),
                            yc[:, 1:].reshape(-1, D_COARSE), lam=1e-3)
        pi = rollout_linear(Ki, Bi, y0, act_t)
        sweep.append({'M': M, 'ind_mse200': float(np.mean((pi[:, 200] - truth[:, 200]) ** 2)),
                      'ind_rho': spectral_radius(Ki)})
    results['sweep'] = {'derived_mse200': mse_der[200], 'rows': sweep}
    print('[A2] sweep M -> indep MSE@200:', [(s['M'], round(s['ind_mse200'], 4)) for s in sweep])

    # ---------- B: commutation + spectral nesting ----------
    comm = np.linalg.norm(C1 @ K - K_m @ C1) + np.linalg.norm(C2 @ K_m - K_c @ C2)
    ev_f = np.linalg.eigvals(K)
    ev_m = np.linalg.eigvals(K_m)
    ev_c = np.linalg.eigvals(K_c)
    nest = 0.0
    for e in ev_c:
        nest = max(nest, float(np.min(np.abs(ev_f - e))))
    ratios = [gap_ratio(K), gap_ratio(K_m), gap_ratio(K_c)]
    results['commutation'] = {'residual': float(comm), 'nesting_dist': nest,
                              'gap_ratios': ratios,
                              'rho': [spectral_radius(K), spectral_radius(K_m), spectral_radius(K_c)]}
    results['eigen'] = {'fine': [[float(x.real), float(x.imag)] for x in ev_f],
                        'mid': [[float(x.real), float(x.imag)] for x in ev_m],
                        'coarse': [[float(x.real), float(x.imag)] for x in ev_c]}
    print('[B] ||C K - K_c C|| = %.3e  nesting dist = %.3e' % (comm, nest))
    print('[B] gap ratio fine/mid/coarse:', ['%.3f' % x for x in ratios])

    # ---------- C: RG closure under residual ----------
    def closure_run(res_fn):
        obs, act, Z = simulate(K, B, res_fn, N=60, T=60, seed=21)
        y0c = Z[:, 0] @ C1.T @ C2.T
        truthc = Z @ C1.T @ C2.T
        pred = rollout_linear(K_c, B_c, y0c, act)
        return mse_curve(pred, truthc, [10, 30, 60])
    fast_res = closure_run(lambda z: r_fast(z, 0.05))
    slow_res = closure_run(lambda z: r_slow(z, 0.02))
    results['closure'] = {'fast_only': fast_res, 'slow_leak': slow_res}
    print('[C] closure fast-only:', fast_res, ' slow-leak:', slow_res)

    # ---------- D: planning ----------
    def mean_plan(Kp, Bp, seeds=range(5)):
        runs = [run_planning(K, B, r, Kp, Bp, seed=s) for s in seeds]
        return {'closed': float(np.mean([x['closed'] for x in runs])),
                'open': float(np.mean([x['open'] for x in runs]))}
    plan_der = mean_plan(K_c, B_c)
    plan_ind = mean_plan(Kc_ind, Bc_ind)
    results['planning'] = {'derived': plan_der, 'independent': plan_ind}
    print('[D] planning (5-seed mean) closed/open: derived %.3f/%.3f  indep %.3f/%.3f'
          % (plan_der['closed'], plan_der['open'], plan_ind['closed'], plan_ind['open']))

    # ---------- assertions ----------
    checks = [
        ('commutation < 1e-9', comm < 1e-9),
        ('nesting < 1e-9', nest < 1e-9),
        ('rho(coarse) <= 1', spectral_radius(K_c) <= 1 + 1e-9),
        ('gap ratio nondecreasing', ratios[0] <= ratios[1] + 1e-9 and ratios[1] <= ratios[2] + 1e-9),
        ('derived beats indep at h=100', mse_der[100] < mse_ind[100]),
        ('derived beats indep at h=200', mse_der[200] < mse_ind[200]),
        ('fast residual coarse err < 1e-2 at h=60', fast_res[60] < 1e-2),
        ('slow leak raises coarse err', slow_res[60] > fast_res[60]),
        ('planning derived cheaper (closed)', plan_der['closed'] < plan_ind['closed']),
        ('planning derived cheaper (open)', plan_der['open'] < plan_ind['open']),
    ]
    results['checks'] = [{'name': n, 'pass': bool(p)} for n, p in checks]
    print('\nASSERTIONS')
    for n, p in checks:
        print(('PASS ' if p else 'FAIL ') + n)
    json.dump(results, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)

    # ---------- figure ----------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), dpi=130)
    ax = axes[0, 0]
    ax.plot(horizons, [mse_der[h] for h in horizons], 'o-', label='RG-derived', color='#1f77b4')
    ax.plot(horizons, [mse_ind[h] for h in horizons], 's--', label='independent coarse DMD', color='#d62728')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('rollout horizon')
    ax.set_ylabel('coarse MSE'); ax.set_title('A. long-horizon prediction'); ax.legend(); ax.grid(alpha=.3)

    ax = axes[0, 1]
    Ms = [s['M'] for s in sweep]
    ax.plot(Ms, [s['ind_mse200'] for s in sweep], 's-', color='#d62728', label='independent')
    ax.axhline(mse_der[200], color='#1f77b4', ls='--', label='RG-derived (no coarse data)')
    ax.set_xlabel('coarse trajectories used'); ax.set_ylabel('MSE @ h=200')
    ax.set_title('B. coarse-data efficiency'); ax.legend(); ax.grid(alpha=.3)

    ax = axes[1, 0]
    for name, color in [('fine', '#1f77b4'), ('mid', '#ff7f0e'), ('coarse', '#2ca02c')]:
        ev = np.array(results['eigen'][name])
        ax.scatter(ev[:, 0], ev[:, 1], s=30, color=color, label=name, alpha=.8)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), 'k--', lw=.8)
    ax.set_aspect('equal'); ax.set_xlabel('Re'); ax.set_ylabel('Im')
    ax.set_title('C. spectral nesting'); ax.legend(); ax.grid(alpha=.3)

    ax = axes[1, 1]
    x = np.arange(2); w = .36
    ax.bar(x - w / 2, [plan_der['closed'], plan_der['open']], w, label='RG-derived', color='#1f77b4')
    ax.bar(x + w / 2, [plan_ind['closed'], plan_ind['open']], w, label='independent', color='#d62728')
    ax.set_xticks(x); ax.set_xticklabels(['closed-loop', 'open-loop'])
    ax.set_ylabel('LQR cost'); ax.set_title('D. planning'); ax.legend(); ax.grid(alpha=.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'rckwm_figures.png'))
    print('figure saved:', os.path.join(OUT, 'rckwm_figures.png'))
    return all(p for _, p in checks)


if __name__ == '__main__':
    ok = main()
    sys.exit(0 if ok else 1)
