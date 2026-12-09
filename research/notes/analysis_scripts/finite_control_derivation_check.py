"""Independent CPU checks for the finite-control derivations in main.tex.

Runs from notes/ using: python analysis_scripts/finite_control_derivation_check.py
The complete finite-radius DDIM inversion is already implemented in the toy experiment.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

HERE = Path(__file__).resolve().parents[1]
M2, TAU2 = 0.45, 0.25
M, C = np.sqrt(M2), 1.0 - TAU2


def gain(a, h):
    mu = M * np.sqrt(a)
    v = 1.0 - a + a * TAU2
    s = np.sqrt(v)
    return 0.5 * (ndtr((h - mu) / s) + ndtr((h + mu) / s) - 1.0)


def derivative(a, h):
    from scipy.special import ndtr  # noqa: F401
    mu = M * np.sqrt(a)
    v = 1.0 - C * a
    s = np.sqrt(v)
    A = (h - mu) / s
    D = (h + mu) / s
    pdf = lambda x: np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)
    return ((C * (h - mu) - v * mu / a) * pdf(A)
            + (C * (h + mu) + v * mu / a) * pdf(D)) / (4 * v ** 1.5)


def main():
    limit = (C - M2) / C**2
    assert abs(limit - 8 / 15) < 1e-12
    expected = {0.02: 0.533404, 0.10: 0.535120}
    print('Forward law: optimal alpha at finite physical radii')
    for h, target in expected.items():
        result = minimize_scalar(lambda a: -gain(a, h), bounds=(1e-9, 1 - 1e-9),
                                 method='bounded', options={'xatol': 1e-12})
        assert abs(result.x - target) < 2e-6
        assert abs(derivative(result.x, h)) < 1e-7
        eps = 1e-5
        fd = (gain(result.x + eps, h) - gain(result.x - eps, h)) / (2 * eps)
        assert abs(derivative(result.x, h) - fd) < 1e-7
        print(f'  h={h:.2f}: a*={result.x:.8f}, gain={100 * gain(result.x,h):.6f} pp')

    schedule = pd.read_csv(HERE / 'data/schedule.csv')
    alpha = schedule.loc[schedule.K == 20].sort_values('k').alpha_bar.to_numpy()
    assert len(alpha) == 20
    v = 1 - alpha + alpha * TAU2
    cleanprime = np.sqrt(alpha) * (TAU2 / v + (1 - alpha) * M2 / v**2)
    slopes = [1.0]
    for j, (a, b) in enumerate(zip(alpha[:-1], alpha[1:])):
        A = np.sqrt((1-b)/(1-a))
        Cj = np.sqrt(b) - np.sqrt(a) * A
        slopes.append(slopes[-1] * (A + Cj * cleanprime[j]))
    slopes = np.array(slopes)
    assert np.argmin(slopes) == 11
    assert abs(slopes[11] - 0.91598415) < 2e-6
    cs = np.r_[1, np.sqrt(1-alpha[1:])]
    assert np.argmax(cs/slopes) == 0
    print('Finite DDIM local physical optimum: k=', int(np.argmin(slopes)),
          'T\'(0)=', float(slopes.min()))
    print('Finite DDIM local noise optimum: k=', int(np.argmax(cs/slopes)))
    print('All derivation checks passed.')


if __name__ == '__main__':
    main()
