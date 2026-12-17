"""Locate a hidden hole from three synthetic presses, no simulator needed.

Each case draws a random hole offset within 15 mm, generates three presses that
are consistent with the spring-mounted fixture model, adds height noise, and
runs the same estimator and acceptance test the simulated experiments used.
More height noise gives larger errors and more rejected estimates.

    python xy_localization/demo.py [noise_um]      (default 5)
"""
import sys

import numpy as np

import fixture_model as fm
from test_xy_localization import synthetic_presses

noise = float(sys.argv[1]) * 1e-6 if len(sys.argv) > 1 else 5e-6
rng = np.random.default_rng(0)
print(f"{'true offset (mm)':>20} {'estimate (mm)':>20} {'error (mm)':>11} accepted")
for _ in range(8):
    r, a = fm.R_PRIOR * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
    d = np.array([r * np.cos(a), r * np.sin(a)])
    est = fm.estimate(synthetic_presses(d, rng, noise_m=noise))
    e = np.array(est['d_m'])
    ok, _ = fm.unambiguous(est, max(noise, 1e-6))
    print(f"{d[0]*1e3:9.2f} {d[1]*1e3:9.2f}  {e[0]*1e3:9.2f} {e[1]*1e3:9.2f}  {np.linalg.norm(e-d)*1e3:10.3f}  {ok}")
