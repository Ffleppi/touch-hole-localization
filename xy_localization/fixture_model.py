"""Estimate where the hole is from three presses on a compliant fixture.

Start at ``estimate`` for the fit and ``unambiguous`` for the acceptance
decision. To explore a different fit, see the search settings and acceptance
thresholds below. The fixture and payload values describe the physical model.

This is a readable copy of the estimator that produced the 15 mm confirmation
(frozen packet ``outputs/migration_audit/ppo_pilot_v1/estimator.py`` and
``gravity_tare.py``). The arithmetic is unchanged; ``test_xy_localization.py``
compares the estimator with the frozen code when the packet is available.

Idea
----
The hole sits in a block (the *fixture*) mounted on springs. The robot presses
the peg flat onto the block's top face, beside the hole, three times. Each press
pushes the block down and tilts it. How much it tilts depends on where the
press lands relative to the block's pivot, which sits under the hole. So the
measured tool pose and wrist force/torque at each press constrain the unknown
hole offset ``d = (dx, dy)``. Three presses at well-chosen sites can constrain
both coordinates. The acceptance check tests whether they actually did.

Frames and units
----------------
All positions are in metres in the *prior frame* P: world axes, origin at the
nominal (prior) hole mouth. ``d`` is the unloaded hole offset from that origin.
Quaternions are scipy order ``(x, y, z, w)``. A wrench is ``[Fx, Fy, Fz, Tx, Ty,
Tz]`` in N and N m, expressed in the tool (TCP) frame, with the free-space
reading before contact subtracted ("tared"). Rotated to world, F is the force
the peg applies to the fixture.

Simulator-only inputs
---------------------
None. The estimator uses only measured pose and wrench, plus the fixture
stiffness and geometry, which are treated as known. On hardware those two would
have to be measured.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Fixture and tool geometry from the nominal simulation. For a different
# setup, take these values from its geometry and calibration.
K_TRANS = np.array([23000., 23000., 23000.])   # N/m
K_ROT = np.array([27., 27., 27.])               # N m/rad
H = 0.100                                       # pivot depth below the top face (m)
PEG_R = 0.00685                                 # peg radius (m)
TCP_BELOW_TIP = 0.00013003361180424777          # TCP sits this far below (past) the peg tip along the downward tool +Z axis (m)

# Fit settings. These values reproduce the confirmation. For a new study,
# adjust the prior scale or coarse grid here and compare the recovered offsets.
R_PRIOR = 0.015                                 # radius of the experiment's offset panel (m)
SIGMA_Z = 2e-5                                  # nominal height noise used to weight the fit (m)
SIGMA_P = R_PRIOR                               # prior scale before three valid presses (m)
GRID_HALF = 1.4 * R_PRIOR                       # coarse grid half-width (m)
GRID_STEP = 0.0005                              # coarse grid spacing (m)

# Payload centre of mass above the TCP, from the asset geometry and masses.
L_COM_ABOVE_TCP = 0.11644110715825094           # m


# Convert measured presses into inputs for the fixture model.

def gravity_corrected_wrench(W_tared_tcp, tare_raw_W_tcp, tare_quat_xyzw, settle_quat_xyzw, L=L_COM_ABOVE_TCP):
    """Remove the payload-weight artefact from a tared wrench.

    The tare is taken in free space just before contact. Under load the tool
    tilts by a few mrad, so the 14-16 N payload weight now points slightly
    differently in the sensor frame, and the tare no longer cancels it. That
    residual looked like contact torque and biased the estimate by about
    0.5 mm. This rotates the measured tare weight into the settled pose and
    subtracts the difference.

    Args: the tared settled wrench (6,), the raw (untared) tare wrench (6,), and
    the mean tool orientations during the tare and during the settled window.
    L is the axial TCP-to-payload-centre distance in metres.
    Returns the corrected wrench as a list of 6 floats (TCP frame).
    """
    Wt = np.asarray(tare_raw_W_tcp, float); wt, tt = Wt[:3], Wt[3:]
    Rt, Rs = Rotation.from_quat(tare_quat_xyzw), Rotation.from_quat(settle_quat_xyzw)
    ws = Rs.inv().apply(Rt.apply(wt))
    # Payload centre of mass: its sideways part from the tare torque, its height from geometry.
    c = np.cross(wt, tt) / (wt @ wt)
    n = wt / np.linalg.norm(wt)
    c = c - (c @ n) * n + np.array([0., 0., -L])
    artefact = np.r_[ws - wt, np.cross(c, ws) - np.cross(c, wt)]
    return (np.asarray(W_tared_tcp, float) - artefact).tolist()


def press_arrays(presses):
    """Stack press records into (n, 3) position, world force/torque, axis and tip arrays."""
    tcp = np.array([p['tcp_P_m'] for p in presses], float)
    Rw = Rotation.from_quat(np.array([p['tcp_quat_xyzw'] for p in presses], float))
    W = np.array([p['W_tcp'] for p in presses], float)
    F = Rw.apply(W[:, :3]); T = Rw.apply(W[:, 3:])
    a = Rw.apply([0., 0., 1.])                     # tool axis; points down in the nominal pose
    tip = tcp - Rw.apply([0., 0., TCP_BELOW_TIP])
    return tcp, F, T, a, tip


# Predict the contact gaps and fit the hole offset.

def gaps(d, arrs):
    """Predict peg-to-face gaps for candidate hole offsets d (M, 2), in metres.
    Returns (M, n_press); the right offset makes the press gaps nearly equal.
    """
    tcp, F, T, a, tip = arrs
    d = np.atleast_2d(d); M = len(d); n = len(tcp)
    J = np.zeros((M, 1, 3)); J[:, 0, :2] = d; J[:, 0, 2] = -H            # pivot under each candidate hole
    tauJ = T[None] + np.cross(tcp[None] - J, F[None])                    # torque about the pivot (M, n, 3)
    theta = tauJ / K_ROT
    Rt = Rotation.from_rotvec(theta.reshape(-1, 3))
    x0 = np.zeros((M, 1, 3)); x0[:, 0, :2] = d
    rel = np.broadcast_to(x0 - J, (M, n, 3)).reshape(-1, 3).copy()
    xl = J + Rt.apply(rel).reshape(M, n, 3) + (F / K_TRANS)[None]        # loaded face point above the pivot
    nrm = Rt.apply(np.array([0., 0., 1.])).reshape(M, n, 3)              # loaded face normal
    na = (nrm * a[None]).sum(-1)
    perp = np.linalg.norm(nrm - na[..., None] * a[None], axis=-1)
    # Distance from tip to the tilted face, minus how far the flat peg's lowest rim point drops below the tip.
    return (nrm * (tip[None] - xl)).sum(-1) - PEG_R * perp


def _cost(G, d, sp):
    """Score gap disagreement plus the prior penalty; sp sets the prior width (m)."""
    b = G.mean(axis=1, keepdims=True)
    return ((G - b) ** 2).sum(1) / SIGMA_Z ** 2 + (d ** 2).sum(1) / sp ** 2


def estimate(presses):
    """Fit the XY hole offset (m, prior frame) from settled, corrected presses.
    Returns the offset, gap residuals, competing fit and axis sensitivity/uncertainty.
    """
    if not presses:
        return {'d_m': [0., 0.], 'n_press': 0, 'valid': False, 'reason': 'no valid press'}
    arrs = press_arrays(presses)
    # With fewer than three presses one direction is unconstrained; the prior then holds it near 0.
    sp = SIGMA_P if len(presses) < 3 else 100. * SIGMA_P
    # The coarse grid supplies a starting point for the unconstrained refinement.
    # Starting least squares at the prior could trap it in a different minimum.
    g1 = np.arange(-GRID_HALF, GRID_HALF + 1e-12, GRID_STEP)
    D = np.stack(np.meshgrid(g1, g1, indexing='ij'), -1).reshape(-1, 2)
    C = _cost(gaps(D, arrs), D, sp)
    i0 = int(np.argmin(C))

    def resid(x):          # x = (dx, dy, b): offset and the shared contact gap
        g = gaps(x[None, :2], arrs)[0]
        return np.concatenate([(g - x[2]) / SIGMA_Z, x[:2] / sp])
    x0 = np.r_[D[i0], gaps(D[i0][None], arrs)[0].mean()]
    sol = least_squares(resid, x0, x_scale=[1e-3, 1e-3, 1e-4], xtol=1e-12, ftol=1e-12)
    d = sol.x[:2]
    out = {'d_m': d.tolist(), 'b_m': float(sol.x[2]), 'n_press': len(presses), 'cost': float((sol.fun ** 2).sum()),
           'gap_residual_m': (gaps(d[None], arrs)[0] - sol.x[2]).tolist()}
    # Check whether a substantially different offset explains the presses too.
    far = np.linalg.norm(D - d, axis=1) > 0.002
    c_best = float((sol.fun ** 2).sum()); c_far = float(C[far].min()) if far.any() else float('inf')
    out['competing_min'] = {'cost_best': c_best, 'cost_best_beyond_2mm': c_far,
                            'd_beyond_2mm_m': D[far][int(np.argmin(C[far]))].tolist() if far.any() else None,
                            'delta_chi2': c_far - c_best}
    # Small XY shifts measure sensitivity and the fitted axis uncertainty.
    if len(presses) >= 3:
        eps = 1e-5

        def diffs(dd):
            # Remove the shared contact gap by comparing with the last press.
            g = gaps(dd[None], arrs)[0]; return g[:-1] - g[-1]
        # Gap differences remove the shared gap, isolating sensitivity to XY.
        Jm = np.stack([(diffs(d + eps * e) - diffs(d - eps * e)) / (2 * eps) for e in np.eye(2)], 1)
        sv = np.linalg.svd(Jm, compute_uv=False)
        A = np.c_[np.stack([(gaps((d + eps * e)[None], arrs)[0] - gaps((d - eps * e)[None], arrs)[0]) / (2 * eps)
                            for e in np.eye(2)], 1), -np.ones(len(presses))]
        cov = np.linalg.pinv(A.T @ A) * SIGMA_Z ** 2
        out['identifiability'] = {'jacobian_singular_values_mm_per_mm': sv.tolist(),
                                  'sigma_xy_mm_at_sigma_z_0.02mm': (np.sqrt(np.diag(cov)[:2]) * 1e3).tolist()}
    return out


# Decide whether the fit is usable for insertion.

def unambiguous(est, sigma_z_measured_m, sv_min=0.005, sigma_max_mm=1.0, delta_chi2_min=9.):
    """Decide whether to trust an estimate. Returns (accepted, reason).

    Rejects it if one direction is barely sensitive to the offset, if either
    axis's uncertainty exceeds 1 mm at the measured noise, or if another fit
    more than 2 mm away is almost as good.

    For a new study, raise ``sv_min`` (mm/mm) or ``delta_chi2_min``
    (dimensionless), or lower ``sigma_max_mm`` (mm), to require stronger
    evidence before accepting a fitted target. Defaults reproduce the comparison.

    sigma_z_measured_m is the contact-height noise. In the frozen runs it was
    pooled over all valid presses of the whole simulated batch (48 cases), so
    one case's acceptance can depend on the other cases in its batch.
    """
    # Noise is pooled across valid presses in the batch, so cases share this gate.
    idf = est.get('identifiability')
    if not idf:
        return False, 'fewer than three valid presses'
    if min(idf['jacobian_singular_values_mm_per_mm']) < sv_min:
        return False, 'weak sensitivity in one direction (min singular value %.4f mm/mm)' % min(idf['jacobian_singular_values_mm_per_mm'])
    scale = max(sigma_z_measured_m, 1e-6) / SIGMA_Z
    sig = [v * scale for v in idf['sigma_xy_mm_at_sigma_z_0.02mm']]
    if max(sig) > sigma_max_mm:
        return False, 'axis sigma %.2f / %.2f mm at measured gap noise %.4f mm' % (sig[0], sig[1], sigma_z_measured_m * 1e3)
    if est['competing_min']['delta_chi2'] / scale ** 2 < delta_chi2_min:
        return False, 'competing minimum beyond 2 mm (delta chi2 %.1f at the measured noise)' % (est['competing_min']['delta_chi2'] / scale ** 2)
    return True, 'ok'
