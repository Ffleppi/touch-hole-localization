"""Recompute the insertion targets and scores of one saved 15 mm run, on CPU.

Start at ``press_records`` to see how a contact trace becomes an estimator
input, then follow ``targets`` for the decision to use the fit or the prior.
``main`` compares those targets with the saved run and reports the scores.

Usage (Lab Python with numpy and scipy; no simulator, no GPU)::

    python studies/xy_localization/rescore.py ARM_DIR [NEW_DIR] [--panel CASES_JSON]

ARM_DIR is one arm of a saved run, the folder directly above ``evidence/``, e.g.
``../runs/nominal_axis_15mm_20261201_v1/xy_zero_measured``. It is only read. The
script prints a JSON summary. If NEW_DIR is given, it must not exist yet; the
script creates it and also writes per-case ``RESCORE.json`` there. The script
exits 1 if its recomputed targets differ from the run's own ``TARGETS.json``.

The workflow, in the order the simulator ran it:

1. Presses. Three times, the tool moves above a site beside the hole,
   descends, and stops once the wrist reads 10 N. It then holds still while
   pose and wrench are logged (``xy_trace.jsonl``, one row per 4 ms physics
   step, one entry per simulated case).
2. Pose and wrench. ``press_records`` averages the last 50 hold steps of each
   press and subtracts the payload-weight artefact.
3. Hole estimate. ``fixture_model.estimate`` fits the offset; ``unambiguous``
   decides whether to trust it.
4. Insertion target. The prior origin plus the estimate if accepted, otherwise
   the prior (0, 0). A scripted controller then inserts there. Depending on the
   run, its lead cap follows the nominal hole axis or reads the true axis of the
   moving hole from the simulator, which hardware would not provide. Runs where the target came from the prior, the exact
   position or a PPO policy keep their recorded target; only estimator targets
   are recomputed.
5. Score. The target error uses the simulator's true hole position, and the
   strict hold is read from the simulator's ``RESULT.json``. Both are
   simulator-only quantities that hardware would not provide.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture_model as fm  # noqa: E402

# Settings tied to how the confirmation trace was collected and scored. Keep
# these values when reproducing that run. For a new run, match PRESSES_END to
# the recorded phase schedule and use that protocol's windows and load range.
PRESSES_END = 750 + 3 * 830  # last control of the third press; the target is decided after it
SETTLE_WINDOW = 50           # physics steps averaged per press
TARE_WINDOW = 20             # free-space steps just before contact, used as the tare
LOAD_RANGE_N = (8., 16.)     # a press counts only if its settled vertical load lies in this range


# Read the recorded measurements and reduce each hold to one press record.

def read_rows(path):
    """Rows of a jsonl trace up to the target decision (control <= PRESSES_END)."""
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r['control'] > PRESSES_END:
                break
            rows.append(r)
    return rows


def press_records(rows, e):
    """Average the settled pose and gravity-corrected wrench for each press of case e.
    Mark valid only with a trigger, full hold window, no hold guard and allowed load.
    """
    hold = {s: [] for s in range(3)}; descend = {s: [] for s in range(3)}
    for r in rows:
        ph = r['phase'][e]
        if ph.startswith('xy_trigger_hold'):
            hold[int(ph[-1])].append(r)
        elif ph.startswith('xy_descend'):
            descend[int(ph[-1])].append(r)
    triggered = rows[-1]['trig_control'][e]
    recs = []
    for s in range(3):
        w = hold[s][-SETTLE_WINDOW:]
        rec = {'site': s, 'triggered': bool(triggered[s] >= 0), 'n_samples': len(w)}
        if len(w) == SETTLE_WINDOW:
            W = np.array([r['wrench_tared_TCP_N_Nm'][e] for r in w], float)
            tcp = np.array([r['tcp_P_m'][e] for r in w], float)
            Q = Rotation.from_quat(np.array([r['tcp_quat_xyzw'][e] for r in w], float)); qm = Q.mean()
            tipz = (tcp - Q.apply([0., 0., fm.TCP_BELOW_TIP]))[:, 2]
            td = descend[s][-TARE_WINDOW:]
            tare_raw = np.mean([r['wrench_raw_TCP_N_Nm'][e] for r in td], 0)
            tare_q = Rotation.from_quat(np.array([r['tcp_quat_xyzw'][e] for r in td], float)).mean().as_quat()
            rec.update(tcp_P_m=tcp.mean(0).tolist(), tcp_quat_xyzw=qm.as_quat().tolist(),
                       W_tcp=fm.gravity_corrected_wrench(W.mean(0), tare_raw, tare_q, qm.as_quat()),
                       # vertical load in world axes, positive pushing down; validity uses the uncorrected wrench
                       load_N=float(-(qm.apply(W[:, :3].mean(0)))[2]), tip_z_std_m=float(tipz.std()),
                       guard_ok=all(r['guard_code'][e] == 0 for r in w))
        rec['valid'] = bool(rec['triggered'] and rec['n_samples'] == SETTLE_WINDOW and rec.get('guard_ok')
                            and LOAD_RANGE_N[0] <= rec.get('load_N', 0) <= LOAD_RANGE_N[1])
        recs.append(rec)
    return recs


# Choose targets using the recorded measurements and the fixture model.

def targets(rows, n):
    """Return each target and its acceptance record, plus the pooled height noise.

    Each target is an XY offset in metres from the prior. A case falls back
    to the prior if fewer than three presses are valid or the fit is ambiguous.
    """
    recs = [press_records(rows, e) for e in range(n)]
    stds = [p['tip_z_std_m'] for r in recs for p in r if p['valid']]
    sigma = float(np.sqrt(np.mean(np.square(stds)))) if stds else float('nan')   # pooled over the whole batch
    out = []
    for e in range(n):
        used = [{k: p[k] for k in ('tcp_P_m', 'tcp_quat_xyzw', 'W_tcp')} for p in recs[e] if p['valid']]
        est = fm.estimate(used) if used else {'d_m': [0., 0.]}
        ok, why = fm.unambiguous(est, sigma) if len(used) == 3 else (False, 'not all three presses valid')
        out.append({'target_m': est['d_m'] if ok else [0., 0.], 'accepted': bool(ok), 'reason': why,
                    'estimate_m': est['d_m'], 'n_valid_presses': len(used)})
    return out, sigma


# Use simulator truth and saved insertion outcomes for scoring.

def true_hole_xy(truth_rows, n):
    """Average simulator-only hole XY (m, prior frame) over the free-space tare windows."""
    mouth = {}
    for r in truth_rows:
        for e in range(n):
            ph = r['phase'][e]
            if ph.startswith('xy_descend'):
                k = (e, int(ph[-1]))
                mouth.setdefault(k, []).append(r['moving_mouth_P_m'][e][:2])
                mouth[k] = mouth[k][-TARE_WINDOW:]
    return [np.mean([np.mean(mouth[(e, s)], axis=0) for s in range(3) if (e, s) in mouth], axis=0) for e in range(n)]


def main(argv=None):
    """Read one saved arm. Return 1 if recomputed targets differ from the saved ones."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_dir', type=Path, metavar='ARM_DIR',
                    help='saved arm containing evidence/out/, e.g. ../runs/confirm_15mm_v1/xy_zero_measured')
    ap.add_argument('out_dir', type=Path, nargs='?', metavar='NEW_DIR',
                    help='also write per-case RESCORE.json in a new directory (default: no files)')
    ap.add_argument('--panel', type=Path, help='cases JSON with group labels (inner/outer), e.g. confirm_panel.json')
    a = ap.parse_args(argv)
    if a.out_dir is not None and (a.out_dir.exists() or a.out_dir.is_symlink()):
        sys.exit(f'refusing to write into existing {a.out_dir}; give a new directory')
    if a.out_dir is not None and a.out_dir.resolve().is_relative_to(a.run_dir.resolve()):
        ap.error('choose a new output directory outside the saved arm')
    o = a.run_dir / 'evidence/out'
    for name in ('xy_trace.jsonl', 'fixture_truth.jsonl', 'TARGETS.json', 'RESULT.json', 'XY_RESULT.json'):
        if not (o / name).is_file():
            ap.error(f'missing {o / name}. Pass the arm directory directly above evidence/')
    rows = read_rows(o / 'xy_trace.jsonl')
    n = len(rows[0]['phase'])
    saved = json.loads((o / 'TARGETS.json').read_text())
    result = json.loads((o / 'RESULT.json').read_text())['rows']
    stopped = json.loads((o / 'XY_RESULT.json').read_text())['guard_code']

    pi = o / 'PI_EPISODES.json'      # present when a PPO policy chose the press sites
    policy_target = pi.exists() and any(d['k'] == 3 and d.get('target_source') == 'policy'
                                        for d in json.loads(pi.read_text())['decisions'])
    if saved['arm'] in ('measured', 'measured_gc') and not policy_target:
        tg, sigma = targets(rows, n)
        mine = [t['target_m'] for t in tg]
    else:   # Reuse prior, exact and policy targets from the saved run.
        tg, sigma = None, None
        mine = saved['target_P_m']
    # Copy phases only after matching trace/truth physics steps.
    truth = read_rows(o / 'fixture_truth.jsonl')
    assert [r['step'] for r in truth] == [r['step'] for r in rows], 'trace and truth rows are not aligned'
    for r, t in zip(rows, truth):
        t['phase'] = r['phase']
    true_xy = true_hole_xy(truth, n)
    groups = [c['group'] for c in json.loads(a.panel.read_text())['cases']] if a.panel else [None] * n

    # Truth scores target error; strict holds come from the saved simulator result.
    cases = []
    for e in range(n):
        scored = np.zeros(2) if stopped[e] else np.asarray(mine[e], float)   # a probe stop scores the prior
        err = float(np.linalg.norm(scored - true_xy[e]) * 1e3)
        # Localization error and strict insertion hold are separate outcomes.
        cases.append({'env': e, 'group': groups[e], 'target_mm': (scored * 1e3).tolist(),
                      'true_hole_mm': (np.asarray(true_xy[e]) * 1e3).tolist(), 'target_error_mm': err,
                      'within_0_40_mm': bool(err <= 0.4 and not stopped[e]),
                      'strict_hold': bool(result[e]['strict_hold']), 'end_reason': result[e]['end_reason'],
                      **({} if tg is None else {'accepted': tg[e]['accepted'], 'reason': tg[e]['reason']})})
    matches = all(a_ == b_ for a_, b_ in zip(mine, saved['target_P_m']))
    errs = [c['target_error_mm'] for c in cases]
    summary = {'arm': saved['arm'], 'target_recomputed': tg is not None, 'n': n, 'strict_holds': sum(c['strict_hold'] for c in cases),
               'within_0_40_mm': sum(c['within_0_40_mm'] for c in cases),
               'median_target_error_mm': float(np.median(errs)), 'mean_target_error_mm': float(np.mean(errs)),
               'pooled_sigma_z_m': sigma, 'targets_equal_saved': matches}
    if a.panel:
        outer = [c for c in cases if c['group'] == 'outer']
        summary.update(strict_holds_outer=sum(c['strict_hold'] for c in outer),
                       within_0_40_mm_outer=sum(c['within_0_40_mm'] for c in outer), n_outer=len(outer))
    if a.out_dir is not None:
        a.out_dir.mkdir(parents=True)
        report = {'run_dir': str(a.run_dir), 'summary': summary, 'cases': cases}
        (a.out_dir / 'RESCORE.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(summary))
    return 0 if matches else 1


if __name__ == '__main__':
    sys.exit(main())
