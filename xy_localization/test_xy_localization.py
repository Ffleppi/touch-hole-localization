"""CPU tests for the XY localization walkthrough. Run: python -m unittest discover -s studies/xy_localization -v

The synthetic tests need only numpy and scipy. Two further tests use workstation
files and are skipped when those are absent: the frozen estimator packet, and
(when XY_RUN_DIR names a saved run arm) a full rescore of that run.
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixture_model as fm  # noqa: E402
import rescore  # noqa: E402

FROZEN = Path(os.environ.get('XY_FROZEN_PACKET',
                             ''))
SITES = ((.0236, .0236), (-.0236, .0236), (-.0236, -.0236))   # the fixed press sequence (m, prior frame)
NOMINAL_TOOL = Rotation.from_quat([0.923879545057004, -0.3826834020770477, 0., 0.])


def synthetic_presses(d, rng, noise_m=0.):
    """Three presses consistent with the model for a known hole offset d (m)."""
    b = rng.uniform(-2e-4, 2e-4)
    presses = []
    for s in SITES:
        q = Rotation.from_rotvec(rng.normal(0, .01, 3)) * NOMINAL_TOOL
        force = np.array([rng.normal(0, 2.), rng.normal(0, 2.), -rng.uniform(9., 12.)])   # peg on fixture, world
        lever = q.apply([0, 0, -fm.TCP_BELOW_TIP]) + rng.normal(0, .003, 3) * [1, 1, 0]
        p = {'tcp_P_m': [s[0], s[1], 0.], 'tcp_quat_xyzw': q.as_quat().tolist(),
             'W_tcp': np.r_[q.inv().apply(force), q.inv().apply(np.cross(lever, force))].tolist()}
        for _ in range(4):   # move the TCP height until the model gap equals b
            p['tcp_P_m'][2] += b - fm.gaps(np.asarray(d)[None], fm.press_arrays([p]))[0, 0]
        p['tcp_P_m'][2] += rng.normal(0, noise_m)
        presses.append(p)
    return presses


class FixtureModel(unittest.TestCase):
    def test_recovers_offset_without_noise(self):
        rng = np.random.default_rng(7)
        for d in ([0.004, -0.009], [-0.012, 0.006], [0.0, 0.0]):
            est = fm.estimate(synthetic_presses(d, rng))
            self.assertLess(np.linalg.norm(np.array(est['d_m']) - d), 2e-6)
            self.assertTrue(fm.unambiguous(est, 1e-6)[0])

    def test_two_presses_are_not_accepted(self):
        est = fm.estimate(synthetic_presses([0.005, 0.005], np.random.default_rng(1))[:2])
        self.assertEqual(fm.unambiguous(est, 2e-5), (False, 'fewer than three valid presses'))

    def test_no_gravity_artefact_without_tilt(self):
        q = NOMINAL_TOOL.as_quat()
        tare = [0.1, -0.2, -14.0, 0.01, 0.02, 0.0]
        self.assertTrue(np.allclose(fm.gravity_corrected_wrench([1, 2, 3, 4, 5, 6], tare, q, q), [1, 2, 3, 4, 5, 6]))


@unittest.skipUnless((FROZEN / 'estimator.py').exists(), 'frozen estimator packet not on this machine')
class MatchesFrozenCode(unittest.TestCase):
    def test_same_estimates_as_frozen_estimator(self):
        sys.path.insert(0, str(FROZEN))
        try:
            spec = importlib.util.spec_from_file_location('frozen_estimator', FROZEN / 'estimator.py')
            frozen = importlib.util.module_from_spec(spec); spec.loader.exec_module(frozen)
            gt = importlib.util.spec_from_file_location('frozen_tare', FROZEN / 'gravity_tare.py')
            frozen_tare = importlib.util.module_from_spec(gt); gt.loader.exec_module(frozen_tare)
        finally:
            sys.path.remove(str(FROZEN))
        rng = np.random.default_rng(3)
        for _ in range(5):
            d = rng.uniform(-0.012, 0.012, 2)
            presses = synthetic_presses(d, rng, noise_m=2e-5)
            self.assertEqual(fm.estimate(presses), frozen.estimate(presses))
            est = fm.estimate(presses)
            self.assertEqual(fm.unambiguous(est, 3e-6), frozen.unambiguous(est, 3e-6))
        args = ([1, 2, -11, .1, .2, .3], [.2, -.1, -14.5, .02, -.01, 0.], NOMINAL_TOOL.as_quat(),
                (Rotation.from_rotvec([.003, -.002, 0]) * NOMINAL_TOOL).as_quat())
        self.assertEqual(fm.gravity_corrected_wrench(*args), frozen_tare.correct(*args))


class RescoreCLI(unittest.TestCase):
    def test_rejects_missing_evidence_and_unsafe_output_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = root / 'arm'
            arm.mkdir()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                rescore.main([str(arm)])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                rescore.main([str(arm), str(arm / 'inside')])
            dangling = root / 'dangling'
            dangling.symlink_to(root / 'nonexistent')
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                rescore.main([str(arm), str(dangling)])


@unittest.skipUnless(os.environ.get('XY_RUN_DIR'), 'set XY_RUN_DIR to a saved run arm to rescore it (slow)')
class RescoreSavedRun(unittest.TestCase):
    def test_targets_match_and_output_is_new(self):
        run = Path(os.environ['XY_RUN_DIR'])
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(rescore.main([str(run)]), 0)
        self.assertTrue(json.loads(buf.getvalue())['targets_equal_saved'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'rescore'
            with redirect_stdout(io.StringIO()):
                self.assertEqual(rescore.main([str(run), str(out)]), 0)
            summary = json.loads((out / 'RESCORE.json').read_text())['summary']
            self.assertTrue(summary['targets_equal_saved'])
            with self.assertRaises(SystemExit):
                rescore.main([str(run), str(out)])


if __name__ == '__main__':
    unittest.main()
